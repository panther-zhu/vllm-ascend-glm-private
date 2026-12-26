# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFADCPMetadata, DCPGatherContext
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.hisparse import c8
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig
from vllm_ascend.models.glm54.loop import DampGate, interleaved_rope, mrope_axis_map, two_bank_mla
from vllm_ascend.ops.tilelang import two_bank_mla as tilelang_module
from vllm_ascend.ops.tilelang.two_bank_mla import _use_pipelined_c8, two_bank_mla_tilelang
from vllm_ascend.ops.tilelang.two_bank_mla_config import select_head_tile, select_split_count


@pytest.fixture
def attention_update(monkeypatch):
    def update(lses, outputs, update_type):
        assert update_type == 0
        assert all(tensor.dtype == torch.float32 for tensor in (*lses, *outputs))
        scores = torch.stack(lses)
        weights = scores.masked_fill(scores.isinf(), -torch.inf).softmax(dim=0)
        return (torch.stack(outputs) * weights.unsqueeze(-1)).sum(dim=0), None

    mock = Mock(side_effect=update)
    monkeypatch.setattr(attention_utils.torch_npu, "npu_attention_update", mock)
    return mock


@pytest.mark.parametrize("packed", [False, True])
def test_cann_window_uses_own_pages_and_masks_graph_padding(monkeypatch, packed):
    q = torch.zeros(4, 2, 512, dtype=torch.bfloat16)
    rope = torch.zeros(4, 2, 64, dtype=torch.bfloat16)
    cache = (
        (torch.zeros(2, 128, 1, 656, dtype=torch.float8_e4m3fn),)
        if packed
        else (
            torch.zeros(2, 128, 1, 512, dtype=torch.bfloat16),
            torch.zeros(2, 128, 1, 64, dtype=torch.bfloat16),
        )
    )
    table = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    position = torch.tensor([0, 1, 130, -1])
    sinks = torch.full((2,), -torch.inf)
    maximum = torch.ones(1, 4, 2)
    mass = torch.full_like(maximum, 2)
    op = Mock(return_value=(q + 7, maximum, mass))
    lookup = Mock(return_value=op)
    monkeypatch.setattr(loop_module, "get_cann_sfa_lse_op", lookup)
    output, lse = loop_module._cann_window_state(
        q, rope, cache, table, torch.tensor([3, 4]), torch.tensor([131, 0]), position, sinks, 0.2
    )
    lookup.assert_called_once_with(packed)
    args, kwargs = op.call_args
    assert args[1] is cache[0] and args[2] is cache[0]
    assert kwargs["block_table"] is table and kwargs["sinks"] is sinks and kwargs["return_softmax_lse"]
    indices = args[3][:, 0]
    torch.testing.assert_close(indices[0, :2], torch.tensor([0, -1], dtype=torch.int32))
    torch.testing.assert_close(indices[1, :3], torch.tensor([0, 1, -1], dtype=torch.int32))
    torch.testing.assert_close(indices[2], torch.arange(3, 131, dtype=torch.int32))
    assert torch.all(indices[3] == -1)
    torch.testing.assert_close(output[:3], q[:3] + 7)
    torch.testing.assert_close(output[3], q[3])
    torch.testing.assert_close(lse[:3], (maximum + mass.log())[0, :3])
    assert torch.isneginf(lse[3]).all()


def test_window_spec_accepts_core_mla_spec():
    from vllm_ascend.utils import vllm_version_is

    source = Mock(layer_name="model.layers.2.attn")
    source_spec = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config)
    if vllm_version_is("0.34.0"):
        source.get_kv_cache_spec.return_value = source_spec
        spec = cache.get_kv_cache_spec(config)
    else:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager

        source.get_kv_cache_config.return_value = FullAttentionManager.layer_config(source_spec)
        result = cache.get_kv_cache_config(config)
        assert result.manager_cls is SlidingWindowManager
        source.get_kv_cache_spec.assert_not_called()
        spec = result.spec
    assert spec.block_size == spec.sliding_window == 128
    assert spec.source_layer_index == 2
    assert not spec.uses_packed_sfa_main_cache
    assert cache.hisparse_cache is None


@pytest.mark.parametrize("case", ["decode", "capture", "different_end", "custom_out", "prefill"])
def test_loop_window_uses_only_matching_physical_slots(monkeypatch, case):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = False
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.kv_reuse_prolog_weight_uk = torch.empty(0)
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 128
    impl.scale = 0.0625
    impl._start_o_proj_weight_gather = Mock()
    impl._v_up_proj = impl._finalize_o_proj = Mock()
    impl.topk_indices_buffer = torch.zeros(6, 1, dtype=torch.int32)
    impl.hisparse_cache = Mock()
    impl._loop_decode_kv = (torch.empty(0), impl.topk_indices_buffer)
    starts = torch.tensor([0, 6], dtype=torch.int32)
    logical = torch.tensor([127, 128, 129, -1, 255, 256], dtype=torch.int32)
    physical = torch.tensor([127, 384, 385, -1, 511, 768], dtype=torch.int32)
    mapping = c8.WindowPrologSlots(1, 128, 3, logical, physical, starts)
    table = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    local = SimpleNamespace(
        slot_mapping=logical.clone() if case == "custom_out" else logical[:],
        block_table=table,
        query_start_loc=starts[:],
    )
    hidden = torch.zeros(6, 4)
    metadata = SimpleNamespace(
        num_actual_tokens=6,
        num_decode_tokens=0 if case == "prefill" else 6,
        num_reqs=1,
        num_prefills=int(case == "prefill"),
        hisparse_for_capture=case != "decode",
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32) if case == "different_end" else starts[:],
        block_table=table,
        seq_lens=starts[1:],
        cos=hidden,
        sin=hidden,
    )
    prolog = Mock(return_value=(hidden, hidden))
    cache = SimpleNamespace(
        layer_name="window",
        _source_ref=lambda: SimpleNamespace(impl=impl),
        window=128,
        kv_cache=(torch.empty(7, 128, 1, 656, dtype=torch.float8_e4m3fn),),
        hisparse_block_stride=3,
        window_prolog_slots=mapping,
        impl=SimpleNamespace(preprocess_kv_reuse=prolog),
    )
    context = SimpleNamespace(attn_metadata={"window": local}, additional_kwargs={})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    bank = Mock(return_value=hidden)
    monkeypatch.setattr("vllm_ascend.models.glm54.hisparse.two_bank_mla_hisparse", bank)
    scale = Mock(wraps=loop_module._scale_window_slots)
    monkeypatch.setattr(loop_module, "_scale_window_slots", scale)
    loop_module.LoopKVCache._attend(cache, hidden, None, metadata, torch.empty_like(hidden))
    slots = prolog.call_args.kwargs["slot_mapping"]
    direct = case in ("decode", "capture")
    assert scale.call_count == int(not direct)
    assert (slots.data_ptr() == physical.data_ptr()) == direct
    expected = physical.clone()
    if case == "different_end":
        expected[4:] = -1
    torch.testing.assert_close(slots, expected)
    torch.testing.assert_close(bank.call_args.kwargs["local_block_table"], table * 3)
    assert prolog.call_args.kwargs["target_cache"][0].data_ptr() == cache.kv_cache[0].data_ptr()


@pytest.mark.parametrize("use_prolog", [False, True])
@pytest.mark.parametrize(
    "fused_enabled,pcp_enabled,kernel_view,actual_tokens,catlass_requested",
    [
        (False, False, True, 2, False),
        (True, False, False, 2, False),
        (False, True, False, 2, False),
        (True, True, True, 2, False),
        (True, True, False, 0, False),
        (True, False, True, 2, True),
    ],
)
def test_hisparse_fp8_loop_uses_resolved_history_and_its_own_window(
    monkeypatch, attention_update, kernel_view, pcp_enabled, actual_tokens, fused_enabled, catlass_requested, use_prolog
):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.pcp_enabled = pcp_enabled
    impl.is_pcp_decode_sharded = True
    impl.enable_sparse_sfa_c8 = True
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.enable_sparse_sfa_turboquant = False
    impl.kv_reuse_prolog_weight_uk = torch.empty(0) if use_prolog else None
    impl.scale = 0.0625
    impl.sfa_qsfa_tile_size = 128
    history = torch.zeros(2, 128, 656, dtype=torch.uint8).view(torch.float8_e4m3fn)
    indices = torch.tensor([[1], [0]], dtype=torch.int32)
    decode_only = not fused_enabled and not pcp_enabled
    decode_tokens = actual_tokens if decode_only else int(bool(actual_tokens))
    capture = decode_only and use_prolog
    retained = torch.full((decode_tokens, 1), 129, dtype=torch.int32)
    impl.topk_indices_buffer = indices
    impl._loop_decode_kv = (history, retained) if actual_tokens else None
    impl.hisparse_cache = Mock()
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256
    impl.hisparse_cache.runtime.cache_ops.attention_indices_are_physical = True
    impl._stage_prefill_topk = Mock(return_value=(history, retained))
    q_latent = torch.ones(2, 1, 512, dtype=torch.bfloat16)
    q_rope = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    impl._c8_resident_prefill_view = Mock(return_value=None)
    impl._project_native_qkv = Mock(return_value=(None, None))
    impl._finish_native_qkv = Mock(return_value=(q_latent, q_rope))
    impl._parallel_o_proj = None
    impl._v_up_proj = lambda value: value.squeeze(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)
    latent = torch.ones(2, 512).to(torch.float8_e4m3fn)
    rope = torch.zeros(2, 64, dtype=torch.bfloat16)
    scales = torch.ones(2, 4, dtype=torch.float32)
    monkeypatch.setattr(AscendSFAImpl, "_exec_kv_local", Mock(return_value=(rope, latent, scales)))
    source = Mock(impl=impl, layer_name="model.layers.2.attn")
    source.get_kv_cache_spec.return_value = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=576, dtype=torch.float8_e4m3fn, cache_dtype_str="fp8"
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(enforce_eager=True),
    )
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    spec = cache.get_kv_cache_spec(config)
    assert (spec.dtype, spec.head_size) == (torch.float8_e4m3fn, 656)
    assert spec.uses_packed_sfa_main_cache
    assert spec.get_block_stride_alignment() % 656 == 0

    stride = 2 if use_prolog and pcp_enabled else 1
    cache.hisparse_block_stride = stride
    window = torch.zeros(1 + stride, 128, 656, dtype=torch.uint8).view(torch.float8_e4m3fn)
    cache.kv_cache = window if kernel_view else window.unsqueeze(1)
    assert cache.get_attn_backend().get_builder_cls() is loop_module.AscendSFAMetadataBuilder
    table = torch.tensor([[0], [1]], dtype=torch.int32)
    local = SimpleNamespace(slot_mapping=torch.tensor([1, 130]), block_table=table, catlass_csa_batch=None)
    local.uses_pcp_sharded_layout = pcp_enabled
    local.pcp_has_global_prefill = pcp_enabled
    local.num_decode_tokens = int(bool(actual_tokens))
    local.pcp_slot_mapping = torch.tensor([1, 130, -1, 133] if actual_tokens else [-1, -1, 130, 133])
    local.pcp_prolog_local_slots = local.pcp_slot_mapping[:2]
    local.pcp_prolog_global_slots = local.pcp_slot_mapping
    gather = Mock(side_effect=lambda payload, dim: torch.cat((payload, payload ^ 1), dim=dim))
    monkeypatch.setattr(loop_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    monkeypatch.setattr(sfa_v1, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))
    context = SimpleNamespace(attn_metadata={"loop": local}, additional_kwargs={})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    scatter = Mock()
    monkeypatch.setattr(loop_module.cache_ops, "scatter_packed_kv", scatter)
    save = Mock()
    monkeypatch.setattr(loop_module, "maybe_save_kv_layer_to_connector", save)
    metadata = SimpleNamespace(
        num_actual_tokens=actual_tokens,
        num_input_tokens=2,
        num_decode_tokens=decode_tokens,
        num_decodes=int(bool(actual_tokens)),
        num_prefills=int(bool(actual_tokens) and not decode_only),
        hisparse_for_capture=capture,
        pcp_has_global_prefill=pcp_enabled,
        uses_pcp_sharded_layout=pcp_enabled,
        block_table=table,
        positions=torch.tensor([5, 7]),
        query_start_loc=torch.tensor([0, 1, 2]) if actual_tokens else torch.zeros(3, dtype=torch.long),
        cum_query_lens=torch.tensor([1, 2]),
        seq_lens=torch.tensor([2, 3]),
        req_id_per_token=torch.tensor([0, 1]),
        prefill_valid_token_mask=None,
        catlass_csa_batch=None,
        catlass_csa_requested=catlass_requested,
        cos=q_rope,
        sin=q_rope,
    )

    if capture:
        metadata.query_start_loc[-1] = 1

    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(
            ascend_fusion_config=SimpleNamespace(
                fusion_ops_two_bank_mla=fused_enabled, fusion_ops_catlass_qsmla_csa=False
            )
        ),
    )
    from vllm_ascend.device.device_op import DeviceOperator

    # Model Prolog KV writes and the standard PCP copy/scatter at their device boundary.
    window_bytes = window.view(torch.int8).view(-1, 656)

    def write_prolog(hidden, target, cos, sin, slots, *, attn_metadata, weight_uk, use_indexer):
        assert target[0].shape == (*window.shape[:2], 1, 656)
        assert target[0].data_ptr() == window.data_ptr()
        assert weight_uk is impl.kv_reuse_prolog_weight_uk and not use_indexer
        target[0].view(torch.int8).view_as(window_bytes)[slots[slots >= 0]] = 7
        return hidden, q_latent, q_rope, None

    def read_pcp(target, slots):
        assert target[0].data_ptr() == window.data_ptr()
        return window_bytes[slots.clamp_min(0)].masked_fill(slots[:, None] < 0, 0)

    def write_pcp(*, key, value, key_cache, value_cache, slot_mapping):
        assert key_cache.data_ptr() == value_cache.data_ptr() == window.data_ptr()
        valid = slot_mapping >= 0
        key_cache.view_as(window_bytes)[slot_mapping[valid]] = key[valid, 0]

    prolog = Mock(side_effect=write_prolog)
    cache.impl._sfa_preprocess_prolog_v3 = prolog
    monkeypatch.setattr(sfa_v1, "copy_pcp_kv_cache", read_pcp)
    pcp_write = Mock(side_effect=write_pcp)
    monkeypatch.setattr(DeviceOperator, "reshape_and_cache", pcp_write)

    def bank(query):
        stats = torch.zeros(1, *query.shape[:2])
        return query * 3, stats, torch.ones_like(stats)

    impl._c8_physical_attention = Mock(side_effect=lambda q, *a, **kw: bank(q))
    swa = Mock(side_effect=lambda impl, q, *a, **kw: bank(q))
    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", swa)
    fused = Mock(side_effect=AssertionError("unexpected TileLang path"))
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", fused)
    output = torch.empty_like(q_latent.squeeze(1))
    warning = Mock()
    monkeypatch.setattr(loop_module.logger, "warning_once", warning)
    cache.attend(torch.ones(2, 4), None, metadata, output)
    assert warning.call_count == int(catlass_requested)
    saved = save.call_args.args[1]
    assert len(saved) == 1 and saved[0] is cache.kv_cache

    assert impl._loop_decode_kv is None
    impl.hisparse_cache.swap_in.assert_not_called()
    fused.assert_not_called()
    if actual_tokens:
        assert impl._stage_prefill_topk.call_count == int(not decode_only)
        assert impl._c8_physical_attention.call_count == (1 if decode_only else 2)
        assert impl._c8_physical_attention.call_args_list[0].args[3].data_ptr() == retained.data_ptr()
        assert swa.call_args.args[3][0].data_ptr() == window.data_ptr()
    else:
        impl._stage_prefill_topk.assert_not_called()
        swa.assert_not_called()
    if use_prolog:
        prolog.assert_called_once()
        impl._project_native_qkv.assert_not_called()
        scatter.assert_not_called()
        if pcp_enabled:
            gather.assert_called_once()
            pcp_write.assert_called_once()
            expected = local.pcp_slot_mapping.tolist()
            expected = [slot + slot // 128 * 128 if slot >= 0 else -1 for slot in expected]
            assert pcp_write.call_args.kwargs["slot_mapping"].tolist() == expected
            assert (window_bytes[261] == (7 ^ 1 if actual_tokens else 1)).all()
            assert local.pcp_prolog_local_slots.data_ptr() == local.pcp_slot_mapping.data_ptr()
            assert torch.count_nonzero(window_bytes[128:256]) == 0
        else:
            gather.assert_not_called()
            pcp_write.assert_not_called()
            assert (window_bytes[local.slot_mapping[0]] == 7).all()
            assert (window_bytes[local.slot_mapping[1]] == (0 if capture else 7)).all()
        assert torch.count_nonzero(history.view(torch.uint8)) == 0
        torch.testing.assert_close(output, torch.full_like(output, 3 if actual_tokens else 0))
        return

    assert scatter.call_args.args[2].data_ptr() == window.data_ptr()
    payload, _, _, slots, valid_rows = scatter.call_args.args
    assert valid_rows is None
    if pcp_enabled:
        gather.assert_called_once()
        torch.testing.assert_close(payload[:2], gather.call_args.args[0])
        torch.testing.assert_close(payload[2:], payload[:2] ^ 1)
        torch.testing.assert_close(slots, local.pcp_slot_mapping)
    else:
        gather.assert_not_called()
        assert payload.shape == (2, 656)
        torch.testing.assert_close(slots, local.slot_mapping)
    torch.testing.assert_close(output, torch.full_like(output, 3 if actual_tokens else 0))


@pytest.mark.parametrize(
    ("use_gather", "supports_packed_refill", "fused_result", "logical_indices"),
    [
        (False, True, False, False),
        (True, False, False, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, False, True),
    ],
)
def test_hisparse_loop1_retains_exact_decode_view_and_indices(
    monkeypatch, use_gather, supports_packed_refill, fused_result, logical_indices
):
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.has_kv_reuse_cache = True
    impl.enable_sparse_sfa_c8 = False
    impl.index_group_index = 0
    cache, physical = torch.empty(2, 2, 3), torch.tensor([[1, 0]], dtype=torch.int32)
    impl.index_group = Mock()
    impl.index_group.physical_kv_cache.return_value = cache
    workspace = SimpleNamespace(
        supports_packed_refill=supports_packed_refill, packed_refill=None, max_rows=1, max_topk=2
    )
    expect_fusion = use_gather and supports_packed_refill and not logical_indices
    ops = HiSparseNPUOps(
        Mock(), workspace, attention_capacity=int(use_gather), logical_attention_capacity=int(logical_indices)
    )
    ops._gather = Mock()
    plan = (Mock(), Mock(), Mock(), Mock(), Mock())

    def swap_in(*args, **kwargs):
        assert impl.hisparse_cache.prefetch_decode_group is not expect_fusion
        if expect_fusion:
            ops._packed_refill_workspace[2:] = torch.tensor([71, 0, 1, 0, 1], dtype=torch.int32)
        else:
            assert ops._packed_refill_workspace is None
        ops.hisparse_gather_compact(*plan)
        return physical

    impl.hisparse_cache = SimpleNamespace(
        source_block_table=torch.tensor([[0]]),
        prefetch_decode_group=True,
        swap_in=Mock(side_effect=swap_in),
        runtime=SimpleNamespace(cache_ops=ops, hot=SimpleNamespace(cache=cache)),
    )
    query = torch.ones(1, 1, 2)
    impl._attention_physical = Mock(return_value=query)
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=1,
        req_id_per_token=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1]),
        block_size=2,
        hisparse_for_capture=False,
        use_qsfa_gather=use_gather,
    )

    impl.scale = 0.0625
    gathered = query * 2

    def read_resolved(
        query,
        rope,
        kv,
        slots,
        refill_plan,
        cache_ops,
        attention,
        lengths,
        scale,
        *,
        refill_inputs,
        for_graph,
        num_valid_rows,
    ):
        impl.hisparse_cache.swap_in.assert_called_once()
        assert kv is cache and slots is physical
        assert refill_plan == plan and cache_ops is ops
        source, target, counts = refill_inputs
        assert source.tolist() == [[71, 0]]
        assert target.tolist() == [[1, 0]]
        assert counts.tolist() == [1]
        assert attention is impl._attention_physical
        assert not for_graph
        assert num_valid_rows is impl.hisparse_cache.swap_in.call_args.kwargs["num_valid_rows"]
        torch.testing.assert_close(num_valid_rows, metadata.query_start_loc[-1:])
        ops._gather.assert_not_called()
        return gathered if fused_result else None

    from vllm_ascend.attention import sfa_hisparse

    gather = Mock(side_effect=read_resolved)
    monkeypatch.setattr(sfa_hisparse, "try_hisparse_qsfa_gather", gather)
    output = impl._execute_sparse_flash_attention_process(query, None, None, physical, metadata, None, None)
    torch.testing.assert_close(output, gathered if fused_result else query)
    assert gather.call_count == int(expect_fusion)
    assert impl._attention_physical.call_count == int(not fused_result)
    assert ops._gather.call_count == int(not fused_result)
    assert impl.hisparse_cache.prefetch_decode_group
    if not fused_result:
        kwargs = impl._attention_physical.call_args.kwargs
        assert kwargs["indices_are_mapped"] is (use_gather and not logical_indices)
        assert kwargs["logical_indices_cache"] is (cache if logical_indices else None)

    impl.hisparse_cache.swap_in.assert_called_once()
    retained_cache, retained_indices = impl._loop_decode_kv
    assert retained_cache is cache and retained_indices is physical


def test_hisparse_packed_refill_is_shared_by_group_followers():
    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

    workspace = SimpleNamespace(supports_packed_refill=True, packed_refill=None, max_rows=2, max_topk=4)
    leader = HiSparseNPUOps(Mock(), workspace, attention_capacity=1)
    follower = HiSparseNPUOps(Mock(), workspace, attention_capacity=1)
    logical = torch.empty((1, 4), dtype=torch.int32)
    with leader.defer_compact_refill(logical) as (_, leader_inputs):
        leader._packed_refill_workspace[4:].copy_(torch.arange(9, dtype=torch.int32))
    with follower.defer_compact_refill(logical) as (_, follower_inputs):
        for produced, consumed in zip(leader_inputs, follower_inputs, strict=True):
            assert consumed.data_ptr() == produced.data_ptr()
            torch.testing.assert_close(consumed, produced)


@pytest.mark.parametrize(("heads", "slots"), [(8, 2048), (64, 128), (64, 2048)])
def test_day0_csa_launches_with_prebuilt_physical_rows(monkeypatch, heads, slots):
    from vllm_ascend.models.glm54.qsmla_csa import _launch_prebuilt

    executor = Mock()
    launch = Mock(return_value=(executor, ()))
    kernels = SimpleNamespace(
        csa_kernel=object(),
        launch_args=launch,
        base=SimpleNamespace(
            _cube_cores=lambda device: 16,
            _dummy=lambda device, dtype: torch.empty(1, dtype=dtype, device=device),
            _EXECUTOR_CACHE={},
            _MODE2_GLM_FP32=3,
            NPU_ARCH="3510",
        ),
    )
    tla = SimpleNamespace(Float32=float, Int32=int)
    monkeypatch.setitem(sys.modules, "catlass", SimpleNamespace(tla=tla))
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.cutlass.qsmla_csa_updated.glm_attention", kernels)
    q = torch.ones(2, heads, 576, dtype=torch.bfloat16)
    window = torch.empty((1, 128, 656), dtype=torch.float8_e4m3fn)
    history = torch.empty((257, 1, 656), dtype=torch.float8_e4m3fn)
    desc = torch.full((2, 128 + slots), -1, dtype=torch.int32)
    desc[0, 128] = 256
    _launch_prebuilt(q, window, history, desc, 0.0625, compile_only=True)
    executor.assert_not_called()
    warm_key = launch.call_args.args[1]
    output = _launch_prebuilt(q, window, history, desc, 0.0625)
    assert launch.call_args.args[1] == warm_key
    _, _, kernel, tensors, scalars, constants, *_ = launch.call_args.args

    assert kernel is kernels.csa_kernel
    assert constants == (False, False, kernels.base._MODE2_GLM_FP32)
    assert scalars == (0.0625, 2, 1 + slots // 128, 0, 1, 0)
    assert tensors[0].shape == (2, 64, 576)
    torch.testing.assert_close(tensors[0][:, :heads], q)
    assert tensors[0][:, heads:].count_nonzero() == 0
    assert tensors[1].data_ptr() == window.data_ptr() and tensors[2].data_ptr() == history.data_ptr()
    assert tensors[3] is desc
    assert output.shape == (2, heads, 512)
    executor.assert_called_once_with(block_num=2)


def test_csa_pipelined_reuses_warmup_with_live_inputs(monkeypatch):
    from vllm_ascend.models.glm54.qsmla_csa import _launch_pipelined

    executor = Mock()
    launch = Mock(return_value=(executor, ()))
    kernel = object()
    base = SimpleNamespace(_cube_cores=lambda device: 28, _EXECUTOR_CACHE={}, NPU_ARCH="3510")
    tla = SimpleNamespace(Float32=float, Int32=int)
    monkeypatch.setitem(sys.modules, "catlass", SimpleNamespace(tla=tla))
    monkeypatch.setitem(sys.modules, "catlass.tla", tla)
    package = "vllm_ascend.ops.cutlass.qsmla_csa_updated"
    monkeypatch.setitem(sys.modules, package + ".glm_attention", SimpleNamespace(launch_args=launch, base=base))
    monkeypatch.setitem(sys.modules, package + ".decode", SimpleNamespace(csa_decode_kernel=kernel))
    window = torch.empty(2, 128, 656, dtype=torch.float8_e4m3fn)
    history = torch.empty(513, 1, 656, dtype=torch.float8_e4m3fn)
    q = torch.empty(29, 64, 512, dtype=torch.bfloat16)
    rope = torch.empty(29, 64, 64, dtype=q.dtype)
    rows = torch.empty(29, 128, dtype=torch.int32)
    slots = torch.empty(29, 2048, dtype=torch.int32)
    live = torch.ones(29, dtype=torch.bool)

    def inputs(n):
        return q[:n], rope[:n], window, history, rows[:n], slots[:n], live[:n]

    _launch_pipelined(*inputs(1), 0.0625, compile_only=True)
    executor.assert_not_called()
    key = launch.call_args.args[1]
    # Warm at one row, then bind different widths and MTP verification batches.
    for n, width in ((1, 128), (4, 384), (6, 2048), (12, 1024), (28, 2048), (29, 2048)):
        args = list(inputs(n))
        args[5] = slots[:n, :width].contiguous()
        result = _launch_pipelined(*args, 0.0625)
        _, actual_key, actual_kernel, tensors, scalars, constants, *_ = launch.call_args.args
        assert actual_kernel is kernel and actual_key == key
        assert scalars == (0.0625, n, width) and constants == ()
        assert [x.data_ptr() for x in tensors[:-2]] == [x.data_ptr() for x in args]
        assert tensors[-2].shape == (n, 16) and tensors[-2].dtype == torch.int32
        assert tensors[-1] is result and result.shape == (n, 64, 512)
        executor.assert_called_with(block_num=min(n, 28))

    launch.reset_mock()
    assert _launch_pipelined(*inputs(0), 0.0625) is None
    for index, value in (
        (0, q[:6, :8]),
        (0, q[:12:2]),
        (1, rope[:12:2]),
        (4, rows[:6].long()),
        (5, slots[:6, :129].contiguous()),
        (5, slots[:6, :0]),
        (5, torch.empty(6, 2176, dtype=torch.int32)),
        (5, slots[:5]),
        (5, slots[:12:2]),
        (6, live[:5]),
    ):
        args = list(inputs(6))
        args[index] = value
        assert _launch_pipelined(*args, 0.0625) is None
    launch.assert_not_called()


def test_day0_csa_skips_launch_without_catlass(monkeypatch):
    from vllm_ascend.models.glm54.qsmla_csa import _launch_prebuilt

    monkeypatch.setitem(sys.modules, "catlass.tla", None)
    assert _launch_prebuilt(None, None, None, None, 1.0) is None


@pytest.mark.parametrize("sharded", [False, True])
def test_catlass_csa_window_rows_reuse_metadata(monkeypatch, sharded):
    from vllm_ascend.models.glm54.qsmla_csa import _window_rows

    monkeypatch.setattr(torch, "searchsorted", Mock(side_effect=AssertionError("unexpected lookup")))
    table = torch.tensor([[10, 20], [4, 7]], dtype=torch.int32)
    metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([130, 3], dtype=torch.int32),
        req_id_per_token=torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        uses_pcp_sharded_layout=sharded,
        positions=torch.tensor([126, 129, 2, 0]),
    )
    cache = {}
    rows, live = _window_rows(table, metadata, 4, cache, num_pages=21)
    expected = [-1] + list(range(1280, 1407)) if sharded else list(range(1281, 1408)) + [2560]
    assert rows[0].tolist() == expected
    assert rows[1].tolist() == list(range(1282, 1408)) + [2560, 2561]
    assert rows[2].tolist() == [-1] * 125 + [512, 513, 514]
    assert rows[3].tolist() == [-1] * 128
    assert live.tolist() == [True, True, True, False]
    assert _window_rows(table.view_as(table), metadata, 4, cache, num_pages=21)[0] is rows
    assert _window_rows(table.clone(), metadata, 4, cache, num_pages=21)[0] is not rows
    bounded, _ = _window_rows(table, metadata, 4, cache, num_pages=20)
    torch.testing.assert_close(bounded, rows.masked_fill(rows >= 20 * 128, -1))


@pytest.mark.parametrize("csa_mode", ["disabled", "available", "unavailable"])
def test_later_slot_dispatches_with_source_bank_and_its_own_metadata(monkeypatch, csa_mode):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl._parallel_o_proj = None
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.topk_indices_buffer = torch.tensor([[0], [1]])
    impl.scale = 0.5
    query = torch.ones(2, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, output: output.copy_(value)
    source = Mock(impl=impl, layer_name="model.layers.2.attn", kv_cache=(torch.empty(1),))
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 128, config)
    cache.kv_cache = (torch.empty(2),)
    main = SimpleNamespace(
        num_actual_tokens=2,
        num_input_tokens=2,
        cos=None,
        sin=None,
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
        catlass_csa_batch=object() if csa_mode != "disabled" else None,
    )
    window = SimpleNamespace(
        num_input_tokens=2,
        cos=torch.ones(2, 1, 1, 4),
        sin=torch.zeros(2, 1, 1, 4),
        block_table=torch.tensor([[2]]),
        slot_mapping=torch.tensor([8, 9]),
    )
    context = SimpleNamespace(attn_metadata={source.layer_name: main, cache.layer_name: window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=False)),
    )
    attention = Mock(return_value=query)
    csa = Mock(return_value=query if csa_mode == "available" else None)
    monkeypatch.setattr(loop_module, "two_bank_mla", attention)
    monkeypatch.setattr(loop_module, "try_catlass_csa", csa)
    output = torch.empty(2, 4)
    cache.impl.forward(cache.layer_name, torch.ones(2, 4), cache.kv_cache, window, output)
    torch.testing.assert_close(output, torch.ones_like(output))
    if csa_mode == "disabled":
        csa.assert_not_called()
    else:
        assert csa.call_args.args[2] is source.kv_cache
        assert csa.call_args.args[3] is cache.kv_cache
        assert csa.call_args.args[5].block_table is main.block_table
        assert csa.call_args.args[6] is window
    if csa_mode == "available":
        attention.assert_not_called()
    else:
        assert attention.call_args.args[2] is source.kv_cache
        assert attention.call_args.args[3] is cache.kv_cache
        assert attention.call_args.args[5] is main.block_table
        assert attention.call_args.kwargs["local_block_table"] is window.block_table
    assert impl.preprocess_kv_reuse.call_args.kwargs["attn_metadata"] is window
    assert main.cos is None and main.sin is None
    impl.kv_reuse_prolog_weight_uk = torch.empty(3)
    assert cache.impl.kv_reuse_prolog_weight_uk is impl.kv_reuse_prolog_weight_uk


def test_later_slot_dcp_uses_owner_topk_and_live_window_positions(monkeypatch):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl._parallel_o_proj = None
    impl.pcp_enabled = False
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.topk_indices_buffer = torch.tensor([[5], [7], [-1]], dtype=torch.int32)
    query = torch.ones(2, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, output: output.copy_(value)
    impl._execute_sparse_flash_attention_process = Mock(return_value=(query * 2, torch.zeros(2, 1, 1)))
    source = Mock(impl=impl, layer_name="model.layers.2.attn", kv_cache=(torch.empty(1),))
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "model.layers.4.attn", 3, config)
    cache.kv_cache = (torch.empty(2),)
    main = SimpleNamespace(
        num_actual_tokens=2, cum_query_lens=torch.tensor([2]), seq_lens=torch.tensor([130]), catlass_csa_batch=None
    )
    window = SimpleNamespace(
        num_input_tokens=2,
        cos=torch.ones(2, 1, 1, 4),
        sin=torch.zeros(2, 1, 1, 4),
        slot_mapping=torch.tensor([8, 9]),
        positions=torch.tensor([0, 129, 777]),
        cum_query_lens=torch.tensor([2]),
        seq_lens=torch.tensor([130]),
        catlass_csa_batch=None,
    )
    context = SimpleNamespace(attn_metadata={source.layer_name: main, cache.layer_name: window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    window_attention = Mock(return_value=(query * 4, torch.zeros(1, 2, 1), torch.ones(1, 2, 1)))
    monkeypatch.setattr(loop_module.DeviceOperator, "execute_sparse_flash_attention_process", window_attention)

    output = torch.empty(2, 4)
    cache.impl.forward(cache.layer_name, torch.ones(2, 4), cache.kv_cache, window, output)

    assert cache.get_attn_backend().get_builder_cls() is AscendSFAMetadataBuilder
    torch.testing.assert_close(output, torch.full_like(output, 3))
    indexed_args, indexed_kwargs = impl._execute_sparse_flash_attention_process.call_args
    assert indexed_args[2] is source.kv_cache and indexed_kwargs["return_lse"]
    torch.testing.assert_close(indexed_args[3], torch.tensor([[[5]], [[7]]], dtype=torch.int32))
    window_args, window_kwargs = window_attention.call_args
    assert window_args[3] is cache.kv_cache and window_args[5] is window
    assert window_kwargs == {"sparse_mode": 0, "return_lse": True}
    torch.testing.assert_close(window_args[4], torch.tensor([[[0, -1, -1]], [[129, 128, 127]]], dtype=torch.int32))


@pytest.mark.parametrize("path", ["qsmla", "catlass", "catlass-fallback", "two-bank"])
def test_later_slot_dispatches_qsmla_for_pcp_prefill(monkeypatch, path):
    query = torch.ones(5, 1, 512, dtype=torch.bfloat16)
    rope = torch.zeros(5, 1, 64, dtype=torch.bfloat16)
    slots = torch.arange(5)
    impl = SimpleNamespace(
        pcp_enabled=True,
        is_pcp_decode_sharded=False,
        enable_sparse_sfa_c8=True,
        uses_packed_sfa_main_cache=True,
        sfa_qsfa_tile_size=128,
        scale=0.125,
        topk_indices_buffer=torch.zeros(5, 1, dtype=torch.int32),
        _get_sfa_kv_slot_mapping=Mock(return_value=slots),
        preprocess_kv_reuse=Mock(return_value=(query, rope)),
        _prefetch_o_proj_in_preprocess=Mock(),
        _prefetch_o_proj_before_attention=Mock(),
        _v_up_proj=lambda value: value.flatten(1),
        _finalize_o_proj=lambda value, output: output.copy_(value),
    )
    main_cache = (torch.empty(1, dtype=torch.int8),)
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        num_input_tokens=5,
        num_prefills=2,
        uses_pcp_sharded_layout=True,
        pcp_has_global_prefill=True,
        cos=rope,
        sin=rope,
        block_table=torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([128, 258], dtype=torch.int32),
        positions=torch.tensor([126, 127, 256, 257, -1]),
        catlass_csa_batch=object() if path.startswith("catlass") else None,
    )
    window = SimpleNamespace(block_table=metadata.block_table.clone())
    qsmla = Mock(return_value=query[:4] if path in ("qsmla", "catlass-fallback") else None)
    cache = SimpleNamespace(
        _source_ref=lambda: SimpleNamespace(impl=impl),
        _use_fused_attention=lambda *args: False,
        _try_attend_qsmla=qsmla,
        layer_name="window",
        window=128,
        kv_cache=(torch.empty(1, dtype=torch.int8),),
        hisparse_block_stride=1,
    )
    context = SimpleNamespace(attn_metadata={cache.layer_name: window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    catlass = Mock(return_value=query[:4] if path == "catlass" else None)
    fallback = Mock(return_value=query[:4])
    monkeypatch.setattr(loop_module, "try_catlass_csa", catlass)
    monkeypatch.setattr(loop_module, "_run_two_bank_attention", fallback)

    output = torch.empty(5, 512, dtype=torch.bfloat16)
    assert loop_module.LoopKVCache._attend(cache, query, main_cache, metadata, output) is output

    assert catlass.call_count == int(path.startswith("catlass"))
    if path == "catlass":
        qsmla.assert_not_called()
        args = catlass.call_args.args
        assert args[2] is main_cache and args[5] is metadata and args[6] is window
        live_inputs = args[0], args[1], args[4]
    else:
        qsmla.assert_called_once()
        args = qsmla.call_args.args
        assert args[0] is impl and args[3] is main_cache and args[5] is metadata and args[6] is window
        live_inputs = args[1], args[2], args[4]
    assert all(arg.shape[0] == metadata.num_actual_tokens for arg in live_inputs)
    impl._get_sfa_kv_slot_mapping.assert_called_once_with(window)
    if path == "two-bank":
        fallback.assert_called_once()
        _, (window_table, positions) = fallback.call_args.args[0][0]
        assert window_table is window.block_table
        torch.testing.assert_close(positions, metadata.positions[:4])
    else:
        fallback.assert_not_called()
    torch.testing.assert_close(output[:4], query[:4].flatten(1))
    assert not output[4].count_nonzero()


@pytest.mark.parametrize("pcp_prefill,dcp_mode", [(False, None), (True, None), (True, "gathered"), (True, "sharded")])
def test_a3_qsmla_uses_separate_kv_ends_for_pcp_spans(monkeypatch, pcp_prefill, dcp_mode):
    query = SimpleNamespace(device=SimpleNamespace(type="npu"))
    main_cache = (torch.empty(1, dtype=torch.int8),)
    window_cache = (torch.empty(1, dtype=torch.int8),)
    cache = SimpleNamespace(kv_cache=window_cache, window=128)
    impl = SimpleNamespace() if dcp_mode is None else AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.scale = 0.125
    impl.sfa_qsfa_tile_size = 128
    impl.dcp_size = 2 if dcp_mode else 1
    metadata = SimpleNamespace(
        uses_pcp_sharded_layout=pcp_prefill,
        pcp_has_global_prefill=pcp_prefill,
        block_table=torch.tensor([[4, 2, 8], [4, 2, 8]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        seq_lens=torch.tensor([129, 259], dtype=torch.int32),
    )
    window = SimpleNamespace(
        block_table=torch.tensor([[1, 7, 5], [1, 7, 5]], dtype=torch.int32),
        seq_lens=metadata.seq_lens.clone(),
    )
    main_table = metadata.block_table
    main_bank = main_cache[0]
    if dcp_mode is not None:
        gathered = dcp_mode == "gathered"
        main_table = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.int32)
        main_bank = torch.empty(1, dtype=torch.int8)
        impl._finish_dcp_kv_gather = Mock(return_value=(main_bank,))
        metadata.dcp_context = SimpleNamespace(
            kv_gather_block_ids=object() if gathered else None,
            kv_gather_block_table=main_table,
            block_table=metadata.block_table,
            seq_lens=metadata.seq_lens,
        )

    fused_output = object()
    fused = Mock(return_value=(fused_output, None))
    monkeypatch.setattr(loop_module, "get_ascend_device_type", lambda: loop_module.AscendDeviceType.A3)
    can_run = Mock(return_value=True)
    monkeypatch.setattr(loop_module, "can_run_a3_qsmla_csa", can_run)
    monkeypatch.setattr(loop_module, "a3_qsmla_available", lambda: True)
    monkeypatch.setattr(loop_module, "run_a3_qsmla_csa", fused)

    output = loop_module.LoopKVCache._try_attend_qsmla(cache, impl, query, None, main_cache, None, metadata, window)

    if dcp_mode == "sharded":
        assert output is None
        can_run.assert_not_called()
        fused.assert_not_called()
        impl._finish_dcp_kv_gather.assert_not_called()
    else:
        assert output is fused_output
        can_run.assert_called_once()
        fused.assert_called_once()
        args, kwargs = fused.call_args
        assert args[2] is main_bank and args[3] is window_cache[0]
        assert args[5] is main_table and args[6] is window.block_table
        assert args[7] is metadata.query_start_loc
        assert args[8] is metadata.seq_lens and args[9] is window.seq_lens
        assert kwargs == {"main_causal": True, "return_lse": False}
        if dcp_mode == "gathered":
            impl._finish_dcp_kv_gather.assert_called_once_with(main_cache, metadata)


@pytest.mark.parametrize("use_prolog", [True, False], ids=["prolog", "native"])
@pytest.mark.parametrize(
    "mode",
    ["prefill", "prefill-no-cache", "prefill-cache-hit", "mixed", "decode", "decode-c16", "spec-decode", "pcp-prefill"],
)
def test_loop2_preprocessing_writes_only_window_slots(monkeypatch, attention_update, use_prolog, mode):
    fused = mode != "decode-c16"
    state = {
        "prefill": AscendAttentionState.ChunkedPrefill,
        "prefill-no-cache": AscendAttentionState.PrefillNoCache,
        "prefill-cache-hit": AscendAttentionState.PrefillCacheHit,
        "mixed": AscendAttentionState.SpecDecoding,
        "decode": AscendAttentionState.DecodeOnly,
        "decode-c16": AscendAttentionState.DecodeOnly,
        "spec-decode": AscendAttentionState.SpecDecoding,
        "pcp-prefill": AscendAttentionState.DecodeOnly,
    }[mode]
    backing = torch.zeros((3, 4, 1, 32), dtype=torch.int8)
    backing[1].fill_(3)
    main_cache, window_cache = (backing.view_as(backing),), (backing.view_as(backing),)
    hidden_states = torch.zeros(3, 8)
    query = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    rotary = torch.zeros(2, 1, 64, dtype=torch.bfloat16)
    weight_uk = torch.empty(1, 8, 8)
    main = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=1 if mode == "mixed" else (0 if mode.startswith("prefill") else 2),
        attn_state=state,
        pcp_has_global_prefill=mode == "pcp-prefill",
        cos=torch.ones(3, 1, 1, 8),
        sin=torch.zeros(3, 1, 1, 8),
        slot_mapping=torch.tensor([4, 5, -1]),
        block_table=torch.tensor([[1]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    window = SimpleNamespace(slot_mapping=torch.tensor([8, 9, -1]), block_table=torch.tensor([[2]]))
    if mode == "pcp-prefill":
        main.num_input_tokens = main.num_actual_tokens
        main.positions = torch.tensor([0, 1, -1])
        for metadata in (main, window):
            metadata.uses_pcp_sharded_layout = True
            metadata.num_prefills = 0
            metadata.pcp_has_global_prefill = True
        window.pcp_prolog_local_slots = window.pcp_slot_mapping = window.slot_mapping[:2]
    context = SimpleNamespace(attn_metadata={"loop": window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    wait_window = Mock()
    save_window = Mock()
    monkeypatch.setattr(loop_module, "wait_for_kv_layer_from_connector", wait_window)
    monkeypatch.setattr(loop_module, "maybe_save_kv_layer_to_connector", save_window)
    tilelang = Mock(return_value=query + 4)
    torch_banks = Mock(return_value=query + 4)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", tilelang)
    monkeypatch.setattr(loop_module, "two_bank_mla", torch_banks)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = mode == "pcp-prefill"
    impl.is_pcp_decode_sharded = False
    impl.kv_reuse_prolog_weight_uk = weight_uk if use_prolog else None
    impl.enable_sparse_sfa_c8 = mode != "decode-c16"
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 4
    impl.qk_rope_head_dim = 8
    impl.scale = 0.5
    impl._project_native_qkv = Mock(return_value=(query, query))
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=rotary)
    impl._on_query_ready = Mock()
    impl._on_kv_cache_written = Mock()
    impl._parallel_o_proj = None
    impl._finalize_o_proj = Mock()
    impl._v_up_proj = Mock()

    def gather_window(cache, metadata):
        assert cache is window_cache and metadata is window
        save_window.assert_not_called()
        cache[0][2, 2].fill_(9)

    sync_window = Mock(side_effect=gather_window)
    monkeypatch.setattr(AscendSFAImpl, "_sync_pcp_kv_cache", sync_window)

    def check_save(*_):
        impl._finalize_o_proj.assert_called_once()
        if use_prolog and mode == "pcp-prefill":
            sync_window.assert_called_once_with(window_cache, window)
            assert (window_cache[0][2, 2] == 9).all()

    save_window.side_effect = check_save
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    loop = loop_module.LoopKVCache(source, "loop", 128, config)
    loop.kv_cache = window_cache
    impl.topk_indices_buffer = torch.tensor([[0], [1], [-1]])
    before = backing.clone()

    def write_window(cache, slots, attn_metadata):
        wait_window.assert_called_once_with(loop.layer_name)
        save_window.assert_not_called()
        assert cache is window_cache
        assert attn_metadata is window
        torch.testing.assert_close(slots, window.slot_mapping[:2])
        cache[0].view(-1, backing.shape[-1])[slots] = 7

    def write_prolog(hidden, cache, cos, sin, slots, *, attn_metadata, weight_uk, use_indexer):
        assert hidden.shape[0] == cos.shape[0] == sin.shape[0] == 2
        assert weight_uk is impl.kv_reuse_prolog_weight_uk
        assert use_indexer is False
        write_window(cache, slots, attn_metadata)
        return hidden, query, rotary, None

    def write_packed_kv(k_rope, k_latent, scale, cache, slots, attn_metadata):
        write_window(cache, slots, attn_metadata)

    def exec_kv(kv, cos, sin, cache, slots, attn_metadata):
        if mode == "decode-c16":
            write_window(cache, slots, attn_metadata)
        return query, query, query

    impl.exec_kv = Mock(side_effect=exec_kv)
    impl._sfa_preprocess_prolog_v3 = Mock(side_effect=write_prolog)
    impl._store_packed_kv_cache = Mock(side_effect=write_packed_kv)
    loop.attend(hidden_states, main_cache, main, torch.zeros(3, 8))
    assert impl._sfa_preprocess_prolog_v3.call_count == int(use_prolog)
    assert impl._project_native_qkv.call_count == int(not use_prolog)
    assert impl.exec_kv.call_count == int(not use_prolog)
    assert impl._store_packed_kv_cache.call_count == int(not use_prolog and mode != "decode-c16")
    impl._on_query_ready.assert_not_called()
    impl._on_kv_cache_written.assert_not_called()
    if fused:
        attention_update.assert_not_called()
        torch_banks.assert_not_called()
        tilelang.assert_called_once()
        args, kwargs = tilelang.call_args
        assert args[2] is main_cache and args[3] is window_cache
        torch.testing.assert_close(args[4], impl.topk_indices_buffer[:2])
        assert args[5] is main.block_table and kwargs["local_block_table"] is window.block_table
        assert kwargs["quant_block_size"] == impl.sfa_qsfa_tile_size
    else:
        tilelang.assert_not_called()
        torch_banks.assert_called_once()
        args, kwargs = torch_banks.call_args
        assert args[2] is main_cache and args[3] is window_cache
        torch.testing.assert_close(args[4], impl.topk_indices_buffer[:2])
        assert args[5] is main.block_table and kwargs["local_block_table"] is window.block_table
        assert kwargs["separate_banks"]
        assert kwargs["quant_block_size"] == (None if mode == "decode-c16" else impl.sfa_qsfa_tile_size)
    torch.testing.assert_close(impl._v_up_proj.call_args.args[0], query + 4)
    save_window.assert_called_once()
    saved_name, saved_cache = save_window.call_args.args
    assert saved_name == loop.layer_name and saved_cache[0] is window_cache[0]
    before[2, :2].fill_(7)
    if use_prolog and mode == "pcp-prefill":
        before[2, 2].fill_(9)
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


@pytest.mark.parametrize("pcp_enabled", [False, True])
@pytest.mark.parametrize("global_prefill", [False, True])
@pytest.mark.parametrize(
    "state,decode_tokens",
    [
        (AscendAttentionState.PrefillNoCache, 0),
        (AscendAttentionState.PrefillCacheHit, 0),
        (AscendAttentionState.ChunkedPrefill, 0),
        (AscendAttentionState.SpecDecoding, 1),
        (AscendAttentionState.SpecDecoding, 2),
        (AscendAttentionState.DecodeOnly, 2),
    ],
)
def test_two_bank_fusion_accepts_pcp_prefill_metadata(monkeypatch, pcp_enabled, global_prefill, state, decode_tokens):
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    cache = SimpleNamespace(impl=SimpleNamespace(enable_sparse_sfa_c8=True, pcp_enabled=pcp_enabled))
    metadata = SimpleNamespace(
        attn_state=state,
        num_actual_tokens=2,
        num_decode_tokens=decode_tokens,
        pcp_has_global_prefill=global_prefill,
    )
    query = torch.empty(2, 1, 512, dtype=torch.bfloat16)
    rotary = torch.empty(2, 1, 64, dtype=torch.bfloat16)
    assert loop_module.LoopKVCache._use_fused_attention(cache, metadata, query, rotary)


@pytest.mark.parametrize("actual_tokens,input_tokens", [(2, 4), (0, 4), (0, 0)])
def test_pcp_loop_second_pass_orders_history_and_weight_gathers(monkeypatch, actual_tokens, input_tokens):
    events = []
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.pcp_enabled = True
    impl.is_pcp_decode_sharded = False
    impl.dcp_group = object()
    impl.qk_rope_head_dim = 64
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.sfa_qsfa_tile_size = 128
    impl.topk_indices_buffer = torch.zeros(4, 1, dtype=torch.int32)
    impl._parallel_o_proj = SimpleNamespace(uses_full_weight=True, all_gather_weights=lambda: events.append("weights"))
    impl._prefetch_o_proj_in_preprocess = Mock()
    impl._get_sfa_kv_slot_mapping = Mock(return_value=torch.arange(4))
    query = torch.ones(4, 1, 4)
    impl.preprocess_kv_reuse = Mock(return_value=(query, query))
    impl._v_up_proj = lambda value: value.flatten(1)

    def project(value, output):
        events.append("project")
        output.copy_(value)

    def gather(value, *, dim, split_sizes):
        events.append("history")
        handle = SimpleNamespace(wait=lambda: events.append("wait"))
        return DCPGatherContext(value, handle, None, split_sizes)

    impl._finalize_o_proj = project
    impl._start_dcp_gather = gather
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    cache.kv_cache = (torch.empty(1),)
    main_cache = (torch.arange(8).view(2, 4),)
    metadata = AscendSFADCPMetadata.__new__(AscendSFADCPMetadata)
    metadata.num_actual_tokens = actual_tokens
    metadata.num_input_tokens = input_tokens
    metadata.pcp_has_global_prefill = metadata.uses_pcp_sharded_layout = True
    metadata.num_prefills = int(actual_tokens > 0)
    metadata.catlass_csa_batch = None
    metadata.cos = metadata.sin = torch.ones(4, 1, 1, 4)
    metadata.dcp_context = SimpleNamespace(
        kv_gather_block_ids=torch.tensor([1]), kv_gather_block_table=torch.tensor([[0]]), gather_context=None
    )
    window = SimpleNamespace()
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": window}))

    def attend(impl, q, rope, kv_cache, meta, local_meta):
        (history,) = impl._finish_dcp_kv_gather(kv_cache, meta)
        torch.testing.assert_close(history, main_cache[0][1:])
        events.append("attention")
        return q

    monkeypatch.setattr(cache, "_attend_dcp", attend)
    output = cache.attend(torch.zeros(4, 4), main_cache, metadata, torch.empty(4, 4))
    impl._prefetch_o_proj_in_preprocess.assert_not_called()
    if input_tokens:
        expected = ["history", "wait", "weights"]
        if actual_tokens:
            expected.append("attention")
        assert events == [*expected, "project"]
    else:
        assert events == []
        impl.preprocess_kv_reuse.assert_not_called()
    assert metadata.dcp_context.gather_context is None
    torch.testing.assert_close(output[actual_tokens:], torch.zeros_like(output[actual_tokens:]))


@pytest.mark.parametrize("actual_tokens", [0, 3])
def test_pcp_loop_preserves_absolute_positions_and_empty_rank_cache_work(monkeypatch, actual_tokens):
    query = torch.zeros(4, 64, 512, dtype=torch.bfloat16)
    rotary = torch.zeros(4, 64, 64, dtype=torch.bfloat16)
    main_cache = (torch.empty(1, 128, 1, 656, dtype=torch.float8_e4m3fn),)
    window_cache = (torch.empty_like(main_cache[0]),)
    slots = torch.tensor([0, 1, 2, -1])
    window = SimpleNamespace(block_table=torch.tensor([[0]]))
    metadata = SimpleNamespace(
        num_actual_tokens=actual_tokens,
        num_input_tokens=4,
        num_decode_tokens=0,
        num_prefills=1,
        uses_pcp_sharded_layout=True,
        pcp_has_global_prefill=True,
        positions=torch.tensor([3, 7, 8, 0]),
        query_start_loc=torch.tensor([0, actual_tokens]),
        seq_lens=torch.tensor([9]),
        block_table=torch.tensor([[0]]),
        cos=torch.ones(4, 1, 1, 64),
        sin=torch.zeros(4, 1, 1, 64),
    )
    impl = SimpleNamespace(
        pcp_enabled=True,
        is_pcp_decode_sharded=True,
        enable_sparse_sfa_c8=True,
        uses_packed_sfa_main_cache=True,
        sfa_qsfa_tile_size=128,
        scale=0.0625,
        topk_indices_buffer=torch.zeros(4, 1, 2048, dtype=torch.int32),
        _get_sfa_kv_slot_mapping=Mock(return_value=slots),
        preprocess_kv_reuse=Mock(return_value=(query, rotary)),
        _prefetch_o_proj_in_preprocess=Mock(),
        _prefetch_o_proj_before_attention=Mock(),
        _v_up_proj=Mock(),
        _finalize_o_proj=Mock(),
    )
    source = Mock(impl=impl)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = loop_module.LoopKVCache(source, "loop", 128, config)
    cache.kv_cache = window_cache
    fused = Mock(return_value=query[:actual_tokens] + 1)
    monkeypatch.setattr(tilelang_module, "two_bank_mla_tilelang", fused)
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": window}))
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=True)),
    )
    cache.attend(torch.zeros(4, 8), main_cache, metadata, torch.empty(4, 8))
    impl._get_sfa_kv_slot_mapping.assert_called_once_with(window)
    impl._prefetch_o_proj_in_preprocess.assert_called_once_with()
    impl._prefetch_o_proj_before_attention.assert_not_called()
    assert impl.preprocess_kv_reuse.call_args.kwargs["slot_mapping"] is slots
    assert impl.preprocess_kv_reuse.call_args.kwargs["target_cache"] is window_cache
    if actual_tokens:
        assert fused.call_args.kwargs["query_positions"].data_ptr() == metadata.positions.data_ptr()
        torch.testing.assert_close(fused.call_args.kwargs["query_positions"], torch.tensor([3, 7, 8]))
    else:
        fused.assert_not_called()
    latent = impl._v_up_proj.call_args.args[0]
    assert latent.shape == query.shape
    torch.testing.assert_close(latent[actual_tokens:], torch.zeros_like(query[actual_tokens:]))


@pytest.mark.parametrize("window", [1, 3, 128])
@pytest.mark.parametrize("separate_banks", [False, True])
def test_two_bank_matches_concatenated_attention_with_ragged_paged_history(window, separate_banks, attention_update):
    torch.manual_seed(17)
    page_size, latent_dim, rope_dim, heads = 4, 8, 4, 2
    first = tuple(torch.randn(7, page_size, 1, dim) for dim in (latent_dim, rope_dim))
    local = tuple(torch.randn_like(value) for value in first)
    first_before = tuple(value.clone() for value in first)
    block_table = torch.tensor([[4, 1, 6], [3, 5, 2]])
    local_table = torch.tensor([[1, 6, 4], [5, 2, 3]])
    starts = torch.tensor([0, 3, 4])
    lengths = torch.tensor([7, 10])
    q_latent = torch.randn(4, heads, latent_dim)
    q_rope = torch.randn(4, heads, rope_dim)
    indices = torch.tensor([[[0, 4, -1, 6]], [[1, 5, 6, -1]], [[0, 6, 2, -1]], [[9, 3, 1, -1]]])
    expected = []
    for token, (request, position) in enumerate([(0, 4), (0, 5), (0, 6), (1, 9)]):
        keys, values = [], []
        sparse_positions = [value for value in indices[token].flatten().tolist() if 0 <= value <= position]
        local_positions = list(range(max(0, position - window + 1), position + 1))
        for bank, positions, table in ((first, sparse_positions, block_table), (local, local_positions, local_table)):
            for logical_position in positions:
                page = table[request, logical_position // page_size]
                offset = logical_position % page_size
                latent, rope = (component[page, offset, 0] for component in bank)
                keys.append(torch.cat((latent, rope)))
                values.append(latent)
        query = torch.cat((q_latent[token], q_rope[token]), dim=-1)
        scores = query @ torch.stack(keys).T * 0.3
        expected.append(scores.softmax(-1) @ torch.stack(values))
    result = two_bank_mla(
        q_latent,
        q_rope,
        first,
        local,
        indices,
        block_table,
        starts,
        lengths,
        window,
        0.3,
        local_block_table=local_table,
        separate_banks=separate_banks,
    )
    torch.testing.assert_close(result, torch.stack(expected))
    for actual, original in zip(first, first_before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_overlap_preserves_both_representations_and_excludes_future():
    first = (torch.tensor([[[[2.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    local = (torch.tensor([[[[6.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    result = two_bank_mla(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        first,
        local,
        torch.tensor([[[0, 1, -1]]]),
        torch.tensor([[0]]),
        torch.tensor([0, 1]),
        torch.tensor([1]),
        128,
        1.0,
    )
    torch.testing.assert_close(result, torch.tensor([[[4.0]]]))


def test_packed_fp8_banks_match_dense_reference_across_query_tiles():
    torch.manual_seed(23)
    tokens = 67
    shape = (9, 8, 1)
    q_latent = torch.randn(tokens, 2, 8, dtype=torch.bfloat16)
    q_rope = torch.randn(tokens, 2, 4, dtype=torch.bfloat16)
    banks = []
    packed_banks = []
    for _ in range(2):
        latent = (torch.randn(*shape, 8) * 3).to(torch.float8_e4m3fn)
        rope = torch.randn(*shape, 4, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        packed = torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
        packed_banks.append((packed.view(torch.float8_e4m3fn),))
        banks.append(((latent.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2), rope))
    indices = torch.stack((torch.zeros(tokens, dtype=torch.int32), torch.arange(tokens, dtype=torch.int32)), dim=1)
    tables = torch.arange(9, dtype=torch.int32)[None, :]
    starts = torch.tensor([0, tokens], dtype=torch.int32)
    lengths = torch.tensor([tokens], dtype=torch.int32)
    expected = two_bank_mla(q_latent, q_rope, *banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1))
    actual = two_bank_mla(
        q_latent, q_rope, *packed_banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1), quant_block_size=4
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_split_lse_merge_matches_union(attention_update):
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = loop_module._merge_bank_lse(
        left.softmax(-1) @ values[:4], left.logsumexp(-1), right.softmax(-1) @ values[4:], right.logsumexp(-1)
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_split_lse_treats_empty_banks_and_padded_rows_as_absent(attention_update):
    main = (torch.tensor([2.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    local = (torch.tensor([6.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    merged = two_bank_mla(
        torch.zeros(3, 1, 1, dtype=torch.bfloat16),
        torch.empty(3, 1, 0, dtype=torch.bfloat16),
        (*main, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        (*local, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        torch.tensor([[0, 1], [-1, -1], [-1, -1]]),
        torch.tensor([[0], [0], [0]]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([1, 1, 0]),
        2,
        1.0,
        separate_banks=True,
    )
    torch.testing.assert_close(merged.flatten(), torch.tensor([4, 6, 0], dtype=torch.bfloat16))


def test_dcp_bank_merge_matches_union():
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = loop_module.merge_bank_attention(
        left.softmax(-1) @ values[:4],
        left.logsumexp(-1, keepdim=True),
        right.softmax(-1) @ values[4:],
        right.logsumexp(-1, keepdim=True),
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_dcp_bank_merge_handles_empty_graph_rows():
    indexed = torch.tensor([2, torch.nan, torch.nan], dtype=torch.bfloat16).view(3, 1, 1)
    window = torch.tensor([torch.nan, 6, torch.nan], dtype=torch.bfloat16).view(3, 1, 1)
    indexed_lse = torch.tensor([0, -torch.inf, -torch.inf]).view(3, 1, 1)
    window_lse = torch.tensor([-torch.inf, 0, -torch.inf]).view(3, 1, 1)
    merged = loop_module.merge_bank_attention(indexed, indexed_lse, window, window_lse)
    torch.testing.assert_close(merged.flatten(), torch.tensor([2, 6, 0], dtype=torch.bfloat16))


def test_empty_queries():
    q = torch.empty(0, 2, 8)
    bank = (torch.empty(0, 4, 1, 8), torch.empty(0, 4, 1, 4))
    result = two_bank_mla(
        q,
        torch.empty(0, 2, 4),
        bank,
        bank,
        torch.empty(0, 1, 4, dtype=torch.int32),
        torch.empty(0, 0, dtype=torch.int32),
        torch.tensor([0]),
        torch.tensor([]),
        128,
        1.0,
    )
    assert result.shape == q.shape


def test_gate_uses_pass_input_and_independent_parameters():
    gate = DampGate(4)
    other = DampGate(4)
    with torch.no_grad():
        gate.proj.weight.zero_()
        gate.proj.bias.zero_()
    inputs = torch.randn(3, 4)
    candidate = torch.randn(3, 4)
    torch.testing.assert_close(gate(inputs, candidate), (inputs + candidate) / 2)
    assert gate.proj.weight.data_ptr() != other.proj.weight.data_ptr()


@pytest.mark.parametrize("start,end,window", [(-1, 4, 128), (2, 2, 128), (2, 7, 128), (2, 4, 0), (True, 4, 128)])
def test_invalid_loop_config(start, end, window):
    config = SimpleNamespace(
        glm54_dummy=True, loop_start_layer=start, loop_end_layer=end, loop_window_size=window, num_hidden_layers=6
    )
    with pytest.raises(ValueError):
        LoopConfig.from_hf_config(config)


def test_checkpoint_requires_loop_layout():
    with pytest.raises(ValueError, match="loop regions"):
        LoopConfig.from_hf_config(SimpleNamespace(glm54_dummy=False))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gate_matches_checkpoint_formula_with_bias_and_dtype_epsilon(dtype):
    torch.manual_seed(41)
    gate = DampGate(8).to(dtype=dtype)
    inputs = torch.randn(3, 8, dtype=dtype) * 0.01
    candidate = torch.randn_like(inputs)
    normalized = torch.nn.functional.rms_norm(inputs, (8,))
    beta = torch.nn.functional.linear(normalized, gate.proj.weight, gate.proj.bias).sigmoid()
    expected = inputs + beta * (candidate - inputs)
    torch.testing.assert_close(gate(inputs, candidate), expected, rtol=0, atol=0)
    assert set(gate.state_dict()) == {"proj.weight", "proj.bias"}


def test_physical_loop_layout_from_full_checkpoint():
    config = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_coda_layers=24,
        loop_cycles=2,
        loop_swa_window=128,
        num_hidden_layers=78,
    )
    assert LoopConfig.from_hf_config(config) == LoopConfig(26, 54, 128)
    config.loop_cycles = 3
    assert LoopConfig.from_hf_config(config) == LoopConfig(26, 54, 128, cycles=3)
    config.loop_cycles = 1
    with pytest.raises(ValueError, match="at least two loop cycles"):
        LoopConfig.from_hf_config(config)


def test_mrope_matches_ascend_rotary_layout_and_reduces_to_text_rope():
    expected_axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    assert mrope_axis_map([8, 12, 12]) == expected_axes
    axes = torch.tensor(expected_axes)
    frequency = 8000000 ** (-torch.arange(0, 64, 2).float() / 64)
    positions = torch.tensor([[3, 4], [7, 9], [11, 15]])
    cos, sin = interleaved_rope(positions, frequency, axes, torch.float32)
    expected_angles = torch.stack([positions[axis] * frequency[column] for column, axis in enumerate(axes)], dim=1)
    torch.testing.assert_close(cos[:, 0, 0, :32], expected_angles.cos())
    torch.testing.assert_close(sin[:, 0, 0, :32], expected_angles.sin())
    torch.testing.assert_close(cos[..., :32], cos[..., 32:])
    torch.testing.assert_close(sin[..., :32], sin[..., 32:])
    text_cos, text_sin = interleaved_rope(positions[0], frequency, axes, torch.float32)
    text_angles = positions[0, :, None] * frequency
    torch.testing.assert_close(text_cos[:, 0, 0, :32], text_angles.cos())
    torch.testing.assert_close(text_sin[:, 0, 0, :32], text_angles.sin())
    torch.testing.assert_close(text_cos[..., :32], text_cos[..., 32:])
    torch.testing.assert_close(text_sin[..., :32], text_sin[..., 32:])


def tilelang_inputs():
    q = torch.empty(1, 2, 8, dtype=torch.bfloat16)
    rope = torch.empty(1, 2, 4, dtype=torch.bfloat16)
    bank = tuple(torch.empty(1, 4, 1, dim, dtype=q.dtype) for dim in (8, 4))
    return [
        q,
        rope,
        bank,
        bank,
        torch.tensor([[[0, -1]]], dtype=torch.int32),
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        3,
        0.3,
    ]


@pytest.mark.parametrize(
    "argument,replacement,match",
    [
        (0, torch.empty(1, 8), "queries"),
        (1, torch.empty(1, 3, 4), "queries"),
        (4, torch.empty(1, 2, 3, dtype=torch.int32), "singleton"),
        (4, torch.empty(2, 3, dtype=torch.int32), "one row"),
        (4, torch.zeros(1, 1, 2), "metadata"),
        (5, torch.empty(1, 0, dtype=torch.int32), "block tables"),
        (6, torch.tensor([0], dtype=torch.int32), "query_start_loc"),
        (8, 0, "window"),
        (8, True, "window"),
        (9, float("nan"), "scale"),
    ],
)
def test_tilelang_rejects_invalid_contract_before_importing_compiler(argument, replacement, match):
    inputs = tilelang_inputs()
    inputs[argument] = replacement
    with pytest.raises(ValueError, match=match):
        two_bank_mla_tilelang(*inputs)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_tilelang_accepts_packed_physical_history_on_host(dtype):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(4, 1, 1, 20, dtype=dtype),)
    inputs[3] = (torch.empty(1, 4, 1, 20, dtype=dtype),)
    inputs[2] = (inputs[2][0].expand(-1, 4, -1, -1),)
    with pytest.raises(ValueError, match="Ascend 950"):
        two_bank_mla_tilelang(*inputs, quant_block_size=8)


def test_scaled_window_table_cache_lifetime():
    table = torch.tensor([[4, 3]], dtype=torch.int32)
    step = {}
    scaled = c8.scaled_window_table(table, 2, step)
    assert scaled.tolist() == [[8, 6]]
    assert c8.scaled_window_table(table[:], 2, step) is scaled
    assert c8.scaled_window_table(table, 3, step).tolist() == [[12, 9]]
    assert c8.scaled_window_table(table, 2, {}) is not scaled


def test_tilelang_requires_npu_for_nonempty_inputs():
    with pytest.raises(ValueError, match="Ascend 950"):
        two_bank_mla_tilelang(*tilelang_inputs())


@pytest.mark.parametrize("positions", [torch.tensor([[0]]), torch.tensor([0.0])])
def test_tilelang_rejects_invalid_absolute_positions(positions):
    with pytest.raises(ValueError, match="query_positions"):
        two_bank_mla_tilelang(*tilelang_inputs(), query_positions=positions)


def test_tilelang_empty_input_requires_no_compiler_or_device():
    inputs = tilelang_inputs()
    inputs[0] = inputs[0][:0]
    inputs[1] = inputs[1][:0]
    inputs[4] = inputs[4][:0]
    inputs[5] = inputs[5][:0, :0]
    inputs[6] = torch.tensor([0], dtype=torch.int32)
    inputs[7] = inputs[7][:0]
    output = two_bank_mla_tilelang(*inputs)
    assert output.shape == inputs[0].shape
    assert output.dtype == inputs[0].dtype


@pytest.mark.parametrize("padding_request", [False, True])
@pytest.mark.parametrize("heads,storage_dtype", [(64, torch.float8_e4m3fn), (8, torch.float8_e4m3fn), (64, torch.int8)])
def test_tilelang_masks_pcp_graph_padding_with_zero_positions(padding_request, heads, storage_dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    pytest.importorskip("tilelang")
    query = torch.zeros(32, heads, 512, device="npu", dtype=torch.bfloat16)
    rope = query[:, :, :64].contiguous()
    scales = torch.ones(1, 128, 1, 4, device="npu", dtype=torch.float32)
    key_rope = torch.zeros(1, 128, 1, 64, device="npu", dtype=torch.bfloat16)

    def bank(value):
        payload = torch.full((1, 128, 1, 512), value, device="npu", dtype=torch.bfloat16).to(storage_dtype)
        return (
            torch.cat((payload.view(torch.uint8), key_rope.view(torch.uint8), scales.view(torch.uint8)), -1).view(
                storage_dtype
            ),
        )

    global_cache, local_cache = bank(1), bank(2)
    indices = torch.zeros(32, 1, 2048, device="npu", dtype=torch.int32)
    starts = torch.tensor([0, 1, 32] if padding_request else [0, 1], device="npu", dtype=torch.int32)
    lengths = torch.tensor([1, 0] if padding_request else [1], device="npu", dtype=torch.int32)
    table = torch.zeros(lengths.numel(), 1, device="npu", dtype=torch.int32)
    positions = torch.zeros(32, device="npu", dtype=torch.int64)

    def attend():
        return two_bank_mla_tilelang(
            query,
            rope,
            global_cache,
            local_cache,
            indices,
            table,
            starts,
            lengths,
            128,
            0.0625,
            quant_block_size=128,
            query_positions=positions,
        )

    expected = torch.zeros_like(query)
    expected[0].fill_(1)
    torch.testing.assert_close(attend(), expected, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = attend()
    if padding_request:
        lengths[1] = 31
        positions[1:] = torch.arange(31, device="npu")
        window_count = (positions.float() + 1)[:, None, None]
        expected = ((2048 + 2 * window_count) / (2048 + window_count)).to(query.dtype).expand_as(query)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        lengths[1] = 0
        expected = torch.zeros_like(query)
        expected[0].fill_(1)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("storage_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("packed_banks", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("rope_dim", [0, 4])
def test_independent_c8_banks_match_dequantized_reference(storage_dtype, packed_banks, rope_dim):
    torch.manual_seed(43)
    shape = (2, 3, 1)
    dense, caches = [], []
    for packed in packed_banks:
        payload = torch.randint(-7, 8, (*shape, 8)).to(storage_dtype)
        rope = torch.randn(*shape, rope_dim, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        latent = (payload.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2)
        dense.append((latent, rope))
        if packed:
            raw = torch.cat((payload.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
            caches.append((raw.view(storage_dtype),))
        else:
            caches.append(dense[-1])
    q = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    qr = torch.randn(2, 3, rope_dim, dtype=torch.bfloat16)
    metadata = (
        torch.tensor([[0, 3, -1], [1, 4, -1]], dtype=torch.int32),
        torch.tensor([[1, 0]], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        3,
        0.2,
        torch.tensor([[0, 1]], dtype=torch.int32),
    )
    expected = two_bank_mla(q, qr, *dense, *metadata)
    actual = two_bank_mla(q, qr, *caches, *metadata, quant_block_size=4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("block_size", [None, 0, -1, 3, True])
def test_tilelang_rejects_invalid_c8_blocks(block_size):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(1, 4, 1, 24, dtype=torch.int8),)
    with pytest.raises(ValueError, match="quant_block_size"):
        two_bank_mla_tilelang(*inputs, quant_block_size=block_size)


@pytest.mark.parametrize("channels,dtype", [(23, torch.int8), (24, torch.uint8)])
def test_tilelang_rejects_incompatible_packed_cache(channels, dtype):
    inputs = tilelang_inputs()
    inputs[2] = (torch.empty(1, 4, 1, channels, dtype=dtype),)
    with pytest.raises(ValueError, match="native packed SFA"):
        two_bank_mla_tilelang(*inputs, quant_block_size=4)


def test_tilelang_empty_c8_nope_requires_no_compiler():
    inputs = tilelang_inputs()
    inputs[0] = torch.empty(0, 129, 512, dtype=torch.bfloat16)
    inputs[1] = torch.empty(0, 129, 0, dtype=torch.bfloat16)
    inputs[2] = inputs[3] = (torch.empty(0, 7, 1, 528, dtype=torch.int8),)
    inputs[4] = inputs[4][:0]
    inputs[5] = inputs[5][:0, :0]
    inputs[6] = torch.tensor([0], dtype=torch.int32)
    inputs[7] = inputs[7][:0]
    assert two_bank_mla_tilelang(*inputs, quant_block_size=128).shape == inputs[0].shape


@pytest.mark.parametrize("packed", [False, True])
def test_split_workspace_is_bounded_independently_of_prefill_size(packed):
    for tokens in (1, 2, 3, 17, 31, 32, 33, 129, 8193):
        for heads in (1, 8, 16, 17, 31, 33, 65, 129, 496, 512, 513):
            for topk, window in ((0, 1), (33, 127), (2048, 128), (2049, 129)):
                splits = select_split_count(tokens, heads, topk, window, packed)
                assert 1 <= splits <= 32
                if splits > 1:
                    assert tokens * splits * heads * (512 + 2) * 4 < 2 * 1024**2


@pytest.mark.parametrize(
    "tokens,packed,expected",
    [(1, True, 32), (3, True, 8), (15, True, 2), (16, True, 2), (33, True, 1), (1, False, 17)],
)
def test_split_variants_reuse_regular_batch_kernels(tokens, packed, expected):
    assert select_split_count(tokens, 8, 2048, 128, packed) == expected


@pytest.mark.parametrize(
    "tokens,heads,both_packed,expected",
    [(1, 64, True, 16), (16, 8, True, 16), (16, 64, True, 32), (256, 64, False, 16), (256, 64, True, 32)],
)
def test_wide_head_tiles_preserve_small_decode_and_split_workspace(tokens, heads, both_packed, expected):
    assert select_head_tile(tokens, heads, both_packed) == expected
    if expected == 32:
        assert select_split_count(tokens, heads, 2048, 128, True) == 1


@pytest.mark.parametrize(
    "heads,latent_dim,rope_dim,dtype,layout,expected",
    [
        (64, 512, 64, torch.bfloat16, "dense", True),
        (96, 128, 128, torch.bfloat16, "dense", True),
        (65, 512, 64, torch.bfloat16, "dense", False),
        (64, 511, 64, torch.bfloat16, "dense", False),
        (64, 512, 0, torch.bfloat16, "dense", False),
        (64, 512, 64, torch.float16, "dense", False),
        (64, 512, 64, torch.bfloat16, "channels", False),
        (64, 512, 64, torch.bfloat16, "heads", False),
        (64, 512, 64, torch.bfloat16, "tokens", False),
        (64, 512, 64, torch.bfloat16, "broadcast", False),
        (64, 512, 64, torch.bfloat16, "offset", False),
    ],
)
def test_pipelined_c8_requires_aligned_query_dma(heads, latent_dim, rope_dim, dtype, layout, expected):
    q = torch.empty(33, heads, latent_dim, dtype=dtype)
    qr = torch.empty(33, heads, rope_dim, dtype=dtype)
    if layout == "channels":
        q = torch.empty(33, heads, latent_dim * 2, dtype=dtype)[..., ::2]
    elif layout == "heads":
        q = torch.empty(33, heads, latent_dim + 1, dtype=dtype)[..., :latent_dim]
    elif layout == "tokens":
        q = torch.empty(33 * (heads * latent_dim + 1), dtype=dtype).as_strided(
            (33, heads, latent_dim), (heads * latent_dim + 1, latent_dim, 1)
        )
    elif layout == "broadcast":
        q = q[:, :1].expand(-1, heads, -1)
    elif layout == "offset":
        q = torch.empty(33, heads, latent_dim + 16, dtype=dtype)[..., 1 : latent_dim + 1]
    assert _use_pipelined_c8(q, qr, 32, 1, ("fp8", "int8"), (True, True), 128) == expected
    assert not _use_pipelined_c8(q, qr, 16, 2, ("fp8", "int8"), (True, True), 128)
    assert not _use_pipelined_c8(q, qr, 32, 1, ("fp8", "c16"), (True, True), 128)
    assert not _use_pipelined_c8(q, qr, 32, 1, ("fp8", "int8"), (True, False), 128)
