# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_glm54_model import config

from vllm_ascend.attention import sfa_v1
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFADCPMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.config import LoopConfig, validate_glm54_config
from vllm_ascend.models.glm54.loop import LoopKVCache


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_dp8_allows_decode_context_parallelism_with_expert_parallel(dcp_size):
    value = config()
    value.parallel_config.data_parallel_size = 8
    value.parallel_config.tensor_parallel_size = 8
    value.parallel_config.decode_context_parallel_size = dcp_size
    value.parallel_config.enable_expert_parallel = True
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)


@pytest.mark.parametrize(("tp", "pcp", "dcp"), [(1, 8, 1), (1, 8, 8), (2, 2, 2), (2, 2, 4)])
def test_pcp_dp2_config_allows_sfa_topologies_and_keeps_pp_guard(tp, pcp, dcp):
    value = config()
    value.parallel_config.tensor_parallel_size = tp
    value.parallel_config.prefill_context_parallel_size = pcp
    value.parallel_config.decode_context_parallel_size = dcp
    value.parallel_config.data_parallel_size = 2
    assert validate_glm54_config(value) == LoopConfig(2, 4, 128)
    value.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="PP=1"):
        validate_glm54_config(value)


@pytest.mark.parametrize(("num_actual", "prefill"), [(2, True), (0, True), (2, False)])
def test_stacked_loop_uses_window_slots_and_gathers_main_history(monkeypatch, num_actual, prefill):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl.pcp_enabled, impl.is_pcp_decode_sharded = True, False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.qk_rope_head_dim = 2
    impl.kv_reuse_prolog_weight_uk = None
    impl.topk_indices_buffer = torch.zeros(2, 1, dtype=torch.int32)
    hidden = torch.ones(2, 4)
    query = hidden.view(2, 1, 4)
    impl._project_native_qkv = Mock(return_value=(hidden, hidden))
    impl._q_proj_and_k_up_proj = Mock(return_value=(query, query))
    impl.rope_single = Mock(return_value=query)
    impl._exec_kv_local = Mock(return_value=(None, None))
    operations = []
    projection = Mock(uses_full_weight=prefill)
    projection.batch.return_value = nullcontext()
    projection.all_gather_weights.side_effect = lambda: operations.append("weight")
    impl._parallel_o_proj = projection
    impl._v_up_proj = lambda value: value.flatten(1)
    impl._finalize_o_proj = lambda value, out: out.copy_(value)

    def start_history(cache, metadata):
        operations.append("history")
        metadata.dcp_context.gather_context = Mock()
        metadata.dcp_context.gather_context.wait.side_effect = lambda: operations.append("wait")

    impl._record_dcp_kv_gather_context = Mock(side_effect=start_history)
    main_cache = (torch.empty(1),)
    source = Mock(impl=impl, layer_name="main", kv_cache=main_cache)
    cache = LoopKVCache(
        source, "window", 128, SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    )
    cache.kv_cache = (torch.empty(1),)
    main = AscendSFADCPMetadata.__new__(AscendSFADCPMetadata)
    main.num_actual_tokens, main.num_input_tokens = num_actual, 2
    main.uses_pcp_sharded_layout = True
    main.num_prefills = int(prefill and num_actual > 0)
    main.pcp_has_global_prefill = prefill
    main.catlass_csa_batch = None
    main.dcp_context = SimpleNamespace(kv_gather_block_ids=torch.tensor([1]) if prefill else None)
    # Mixed step: decode row 0 is replicated, the two prefill rows have different owners.
    slots = torch.tensor([8, 11, -1, 15] if num_actual else [-1, -1, 11, 15])
    window = AscendSFAMetadata.__new__(AscendSFAMetadata)
    window.slot_mapping, window.pcp_slot_mapping = slots[:2], slots
    window.num_input_tokens = 2
    window.num_decode_tokens = min(num_actual, 1) if prefill else 2
    window.uses_pcp_sharded_layout = True
    window.num_prefills, window.pcp_has_global_prefill = main.num_prefills, prefill
    window.cos = window.sin = hidden
    context = SimpleNamespace(attn_metadata={"main": main, "window": window})
    monkeypatch.setattr(loop_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(sfa_v1, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(sfa_v1, "all_gather_async", lambda value, _: (torch.cat([value, value]), None))
    attend = Mock(return_value=query)
    monkeypatch.setattr(cache, "_attend_dcp", attend)
    output = torch.empty_like(hidden)
    cache.impl.forward("window", hidden, cache.kv_cache, window, output)
    projection.batch.assert_called_once_with(needs_global_metadata=prefill, has_prefill=prefill)
    assert operations == (["history", "wait", "weight"] if prefill else [])
    _, _, _, written_cache, written_slots, written_metadata = impl._exec_kv_local.call_args.args
    assert written_cache is cache.kv_cache and written_metadata is window
    expected_slots = slots[[0, 1, 3]] if prefill and num_actual else slots
    torch.testing.assert_close(written_slots, expected_slots if prefill else slots[:2])
    if prefill:
        impl._record_dcp_kv_gather_context.assert_called_once()
        assert impl._record_dcp_kv_gather_context.call_args.args[0] is main_cache
    else:
        impl._record_dcp_kv_gather_context.assert_not_called()
    if num_actual:
        attend.assert_called_once()
        assert attend.call_args.args[3] is main_cache
        assert attend.call_args.args[4].dcp_context is main.dcp_context
        assert attend.call_args.args[5] is window
    else:
        attend.assert_not_called()
    torch.testing.assert_close(output, hidden if num_actual else torch.zeros_like(hidden))


def test_loop_prolog_gathers_window_kv_with_window_slot_mapping():
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.pcp_enabled = True
    impl.is_pcp_decode_sharded = True
    impl.kv_reuse_prolog_weight_uk = torch.empty(1)
    hidden = torch.randn(4, 8)
    window = (torch.empty(3, 4, 1, 8),)
    metadata = SimpleNamespace(
        uses_pcp_sharded_layout=True,
        pcp_prolog_local_slots=torch.tensor([8, 9, -1, -1]),
    )
    impl._sfa_preprocess_prolog_v3 = Mock(return_value=(None, hidden, hidden, None))
    impl._sync_pcp_kv_cache = Mock()
    impl.preprocess_kv_reuse(
        hidden, hidden, hidden, target_cache=window, slot_mapping=torch.arange(32), attn_metadata=metadata
    )
    args = impl._sfa_preprocess_prolog_v3.call_args.args
    assert args[1] is window and args[4] is metadata.pcp_prolog_local_slots
    impl._sync_pcp_kv_cache.assert_called_once_with(window, metadata)


def test_empty_pcp_rank_still_gathers_window_kv_and_projects_output(monkeypatch):
    impl = SimpleNamespace(pcp_enabled=True, is_pcp_decode_sharded=True)
    impl._get_sfa_kv_slot_mapping = Mock(return_value=torch.arange(32))
    impl.preprocess_kv_reuse = Mock(return_value=(torch.zeros(4, 2, 8), torch.zeros(4, 2, 4)))
    impl._prefetch_o_proj_in_preprocess = Mock()
    impl._prefetch_o_proj_before_attention = Mock()
    impl._v_up_proj = Mock(side_effect=lambda value: value.flatten(1))
    impl._finalize_o_proj = Mock(side_effect=lambda value, output: output.copy_(value))
    source = Mock(impl=impl)
    value = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = LoopKVCache(source, "loop", 128, value)
    cache.kv_cache = (torch.empty(3, 4, 1, 8),)
    metadata = SimpleNamespace(
        num_actual_tokens=0,
        num_input_tokens=4,
        uses_pcp_sharded_layout=True,
        cos=torch.ones(4, 1, 1, 4),
        sin=torch.zeros(4, 1, 1, 4),
    )
    window_metadata = object()
    monkeypatch.setattr(
        loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop": window_metadata})
    )
    output = torch.full((4, 16), float("nan"))
    cache.attend(torch.zeros(4, 16), (), metadata, output)
    impl.preprocess_kv_reuse.assert_called_once()
    assert impl.preprocess_kv_reuse.call_args.kwargs["target_cache"] is cache.kv_cache
    impl._finalize_o_proj.assert_called_once()
    torch.testing.assert_close(output, torch.zeros_like(output))
