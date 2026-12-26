# SPDX-License-Identifier: Apache-2.0

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.models.test_glm54_model import config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import attention as attention_module
from vllm_ascend.models.glm54 import config as config_module
from vllm_ascend.models.glm54 import loop as loop_module
from vllm_ascend.models.glm54.attention import _merge_banks


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_int8_config_accepts_standard_devices(monkeypatch, device_type):
    monkeypatch.setattr(config_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.model_config.hf_config.kv_lora_rank = 512
    assert config_module.validate_glm54_config(value).window == 128
    value.model_config.hf_config.kv_lora_rank = 256
    with pytest.raises(ValueError, match="latent512/RoPE64"):
        config_module.validate_glm54_config(value)


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType._310P])
def test_int8_config_rejects_other_adaptors(monkeypatch, device_type):
    monkeypatch.setattr(config_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    value = config()
    value.cache_config.cache_dtype = "int8"
    with pytest.raises(ValueError, match="standard device adaptor"):
        config_module.validate_glm54_config(value)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_merge_matches_joint_softmax_with_extreme_scores(dtype):
    torch.manual_seed(37)
    scores = torch.randn(3, 2, 17) * 30
    values = torch.randn(3, 17, 8)
    parts = []
    for selection in (slice(0, 5), slice(5, None)):
        logits = scores[..., selection]
        maximum = logits.amax(-1)
        mass = (logits - maximum.unsqueeze(-1)).exp().sum(-1)
        output = torch.einsum("thk,tkd->thd", logits.softmax(-1), values[:, selection]).to(dtype)
        parts.append((output, maximum.unsqueeze(0), mass.unsqueeze(0)))
    expected = torch.einsum("thk,tkd->thd", scores.softmax(-1), values).to(dtype)
    torch.testing.assert_close(
        _merge_banks(*parts), expected, atol=0.008 if dtype == torch.bfloat16 else 1e-6, rtol=0.01
    )


@pytest.mark.parametrize("empty", [(True, False), (False, True), (True, True)])
def test_merge_empty_banks_cannot_leak_nan(empty):
    parts = []
    for missing in empty:
        parts.append(
            (
                torch.full((2, 3, 8), torch.nan if missing else 7.0),
                torch.full((1, 2, 3), -torch.inf if missing else 1000.0),
                torch.full((1, 2, 3), 0.0 if missing else 128.0),
            )
        )
    expected = torch.full((2, 3, 8), 0.0 if all(empty) else 7.0)
    torch.testing.assert_close(_merge_banks(*parts), expected, rtol=0, atol=0)


def test_float_config_does_not_require_hardware_probe(monkeypatch):
    probe = Mock(side_effect=AssertionError("unexpected hardware probe"))
    monkeypatch.setattr(config_module, "get_current_hardware_profile", probe)
    for dtype in ("auto", "bfloat16", "fp8"):
        value = config()
        value.cache_config.cache_dtype = dtype
        config_module.validate_glm54_config(value)
    probe.assert_not_called()


def test_loop_routes_int8_to_quantized_two_bank_with_independent_window(monkeypatch):
    query = torch.randn(2, 1, 512, dtype=torch.bfloat16)
    rotary = torch.randn(2, 1, 64, dtype=torch.bfloat16)
    main = (torch.empty(3, 128, 1, 656, dtype=torch.int8),)
    local = (torch.empty(2, 128, 1, 656, dtype=torch.int8),)
    local_metadata = SimpleNamespace(slot_mapping=torch.tensor([0, 1]), block_table=torch.tensor([[1]]))
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        cos=torch.ones(2, 64),
        sin=torch.zeros(2, 64),
        block_table=torch.tensor([[2]]),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
    )
    impl = SimpleNamespace(
        preprocess_kv_reuse=Mock(return_value=(query, rotary)),
        uses_packed_sfa_main_cache=True,
        enable_sparse_sfa_c8=True,
        sfa_qsfa_tile_size=128,
        pcp_enabled=False,
        topk_indices_buffer=torch.zeros(2, 128, dtype=torch.int32),
        scale=576**-0.5,
        _prefetch_o_proj_in_preprocess=Mock(),
        _prefetch_o_proj_before_attention=Mock(),
        _v_up_proj=lambda value: value.flatten(1),
        _finalize_o_proj=lambda value, output: output.copy_(value),
    )
    source = SimpleNamespace(impl=impl)
    cache = SimpleNamespace(
        impl=impl,
        layer_name="loop_kv",
        window=128,
        kv_cache=local,
        saved_indices=torch.zeros(2, 128),
        hisparse_block_stride=1,
        _source_ref=lambda: source,
    )
    # Bind the helpers used by the unbound attend() call so CPU queries exercise the real fallback.
    cache._attend = partial(loop_module.LoopKVCache._attend, cache)
    cache._try_attend_qsmla = partial(loop_module.LoopKVCache._try_attend_qsmla, cache)
    cache._use_fused_attention = partial(loop_module.LoopKVCache._use_fused_attention, cache)
    attention = Mock(return_value=query)
    monkeypatch.setattr(attention_module, "two_bank_mla_quant", attention)
    monkeypatch.setattr(
        loop_module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_fusion_config=SimpleNamespace(fusion_ops_two_bank_mla=False)),
    )
    monkeypatch.setattr(
        loop_module, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"loop_kv": local_metadata})
    )
    output = torch.full((4, 512), torch.nan, dtype=torch.bfloat16)
    loop_module.LoopKVCache.attend(cache, torch.zeros_like(output), main, metadata, output)
    assert impl.preprocess_kv_reuse.call_args.kwargs["target_cache"] is local
    assert attention.call_args.args[2] is main
    assert attention.call_args.args[3] is local
    assert attention.call_args.kwargs["local_block_table"] is local_metadata.block_table
    assert attention.call_args.kwargs["sfa_impl"] is impl
    torch.testing.assert_close(output[:2], query.flatten(1))
    assert torch.count_nonzero(output[2:]) == 0
