# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.dp_utils import dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import SpeculatorCudaGraphManager
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType, select_moe_comm_method
from vllm_ascend.compilation.acl_graph import (
    set_draft_graph_params,
    set_draft_graph_prefill_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.utils import is_drafter_moe_model, use_updatable_graph
from vllm_ascend.worker.v2.aclgraph_utils import (
    AscendGraphManagerMixin,
    collect_sorted_captured_token_sizes,
    model_capture_wrapper,
)
from vllm_ascend.worker.v2.utils import communicator_switch

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


def dispatch_draft_prefill_cg_and_sync_dp(manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
    """Use the global phase and local padded shape for sharded PCP drafts."""
    # TODO: Drop once upstream dispatches draft prefill from PCP-local shapes.
    if getattr(manager, "pcp_model_only", False) and not kwargs.get("need_eager", False):
        batch = manager.speculator.input_batch
        assert batch is not None
        # Upstream propose keeps global requests for sampling but replaces the
        # token count with the PCP-local count. Empty owners must still select
        # the same graph path as their peers, using the target's padded shape.
        query_len = get_uniform_decode_token_count(
            batch.num_reqs,
            batch.num_tokens,
            int(batch.num_scheduled_tokens.max()),
            batch.decode_graph_eligible,
        )
        if query_len is not None:
            num_reqs = (num_tokens + query_len - 1) // query_len
            uniform_token_count = query_len
    return dispatch_cg_and_sync_dp(manager, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)


def get_draft_prefill_cudagraph_mode(vllm_config: VllmConfig, cudagraph_mode: CUDAGraphMode) -> CUDAGraphMode:
    """Capture uniform PCP draft forwards, keeping mixed prefills eager/PW."""
    if get_ascend_device_type() == AscendDeviceType.A2 and cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL:
        # A2 records MoE all-to-all dispatch (npu_moe_distribute_dispatch_v2)
        # through an AI Core scalar buffer that is out of bounds inside a FULL
        # mixed graph, so draft prefill capture aborts the ranks. Keep draft
        # decode graphs and drop only the mixed (prefill) FULL capture.
        return (
            CUDAGraphMode.FULL_AND_PIECEWISE
            if cudagraph_mode.has_piecewise_cudagraphs()
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
    if vllm_config.parallel_config.prefill_context_parallel_size <= 1:
        return cudagraph_mode
    if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
        return (
            CUDAGraphMode.FULL_AND_PIECEWISE
            if cudagraph_mode.has_piecewise_cudagraphs()
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
    return CUDAGraphMode.PIECEWISE if cudagraph_mode.has_piecewise_cudagraphs() else CUDAGraphMode.NONE


class AutoRegressiveAclGraphManager(AscendGraphManagerMixin, SpeculatorCudaGraphManager):
    """ACL graph manager for autoregressive speculative decoding."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        *,
        decode_request_sizes: Sequence[int] | None = None,
    ):
        # Upstream uses num_speculative_steps + 1 as the draft-prefill query
        # length and 1 for draft decode.
        # vLLM #63406 keys uniform decode graphs by request count.
        decode_query_len = max(decode_query_lens)
        if (
            decode_query_len == 1
            and decode_request_sizes is not None
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and is_drafter_moe_model(vllm_config)
        ):
            # Upstream expands this independent draft grid beyond the target
            # capture bound (#63406). ALLTOALL preprocess synchronizes
            # dynamic token counts on the host and cannot run in FULL.
            # Native dispatch keeps larger batches eager, with all their
            # requests/tokens, when they have no compatible capture size.
            decode_request_sizes = [
                size
                for size in decode_request_sizes
                if select_moe_comm_method(size, vllm_config) != MoECommType.ALLTOALL
            ]
        if decode_query_len > 1:
            cudagraph_mode = get_draft_prefill_cudagraph_mode(vllm_config, cudagraph_mode)
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            decode_request_sizes=decode_request_sizes,
        )

        # Upstream constructs graph managers without a speculator reference.
        # AscendTargetDependentARSpeculator attaches it after construction so replay
        # can rebuild draft metadata and update graph parameters.
        self.speculator: Any = None
        # The attention backend keys its per-size graph params by the actual
        # captured token counts (rounded up to decode_query_len when using
        # speculative decoding), so derive them from the capture descriptors
        # instead of the raw config sizes.
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        # Upstream uses num_speculative_steps + 1 as the draft-prefill query
        # length and 1 for draft decode.
        self.is_draft_model_prefill = decode_query_len > 1
        # PCP restoration has a runtime-dependent gather layout. Capture only
        # the rank-local model; upstream _prefill still restores and samples.
        self.pcp_model_only = self.is_draft_model_prefill and (
            vllm_config.parallel_config.prefill_context_parallel_size > 1
        )
        self.model_replay_desc: BatchExecutionDescriptor | None = None
        self.model_graph_outputs: dict[BatchExecutionDescriptor, tuple[torch.Tensor, torch.Tensor]] = {}
        if super().needs_capture():
            if self.is_draft_model_prefill:
                set_draft_graph_prefill_params(self.capture_sizes)
            else:
                set_draft_graph_params(self.capture_sizes)

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        desc = super().dispatch(
            num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
        )
        if self.pcp_model_only and desc.cg_mode == CUDAGraphMode.PIECEWISE and desc.num_tokens != num_tokens:
            # PCP's rank-major restoration indices use the actual local stride.
            # Padding just the draft forward changes that stride.
            return replace(desc, cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs)
        return desc

    def run_pw_graph(self, model, model_inputs):
        if not self.pcp_model_only or not self.use_breakable_cg:
            return super().run_pw_graph(model, model_inputs)
        position_rope_context = getattr(model, "position_rope_context", None)
        if position_rope_context is None:
            return super().run_pw_graph(model, model_inputs)
        # MLA runs at an eager break and must see this iteration's MRoPE as
        # well as its live block tables and prefix lengths.
        assert self.breakable_cg_runner is not None
        key = get_forward_context().batch_descriptor
        entry = self.breakable_cg_runner.entries.get(key)
        replay = entry is not None and entry.capture is not None
        _EXTRA_CTX.is_draft_model = True
        _EXTRA_CTX.is_draft_model_prefill = True
        with position_rope_context(model_inputs["positions"], model_inputs["hidden_states"].dtype):
            if not replay:
                return super().run_pw_graph(model, model_inputs)
            with torch.profiler.record_function(f"pcp_draft_prefill_graph_replay_tokens={key.num_tokens}"):
                output = super().run_pw_graph(model, model_inputs)
        logger.info_once("PCP MTP prefill PIECEWISE graph replay: local_tokens=%d", key.num_tokens)
        return output

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        pcp_manager: "AscendPCPManager | None" = None,
    ) -> None:
        """Capture ACL graphs for autoregressive speculative decoding.

        Draft prefill reuses the target's PCP-local metadata at runtime, so
        its capture stages the dummy through ``pcp_manager`` like the target
        capture does. TODO: drop once upstream SpeculatorCudaGraphManager
        forwards ``pcp_manager`` to ``prepare_inputs_to_capture``.
        """

        with communicator_switch(), model_capture_wrapper(self.speculator, self.is_draft_model_prefill):

            def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
                num_tokens = desc.num_tokens
                pcp_piecewise = (
                    self.pcp_model_only and self.use_breakable_cg and desc.cg_mode == CUDAGraphMode.PIECEWISE
                )
                num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
                max_query_len = num_tokens if pcp_piecewise else desc.max_query_len or desc.uniform_token_count
                num_tokens_across_dp = (
                    torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                    if self.dp_size > 1
                    else None
                )
                with ExitStack() as capture_context:
                    if pcp_piecewise:
                        assert pcp_manager is not None
                        capture_context.enter_context(pcp_manager.prefill_capture())
                    attn_metadata, slot_mappings = prepare_inputs_to_capture(
                        num_reqs,
                        num_tokens,
                        model_state,
                        input_buffers,
                        block_tables,
                        attn_groups,
                        kv_cache_config,
                        full_cudagraph=(desc.cg_mode == CUDAGraphMode.FULL),
                        # vLLM #58275 makes mixed FULL graphs capture prefill kernels
                        # by bounding the dummy query length to the capture descriptor.
                        max_query_len=max_query_len,
                        pcp_manager=pcp_manager,
                    )
                if self.is_draft_model_prefill:
                    if self.pcp_model_only and (pcp_piecewise or desc.cg_mode == CUDAGraphMode.FULL):
                        assert pcp_manager is not None
                        # Ascend stages PCP rows in the speculator's buffers.
                        # Keep that staging and its restoration state outside
                        # the graph, as well as the rank-dependent MoE mask.
                        draft_buffers = self.speculator.input_buffers
                        InputBatch.make_dummy(
                            num_reqs,
                            num_tokens,
                            draft_buffers,
                            max_query_len=max_query_len,
                        )
                        graph_inputs = (
                            draft_buffers,
                            pcp_manager.moe_is_padding(draft_buffers.is_padding[:num_tokens]),
                        )

                        def model_forward(cg_mode):
                            previous = getattr(pcp_manager, "draft_model_graph_inputs", None)
                            pcp_manager.draft_model_graph_inputs = graph_inputs
                            try:
                                outputs = self.speculator._run_model(
                                    num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cg_mode
                                )
                                if not warmup and cg_mode == CUDAGraphMode.FULL:
                                    # Upstream's speculator graph manager only
                                    # replays; retain the model outputs ourselves.
                                    self.model_graph_outputs[desc] = outputs
                                return outputs
                            finally:
                                pcp_manager.draft_model_graph_inputs = previous

                        return model_forward
                    return lambda cg_mode: forward_fn(
                        num_reqs, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cg_mode
                    )
                seq_lens_cpu_upper_bound = input_buffers.seq_lens_cpu[:num_reqs]
                # The parent now passes FULL while recording a full graph.
                # Record the draft steps directly; FULL on this descriptor
                # would make _multi_step_decode replay the unfinished graph.
                return lambda cg_mode: forward_fn(
                    num_reqs,
                    cg_mode == CUDAGraphMode.PIECEWISE,
                    BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.NONE if cg_mode == CUDAGraphMode.FULL else cg_mode,
                        num_tokens=num_tokens,
                        num_reqs=num_reqs,
                    ),
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    # vLLM #60335 added `num_speculative_steps` on main.
                    *(self.speculator.num_speculative_steps,),
                )

            CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc=progress_bar_desc)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.pcp_model_only:
            return self._run_pcp_prefill(desc)
        return self.run_model_fullgraph(desc)

    def _run_pcp_prefill(self, desc: BatchExecutionDescriptor) -> None:
        """Keep upstream PCP restoration and sampling outside the local graph."""
        speculator = self.speculator
        pcp_manager = speculator.pcp_manager
        assert pcp_manager is not None
        assert speculator.input_batch is not None
        num_tokens_across_dp = (
            torch.full((self.dp_size,), desc.num_tokens, dtype=torch.int32) if self.dp_size > 1 else None
        )
        assert self.model_replay_desc is None
        self.model_replay_desc = desc
        try:
            # _run_model below replays the graph. All surrounding operations,
            # including restore_draft_prefill and its AllGather, stay upstream.
            speculator._prefill(
                speculator.input_batch.num_reqs,
                desc.num_tokens,
                speculator.model_state.attn_metadata,
                None,
                num_tokens_across_dp,
                CUDAGraphMode.FULL,
            )
        finally:
            self.model_replay_desc = None

    def run_model_fullgraph(self, desc: BatchExecutionDescriptor):
        """Replay the draft ACL graph and update its attention parameters."""
        num_tokens = desc.num_tokens
        logger.info_once(
            "ACL graph replay is active for the V2 draft model (%s, logged once per phase).",
            "prefill" if self.is_draft_model_prefill else "decode",
        )
        assert self.update_stream is not None

        attn_backend = self.speculator.attn_backend
        draft_vllm_config = self.speculator.draft_vllm_config
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
        )
        if use_updatable_graph(attn_backend):
            result = self._updatable_graph_replay(desc, draft_attn_metadatas)
        else:
            # This will be removed once the refactoring is fully complete.
            result = self._graph_replay(desc, attn_backend, num_tokens, draft_vllm_config, draft_attn_metadatas)
        return self.model_graph_outputs[desc] if self.pcp_model_only else result

    def _graph_replay(self, desc, attn_backend, num_tokens, draft_vllm_config, draft_attn_metadatas):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        # Mirror vLLM's DP graph-replay token-count metadata.
        num_tokens_across_dp = torch.full([self.speculator.dp_size], num_tokens)
        attn_metadata = self.speculator.model_state.attn_metadata
        # Attention graph updates must see the draft ModelConfig.
        # set_forward_context() does not update the current VllmConfig.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(draft_vllm_config),
            set_forward_context(
                attn_metadata,
                draft_vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            # Select the draft prefill/decode graph-parameter pool.
            _EXTRA_CTX.is_draft_model = True
            _EXTRA_CTX.is_draft_model_prefill = self.is_draft_model_prefill

            forward_context = get_forward_context()
            assert attn_backend is not None, "Speculator attention backend is not initialized"
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                draft_vllm_config,
                self.speculator.speculative_config,
                draft_attn_metadatas=draft_attn_metadatas,
            )
        return ret

    def _updatable_graph_replay(self, desc, draft_attn_metadatas):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        source = self.speculator.build_param_source(
            desc.num_reqs,
            draft_attn_metadatas[0],
            self.is_draft_model_prefill,
            num_tokens=desc.num_tokens,
        )
        resolved_tasks = graph.resolve_tasks(source)
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret
