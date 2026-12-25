# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from tests.ut.distributed.ascend_store.test_layerwise_cache_layout import _runtime
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import plan_layerwise_cache_reuse
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    MEMCACHE_LAYERWISE_G2L,
    KVCacheStoreLayerRecvingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBlockRange,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec
from vllm_ascend.models.glm54.cache_config import (
    Glm54WindowCacheSpec,
    allocate_glm54_cache,
    glm54_cache_config,
    glm54_cache_groups,
)


def entry(layer):
    return f"model.layers.{layer}.attn"


@pytest.mark.parametrize("fixed", [[0], [0, 54]])
@pytest.mark.parametrize("packed", [False, True])
def test_loop_packs_and_last_reader(fixed, packed):
    config = _runtime(106, 2, "glm_loop_text", layerwise_independent_layers=fixed)
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.cache_config.prefix_cache_retention_interval = None
    args = dict(
        block_size=128, num_kv_heads=1, head_size=656 if packed else 576, dtype=torch.int8 if packed else torch.bfloat16
    )
    specs = {
        entry(i): AscendMLAAttentionSpec(**args, cache_sparse_sfa_c8=packed) for i in (*range(54), *range(82, 106))
    }
    for i in range(54, 82):
        specs[entry(i)] = Glm54WindowCacheSpec(
            **args, source_layer_index=i - 28, sliding_window=128, uses_packed_sfa_main_cache=packed
        )
    for i in (0, 1, 2, *range(6, 54, 4), *range(82, 106, 4)):
        specs[f"model.layers.{i}.indexer.k_cache"] = AscendSFAIndexerCacheSpec(
            **{**args, "head_size": 128, "dtype": torch.int8}, scale_dim=1, scale_dtype=torch.float32
        )
    groups = glm54_cache_groups(config, specs)
    native = glm54_cache_config(config, groups, 64 * 1024**2)
    plan = plan_layerwise_cache_reuse(native, config)
    slot = {name: t for t in plan.kv_cache_tensors for name in t.layers}
    assert set(slot) == set(specs)
    for i in range(26, 54):
        assert slot[entry(i)] is slot[entry(i + 28)]
    if 54 in fixed:
        assert set(slot[entry(54)].layers) == {entry(26), entry(54)}
        assert 54 not in plan.restore_entries
    else:
        assert len(plan.restore_entries) == 28
        assert plan.restore_entries[54] == (entry(26),)
        assert plan.restore_entries[56] == (entry(28),)
        assert {26, 52} <= set(plan.prefetch_layer_map[54])
        assert 54 in plan.prefetch_layer_map[56]
    config.compilation_config = SimpleNamespace(
        static_forward_context={n: SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64) for n in specs}
    )
    native.kv_cache_tensors = plan.kv_cache_tensors
    allocated = []

    def allocate(size):
        allocated.append(size)
        return torch.empty(size, dtype=torch.uint8, device="meta")

    raw = allocate_glm54_cache(config, native, allocate)
    assert raw[entry(26)] is raw[entry(54)]
    assert isinstance(raw[entry(26)], torch.Tensor if packed else tuple)
    assert len(slot) == 127
    assert sum(allocated) == plan.kv_cache_tensors[0].size


@pytest.mark.parametrize("replica", [False, True])
def test_bind_reuses_prefix_and_local_save_addresses(replica):
    name = entry(26)
    w = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    w._layerwise_reuse_layout = SimpleNamespace(cache_layer_indices={name: 26}, restore_entries={54: (name,)})
    w._global_to_local_layer = {26: 26, 54: 54}
    w.use_layerwise_transfer = True
    w.can_put = True
    w._is_layerwise_save_owner = Mock(return_value=not replica)
    w._global_group_alloc_size = Mock(return_value=4096)
    w._layerwise_key_batches = lambda keys: [keys] if keys else []
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[name])])
    w.offsets_by_cache_entry = {name: (0, 2), "model.layers.26.indexer.k_cache": (2, 3)}
    w.grouped_block_size = [128]
    w._groups_for_layerwise_transfer = lambda layer: [(0, 0)]
    w._write_lease_deadline = 60
    w._register_entry_reads()
    w.layer_load_tasks = [[] for _ in range(55)]
    w.layer_save_tasks = [[] for _ in range(55)]
    w._data_plane = GvaDataPlane(w)
    w.m_store = Mock()
    w.m_store.batch_alloc.return_value = [2400, 2600]
    req = SimpleNamespace(
        can_save=True,
        save_start_token=128,
        load_spec=LoadSpec(145, 145, True, layerwise_previous_step=True),
        target_token_len=259,
        block_ids_by_group_np=[np.array([2, 7, 9])],
    )
    loaded = SharedBlockData(np.array([2, 7]), np.array([1000, 1500]), [], [])
    w.layer_load_tasks[26].append(LayerTransferTask(26, [], loaded))
    saved = {0: SharedBlockData(np.array([7, 9]), np.array([2000, 2200]), [], [])}
    window = LayerTransferTask(54, [], group_id=1)
    w.layer_load_tasks[54].append(window)

    w._bind_entry_reads([req], {} if replica else saved)

    own_load, history_load, current_load = w.layer_load_tasks[54]
    assert own_load is window
    assert history_load.layer_id == current_load.layer_id == 26
    committed, written = history_load.shared_block_data, current_load.shared_block_data
    assert committed.block_ids_arr.tolist() == [2] and committed.block_gvas_arr.tolist() == [1000]
    assert committed.write_lease_deadline is None
    assert written.block_ids_arr.tolist() == [7, 9]
    assert written.block_gvas_arr.tolist() == ([2400, 2600] if replica else [2000, 2200])
    assert written.write_lease_deadline == w._write_lease_deadline
    assert committed.entry_span == written.entry_span == (0, 2)
    assert loaded.block_gvas_arr.tolist() == [1000, 1500]
    if replica:
        (task,) = w.layer_save_tasks[26]
        assert task.layer_id == 26 and task.group_id == 0
        assert task.shared_block_data.entry_span == (0, 2)
        assert task.shared_block_data.block_ids_arr.tolist() == [7, 9]
        assert task.shared_block_data.block_gvas_arr.tolist() == [2400, 2600]
        assert not task.shared_block_data.save_keys and not task.write_finish_keys
        builder = LayerBatchBuilder(
            SimpleNamespace(
                group_block_len={0: [16, 4, 8]},
                group_block_stride={0: [16, 4, 8]},
                group_kv_caches_base_addr={0: [100, 200, 300]},
                group_layer_cache_entry_offsets={0: [0, 3]},
            ),
            page_size_bytes=28,
            num_layers=1,
        )
        transfer = builder.build_addrs(task.shared_block_data, task.layer_idx_in_group)
        assert transfer.gvas_array.tolist() == [2400, 2416, 2600, 2616]
        assert transfer.size_array.tolist() == [16, 4, 16, 4]
    else:
        assert not w.layer_save_tasks[26]
        w.m_store.batch_alloc.assert_not_called()
    assert not w.layer_save_tasks[54]
    w.m_store.batch_write_finish.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1])
def test_pcp_cross_layer_reads_keep_peer_pages_local(rank):
    # Simulate a partial public write table on rank 0 and no public writes on rank 1.
    # Only the blocks absent from the local table need temporary saves here.
    name = entry(26)
    w = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    w.pcp_size, w.pcp_rank, w.dcp_size = 2, rank, 1
    w.tp_rank, w.put_step = 0, 1
    w.use_kvpp = w.save_decode_cache = False
    w.sharded_mamba_group_ids = set()
    w.group_uses_align_state = [False]
    w.kv_role, w.can_put = "kv_producer", True
    w.use_layerwise_transfer = True
    w.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[name])])
    w._restore_sources_by_group = {0: {name: [54]}}
    w._layerwise_reuse_layout = SimpleNamespace(cache_layer_indices={name: 26}, restore_entries={54: (name,)})
    w._global_to_local_layer = {26: 26, 54: 54}
    w.offsets_by_cache_entry = {name: (0, 2)}
    w._groups_for_layerwise_transfer = lambda layer: [(0, 0)]
    w._global_group_alloc_size = Mock(return_value=4096)
    w._layerwise_key_batches = lambda keys: [keys] if keys else []
    w.grouped_block_size = [128]
    w._write_lease_deadline = 60
    w._register_entry_reads()
    w.layer_load_tasks = [[] for _ in range(55)]
    w.layer_save_tasks = [[] for _ in range(55)]
    w._data_plane = GvaDataPlane(w)
    w.m_store = Mock()
    w.m_store.batch_alloc.side_effect = lambda keys, *_: [3000 + index for index in range(len(keys))]
    w._is_layerwise_save_owner = Mock(return_value=rank == 0)
    req = SimpleNamespace(
        can_save=True,
        save_start_token=128,
        load_spec=LoadSpec(128, 128, True),
        target_token_len=128 * 2 + 1,
        block_ids_by_group_np=[np.array([2, 7, 9])],
    )
    prefix = SharedBlockData(np.array([2]), np.array([1000]), [], [])
    w.layer_load_tasks[26].append(LayerTransferTask(26, [], prefix))
    saved = {0: SharedBlockData(np.array([7]), np.array([2000]), [], [])} if rank == 0 else {}
    w._bind_entry_reads([req], saved)

    leased, written = [task.shared_block_data for task in w.layer_load_tasks[54]]
    assert leased.block_ids_arr.tolist() == [2]
    assert written.block_ids_arr.tolist() == [7, 9]
    assert written.block_gvas_arr.tolist() == ([2000, 3000] if rank == 0 else [3000, 3001])
    assert written.write_lease_deadline == 60
    (task,) = w.layer_save_tasks[26]
    assert task.shared_block_data.block_ids_arr.tolist() == ([9] if rank == 0 else [7, 9])
    assert task.shared_block_data.block_gvas_arr.tolist() == ([3000] if rank == 0 else [3000, 3001])


@pytest.mark.parametrize("case", ["committed", "same_key", "lost_lease", "masked", "old_tail"])
def test_pcp_owner_resolves_public_pages_before_allocating_temporary_saves(case):
    name = entry(26)
    w = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    w.pcp_size, w.pcp_rank, w.dcp_size, w.dcp_rank = 2, 0, 1, 0
    w.tp_rank, w.pp_rank, w.put_step = 0, 0, 1
    w.use_kvpp = w.save_decode_cache = w.use_block_key_layerwise = False
    w.kv_role, w.can_put = "kv_producer", True
    w.use_layerwise_transfer = w.layerwise_offload = True
    w.sharded_mamba_group_ids = set()
    w.group_uses_align_state = [False]
    w.cacheable_group_ids = {0}
    w.metadata = [SimpleNamespace(head_or_tp_rank=0)]
    w.layerwise_keys = Mock()
    w.layerwise_keys.make_full_key.side_effect = lambda group, key, *_: key
    w.grouped_block_size, w.hash_block_size = [128], 128
    w._snapshot_keys, w._masked_runs_cache = {}, {}
    w._restore_sources_by_group = {0: {name: [54]}}
    w._layerwise_reuse_layout = SimpleNamespace(cache_layer_indices={name: 26})
    w._global_to_local_layer = {26: 26}
    w.offsets_by_cache_entry = {name: (0, 2)}
    w._groups_for_layerwise_transfer = lambda layer: [(0, 0)]
    w._global_group_alloc_size = lambda group: 4096
    w._layerwise_key_batches = lambda keys: [keys] if keys else []
    w._write_lease_deadline = 60
    w.num_layers = 55
    w.layer_load_tasks = [[] for _ in range(w.num_layers)]
    w.layer_save_tasks = [[] for _ in range(w.num_layers)]
    w.m_store = Mock()
    w._pool_keys_missing = Mock(side_effect=lambda keys: set(keys) if case == "same_key" else set())
    plane = w._data_plane = GvaDataPlane(w)
    plane._lease_load_gvas = Mock(return_value=[0 if case == "lost_lease" else 1000])
    # Any unnecessary temporary allocation fails, including after a successful public allocation.
    w.m_store.batch_alloc.side_effect = lambda keys, *_: (
        [2000] if keys == ["same"] else [3000 if case in ("lost_lease", "masked") else 0]
    )

    requests = [
        SimpleNamespace(
            req_id=str(block_id),
            can_save=True,
            target_token_len=128,
            save_start_token=0,
            save_end_token=128,
            load_spec=None,
            block_hashes=["same"],
            block_ids_by_group_np=[np.array([block_id])],
            store_masks=([case != "masked"],),
            partial_block_index=None,
            load_keys=[],
            is_last_chunk=True,
        )
        for block_id in ([7, 8] if case == "same_key" else [7])
    ]
    plans = [(req, [plane._plan_save_group(req, 0, {})]) for req in requests]
    assert plane._allocate_save_groups(plans)
    w._process_save_for_layer_batch(requests, 26)
    saved = {}
    if w.layer_save_tasks[26]:
        builder = LayerBatchBuilder.__new__(LayerBatchBuilder)
        builder.group_id = 0
        builder._block_ids_buf = builder._block_gvas_buf = None
        saved[0] = builder.build_shared(w.layer_save_tasks[26][0])
    if case == "old_tail":
        old = SharedBlockData(np.array([7]), np.array([600]), [], [])
        w.layer_load_tasks[26].append(LayerTransferTask(26, [LayerBlockRange(requests[0], 0, 0, 0)], old))

    w._bind_entry_reads(requests, saved)
    (read,) = w.layer_load_tasks[54]
    data = read.shared_block_data
    assert data.block_ids_arr.tolist() == ([7, 8] if case == "same_key" else [7])
    if case in ("committed", "old_tail"):
        assert data.block_gvas_arr.tolist() == [1000]
        assert data.write_lease_deadline is None
        w.m_store.batch_alloc.assert_not_called()
        plane._lease_load_gvas.assert_called_once_with(["same"])
    else:
        assert data.write_lease_deadline == 60
        assert data.block_gvas_arr.tolist() == ([2000, 2000] if case == "same_key" else [3000])
        assert w.m_store.batch_alloc.call_count == 1
    if case in ("same_key", "masked"):
        plane._lease_load_gvas.assert_not_called()
    if case == "lost_lease":
        plane._lease_load_gvas.assert_called_once_with(["same"])
    assert plane.has_temporary_saves == (case in ("lost_lease", "masked"))
    plane.finish_sessions()
    assert not plane.has_temporary_saves
    if case in ("committed", "same_key"):
        # The same local block ID in a new step must not inherit a lease or a write alias.
        w.m_store.batch_alloc.side_effect = None
        w.m_store.batch_alloc.return_value = [4000]
        fresh = plane.allocate_temporary_saves([requests[-1]], 0, saved.get(0))
        assert fresh.block_gvas_arr.tolist() == [4000]
        plane.finish_sessions()


@pytest.mark.parametrize("snapshot_end", [None, 128, 64])
def test_already_committed_address_is_leased_without_allocating(snapshot_end):
    store = Mock()
    snapshot_key = f"snapshot:{snapshot_end}"
    worker = SimpleNamespace(
        m_store=store,
        grouped_block_size=[128],
        hash_block_size=128,
        _make_layerwise_full_key=lambda group, key: key,
        _make_layerwise_partial_key=lambda request, group, block, end: f"snapshot:{end}",
        _layerwise_key_batches=lambda keys: [keys] if keys else [],
        _snapshot_keys={"r": {0: {0: snapshot_key}}},
    )
    plane = GvaDataPlane(worker)
    plane._lease_load_gvas = Mock(return_value=[1000])
    req = SimpleNamespace(
        req_id="r",
        target_token_len=128,
        block_hashes=[b"same"] if snapshot_end is None else [],
        block_ids_by_group_np=[np.array([2])],
        load_block_gvas_by_group_np=None,
    )
    load_task = None
    if snapshot_end is not None:
        old_tail = SharedBlockData(np.array([2]), np.array([600]), [], [])
        load_task = LayerTransferTask(26, [LayerBlockRange(req, 0, 0, 0)], old_tail)
    if snapshot_end == 64:
        with pytest.raises(RuntimeError, match="missing from both"):
            plane.build_cross_layer_load_data([req], 0, load_task, None)
        plane._lease_load_gvas.assert_not_called()
    else:
        leased, written = plane.build_cross_layer_load_data([req], 0, load_task, None)
        assert leased.block_gvas_arr.tolist() == [1000] and not written.block_ids_arr.size
        key = "73616d65" if snapshot_end is None else snapshot_key
        plane._lease_load_gvas.assert_called_once_with([key])
    store.batch_alloc.assert_not_called()


def test_temporary_saves_finish_before_removal(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._snapshot_keys = {}
    worker._block_key_snapshots = {}
    worker._step_load_keys = {"published"}
    worker.kv_recv_thread = Mock()
    worker._drain_attention_transfers = Mock()
    worker.use_block_key_layerwise = False
    worker._layerwise_key_batches = lambda keys: [keys] if keys else []
    worker.m_store = Mock()
    worker.m_store.batch_write_finish.return_value = [0]
    worker.m_store.batch_remove_lease.return_value = 0
    plane = worker._data_plane = GvaDataPlane(worker)
    plane._temporary_save_keys = ["temporary"]
    monkeypatch.setattr(LayerwiseKVPoolWorker.__bases__[0], "get_finished", lambda *_: (set(), set()))

    def finish(keys, statuses):
        worker._drain_attention_transfers.assert_called_once_with(full=True)
        assert keys == ["temporary"] and statuses == [0]
        return [0]

    worker.m_store.batch_write_finish.side_effect = finish
    worker.m_store.store.remove_batch.return_value = [0]

    worker.get_finished(set(), SimpleNamespace(preempted_req_ids=set(), requests=[]))

    assert worker.m_store.mock_calls == [
        call.batch_write_finish(["temporary"], [0]),
        call.store.remove_batch(["temporary"]),
        call.batch_remove_lease(["published"]),
    ]
    assert not plane.has_temporary_saves


def test_temporary_save_plan_failure_discards_only_owned_pages():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.num_layers = 55
    worker.pp_size = 1
    worker.use_block_key_layerwise = False
    worker.layerwise_offload = True
    worker.can_put = True
    worker._masked_runs_cache = {}
    worker._restore_sources_by_group = {0: {entry(26): [54]}}
    worker._is_layerwise_save_owner = Mock(return_value=False)
    worker._global_group_alloc_size = Mock(return_value=4096)
    worker._layerwise_key_batches = lambda keys: [keys] if keys else []
    worker.grouped_block_size = [128]
    worker._compute_reachable_store_masks = Mock(return_value=None)
    worker._groups_for_layerwise_transfer = Mock(return_value=())
    worker._build_shared_save_data = Mock(return_value={})
    worker._build_shared_load_data = Mock()
    worker._check_hybrid_load_errors = Mock()
    worker._data_plane = GvaDataPlane(worker)
    worker._data_plane.prepare_sessions = Mock(return_value={})
    worker.m_store = Mock()
    worker.m_store.batch_alloc.return_value = [1000, 0]
    worker.m_store.batch_write_finish.return_value = [0]
    request = SimpleNamespace(
        can_save=True,
        save_start_token=0,
        load_spec=None,
        target_token_len=129,
        block_ids_by_group_np=[np.array([2, 7])],
    )

    with pytest.raises(RuntimeError, match="could not allocate temporary KV pages"):
        worker.process_layer_data([request])
    keys, _, _ = worker.m_store.batch_alloc.call_args.args
    worker.m_store.batch_write_finish.assert_called_once_with(keys[:1], [-1])
    worker.m_store.store.remove_batch.assert_not_called()
    assert not worker._data_plane.has_temporary_saves


def test_prefetch_is_submitted_at_52_and_copies_both_inputs_after_release(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.current_layer, worker.next_layer_to_submit = 52, 54
    worker.num_prefetch_layers, worker.num_layers = 2, 106
    worker.prefetch_layer_map = {54: (26, 52)}
    worker.kv_recv_thread = Mock()
    worker.layer_load_tasks = [[] for _ in range(106)]
    for group, owner, block, gva in [(1, 54, 4, 4000), (0, 26, 2, 2000)]:
        deadline = time.monotonic() + 60 if group == 0 else None
        data = SharedBlockData(np.array([block]), np.array([gva]), [], [], write_lease_deadline=deadline)
        worker.layer_load_tasks[54].append(LayerTransferTask(owner, [], data, group, 0))
    gate = Event()
    monkeypatch.setitem(
        LayerwiseKVPoolWorker._submit_ready_layer_loads.__globals__,
        "get_attention_load_gate",
        lambda: gate,
    )
    worker._submit_ready_layer_loads()
    (load,) = worker.kv_recv_thread.add_request.call_args.args
    assert load.layer_id == 54 and load.wait_for_save_layers == (26, 52)
    gate.set()  # The L52 load boundary opens before the L52 save completes.

    recv = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    recv._stopping, recv.load_disabled, recv.save_disabled = Event(), Event(), Event()
    recv.layer_save_finished_events = {26: Event(), 52: Event()}
    recv.layer_save_finished_events[26].set()
    recv.sync_save_events = {26: Mock(), 52: Mock()}
    recv.save_failure_checker = recv.external_slot_release_waiter = None
    recv.group_builders = {
        group: LayerBatchBuilder(
            SimpleNamespace(
                group_block_len={group: [10]},
                group_block_stride={group: [10]},
                group_kv_caches_base_addr={group: [100]},
                group_layer_cache_entry_offsets={group: [0, 1]},
            ),
            10,
            1,
            group_id=group,
        )
        for group in (0, 1)
    }
    recv.layer_load_finished_events = {54: Event()}
    recv.final_layer_id, recv.h2d_stagger_us = 105, 0
    recv.max_transfer_blocks, recv.max_transfer_bytes = 8, 2048
    recv._batch_copy = Mock(return_value=0)
    # Report a pending event immediately so the test does not need a background thread.
    recv._wait_for_event = lambda event, *_: event.is_set()
    assert not recv._copy_gva_layers(load)
    recv._batch_copy.assert_not_called()

    recv.layer_save_finished_events[52].set()
    assert recv._copy_gva_layers(load)
    recv.sync_save_events[52].synchronize.assert_called_once()
    ordinary, current = recv._batch_copy.call_args_list
    assert ordinary.args[0].tolist() == [4000] and ordinary.args[1].tolist() == [140]
    assert ordinary.args[3] == current.args[3] == 1
    assert ordinary.kwargs == {"copy_flag": 0}
    assert current.args[0].tolist() == [2000] and current.args[1].tolist() == [120]
    assert current.kwargs == {"copy_flag": MEMCACHE_LAYERWISE_G2L}
    recv._batch_copy.reset_mock()
    recv.save_disabled.set()
    assert not recv._copy_gva_layers(load)
    assert recv._batch_copy.call_count == 1
    assert recv._batch_copy.call_args.kwargs == {"copy_flag": 0}
