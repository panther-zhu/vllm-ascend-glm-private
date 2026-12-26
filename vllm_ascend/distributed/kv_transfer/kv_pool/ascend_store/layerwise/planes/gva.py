# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GVA plane: the pool stores data behind worker-allocated virtual addresses."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerTransferTask,
    SharedBlockData,
    get_partial_block_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.base import (
    LayerwiseDataPlane,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
)

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import (
        LayerwiseKVPoolWorker,
    )

# Read lease TTL (ms) for the layerwise load path. batch_add_lease acquires a
# read lease before batch_copy(G2L); the lease must cover the asynchronous
# multi-layer load time.
LAYERWISE_READ_LEASE_TTL_MS = 5 * 60 * 1000
# Leave at least half the original TTL for the next chunk's asynchronous copies.
READ_LEASE_REUSE_MIN_REMAINING_S = LAYERWISE_READ_LEASE_TTL_MS / 2000
MEMCACHE_SSD_HIT_GVA = (1 << 64) - 1

# A partial snapshot can be visible to readers before the rank responsible for
# saving it has published its final layer.
MEMCACHE_UNMATCHED_STATE = -3101
PARTIAL_LEASE_RETRY_COUNT = 10
PARTIAL_LEASE_RETRY_INTERVAL_S = 0.001


@dataclass
class _CrossLayerReuse:
    committed: dict[str, list[int]]
    aliases: dict[int, int]
    leased: dict[int, int] = field(default_factory=dict)
    written: dict[int, int] = field(default_factory=dict)


@dataclass
class _LoadGroup:
    gvas: np.ndarray
    block_indices: list[int]
    keys: list[str]
    has_partial: bool
    snapshot_fallbacks: dict[int, str]


@dataclass
class _SaveGroup:
    block_ids: np.ndarray
    alloc_size: int
    full_keys: list[tuple[int, str]]
    partial_key: str | None


_LoadPlan = tuple[ReqMeta, list[_LoadGroup], dict[str, None]]


def _select_block_indices(start: int, end: int, mask: Sequence[bool] | None) -> range | list[int]:
    """Select visible blocks, allowing the region beyond a short mask."""
    if mask is None or start >= min(end, len(mask)):
        return range(start, end)
    mask_end = min(end, len(mask))
    if isinstance(mask, np.ndarray):
        selected = (np.flatnonzero(mask[start:mask_end]) + start).tolist()
    else:
        selected = [index for index in range(start, mask_end) if mask[index]]
    selected.extend(range(mask_end, end))
    return selected


class GvaDataPlane(LayerwiseDataPlane):
    """GVA-addressed pooling: allocate write targets and lease readable GVAs.

    The save path allocates per-group GVAs plus the request-scoped trailing
    partial block; the load path resolves resident GVAs, rewarm-queries
    SSD-only keys, and acquires read leases before ``batch_copy(G2L)``.
    Shared machinery (store handle, key construction, the save-disable
    circuit breaker, failure recording) stays on the worker and is reached
    through ``self._worker``.
    """

    def __init__(self, worker: LayerwiseKVPoolWorker):
        self._worker = worker
        self._temporary_save_keys: list[str] = []
        self._cross_layer_reuse: dict[int, _CrossLayerReuse] = {}
        # Public immutable pages only. Value is (GVA, lease expiration).
        self._public_read_leases: dict[str, tuple[int, float]] = {}
        self._retained_read_keys: dict[str, set[str]] = {}

    def prepare_sessions(self, requests: list[ReqMeta]) -> dict[int, list[ReqMeta]]:
        """GVA opens no pool sessions; resolve the transfer targets instead.

        Protect the previous partial before allocating the next snapshot:
        load preparation queries the pool-registered GVA of the previous
        step's snapshot, so it must complete before save allocation
        repoints the partial key at a fresh one.
        """
        self._cross_layer_reuse.clear()
        self._prepare_load_gvas(requests)
        self._alloc_gvas_for_save(requests)
        return {}

    @property
    def has_temporary_saves(self) -> bool:
        return bool(self._temporary_save_keys)

    def finish_sessions(self, *, writes_complete: bool = False) -> None:
        """Release temporary writes after the step's transfers end."""
        worker = self._worker
        self._cross_layer_reuse.clear()
        keys, self._temporary_save_keys = self._temporary_save_keys, []
        if not keys:
            return
        status = 0 if writes_complete else -1
        for batch in worker._layerwise_key_batches(keys):
            try:
                results = worker.m_store.batch_write_finish(batch, [status] * len(batch))
                if results is None or len(results) != len(batch) or any(result != 0 for result in results):
                    logger.warning("Memcache could not finish all temporary KV writes")
                if writes_complete:
                    store = worker.m_store.store
                    assert store is not None
                    results = store.remove_batch(batch)
                    if results is None or len(results) != len(batch) or any(result != 0 for result in results):
                        logger.warning("Memcache could not remove all temporary KV keys")
            except Exception:
                logger.exception("Memcache temporary KV cleanup failed")

    # --- save path -----------------------------------------------------------

    def _plan_cross_layer_reuse(
        self,
        plans: list[tuple[ReqMeta, list[_SaveGroup]]],
        missing: set[str],
        addresses: dict[str, int],
    ) -> None:
        """Keep only full pages skipped by public save deduplication, scoped to this step and group."""
        worker = self._worker
        for group_id in getattr(worker, "_restore_sources_by_group", ()):
            if not worker._uses_pcp_save_mask(group_id):
                continue
            seen: set[str] = set()
            committed: dict[str, list[int]] = defaultdict(list)
            aliases: dict[int, int] = {}
            for request, groups in plans:
                group = groups[group_id]
                if not group.full_keys:
                    continue
                block_size = worker.grouped_block_size[group_id]
                hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
                full_end = min(len(hashes), request.target_token_len // block_size)
                for index, key in group.full_keys:
                    # Never reuse a prior snapshot of an incomplete or unhashed tail.
                    if index >= full_end:
                        continue
                    if key not in missing:
                        committed[key].append(int(group.block_ids[index]))
                    elif key in seen and key in addresses:
                        aliases[int(group.block_ids[index])] = addresses[key]
                    else:
                        seen.add(key)
            if committed or aliases:
                self._cross_layer_reuse[group_id] = _CrossLayerReuse(committed, aliases)

    def _reuse_cross_layer_pages(
        self, reuse: _CrossLayerReuse, block_ids: np.ndarray, local_saves: SharedBlockData | None
    ) -> np.ndarray:
        """Resolve existing writes and pinned public reads before reserving private pages."""
        candidates = set(block_ids.tolist())
        if reuse.aliases and local_saves is not None and local_saves.block_gvas_arr is not None:
            # Only alias an actual local transfer, never another rank's unpublished write.
            local = set(local_saves.block_gvas_arr.tolist())
            written = {b: gva for b, gva in reuse.aliases.items() if b in candidates and gva in local}
            reuse.written = written
            candidates.difference_update(written)

        keys = [key for key, ids in reuse.committed.items() if not candidates.isdisjoint(ids)]
        for batch in self._worker._layerwise_key_batches(keys):
            addresses = self._lease_load_gvas(batch)
            if addresses is None:
                continue
            for key, address in zip(batch, addresses, strict=True):
                # An entry can disappear between the existence probe and the lease.
                if 0 < address < MEMCACHE_SSD_HIT_GVA:
                    for block_id in reuse.committed[key]:
                        if block_id in candidates:
                            reuse.leased[block_id] = address
        candidates.difference_update(reuse.leased)
        return np.asarray(sorted(candidates), dtype=np.int64)

    def allocate_temporary_saves(
        self, requests: list[ReqMeta], group_id: int, local_saves: SharedBlockData | None = None
    ) -> SharedBlockData | None:
        """Allocate private write targets for KV that a later layer reads on this rank."""
        worker = self._worker
        block_size = worker.grouped_block_size[group_id]
        blocks_to_save = []
        for request in requests:
            if not request.can_save:
                continue
            start_token = request.save_start_token
            if request.load_spec is not None and request.load_spec.can_load:
                start_token = max(start_token, request.load_spec.pool_hit_tokens)
            if start_token >= request.target_token_len:
                continue
            block_ids = (
                request.block_ids_by_group_np[group_id]
                if request.block_ids_by_group_np is not None
                else request.block_ids_by_group[group_id]
            )
            start = start_token // block_size
            stop = (request.target_token_len + block_size - 1) // block_size
            blocks_to_save.append(np.asarray(block_ids[start:stop], dtype=np.int64))

        if not blocks_to_save:
            return None
        block_ids = np.unique(np.concatenate(blocks_to_save))
        block_ids = block_ids[block_ids != 0]
        if local_saves is not None:
            # PCP may have assigned only a subset of the public writes to this rank.
            block_ids = np.setdiff1d(block_ids, local_saves.block_ids_arr)
        reuse = self._cross_layer_reuse.get(group_id)
        if reuse is not None and block_ids.size:
            block_ids = self._reuse_cross_layer_pages(reuse, block_ids, local_saves)
        if not block_ids.size:
            return None

        # Match normal page offsets so the same layerwise builder can save and restore an entry.
        alloc_size = worker._global_group_alloc_size(group_id)
        key_prefix = f"layerwise-step/{uuid4().hex}/"
        keys = [key_prefix + str(block_id) for block_id in block_ids]
        gvas = []
        for batch in worker._layerwise_key_batches(keys):
            addresses = worker.m_store.batch_alloc(batch, [alloc_size] * len(batch), LAYERWISE_READ_LEASE_TTL_MS)
            valid = []
            if addresses is not None:
                for key, address in zip(batch, addresses):
                    if 0 < address < MEMCACHE_SSD_HIT_GVA:
                        self._temporary_save_keys.append(key)
                        valid.append(address)
            if addresses is None or len(addresses) != len(batch) or len(valid) != len(batch):
                raise RuntimeError(f"Memcache could not allocate temporary KV pages for group {group_id}")
            gvas.extend(valid)
        return SharedBlockData(block_ids, np.asarray(gvas, dtype=np.int64), [], [])

    def _alloc_gvas_for_save(self, requests: list[ReqMeta]) -> None:
        worker = self._worker
        if not worker.use_layerwise_transfer:
            return
        if worker.kv_role == "kv_consumer" and not worker.save_decode_cache:
            return

        hash_strings: dict[BlockHash | str, str] = {}
        plans: list[tuple[ReqMeta, list[_SaveGroup]]] = []
        for request in requests:
            if worker._save_disabled.is_set():
                break
            if not request.can_save:
                continue
            if worker.layerwise_offload and (
                request.load_spec is None or not request.load_spec.layerwise_previous_step
            ):
                worker._snapshot_keys.pop(request.req_id, None)
            if worker.can_put:
                request.partial_save_gva_per_group = [0] * worker.num_kv_cache_groups
                plans.append(
                    (
                        request,
                        [
                            self._plan_save_group(request, group_id, hash_strings)
                            for group_id in range(worker.num_kv_cache_groups)
                        ],
                    )
                )

        if plans and not self._allocate_save_groups(plans):
            worker._save_disabled.set()
        if worker._save_disabled.is_set():
            # An allocation may be shared with another writer. Leave its
            # ownership and expiration to Memcache on a failed preparation.
            for request in requests:
                if worker.layerwise_offload and request.can_save:
                    worker._record_failed_request(request)
                    worker._snapshot_keys.pop(request.req_id, None)
                request.can_save = False
                request.save_keys = []

    def _plan_save_group(self, request: ReqMeta, group_id: int, hash_strings: dict[BlockHash | str, str]) -> _SaveGroup:
        worker = self._worker
        block_ids_by_group = (
            request.block_ids_by_group_np[group_id]
            if (request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np))
            else request.block_ids_np
        )
        if block_ids_by_group is None:
            raise RuntimeError(f"Block IDs are not initialized for request {request.req_id}")
        save_owner = worker._is_layerwise_save_owner(group_id)
        if group_id not in worker.cacheable_group_ids or (not save_owner and not worker.layerwise_offload):
            return _SaveGroup(np.asarray(block_ids_by_group, dtype=np.int64), 0, [], None)
        effective_block_size = worker.grouped_block_size[group_id]
        if (
            worker.layerwise_offload
            and request.target_token_len > 0
            and worker.group_uses_align_state[group_id]
            and group_id in worker._reused_layers_by_group
        ):
            endpoint_block = (request.target_token_len - 1) // effective_block_size
            if endpoint_block >= len(block_ids_by_group) or block_ids_by_group[endpoint_block] == 0:
                raise ValueError("Recurrent cache endpoint has no allocated state page")
        alloc_size = worker._global_group_alloc_size(group_id)
        group_block_hashes = get_block_hashes(request.block_hashes, effective_block_size, worker.hash_block_size)

        save_start_block = request.save_start_token // effective_block_size
        partial_block_index = get_partial_block_index(
            request.target_token_len, effective_block_size, len(group_block_hashes), worker.layerwise_offload
        )
        save_end_block = worker._layerwise_save_full_end(request, effective_block_size, partial_block_index)
        if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
            save_start_block = request.load_spec.clamp_save_start(save_start_block, effective_block_size)
        group_store_mask = (
            request.store_masks[group_id]
            if request.store_masks is not None and group_id < len(request.store_masks)
            else None
        )
        end_limit = min(save_end_block, len(block_ids_by_group))
        if not worker.layerwise_offload or worker.group_uses_align_state[group_id]:
            end_limit = min(end_limit, len(group_block_hashes))
        candidate_blocks = _select_block_indices(save_start_block, end_limit, group_store_mask)
        assert worker.layerwise_keys is not None
        make_full_key = worker.layerwise_keys.make_full_key
        rank = worker.metadata[group_id].head_or_tp_rank
        num_hashes = len(group_block_hashes)
        candidate_keys = []
        for block_idx in candidate_blocks:
            if block_idx >= num_hashes:
                key = worker._make_layerwise_partial_key(request, group_id, block_idx, request.target_token_len)
            else:
                block_hash = group_block_hashes[block_idx]
                hash_str = hash_strings.get(block_hash)
                if hash_str is None:
                    hash_str = block_hash_to_str(block_hash)
                    hash_strings[block_hash] = hash_str
                key = make_full_key(group_id, hash_str, rank, worker.pp_rank, worker.pcp_rank, worker.dcp_rank)
            candidate_keys.append(key)
        partial_key = None
        if (
            worker.layerwise_offload
            and partial_block_index is not None
            and partial_block_index < len(block_ids_by_group)
        ):
            partial_key = worker._make_layerwise_partial_key(
                request, group_id, partial_block_index, request.target_token_len
            )
        if worker.layerwise_offload:
            pages = worker._snapshot_keys.setdefault(request.req_id, {}).setdefault(group_id, {})
            for block_idx, key in zip(candidate_blocks, candidate_keys):
                if block_idx < len(group_block_hashes):
                    pages.pop(block_idx, None)
                else:
                    pages[block_idx] = key
            if partial_key is not None:
                assert partial_block_index is not None
                pages[partial_block_index] = partial_key
        return _SaveGroup(
            np.asarray(block_ids_by_group, dtype=np.int64),
            alloc_size,
            list(zip(candidate_blocks, candidate_keys, strict=True)) if save_owner else [],
            partial_key if save_owner else None,
        )

    def _allocate_save_groups(self, plans: list[tuple[ReqMeta, list[_SaveGroup]]]) -> bool:
        worker = self._worker
        groups = [group for _, request_groups in plans for group in request_groups]
        # Keep the medium-agnostic existence check for complete pages. Private
        # tails are versioned by the step and always get a write allocation.
        candidate_keys = [key for group in groups for _, key in group.full_keys]
        missing = worker._pool_keys_missing(candidate_keys)
        sizes: dict[str, int] = {}
        for group in groups:
            sizes.update((key, group.alloc_size) for _, key in group.full_keys if key in missing)
            if group.partial_key is not None:
                sizes[group.partial_key] = group.alloc_size

        addresses: dict[str, int] = {}
        for keys in worker._layerwise_key_batches(list(sizes)):
            gvas = worker.m_store.batch_alloc(keys, [sizes[key] for key in keys], LAYERWISE_READ_LEASE_TTL_MS)
            if gvas is None or len(gvas) != len(keys):
                logger.error("Memcache save allocation response length mismatch")
                return False
            failed = sum(gva <= 0 for gva in gvas)
            if failed:
                logger.error("Memcache could not allocate %d of %d KV pages", failed, len(keys))
                if worker.layerwise_offload:
                    return False
            addresses.update((key, gva) for key, gva in zip(keys, gvas, strict=True) if 0 < gva < MEMCACHE_SSD_HIT_GVA)

        # Most steps have no deduplication. Avoid scanning their save plans again.
        if len(missing) < len(candidate_keys):
            self._plan_cross_layer_reuse(plans, missing, addresses)

        for request, request_groups in plans:
            save_keys: list[str] = []
            full_gvas: list[np.ndarray] = []
            partial_gvas: list[int] = []
            for group in request_groups:
                group_gvas = np.zeros(len(group.block_ids), dtype=np.int64)
                for index, key in group.full_keys:
                    gva = addresses.pop(key, 0)
                    if gva:
                        group_gvas[index] = gva
                        save_keys.append(key)
                full_gvas.append(group_gvas)
                partial_gva = addresses.pop(group.partial_key, 0) if group.partial_key is not None else 0
                partial_gvas.append(partial_gva)
                if partial_gva:
                    assert group.partial_key is not None
                    save_keys.append(group.partial_key)
            if full_gvas:
                request.save_keys = save_keys
                request.block_gvas_by_group_np = full_gvas
                request.block_ids_by_group_np = [group.block_ids for group in request_groups]
                request.block_gvas_np = full_gvas[0]
                request.partial_save_gva_per_group = partial_gvas
                request.gva_block_offset = 0
        return True

    # --- load path -----------------------------------------------------------

    def build_cross_layer_load_data(
        self,
        requests: list[ReqMeta],
        group_id: int,
        source_load_task: LayerTransferTask | None,
        step_save_data: SharedBlockData | None,
        temporary_save_data: SharedBlockData | None = None,
    ) -> tuple[SharedBlockData, SharedBlockData]:
        """Build the reader's ordinary loads and reverse copies from the source layer's addresses."""
        worker = self._worker
        block_size = worker.grouped_block_size[group_id]
        blocks_by_request = {}
        for request in requests:
            ids = (
                request.block_ids_by_group_np[group_id]
                if request.block_ids_by_group_np is not None
                else request.block_ids_by_group[group_id]
            )
            count = (request.target_token_len + block_size - 1) // block_size
            if len(ids) < count:
                raise ValueError(f"Missing block table for cross-layer KV read in request {request.req_id}")
            blocks_by_request[id(request)] = ids[:count]

        pages = np.unique(np.concatenate(list(blocks_by_request.values())))
        pages = pages[pages != 0]
        leased_gvas = np.zeros(pages.size, dtype=np.int64)
        written_gvas = np.zeros_like(leased_gvas)
        source_load_data = source_load_task.shared_block_data if source_load_task is not None else None
        for data, addresses in (
            (source_load_data, leased_gvas),
            (step_save_data, written_gvas),
            (temporary_save_data, written_gvas),
        ):
            if data is None:
                continue
            assert data.block_gvas_arr is not None
            positions = np.searchsorted(pages, data.block_ids_arr)
            indices = np.flatnonzero((positions < pages.size) & (data.block_gvas_arr > 0))
            indices = indices[pages[positions[indices]] == data.block_ids_arr[indices]]
            addresses[positions[indices]] = data.block_gvas_arr[indices]

        if source_load_task is not None:
            # The source layer may load its old tail before appending this step's tokens.
            partial_blocks = []
            for block_range in source_load_task.block_ranges:
                idx = block_range.partial_block_index
                ids = blocks_by_request[id(block_range.request)]
                if idx is not None and idx < len(ids):
                    partial_blocks.append(ids[idx])
            if partial_blocks:
                leased_gvas[np.isin(pages, partial_blocks)] = 0

        # These pages are a subset of this group's save candidates. Apply current
        # leases after invalidating any source load of the previous partial block.
        reuse = self._cross_layer_reuse.get(group_id)
        if reuse is not None:
            for resolved, addresses in ((reuse.leased, leased_gvas), (reuse.written, written_gvas)):
                if resolved:
                    addresses[np.searchsorted(pages, list(resolved))] = list(resolved.values())

        missing = (leased_gvas == 0) & (written_gvas == 0)
        if missing.any():
            # Save deduplication can skip a committed key or a key saved by another request.
            relevant = {pages[pos]: pos for pos in np.flatnonzero(missing | (written_gvas > 0))}
            keys_by_pos = {}
            for request in requests:
                hashes = get_block_hashes(request.block_hashes, block_size, worker.hash_block_size)
                full_hashes = min(request.target_token_len // block_size, len(hashes))
                for block_idx, block in enumerate(blocks_by_request[id(request)]):
                    pos = relevant.get(block)
                    if pos is None:
                        continue
                    if block_idx < full_hashes:
                        keys_by_pos[pos] = worker._make_layerwise_full_key(
                            group_id, block_hash_to_str(hashes[block_idx])
                        )
                        continue
                    if not missing[pos]:
                        continue
                    snapshot = worker._snapshot_keys.get(request.req_id, {}).get(group_id, {})
                    key = snapshot.get(block_idx)
                    # A retained snapshot for an earlier chunk may omit this step's tokens.
                    if key is not None and key == worker._make_layerwise_partial_key(
                        request, group_id, block_idx, request.target_token_len
                    ):
                        keys_by_pos[pos] = key
            written_by_key = {key: written_gvas[pos] for pos, key in keys_by_pos.items() if written_gvas[pos]}
            committed = defaultdict(list)
            for pos in np.flatnonzero(missing):
                key = keys_by_pos.get(pos)
                if key in written_by_key:
                    written_gvas[pos] = written_by_key[key]
                elif key is not None:
                    committed[key].append(pos)
            for keys in worker._layerwise_key_batches(list(committed)):
                addresses = self._lease_load_gvas(keys)
                if addresses is not None:
                    for key, gva in zip(keys, addresses, strict=True):
                        leased_gvas[committed[key]] = gva
            if np.any((leased_gvas == 0) & (written_gvas == 0)):
                raise RuntimeError("Cross-layer KV is missing from both the pool and this step's saves")

        written = written_gvas > 0
        return (
            SharedBlockData(pages[~written], leased_gvas[~written], [], []),
            SharedBlockData(pages[written], written_gvas[written], [], []),
        )

    def _prepare_load_gvas(self, requests: list[ReqMeta]) -> None:
        if not self._worker.use_layerwise_transfer:
            return

        plans: list[_LoadPlan] = []
        for request in requests:
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            plan = self._plan_load_gvas_for_request(request)
            if plan is None:
                self._fail_load_preparation(request)
                continue
            plans.append((request, *plan))

        for (request, groups, _), addresses in zip(plans, self._lease_step_load_gvas(plans), strict=True):
            if addresses is None:
                self._fail_load_preparation(request)
                continue
            partial_gvas = []
            for group, values in zip(groups, addresses, strict=True):
                if group.has_partial:
                    group.gvas[group.block_indices[:-1]] = values[:-1]
                    partial_gvas.append(values[-1])
                else:
                    group.gvas[group.block_indices] = values
                    partial_gvas.append(0)
            if groups:
                request.load_keys = [key for group in groups for key in group.keys]
                request.load_block_gvas_by_group_np = [group.gvas for group in groups]
                request.load_block_gvas_np = groups[0].gvas
                request.partial_load_gva_per_group = partial_gvas
                request.load_gva_block_offset = 0

    def _fail_load_preparation(self, request: ReqMeta) -> None:
        logger.error("Memcache load preparation failed for %s", request.req_id)
        self._worker._record_failed_request(request)
        assert request.load_spec is not None
        request.load_spec.can_load = False

    def _release_read_leases(self, keys: set[str]) -> None:
        if keys:
            result = self._worker.m_store.batch_remove_lease(list(keys))
            if result != 0:
                logger.error("AscendStore lease cleanup returned %s; backend TTL will reclaim leases", result)

    def finish_read_leases(self, requests: list[ReqMeta], terminal_req_ids: set[str]) -> None:
        """Release completed reads, keeping only public pages of continuing chunks."""
        worker = self._worker
        retention_deadline = time.monotonic() + READ_LEASE_REUSE_MIN_REMAINING_S
        self._retained_read_keys = {}
        keep: set[str] = set()
        for request in requests:
            if (
                request.req_id in terminal_req_ids
                or request.is_last_chunk is not False
                or request.load_spec is None
                or not request.load_spec.can_load
                or not request.can_save
            ):
                continue
            keys = {
                key
                for key in request.load_keys
                if key in self._public_read_leases and self._public_read_leases[key][1] > retention_deadline
            }
            if keys:
                self._retained_read_keys[request.req_id] = keys
                keep.update(keys)
        release = (worker._step_load_keys | self._public_read_leases.keys()) - keep
        worker._step_load_keys.clear()
        self._public_read_leases = {key: self._public_read_leases[key] for key in keep}
        self._release_read_leases(release)

    def _reuse_public_read_leases(self, plans: list[_LoadPlan], public_keys: dict[str, None]) -> dict[str, int]:
        worker = self._worker
        reuse_deadline = time.monotonic() + READ_LEASE_REUSE_MIN_REMAINING_S
        reused: dict[str, int] = {}
        for request, _, keys in plans:
            if request.load_spec is not None and request.load_spec.layerwise_previous_step:
                for key in self._retained_read_keys.get(request.req_id, ()):
                    if key in keys:
                        address, expiry = self._public_read_leases[key]
                        if expiry > reuse_deadline:
                            reused[key] = address
        self._retained_read_keys.clear()
        # Release entries that need to be reacquired before the new lease RPC.
        # Pages outside this step's window can be released after the forward.
        release = (self._public_read_leases.keys() & public_keys.keys()) - reused.keys() - worker._step_load_keys
        for key in release:
            del self._public_read_leases[key]
        self._release_read_leases(release)
        worker._step_load_keys.update(reused)
        return reused

    def _lease_step_load_gvas(self, plans: list[_LoadPlan]) -> Iterable[list[list[int]] | None]:
        public_keys: dict[str, None] = {}
        for _, _, request_keys in plans:
            public_keys.update(request_keys)

        public_gvas = self._reuse_public_read_leases(plans, public_keys)
        missing_keys: set[str] = set()
        keys = [key for key in public_keys if key not in public_gvas]
        if keys:
            addresses = self._lease_load_gvas(
                keys, missing_keys=missing_keys, cache_public=self._worker.layerwise_offload
            )
            if addresses is not None:
                public_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)

        for _, groups, request_public_keys in plans:
            private_keys: dict[str, None] = {}
            unavailable = False
            for group in groups:
                for index, key in enumerate(group.keys):
                    if key not in request_public_keys:
                        private_keys[key] = None
                    elif key not in public_gvas:
                        fallback = group.snapshot_fallbacks.get(index) if key in missing_keys else None
                        if fallback is None:
                            unavailable = True
                            break
                        group.keys[index] = fallback
                        private_keys[fallback] = None
                if unavailable:
                    break
            if unavailable:
                yield None
                continue

            private_gvas: dict[str, int] = {}
            if private_keys:
                keys = list(private_keys)
                addresses = self._lease_load_gvas(keys, retry_private=True)
                if addresses is not None:
                    private_gvas.update((key, gva) for key, gva in zip(keys, addresses, strict=True) if gva)
            if len(private_gvas) != len(private_keys):
                yield None
                continue
            yield [
                [public_gvas[key] if key in public_gvas else private_gvas[key] for key in group.keys]
                for group in groups
            ]

    def _lease_load_gvas(
        self,
        keys: list[str],
        *,
        retry_private: bool = False,
        missing_keys: set[str] | None = None,
        cache_public: bool = False,
    ) -> list[int] | None:
        worker = self._worker
        infos = worker.m_store.batch_get_key_info(keys)
        if infos is None or len(infos) != len(keys):
            logger.error("Memcache key-info response length mismatch")
            if missing_keys is not None:
                missing_keys.update(keys)
            return None
        readable_indices = []
        for index, (key, info) in enumerate(zip(keys, infos, strict=True)):
            size = info.size() if info is not None else 0
            if size and size > 0 and any(address > 0 for address in info.gva_list()):
                readable_indices.append(index)
            else:
                # A missing or empty public entry can still have a saved page
                # under this request's private key.
                if missing_keys is not None and size == 0:
                    missing_keys.add(key)
                logger.warning("load_gvas: key=%s has no readable GVA", key)

        gvas = [0] * len(keys)
        readable_keys = [keys[index] for index in readable_indices]
        new_keys = [key for key in readable_keys if key not in worker._step_load_keys]
        lease_expiration = time.monotonic() + LAYERWISE_READ_LEASE_TTL_MS / 1000
        results = worker.m_store.batch_add_lease(new_keys, LAYERWISE_READ_LEASE_TTL_MS) if new_keys else []
        if results is None or len(results) != len(new_keys):
            return None
        result_by_key = dict(zip(new_keys, results, strict=True))
        worker._step_load_keys.update(key for key, status in result_by_key.items() if status == 0)

        leased_indices = []
        for index, key in zip(readable_indices, readable_keys, strict=True):
            if key in worker._step_load_keys:
                leased_indices.append(index)
                continue
            status = result_by_key[key]
            if retry_private and status == MEMCACHE_UNMATCHED_STATE:
                for _ in range(PARTIAL_LEASE_RETRY_COUNT):
                    time.sleep(PARTIAL_LEASE_RETRY_INTERVAL_S)
                    retry = worker.m_store.batch_add_lease([key], LAYERWISE_READ_LEASE_TTL_MS)
                    if retry is None or len(retry) != 1:
                        return None
                    status = retry[0]
                    if status != MEMCACHE_UNMATCHED_STATE:
                        break
                if status == 0:
                    worker._step_load_keys.add(key)
                    leased_indices.append(index)
                    continue
            logger.warning("load_gvas: key=%s lease failed result=%d", key, status)

        # Refresh only after each lease pins the current allocation.
        if leased_indices:
            infos = worker.m_store.batch_get_key_info([keys[index] for index in leased_indices])
            if infos is None or len(infos) != len(leased_indices):
                return None
            for index, info in zip(leased_indices, infos, strict=True):
                if info is not None:
                    key = keys[index]
                    gva = next((address for address in info.gva_list() if 0 < address < MEMCACHE_SSD_HIT_GVA), 0)
                    gvas[index] = gva
                    if cache_public and gva and result_by_key.get(key) == 0:
                        self._public_read_leases[key] = (gva, lease_expiration)
        return gvas

    def _plan_load_gvas_for_request(self, request: ReqMeta) -> tuple[list[_LoadGroup], dict[str, None]] | None:
        worker = self._worker
        assert request.load_spec is not None
        cached_tokens = request.load_spec.kvpool_cached_tokens
        if not worker.layerwise_offload and not getattr(worker, "use_eagle", False):
            cached_tokens = request.load_spec.pool_hit_tokens
        if (
            getattr(worker, "use_eagle", False)
            and request.load_spec.kvpool_cached_tokens == request.target_token_len - 1
        ):
            # Full-hit path: the trailing block is recomputed and will be
            # re-stored by the normal save path, so never skip it here.
            logger.debug(
                "Reqid: %s full-hit tail recompute path, tail block will be re-stored",
                request.req_id,
            )
        block_hashes = request.block_hashes
        request.load_masks = worker._compute_reachable_load_masks(request, cached_tokens)

        groups: list[_LoadGroup] = []
        public_keys: dict[str, None] = {}
        restore_previous_step = worker.layerwise_offload and request.load_spec.layerwise_previous_step
        for group_id in range(worker.num_kv_cache_groups):
            if group_id not in worker.cacheable_group_ids:
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            group_block_size = worker.grouped_block_size[group_id]
            effective_block_size = group_block_size

            group_block_hashes = get_block_hashes(block_hashes, effective_block_size, worker.hash_block_size)
            load_start_block = (
                0 if worker.layerwise_offload else request.load_spec.vllm_cached_tokens // effective_block_size
            )
            cached_full_blocks = cached_tokens // effective_block_size
            if (
                worker.layerwise_offload
                and not request.load_spec.layerwise_previous_step
                and not getattr(worker, "use_eagle", False)
            ):
                # Restore the verified full page containing the adopted endpoint,
                # without extending the recovery window to the raw pool hit.
                cached_full_blocks = min(
                    (cached_tokens + effective_block_size - 1) // effective_block_size,
                    request.load_spec.pool_hit_tokens // effective_block_size,
                )
            full_blocks = min(cached_full_blocks, len(group_block_hashes))
            get_saved_key = None
            partial_block_index = None
            if restore_previous_step:
                snapshot = worker._get_layerwise_load_snapshot(request, group_id, cached_tokens, group_block_hashes)
                if snapshot is None:
                    groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                    continue
                full_blocks, get_saved_key = snapshot
                partial_block_index = worker._resolve_layerwise_load_partial(cached_tokens, effective_block_size)

            block_ids_by_group = (
                request.block_ids_by_group_np[group_id]
                if (request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np))
                else request.block_ids_np
            )
            if (
                worker.layerwise_offload
                and cached_tokens > 0
                and worker.group_uses_align_state[group_id]
                and group_id in worker._reused_layers_by_group
            ):
                endpoint_block = (cached_tokens - 1) // effective_block_size
                if (
                    block_ids_by_group is None
                    or endpoint_block >= len(block_ids_by_group)
                    or block_ids_by_group[endpoint_block] == 0
                ):
                    raise ValueError("Recurrent cache endpoint has no allocated state page")
            if block_ids_by_group is None:
                if get_saved_key is not None:
                    return None
                groups.append(_LoadGroup(np.zeros(0, dtype=np.int64), [], [], False, {}))
                continue
            full_len = len(block_ids_by_group)

            if partial_block_index is not None and (
                partial_block_index < load_start_block or partial_block_index >= full_len
            ):
                return None

            if load_start_block >= full_blocks and partial_block_index is None:
                groups.append(_LoadGroup(np.zeros(full_len, dtype=np.int64), [], [], False, {}))
                continue

            group_load_mask = (
                request.load_masks[group_id]
                if request.load_masks is not None and group_id < len(request.load_masks)
                else None
            )
            block_indices = [
                block_idx
                for block_idx in _select_block_indices(load_start_block, full_blocks, group_load_mask)
                if block_idx != partial_block_index
            ]
            if any(block_idx >= full_len for block_idx in block_indices):
                logger.error(
                    "Memcache load range exceeds allocated blocks: req=%s group=%d "
                    "load_blocks=[%d,%d) allocated_blocks=%d",
                    request.req_id,
                    group_id,
                    load_start_block,
                    full_blocks,
                    full_len,
                )
                return None

            if group_id in getattr(worker, "glm54_window_groups", ()):
                if any(block_ids_by_group[i] <= 0 for i in block_indices):
                    logger.error("Missing GLM-5.4 window destination: req=%s group=%d", request.req_id, group_id)
                    return None

            keys: list[str] = []
            snapshot_fallbacks: dict[int, str] = {}
            private_snapshot = (
                worker._snapshot_keys.get(request.req_id, {}).get(group_id, {}) if restore_previous_step else {}
            )
            if partial_block_index is not None:
                block_indices.append(partial_block_index)
            for block_idx in block_indices:
                if get_saved_key is not None:
                    saved_key = get_saved_key(block_idx)
                    if saved_key is None:
                        return None
                    key, is_public = saved_key
                else:
                    block_hash = block_hash_to_str(group_block_hashes[block_idx])
                    key = worker._make_layerwise_full_key(group_id, block_hash)
                    is_public = True
                if is_public:
                    public_keys[key] = None
                    if block_idx in private_snapshot:
                        snapshot_fallbacks[len(keys)] = private_snapshot[block_idx]
                keys.append(key)
            groups.append(
                _LoadGroup(
                    np.zeros(full_len, dtype=np.int64),
                    block_indices,
                    keys,
                    partial_block_index is not None,
                    snapshot_fallbacks,
                )
            )
        return groups, public_keys
