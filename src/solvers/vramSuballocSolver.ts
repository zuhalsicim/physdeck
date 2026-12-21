// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { DeterministicRng } from "../math/prng.ts";
import { alignUpBytes } from "../math/scalar.ts";
import { boolParam, numParam, type DeckParams } from "../types.ts";
import {
  BASE_ALIGN_BYTES,
  PAGE_FREE,
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_ARENA_BYTES,
  VRAM_CELL_H,
  VRAM_CELL_W,
  VRAM_GRID_DIM,
  VRAM_HEATMAP_H,
  VRAM_HEATMAP_W,
  VRAM_HEATMAP_X,
  VRAM_HEATMAP_Y,
  VRAM_PAGE_BYTES,
  VRAM_PAGE_COUNT,
  auditVramArena,
  parseGranularityBytes,
  type VramAllocation,
  type VramAuditReport,
  type VramFreeBlock,
  type VramResourceKind,
  type VramSuballocState,
} from "./vramArenaAuditor.ts";

export {
  PAGE_FREE,
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_ARENA_BYTES,
  VRAM_CELL_H,
  VRAM_CELL_W,
  VRAM_GRID_DIM,
  VRAM_HEATMAP_H,
  VRAM_HEATMAP_W,
  VRAM_HEATMAP_X,
  VRAM_HEATMAP_Y,
  VRAM_PAGE_BYTES,
  VRAM_PAGE_COUNT,
  alignUpBytes,
  auditVramArena,
  parseGranularityBytes,
  type VramAllocation,
  type VramAuditReport,
  type VramFreeBlock,
  type VramResourceKind,
  type VramSuballocState,
};

function findPrevAllocation(
  allocations: readonly VramAllocation[],
  freeStart: number,
): VramAllocation | undefined {
  let lo = 0;
  let hi = allocations.length - 1;
  let best: VramAllocation | undefined;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const cand = allocations[mid];
    if (cand === undefined) {
      break;
    }
    if (cand.offset + cand.size <= freeStart) {
      best = cand;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return best;
}

function findNextAllocation(
  allocations: readonly VramAllocation[],
  freeEnd: number,
): VramAllocation | undefined {
  let lo = 0;
  let hi = allocations.length - 1;
  let best: VramAllocation | undefined;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const cand = allocations[mid];
    if (cand === undefined) {
      break;
    }
    if (cand.offset >= freeEnd) {
      best = cand;
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }
  return best;
}

function insertAllocationSorted(allocations: VramAllocation[], item: VramAllocation): void {
  let lo = 0;
  let hi = allocations.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    const existing = allocations[mid];
    if (existing !== undefined && existing.offset < item.offset) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  allocations.splice(lo, 0, item);
}

export function allocateVramBlock(
  state: VramSuballocState,
  kind: VramResourceKind,
  requestedBytes: number,
  guardActive: boolean,
  granularityBytes: number,
): VramAllocation | undefined {
  const size = alignUpBytes(
    Math.max(BASE_ALIGN_BYTES, Math.floor(requestedBytes)),
    BASE_ALIGN_BYTES,
  );
  if (size > VRAM_ARENA_BYTES) {
    return undefined;
  }

  for (let i = 0; i < state.freeList.length; i += 1) {
    const freeBlk = state.freeList[i];
    if (freeBlk === undefined || freeBlk.size < size) {
      continue;
    }

    const freeStart = freeBlk.offset;
    const freeEnd = freeStart + freeBlk.size;
    let candStart = alignUpBytes(freeStart, BASE_ALIGN_BYTES);
    let maxAllowedEnd = freeEnd;

    if (guardActive) {
      const prev = findPrevAllocation(state.allocations, freeStart);
      if (prev !== undefined && prev.kind !== kind) {
        const prevLastPage = Math.floor((prev.offset + prev.size - 1) / granularityBytes);
        const minSafeOffset = (prevLastPage + 1) * granularityBytes;
        if (candStart < minSafeOffset) {
          candStart = alignUpBytes(minSafeOffset, BASE_ALIGN_BYTES);
        }
      }

      const next = findNextAllocation(state.allocations, freeEnd);
      if (next !== undefined && next.kind !== kind) {
        const nextFirstPage = Math.floor(next.offset / granularityBytes);
        const maxSafeEnd = nextFirstPage * granularityBytes;
        if (maxSafeEnd < maxAllowedEnd) {
          maxAllowedEnd = maxSafeEnd;
        }
      }
    }

    if (candStart + size <= maxAllowedEnd) {
      const remainders: VramFreeBlock[] = [];
      if (candStart > freeStart) {
        remainders.push({ offset: freeStart, size: candStart - freeStart });
      }
      const allocEnd = candStart + size;
      if (allocEnd < freeEnd) {
        remainders.push({ offset: allocEnd, size: freeEnd - allocEnd });
      }
      state.freeList.splice(i, 1, ...remainders);

      const created: VramAllocation = {
        id: state.nextAllocId,
        offset: candStart,
        size,
        kind,
      };
      state.nextAllocId += 1;
      state.totalAllocs += 1;
      state.lastKind = kind;
      insertAllocationSorted(state.allocations, created);
      return created;
    }
  }

  return undefined;
}

export function freeVramBlockAtIndex(state: VramSuballocState, allocIndex: number): boolean {
  if (allocIndex < 0 || allocIndex >= state.allocations.length) {
    return false;
  }
  const removed = state.allocations.splice(allocIndex, 1)[0];
  if (removed === undefined) {
    return false;
  }

  let insertIdx = 0;
  while (insertIdx < state.freeList.length) {
    const blk = state.freeList[insertIdx];
    if (blk === undefined || blk.offset > removed.offset) {
      break;
    }
    insertIdx += 1;
  }

  const restored: VramFreeBlock = { offset: removed.offset, size: removed.size };
  state.freeList.splice(insertIdx, 0, restored);

  const right = state.freeList[insertIdx + 1];
  if (restored.offset + restored.size === right?.offset) {
    restored.size += right.size;
    state.freeList.splice(insertIdx + 1, 1);
  }

  if (insertIdx > 0) {
    const left = state.freeList[insertIdx - 1];
    if (left !== undefined && left.offset + left.size === restored.offset) {
      left.size += restored.size;
      state.freeList.splice(insertIdx, 1);
    }
  }

  state.totalFrees += 1;
  return true;
}

export function drainAllVramBlocks(state: VramSuballocState): void {
  while (state.allocations.length > 0) {
    freeVramBlockAtIndex(state, state.rng.nextInt(0, state.allocations.length));
  }
}

export function syncVramGuardTransition(state: VramSuballocState, params: DeckParams): void {
  const guardActive = boolParam(params, "granularityGuard", true);
  const granularityBytes = parseGranularityBytes(params);

  if (guardActive && (!state.lastGuardActive || granularityBytes > state.lastGranularityBytes)) {
    const snapshot = state.allocations.map((a) => ({ kind: a.kind, size: a.size }));
    drainAllVramBlocks(state);
    for (const item of snapshot) {
      allocateVramBlock(state, item.kind, item.size, true, granularityBytes);
    }
  }

  state.lastGuardActive = guardActive;
  state.lastGranularityBytes = granularityBytes;
}

function sampleNextAllocationSpec(
  state: VramSuballocState,
  allocSizeKb: number,
): { kind: VramResourceKind; bytes: number } {
  state.opCounter += 1;
  const flip = state.opCounter % 4 !== 0;
  const kind: VramResourceKind = flip
    ? state.lastKind === "linear"
      ? "optimal"
      : "linear"
    : state.rng.nextFloat() < 0.5
      ? "linear"
      : "optimal";

  const clampedKb = Math.min(512, Math.max(4, allocSizeKb));
  if (state.opCounter % 3 === 1 || clampedKb <= 8) {
    return { kind, bytes: (3 + state.rng.nextInt(0, 12)) * BASE_ALIGN_BYTES };
  }

  const maxBytes = clampedKb * 1024;
  let blocks = Math.max(
    5,
    Math.floor((maxBytes * state.rng.nextRange(0.22, 1.0)) / BASE_ALIGN_BYTES),
  );
  if (blocks % 16 === 0) {
    blocks += 1 + state.rng.nextInt(0, 7);
  }
  return { kind, bytes: blocks * BASE_ALIGN_BYTES };
}

export function createVramSuballocState(seed: number, params: DeckParams): VramSuballocState {
  const rng = new DeterministicRng(seed);
  const guardActive = boolParam(params, "granularityGuard", true);
  const granularityBytes = parseGranularityBytes(params);
  const allocSizeKb = numParam(params, "allocSizeKb", 64);

  const state: VramSuballocState = {
    seed,
    rng,
    allocations: [],
    freeList: [{ offset: 0, size: VRAM_ARENA_BYTES }],
    pageHeatmap: new Uint8Array(VRAM_PAGE_COUNT),
    scratchGranMasks: new Uint8Array(VRAM_ARENA_BYTES / 1024),
    scratchLinear4k: new Uint16Array(VRAM_PAGE_COUNT),
    scratchOptimal4k: new Uint16Array(VRAM_PAGE_COUNT),
    nextAllocId: 1,
    opCounter: 0,
    totalAllocs: 0,
    totalFrees: 0,
    lastKind: "optimal",
    lastGuardActive: guardActive,
    lastGranularityBytes: granularityBytes,
    overlapCount: 0,
    granularityHazardPages: 0,
    freeFragmentCount: 1,
    allocatedBytes: 0,
    freeBytes: VRAM_ARENA_BYTES,
    freePages: VRAM_PAGE_COUNT,
    linearOnlyPages: 0,
    optimalOnlyPages: 0,
    sharedSameKindPages: 0,
    hazardCells4k: 0,
    inspectedPage: 0,
  };

  const seedEnvelopeKb = Math.max(allocSizeKb, 112);
  for (let i = 0; i < 84; i += 1) {
    const envelope = i % 3 === 0 ? Math.min(320, seedEnvelopeKb * 2) : seedEnvelopeKb;
    const spec = sampleNextAllocationSpec(state, envelope);
    allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
  }
  for (let f = 0; f < 14; f += 1) {
    if (state.allocations.length > 8) {
      freeVramBlockAtIndex(state, state.rng.nextInt(0, state.allocations.length));
    }
  }
  for (let i = 0; i < 16; i += 1) {
    const spec = sampleNextAllocationSpec(state, seedEnvelopeKb);
    allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
  }

  auditVramArena(state, params);
  return state;
}

export function stepVramSuballoc(state: VramSuballocState, params: DeckParams, substeps = 1): void {
  syncVramGuardTransition(state, params);
  const autoChurn = boolParam(params, "autoChurn", true);
  const frames = Math.max(1, Math.floor(substeps));

  if (autoChurn) {
    const guardActive = boolParam(params, "granularityGuard", true);
    const granularityBytes = parseGranularityBytes(params);
    const allocSizeKb = numParam(params, "allocSizeKb", 64);

    for (let s = 0; s < frames * 2; s += 1) {
      const occupancyRatio = state.allocatedBytes / VRAM_ARENA_BYTES;
      const shouldFree =
        state.allocations.length > 0 &&
        (occupancyRatio > 0.62 || (state.allocations.length > 10 && state.rng.nextFloat() < 0.36));

      if (shouldFree) {
        freeVramBlockAtIndex(state, state.rng.nextInt(0, state.allocations.length));
      } else {
        const spec = sampleNextAllocationSpec(state, allocSizeKb);
        const created = allocateVramBlock(
          state,
          spec.kind,
          spec.bytes,
          guardActive,
          granularityBytes,
        );
        if (created === undefined && state.allocations.length > 0) {
          freeVramBlockAtIndex(state, state.rng.nextInt(0, state.allocations.length));
        }
      }
    }
  }

  auditVramArena(state, params);
}

export function applyVramSuballocAction(
  state: VramSuballocState,
  actionId: string,
  params: DeckParams,
): void {
  syncVramGuardTransition(state, params);
  const guardActive = boolParam(params, "granularityGuard", true);
  const granularityBytes = parseGranularityBytes(params);
  const allocSizeKb = numParam(params, "allocSizeKb", 64);

  if (actionId === "alloc-burst") {
    for (let i = 0; i < 12; i += 1) {
      const spec = sampleNextAllocationSpec(state, allocSizeKb);
      allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
    }
  } else if (actionId === "free-half") {
    const targetRemove = Math.floor(state.allocations.length / 2);
    for (let i = 0; i < targetRemove && state.allocations.length > 0; i += 1) {
      freeVramBlockAtIndex(state, state.rng.nextInt(0, state.allocations.length));
    }
  } else if (actionId === "drain-all") {
    drainAllVramBlocks(state);
  }

  auditVramArena(state, params);
}

export function inspectVramAtNormalized(
  state: VramSuballocState,
  normX: number,
  normY: number,
): void {
  const px = normX * 960;
  const py = normY * 540;

  if (py >= 38 && py <= 130 && px >= 20 && px <= 940) {
    const ratio = Math.min(0.9999, Math.max(0, (px - 20) / 920));
    state.inspectedPage = Math.floor(ratio * VRAM_PAGE_COUNT);
    return;
  }

  if (
    px >= VRAM_HEATMAP_X &&
    px < VRAM_HEATMAP_X + VRAM_HEATMAP_W &&
    py >= VRAM_HEATMAP_Y &&
    py < VRAM_HEATMAP_Y + VRAM_HEATMAP_H
  ) {
    const col = Math.floor((px - VRAM_HEATMAP_X) / VRAM_CELL_W);
    const row = Math.floor((py - VRAM_HEATMAP_Y) / VRAM_CELL_H);
    const page = row * VRAM_GRID_DIM + col;
    if (page >= 0 && page < VRAM_PAGE_COUNT) {
      state.inspectedPage = page;
    }
  }
}
