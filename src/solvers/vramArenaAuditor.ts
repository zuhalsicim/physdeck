// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { DeterministicRng } from "../math/prng.ts";
import { strParam, type DeckParams } from "../types.ts";

export const VRAM_ARENA_BYTES = 16_777_216;
export const VRAM_PAGE_BYTES = 4_096;
export const VRAM_PAGE_COUNT = 4_096;
export const VRAM_GRID_DIM = 64;
export const BASE_ALIGN_BYTES = 256;

export const VRAM_HEATMAP_X = 20;
export const VRAM_HEATMAP_Y = 188;
export const VRAM_CELL_W = 9;
export const VRAM_CELL_H = 5;
export const VRAM_HEATMAP_W = VRAM_GRID_DIM * VRAM_CELL_W;
export const VRAM_HEATMAP_H = VRAM_GRID_DIM * VRAM_CELL_H;

export type VramResourceKind = "linear" | "optimal";

export const PAGE_FREE = 0;
export const PAGE_LINEAR_ONLY = 1;
export const PAGE_OPTIMAL_ONLY = 2;
export const PAGE_SAME_KIND_SHARED = 3;
export const PAGE_HAZARD_CONFLICT = 4;

export interface VramAllocation {
  readonly id: number;
  readonly offset: number;
  readonly size: number;
  readonly kind: VramResourceKind;
}

export interface VramFreeBlock {
  offset: number;
  size: number;
}

export interface VramAuditReport {
  readonly overlapCount: number;
  readonly granularityHazardPages: number;
  readonly freeFragmentCount: number;
  readonly allocatedBytes: number;
  readonly freeBytes: number;
  readonly freePages: number;
  readonly linearOnlyPages: number;
  readonly optimalOnlyPages: number;
  readonly sharedSameKindPages: number;
  readonly hazardCells4k: number;
}

export interface VramSuballocState {
  readonly seed: number;
  readonly rng: DeterministicRng;
  readonly allocations: VramAllocation[];
  readonly freeList: VramFreeBlock[];
  readonly pageHeatmap: Uint8Array;
  readonly scratchGranMasks: Uint8Array;
  readonly scratchLinear4k: Uint16Array;
  readonly scratchOptimal4k: Uint16Array;
  nextAllocId: number;
  opCounter: number;
  totalAllocs: number;
  totalFrees: number;
  lastKind: VramResourceKind;
  lastGuardActive: boolean;
  lastGranularityBytes: number;
  overlapCount: number;
  granularityHazardPages: number;
  freeFragmentCount: number;
  allocatedBytes: number;
  freeBytes: number;
  freePages: number;
  linearOnlyPages: number;
  optimalOnlyPages: number;
  sharedSameKindPages: number;
  hazardCells4k: number;
  inspectedPage: number;
}

export function parseGranularityBytes(params: DeckParams): number {
  const raw = strParam(params, "pageGranularityBytes", "4096");
  if (raw === "1024") {
    return 1024;
  }
  if (raw === "65536") {
    return 65536;
  }
  return 4096;
}

export function auditVramArena(state: VramSuballocState, params: DeckParams): VramAuditReport {
  const granularityBytes = parseGranularityBytes(params);

  let overlapCount = 0;
  let allocatedBytes = 0;
  for (let i = 0; i < state.allocations.length; i += 1) {
    const curr = state.allocations[i];
    if (curr === undefined) {
      continue;
    }
    allocatedBytes += curr.size;
    if (curr.offset < 0 || curr.size <= 0 || curr.offset + curr.size > VRAM_ARENA_BYTES) {
      overlapCount += 1;
    }
    if (i + 1 < state.allocations.length) {
      const next = state.allocations[i + 1];
      if (next !== undefined && curr.offset + curr.size > next.offset) {
        overlapCount += 1;
      }
    }
  }

  let freeBytes = 0;
  for (let i = 0; i < state.freeList.length; i += 1) {
    const blk = state.freeList[i];
    if (blk === undefined) {
      continue;
    }
    freeBytes += blk.size;
    if (i + 1 < state.freeList.length) {
      const next = state.freeList[i + 1];
      if (next !== undefined && blk.offset + blk.size > next.offset) {
        overlapCount += 1;
      }
    }
  }

  const numGranPages = Math.floor(VRAM_ARENA_BYTES / granularityBytes);
  const granMasks = state.scratchGranMasks;
  granMasks.fill(0, 0, numGranPages);
  const linearCounts4k = state.scratchLinear4k;
  linearCounts4k.fill(0);
  const optimalCounts4k = state.scratchOptimal4k;
  optimalCounts4k.fill(0);

  for (const alloc of state.allocations) {
    const bit = alloc.kind === "linear" ? 1 : 2;
    const firstGran = Math.floor(alloc.offset / granularityBytes);
    const lastGran = Math.floor((alloc.offset + alloc.size - 1) / granularityBytes);
    for (let gp = firstGran; gp <= lastGran; gp += 1) {
      if (gp >= 0 && gp < numGranPages) {
        granMasks[gp] = (granMasks[gp] ?? 0) | bit;
      }
    }

    const first4k = Math.floor(alloc.offset / VRAM_PAGE_BYTES);
    const last4k = Math.floor((alloc.offset + alloc.size - 1) / VRAM_PAGE_BYTES);
    for (let p = first4k; p <= last4k; p += 1) {
      if (p >= 0 && p < VRAM_PAGE_COUNT) {
        if (alloc.kind === "linear") {
          linearCounts4k[p] = (linearCounts4k[p] ?? 0) + 1;
        } else {
          optimalCounts4k[p] = (optimalCounts4k[p] ?? 0) + 1;
        }
      }
    }
  }

  let granularityHazardPages = 0;
  for (let gp = 0; gp < numGranPages; gp += 1) {
    if (((granMasks[gp] ?? 0) & 3) === 3) {
      granularityHazardPages += 1;
    }
  }

  let freePages = 0;
  let linearOnlyPages = 0;
  let optimalOnlyPages = 0;
  let sharedSameKindPages = 0;
  let hazardCells4k = 0;

  for (let p = 0; p < VRAM_PAGE_COUNT; p += 1) {
    const lin = linearCounts4k[p] ?? 0;
    const opt = optimalCounts4k[p] ?? 0;
    const total = lin + opt;

    if (total === 0) {
      state.pageHeatmap[p] = PAGE_FREE;
      freePages += 1;
      continue;
    }

    let cellConflict = false;
    if (granularityBytes >= VRAM_PAGE_BYTES) {
      const gp = Math.floor((p * VRAM_PAGE_BYTES) / granularityBytes);
      cellConflict = ((granMasks[gp] ?? 0) & 3) === 3;
    } else {
      const subPages = Math.floor(VRAM_PAGE_BYTES / granularityBytes);
      const baseGp = p * subPages;
      for (let s = 0; s < subPages; s += 1) {
        if (((granMasks[baseGp + s] ?? 0) & 3) === 3) {
          cellConflict = true;
          break;
        }
      }
    }

    if (cellConflict) {
      state.pageHeatmap[p] = PAGE_HAZARD_CONFLICT;
      hazardCells4k += 1;
    } else if (total > 1) {
      state.pageHeatmap[p] = PAGE_SAME_KIND_SHARED;
      sharedSameKindPages += 1;
    } else if (lin === 1) {
      state.pageHeatmap[p] = PAGE_LINEAR_ONLY;
      linearOnlyPages += 1;
    } else {
      state.pageHeatmap[p] = PAGE_OPTIMAL_ONLY;
      optimalOnlyPages += 1;
    }
  }

  state.overlapCount = overlapCount;
  state.granularityHazardPages = granularityHazardPages;
  state.freeFragmentCount = state.freeList.length;
  state.allocatedBytes = allocatedBytes;
  state.freeBytes = freeBytes;
  state.freePages = freePages;
  state.linearOnlyPages = linearOnlyPages;
  state.optimalOnlyPages = optimalOnlyPages;
  state.sharedSameKindPages = sharedSameKindPages;
  state.hazardCells4k = hazardCells4k;

  return {
    overlapCount,
    granularityHazardPages,
    freeFragmentCount: state.freeList.length,
    allocatedBytes,
    freeBytes,
    freePages,
    linearOnlyPages,
    optimalOnlyPages,
    sharedSameKindPages,
    hazardCells4k,
  };
}
