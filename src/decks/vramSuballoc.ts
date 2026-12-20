import { DeterministicRng } from "../core/prng.ts";
import {
  boolParam,
  numParam,
  strParam,
  type DeckAction,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type DeckPreset,
  type MetricStatus,
  type SimulationDeck,
} from "../core/types.ts";

export const VRAM_ARENA_BYTES = 16_777_216;
export const VRAM_PAGE_BYTES = 4_096;
export const VRAM_PAGE_COUNT = 4_096;
const GRID_DIM = 64;
const BASE_ALIGN_BYTES = 256;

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

const VRAM_WGSL_SOURCE = `struct GpuAlloc {
  offset : u32,
  size : u32,
  kind : u32,
  allocId : u32,
};

struct AuditUniforms {
  allocCount : u32,
  granularityBytes : u32,
  arenaBytes : u32,
  pageCount4k : u32,
};

@group(0) @binding(0) var<storage, read> allocs : array<GpuAlloc>;
@group(0) @binding(1) var<storage, read_write> pageStateOut : array<u32>;
@group(0) @binding(2) var<storage, read_write> overlapFlags : array<u32>;
@group(0) @binding(3) var<uniform> audit : AuditUniforms;

@compute @workgroup_size(64)
fn audit_vram_pages(@builtin(global_invocation_id) gid : vec3<u32>) {
  let pageIdx = gid.x;
  if (pageIdx >= audit.pageCount4k) {
    return;
  }

  let pageStart = pageIdx * 4096u;
  let pageEnd = pageStart + 4096u;
  let safeGran = max(audit.granularityBytes, 256u);

  var linearHits4k : u32 = 0u;
  var optimalHits4k : u32 = 0u;
  var subLinMask : u32 = 0u;
  var subOptMask : u32 = 0u;

  if (safeGran >= 4096u) {
    let granStart = (pageStart / safeGran) * safeGran;
    let granEnd = granStart + safeGran;
    for (var i : u32 = 0u; i < audit.allocCount; i = i + 1u) {
      let a = allocs[i];
      let aEnd = a.offset + a.size;
      if (a.offset < pageEnd && aEnd > pageStart) {
        if (a.kind == 0u) {
          linearHits4k = linearHits4k + 1u;
        } else {
          optimalHits4k = optimalHits4k + 1u;
        }
      }
      if (a.offset < granEnd && aEnd > granStart) {
        if (a.kind == 0u) {
          subLinMask = 1u;
        } else {
          subOptMask = 1u;
        }
      }
    }
  } else {
    let subPages = min(16u, 4096u / safeGran);
    for (var i : u32 = 0u; i < audit.allocCount; i = i + 1u) {
      let a = allocs[i];
      let aEnd = a.offset + a.size;
      if (a.offset < pageEnd && aEnd > pageStart) {
        if (a.kind == 0u) {
          linearHits4k = linearHits4k + 1u;
        } else {
          optimalHits4k = optimalHits4k + 1u;
        }
        for (var s : u32 = 0u; s < subPages; s = s + 1u) {
          let sStart = pageStart + s * safeGran;
          let sEnd = sStart + safeGran;
          if (a.offset < sEnd && aEnd > sStart) {
            let bit = 1u << s;
            if (a.kind == 0u) {
              subLinMask = subLinMask | bit;
            } else {
              subOptMask = subOptMask | bit;
            }
          }
        }
      }
    }
  }

  var stateCode : u32 = 0u;
  let totalHits = linearHits4k + optimalHits4k;
  if ((subLinMask & subOptMask) > 0u && totalHits > 0u) {
    stateCode = 4u;
  } else if (totalHits > 1u) {
    stateCode = 3u;
  } else if (linearHits4k == 1u) {
    stateCode = 1u;
  } else if (optimalHits4k == 1u) {
    stateCode = 2u;
  }
  pageStateOut[pageIdx] = stateCode;

  if (pageIdx < audit.allocCount && pageIdx + 1u < audit.allocCount) {
    let left = allocs[pageIdx];
    let right = allocs[pageIdx + 1u];
    overlapFlags[pageIdx] = select(0u, 1u, left.offset + left.size > right.offset);
  }
}
`;

export function alignUpBytes(value: number, alignment: number): number {
  const rem = value % alignment;
  return rem === 0 ? value : value + (alignment - rem);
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

/**
 * Sorted free-list sub-allocation honoring either Lean 4 verified two-sided
 * bufferImageGranularity page separation or naive 256-byte resource alignment.
 */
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

/**
 * Frees an allocation at the specified sorted index and immediately coalesces
 * adjacent free intervals in the sorted free list.
 */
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

/**
 * Drains every live allocation individually through the real neighbor-coalescing
 * free path, proving the sorted free list collapses back to 1 block of 16,777,216 bytes.
 */
export function drainAllVramBlocks(state: VramSuballocState): void {
  while (state.allocations.length > 0) {
    const idx = state.rng.nextInt(0, state.allocations.length);
    freeVramBlockAtIndex(state, idx);
  }
}

function repackWithActiveGuard(state: VramSuballocState, granularityBytes: number): void {
  const snapshot = state.allocations.map((a) => ({ kind: a.kind, size: a.size }));
  drainAllVramBlocks(state);
  for (const item of snapshot) {
    allocateVramBlock(state, item.kind, item.size, true, granularityBytes);
  }
}

/**
 * Audits interval disjointness, active bufferImageGranularity page conflicts,
 * 4 KB page heatmap occupancy states, and free-list fragmentation.
 */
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

    let cellHasGranularityConflict = false;
    if (granularityBytes >= VRAM_PAGE_BYTES) {
      const gp = Math.floor((p * VRAM_PAGE_BYTES) / granularityBytes);
      cellHasGranularityConflict = ((granMasks[gp] ?? 0) & 3) === 3;
    } else {
      const subPages = Math.floor(VRAM_PAGE_BYTES / granularityBytes);
      const baseGp = p * subPages;
      for (let s = 0; s < subPages; s += 1) {
        if (((granMasks[baseGp + s] ?? 0) & 3) === 3) {
          cellHasGranularityConflict = true;
          break;
        }
      }
    }

    if (cellHasGranularityConflict) {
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
  // Mix small sub-page uniform/descriptor slices with multi-page buffers & mipmapped images
  if (state.opCounter % 3 === 1 || clampedKb <= 8) {
    const blocks256 = 3 + state.rng.nextInt(0, 12); // 768 B .. 3584 B (non-4KB-multiple)
    return { kind, bytes: blocks256 * BASE_ALIGN_BYTES };
  }

  const maxBytes = clampedKb * 1024;
  let blocks = Math.max(5, Math.floor((maxBytes * state.rng.nextRange(0.22, 1.0)) / BASE_ALIGN_BYTES));
  if (blocks % 16 === 0) {
    blocks += 1 + state.rng.nextInt(0, 7);
  }
  return { kind, bytes: blocks * BASE_ALIGN_BYTES };
}

function runSingleChurnOp(state: VramSuballocState, params: DeckParams): void {
  const guardActive = boolParam(params, "granularityGuard", true);
  const granularityBytes = parseGranularityBytes(params);
  const allocSizeKb = numParam(params, "allocSizeKb", 64);

  const occupancyRatio = state.allocatedBytes / VRAM_ARENA_BYTES;
  const shouldFree =
    state.allocations.length > 0 &&
    (occupancyRatio > 0.62 || (state.allocations.length > 10 && state.rng.nextFloat() < 0.36));

  if (shouldFree) {
    const victimIdx = state.rng.nextInt(0, state.allocations.length);
    freeVramBlockAtIndex(state, victimIdx);
  } else {
    const spec = sampleNextAllocationSpec(state, allocSizeKb);
    const created = allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
    if (created === undefined && state.allocations.length > 0) {
      const victimIdx = state.rng.nextInt(0, state.allocations.length);
      freeVramBlockAtIndex(state, victimIdx);
    }
  }
}

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "toggle",
    key: "granularityGuard",
    label: "Lean 4 bufferImageGranularity Guard",
  },
  {
    kind: "select",
    key: "pageGranularityBytes",
    label: "Device bufferImageGranularity",
    options: [
      { value: "4096", label: "4096 B (4 KB Standard)" },
      { value: "1024", label: "1024 B (1 KB RDNA)" },
      { value: "65536", label: "65536 B (64 KB High-Gran)" },
    ],
  },
  {
    kind: "toggle",
    key: "autoChurn",
    label: "Continuous Mixed Workload Churn",
  },
  {
    kind: "slider",
    key: "allocSizeKb",
    label: "Target Allocation Envelope",
    min: 4,
    max: 512,
    step: 4,
    unit: "KB",
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "alloc-burst", label: "Allocate Mixed Burst (x12)" },
  { id: "free-half", label: "Free 50% Random" },
  { id: "drain-all", label: "Full Drain (Coalesce to 1 Block)" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "verified-zero-hazard",
    label: "Verified Zero-Hazard Churn",
    params: {
      granularityGuard: true,
      pageGranularityBytes: "4096",
      autoChurn: true,
      allocSizeKb: 64,
    },
  },
  {
    id: "naive-aliasing-bug",
    label: "Naive Alignment Aliasing Bug",
    params: {
      granularityGuard: false,
      pageGranularityBytes: "4096",
      autoChurn: true,
      allocSizeKb: 24,
    },
  },
  {
    id: "high-granularity-stress",
    label: "64 KB High-Granularity Stress",
    params: {
      granularityGuard: true,
      pageGranularityBytes: "65536",
      autoChurn: true,
      allocSizeKb: 96,
    },
  },
];

function defaultParams(): DeckParams {
  return {
    granularityGuard: true,
    pageGranularityBytes: "4096",
    autoChurn: true,
    allocSizeKb: 64,
  };
}

function createState(seed: number, params: DeckParams): VramSuballocState {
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

  // Seed richer initial mixed arena population (~18-25% utilization) so strip & 64x64 heatmap read clearly
  const seedEnvelopeKb = Math.max(allocSizeKb, 112);
  for (let i = 0; i < 84; i += 1) {
    const envelope = i % 3 === 0 ? Math.min(320, seedEnvelopeKb * 2) : seedEnvelopeKb;
    const spec = sampleNextAllocationSpec(state, envelope);
    allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
  }
  for (let f = 0; f < 14; f += 1) {
    if (state.allocations.length > 8) {
      const idx = state.rng.nextInt(0, state.allocations.length);
      freeVramBlockAtIndex(state, idx);
    }
  }
  for (let i = 0; i < 16; i += 1) {
    const spec = sampleNextAllocationSpec(state, seedEnvelopeKb);
    allocateVramBlock(state, spec.kind, spec.bytes, guardActive, granularityBytes);
  }

  auditVramArena(state, params);
  return state;
}

function syncGuardTransition(state: VramSuballocState, params: DeckParams): void {
  const guardActive = boolParam(params, "granularityGuard", true);
  const granularityBytes = parseGranularityBytes(params);

  if (
    guardActive &&
    (!state.lastGuardActive || granularityBytes > state.lastGranularityBytes)
  ) {
    repackWithActiveGuard(state, granularityBytes);
  }

  state.lastGuardActive = guardActive;
  state.lastGranularityBytes = granularityBytes;
}

function step(state: VramSuballocState, params: DeckParams, substeps = 1): void {
  syncGuardTransition(state, params);
  const autoChurn = boolParam(params, "autoChurn", true);
  const frames = Math.max(1, Math.floor(substeps));

  if (autoChurn) {
    for (let s = 0; s < frames * 2; s += 1) {
      runSingleChurnOp(state, params);
    }
  }

  auditVramArena(state, params);
}

function applyAction(state: VramSuballocState, actionId: string, params: DeckParams): void {
  syncGuardTransition(state, params);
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
    for (let i = 0; i < targetRemove; i += 1) {
      if (state.allocations.length === 0) {
        break;
      }
      const idx = state.rng.nextInt(0, state.allocations.length);
      freeVramBlockAtIndex(state, idx);
    }
  } else if (actionId === "drain-all") {
    drainAllVramBlocks(state);
  }

  auditVramArena(state, params);
}

const HEATMAP_X = 20;
const HEATMAP_Y = 188;
const CELL_W = 9;
const CELL_H = 5;
const HEATMAP_W = GRID_DIM * CELL_W;
const HEATMAP_H = GRID_DIM * CELL_H;

function handlePointer(
  state: VramSuballocState,
  normX: number,
  normY: number,
): void {
  const px = normX * 960;
  const py = normY * 540;

  // Top 16 MB address strip hover or click selection
  if (py >= 38 && py <= 130 && px >= 20 && px <= 940) {
    const ratio = Math.min(0.9999, Math.max(0, (px - 20) / 920));
    state.inspectedPage = Math.floor(ratio * VRAM_PAGE_COUNT);
    return;
  }

  // Bottom 64x64 4 KB page heatmap hover or click selection
  if (
    px >= HEATMAP_X &&
    px < HEATMAP_X + HEATMAP_W &&
    py >= HEATMAP_Y &&
    py < HEATMAP_Y + HEATMAP_H
  ) {
    const col = Math.floor((px - HEATMAP_X) / CELL_W);
    const row = Math.floor((py - HEATMAP_Y) / CELL_H);
    const page = row * GRID_DIM + col;
    if (page >= 0 && page < VRAM_PAGE_COUNT) {
      state.inspectedPage = page;
    }
  }
}

function pageCodeColor(code: number): string {
  switch (code) {
    case PAGE_LINEAR_ONLY:
      return "#3b82f6";
    case PAGE_OPTIMAL_ONLY:
      return "#10b981";
    case PAGE_SAME_KIND_SHARED:
      return "#c084fc";
    case PAGE_HAZARD_CONFLICT:
      return "#ff3b5c";
    default:
      return "#162133";
  }
}

function pageCodeLabel(code: number): string {
  switch (code) {
    case PAGE_LINEAR_ONLY:
      return "Linear-only (VkBuffer)";
    case PAGE_OPTIMAL_ONLY:
      return "Optimal-only (VkImage)";
    case PAGE_SAME_KIND_SHARED:
      return "Same-Kind Shared Page";
    case PAGE_HAZARD_CONFLICT:
      return "HAZARD: Linear+Optimal Page Conflict";
    default:
      return "Free 4 KB Page";
  }
}

function hexAddr(byteOffset: number): string {
  return `0x${byteOffset.toString(16).toUpperCase().padStart(6, "0")}`;
}

function render(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: VramSuballocState,
  params: DeckParams,
): void {
  syncGuardTransition(state, params);
  auditVramArena(state, params);

  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const stripX = 20;
  const stripY = 44;
  const stripW = width - 40;
  const stripH = 68;

  const usedMb = (state.allocatedBytes / (1024 * 1024)).toFixed(2);
  const freeMb = (state.freeBytes / (1024 * 1024)).toFixed(2);
  const guardActive = boolParam(params, "granularityGuard", true);
  const granBytes = parseGranularityBytes(params);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    `16 MB Linear VRAM Arena (${usedMb} MB Allocated across ${state.allocations.length} blocks | ${freeMb} MB Free in ${state.freeFragmentCount} fragment${state.freeFragmentCount === 1 ? "" : "s"})`,
    stripX,
    26,
  );

  // Free arena base strip
  ctx.fillStyle = "#101723";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.2;
  ctx.fillRect(stripX, stripY, stripW, stripH);

  // Draw free blocks cleanly
  for (const freeBlk of state.freeList) {
    const fx = stripX + (freeBlk.offset / VRAM_ARENA_BYTES) * stripW;
    const fw = Math.max(1, (freeBlk.size / VRAM_ARENA_BYTES) * stripW);
    ctx.fillStyle = "#111927";
    ctx.fillRect(fx, stripY + 1, fw, stripH - 2);
  }

  // Draw live Linear & Optimal allocations
  for (const alloc of state.allocations) {
    const ax = stripX + (alloc.offset / VRAM_ARENA_BYTES) * stripW;
    const aw = Math.max(1.4, (alloc.size / VRAM_ARENA_BYTES) * stripW);
    ctx.fillStyle = alloc.kind === "linear" ? "#3b82f6" : "#10b981";
    ctx.fillRect(ax, stripY + 2, Math.max(1, aw - 0.5), stripH - 4);
  }

  // Overlay crimson page-boundary conflict markers along the 16 MB strip
  for (let p = 0; p < VRAM_PAGE_COUNT; p += 1) {
    if ((state.pageHeatmap[p] ?? 0) === PAGE_HAZARD_CONFLICT) {
      const hx = stripX + (p / VRAM_PAGE_COUNT) * stripW;
      const hw = Math.max(2.2, stripW / VRAM_PAGE_COUNT);
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(hx, stripY - 5, hw, stripH + 10);
    }
  }

  ctx.strokeStyle = "#354b6e";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(stripX, stripY, stripW, stripH);

  // Synchronized amber cursor on top 16 MB strip matching inspected 4 KB page
  const insp = Math.min(VRAM_PAGE_COUNT - 1, Math.max(0, state.inspectedPage));
  const inspStripX = stripX + (insp / VRAM_PAGE_COUNT) * stripW;
  ctx.strokeStyle = "#fbbd23";
  ctx.lineWidth = 1.8;
  ctx.strokeRect(Math.max(stripX, inspStripX - 1.5), stripY - 2, 4, stripH + 4);

  // Address ruler ticks
  ctx.fillStyle = "#93a6c2";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  const mbMarks = [0, 4, 8, 12, 16];
  for (const mb of mbMarks) {
    const mx = stripX + (mb / 16) * stripW;
    ctx.beginPath();
    ctx.moveTo(mx, stripY + stripH);
    ctx.lineTo(mx, stripY + stripH + 5);
    ctx.strokeStyle = "#354b6e";
    ctx.stroke();
    const label = `${mb} MB (${hexAddr(Math.min(VRAM_ARENA_BYTES, mb * 1024 * 1024))})`;
    const textX = Math.min(stripX + stripW - 102, Math.max(stripX, mx - 36));
    ctx.fillText(label, textX, stripY + stripH + 18);
  }

  // Bottom Left: 64 x 64 (4,096 cells = every 4 KB Vulkan page) live VRAM Page Heatmap
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    "64 x 64 Vulkan 4 KB Page Heatmap (4,096 Pages = 16 MB)",
    HEATMAP_X,
    HEATMAP_Y - 22,
  );
  ctx.fillStyle = "#7dd3fc";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillText(
    "Hover or click any block or 4 KB page cell to inspect byte offsets & tiling",
    HEATMAP_X,
    HEATMAP_Y - 8,
  );

  ctx.fillStyle = "#0a0f18";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(HEATMAP_X - 3, HEATMAP_Y - 3, HEATMAP_W + 6, HEATMAP_H + 6);
  ctx.strokeRect(HEATMAP_X - 3, HEATMAP_Y - 3, HEATMAP_W + 6, HEATMAP_H + 6);

  for (let row = 0; row < GRID_DIM; row += 1) {
    const cy = HEATMAP_Y + row * CELL_H;
    const rowOffset = row * GRID_DIM;
    for (let col = 0; col < GRID_DIM; col += 1) {
      const pageIdx = rowOffset + col;
      const code = state.pageHeatmap[pageIdx] ?? PAGE_FREE;
      const cx = HEATMAP_X + col * CELL_W;
      ctx.fillStyle = pageCodeColor(code);
      ctx.fillRect(cx, cy, CELL_W - 1, CELL_H - 1);
      if (code === PAGE_HAZARD_CONFLICT) {
        ctx.fillStyle = "#fde047";
        ctx.fillRect(cx + 3, cy + 1, 2, 2);
      }
    }
  }

  // Highlight inspected 4 KB page cell
  const inspRow = Math.floor(insp / GRID_DIM);
  const inspCol = insp % GRID_DIM;
  ctx.strokeStyle = "#fbbd23";
  ctx.lineWidth = 1.6;
  ctx.strokeRect(
    HEATMAP_X + inspCol * CELL_W - 1,
    HEATMAP_Y + inspRow * CELL_H - 1,
    CELL_W + 1,
    CELL_H + 1,
  );

  // Bottom Right: Legend, Lean 4 Invariant Audit & Page Inspector Panel
  const infoX = HEATMAP_X + HEATMAP_W + 22;
  const infoW = width - infoX - 20;

  ctx.fillStyle = "#101723";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(infoX, HEATMAP_Y - 3, infoW, HEATMAP_H + 6);
  ctx.strokeRect(infoX, HEATMAP_Y - 3, infoW, HEATMAP_H + 6);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("4 KB Page Occupancy Breakdown", infoX + 14, HEATMAP_Y + 18);

  const legendItems: readonly { color: string; label: string; count: number }[] = [
    { color: "#162133", label: "Free (Unallocated)", count: state.freePages },
    { color: "#3b82f6", label: "Linear-only (VkBuffer)", count: state.linearOnlyPages },
    { color: "#10b981", label: "Optimal-only (VkImage)", count: state.optimalOnlyPages },
    { color: "#c084fc", label: "Same-Kind Shared", count: state.sharedSameKindPages },
    {
      color: "#ff3b5c",
      label: "HAZARD: Linear+Optimal",
      count: state.hazardCells4k,
    },
  ];

  ctx.font = "11px 'JetBrains Mono', monospace";
  for (let i = 0; i < legendItems.length; i += 1) {
    const item = legendItems[i];
    if (item === undefined) {
      continue;
    }
    const ly = HEATMAP_Y + 34 + i * 22;
    ctx.fillStyle = item.color;
    ctx.fillRect(infoX + 14, ly - 9, 13, 13);
    ctx.strokeStyle = "#354b6e";
    ctx.strokeRect(infoX + 14, ly - 9, 13, 13);

    ctx.fillStyle = i === 4 && item.count > 0 ? "#f87272" : "#c8d7ec";
    ctx.fillText(item.label, infoX + 34, ly + 1);
    ctx.fillStyle = "#9fd0ff";
    ctx.fillText(String(item.count).padStart(4, " "), infoX + infoW - 46, ly + 1);
  }

  // Lean 4 Verified Invariant Audit section
  const auditY = HEATMAP_Y + 158;
  ctx.strokeStyle = "#24334a";
  ctx.beginPath();
  ctx.moveTo(infoX + 12, auditY - 12);
  ctx.lineTo(infoX + infoW - 12, auditY - 12);
  ctx.stroke();

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Lean 4 Sub-Allocator Invariant Audit", infoX + 14, auditY + 6);

  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = state.overlapCount === 0 ? "#36d399" : "#f87272";
  ctx.fillText(`1. Interval Overlaps: ${state.overlapCount} (disjoint)`, infoX + 14, auditY + 26);

  ctx.fillStyle = state.granularityHazardPages === 0 ? "#36d399" : "#f87272";
  ctx.fillText(
    `2. Granularity (${granBytes} B) Hazards: ${state.granularityHazardPages}`,
    infoX + 14,
    auditY + 45,
  );

  ctx.fillStyle = "#9fd0ff";
  ctx.fillText(
    `3. Coalesced Free Blocks: ${state.freeFragmentCount} (${guardActive ? "Guard ON" : "Guard OFF"})`,
    infoX + 14,
    auditY + 64,
  );

  // Inspected 4 KB Page details
  const inspStart = insp * VRAM_PAGE_BYTES;
  const inspEnd = inspStart + VRAM_PAGE_BYTES - 1;
  const inspCode = state.pageHeatmap[insp] ?? PAGE_FREE;
  const inspY = auditY + 94;

  ctx.strokeStyle = "#24334a";
  ctx.beginPath();
  ctx.moveTo(infoX + 12, inspY - 14);
  ctx.lineTo(infoX + infoW - 12, inspY - 14);
  ctx.stroke();

  ctx.fillStyle = "#fbbd23";
  ctx.font = "600 11.5px 'JetBrains Mono', monospace";
  ctx.fillText(
    `Page #${insp} [${hexAddr(inspStart)}..${hexAddr(inspEnd)}]`,
    infoX + 14,
    inspY + 4,
  );
  ctx.fillStyle = inspCode === PAGE_HAZARD_CONFLICT ? "#f87272" : "#c8d7ec";
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillText(pageCodeLabel(inspCode), infoX + 14, inspY + 22);

  let residentSummary = `Ops: ${state.totalAllocs} allocs / ${state.totalFrees} frees`;
  for (const alloc of state.allocations) {
    if (alloc.offset <= inspEnd && alloc.offset + alloc.size > inspStart) {
      residentSummary = `Block #${alloc.id} (${alloc.kind}) @ ${hexAddr(alloc.offset)} (${(alloc.size / 1024).toFixed(1)} KB)`;
      break;
    }
  }
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(residentSummary, infoX + 14, inspY + 40);
}

function getMetrics(state: VramSuballocState, params: DeckParams): readonly DeckMetric[] {
  syncGuardTransition(state, params);
  const report = auditVramArena(state, params);
  const granBytes = parseGranularityBytes(params);

  const overlapStatus: MetricStatus = report.overlapCount === 0 ? "ok" : "alarm";
  const hazardStatus: MetricStatus = report.granularityHazardPages === 0 ? "ok" : "alarm";
  const fragStatus: MetricStatus =
    report.freeFragmentCount <= 24 ? "ok" : report.freeFragmentCount <= 64 ? "warn" : "alarm";

  const utilPct = ((report.allocatedBytes / VRAM_ARENA_BYTES) * 100).toFixed(1);

  return [
    {
      label: "Interval Overlap Audit",
      value: `${report.overlapCount} overlaps`,
      status: overlapStatus,
    },
    {
      label: `Granularity Hazards (${granBytes} B)`,
      value: `${report.granularityHazardPages} pages`,
      status: hazardStatus,
    },
    {
      label: "Coalesced Free Fragments",
      value: `${report.freeFragmentCount} (${(report.freeBytes / (1024 * 1024)).toFixed(2)} MB)`,
      status: fragStatus,
    },
    {
      label: "Arena Utilization",
      value: `${utilPct}% (${state.allocations.length} live)`,
      status: "ok",
    },
  ];
}

export const vramSuballocDeck: SimulationDeck<VramSuballocState> = {
  id: "vram-suballoc",
  shortLabel: "4. Vulkan VRAM Sub-Allocator",
  title: "Vulkan VRAM Sub-Allocator & 4 KB Page Granularity Audit",
  domain: "GPU Memory Systems",
  summary:
    "Simulates a 16 MB sorted free-list GPU memory allocator across 4,096 pages of 4 KB, checking interval disjointness, free-block coalescing, and Vulkan bufferImageGranularity page separation between linear buffers and optimal tiled textures.",
  quickGuide: {
    howToPlay:
      "Move the pointer or click across the 16 MB memory bar or the 64x64 page grid to inspect live byte offsets, or load Naive Alignment Aliasing Bug to turn off the granularity guard.",
    whatToWatch:
      "Blue blocks are linear buffers, green blocks are optimal tiled textures, and purple cells share a page safely among same-kind allocations. Turning off the page guard reveals red hazard cells where linear and optimal resources alias inside one granularity page.",
  },
  unifiedRepos: ["gpu-suballoc-lean4"],
  invariantFormula:
    "end_i <= off_j  AND  (diff_kind(i, j) => floor((end_i - 1) / G) < floor(off_j / G))",
  wgslComputeSource: VRAM_WGSL_SOURCE,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,
  defaultParams,
  createState,
  step,
  applyAction,
  handlePointer,
  render,
  getMetrics,
};
