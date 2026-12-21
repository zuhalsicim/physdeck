// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { alignUpBytes } from "../math/scalar.ts";
import type { DeckMetric } from "../types.ts";
import { isFiniteNum, isRecord, isUnknownArray, parseJsonOrSjson } from "./sjsonTokenizer.ts";
import type {
  ParsedSuballocBlock,
  ParsedSuballocOverlay,
  ParsedSuballocStepSnapshot,
  PhysDeckTraceFrame,
  PhysDeckTraceV1,
  SuballocResourceKind,
  TraceParseResult,
  TraceVerdict,
} from "./traceTypes.ts";

interface InternalLiveAlloc {
  readonly id: string;
  readonly kind: SuballocResourceKind;
  readonly offset: number;
  readonly size: number;
  readonly align: number;
}

interface InternalFreeInterval {
  offset: number;
  size: number;
}

function insertAllocByOffset(list: InternalLiveAlloc[], item: InternalLiveAlloc): void {
  let idx = 0;
  while (idx < list.length && (list[idx]?.offset ?? 0) < item.offset) {
    idx += 1;
  }
  list.splice(idx, 0, item);
}

function removeAndCoalesceFreeList(
  freeList: InternalFreeInterval[],
  offset: number,
  size: number,
): void {
  let idx = 0;
  while (idx < freeList.length && (freeList[idx]?.offset ?? 0) < offset) {
    idx += 1;
  }
  const restored: InternalFreeInterval = { offset, size };
  freeList.splice(idx, 0, restored);

  const right = freeList[idx + 1];
  if (restored.offset + restored.size === right?.offset) {
    restored.size += right.size;
    freeList.splice(idx + 1, 1);
  }
  if (idx > 0) {
    const left = freeList[idx - 1];
    if (left !== undefined && left.offset + left.size === restored.offset) {
      left.size += restored.size;
      freeList.splice(idx, 1);
    }
  }
}

function allocateFromFreeList(
  liveAllocs: InternalLiveAlloc[],
  freeList: InternalFreeInterval[],
  id: string,
  kind: SuballocResourceKind,
  size: number,
  align: number,
  guardGranularity: boolean,
  granularity: number,
  explicitOffset?: number,
): InternalLiveAlloc | null {
  if (explicitOffset !== undefined && !guardGranularity) {
    const end = explicitOffset + size;
    for (let i = freeList.length - 1; i >= 0; i -= 1) {
      const blk = freeList[i];
      if (blk === undefined) {
        continue;
      }
      const bStart = blk.offset;
      const bEnd = blk.offset + blk.size;
      if (explicitOffset < bEnd && end > bStart) {
        const pieces: InternalFreeInterval[] = [];
        if (explicitOffset > bStart) {
          pieces.push({ offset: bStart, size: explicitOffset - bStart });
        }
        if (end < bEnd) {
          pieces.push({ offset: end, size: bEnd - end });
        }
        freeList.splice(i, 1, ...pieces);
      }
    }
    const placed: InternalLiveAlloc = { id, kind, offset: explicitOffset, size, align };
    insertAllocByOffset(liveAllocs, placed);
    return placed;
  }

  for (let i = 0; i < freeList.length; i += 1) {
    const blk = freeList[i];
    if (blk === undefined || blk.size < size) {
      continue;
    }
    const freeStart = blk.offset;
    const freeEnd = freeStart + blk.size;
    let candStart = alignUpBytes(freeStart, align);
    let maxAllowedEnd = freeEnd;

    if (guardGranularity) {
      let prev: InternalLiveAlloc | undefined;
      for (const a of liveAllocs) {
        if (a.offset + a.size <= freeStart) {
          prev = a;
        } else {
          break;
        }
      }
      if (prev !== undefined && prev.kind !== kind) {
        const prevPage = Math.floor((prev.offset + prev.size - 1) / granularity);
        const minSafe = (prevPage + 1) * granularity;
        if (candStart < minSafe) {
          candStart = alignUpBytes(minSafe, align);
        }
      }

      let next: InternalLiveAlloc | undefined;
      for (const a of liveAllocs) {
        if (a.offset >= freeEnd) {
          next = a;
          break;
        }
      }
      if (next !== undefined && next.kind !== kind) {
        const nextPage = Math.floor(next.offset / granularity);
        const maxSafe = nextPage * granularity;
        if (maxSafe < maxAllowedEnd) {
          maxAllowedEnd = maxSafe;
        }
      }
    }

    if (candStart + size <= maxAllowedEnd) {
      const pieces: InternalFreeInterval[] = [];
      if (candStart > freeStart) {
        pieces.push({ offset: freeStart, size: candStart - freeStart });
      }
      if (candStart + size < freeEnd) {
        pieces.push({ offset: candStart + size, size: freeEnd - (candStart + size) });
      }
      freeList.splice(i, 1, ...pieces);
      const placed: InternalLiveAlloc = { id, kind, offset: candStart, size, align };
      insertAllocByOffset(liveAllocs, placed);
      return placed;
    }
  }

  return null;
}

function auditSuballocPages(
  liveAllocs: readonly InternalLiveAlloc[],
  capacity: number,
  granularity: number,
): {
  pageStates: number[];
  collisionPages: number[];
  overlapCount: number;
  usedBytes: number;
  collisionSet: Set<number>;
} {
  const pageCount = Math.max(1, Math.min(4096, Math.ceil(capacity / granularity)));
  const linCount = new Int32Array(pageCount);
  const optCount = new Int32Array(pageCount);

  let overlapCount = 0;
  let usedBytes = 0;

  for (let i = 0; i < liveAllocs.length; i += 1) {
    const a = liveAllocs[i];
    if (a === undefined) {
      continue;
    }
    usedBytes += a.size;
    if (a.offset < 0 || a.offset + a.size > capacity) {
      overlapCount += 1;
    }
    if (i + 1 < liveAllocs.length) {
      const nxt = liveAllocs[i + 1];
      if (nxt !== undefined && a.offset + a.size > nxt.offset) {
        overlapCount += 1;
      }
    }

    const p0 = Math.max(0, Math.floor(a.offset / granularity));
    const p1 = Math.min(
      pageCount - 1,
      Math.floor((a.offset + Math.max(1, a.size) - 1) / granularity),
    );
    for (let p = p0; p <= p1; p += 1) {
      if (a.kind === "linear") {
        linCount[p] = (linCount[p] ?? 0) + 1;
      } else {
        optCount[p] = (optCount[p] ?? 0) + 1;
      }
    }
  }

  const pageStates: number[] = [];
  const collisionPages: number[] = [];
  const collisionSet = new Set<number>();

  for (let p = 0; p < pageCount; p += 1) {
    const l = linCount[p] ?? 0;
    const o = optCount[p] ?? 0;
    if (l > 0 && o > 0) {
      pageStates.push(4);
      collisionPages.push(p);
      collisionSet.add(p);
    } else if (l + o > 1) {
      pageStates.push(3);
    } else if (l === 1) {
      pageStates.push(1);
    } else if (o === 1) {
      pageStates.push(2);
    } else {
      pageStates.push(0);
    }
  }

  return { pageStates, collisionPages, overlapCount, usedBytes, collisionSet };
}

function parseResourceKind(raw: unknown): SuballocResourceKind {
  if (raw === "optimal" || raw === "image" || raw === "texture" || raw === 1) {
    return "optimal";
  }
  return "linear";
}

export function parseGpuSuballocatorTrace(root: Record<string, unknown>): TraceParseResult {
  if (!isUnknownArray(root.ops) || root.ops.length === 0) {
    return { ok: false, error: "GPU sub-allocator trace requires a non-empty ops array" };
  }

  const rawGran = isFiniteNum(root.granularity)
    ? root.granularity
    : isFiniteNum(root.bufferImageGranularity)
      ? root.bufferImageGranularity
      : isFiniteNum(root.pageGranularityBytes)
        ? root.pageGranularityBytes
        : 4096;
  const granularity = Math.max(64, Math.floor(rawGran));

  let totalRequested = 0;
  for (const op of root.ops) {
    if (isRecord(op) && isFiniteNum(op.size) && op.size > 0) {
      totalRequested += Math.floor(op.size) + granularity;
    }
  }

  const rawCap = isFiniteNum(root.capacity)
    ? root.capacity
    : isFiniteNum(root.arenaBytes)
      ? root.arenaBytes
      : Math.max(65536, alignUpBytes(totalRequested * 2, granularity));
  const capacity = Math.max(granularity * 2, Math.floor(rawCap));
  const repairedCapacity = Math.max(capacity, alignUpBytes(totalRequested * 2, granularity));

  const candLive: InternalLiveAlloc[] = [];
  const candFree: InternalFreeInterval[] = [{ offset: 0, size: capacity }];
  const repLive: InternalLiveAlloc[] = [];
  const repFree: InternalFreeInterval[] = [{ offset: 0, size: repairedCapacity }];

  const steps: ParsedSuballocStepSnapshot[] = [];
  const frames: PhysDeckTraceFrame[] = [];
  let peakCandidateCollisions = 0;
  let peakRepairedCollisions = 0;
  let totalCandidateOverlaps = 0;

  for (let i = 0; i < root.ops.length; i += 1) {
    const rawOp = root.ops[i];
    if (!isRecord(rawOp)) {
      return { ok: false, error: `Allocator op ${i} must be an object` };
    }
    const opType = typeof rawOp.op === "string" ? rawOp.op.trim().toLowerCase() : "alloc";
    let stepLabel: string;

    if (opType === "free" || opType === "dealloc" || opType === "release") {
      const targetId =
        typeof rawOp.id === "string" || isFiniteNum(rawOp.id)
          ? String(rawOp.id)
          : isFiniteNum(rawOp.index) && candLive[Math.floor(rawOp.index)] !== undefined
            ? (candLive[Math.floor(rawOp.index)]?.id ?? "")
            : (candLive[0]?.id ?? "");

      const cIdx = candLive.findIndex((a) => a.id === targetId);
      if (cIdx >= 0) {
        const removed = candLive.splice(cIdx, 1)[0];
        if (removed !== undefined) {
          removeAndCoalesceFreeList(candFree, removed.offset, removed.size);
        }
      }
      const rIdx = repLive.findIndex((a) => a.id === targetId);
      if (rIdx >= 0) {
        const removedR = repLive.splice(rIdx, 1)[0];
        if (removedR !== undefined) {
          removeAndCoalesceFreeList(repFree, removedR.offset, removedR.size);
        }
      }
      stepLabel = `free(${targetId || String(i)})`;
    } else if (opType === "alloc" || opType === "allocate") {
      if (!isFiniteNum(rawOp.size) || rawOp.size <= 0) {
        return { ok: false, error: `Allocator alloc op ${i} requires a positive size` };
      }
      const size = Math.max(1, Math.floor(rawOp.size));
      const align =
        isFiniteNum(rawOp.align) && rawOp.align > 0
          ? Math.floor(rawOp.align)
          : isFiniteNum(rawOp.alignment) && rawOp.alignment > 0
            ? Math.floor(rawOp.alignment)
            : 256;
      const kind = parseResourceKind(rawOp.kind ?? rawOp.resourceKind ?? rawOp.tiling);
      const id =
        typeof rawOp.id === "string" || isFiniteNum(rawOp.id) ? String(rawOp.id) : `b${i}`;
      const explicitOffset =
        isFiniteNum(rawOp.offset) && rawOp.offset >= 0 ? Math.floor(rawOp.offset) : undefined;

      allocateFromFreeList(
        candLive,
        candFree,
        id,
        kind,
        size,
        align,
        false,
        granularity,
        explicitOffset,
      );
      allocateFromFreeList(repLive, repFree, id, kind, size, align, true, granularity);
      stepLabel = `alloc ${id} (${kind}, ${size} B)`;
    } else {
      return { ok: false, error: `Unsupported allocator op '${opType}' at index ${i}` };
    }

    const displayCap = Math.max(
      capacity,
      ...repLive.map((b) => alignUpBytes(b.offset + b.size, granularity)),
    );
    const candAudit = auditSuballocPages(candLive, displayCap, granularity);
    const repAudit = auditSuballocPages(repLive, displayCap, granularity);

    peakCandidateCollisions = Math.max(peakCandidateCollisions, candAudit.collisionPages.length);
    peakRepairedCollisions = Math.max(peakRepairedCollisions, repAudit.collisionPages.length);
    totalCandidateOverlaps += candAudit.overlapCount;

    const repById = new Map<string, InternalLiveAlloc>();
    for (const rb of repLive) {
      repById.set(rb.id, rb);
    }

    const mergedBlocks: ParsedSuballocBlock[] = candLive.map((cb) => {
      const p0 = Math.floor(cb.offset / granularity);
      const p1 = Math.floor((cb.offset + Math.max(1, cb.size) - 1) / granularity);
      let aliased = false;
      for (let p = p0; p <= p1; p += 1) {
        if (candAudit.collisionSet.has(p)) {
          aliased = true;
          break;
        }
      }
      const rb = repById.get(cb.id);
      return {
        id: cb.id,
        kind: cb.kind,
        size: cb.size,
        align: cb.align,
        candidateOffset: cb.offset,
        repairedOffset: rb?.offset ?? cb.offset,
        candidateAliased: aliased,
      };
    });

    const visiblePages = Math.min(32, candAudit.pageStates.length);
    steps.push({
      step: i,
      label: stepLabel,
      liveBlocks: mergedBlocks,
      candidatePageStates: candAudit.pageStates,
      repairedPageStates: repAudit.pageStates,
      candidateCollisionPages: candAudit.collisionPages,
      repairedCollisionPages: repAudit.collisionPages,
      candidateOverlapCount: candAudit.overlapCount,
      candidateUsedBytes: candAudit.usedBytes,
      repairedUsedBytes: repAudit.usedBytes,
    });

    frames.push({
      step: i,
      label: stepLabel,
      values: candAudit.pageStates.slice(0, visiblePages),
      reference: repAudit.pageStates.slice(0, visiblePages),
      defect: candAudit.collisionPages.length + candAudit.overlapCount,
    });
  }

  const pageCount = Math.max(1, Math.min(4096, Math.ceil(capacity / granularity)));
  const hasViolation = peakCandidateCollisions > 0 || totalCandidateOverlaps > 0;
  const verdict: TraceVerdict = hasViolation ? "FAIL" : "PASS";
  const summary = hasViolation
    ? `Detected ${peakCandidateCollisions} peak ${granularity} B bufferImageGranularity linear/optimal page-aliasing collisions across ${root.ops.length} allocator ops; two-sided page guard reduces collisions to ${peakRepairedCollisions}.`
    : `All ${root.ops.length} sub-allocator operations preserve disjoint byte intervals and ${granularity} B bufferImageGranularity separation.`;

  const lastStep = steps[steps.length - 1];
  const metrics: readonly DeckMetric[] = [
    {
      label: "4 KB Page-Aliasing Collisions",
      value: `${lastStep?.candidateCollisionPages.length ?? 0} live (${peakCandidateCollisions} peak)`,
      status: peakCandidateCollisions > 0 ? "alarm" : "ok",
    },
    {
      label: "Repaired Guard Collisions",
      value: `${peakRepairedCollisions} pages`,
      status: peakRepairedCollisions > 0 ? "alarm" : "ok",
    },
    {
      label: "Interval Overlaps",
      value: `${totalCandidateOverlaps}`,
      status: totalCandidateOverlaps > 0 ? "alarm" : "ok",
    },
    {
      label: "Granularity & Ops",
      value: `${granularity} B (${root.ops.length} ops)`,
      status: "ok",
    },
  ];

  const suballocOverlay: ParsedSuballocOverlay = {
    capacity,
    granularity,
    pageCount,
    opCount: root.ops.length,
    steps,
    peakCandidateCollisions,
    peakRepairedCollisions,
  };

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "gpu-suballoc-loader",
    version: "1.2.0",
    title: `Vulkan Sub-Allocator Trace (${granularity} B Granularity)`,
    gateName: "gpu_alloc.buffer_image_granularity",
    verdict,
    summary,
    targetDeck: "vram-suballoc",
    frames,
    metrics,
  };

  return {
    ok: true,
    detectedKind: "gpu-suballocator",
    trace,
    compactJson: JSON.stringify(root),
    suballocOverlay,
  };
}

export function parseVramTraceString(rawText: string): TraceParseResult {
  try {
    const parsed = parseJsonOrSjson(rawText);
    if (!isRecord(parsed)) {
      return { ok: false, error: "GPU sub-allocator trace must be a JSON object" };
    }
    return parseGpuSuballocatorTrace(parsed);
  } catch {
    return { ok: false, error: "Invalid JSON syntax for GPU sub-allocator trace" };
  }
}
