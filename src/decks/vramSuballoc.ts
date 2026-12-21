// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { renderVramSuballocCanvas } from "../render/jbeamVramRender.ts";
import { VRAM_SUBALLOC_WGSL } from "../shaders/systemsKernels.ts";
import {
  PAGE_FREE,
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_ARENA_BYTES,
  VRAM_PAGE_BYTES,
  VRAM_PAGE_COUNT,
  alignUpBytes,
  allocateVramBlock,
  applyVramSuballocAction,
  auditVramArena,
  createVramSuballocState,
  drainAllVramBlocks,
  freeVramBlockAtIndex,
  inspectVramAtNormalized,
  parseGranularityBytes,
  stepVramSuballoc,
  syncVramGuardTransition,
  type VramAllocation,
  type VramAuditReport,
  type VramFreeBlock,
  type VramResourceKind,
  type VramSuballocState,
} from "../solvers/vramSuballocSolver.ts";
import type {
  DeckAction,
  DeckControl,
  DeckMetric,
  DeckParams,
  DeckPreset,
  MetricStatus,
  SimulationDeck,
} from "../types.ts";

export {
  PAGE_FREE,
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_ARENA_BYTES,
  VRAM_PAGE_BYTES,
  VRAM_PAGE_COUNT,
  alignUpBytes,
  allocateVramBlock,
  auditVramArena,
  drainAllVramBlocks,
  freeVramBlockAtIndex,
  parseGranularityBytes,
  type VramAllocation,
  type VramAuditReport,
  type VramFreeBlock,
  type VramResourceKind,
  type VramSuballocState,
};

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
    params: { granularityGuard: true, pageGranularityBytes: "4096", autoChurn: true, allocSizeKb: 64 },
  },
  {
    id: "naive-aliasing-bug",
    label: "Naive Alignment Aliasing Bug",
    params: { granularityGuard: false, pageGranularityBytes: "4096", autoChurn: true, allocSizeKb: 24 },
  },
  {
    id: "high-granularity-stress",
    label: "64 KB High-Granularity Stress",
    params: { granularityGuard: true, pageGranularityBytes: "65536", autoChurn: true, allocSizeKb: 96 },
  },
];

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
  wgslComputeSource: VRAM_SUBALLOC_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      granularityGuard: true,
      pageGranularityBytes: "4096",
      autoChurn: true,
      allocSizeKb: 64,
    };
  },

  createState: createVramSuballocState,
  step: stepVramSuballoc,
  applyAction: applyVramSuballocAction,
  handlePointer: inspectVramAtNormalized,
  render: renderVramSuballocCanvas,

  getMetrics(state: VramSuballocState, params: DeckParams): readonly DeckMetric[] {
    syncVramGuardTransition(state, params);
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
  },
};
