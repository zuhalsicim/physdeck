// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  PAGE_HAZARD_CONFLICT,
  VRAM_ARENA_BYTES,
  VRAM_PAGE_COUNT,
  allocateVramBlock,
  auditVramArena,
  freeVramBlockAtIndex,
  vramSuballocDeck,
} from "../../src/decks/vramSuballoc.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/vramSuballocSolver (Vulkan VRAM Sub-Allocator & 4 KB Page Heatmap)", () => {
  it("executes 300 mixed Linear + Optimal allocs/frees with granularityGuard=true at 0 overlaps and 0 hazards, then coalesces cleanly", () => {
    const params = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: true,
      pageGranularityBytes: "4096",
      allocSizeKb: 48,
    };
    const state = vramSuballocDeck.createState(505, params);

    for (let op = 0; op < 300; op += 1) {
      const doFree =
        state.allocations.length > 0 &&
        (state.allocatedBytes > VRAM_ARENA_BYTES * 0.65 || state.rng.nextFloat() < 0.38);

      if (doFree) {
        const idx = state.rng.nextInt(0, state.allocations.length);
        freeVramBlockAtIndex(state, idx);
      } else {
        const kind = op % 2 === 0 ? "linear" : "optimal";
        const sizeBytes = (3 + state.rng.nextInt(0, 45)) * 256;
        allocateVramBlock(state, kind, sizeBytes, true, 4096);
      }

      const audit = auditVramArena(state, params);
      expect(audit.overlapCount).toBe(0);
      expect(audit.granularityHazardPages).toBe(0);
      expect(audit.hazardCells4k).toBe(0);
      expect(audit.allocatedBytes + audit.freeBytes).toBe(VRAM_ARENA_BYTES);
    }

    vramSuballocDeck.applyAction?.(state, "drain-all", params);
    const drainedAudit = auditVramArena(state, params);
    expect(state.allocations.length).toBe(0);
    expect(drainedAudit.freeFragmentCount).toBe(1);
    expect(drainedAudit.freeBytes).toBe(16_777_216);
    expect(drainedAudit.freePages).toBe(VRAM_PAGE_COUNT);
  });

  it("deterministically detects Linear+Optimal 4 KB page-aliasing hazards when granularityGuard is false", () => {
    const params = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: false,
      pageGranularityBytes: "4096",
      allocSizeKb: 16,
    };
    const state = vramSuballocDeck.createState(606, params);
    vramSuballocDeck.applyAction?.(state, "alloc-burst", params);

    const audit = auditVramArena(state, params);
    const metrics = vramSuballocDeck.getMetrics(state, params);

    expect(audit.overlapCount).toBe(0);
    expect(audit.granularityHazardPages).toBeGreaterThanOrEqual(1);
    expect(metrics[1]?.status).toBe("alarm");

    let heatmapHazards = 0;
    for (let p = 0; p < VRAM_PAGE_COUNT; p += 1) {
      if (state.pageHeatmap[p] === PAGE_HAZARD_CONFLICT) {
        heatmapHazards += 1;
      }
    }
    expect(heatmapHazards).toBe(audit.hazardCells4k);
  });

  it("audits 1024 B sub-page separation, 65536 B cross-cell hazards, and live hover inspection without mutating allocations", () => {
    const gran1kParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: true,
      pageGranularityBytes: "1024",
      autoChurn: false,
    };
    const state1k = vramSuballocDeck.createState(1024, gran1kParams);
    vramSuballocDeck.applyAction?.(state1k, "drain-all", gran1kParams);

    expect(allocateVramBlock(state1k, "linear", 1024, true, 1024)?.offset).toBe(0);
    expect(allocateVramBlock(state1k, "optimal", 1024, true, 1024)?.offset).toBe(1024);
    expect(auditVramArena(state1k, gran1kParams).granularityHazardPages).toBe(0);

    allocateVramBlock(state1k, "linear", 512, false, 1024);
    allocateVramBlock(state1k, "optimal", 512, false, 1024);
    expect(auditVramArena(state1k, gran1kParams).granularityHazardPages).toBe(1);

    const gran64kParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: false,
      pageGranularityBytes: "65536",
      autoChurn: false,
    };
    const state64k = vramSuballocDeck.createState(65536, gran64kParams);
    vramSuballocDeck.applyAction?.(state64k, "drain-all", gran64kParams);
    allocateVramBlock(state64k, "linear", 4096, false, 65536);
    allocateVramBlock(state64k, "linear", 4096, false, 65536);
    allocateVramBlock(state64k, "optimal", 4096, false, 65536);
    freeVramBlockAtIndex(state64k, 1);
    const hazard64k = auditVramArena(state64k, gran64kParams);
    expect(hazard64k.granularityHazardPages).toBe(1);
    expect(hazard64k.hazardCells4k).toBe(2);

    const hoverParams = vramSuballocDeck.defaultParams();
    const hoverState = vramSuballocDeck.createState(818, hoverParams);
    const countBefore = hoverState.allocations.length;
    vramSuballocDeck.handlePointer?.(hoverState, 0.5, 75 / 540, false, hoverParams);
    const stripPage = hoverState.inspectedPage;
    vramSuballocDeck.handlePointer?.(hoverState, 120 / 960, 250 / 540, false, hoverParams);
    expect(hoverState.inspectedPage).not.toBe(stripPage);
    expect(hoverState.allocations.length).toBe(countBefore);

    const ctx = createMockCanvasContext();
    vramSuballocDeck.render(ctx, 960, 540, hoverState, hoverParams);
  });
});
