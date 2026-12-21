// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { traceInspectorDeck } from "../../src/decks/traceInspector.ts";
import { VRAM_ARENA_BYTES } from "../../src/decks/vramSuballoc.ts";
import type { DeckParams } from "../../src/types.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/coupledFrameSolver (Coupled 2000 Hz Frame + 16 MB VRAM & Preset Replay)", () => {
  it("steps coupled 2000 Hz frame + 16 MB arena deterministically and exercises all 4 built-in cross-suite presets", () => {
    const paramsA = traceInspectorDeck.defaultParams();
    const stateA = traceInspectorDeck.createState(2026, { ...paramsA });
    const stateB = traceInspectorDeck.createState(2026, { ...paramsA });

    traceInspectorDeck.step(stateA, paramsA, 12);
    traceInspectorDeck.step(stateB, paramsA, 12);

    expect(stateA.candMaxRatio).toBeCloseTo(stateB.candMaxRatio, 12);
    expect(stateA.candArena.allocatedBytes).toBe(stateB.candArena.allocatedBytes);
    expect(stateA.repArena.granularityHazardPages).toBe(0);
    expect(stateA.repArena.allocatedBytes + stateA.repArena.freeBytes).toBe(VRAM_ARENA_BYTES);

    const breachParams: DeckParams = { ...paramsA };
    traceInspectorDeck.applyAction?.(stateA, "inject-coupled-breach", breachParams);
    expect(stateA.candMaxRatio).toBeGreaterThan(2.0);
    expect(stateA.repMaxRatio).toBeLessThanOrEqual(1.6001);
    expect(stateA.repArena.granularityHazardPages).toBe(0);

    const presetLabels = traceInspectorDeck.presets.map((p) => p.label);
    expect(presetLabels).toEqual([
      "Pasteur Tesseract Adjoint Kink",
      "Zeroth Slow-Manifold Lyapunov Wedge",
      "BeamNG 36-Spoke Hub Instability",
      "Traverse 4 KB Page Aliasing",
    ]);

    const ctx = createMockCanvasContext();
    traceInspectorDeck.handlePointer?.(stateA, 0.25, 0.45, true, breachParams);
    traceInspectorDeck.handlePointer?.(stateA, 0.72, 0.3, false, breachParams);
    traceInspectorDeck.render(ctx, 960, 540, stateA, breachParams);
    traceInspectorDeck.render(ctx, 960, 540, stateA, { ...breachParams, showRepaired: false });

    for (const preset of traceInspectorDeck.presets) {
      const pParams: DeckParams = { ...traceInspectorDeck.defaultParams(), ...preset.params };
      const pState = traceInspectorDeck.createState(77, pParams);
      traceInspectorDeck.step(pState, pParams, 3);
      traceInspectorDeck.handlePointer?.(pState, 0.75, 0.5, true, pParams);
      traceInspectorDeck.render(ctx, 960, 540, pState, pParams);
      traceInspectorDeck.render(ctx, 960, 540, pState, { ...pParams, showRepaired: false });
      expect(traceInspectorDeck.getMetrics(pState, pParams).length).toBeGreaterThanOrEqual(4);
      expect(
        traceInspectorDeck.getMetrics(pState, { ...pParams, showRepaired: false }).length,
      ).toBeGreaterThanOrEqual(4);
    }
  });
});
