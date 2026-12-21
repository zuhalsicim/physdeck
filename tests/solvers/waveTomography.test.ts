// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { OPTICS_SIZE, waveTomographyDeck } from "../../src/decks/waveTomography.ts";
import type { DeckParams } from "../../src/types.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/waveTomographySolver (Sparse Radon Tomography & 2D FFT Wave Optics)", () => {
  it("reduces sparse-angle Radon reconstruction residual and relative L2 error over 25 iterations", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
    };
    const state = waveTomographyDeck.createState(2026, params);
    const initialResidual = state.residualNorm;
    const initialRelError = state.relativeL2Error;

    waveTomographyDeck.step(state, params, 25);

    expect(state.tomoIteration).toBe(25);
    expect(state.residualNorm).toBeLessThan(initialResidual * 0.45);
    expect(state.relativeL2Error).toBeLessThan(initialRelError * 0.65);
    expect(state.residualNorm).toBeGreaterThanOrEqual(state.morozovFloor);
    expect(waveTomographyDeck.getMetrics(state, params)[0]?.status).toBe("ok");
  });

  it("triggers Morozov discrepancy alarm when regLambda=0 overfits detector noise and recovers under morozov-sweetspot", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.12,
      regLambda: 0.0,
    };
    const state = waveTomographyDeck.createState(4242, params);
    waveTomographyDeck.step(state, params, 45);

    expect(state.residualNorm).toBeLessThan(state.morozovFloor);
    const overfitMetrics = waveTomographyDeck.getMetrics(state, params);
    expect(overfitMetrics[0]?.status).toBe("alarm");
    expect(overfitMetrics[1]?.status).toBe("alarm");

    waveTomographyDeck.applyAction?.(state, "morozov-sweetspot", params);
    waveTomographyDeck.step(state, params, 45);
    expect(state.residualNorm).toBeGreaterThanOrEqual(state.morozovFloor);
    expect(waveTomographyDeck.getMetrics(state, params)[0]?.status).toBe("ok");
  });

  it("preserves Parseval energy in unitary 2D FFT wave optics, improves focal correlation, and handles pointer phase edits", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "phase-optics",
      targetPattern: "ring-trap",
      phaseMix: 0.9,
    };
    const state = waveTomographyDeck.createState(777, params);
    const initialCorrelation = state.focalCorrelation;
    expect(Math.abs(state.focalEnergy - state.apertureEnergy)).toBeLessThan(1e-12);

    for (let step = 0; step < 15; step += 1) {
      waveTomographyDeck.step(state, params, 1);
      expect(Math.abs(state.focalEnergy - state.apertureEnergy)).toBeLessThan(1e-12);
    }
    expect(state.focalCorrelation).toBeGreaterThan(initialCorrelation + 0.35);
    expect(state.focalCorrelation).toBeGreaterThan(0.75);

    const snapshotBeforeBottom = new Float64Array(state.phaseMask);
    waveTomographyDeck.handlePointer?.(state, 164 / 960, 334 / 540, true, params);
    let bottomRowsChanged = 0;
    for (let r = 58; r < OPTICS_SIZE; r += 1) {
      for (let c = 0; c < OPTICS_SIZE; c += 1) {
        if (state.phaseMask[r * OPTICS_SIZE + c] !== snapshotBeforeBottom[r * OPTICS_SIZE + c]) {
          bottomRowsChanged += 1;
        }
      }
    }
    expect(bottomRowsChanged).toBeGreaterThan(5);

    const snapshotBeforeLegend = new Float64Array(state.phaseMask);
    waveTomographyDeck.handlePointer?.(state, 164 / 960, 440 / 540, true, params);
    expect(state.phaseMask).toEqual(snapshotBeforeLegend);

    const ctx = createMockCanvasContext();
    waveTomographyDeck.render(ctx, 960, 540, state, params);
  });
});
