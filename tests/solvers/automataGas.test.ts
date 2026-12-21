// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  RULE30_CELLS,
  automataGasDeck,
  computeHppBitHammingDistance,
  computeHppMismatchedCells,
  countHppParticles,
  packCellsToWords,
  singleCellRule30Step,
  stepRule30BitParallel,
  unpackWordsToCells,
} from "../../src/decks/automataGas.ts";
import { DeterministicRng } from "../../src/math/prng.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/automataGasSolver (HPP Lattice Gas & Bit-Parallel Rule 30)", () => {
  it("strictly conserves total HPP particle count across 50 steps", () => {
    const params = automataGasDeck.defaultParams();
    const state = automataGasDeck.createState(2026, params);

    const initialCount = state.hppInitialParticles;
    expect(initialCount).toBeGreaterThan(500);
    expect(countHppParticles(state.hppGrid)).toBe(initialCount);

    for (let stepIdx = 0; stepIdx < 50; stepIdx += 1) {
      automataGasDeck.step(state, params, 1);
      expect(state.hppTotalParticles).toBe(initialCount);
      expect(countHppParticles(state.hppGrid)).toBe(initialCount);
    }
  });

  it("restores exact initial HPP bit-state and spatial entropy after 35 forward + reverse-time + 35 steps", () => {
    const params = automataGasDeck.defaultParams();
    const state = automataGasDeck.createState(9001, params);
    const initialGridSnapshot = new Uint8Array(state.hppGrid);
    const initialEntropy = state.hppInitialEntropy;

    automataGasDeck.step(state, params, 35);
    expect(computeHppMismatchedCells(state.hppGrid, initialGridSnapshot)).toBeGreaterThan(400);
    expect(state.hppEntropy).toBeGreaterThan(initialEntropy + 0.8);
    expect(state.hppSignedStep).toBe(35);

    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(true);
    automataGasDeck.step(state, params, 35);

    expect(state.hppSignedStep).toBe(0);
    expect(state.pausedAtOrigin).toBe(true);
    expect(automataGasDeck.isAutoPaused?.(state)).toBe(true);
    expect(computeHppMismatchedCells(state.hppGrid, initialGridSnapshot)).toBe(0);
    expect(computeHppBitHammingDistance(state.hppGrid, initialGridSnapshot)).toBe(0);
    expect(state.hppEntropy).toBeCloseTo(initialEntropy, 12);

    automataGasDeck.step(state, params, 12);
    expect(state.hppSignedStep).toBe(0);

    automataGasDeck.clearAutoPause?.(state);
    expect(automataGasDeck.isAutoPaused?.(state)).toBe(false);
    automataGasDeck.step(state, params, 3);
    expect(state.hppSignedStep).toBe(3);
  });

  it("preserves 0-bit Hamming reversibility after t=0 pointer painting and handles double-reverse safely", () => {
    const params = automataGasDeck.defaultParams();
    const state = automataGasDeck.createState(31415, params);

    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(false);
    expect(state.hppSignedStep).toBe(0);

    for (const [nx, ny] of [
      [0.2, 0.3],
      [0.75, 0.6],
      [0.5, 0.15],
    ] as const) {
      automataGasDeck.handlePointer?.(state, nx, ny, true, params);
    }
    const paintedOriginSnapshot = new Uint8Array(state.hppGrid);

    automataGasDeck.step(state, params, 18);
    automataGasDeck.applyAction?.(state, "reverse-time", params);
    automataGasDeck.step(state, params, 6);
    expect(state.hppSignedStep).toBe(12);

    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(false);
    automataGasDeck.step(state, params, 8);
    expect(state.hppSignedStep).toBe(20);

    automataGasDeck.applyAction?.(state, "reverse-time", params);
    automataGasDeck.step(state, params, 25);
    expect(state.hppSignedStep).toBe(0);
    expect(state.pausedAtOrigin).toBe(true);
    expect(computeHppBitHammingDistance(state.hppGrid, paintedOriginSnapshot)).toBe(0);
  });

  it("matches textbook single-cell Rule 30 truth table across 32-bit word boundaries and tracks Lyapunov spread", () => {
    const expectedTruthTable: readonly (readonly [number, number, number, number])[] = [
      [1, 1, 1, 0],
      [1, 1, 0, 0],
      [1, 0, 1, 0],
      [1, 0, 0, 1],
      [0, 1, 1, 1],
      [0, 1, 0, 1],
      [0, 0, 1, 1],
      [0, 0, 0, 0],
    ];

    for (const boundaryCenter of [0, 31, 32, 63]) {
      for (const [leftBit, centerBit, rightBit, expectedOut] of expectedTruthTable) {
        const cells = new Uint8Array(64);
        cells[(boundaryCenter - 1 + 64) % 64] = leftBit;
        cells[boundaryCenter] = centerBit;
        cells[(boundaryCenter + 1) % 64] = rightBit;

        const wordsIn = packCellsToWords(cells);
        const wordsOut = new Uint32Array(wordsIn.length);
        stepRule30BitParallel(wordsIn, wordsOut);
        expect(unpackWordsToCells(wordsOut, 64)[boundaryCenter]).toBe(expectedOut);
      }
    }

    const rng = new DeterministicRng(303030);
    const singleCur = new Uint8Array(RULE30_CELLS);
    const singleNext = new Uint8Array(RULE30_CELLS);
    for (let i = 0; i < RULE30_CELLS; i += 1) {
      singleCur[i] = rng.nextUint32() & 1;
    }

    let packedCur: Uint32Array = packCellsToWords(singleCur);
    let packedNext: Uint32Array = new Uint32Array(packedCur.length);
    for (let stepIdx = 0; stepIdx < 32; stepIdx += 1) {
      singleCellRule30Step(singleCur, singleNext);
      stepRule30BitParallel(packedCur, packedNext);
      expect(unpackWordsToCells(packedNext, RULE30_CELLS)).toEqual(singleNext);
      singleCur.set(singleNext);
      const tmp = packedCur;
      packedCur = packedNext;
      packedNext = tmp;
    }

    const r30Params = {
      ...automataGasDeck.defaultParams(),
      engineMode: "rule30",
      rule30InitMode: "prng-tape",
    };
    const r30State = automataGasDeck.createState(777, r30Params);
    automataGasDeck.step(r30State, r30Params, 32);
    expect(r30State.rule30DamageHamming).toBeGreaterThan(5);
    expect(r30State.rule30DamageSpan).toBeGreaterThan(20);

    const ctx = createMockCanvasContext();
    automataGasDeck.render(ctx, 960, 540, r30State, r30Params);
  });
});
