/// <reference lib="dom" />
import { describe, expect, it } from "vitest";
import {
  automataGasDeck,
  computeHppBitHammingDistance,
  computeHppMismatchedCells,
  countHppParticles,
  packCellsToWords,
  RULE30_CELLS,
  singleCellRule30Step,
  stepRule30BitParallel,
  unpackWordsToCells,
} from "../src/decks/automataGas.ts";
import { FINE_HEIGHT, FINE_WIDTH, windTunnelDeck } from "../src/decks/windTunnel.ts";
import { DeterministicRng } from "../src/core/prng.ts";

describe("Deck 1: windTunnelDeck (D2Q9 BGK Lattice-Boltzmann)", () => {
  it("preserves finite positive fluid density and produces positive drag on a cylinder after 40 steps", () => {
    const params = windTunnelDeck.defaultParams();
    const state = windTunnelDeck.createState(2026, params);

    for (let stepIdx = 0; stepIdx < 40; stepIdx += 1) {
      windTunnelDeck.step(state, params, 1);
    }

    let fluidCount = 0;
    for (let i = 0; i < FINE_WIDTH * FINE_HEIGHT; i += 1) {
      if ((state.fine.solid[i] ?? 0) === 0) {
        fluidCount += 1;
        const rho = state.fine.rho[i] ?? 0;
        const ux = state.fine.ux[i] ?? 0;
        const uy = state.fine.uy[i] ?? 0;
        expect(Number.isFinite(rho)).toBe(true);
        expect(rho).toBeGreaterThan(0.5);
        expect(rho).toBeLessThan(1.5);
        expect(Number.isFinite(ux)).toBe(true);
        expect(Number.isFinite(uy)).toBe(true);
      }
    }

    expect(fluidCount).toBeGreaterThan(7000);
    expect(state.fine.rawDragForce).toBeGreaterThan(0);
    expect(state.fine.dragCd).toBeGreaterThan(0);
    expect(state.coarse.dragCd).toBeGreaterThan(0);

    const metrics = windTunnelDeck.getMetrics(state, params);
    expect(metrics.length).toBeGreaterThanOrEqual(5);
    expect(metrics.every((m) => m.status !== "alarm")).toBe(true);
  });

  it("paints and erases solid obstacle cells cleanly via handlePointer", () => {
    const params = windTunnelDeck.defaultParams();
    const state = windTunnelDeck.createState(1337, params);

    const normX = 0.65;
    const normY = 0.5;
    const gx = Math.floor(normX * FINE_WIDTH);
    const gy = Math.floor(normY * FINE_HEIGHT);
    const cellIdx = gy * FINE_WIDTH + gx;

    expect(state.fine.solid[cellIdx]).toBe(0);

    windTunnelDeck.handlePointer?.(state, normX, normY, true, params);
    windTunnelDeck.handlePointer?.(state, normX, normY, false, params);

    expect(state.fine.solid[cellIdx]).toBe(1);
    expect(state.customSolid[cellIdx]).toBe(1);

    // Step fluid around newly painted custom wall and verify stability
    windTunnelDeck.step(state, params, 2);
    expect(state.fine.minRho).toBeGreaterThan(0.5);

    // Erase the painted cell using brushErase toggle
    const eraseParams = { ...params, brushErase: true };
    windTunnelDeck.handlePointer?.(state, normX, normY, true, eraseParams);
    windTunnelDeck.handlePointer?.(state, normX, normY, false, eraseParams);

    expect(state.fine.solid[cellIdx]).toBe(0);
    expect(state.fine.rho[cellIdx] ?? 0).toBeGreaterThan(0.5);

    // Repaint and verify clear-obstacles action resets custom walls
    windTunnelDeck.handlePointer?.(state, normX, normY, true, params);
    windTunnelDeck.handlePointer?.(state, normX, normY, false, params);
    expect(state.fine.solid[cellIdx]).toBe(1);

    windTunnelDeck.applyAction?.(state, "clear-obstacles", params);
    expect(state.fine.solid[cellIdx]).toBe(0);
  });

  it("compares candidate aerodynamic shape drag across fine 120x64 and coarse 60x32 lattices", () => {
    const airfoilParams = {
      ...windTunnelDeck.defaultParams(),
      shapePreset: "airfoil",
      inflowSpeed: 0.095,
      viscosity: 0.025,
    };
    const state = windTunnelDeck.createState(4242, airfoilParams);
    for (let i = 0; i < 25; i += 1) {
      windTunnelDeck.step(state, airfoilParams, 1);
    }

    // Streamlined airfoil should exhibit lower fine-grid drag coefficient than bluff wedge
    expect(state.benchmarks.airfoil.fine.dragCd).toBeGreaterThan(0);
    expect(state.benchmarks["bluff-wedge"].fine.dragCd).toBeGreaterThan(
      state.benchmarks.airfoil.fine.dragCd,
    );
    expect(windTunnelDeck.wgslComputeSource).toContain("@compute");
  });

  it("scales reference diameter 2:1 across 120x64 vs 60x32 and stays NaN-free under full interior wall blockage and extreme u0/nu", () => {
    const extremeParams = {
      ...windTunnelDeck.defaultParams(),
      inflowSpeed: 0.16,
      viscosity: 0.006,
    };
    const state = windTunnelDeck.createState(777, extremeParams);
    expect(state.fine.refDiam).toBeCloseTo(2.0 * state.coarse.refDiam, 12);

    // Paint a vertical wall across the entire paintable channel height at x = 50%
    for (let k = 0; k <= 32; k += 1) {
      const ny = k / 32;
      windTunnelDeck.handlePointer?.(state, 0.5, ny, true, extremeParams);
    }
    windTunnelDeck.handlePointer?.(state, 0.5, 1.0, false, extremeParams);

    windTunnelDeck.step(state, extremeParams, 20);
    for (let i = 0; i < FINE_WIDTH * FINE_HEIGHT; i += 1) {
      expect(Number.isFinite(state.fine.rho[i] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(state.fine.ux[i] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(state.fine.uy[i] ?? Number.NaN)).toBe(true);
    }
    expect(Number.isFinite(state.fine.dragCd)).toBe(true);
    expect(Number.isFinite(state.coarse.dragCd)).toBe(true);

    // reset-flow re-warms benchmark shapes immediately so dragCd is strictly positive
    windTunnelDeck.applyAction?.(state, "reset-flow", extremeParams);
    expect(state.benchmarks.cylinder.fine.dragCd).toBeGreaterThan(0);
    expect(state.benchmarks.cylinder.coarse.dragCd).toBeGreaterThan(0);
  });
});

describe("Deck 2: automataGasDeck (HPP Reversible Lattice Gas & Bit-Parallel Rule 30)", () => {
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

    for (let t = 0; t < 35; t += 1) {
      automataGasDeck.step(state, params, 1);
    }

    // Verify irreversible-looking macroscopic expansion and entropy growth at t = 35
    const midMismatches = computeHppMismatchedCells(state.hppGrid, initialGridSnapshot);
    expect(midMismatches).toBeGreaterThan(400);
    expect(state.hppEntropy).toBeGreaterThan(initialEntropy + 0.8);
    expect(state.hppSignedStep).toBe(35);

    // Reverse time and run 35 steps back to t = 0
    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(true);

    for (let t = 0; t < 35; t += 1) {
      automataGasDeck.step(state, params, 1);
    }

    expect(state.hppSignedStep).toBe(0);
    expect(state.pausedAtOrigin).toBe(true);
    expect(automataGasDeck.isAutoPaused?.(state)).toBe(true);
    expect(computeHppMismatchedCells(state.hppGrid, initialGridSnapshot)).toBe(0);
    expect(computeHppBitHammingDistance(state.hppGrid, initialGridSnapshot)).toBe(0);
    expect(state.hppEntropy).toBeCloseTo(initialEntropy, 12);
    expect(state.hppTotalParticles).toBe(state.hppInitialParticles);

    // Extra steps while auto-paused hold cleanly at t = 0 instead of flying into negative time
    for (let extra = 0; extra < 20; extra += 1) {
      automataGasDeck.step(state, params, 1);
    }
    expect(state.hppSignedStep).toBe(0);
    expect(computeHppBitHammingDistance(state.hppGrid, initialGridSnapshot)).toBe(0);

    // Resuming from origin clears auto-pause and advances forward cleanly
    automataGasDeck.clearAutoPause?.(state);
    expect(automataGasDeck.isAutoPaused?.(state)).toBe(false);
    automataGasDeck.step(state, params, 3);
    expect(state.hppSignedStep).toBe(3);
  });

  it("preserves 0-bit Hamming reversibility after t=0 pointer painting and handles reverse-at-origin and double-reverse safely", () => {
    const params = automataGasDeck.defaultParams();
    const state = automataGasDeck.createState(31415, params);

    // Clicking reverse-time while already at t = 0 must keep forward arrow instead of plunging into negative time
    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(false);
    expect(state.hppSignedStep).toBe(0);

    // Paint custom high-density cells mid-grid at t = 0, then verify exact bijection forward & backward
    for (const [nx, ny] of [
      [0.2, 0.3],
      [0.75, 0.6],
      [0.5, 0.15],
    ] as const) {
      automataGasDeck.handlePointer?.(state, nx, ny, true, params);
    }
    const paintedOriginSnapshot = new Uint8Array(state.hppGrid);

    automataGasDeck.step(state, params, 18);
    expect(state.hppSignedStep).toBe(18);
    expect(computeHppBitHammingDistance(state.hppGrid, paintedOriginSnapshot)).toBeGreaterThan(200);

    // Double reverse: forward -> reverse (step 6 back to t=12) -> forward (step 8 up to t=20)
    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(true);
    automataGasDeck.step(state, params, 6);
    expect(state.hppSignedStep).toBe(12);

    automataGasDeck.applyAction?.(state, "reverse-time", params);
    expect(state.hppTimeReversed).toBe(false);
    expect(state.hppStopAtOriginArmed).toBe(false);
    automataGasDeck.step(state, params, 8);
    expect(state.hppSignedStep).toBe(20);

    // Now reverse all 20 steps back to t = 0 and verify exact 0-bit restoration of painted origin
    automataGasDeck.applyAction?.(state, "reverse-time", params);
    automataGasDeck.step(state, params, 25);
    expect(state.hppSignedStep).toBe(0);
    expect(state.pausedAtOrigin).toBe(true);
    expect(computeHppBitHammingDistance(state.hppGrid, paintedOriginSnapshot)).toBe(0);
    expect(computeHppBitHammingDistance(state.hppGrid, state.initialHppGrid)).toBe(0);
  });

  it("matches textbook single-cell Rule 30 truth table across 32-bit word boundaries", () => {
    // Verify all 8 elementary 3-cell neighborhoods directly on a 64-cell (2-word) ring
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

    // Test every neighborhood centered right on the 32-bit word boundary (cell 31 and cell 32)
    for (const boundaryCenter of [0, 31, 32, 63]) {
      for (const [leftBit, centerBit, rightBit, expectedOut] of expectedTruthTable) {
        const cells = new Uint8Array(64);
        cells[(boundaryCenter - 1 + 64) % 64] = leftBit;
        cells[boundaryCenter] = centerBit;
        cells[(boundaryCenter + 1) % 64] = rightBit;

        const wordsIn = packCellsToWords(cells);
        const wordsOut = new Uint32Array(wordsIn.length);
        stepRule30BitParallel(wordsIn, wordsOut);

        const unpackedOut = unpackWordsToCells(wordsOut, 64);
        expect(unpackedOut[boundaryCenter]).toBe(expectedOut);
      }
    }

    // Verify 64 steps of multi-word dense evolution against single-cell reference across 320 cells (10 words)
    const rng = new DeterministicRng(303030);
    const singleCur = new Uint8Array(RULE30_CELLS);
    const singleNext = new Uint8Array(RULE30_CELLS);
    for (let i = 0; i < RULE30_CELLS; i += 1) {
      singleCur[i] = rng.nextUint32() & 1;
    }

    let packedCur: Uint32Array = packCellsToWords(singleCur);
    let packedNext: Uint32Array = new Uint32Array(packedCur.length);

    for (let stepIdx = 0; stepIdx < 64; stepIdx += 1) {
      singleCellRule30Step(singleCur, singleNext);
      stepRule30BitParallel(packedCur, packedNext);

      const unpacked = unpackWordsToCells(packedNext, RULE30_CELLS);
      expect(unpacked).toEqual(singleNext);

      singleCur.set(singleNext);
      const tmp = packedCur;
      packedCur = packedNext;
      packedNext = tmp;
    }
  });

  it("tracks chaotic Lyapunov 1-bit damage spread in Rule 30 engine mode", () => {
    const params = {
      ...automataGasDeck.defaultParams(),
      engineMode: "rule30",
      rule30InitMode: "prng-tape",
    };
    const state = automataGasDeck.createState(777, params);
    expect(state.rule30DamageHamming).toBe(1);
    expect(state.rule30DamageSpan).toBe(1);

    for (let t = 0; t < 32; t += 1) {
      automataGasDeck.step(state, params, 1);
    }

    expect(state.rule30BitDensity).toBeGreaterThan(0.35);
    expect(state.rule30BitDensity).toBeLessThan(0.65);
    expect(state.rule30DamageHamming).toBeGreaterThan(5);
    expect(state.rule30DamageSpan).toBeGreaterThan(20);
    expect(automataGasDeck.wgslComputeSource).toContain("step_rule30_words");
    expect(automataGasDeck.wgslComputeSource).toContain("step_hpp_gas");
  });

  it("renders both decks cleanly and enforces zero em-dashes and zero exclamation marks in strings", () => {
    type RenderCtx = Parameters<typeof windTunnelDeck.render>[0];
    let fillRectCalls = 0;
    const noop = (): void => {
      // No-op canvas stub method
    };
    const stubCtx = {
      fillStyle: "#000",
      strokeStyle: "#fff",
      lineWidth: 1,
      font: "11px monospace",
      imageSmoothingEnabled: true,
      imageSmoothingQuality: "high",
      save: noop,
      restore: noop,
      beginPath: noop,
      moveTo: noop,
      lineTo: noop,
      stroke: noop,
      setLineDash: noop,
      strokeRect: noop,
      fillText: noop,
      drawImage: noop,
      fillRect: (): void => {
        fillRectCalls += 1;
      },
    } as unknown as RenderCtx;

    const wtParams = windTunnelDeck.defaultParams();
    const wtState = windTunnelDeck.createState(101, wtParams);
    windTunnelDeck.step(wtState, wtParams, 1);
    windTunnelDeck.render(stubCtx, 960, 540, wtState, wtParams);
    expect(fillRectCalls).toBeGreaterThan(100);

    const agParamsHpp = automataGasDeck.defaultParams();
    const agState = automataGasDeck.createState(202, agParamsHpp);
    automataGasDeck.render(stubCtx, 960, 540, agState, agParamsHpp);
    automataGasDeck.render(
      stubCtx,
      960,
      540,
      agState,
      { ...agParamsHpp, engineMode: "rule30" },
    );

    const textsToCheck: string[] = [
      windTunnelDeck.shortLabel,
      windTunnelDeck.title,
      windTunnelDeck.domain,
      windTunnelDeck.summary,
      windTunnelDeck.quickGuide.howToPlay,
      windTunnelDeck.quickGuide.whatToWatch,
      windTunnelDeck.invariantFormula,
      windTunnelDeck.wgslComputeSource,
      ...windTunnelDeck.actions.map((a) => a.label),
      ...windTunnelDeck.presets.map((p) => p.label),
      ...windTunnelDeck.getMetrics(wtState, wtParams).map((m) => `${m.label} ${m.value}`),
      automataGasDeck.shortLabel,
      automataGasDeck.title,
      automataGasDeck.domain,
      automataGasDeck.summary,
      automataGasDeck.quickGuide.howToPlay,
      automataGasDeck.quickGuide.whatToWatch,
      automataGasDeck.invariantFormula,
      automataGasDeck.wgslComputeSource,
      ...automataGasDeck.actions.map((a) => a.label),
      ...automataGasDeck.presets.map((p) => p.label),
      ...automataGasDeck.getMetrics(agState, agParamsHpp).map((m) => `${m.label} ${m.value}`),
    ];

    for (const txt of textsToCheck) {
      expect(txt.includes("\u2014")).toBe(false);
      expect(txt.includes("!")).toBe(false);
    }
  });
});
