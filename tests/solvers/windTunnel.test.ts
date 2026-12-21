// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { FINE_HEIGHT, FINE_WIDTH, windTunnelDeck } from "../../src/decks/windTunnel.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/windTunnelSolver (D2Q9 BGK Lattice-Boltzmann)", () => {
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

    windTunnelDeck.step(state, params, 2);
    expect(state.fine.minRho).toBeGreaterThan(0.5);

    const eraseParams = { ...params, brushErase: true };
    windTunnelDeck.handlePointer?.(state, normX, normY, true, eraseParams);
    windTunnelDeck.handlePointer?.(state, normX, normY, false, eraseParams);
    expect(state.fine.solid[cellIdx]).toBe(0);
    expect(state.fine.rho[cellIdx] ?? 0).toBeGreaterThan(0.5);

    windTunnelDeck.handlePointer?.(state, normX, normY, true, params);
    windTunnelDeck.handlePointer?.(state, normX, normY, false, params);
    expect(state.fine.solid[cellIdx]).toBe(1);

    windTunnelDeck.applyAction?.(state, "clear-obstacles", params);
    expect(state.fine.solid[cellIdx]).toBe(0);
  });

  it("compares candidate aerodynamic shape drag across fine 120x64 and coarse 60x32 lattices and renders cleanly", () => {
    const airfoilParams = {
      ...windTunnelDeck.defaultParams(),
      shapePreset: "airfoil",
      inflowSpeed: 0.095,
      viscosity: 0.025,
    };
    const state = windTunnelDeck.createState(4242, airfoilParams);
    windTunnelDeck.step(state, airfoilParams, 25);

    expect(state.benchmarks.airfoil.fine.dragCd).toBeGreaterThan(0);
    expect(state.benchmarks["bluff-wedge"].fine.dragCd).toBeGreaterThan(
      state.benchmarks.airfoil.fine.dragCd,
    );

    const ctx = createMockCanvasContext();
    windTunnelDeck.render(ctx, 960, 540, state, airfoilParams);
  });

  it("scales reference diameter 2:1 across 120x64 vs 60x32 and stays NaN-free under full interior wall blockage", () => {
    const extremeParams = {
      ...windTunnelDeck.defaultParams(),
      inflowSpeed: 0.16,
      viscosity: 0.006,
    };
    const state = windTunnelDeck.createState(777, extremeParams);
    expect(state.fine.refDiam).toBeCloseTo(2.0 * state.coarse.refDiam, 12);

    for (let k = 0; k <= 32; k += 1) {
      windTunnelDeck.handlePointer?.(state, 0.5, k / 32, true, extremeParams);
    }
    windTunnelDeck.handlePointer?.(state, 0.5, 1.0, false, extremeParams);

    windTunnelDeck.step(state, extremeParams, 20);
    for (let i = 0; i < FINE_WIDTH * FINE_HEIGHT; i += 1) {
      expect(Number.isFinite(state.fine.rho[i] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(state.fine.ux[i] ?? Number.NaN)).toBe(true);
      expect(Number.isFinite(state.fine.uy[i] ?? Number.NaN)).toBe(true);
    }

    windTunnelDeck.applyAction?.(state, "reset-flow", extremeParams);
    expect(state.benchmarks.cylinder.fine.dragCd).toBeGreaterThan(0);
    expect(state.benchmarks.cylinder.coarse.dragCd).toBeGreaterThan(0);
  });
});
