// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { computeJbeamStability, jbeamFfbDeck } from "../../src/decks/jbeamFfb.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/jbeamFfbSolver (2000 Hz JBeam & Sim-Racing FFB)", () => {
  it("reports ok Gershgorin status on default GT3 setup and alarm when hubMassKg=1.8 and spokeSpring=420000 while pairwise stays lower", () => {
    const defaultParams = jbeamFfbDeck.defaultParams();
    const state = jbeamFfbDeck.createState(101, defaultParams);
    const defaultMetrics = jbeamFfbDeck.getMetrics(state, defaultParams);

    expect(defaultMetrics[0]?.status).toBe("ok");
    expect(defaultMetrics[1]?.status).toBe("ok");
    expect(state.nodalGershgorinMax).toBeLessThan(1.65);
    expect(state.pairwiseOmegaDtMax).toBeLessThan(state.nodalGershgorinMax);

    const breachParams = {
      ...defaultParams,
      hubMassKg: 1.8,
      spokeSpring: 420000,
    };
    const breachReport = computeJbeamStability(state, breachParams);
    const breachMetrics = jbeamFfbDeck.getMetrics(state, breachParams);

    expect(breachReport.nodalGershgorinMax).toBeGreaterThan(2.0);
    expect(breachReport.pairwiseOmegaDtMax).toBeLessThan(2.0);
    expect(breachReport.pairwiseOmegaDtMax).toBeLessThan(breachReport.nodalGershgorinMax);
    expect(breachMetrics[0]?.status).toBe("alarm");
    expect(breachMetrics[1]?.status).toBe("ok");
  });

  it("safely clamps explicit Verlet node excursions under Gershgorin breach without NaN values", () => {
    const params = jbeamFfbDeck.defaultParams();
    const state = jbeamFfbDeck.createState(202, params);

    jbeamFfbDeck.applyAction?.(state, "inject-hub-explosion", params);
    jbeamFfbDeck.step(state, params, 25);

    expect(state.nodalGershgorinMax).toBeGreaterThan(2.0);
    for (const node of state.nodes) {
      expect(Number.isFinite(node.x)).toBe(true);
      expect(Number.isFinite(node.y)).toBe(true);
      expect(Number.isFinite(node.vx)).toBe(true);
      expect(Number.isFinite(node.vy)).toBe(true);
    }
    for (const sample of state.ffbClippedRing) {
      expect(Number.isFinite(sample)).toBe(true);
    }

    jbeamFfbDeck.applyAction?.(state, "calm-setup", params);
    expect(jbeamFfbDeck.getMetrics(state, params)[0]?.status).toBe("ok");
  });

  it("raises Hann-windowed FFT >35 Hz rattle energy cleanly above threshold under 48 Hz kerb excitation", () => {
    const lowFreqParams = { ...jbeamFfbDeck.defaultParams(), kerbFreqHz: 12 };
    const lowState = jbeamFfbDeck.createState(303, lowFreqParams);
    jbeamFfbDeck.step(lowState, lowFreqParams, 16);
    expect(lowState.rattleEnergyRatio).toBeLessThan(0.22);
    expect(jbeamFfbDeck.getMetrics(lowState, lowFreqParams)[2]?.status).toBe("ok");

    const highFreqParams = { ...jbeamFfbDeck.defaultParams(), kerbFreqHz: 48 };
    const highState = jbeamFfbDeck.createState(303, highFreqParams);
    jbeamFfbDeck.step(highState, highFreqParams, 36);

    expect(highState.rattleEnergyRatio).toBeGreaterThan(0.4);
    expect(highState.rattleEnergyRatio).toBeGreaterThan(lowState.rattleEnergyRatio * 2.5);
    expect(jbeamFfbDeck.getMetrics(highState, highFreqParams)[2]?.status).toBe("alarm");
  });

  it("detects FFB saturation clipping, handles high damping safely, and places 48 Hz kerb peak near fundamental or harmonic", () => {
    const clipParams = { ...jbeamFfbDeck.defaultParams(), ffbLimitNm: 4.0, kerbFreqHz: 22 };
    const clipState = jbeamFfbDeck.createState(404, clipParams);
    jbeamFfbDeck.applyAction?.(clipState, "hit-kerb", clipParams);
    jbeamFfbDeck.step(clipState, clipParams, 10);
    expect(clipState.ffbPeakNm).toBeLessThanOrEqual(4.0001);
    expect(clipState.ffbClipRatio).toBeGreaterThan(0);

    jbeamFfbDeck.applyAction?.(clipState, "pluck-hub", clipParams);
    expect(Number.isFinite(clipState.latestFfbNm)).toBe(true);

    const highDampParams = {
      ...jbeamFfbDeck.defaultParams(),
      spokeSpring: 80000,
      hubMassKg: 1.5,
      beamDamp: 1800,
      kerbFreqHz: 14,
    };
    const dampState = jbeamFfbDeck.createState(515, highDampParams);
    jbeamFfbDeck.step(dampState, highDampParams, 24);
    expect(dampState.clampTriggered).toBe(false);

    const rattleParams = { ...jbeamFfbDeck.defaultParams(), kerbFreqHz: 48, ffbLimitNm: 15 };
    const rattleState = jbeamFfbDeck.createState(616, rattleParams);
    jbeamFfbDeck.step(rattleState, rattleParams, 24);
    const binHz = 500 / 256;
    let maxBin = 1;
    let maxMag = -1;
    for (let k = 18; k < 64; k += 1) {
      const mag = rattleState.fftSpectrum[k] ?? 0;
      if (mag > maxMag) {
        maxMag = mag;
        maxBin = k;
      }
    }
    const peakHz = maxBin * binHz;
    const nearFundamentalOrSecond =
      Math.abs(peakHz - 48) <= 4.0 || Math.abs(peakHz - 96) <= 4.0;
    expect(nearFundamentalOrSecond).toBe(true);

    const hostileReport = computeJbeamStability(dampState, {
      spokeSpring: -50000,
      hubMassKg: -2,
      beamDamp: -100,
      kerbFreqHz: -10,
      ffbLimitNm: -4,
    });
    expect(Number.isFinite(hostileReport.nodalGershgorinMax)).toBe(true);

    const ctx = createMockCanvasContext();
    jbeamFfbDeck.handlePointer?.(dampState, 0.25, 0.45, true, highDampParams);
    jbeamFfbDeck.render(ctx, 960, 540, dampState, highDampParams);
  });
});
