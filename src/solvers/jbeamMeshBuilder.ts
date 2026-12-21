// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { fftRadix2InPlace } from "../math/fft.ts";
import { clamp } from "../math/scalar.ts";

export const FFB_SAMPLE_RATE_HZ = 500;
export const FFB_FFT_SIZE = 256;
export const FFB_FFT_HALF = 128;
export const FFB_RATTLE_CUTOFF_HZ = 35;

export const RIM_STATIONS = 18;
const SPOKES_PER_STATION = 2;
export const WHEEL_RADIUS_M = 0.32;
const RIM_NODE_MASS_KG = 1.35;

const IDX_CHASSIS_LOWER = 0;
const IDX_CHASSIS_UPPER = 1;
const IDX_CHASSIS_TOWER = 2;
const IDX_STEER_RACK = 3;
export const IDX_UPRIGHT_TOP = 4;
export const IDX_UPRIGHT_BOT = 5;
const IDX_STEER_ARM = 6;
export const IDX_HUB = 7;
export const IDX_RIM_FIRST = 8;

export type BeamRole =
  | "spoke"
  | "tire-belt"
  | "tire-chord"
  | "upright"
  | "wishbone"
  | "coilover"
  | "tierod";

export interface JbeamNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  restX: number;
  restY: number;
  mass: number;
  pinned: boolean;
  gershgorinDt: number;
}

export interface JbeamBeam {
  readonly a: number;
  readonly b: number;
  readonly restLen: number;
  readonly role: BeamRole;
  readonly baseStiffness: number;
  readonly baseDamping: number;
  strain: number;
  axialForceN: number;
  pairwiseDt: number;
}

export function beamEffectiveStiffness(beam: JbeamBeam, spokeSpring: number): number {
  return beam.role === "spoke" ? spokeSpring : beam.baseStiffness;
}

export function beamEffectiveDamping(beam: JbeamBeam, beamDamp: number): number {
  switch (beam.role) {
    case "spoke":
      return beamDamp * 0.24;
    case "tire-belt":
    case "tire-chord":
      return beamDamp * 0.35;
    case "coilover":
      return beamDamp * 4.2;
    case "tierod":
      return beamDamp * 1.4;
    case "wishbone":
    case "upright":
      return beamDamp * 0.85;
  }
}

export function sawtoothKerbHeightM(phaseCycles: number, strikeBoost: number): number {
  const theta = 2.0 * Math.PI * phaseCycles;
  const fundamental = Math.sin(theta);
  const skewHarmonic = 0.24 * Math.sin(2.0 * theta - 0.55);
  const baseAmp = 0.014 + strikeBoost * 0.026;
  return (0.78 * fundamental + skewHarmonic) * baseAmp;
}

export function buildSuspensionGraph(hubMassKg: number): {
  nodes: JbeamNode[];
  beams: JbeamBeam[];
  tierodBeamIndex: number;
} {
  const nodes: JbeamNode[] = [];
  const addNode = (x: number, y: number, mass: number, pinned: boolean): void => {
    nodes.push({ x, y, vx: 0, vy: 0, restX: x, restY: y, mass, pinned, gershgorinDt: 0 });
  };

  addNode(-0.46, -0.09, 120.0, true);
  addNode(-0.42, 0.17, 120.0, true);
  addNode(-0.34, 0.36, 120.0, true);
  addNode(-0.47, -0.02, 120.0, true);

  addNode(-0.07, 0.16, 4.8, false);
  addNode(-0.06, -0.11, 5.6, false);
  addNode(-0.15, 0.06, 4.4, false);
  addNode(0.0, 0.0, hubMassKg, false);

  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const theta = (2.0 * Math.PI * r) / RIM_STATIONS - Math.PI * 0.5;
    addNode(
      Math.cos(theta) * WHEEL_RADIUS_M,
      Math.sin(theta) * WHEEL_RADIUS_M,
      RIM_NODE_MASS_KG,
      false,
    );
  }

  const beams: JbeamBeam[] = [];
  const addBeam = (
    a: number,
    b: number,
    role: BeamRole,
    baseStiffness: number,
    baseDamping: number,
    preloadFactor = 1.0,
  ): number => {
    const na = nodes[a];
    const nb = nodes[b];
    const dist = Math.hypot((nb?.x ?? 0) - (na?.x ?? 0), (nb?.y ?? 0) - (na?.y ?? 0));
    const idx = beams.length;
    beams.push({
      a,
      b,
      restLen: dist * preloadFactor,
      role,
      baseStiffness,
      baseDamping,
      strain: 0,
      axialForceN: 0,
      pairwiseDt: 0,
    });
    return idx;
  };

  addBeam(IDX_CHASSIS_LOWER, IDX_UPRIGHT_BOT, "wishbone", 410000, 320);
  addBeam(IDX_CHASSIS_UPPER, IDX_UPRIGHT_TOP, "wishbone", 370000, 300);
  addBeam(IDX_CHASSIS_TOWER, IDX_UPRIGHT_BOT, "coilover", 74000, 1200, 1.045);
  const tierodBeamIndex = addBeam(IDX_STEER_RACK, IDX_STEER_ARM, "tierod", 350000, 420);

  addBeam(IDX_UPRIGHT_TOP, IDX_UPRIGHT_BOT, "upright", 440000, 320);
  addBeam(IDX_UPRIGHT_BOT, IDX_STEER_ARM, "upright", 420000, 320);
  addBeam(IDX_UPRIGHT_TOP, IDX_STEER_ARM, "upright", 420000, 320);

  addBeam(IDX_HUB, IDX_UPRIGHT_TOP, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_UPRIGHT_BOT, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_STEER_ARM, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_UPRIGHT_BOT, "upright", 380000, 290);

  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const rimIdx = IDX_RIM_FIRST + r;
    for (let s = 0; s < SPOKES_PER_STATION; s += 1) {
      addBeam(IDX_HUB, rimIdx, "spoke", 140000, 80);
    }
  }

  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const curr = IDX_RIM_FIRST + r;
    addBeam(curr, IDX_RIM_FIRST + ((r + 1) % RIM_STATIONS), "tire-belt", 110000, 110);
    addBeam(curr, IDX_RIM_FIRST + ((r + 2) % RIM_STATIONS), "tire-chord", 62000, 95);
  }

  return { nodes, beams, tierodBeamIndex };
}

export function recomputeFfbSpectrum(args: {
  readonly ffbRawRing: Float64Array;
  readonly ffbClippedRing: Float64Array;
  readonly fftSpectrum: Float64Array;
  readonly scratchFftRe: Float64Array;
  readonly scratchFftIm: Float64Array;
  readonly ringWriteIdx: number;
  readonly ffbLimitNmRaw: number;
}): {
  readonly rattleEnergyRatio: number;
  readonly ffbClipRatio: number;
  readonly ffbPeakNm: number;
} {
  const ffbLimitNm = Math.max(0.5, args.ffbLimitNmRaw);
  const real = args.scratchFftRe;
  const imag = args.scratchFftIm;

  let mean = 0;
  let clippedCount = 0;
  let peakNm = 0;

  for (let n = 0; n < FFB_FFT_SIZE; n += 1) {
    const idx = (args.ringWriteIdx + n) % FFB_FFT_SIZE;
    const rawVal = args.ffbRawRing[idx] ?? 0;
    const clippedVal = clamp(rawVal, -ffbLimitNm, ffbLimitNm);
    args.ffbClippedRing[idx] = clippedVal;
    mean += clippedVal;
    if (Math.abs(rawVal) >= ffbLimitNm - 1e-6) {
      clippedCount += 1;
    }
    peakNm = Math.max(peakNm, Math.abs(clippedVal));
  }
  mean /= FFB_FFT_SIZE;

  for (let n = 0; n < FFB_FFT_SIZE; n += 1) {
    const idx = (args.ringWriteIdx + n) % FFB_FFT_SIZE;
    const centered = (args.ffbClippedRing[idx] ?? 0) - mean;
    const hann = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / (FFB_FFT_SIZE - 1)));
    real[n] = centered * hann;
    imag[n] = 0;
  }

  fftRadix2InPlace(real, imag);

  const binHz = FFB_SAMPLE_RATE_HZ / FFB_FFT_SIZE;
  let totalAcPower = 0;
  let highFreqRattlePower = 0;

  args.fftSpectrum[0] = 0;
  for (let k = 1; k < FFB_FFT_HALF; k += 1) {
    const re = real[k] ?? 0;
    const im = imag[k] ?? 0;
    const power = re * re + im * im;
    args.fftSpectrum[k] = (2.0 * Math.sqrt(power)) / (0.5 * FFB_FFT_SIZE);
    totalAcPower += power;
    if (k * binHz > FFB_RATTLE_CUTOFF_HZ) {
      highFreqRattlePower += power;
    }
  }

  return {
    rattleEnergyRatio: totalAcPower > 1e-8 ? highFreqRattlePower / totalAcPower : 0,
    ffbClipRatio: clippedCount / FFB_FFT_SIZE,
    ffbPeakNm: peakNm,
  };
}
