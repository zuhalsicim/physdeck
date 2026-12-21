// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  computeComplexEnergy,
  fft2dUnitaryInPlace,
  fftShift2dInPlace,
} from "../math/fft.ts";
import { wrapPhasePi } from "../math/scalar.ts";

export const OPTICS_SIZE = 64;
export type TargetPatternId = "ring-trap" | "twin-foci" | "crosshair";

export interface FraunhoferOpticsFields {
  opticsIteration: number;
  readonly pupilAmp: Float64Array;
  readonly phaseMask: Float64Array;
  readonly targetIntensity: Float64Array;
  readonly targetAmp: Float64Array;
  readonly focalIntensity: Float64Array;
  readonly workRe: Float64Array;
  readonly workIm: Float64Array;
  readonly scratch1dRe: Float64Array;
  readonly scratch1dIm: Float64Array;
  cachedTargetPattern: TargetPatternId;
  apertureEnergy: number;
  focalEnergy: number;
  focalCorrelation: number;
  targetEfficiency: number;
  readonly correlationHistory: number[];
}

export function parseTargetPattern(raw: string): TargetPatternId {
  if (raw === "twin-foci" || raw === "crosshair") {
    return raw;
  }
  return "ring-trap";
}

export function buildPupilAmplitude(size: number): Float64Array {
  const pupil = new Float64Array(size * size);
  let energy = 0.0;
  for (let r = 0; r < size; r += 1) {
    const ny = (2.0 * (r + 0.5)) / size - 1.0;
    for (let c = 0; c < size; c += 1) {
      const nx = (2.0 * (c + 0.5)) / size - 1.0;
      const rad = Math.hypot(nx, ny);
      let amp = 0.0;
      if (rad <= 0.92) {
        const taper = rad > 0.8 ? 0.5 * (1.0 + Math.cos(((rad - 0.8) / 0.12) * Math.PI)) : 1.0;
        amp = Math.exp(-0.95 * rad * rad) * taper;
      }
      pupil[r * size + c] = amp;
      energy += amp * amp;
    }
  }
  const scale = energy > 0 ? 1.0 / Math.sqrt(energy) : 1.0;
  for (let i = 0; i < pupil.length; i += 1) {
    pupil[i] = (pupil[i] ?? 0) * scale;
  }
  return pupil;
}

export function buildTargetFocalPattern(
  size: number,
  pattern: TargetPatternId,
  outIntensity: Float64Array,
  outAmp: Float64Array,
): void {
  const mid = size * 0.5;
  let total = 0.0;

  for (let r = 0; r < size; r += 1) {
    const dy = r - mid;
    for (let c = 0; c < size; c += 1) {
      const dx = c - mid;
      let val: number;
      if (pattern === "ring-trap") {
        const dr = Math.hypot(dx, dy) - 11.5;
        val = Math.exp(-(dr * dr) / (2.0 * 1.85 * 1.85));
      } else if (pattern === "twin-foci") {
        const d1Sq = (dx + 11.0) * (dx + 11.0) + dy * dy;
        const d2Sq = (dx - 11.0) * (dx - 11.0) + dy * dy;
        val = Math.exp(-d1Sq / (2.0 * 2.2 * 2.2)) + Math.exp(-d2Sq / (2.0 * 2.2 * 2.2));
      } else {
        const inCrossSpan = Math.max(Math.abs(dx), Math.abs(dy)) <= 16.5;
        const hBar = inCrossSpan ? Math.exp(-(dy * dy) / (2.0 * 1.35 * 1.35)) : 0.0;
        const vBar = inCrossSpan ? Math.exp(-(dx * dx) / (2.0 * 1.35 * 1.35)) : 0.0;
        const ring =
          Math.exp(-Math.pow(Math.hypot(dx, dy) - 16.5, 2) / (2.0 * 1.2 * 1.2)) * 0.45;
        val = Math.max(hBar, vBar) + ring;
      }
      outIntensity[r * size + c] = val;
      total += val;
    }
  }

  const invTotal = total > 0 ? 1.0 / total : 1.0;
  for (let i = 0; i < outIntensity.length; i += 1) {
    const normI = (outIntensity[i] ?? 0) * invTotal;
    outIntensity[i] = normI;
    outAmp[i] = Math.sqrt(normI);
  }
}

export function evaluateFraunhoferField(
  state: FraunhoferOpticsFields,
  recordHistory: boolean,
  historyLimit = 90,
): void {
  const n = OPTICS_SIZE * OPTICS_SIZE;
  for (let i = 0; i < n; i += 1) {
    const amp = state.pupilAmp[i] ?? 0;
    const phi = state.phaseMask[i] ?? 0;
    state.workRe[i] = amp * Math.cos(phi);
    state.workIm[i] = amp * Math.sin(phi);
  }
  state.apertureEnergy = computeComplexEnergy(state.workRe, state.workIm);

  fft2dUnitaryInPlace(
    state.workRe,
    state.workIm,
    OPTICS_SIZE,
    false,
    state.scratch1dRe,
    state.scratch1dIm,
  );
  fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);

  let focalE = 0.0;
  let dotIT = 0.0;
  let normISq = 0.0;
  let normTSq = 0.0;
  let roiEnergy = 0.0;

  for (let i = 0; i < n; i += 1) {
    const ur = state.workRe[i] ?? 0;
    const ui = state.workIm[i] ?? 0;
    const inten = ur * ur + ui * ui;
    state.focalIntensity[i] = inten;
    focalE += inten;

    const targ = state.targetIntensity[i] ?? 0;
    dotIT += inten * targ;
    normISq += inten * inten;
    normTSq += targ * targ;
    if (targ > 0.25 / n) {
      roiEnergy += inten;
    }
  }

  state.focalEnergy = focalE;
  const denom = Math.sqrt(normISq * normTSq);
  state.focalCorrelation = denom > 1e-15 ? dotIT / denom : 0.0;
  state.targetEfficiency = focalE > 1e-15 ? roiEnergy / focalE : 0.0;

  if (recordHistory) {
    state.correlationHistory.push(state.focalCorrelation);
    if (state.correlationHistory.length > historyLimit) {
      state.correlationHistory.shift();
    }
  }
}

export function stepGerchbergSaxtonOptics(
  state: FraunhoferOpticsFields,
  targetPattern: TargetPatternId,
  gain: number,
  steps: number,
): void {
  if (targetPattern !== state.cachedTargetPattern) {
    buildTargetFocalPattern(OPTICS_SIZE, targetPattern, state.targetIntensity, state.targetAmp);
    state.cachedTargetPattern = targetPattern;
    evaluateFraunhoferField(state, false);
  }

  const n = OPTICS_SIZE * OPTICS_SIZE;
  for (let s = 0; s < steps; s += 1) {
    for (let i = 0; i < n; i += 1) {
      const amp = state.pupilAmp[i] ?? 0;
      const phi = state.phaseMask[i] ?? 0;
      state.workRe[i] = amp * Math.cos(phi);
      state.workIm[i] = amp * Math.sin(phi);
    }
    fft2dUnitaryInPlace(
      state.workRe,
      state.workIm,
      OPTICS_SIZE,
      false,
      state.scratch1dRe,
      state.scratch1dIm,
    );
    fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);

    for (let i = 0; i < n; i += 1) {
      const ur = state.workRe[i] ?? 0;
      const ui = state.workIm[i] ?? 0;
      const mag = Math.hypot(ur, ui);
      const tAmp = state.targetAmp[i] ?? 0;
      if (mag > 1e-14) {
        state.workRe[i] = (ur * tAmp) / mag;
        state.workIm[i] = (ui * tAmp) / mag;
      } else {
        state.workRe[i] = tAmp;
        state.workIm[i] = 0.0;
      }
    }

    fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);
    fft2dUnitaryInPlace(
      state.workRe,
      state.workIm,
      OPTICS_SIZE,
      true,
      state.scratch1dRe,
      state.scratch1dIm,
    );

    for (let i = 0; i < n; i += 1) {
      const gsPhi = Math.atan2(state.workIm[i] ?? 0, state.workRe[i] ?? 0);
      const curPhi = state.phaseMask[i] ?? 0;
      const delta = Math.atan2(Math.sin(gsPhi - curPhi), Math.cos(gsPhi - curPhi));
      state.phaseMask[i] = wrapPhasePi(curPhi + gain * delta);
    }
    state.opticsIteration += 1;
    evaluateFraunhoferField(state, true);
  }
}
