// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  computeComplexEnergy,
  fft1dUnitaryInPlace,
  fft2dUnitaryInPlace,
  fftShift2dInPlace,
} from "../math/fft.ts";
import { DeterministicRng } from "../math/prng.ts";
import { clampInt, wrapPhasePi } from "../math/scalar.ts";
import { vectorNorm2 } from "../math/vector.ts";
import { numParam, strParam, type DeckParams, type MetricStatus } from "../types.ts";
import {
  OPTICS_SIZE,
  buildPupilAmplitude,
  buildTargetFocalPattern,
  evaluateFraunhoferField,
  parseTargetPattern,
  stepGerchbergSaxtonOptics,
  type FraunhoferOpticsFields,
  type TargetPatternId,
} from "./fraunhoferOptics.ts";
import {
  buildSheppLoganPhantom,
  buildSparseRadonMatrix,
  computeTikhonovH1Grad,
  radonForward,
  radonTranspose,
  type SparseRadonMatrix,
} from "./radonOperator.ts";

export {
  OPTICS_SIZE,
  computeComplexEnergy,
  fft1dUnitaryInPlace,
  fft2dUnitaryInPlace,
  fftShift2dInPlace,
  parseTargetPattern,
  type TargetPatternId,
};

export const PHANTOM_SIZE = 48;
export const NUM_DETECTORS = 44;
export const MAX_ANGLES = 36;
export const MOROZOV_TAU = 1.02;
const HISTORY_LIMIT = 90;

export type WaveLabMode = "tomography" | "phase-optics";

export interface WaveTomographyState extends FraunhoferOpticsFields {
  seed: number;
  tomoIteration: number;
  readonly xTrue: Float64Array;
  readonly xTrueNorm: number;
  readonly unitNoiseBank: Float64Array;
  radon: SparseRadonMatrix;
  sinogramClean: Float64Array;
  sinogramNoisy: Float64Array;
  readonly xRecon: Float64Array;
  readonly xPrev: Float64Array;
  readonly residualVec: Float64Array;
  readonly gradData: Float64Array;
  readonly gradReg: Float64Array;
  cachedNumAngles: number;
  cachedNoiseSigma: number;
  residualNorm: number;
  morozovFloor: number;
  relativeL2Error: number;
  psnrDb: number;
  minRelativeL2Error: number;
  readonly residualHistory: number[];
  readonly floorHistory: number[];
  readonly relErrorHistory: number[];
}

export function parseWaveLabMode(raw: string): WaveLabMode {
  return raw === "phase-optics" ? "phase-optics" : "tomography";
}

function pushBounded(arr: number[], value: number): void {
  arr.push(value);
  if (arr.length > HISTORY_LIMIT) {
    arr.shift();
  }
}

function updateTomographyTelemetry(state: WaveTomographyState, recordHistory: boolean): void {
  radonForward(state.radon, state.xRecon, state.residualVec);
  const m = state.radon.numRows;
  let resSq = 0.0;
  for (let i = 0; i < m; i += 1) {
    const diff = (state.residualVec[i] ?? 0) - (state.sinogramNoisy[i] ?? 0);
    state.residualVec[i] = diff;
    resSq += diff * diff;
  }
  state.residualNorm = Math.sqrt(resSq);
  state.morozovFloor = MOROZOV_TAU * Math.sqrt(m) * state.cachedNoiseSigma;

  const n = state.xTrue.length;
  let errSq = 0.0;
  for (let j = 0; j < n; j += 1) {
    const d = (state.xRecon[j] ?? 0) - (state.xTrue[j] ?? 0);
    errSq += d * d;
  }
  const mse = errSq / n;
  const relErr = state.xTrueNorm > 0 ? Math.sqrt(errSq) / state.xTrueNorm : 0.0;
  state.relativeL2Error = relErr;
  state.psnrDb = mse > 1e-12 ? 10.0 * Math.log10(1.0 / mse) : 99.0;
  if (state.tomoIteration > 0 && relErr < state.minRelativeL2Error) {
    state.minRelativeL2Error = relErr;
  }

  if (recordHistory) {
    pushBounded(state.residualHistory, state.residualNorm);
    pushBounded(state.floorHistory, state.morozovFloor);
    pushBounded(state.relErrorHistory, state.relativeL2Error);
  }
}

function rebuildSinogramAndResetRecon(
  state: WaveTomographyState,
  numAngles: number,
  noiseSigma: number,
): void {
  if (numAngles !== state.radon.numAngles) {
    state.radon = buildSparseRadonMatrix(PHANTOM_SIZE, numAngles, NUM_DETECTORS);
    state.sinogramClean = new Float64Array(state.radon.numRows);
    state.sinogramNoisy = new Float64Array(state.radon.numRows);
    radonForward(state.radon, state.xTrue, state.sinogramClean);
  }
  for (let i = 0; i < state.radon.numRows; i += 1) {
    state.sinogramNoisy[i] =
      (state.sinogramClean[i] ?? 0) + noiseSigma * (state.unitNoiseBank[i] ?? 0);
  }
  state.cachedNumAngles = numAngles;
  state.cachedNoiseSigma = noiseSigma;
  state.xRecon.fill(0.0);
  state.xPrev.fill(0.0);
  state.residualVec.fill(0.0);
  state.tomoIteration = 0;
  state.minRelativeL2Error = 1.0;
  state.residualHistory.length = 0;
  state.floorHistory.length = 0;
  state.relErrorHistory.length = 0;
  updateTomographyTelemetry(state, true);
}

function seedPhaseMask(state: WaveTomographyState): void {
  const rng = new DeterministicRng((state.seed ^ 0x51a7e913) >>> 0);
  for (let i = 0; i < OPTICS_SIZE * OPTICS_SIZE; i += 1) {
    state.phaseMask[i] = rng.nextRange(-Math.PI, Math.PI);
  }
  state.opticsIteration = 0;
  state.correlationHistory.length = 0;
  evaluateFraunhoferField(state, true);
}

export function morozovMetricStatus(state: WaveTomographyState): MetricStatus {
  if (state.cachedNoiseSigma <= 1e-9 || state.morozovFloor <= 1e-12) {
    return "ok";
  }
  if (state.residualNorm < state.morozovFloor) {
    return "alarm";
  }
  if (state.residualNorm > 2.6 * state.morozovFloor) {
    return "warn";
  }
  return "ok";
}

export function createWaveTomographyState(seed: number, params: DeckParams): WaveTomographyState {
  const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);
  const noiseSigma = Math.max(0.0, numParam(params, "noiseSigma", 0.04));
  const targetPattern = parseTargetPattern(strParam(params, "targetPattern", "ring-trap"));

  const xTrue = buildSheppLoganPhantom(PHANTOM_SIZE);
  const xTrueNorm = vectorNorm2(xTrue);

  const rng = new DeterministicRng(seed);
  const unitNoiseBank = new Float64Array(MAX_ANGLES * NUM_DETECTORS);
  for (let i = 0; i < unitNoiseBank.length; i += 1) {
    unitNoiseBank[i] = rng.nextGaussian();
  }

  const radon = buildSparseRadonMatrix(PHANTOM_SIZE, numAngles, NUM_DETECTORS);
  const sinogramClean = new Float64Array(radon.numRows);
  const sinogramNoisy = new Float64Array(radon.numRows);
  radonForward(radon, xTrue, sinogramClean);
  for (let i = 0; i < radon.numRows; i += 1) {
    sinogramNoisy[i] = (sinogramClean[i] ?? 0) + noiseSigma * (unitNoiseBank[i] ?? 0);
  }

  const pupilAmp = buildPupilAmplitude(OPTICS_SIZE);
  const targetIntensity = new Float64Array(OPTICS_SIZE * OPTICS_SIZE);
  const targetAmp = new Float64Array(OPTICS_SIZE * OPTICS_SIZE);
  buildTargetFocalPattern(OPTICS_SIZE, targetPattern, targetIntensity, targetAmp);

  const state: WaveTomographyState = {
    seed,
    tomoIteration: 0,
    opticsIteration: 0,
    xTrue,
    xTrueNorm,
    unitNoiseBank,
    radon,
    sinogramClean,
    sinogramNoisy,
    xRecon: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
    xPrev: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
    residualVec: new Float64Array(MAX_ANGLES * NUM_DETECTORS),
    gradData: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
    gradReg: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
    cachedNumAngles: numAngles,
    cachedNoiseSigma: noiseSigma,
    residualNorm: 0.0,
    morozovFloor: 0.0,
    relativeL2Error: 1.0,
    psnrDb: 0.0,
    minRelativeL2Error: 1.0,
    residualHistory: [],
    floorHistory: [],
    relErrorHistory: [],
    pupilAmp,
    phaseMask: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
    targetIntensity,
    targetAmp,
    focalIntensity: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
    workRe: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
    workIm: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
    scratch1dRe: new Float64Array(OPTICS_SIZE),
    scratch1dIm: new Float64Array(OPTICS_SIZE),
    cachedTargetPattern: targetPattern,
    apertureEnergy: 1.0,
    focalEnergy: 1.0,
    focalCorrelation: 0.0,
    targetEfficiency: 0.0,
    correlationHistory: [],
  };

  updateTomographyTelemetry(state, true);
  seedPhaseMask(state);
  return state;
}

export function stepWaveTomography(
  state: WaveTomographyState,
  params: DeckParams,
  substeps = 1,
): void {
  const mode = parseWaveLabMode(strParam(params, "labMode", "tomography"));
  const steps = Math.max(1, Math.round(substeps));

  if (mode === "tomography") {
    const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);
    const noiseSigma = Math.max(0.0, numParam(params, "noiseSigma", 0.04));
    const regLambda = Math.max(0.0, numParam(params, "regLambda", 0.04));

    if (
      numAngles !== state.cachedNumAngles ||
      Math.abs(noiseSigma - state.cachedNoiseSigma) > 1e-12
    ) {
      rebuildSinogramAndResetRecon(state, numAngles, noiseSigma);
    }

    for (let s = 0; s < steps; s += 1) {
      const lData = state.radon.spectralNormSq;
      const lambdaEff = regLambda * lData * 1.35;
      const alpha = 1.42 / (lData + 8.55 * lambdaEff);
      const beta = state.tomoIteration === 0 ? 0.0 : 0.58;
      const nPix = state.xRecon.length;

      for (let inner = 0; inner < 2; inner += 1) {
        radonForward(state.radon, state.xRecon, state.residualVec);
        for (let i = 0; i < state.radon.numRows; i += 1) {
          state.residualVec[i] = (state.residualVec[i] ?? 0) - (state.sinogramNoisy[i] ?? 0);
        }
        radonTranspose(state.radon, state.residualVec, state.gradData);
        if (lambdaEff > 0.0) {
          computeTikhonovH1Grad(state.xRecon, PHANTOM_SIZE, state.gradReg);
        } else {
          state.gradReg.fill(0.0);
        }
        const mom = state.tomoIteration === 0 && inner === 0 ? 0.0 : beta;
        for (let j = 0; j < nPix; j += 1) {
          const cur = state.xRecon[j] ?? 0;
          const prev = state.xPrev[j] ?? 0;
          const grad = (state.gradData[j] ?? 0) + lambdaEff * (state.gradReg[j] ?? 0);
          state.xPrev[j] = cur;
          state.xRecon[j] = Math.max(-0.55, Math.min(1.55, cur - alpha * grad + mom * (cur - prev)));
        }
      }
      state.tomoIteration += 1;
      updateTomographyTelemetry(state, true);
    }
  } else {
    const targetPattern = parseTargetPattern(strParam(params, "targetPattern", "ring-trap"));
    const gain = Math.max(0.1, Math.min(1.0, numParam(params, "phaseMix", 0.85)));
    stepGerchbergSaxtonOptics(state, targetPattern, gain, steps);
  }
}

export function applyWaveTomographyAction(
  state: WaveTomographyState,
  actionId: string,
  params: DeckParams,
): void {
  const mode = parseWaveLabMode(strParam(params, "labMode", "tomography"));
  const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);

  if (actionId === "restart-solver") {
    if (mode === "tomography") {
      rebuildSinogramAndResetRecon(
        state,
        numAngles,
        Math.max(0.0, numParam(params, "noiseSigma", 0.04)),
      );
    } else {
      seedPhaseMask(state);
    }
  } else if (actionId === "overfit-demo") {
    params.labMode = "tomography";
    params.regLambda = 0.0;
    const curSigma = numParam(params, "noiseSigma", 0.04);
    const demoSigma = curSigma < 0.08 ? 0.12 : curSigma;
    params.noiseSigma = demoSigma;
    rebuildSinogramAndResetRecon(state, numAngles, demoSigma);
  } else if (actionId === "morozov-sweetspot") {
    params.labMode = "tomography";
    const sigma = Math.max(0.005, numParam(params, "noiseSigma", 0.04));
    params.regLambda = Math.min(0.25, Math.max(0.03, Number((1.85 * sigma).toFixed(3))));
    rebuildSinogramAndResetRecon(state, numAngles, sigma);
  }
}

export function paintWaveTomographyAtNormalized(
  state: WaveTomographyState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  if (!isPressed) {
    return;
  }
  const sqY0 = 62.0 / 540.0;
  const sqYSpan = 274.0 / 540.0;
  if (normY < sqY0 - 0.015 || normY > sqY0 + sqYSpan + 0.015) {
    return;
  }
  const localY = Math.max(0.0, Math.min(1.0, (normY - sqY0) / sqYSpan));
  const mode = parseWaveLabMode(strParam(params, "labMode", "tomography"));
  const p1X0 = 27.0 / 960.0;
  const p3X0 = 659.0 / 960.0;
  const sqXSpan = 274.0 / 960.0;

  if (mode === "phase-optics") {
    if (normX > p1X0 + sqXSpan + 0.02) {
      return;
    }
    const localX = Math.max(0.0, Math.min(1.0, (normX - p1X0) / sqXSpan));
    const cx = Math.max(0.0, Math.min(OPTICS_SIZE - 1, localX * OPTICS_SIZE - 0.5));
    const cy = Math.max(0.0, Math.min(OPTICS_SIZE - 1, localY * OPTICS_SIZE - 0.5));
    for (let r = 0; r < OPTICS_SIZE; r += 1) {
      const dy = r - cy;
      for (let c = 0; c < OPTICS_SIZE; c += 1) {
        const distSq = (c - cx) * (c - cx) + dy * dy;
        if (distSq <= 64.0) {
          const idx = r * OPTICS_SIZE + c;
          state.phaseMask[idx] = wrapPhasePi(
            (state.phaseMask[idx] ?? 0) + 1.45 * Math.exp(-distSq / 40.0),
          );
        }
      }
    }
    evaluateFraunhoferField(state, false);
  } else {
    let localX: number;
    if (normX <= p1X0 + sqXSpan + 0.02) {
      localX = Math.max(0.0, Math.min(1.0, (normX - p1X0) / sqXSpan));
    } else if (normX >= p3X0 - 0.02) {
      localX = Math.max(0.0, Math.min(1.0, (normX - p3X0) / sqXSpan));
    } else {
      return;
    }
    const cx = Math.max(0.0, Math.min(PHANTOM_SIZE - 1, localX * PHANTOM_SIZE - 0.5));
    const cy = Math.max(0.0, Math.min(PHANTOM_SIZE - 1, localY * PHANTOM_SIZE - 0.5));
    for (let r = 0; r < PHANTOM_SIZE; r += 1) {
      const dy = r - cy;
      for (let c = 0; c < PHANTOM_SIZE; c += 1) {
        const distSq = (c - cx) * (c - cx) + dy * dy;
        if (distSq <= 25.0) {
          const idx = r * PHANTOM_SIZE + c;
          state.xRecon[idx] = Math.min(
            1.55,
            (state.xRecon[idx] ?? 0) + 0.25 * Math.exp(-distSq / 8.0),
          );
        }
      }
    }
    updateTomographyTelemetry(state, false);
  }
}
