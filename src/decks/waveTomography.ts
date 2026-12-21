// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { renderWaveTomographyCanvas } from "../render/opticsPrecisionRender.ts";
import { WAVE_TOMOGRAPHY_WGSL } from "../shaders/continuumKernels.ts";
import {
  MAX_ANGLES,
  MOROZOV_TAU,
  NUM_DETECTORS,
  OPTICS_SIZE,
  PHANTOM_SIZE,
  applyWaveTomographyAction,
  computeComplexEnergy,
  createWaveTomographyState,
  fft1dUnitaryInPlace,
  fft2dUnitaryInPlace,
  fftShift2dInPlace,
  morozovMetricStatus,
  paintWaveTomographyAtNormalized,
  parseWaveLabMode,
  stepWaveTomography,
  type TargetPatternId,
  type WaveLabMode,
  type WaveTomographyState,
} from "../solvers/waveTomographySolver.ts";
import {
  strParam,
  type DeckAction,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type DeckPreset,
  type MetricStatus,
  type SimulationDeck,
} from "../types.ts";

export {
  MAX_ANGLES,
  MOROZOV_TAU,
  NUM_DETECTORS,
  OPTICS_SIZE,
  PHANTOM_SIZE,
  computeComplexEnergy,
  fft1dUnitaryInPlace,
  fft2dUnitaryInPlace,
  fftShift2dInPlace,
  type TargetPatternId,
  type WaveLabMode,
  type WaveTomographyState,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "select",
    key: "labMode",
    label: "Inverse Problem Workbench",
    options: [
      { value: "tomography", label: "Sparse Radon Tomography (Morozov)" },
      { value: "phase-optics", label: "Wave-Optics Phase-Mask Shaper (2D FFT)" },
    ],
  },
  {
    kind: "slider",
    key: "numAngles",
    label: "Sparse Projection Angles",
    min: 4,
    max: 36,
    step: 1,
    unit: "views",
  },
  {
    kind: "slider",
    key: "noiseSigma",
    label: "Detector Noise (sigma)",
    min: 0.0,
    max: 0.2,
    step: 0.005,
  },
  {
    kind: "slider",
    key: "regLambda",
    label: "Regularization Weight (lambda)",
    min: 0.0,
    max: 0.25,
    step: 0.005,
  },
  {
    kind: "select",
    key: "targetPattern",
    label: "Target Focal Pattern (Optics)",
    options: [
      { value: "ring-trap", label: "Optical Vortex Ring Trap" },
      { value: "twin-foci", label: "Twin-Foci Optical Tweezers" },
      { value: "crosshair", label: "Diffractive Alignment Crosshair" },
    ],
  },
  {
    kind: "slider",
    key: "phaseMix",
    label: "Phase Update Gain (Optics)",
    min: 0.2,
    max: 1.0,
    step: 0.05,
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "restart-solver", label: "Restart Iterative Solver" },
  { id: "overfit-demo", label: "Trigger Noise Overfitting (Lambda=0)" },
  { id: "morozov-sweetspot", label: "Set Morozov Balanced Regularization" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "morozov-balanced",
    label: "Morozov Balanced CT (14 Views)",
    params: {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    },
  },
  {
    id: "noise-overfitting",
    label: "Unregularized Noise Overfitting",
    params: {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.12,
      regLambda: 0.0,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    },
  },
  {
    id: "fraunhofer-ring",
    label: "2D FFT Vortex Ring Trap",
    params: {
      labMode: "phase-optics",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.9,
    },
  },
  {
    id: "fraunhofer-tweezers",
    label: "Twin-Foci Optical Tweezers",
    params: {
      labMode: "phase-optics",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "twin-foci",
      phaseMix: 0.9,
    },
  },
];

export const waveTomographyDeck: SimulationDeck<WaveTomographyState> = {
  id: "wave-tomography",
  shortLabel: "5. Wave Optics & Tomography",
  title: "Sparse Radon Tomography & 2D FFT Phase-Mask Optics",
  domain: "Computational Imaging & Inverse Problems",
  summary:
    "Reconstructs a 48x48 phantom from noisy sparse-angle Radon projections relative to the Morozov noise floor, and shapes a 64x64 diffractive aperture phase mask through a unitary 2D Radix-2 FFT Fraunhofer propagator.",
  quickGuide: {
    howToPlay:
      "Click Trigger Noise Overfitting (Lambda=0) to watch an unregularized reconstruction fit detector noise, then click Set Morozov Balanced Regularization. Switch the workbench dropdown to Wave-Optics mode and drag Panel 1 to paint phase perturbations.",
    whatToWatch:
      "In tomography mode, once the blue residual curve drops below the dashed Morozov noise floor, further iterations fit detector noise and true phantom error climbs. In optics mode, phase updates reshape focal intensity while preserving unitary Parseval energy.",
  },
  unifiedRepos: ["differentiable-optics", "sparse-tomography-lab", "inverse-uq-bench"],
  invariantFormula:
    "Morozov Floor: ||R x - y||_2 >= tau * sqrt(m) * sigma (tau = 1.02) | Unitary 2D FFT Parseval: sum |u(x,y)|^2 == sum |U(kx,ky)|^2",
  wgslComputeSource: WAVE_TOMOGRAPHY_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    };
  },

  createState: createWaveTomographyState,
  step: stepWaveTomography,
  applyAction: applyWaveTomographyAction,
  handlePointer: paintWaveTomographyAtNormalized,
  render: renderWaveTomographyCanvas,

  getMetrics(state: WaveTomographyState, params: DeckParams): readonly DeckMetric[] {
    const mode = parseWaveLabMode(strParam(params, "labMode", "tomography"));
    if (mode === "tomography") {
      const mStatus = morozovMetricStatus(state);
      const overfitDrift = state.relativeL2Error - state.minRelativeL2Error;
      const errStatus: MetricStatus =
        mStatus === "alarm" || overfitDrift > 0.035
          ? "alarm"
          : state.relativeL2Error < 0.42
            ? "ok"
            : "warn";

      return [
        {
          label: "Data Residual ||R x - y||_2",
          value: state.residualNorm.toFixed(3),
          status: mStatus,
        },
        {
          label: "Morozov Discrepancy Floor",
          value: `${state.morozovFloor.toFixed(3)} (tau=${MOROZOV_TAU})`,
          status: mStatus,
        },
        {
          label: "True Phantom Rel L2 Error",
          value: `${(state.relativeL2Error * 100).toFixed(2)}%`,
          status: errStatus,
        },
        {
          label: "Phantom PSNR / Iteration",
          value: `${state.psnrDb.toFixed(1)} dB | k=${state.tomoIteration}`,
          status: errStatus,
        },
      ];
    }

    const parsevalDrift =
      Math.abs(state.focalEnergy - state.apertureEnergy) / Math.max(1e-12, state.apertureEnergy);
    const parsevalStatus: MetricStatus = parsevalDrift < 1e-10 ? "ok" : "alarm";
    const corrStatus: MetricStatus =
      state.focalCorrelation >= 0.78
        ? "ok"
        : state.focalCorrelation >= 0.45
          ? "warn"
          : "alarm";

    return [
      {
        label: "Target Focal Correlation",
        value: `${(state.focalCorrelation * 100).toFixed(2)}%`,
        status: corrStatus,
      },
      {
        label: "Parseval Energy Drift",
        value: parsevalDrift.toExponential(2),
        status: parsevalStatus,
      },
      {
        label: "Target ROI Diffraction Eff.",
        value: `${(state.targetEfficiency * 100).toFixed(1)}%`,
        status: state.targetEfficiency >= 0.55 ? "ok" : "warn",
      },
      {
        label: "GS Phase Step / Grid",
        value: `k=${state.opticsIteration} | ${OPTICS_SIZE}x${OPTICS_SIZE}`,
        status: "ok",
      },
    ];
  },
};
