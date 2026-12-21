// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { renderJbeamFfbCanvas } from "../render/jbeamVramRender.ts";
import { JBEAM_FFB_WGSL } from "../shaders/systemsKernels.ts";
import {
  JBEAM_VERLET_LIMIT,
  JBEAM_WARN_LIMIT,
  applyJbeamFfbAction,
  computeJbeamStability,
  createJbeamFfbState,
  defaultJbeamFfbParams,
  setJbeamPointerTarget,
  stepJbeamFfb,
  type BeamRole,
  type JbeamBeam,
  type JbeamFfbState,
  type JbeamNode,
  type JbeamStabilityReport,
} from "../solvers/jbeamFfbSolver.ts";
import type {
  DeckAction,
  DeckControl,
  DeckMetric,
  DeckParams,
  DeckPreset,
  MetricStatus,
  SimulationDeck,
} from "../types.ts";

export {
  computeJbeamStability,
  type BeamRole,
  type JbeamBeam,
  type JbeamFfbState,
  type JbeamNode,
  type JbeamStabilityReport,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "slider",
    key: "spokeSpring",
    label: "Hub Spoke Stiffness",
    min: 80000,
    max: 450000,
    step: 5000,
    unit: "N/m",
  },
  {
    kind: "slider",
    key: "hubMassKg",
    label: "Wheel Hub Node Mass",
    min: 1.5,
    max: 12.0,
    step: 0.1,
    unit: "kg",
  },
  {
    kind: "slider",
    key: "beamDamp",
    label: "Suspension Beam Damping",
    min: 50,
    max: 1800,
    step: 10,
    unit: "N*s/m",
  },
  {
    kind: "slider",
    key: "kerbFreqHz",
    label: "Sawtooth Kerb Frequency",
    min: 2,
    max: 55,
    step: 1,
    unit: "Hz",
  },
  {
    kind: "slider",
    key: "ffbLimitNm",
    label: "Direct-Drive FFB Limit",
    min: 4,
    max: 15,
    step: 0.5,
    unit: "Nm",
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "hit-kerb", label: "Strike Sawtooth Kerb" },
  { id: "pluck-hub", label: "Pluck Wheel Hub Impulse" },
  { id: "calm-setup", label: "Restore Stable GT3 Setup" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "gt3-stable",
    label: "Stable GT3 Baseline",
    params: { spokeSpring: 140000, hubMassKg: 6.5, beamDamp: 320, kerbFreqHz: 12, ffbLimitNm: 9 },
  },
  {
    id: "gershgorin-breach",
    label: "Nodal Gershgorin Hub Breach",
    params: { spokeSpring: 420000, hubMassKg: 1.8, beamDamp: 110, kerbFreqHz: 14, ffbLimitNm: 9 },
  },
  {
    id: "kerb-rattle-48hz",
    label: "48 Hz Kerb Rattle & Clip",
    params: { spokeSpring: 180000, hubMassKg: 6.0, beamDamp: 190, kerbFreqHz: 48, ffbLimitNm: 6.5 },
  },
];

export const jbeamFfbDeck: SimulationDeck<JbeamFfbState> = {
  id: "jbeam-ffb",
  shortLabel: "3. 2000 Hz JBeam & FFB",
  title: "2000 Hz Soft-Body JBeam Suspension & FFB Oscilloscope",
  domain: "Real-Time Vehicle Physics",
  summary:
    "Steps a linearized 26-node double-wishbone suspension and 36-spoke wheel hub at 2000 Hz (dt = 0.5 ms), comparing single-beam natural frequencies against the nodal Gershgorin Verlet stability bound while plotting 500 Hz steering-rack torque clipping and >35 Hz rattle.",
  quickGuide: {
    howToPlay:
      "Drag the green wheel hub on the left to push the suspension, trigger a sawtooth kerb strike or hub impulse, or load the Nodal Gershgorin Hub Breach preset.",
    whatToWatch:
      "Every single spoke stays below the explicit Verlet limit (Pairwise < 2.0), yet 36 stiff spokes pulling on one light hub sum past the 2000 Hz stability bound (Nodal Gershgorin > 2.0). On the right, watch steering torque clip against the red rail and put energy above 35 Hz. The breach flag is computed from the live stiffnesses, but the instability cue is partly scripted: past the threshold the solver adds an alternating-sign acceleration scaled by the excess. The Gershgorin bound is conservative, so crossing it does not by itself mean the integrator diverges.",
  },
  unifiedRepos: ["beamng-jbeam-stability-verifier"],
  invariantFormula:
    "max_i(sqrt(2 * sum_j(k_ij) / m_i) * dt) < 2.0  (Verlet limit w*dt < 2 applied to a Gershgorin bound on w; at 2000 Hz, dt = 0.0005 s)",
  wgslComputeSource: JBEAM_FFB_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,
  defaultParams: defaultJbeamFfbParams,
  createState: createJbeamFfbState,
  step: stepJbeamFfb,
  applyAction: applyJbeamFfbAction,
  handlePointer: setJbeamPointerTarget,
  render: renderJbeamFfbCanvas,

  getMetrics(state: JbeamFfbState, params: DeckParams): readonly DeckMetric[] {
    const report = computeJbeamStability(state, params);
    const gershStatus: MetricStatus =
      report.nodalGershgorinMax >= JBEAM_VERLET_LIMIT
        ? "alarm"
        : report.nodalGershgorinMax >= JBEAM_WARN_LIMIT
          ? "warn"
          : "ok";
    const pairStatus: MetricStatus =
      report.pairwiseOmegaDtMax >= JBEAM_VERLET_LIMIT
        ? "alarm"
        : report.pairwiseOmegaDtMax >= JBEAM_WARN_LIMIT
          ? "warn"
          : "ok";
    const rattleStatus: MetricStatus =
      state.rattleEnergyRatio >= 0.32
        ? "alarm"
        : state.rattleEnergyRatio >= 0.18
          ? "warn"
          : "ok";
    const clipStatus: MetricStatus =
      state.ffbClipRatio >= 0.15 ? "alarm" : state.ffbClipRatio >= 0.03 ? "warn" : "ok";

    return [
      {
        label: "Nodal Gershgorin (omega_G*dt)",
        value: `${report.nodalGershgorinMax.toFixed(2)} / 2.00`,
        status: gershStatus,
      },
      {
        label: "Pairwise Max (omega_pair*dt)",
        value: `${report.pairwiseOmegaDtMax.toFixed(2)} / 2.00`,
        status: pairStatus,
      },
      {
        label: "FFB Rattle Energy (>35 Hz)",
        value: `${(state.rattleEnergyRatio * 100).toFixed(1)}%`,
        status: rattleStatus,
      },
      {
        label: "FFB Torque Peak & Clipping",
        value: `${state.ffbPeakNm.toFixed(1)} Nm (${(state.ffbClipRatio * 100).toFixed(0)}%)`,
        status: clipStatus,
      },
    ];
  },
};
