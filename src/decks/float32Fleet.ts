// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { renderFloat32FleetCanvas } from "../render/opticsPrecisionRender.ts";
import { FLOAT32_FLEET_WGSL } from "../shaders/continuumKernels.ts";
import {
  NUM_GPUS,
  STENCIL_COLS,
  STENCIL_ROWS,
  applyFloat32FleetAction,
  createFloat32FleetState,
  float32Ulp,
  injectFloat32ThermalPulse,
  parseSchedulerPolicy,
  stepFloat32Fleet,
  type Float32FleetState,
  type GpuJob,
  type GpuWidth,
  type LaneCellSnapshot,
  type SchedulerPolicy,
  type TimelineColumn,
} from "../solvers/float32FleetSolver.ts";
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
  NUM_GPUS,
  STENCIL_COLS,
  STENCIL_ROWS,
  float32Ulp,
  type Float32FleetState,
  type GpuJob,
  type GpuWidth,
  type LaneCellSnapshot,
  type SchedulerPolicy,
  type TimelineColumn,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "slider",
    key: "baseTempK",
    label: "Baseline Temperature (T0)",
    min: 250,
    max: 310,
    step: 0.05,
    unit: "K",
  },
  {
    kind: "slider",
    key: "forcingAmplitude",
    label: "Radiative Micro-Forcing (dT/step)",
    min: 1e-6,
    max: 8e-5,
    step: 1e-6,
    unit: "K",
  },
  {
    kind: "slider",
    key: "diffusionAlpha",
    label: "5-Point Diffusion Weight",
    min: 0.01,
    max: 0.2,
    step: 0.01,
  },
  {
    kind: "select",
    key: "schedulerPolicy",
    label: "8-GPU Cluster Scheduler Policy",
    options: [
      { value: "backfill", label: "EASY-Backfill (Reservation-Aware)" },
      { value: "fifo", label: "Strict FIFO (Head-of-Line Blocking)" },
    ],
  },
  {
    kind: "slider",
    key: "arrivalRate",
    label: "Multi-GPU Job Arrival Rate",
    min: 0.2,
    max: 0.9,
    step: 0.05,
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "inject-micro-forcing", label: "Set Stagnating 5e-6 K Forcing" },
  { id: "burst-8gpu-job", label: "Enqueue 8-GPU Barrier Job" },
  { id: "reset-comparison", label: "Reset Stencil & Queue" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "stagnation-288k",
    label: "288.15 K Float32 Stagnation (6e-6 K)",
    params: { baseTempK: 288.15, forcingAmplitude: 6e-6, diffusionAlpha: 0.08, schedulerPolicy: "backfill", arrivalRate: 0.55 },
  },
  {
    id: "above-half-ulp",
    label: "Above Half-ULP Forcing (4.5e-5 K)",
    params: { baseTempK: 288.15, forcingAmplitude: 4.5e-5, diffusionAlpha: 0.08, schedulerPolicy: "backfill", arrivalRate: 0.55 },
  },
  {
    id: "fifo-hol-drain",
    label: "Strict FIFO Head-of-Line Blocking",
    params: { baseTempK: 288.15, forcingAmplitude: 6e-6, diffusionAlpha: 0.08, schedulerPolicy: "fifo", arrivalRate: 0.65 },
  },
  {
    id: "easy-backfill-pack",
    label: "EASY-Backfill High-Load Packing",
    params: { baseTempK: 288.15, forcingAmplitude: 6e-6, diffusionAlpha: 0.08, schedulerPolicy: "backfill", arrivalRate: 0.65 },
  },
];

export const float32FleetDeck: SimulationDeck<Float32FleetState> = {
  id: "float32-fleet",
  shortLabel: "6. Float32 & GPU Fleet",
  title: "IEEE-754 Float32 Update Stagnation & 8-GPU Queue Backfill",
  domain: "Numerical Precision & Systems Scheduling",
  summary:
    "Runs a 2D radiative-diffusion stencil around 288.15 K in raw float32, shifted-origin float32 (T - T0), and float64 to show sub-half-ULP update loss, alongside an 8-GPU discrete-event scheduler comparing strict FIFO head-of-line blocking against EASY-Backfill.",
  quickGuide: {
    howToPlay:
      "Compare Panels A, B, and C under 5e-6 K heating increments, or drag across the top grids to add a warm pulse. In the bottom panel, click Enqueue 8-GPU Barrier Job and switch the scheduler policy between EASY-Backfill and Strict FIFO.",
    whatToWatch:
      "Near 288.15 K, adjacent float32 values sit 3.05e-5 K apart, so 5e-6 K updates round back to zero in Panel A (marked in red) while shifted float32 in Panel B tracks float64 closely. Below, green EASY-Backfill jobs fill idle GPUs without delaying the reserved 8-GPU barrier.",
  },
  unifiedRepos: [
    "mixed-precision-stencils",
    "float32-explorable",
    "gpu-fleet-scheduling",
    "when-tests-pass",
  ],
  invariantFormula:
    "ulp(288.15_f32) = 3.0518e-5 K (|dT| < 1.5259e-5 K => fl32(T + dT) == T) | EASY-Backfill: start(J) <= t_shadow || gpus(J) <= surplus(t_shadow)",
  wgslComputeSource: FLOAT32_FLEET_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      baseTempK: 288.15,
      forcingAmplitude: 6e-6,
      diffusionAlpha: 0.08,
      schedulerPolicy: "backfill",
      arrivalRate: 0.55,
    };
  },

  createState: createFloat32FleetState,
  step: stepFloat32Fleet,
  applyAction: applyFloat32FleetAction,
  handlePointer: injectFloat32ThermalPulse,
  render: renderFloat32FleetCanvas,

  getMetrics(state: Float32FleetState, params: DeckParams): readonly DeckMetric[] {
    const policy = parseSchedulerPolicy(strParam(params, "schedulerPolicy", "backfill"));
    const stagPct = state.stagnantCellFraction * 100.0;
    const stagStatus: MetricStatus = stagPct > 50.0 ? "alarm" : stagPct > 10.0 ? "warn" : "ok";
    const shiftStatus: MetricStatus = state.shiftedRelativeError < 1e-3 ? "ok" : "alarm";
    const utilPct = state.clusterUtilization * 100.0;
    const utilStatus: MetricStatus = utilPct >= 74.0 ? "ok" : utilPct >= 55.0 ? "warn" : "alarm";
    const waitStatus: MetricStatus =
      state.p95WaitTicks <= 16 ? "ok" : state.p95WaitTicks <= 30 ? "warn" : "alarm";

    return [
      {
        label: "Raw Float32 Stagnant Cells",
        value: `${stagPct.toFixed(1)}% (loss ${(state.rawRelativeEnergyLoss * 100).toFixed(0)}%)`,
        status: stagStatus,
      },
      {
        label: "Shifted Float32 Rel Error",
        value: `${state.shiftedRelativeError.toExponential(2)} vs f64`,
        status: shiftStatus,
      },
      {
        label: `8-GPU Util (${policy.toUpperCase()})`,
        value: `${utilPct.toFixed(1)}% (bf=${state.backfilledJobsCount})`,
        status: utilStatus,
      },
      {
        label: "Tail p95 Queue Wait",
        value: `${state.p95WaitTicks.toFixed(0)} ticks (q=${state.waitQueue.length})`,
        status: waitStatus,
      },
    ];
  },
};
