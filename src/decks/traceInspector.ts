// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { BuiltinTraceKey } from "../parsers/traceTypes.ts";
import { renderTraceInspectorCanvas } from "../render/traceInspectorRender.ts";
import { TRACE_INSPECTOR_WGSL } from "../shaders/systemsKernels.ts";
import {
  applyCoupledFrameAction,
  applyParsedTraceToInspectorState,
  computeCoupledInspectorMetrics,
  createCoupledFrameState,
  getInspectorActiveTrace,
  interactCoupledFrameAtNormalized,
  stepCoupledFrame,
  type CoupledFrameState,
  type TraceInspectorState,
} from "../solvers/coupledFrameSolver.ts";
import type {
  DeckAction,
  DeckControl,
  DeckParams,
  DeckPreset,
  SimulationDeck,
} from "../types.ts";

export {
  applyParsedTraceToInspectorState,
  getInspectorActiveTrace,
  type BuiltinTraceKey,
  type CoupledFrameState,
  type TraceInspectorState,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "toggle",
    key: "showRepaired",
    label: "Show Repaired Fallback",
  },
  {
    kind: "select",
    key: "traceSource",
    label: "Simulation or Trace Preset",
    options: [
      { value: "coupled-live", label: "Coupled 2000 Hz Frame + 16 MB VRAM" },
      { value: "pasteur-kink", label: "Pasteur Tesseract Adjoint Kink" },
      { value: "zeroth-wedge", label: "Zeroth Slow-Manifold Lyapunov Wedge" },
      { value: "beamng-hub", label: "BeamNG 36-Spoke Hub Instability" },
      { value: "traverse-aliasing", label: "Traverse 4 KB Page Aliasing" },
    ],
  },
  {
    kind: "slider",
    key: "spokeSpring",
    label: "Frame Spoke Stiffness",
    min: 100000,
    max: 460000,
    step: 5000,
    unit: "N/m",
  },
  {
    kind: "slider",
    key: "hubMassKg",
    label: "Wheel Hub Node Mass",
    min: 1.4,
    max: 10.0,
    step: 0.1,
    unit: "kg",
  },
  {
    kind: "slider",
    key: "vramBurstKb",
    label: "VRAM Stream Envelope",
    min: 8,
    max: 192,
    step: 8,
    unit: "KB",
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "inject-coupled-breach", label: "Inject Hub + 4 KB Aliasing Spike" },
  { id: "return-coupled-live", label: "Run Coupled Frame + VRAM Sim" },
  { id: "rewind-trace", label: "Rewind Trace Playhead" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "pasteur-tesseract-kink",
    label: "Pasteur Tesseract Adjoint Kink",
    params: { showRepaired: true, traceSource: "pasteur-kink", spokeSpring: 155000, hubMassKg: 5.4, vramBurstKb: 48 },
  },
  {
    id: "zeroth-lyapunov-wedge",
    label: "Zeroth Slow-Manifold Lyapunov Wedge",
    params: { showRepaired: true, traceSource: "zeroth-wedge", spokeSpring: 155000, hubMassKg: 5.4, vramBurstKb: 48 },
  },
  {
    id: "beamng-36-spoke-hub",
    label: "BeamNG 36-Spoke Hub Instability",
    params: { showRepaired: true, traceSource: "beamng-hub", spokeSpring: 420000, hubMassKg: 1.8, vramBurstKb: 64 },
  },
  {
    id: "traverse-4kb-aliasing",
    label: "Traverse 4 KB Page Aliasing",
    params: { showRepaired: true, traceSource: "traverse-aliasing", spokeSpring: 155000, hubMassKg: 5.4, vramBurstKb: 48 },
  },
];

export const traceInspectorDeck: SimulationDeck<TraceInspectorState> = {
  id: "trace-inspector",
  shortLabel: "7. Coupled Frame & Trace",
  title: "Coupled 2000 Hz Frame, VRAM Budget & Trace Inspector",
  domain: "Coupled Physics-VRAM & Cross-Suite Replay",
  summary:
    "Couples a 2000 Hz soft-body wheel-hub frame to a 16 MB Vulkan bufferImageGranularity page arena while replaying cross-suite physdeck.trace.v1 reports, raw BeamNG .jbeam meshes, and GPU sub-allocator traces side-by-side against their repaired fallbacks.",
  quickGuide: {
    howToPlay:
      "Drag the wheel hub on the left, click any of the four cross-suite presets, or use Load Trace JSON and window drag-and-drop to inspect a physdeck.trace.v1, .jbeam, or GPU sub-allocator file.",
    whatToWatch:
      "Toggle Show Repaired Fallback to compare candidate breaches (Gershgorin r_i > 2.0, 4 KB linear/optimal page collisions, Spitzer-Harm VJP kinks, or slow-manifold Lyapunov drift) against repaired execution. The breach flags are computed from the live stiffnesses, but the instability cue is partly scripted: above r_i = 2.0 the solver adds an alternating-sign acceleration to the candidate frame.",
  },
  unifiedRepos: [
    "invaria",
    "vericore",
    "beamng-jbeam-stability-verifier",
    "gpu-suballoc-lean4",
  ],
  invariantFormula:
    "r_i = dt^2 * sum_j(2 * k_ij / m_i) <= 2.0 (audit bound; r_i = (w*dt)^2, so it is stricter than the Verlet limit w*dt < 2, i.e. r_i < 4)  AND  (diff_kind(a, b) => page_G(a) < page_G(b))",
  wgslComputeSource: TRACE_INSPECTOR_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      showRepaired: true,
      traceSource: "coupled-live",
      spokeSpring: 155000,
      hubMassKg: 5.4,
      vramBurstKb: 48,
    };
  },

  createState: createCoupledFrameState,
  step: stepCoupledFrame,
  applyAction: applyCoupledFrameAction,
  handlePointer: interactCoupledFrameAtNormalized,
  render: renderTraceInspectorCanvas,
  getMetrics: computeCoupledInspectorMetrics,
};
