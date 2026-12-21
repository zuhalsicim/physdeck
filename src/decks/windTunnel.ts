// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import { renderWindTunnelCanvas } from "../render/fluidAutomataRender.ts";
import { WIND_TUNNEL_WGSL } from "../shaders/continuumKernels.ts";
import {
  COARSE_HEIGHT,
  COARSE_WIDTH,
  FINE_HEIGHT,
  FINE_REF_DIAM,
  FINE_WIDTH,
  applyWindTunnelAction,
  createWindTunnelState,
  ensureWindTunnelShapeSynced,
  getRankedShapes,
  paintWindTunnelAtNormalized,
  shapeDisplayLabel,
  stepWindTunnel,
  type FieldMode,
  type LbmLattice,
  type ShapeBenchmarkPair,
  type ShapePreset,
  type WindTunnelState,
} from "../solvers/windTunnelSolver.ts";
import {
  numParam,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type SimulationDeck,
} from "../types.ts";

export {
  COARSE_HEIGHT,
  COARSE_WIDTH,
  FINE_HEIGHT,
  FINE_WIDTH,
  type FieldMode,
  type LbmLattice,
  type ShapeBenchmarkPair,
  type ShapePreset,
  type WindTunnelState,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "slider",
    key: "inflowSpeed",
    label: "Inflow Mach Speed (u0)",
    min: 0.04,
    max: 0.14,
    step: 0.005,
    unit: "lu/ts",
  },
  {
    kind: "slider",
    key: "viscosity",
    label: "Kinematic Viscosity (nu)",
    min: 0.015,
    max: 0.08,
    step: 0.005,
    unit: "lu^2/ts",
  },
  {
    kind: "select",
    key: "fieldMode",
    label: "Scalar Field Colormap",
    options: [
      { value: "vorticity", label: "Vorticity Curl (omega_z)" },
      { value: "speed", label: "Velocity Magnitude (|u|)" },
      { value: "pressure", label: "Pressure Coefficient (Cp)" },
    ],
  },
  {
    kind: "select",
    key: "shapePreset",
    label: "Candidate Obstacle Shape",
    options: [
      { value: "cylinder", label: "Schaefer-Turek Cylinder" },
      { value: "airfoil", label: "Streamlined NACA Airfoil" },
      { value: "bluff-wedge", label: "Bluff Wedge Prism" },
    ],
  },
  {
    kind: "toggle",
    key: "brushErase",
    label: "Pointer Erases Solid Cells",
  },
];

export const windTunnelDeck: SimulationDeck<WindTunnelState> = {
  id: "wind-tunnel",
  shortLabel: "1. Wind Tunnel (LBM)",
  title: "2D Lattice-Boltzmann Wind Tunnel",
  domain: "Computational Fluid Dynamics",
  summary:
    "Runs a regularized D2Q9 lattice-Boltzmann fluid solver on a 120x64 fine grid alongside a 60x32 staircase-discretized coarse grid, measuring how grid resolution changes momentum-exchange drag rankings across obstacle shapes.",
  quickGuide: {
    howToPlay:
      "Drag across the tunnel to paint solid walls (or toggle erase mode in the sidebar), switch between the cylinder, airfoil, and wedge shapes, or load the Karman Vortex Street preset.",
    whatToWatch:
      "Blue and amber eddies show opposite fluid vorticity. Compare Fine Drag Ordering against Coarse Staircase Ordering below: halving the grid resolution turns smooth curved boundaries into staircase steps that can shift which shape has lower drag.",
  },
  unifiedRepos: ["tunnel-taught"],
  invariantFormula:
    "f_i(x + c_i, t + 1) = f_i^eq + (1 - 1/tau) f_i^(1),  rho = sum_i f_i,  F = sum_{x_b, i} 2 c_i f_i",
  wgslComputeSource: WIND_TUNNEL_WGSL,
  controls: CONTROLS,
  actions: [
    { id: "clear-obstacles", label: "Clear Custom Walls" },
    { id: "reset-flow", label: "Re-Initialize Equilibrium" },
  ],
  presets: [
    {
      id: "karman-vortex",
      label: "Karman Vortex Street",
      params: {
        inflowSpeed: 0.105,
        viscosity: 0.015,
        fieldMode: "vorticity",
        shapePreset: "cylinder",
        brushErase: false,
      },
    },
    {
      id: "streamlined-airfoil",
      label: "Streamlined Airfoil",
      params: {
        inflowSpeed: 0.095,
        viscosity: 0.025,
        fieldMode: "speed",
        shapePreset: "airfoil",
        brushErase: false,
      },
    },
    {
      id: "creeping-flow",
      label: "High-Viscosity Creeping Flow",
      params: {
        inflowSpeed: 0.045,
        viscosity: 0.075,
        fieldMode: "pressure",
        shapePreset: "bluff-wedge",
        brushErase: false,
      },
    },
  ],

  defaultParams(): DeckParams {
    return {
      inflowSpeed: 0.09,
      viscosity: 0.03,
      fieldMode: "vorticity",
      shapePreset: "cylinder",
      brushErase: false,
    };
  },

  createState: createWindTunnelState,
  step: stepWindTunnel,
  applyAction: applyWindTunnelAction,
  handlePointer: paintWindTunnelAtNormalized,
  render: renderWindTunnelCanvas,

  getMetrics(state: WindTunnelState, params: DeckParams): readonly DeckMetric[] {
    ensureWindTunnelShapeSynced(state, params);
    const u0 = clamp(numParam(params, "inflowSpeed", 0.09), 0.03, 0.16);
    const nu = clamp(numParam(params, "viscosity", 0.03), 0.006, 0.12);
    const reynolds = (u0 * FINE_REF_DIAM) / nu;

    const fineCd = state.fine.dragCd;
    const fineCl = state.fine.liftCl;
    const coarseCd = state.coarse.dragCd;
    const staircaseShiftPct = ((coarseCd - fineCd) / Math.max(0.05, Math.abs(fineCd))) * 100.0;

    const fineOrder = getRankedShapes(state, "fine");
    const coarseOrder = getRankedShapes(state, "coarse");
    const fineOrderText = fineOrder.map((e) => shapeDisplayLabel(e.shape)).join(" < ");
    const coarseOrderText = coarseOrder.map((e) => shapeDisplayLabel(e.shape)).join(" < ");
    const rankFlipped = fineOrder.some((item, idx) => item.shape !== coarseOrder[idx]?.shape);

    const rhoHealthy =
      Number.isFinite(state.fine.minRho) &&
      Number.isFinite(state.fine.maxRho) &&
      state.fine.minRho > 0.5 &&
      state.fine.maxRho < 1.5;

    return [
      {
        label: "Reynolds Number (Re)",
        value: `${reynolds.toFixed(1)} (tau ${(3 * nu + 0.5).toFixed(3)})`,
        status: "ok",
      },
      {
        label: "Fine Grid Cd / Cl (120x64)",
        value: `Cd ${fineCd.toFixed(3)} | Cl ${fineCl.toFixed(3)}`,
        status: "ok",
      },
      {
        label: "Coarse Staircase Cd (60x32)",
        value: `Cd ${coarseCd.toFixed(3)} (${staircaseShiftPct >= 0 ? "+" : ""}${staircaseShiftPct.toFixed(1)}%)`,
        status: Math.abs(staircaseShiftPct) > 15 ? "warn" : "ok",
      },
      {
        label: "Fine Drag Ordering",
        value: fineOrderText,
        status: "ok",
      },
      {
        label: "Coarse Staircase Ordering",
        value: rankFlipped ? `${coarseOrderText} (Shifted)` : coarseOrderText,
        status: rankFlipped ? "warn" : "ok",
      },
      {
        label: "Density Bounds (rho)",
        value: `[${state.fine.minRho.toFixed(3)}, ${state.fine.maxRho.toFixed(3)}]`,
        status: rhoHealthy ? "ok" : "alarm",
      },
    ];
  },
};
