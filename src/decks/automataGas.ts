// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { renderAutomataGasCanvas } from "../render/fluidAutomataRender.ts";
import { AUTOMATA_GAS_WGSL } from "../shaders/continuumKernels.ts";
import {
  HPP_BIT_E,
  HPP_BIT_N,
  HPP_BIT_S,
  HPP_BIT_W,
  HPP_CELLS,
  HPP_HEIGHT,
  HPP_WIDTH,
  RULE30_CELLS,
  RULE30_HISTORY_ROWS,
  RULE30_WORDS,
  applyAutomataGasAction,
  clearAutomataAutoPause,
  computeHppBitHammingDistance,
  computeHppMismatchedCells,
  computeHppSpatialEntropy,
  countHppParticles,
  createAutomataGasState,
  hppCollideCell,
  hppReverseVelocityMask,
  isAutomataAutoPaused,
  packCellsToWords,
  parseAutomataEngineMode,
  perturbAutomataAtNormalized,
  popcount32,
  singleCellRule30Step,
  stepAutomataGas,
  stepHppForward,
  stepHppReverse,
  stepRule30BitParallel,
  unpackWordsToCells,
  type AutomataEngineMode,
  type AutomataGasState,
  type Rule30InitMode,
} from "../solvers/automataGasSolver.ts";
import {
  strParam,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type SimulationDeck,
} from "../types.ts";

export {
  HPP_BIT_E,
  HPP_BIT_N,
  HPP_BIT_S,
  HPP_BIT_W,
  HPP_CELLS,
  HPP_HEIGHT,
  HPP_WIDTH,
  RULE30_CELLS,
  RULE30_HISTORY_ROWS,
  RULE30_WORDS,
  computeHppBitHammingDistance,
  computeHppMismatchedCells,
  computeHppSpatialEntropy,
  countHppParticles,
  hppCollideCell,
  hppReverseVelocityMask,
  packCellsToWords,
  popcount32,
  singleCellRule30Step,
  stepHppForward,
  stepHppReverse,
  stepRule30BitParallel,
  unpackWordsToCells,
  type AutomataEngineMode,
  type AutomataGasState,
  type Rule30InitMode,
};

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "select",
    key: "engineMode",
    label: "Discrete Dynamical Engine",
    options: [
      { value: "hpp-gas", label: "Time-Reversible HPP Lattice Gas (128x72)" },
      { value: "rule30", label: "Bit-Parallel Rule 30 Worldlines (320-bit)" },
    ],
  },
  {
    kind: "slider",
    key: "dropletRadius",
    label: "Initial Droplet Half-Width",
    min: 6,
    max: 24,
    step: 2,
    unit: "cells",
  },
  {
    kind: "select",
    key: "rule30InitMode",
    label: "Rule 30 Initial Tape",
    options: [
      { value: "single-seed", label: "Single Impulse Seed (Classic Cone)" },
      { value: "prng-tape", label: "Deterministic PRNG Dense Tape" },
    ],
  },
  {
    kind: "toggle",
    key: "showOverlay",
    label: "Show Entropy & Lyapunov HUD",
  },
];

export const automataGasDeck: SimulationDeck<AutomataGasState> = {
  id: "automata-gas",
  shortLabel: "2. Automata & Reversible Gas",
  title: "Time-Reversible HPP Lattice Gas & Bit-Parallel Rule 30",
  domain: "Discrete Dynamical Systems",
  summary:
    "Pairs a 4-bit time-reversible HPP lattice gas that unwinds back to its exact initial state with a 32-bit word-packed Rule 30 cellular automaton tracking how a single flipped bit spreads over time.",
  quickGuide: {
    howToPlay:
      "Let the central gas square expand for a few dozen steps, then click Reverse Time (Unwind Entropy) to watch every particle retrace its path and stop at t = 0. Click the canvas or switch to Rule 30 to flip a single bit.",
    whatToWatch:
      "In HPP lattice gas mode, gold cells mark head-on collisions; reversing back to t = 0 restores the starting square with zero bit errors unless you perturb a bit mid-flight. In Rule 30 mode, amber and rose cells mark the difference cone from one flipped bit.",
  },
  unifiedRepos: ["Scientia-finita", "Scientia-finita/automata"],
  invariantFormula:
    "HPP: (C o S^-1)^n ((S o C)^n (s_0)) = s_0,  N(t) = N(0);  Rule 30: w' = L xor (C or R)",
  wgslComputeSource: AUTOMATA_GAS_WGSL,
  controls: CONTROLS,
  actions: [
    { id: "reverse-time", label: "Reverse Time (Unwind Entropy)" },
    { id: "inject-droplet", label: "Reset Central Square" },
    { id: "perturb-bit", label: "Inject 1-Bit Perturbation" },
  ],
  presets: [
    {
      id: "hpp-expansion",
      label: "HPP Reversible Droplet Expansion",
      params: {
        engineMode: "hpp-gas",
        dropletRadius: 12,
        rule30InitMode: "single-seed",
        showOverlay: true,
      },
    },
    {
      id: "rule30-cone",
      label: "Rule 30 Chaotic Light Cone",
      params: {
        engineMode: "rule30",
        dropletRadius: 12,
        rule30InitMode: "single-seed",
        showOverlay: true,
      },
    },
    {
      id: "rule30-damage",
      label: "Rule 30 Lyapunov Damage Spread",
      params: {
        engineMode: "rule30",
        dropletRadius: 14,
        rule30InitMode: "prng-tape",
        showOverlay: true,
      },
    },
  ],

  defaultParams(): DeckParams {
    return {
      engineMode: "hpp-gas",
      dropletRadius: 12,
      rule30InitMode: "single-seed",
      showOverlay: true,
    };
  },

  createState: createAutomataGasState,
  step: stepAutomataGas,
  isAutoPaused: isAutomataAutoPaused,
  clearAutoPause: clearAutomataAutoPause,
  applyAction: applyAutomataGasAction,
  handlePointer: perturbAutomataAtNormalized,
  render: renderAutomataGasCanvas,

  getMetrics(state: AutomataGasState, params: DeckParams): readonly DeckMetric[] {
    const mode = parseAutomataEngineMode(strParam(params, "engineMode", "hpp-gas"));

    if (mode === "hpp-gas") {
      const mismatchCells = computeHppMismatchedCells(state.hppGrid, state.initialHppGrid);
      const hammingBits = computeHppBitHammingDistance(state.hppGrid, state.initialHppGrid);
      const conserved = state.hppTotalParticles === state.hppInitialParticles;

      return [
        {
          label: "Time Arrow & Coordinate",
          value: state.pausedAtOrigin
            ? "HOLD AT ORIGIN | t = 0"
            : `${state.hppTimeReversed ? "REVERSED (-t)" : "FORWARD (+t)"} | t = ${state.hppSignedStep}`,
          status: state.pausedAtOrigin ? "ok" : state.hppTimeReversed ? "warn" : "ok",
        },
        {
          label: "Particle Conservation",
          value: `${state.hppTotalParticles} / ${state.hppInitialParticles}`,
          status: conserved ? "ok" : "alarm",
        },
        {
          label: "Spatial Entropy S(t)",
          value: `${state.hppEntropy.toFixed(3)} bits (S0 ${state.hppInitialEntropy.toFixed(3)})`,
          status: "ok",
        },
        {
          label: "Hamming Distance to t=0",
          value: `${hammingBits} bits (${mismatchCells} cells)`,
          status: state.hppSignedStep === 0 && hammingBits > 0 ? "warn" : "ok",
        },
        {
          label: "Lattice Torus Resolution",
          value: `${HPP_WIDTH}x${HPP_HEIGHT} (4-bit HPP)`,
          status: "ok",
        },
        {
          label: "Collision Involution",
          value: "0b0101 <-> 0b1010 (Exact)",
          status: "ok",
        },
      ];
    }

    const lyapunovRate =
      state.rule30StepsSincePerturb > 0
        ? state.rule30DamageSpan / state.rule30StepsSincePerturb
        : 0.0;

    return [
      {
        label: "Word-Packed Width",
        value: `${RULE30_CELLS} cells (${RULE30_WORDS} x u32)`,
        status: "ok",
      },
      {
        label: "Bit Density (Ones / N)",
        value: `${(state.rule30BitDensity * 100).toFixed(2)}%`,
        status: "ok",
      },
      {
        label: "Replica XOR Hamming",
        value: `${state.rule30DamageHamming} bits`,
        status: state.rule30DamageHamming > 0 ? "warn" : "ok",
      },
      {
        label: "Damage Light-Cone Span",
        value: `${state.rule30DamageSpan} / ${RULE30_CELLS} cells`,
        status: "ok",
      },
      {
        label: "Empirical Lyapunov Speed",
        value: `${lyapunovRate.toFixed(3)} cells/step`,
        status: "ok",
      },
      {
        label: "Boolean Kernel",
        value: "L xor (C or R) (32x SIMD)",
        status: "ok",
      },
    ];
  },
};
