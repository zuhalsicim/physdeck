// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { DeterministicRng } from "../math/prng.ts";
import { popcount32 } from "../math/scalar.ts";
import {
  flipBitInWords,
  measureCircularBitSpan,
  packCellsToWords,
  unpackWordsToCells,
} from "../math/vector.ts";
import { numParam, strParam, type DeckParams } from "../types.ts";
import {
  HPP_BIT_E,
  HPP_BIT_N,
  HPP_BIT_S,
  HPP_BIT_W,
  HPP_CELLS,
  HPP_HEIGHT,
  HPP_MACRO_COUNT,
  HPP_MACRO_SIZE,
  HPP_WIDTH,
  POPCOUNT_4BIT,
  RULE30_CELLS,
  RULE30_HISTORY_ROWS,
  RULE30_WORDS,
  computeHppBitHammingDistance,
  computeHppMismatchedCells,
  computeHppSpatialEntropy,
  countHppParticles,
  hppCollideCell,
  hppReverseVelocityMask,
  singleCellRule30Step,
  stepHppForward,
  stepHppReverse,
  stepRule30BitParallel,
} from "./automataKernels.ts";

export {
  HPP_BIT_E,
  HPP_BIT_N,
  HPP_BIT_S,
  HPP_BIT_W,
  HPP_CELLS,
  HPP_HEIGHT,
  HPP_MACRO_SIZE,
  HPP_WIDTH,
  POPCOUNT_4BIT,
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
};

export type AutomataEngineMode = "hpp-gas" | "rule30";
export type Rule30InitMode = "single-seed" | "prng-tape";

export interface AutomataGasState {
  readonly seed: number;
  activeDropletRadius: number;
  activeRule30Init: Rule30InitMode;
  readonly hppGrid: Uint8Array;
  readonly hppScratch: Uint8Array;
  readonly initialHppGrid: Uint8Array;
  readonly hppMacroCounts: Uint16Array;
  hppTimeReversed: boolean;
  hppStopAtOriginArmed: boolean;
  pausedAtOrigin: boolean;
  hppSignedStep: number;
  hppInitialParticles: number;
  hppTotalParticles: number;
  hppInitialEntropy: number;
  hppEntropy: number;
  readonly hppEntropyHistory: number[];
  readonly rule30Primary: Uint32Array;
  readonly rule30Replica: Uint32Array;
  readonly rule30ScratchA: Uint32Array;
  readonly rule30ScratchB: Uint32Array;
  readonly rule30HistoryPrimary: Uint32Array;
  readonly rule30HistoryXor: Uint32Array;
  rule30RowCount: number;
  rule30WriteHead: number;
  rule30StepsSincePerturb: number;
  rule30PerturbSite: number;
  rule30BitDensity: number;
  rule30DamageHamming: number;
  rule30DamageSpan: number;
}

export function parseAutomataEngineMode(raw: string): AutomataEngineMode {
  return raw === "rule30" ? "rule30" : "hpp-gas";
}

export function parseRule30InitMode(raw: string): Rule30InitMode {
  return raw === "prng-tape" ? "prng-tape" : "single-seed";
}

function pushRule30HistoryRow(state: AutomataGasState): void {
  const rowBase = state.rule30WriteHead * RULE30_WORDS;
  let ones = 0;
  for (let w = 0; w < RULE30_WORDS; w += 1) {
    const p = (state.rule30Primary[w] ?? 0) >>> 0;
    const r = (state.rule30Replica[w] ?? 0) >>> 0;
    state.rule30HistoryPrimary[rowBase + w] = p;
    state.rule30HistoryXor[rowBase + w] = (p ^ r) >>> 0;
    ones += popcount32(p);
  }
  state.rule30WriteHead = (state.rule30WriteHead + 1) % RULE30_HISTORY_ROWS;
  if (state.rule30RowCount < RULE30_HISTORY_ROWS) {
    state.rule30RowCount += 1;
  }

  state.rule30BitDensity = ones / RULE30_CELLS;
  const dmg = measureCircularBitSpan(state.rule30Primary, state.rule30Replica);
  state.rule30DamageHamming = dmg.hamming;
  state.rule30DamageSpan = dmg.span;
}

function seedHppDroplet(state: AutomataGasState, radius: number): void {
  state.hppGrid.fill(0);
  const rng = new DeterministicRng(state.seed ^ 0x517cc1b7);
  const cx = Math.floor(HPP_WIDTH / 2);
  const cy = Math.floor(HPP_HEIGHT / 2);
  const rx = Math.max(4, Math.min(28, Math.round(radius)));
  const ry = Math.max(4, Math.min(24, Math.round(radius * 0.85)));

  for (let y = cy - ry; y <= cy + ry; y += 1) {
    if (y < 0 || y >= HPP_HEIGHT) {
      continue;
    }
    for (let x = cx - rx; x <= cx + rx; x += 1) {
      if (x < 0 || x >= HPP_WIDTH) {
        continue;
      }
      let mask = 0;
      if (rng.nextFloat() < 0.72) {
        mask |= HPP_BIT_N;
      }
      if (rng.nextFloat() < 0.72) {
        mask |= HPP_BIT_S;
      }
      if (rng.nextFloat() < 0.68) {
        mask |= HPP_BIT_E;
      }
      if (rng.nextFloat() < 0.68) {
        mask |= HPP_BIT_W;
      }
      state.hppGrid[y * HPP_WIDTH + x] = mask;
    }
  }

  state.initialHppGrid.set(state.hppGrid);
  state.hppTimeReversed = false;
  state.hppStopAtOriginArmed = false;
  state.pausedAtOrigin = false;
  state.hppSignedStep = 0;
  state.hppInitialParticles = countHppParticles(state.hppGrid);
  state.hppTotalParticles = state.hppInitialParticles;
  state.hppInitialEntropy = computeHppSpatialEntropy(state.hppGrid, state.hppMacroCounts);
  state.hppEntropy = state.hppInitialEntropy;
  state.hppEntropyHistory.length = 0;
  state.hppEntropyHistory.push(state.hppInitialEntropy);
}

function seedRule30Tape(state: AutomataGasState, initMode: Rule30InitMode): void {
  state.rule30Primary.fill(0);
  const centerBit = Math.floor(RULE30_CELLS / 2);

  if (initMode === "single-seed") {
    flipBitInWords(state.rule30Primary, centerBit);
    state.rule30Replica.set(state.rule30Primary);
    state.rule30PerturbSite = centerBit + 2;
    flipBitInWords(state.rule30Replica, state.rule30PerturbSite);
  } else {
    const rng = new DeterministicRng(state.seed ^ 0xa5a55a5a);
    for (let w = 0; w < RULE30_WORDS; w += 1) {
      state.rule30Primary[w] = rng.nextUint32();
    }
    state.rule30Replica.set(state.rule30Primary);
    state.rule30PerturbSite = centerBit;
    flipBitInWords(state.rule30Replica, state.rule30PerturbSite);
  }

  state.rule30HistoryPrimary.fill(0);
  state.rule30HistoryXor.fill(0);
  state.rule30RowCount = 0;
  state.rule30WriteHead = 0;
  state.rule30StepsSincePerturb = 0;
  pushRule30HistoryRow(state);
}

export function syncAutomataInitParams(state: AutomataGasState, params: DeckParams): void {
  const targetRadius = numParam(params, "dropletRadius", 12);
  if (targetRadius !== state.activeDropletRadius) {
    state.activeDropletRadius = targetRadius;
    seedHppDroplet(state, targetRadius);
  }
  const targetInit = parseRule30InitMode(strParam(params, "rule30InitMode", "single-seed"));
  if (targetInit !== state.activeRule30Init) {
    state.activeRule30Init = targetInit;
    seedRule30Tape(state, targetInit);
  }
}

export function createAutomataGasState(seed: number, params: DeckParams): AutomataGasState {
  const dropletRadius = numParam(params, "dropletRadius", 12);
  const rule30Init = parseRule30InitMode(strParam(params, "rule30InitMode", "single-seed"));

  const state: AutomataGasState = {
    seed,
    activeDropletRadius: dropletRadius,
    activeRule30Init: rule30Init,
    hppGrid: new Uint8Array(HPP_CELLS),
    hppScratch: new Uint8Array(HPP_CELLS),
    initialHppGrid: new Uint8Array(HPP_CELLS),
    hppMacroCounts: new Uint16Array(HPP_MACRO_COUNT),
    hppTimeReversed: false,
    hppStopAtOriginArmed: false,
    pausedAtOrigin: false,
    hppSignedStep: 0,
    hppInitialParticles: 0,
    hppTotalParticles: 0,
    hppInitialEntropy: 0,
    hppEntropy: 0,
    hppEntropyHistory: [],
    rule30Primary: new Uint32Array(RULE30_WORDS),
    rule30Replica: new Uint32Array(RULE30_WORDS),
    rule30ScratchA: new Uint32Array(RULE30_WORDS),
    rule30ScratchB: new Uint32Array(RULE30_WORDS),
    rule30HistoryPrimary: new Uint32Array(RULE30_HISTORY_ROWS * RULE30_WORDS),
    rule30HistoryXor: new Uint32Array(RULE30_HISTORY_ROWS * RULE30_WORDS),
    rule30RowCount: 0,
    rule30WriteHead: 0,
    rule30StepsSincePerturb: 0,
    rule30PerturbSite: Math.floor(RULE30_CELLS / 2),
    rule30BitDensity: 0,
    rule30DamageHamming: 0,
    rule30DamageSpan: 0,
  };

  seedHppDroplet(state, dropletRadius);
  seedRule30Tape(state, rule30Init);
  return state;
}

export function stepAutomataGas(state: AutomataGasState, params: DeckParams, substeps = 1): void {
  syncAutomataInitParams(state, params);
  const mode = parseAutomataEngineMode(strParam(params, "engineMode", "hpp-gas"));
  const loops = Math.max(1, Math.floor(substeps));

  if (mode === "hpp-gas") {
    for (let s = 0; s < loops; s += 1) {
      if (state.pausedAtOrigin) {
        break;
      }
      if (state.hppTimeReversed) {
        stepHppReverse(state.hppGrid, state.hppScratch);
        state.hppSignedStep -= 1;
      } else {
        stepHppForward(state.hppGrid, state.hppScratch);
        state.hppSignedStep += 1;
      }
      state.hppTotalParticles = countHppParticles(state.hppGrid);
      state.hppEntropy = computeHppSpatialEntropy(state.hppGrid, state.hppMacroCounts);
      state.hppEntropyHistory.push(state.hppEntropy);
      if (state.hppEntropyHistory.length > 200) {
        state.hppEntropyHistory.shift();
      }
      if (state.hppStopAtOriginArmed && state.hppSignedStep === 0) {
        state.pausedAtOrigin = true;
        state.hppStopAtOriginArmed = false;
        break;
      }
    }
    return;
  }

  for (let s = 0; s < loops; s += 1) {
    stepRule30BitParallel(state.rule30Primary, state.rule30ScratchA);
    state.rule30Primary.set(state.rule30ScratchA);
    stepRule30BitParallel(state.rule30Replica, state.rule30ScratchB);
    state.rule30Replica.set(state.rule30ScratchB);
    state.rule30StepsSincePerturb += 1;
    pushRule30HistoryRow(state);
  }
}

export function isAutomataAutoPaused(state: AutomataGasState): boolean {
  return state.pausedAtOrigin;
}

export function clearAutomataAutoPause(state: AutomataGasState): void {
  if (state.pausedAtOrigin) {
    state.pausedAtOrigin = false;
    state.hppStopAtOriginArmed = false;
    if (state.hppSignedStep === 0 && state.hppTimeReversed) {
      state.hppTimeReversed = false;
    }
  }
}

export function applyAutomataGasAction(
  state: AutomataGasState,
  actionId: string,
  params: DeckParams,
): void {
  const mode = parseAutomataEngineMode(strParam(params, "engineMode", "hpp-gas"));
  if (actionId === "reverse-time") {
    if (mode !== "hpp-gas") {
      params.engineMode = "hpp-gas";
    }
    if (state.pausedAtOrigin || state.hppSignedStep === 0) {
      state.pausedAtOrigin = false;
      state.hppStopAtOriginArmed = false;
      state.hppTimeReversed = false;
      return;
    }
    state.hppTimeReversed = !state.hppTimeReversed;
    state.hppStopAtOriginArmed =
      (state.hppTimeReversed && state.hppSignedStep > 0) ||
      (!state.hppTimeReversed && state.hppSignedStep < 0);
    return;
  }

  if (actionId === "inject-droplet") {
    const radius = numParam(params, "dropletRadius", 12);
    state.activeDropletRadius = radius;
    seedHppDroplet(state, radius);
    seedRule30Tape(state, parseRule30InitMode(strParam(params, "rule30InitMode", "single-seed")));
    return;
  }

  if (actionId === "perturb-bit") {
    if (mode === "hpp-gas") {
      const midOffset = Math.floor(HPP_HEIGHT / 2) * HPP_WIDTH + Math.floor(HPP_WIDTH / 2);
      for (let offset = 0; offset < HPP_CELLS; offset += 1) {
        const idx = (midOffset + offset) % HPP_CELLS;
        const m = state.hppGrid[idx] ?? 0;
        if ((m & HPP_BIT_N) !== 0 && (m & HPP_BIT_E) === 0) {
          state.hppGrid[idx] = (m ^ HPP_BIT_N) | HPP_BIT_E;
          break;
        }
        if ((m & HPP_BIT_E) !== 0 && (m & HPP_BIT_N) === 0) {
          state.hppGrid[idx] = (m ^ HPP_BIT_E) | HPP_BIT_N;
          break;
        }
      }
      state.pausedAtOrigin = false;
      state.hppTotalParticles = countHppParticles(state.hppGrid);
      state.hppEntropy = computeHppSpatialEntropy(state.hppGrid, state.hppMacroCounts);
    } else {
      state.rule30Replica.set(state.rule30Primary);
      state.rule30PerturbSite = (state.rule30PerturbSite + 13) % RULE30_CELLS;
      flipBitInWords(state.rule30Replica, state.rule30PerturbSite);
      state.rule30StepsSincePerturb = 0;
      const dmg = measureCircularBitSpan(state.rule30Primary, state.rule30Replica);
      state.rule30DamageHamming = dmg.hamming;
      state.rule30DamageSpan = dmg.span;
    }
  }
}

export function perturbAutomataAtNormalized(
  state: AutomataGasState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  if (!isPressed) {
    return;
  }
  const clampedX = Math.min(0.999999, Math.max(0.0, normX));
  const clampedY = Math.min(0.999999, Math.max(0.0, normY));
  const mode = parseAutomataEngineMode(strParam(params, "engineMode", "hpp-gas"));

  if (mode === "hpp-gas") {
    state.pausedAtOrigin = false;
    const gx = Math.floor(clampedX * HPP_WIDTH);
    const gy = Math.floor(clampedY * HPP_HEIGHT);
    state.hppGrid[gy * HPP_WIDTH + gx] = 0b1111;
    state.hppTotalParticles = countHppParticles(state.hppGrid);
    state.hppInitialParticles = state.hppTotalParticles;
    state.hppEntropy = computeHppSpatialEntropy(state.hppGrid, state.hppMacroCounts);
    if (state.hppSignedStep === 0) {
      state.initialHppGrid.set(state.hppGrid);
      state.hppInitialEntropy = state.hppEntropy;
      if (state.hppEntropyHistory.length <= 1) {
        state.hppEntropyHistory[0] = state.hppInitialEntropy;
      }
    }
    return;
  }

  const bitIdx = Math.floor(clampedX * RULE30_CELLS);
  state.rule30Replica.set(state.rule30Primary);
  state.rule30PerturbSite = bitIdx;
  flipBitInWords(state.rule30Replica, bitIdx);
  state.rule30StepsSincePerturb = 0;
  const dmg = measureCircularBitSpan(state.rule30Primary, state.rule30Replica);
  state.rule30DamageHamming = dmg.hamming;
  state.rule30DamageSpan = dmg.span;
}
