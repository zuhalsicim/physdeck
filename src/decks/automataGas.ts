import {
  boolParam,
  numParam,
  strParam,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type SimulationDeck,
} from "../core/types.ts";
import { DeterministicRng } from "../core/prng.ts";

export type AutomataEngineMode = "hpp-gas" | "rule30";
export type Rule30InitMode = "single-seed" | "prng-tape";

export const HPP_WIDTH = 128;
export const HPP_HEIGHT = 72;
export const HPP_CELLS = HPP_WIDTH * HPP_HEIGHT;

export const HPP_BIT_N = 1;
export const HPP_BIT_E = 2;
export const HPP_BIT_S = 4;
export const HPP_BIT_W = 8;

const HPP_MACRO_SIZE = 8;
const HPP_MACRO_COLS = HPP_WIDTH / HPP_MACRO_SIZE;
const HPP_MACRO_ROWS = HPP_HEIGHT / HPP_MACRO_SIZE;
const HPP_MACRO_COUNT = HPP_MACRO_COLS * HPP_MACRO_ROWS;

export const RULE30_WORDS = 10;
export const RULE30_CELLS = RULE30_WORDS * 32;
export const RULE30_HISTORY_ROWS = 180;

const POPCOUNT_4BIT: readonly number[] = [
  0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
];

export interface AutomataGasState {
  readonly seed: number;
  activeDropletRadius: number;
  activeRule30Init: Rule30InitMode;

  // Engine 1: Time-reversible 4-bit HPP lattice gas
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

  // Engine 2: Bit-parallel 32-bit word-packed Rule 30 cellular automaton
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

  // Rendering buffers
  readonly hppRgba: Uint8ClampedArray;
  readonly rule30Rgba: Uint8ClampedArray;
  hppCanvas: HTMLCanvasElement | null;
  hppCtx: CanvasRenderingContext2D | null;
  hppImageData: ImageData | null;
  rule30Canvas: HTMLCanvasElement | null;
  rule30Ctx: CanvasRenderingContext2D | null;
  rule30ImageData: ImageData | null;
}

const AUTOMATA_GAS_WGSL = `struct DiscreteParams {
  hpp_width: u32,
  hpp_height: u32,
  reverse_mode: u32,
  rule30_words: u32,
};

@group(0) @binding(0) var<uniform> params: DiscreteParams;
@group(0) @binding(1) var<storage, read> hpp_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> hpp_out: array<u32>;
@group(0) @binding(3) var<storage, read> r30_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> r30_out: array<u32>;

fn hpp_collide(mask: u32) -> u32 {
  if (mask == 5u) {
    return 10u;
  }
  if (mask == 10u) {
    return 5u;
  }
  return mask;
}

fn hpp_reverse_vel(mask: u32) -> u32 {
  return (((mask & 3u) << 2u) | ((mask & 12u) >> 2u)) & 15u;
}

fn hpp_cell(x: u32, y: u32) -> u32 {
  return y * params.hpp_width + x;
}

@compute @workgroup_size(8, 8, 1)
fn step_hpp_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.hpp_width || gid.y >= params.hpp_height) {
    return;
  }
  let w = params.hpp_width;
  let h = params.hpp_height;
  let x = gid.x;
  let y = gid.y;

  let yn = select(y - 1u, h - 1u, y == 0u);
  let ys = select(y + 1u, 0u, y + 1u == h);
  let xw = select(x - 1u, w - 1u, x == 0u);
  let xe = select(x + 1u, 0u, x + 1u == w);

  if (params.reverse_mode == 0u) {
    // Forward pull of post-collision bits: S(C(s))
    let from_s = hpp_collide(hpp_in[hpp_cell(x, ys)]) & 1u;
    let from_w = hpp_collide(hpp_in[hpp_cell(xw, y)]) & 2u;
    let from_n = hpp_collide(hpp_in[hpp_cell(x, yn)]) & 4u;
    let from_e = hpp_collide(hpp_in[hpp_cell(xe, y)]) & 8u;
    hpp_out[hpp_cell(x, y)] = from_s | from_w | from_n | from_e;
  } else {
    // Exact inverse step: C(R(S(R(s)))) = C(S^-1(s))
    let inv_n = hpp_in[hpp_cell(x, yn)] & 1u;
    let inv_e = hpp_in[hpp_cell(xe, y)] & 2u;
    let inv_s = hpp_in[hpp_cell(x, ys)] & 4u;
    let inv_w = hpp_in[hpp_cell(xw, y)] & 8u;
    hpp_out[hpp_cell(x, y)] = hpp_collide(inv_n | inv_e | inv_s | inv_w);
  }
}

@compute @workgroup_size(64, 1, 1)
fn step_rule30_words(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.rule30_words;
  if (gid.x >= n) {
    return;
  }
  let idx = gid.x;
  let prev_idx = select(idx - 1u, n - 1u, idx == 0u);
  let next_idx = select(idx + 1u, 0u, idx + 1u == n);

  let center = r30_in[idx];
  let prev = r30_in[prev_idx];
  let next = r30_in[next_idx];

  let left_bits = (center << 1u) | (prev >> 31u);
  let right_bits = (center >> 1u) | (next << 31u);
  r30_out[idx] = left_bits ^ (center | right_bits);
}
`;

export function popcount32(word: number): number {
  let v = word >>> 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

export function hppCollideCell(mask: number): number {
  if (mask === 5) {
    return 10;
  }
  if (mask === 10) {
    return 5;
  }
  return mask & 0x0f;
}

export function hppReverseVelocityMask(mask: number): number {
  return (((mask & 0b0011) << 2) | ((mask & 0b1100) >>> 2)) & 0x0f;
}

export function countHppParticles(grid: Uint8Array): number {
  let total = 0;
  for (const cell of grid) {
    const m = cell & 0x0f;
    total += POPCOUNT_4BIT[m] ?? 0;
  }
  return total;
}

export function computeHppMismatchedCells(a: Uint8Array, b: Uint8Array): number {
  const len = Math.min(a.length, b.length);
  let mismatches = 0;
  for (let i = 0; i < len; i += 1) {
    if ((a[i] ?? 0) !== (b[i] ?? 0)) {
      mismatches += 1;
    }
  }
  return mismatches;
}

export function computeHppBitHammingDistance(a: Uint8Array, b: Uint8Array): number {
  const len = Math.min(a.length, b.length);
  let dist = 0;
  for (let i = 0; i < len; i += 1) {
    const diff = ((a[i] ?? 0) ^ (b[i] ?? 0)) & 0x0f;
    dist += POPCOUNT_4BIT[diff] ?? 0;
  }
  return dist;
}

export function computeHppSpatialEntropy(
  grid: Uint8Array,
  macroCounts: Uint16Array,
): number {
  macroCounts.fill(0);
  let totalParticles = 0;

  for (let y = 0; y < HPP_HEIGHT; y += 1) {
    const my = Math.floor(y / HPP_MACRO_SIZE);
    for (let x = 0; x < HPP_WIDTH; x += 1) {
      const m = (grid[y * HPP_WIDTH + x] ?? 0) & 0x0f;
      if (m === 0) {
        continue;
      }
      const c = POPCOUNT_4BIT[m] ?? 0;
      totalParticles += c;
      const mx = Math.floor(x / HPP_MACRO_SIZE);
      const bucket = my * HPP_MACRO_COLS + mx;
      macroCounts[bucket] = (macroCounts[bucket] ?? 0) + c;
    }
  }

  if (totalParticles === 0) {
    return 0.0;
  }

  let shannonBits = 0.0;
  for (let b = 0; b < HPP_MACRO_COUNT; b += 1) {
    const count = macroCounts[b] ?? 0;
    if (count > 0) {
      const p = count / totalParticles;
      shannonBits -= p * Math.log2(p);
    }
  }
  return shannonBits;
}

function streamHppForward(src: Uint8Array, dst: Uint8Array): void {
  dst.fill(0);
  for (let y = 0; y < HPP_HEIGHT; y += 1) {
    const yNorth = y === 0 ? HPP_HEIGHT - 1 : y - 1;
    const ySouth = y + 1 === HPP_HEIGHT ? 0 : y + 1;
    const rowOffset = y * HPP_WIDTH;
    const northOffset = yNorth * HPP_WIDTH;
    const southOffset = ySouth * HPP_WIDTH;

    for (let x = 0; x < HPP_WIDTH; x += 1) {
      const m = src[rowOffset + x] ?? 0;
      if (m === 0) {
        continue;
      }
      const xWest = x === 0 ? HPP_WIDTH - 1 : x - 1;
      const xEast = x + 1 === HPP_WIDTH ? 0 : x + 1;

      if ((m & HPP_BIT_N) !== 0) {
        const idx = northOffset + x;
        dst[idx] = (dst[idx] ?? 0) | HPP_BIT_N;
      }
      if ((m & HPP_BIT_E) !== 0) {
        const idx = rowOffset + xEast;
        dst[idx] = (dst[idx] ?? 0) | HPP_BIT_E;
      }
      if ((m & HPP_BIT_S) !== 0) {
        const idx = southOffset + x;
        dst[idx] = (dst[idx] ?? 0) | HPP_BIT_S;
      }
      if ((m & HPP_BIT_W) !== 0) {
        const idx = rowOffset + xWest;
        dst[idx] = (dst[idx] ?? 0) | HPP_BIT_W;
      }
    }
  }
}

export function stepHppForward(grid: Uint8Array, scratch: Uint8Array): void {
  // Forward evolution F = S o C (head-on collision followed by toroidal streaming)
  for (let i = 0; i < HPP_CELLS; i += 1) {
    scratch[i] = hppCollideCell(grid[i] ?? 0);
  }
  streamHppForward(scratch, grid);
}

export function stepHppReverse(grid: Uint8Array, scratch: Uint8Array): void {
  // Exact inverse F^-1 = C o R o S o R (flip velocities, stream, flip back, un-collide)
  for (let i = 0; i < HPP_CELLS; i += 1) {
    scratch[i] = hppReverseVelocityMask(grid[i] ?? 0);
  }
  streamHppForward(scratch, grid);
  for (let i = 0; i < HPP_CELLS; i += 1) {
    grid[i] = hppCollideCell(hppReverseVelocityMask(grid[i] ?? 0));
  }
}

/**
 * Bit-parallel 32-bit packed Rule 30 evolution:
 * cell i = bit (i & 31) of word (i >>> 5).
 * Left neighbor of cell i is cell (i - 1 + N) mod N; right neighbor is (i + 1) mod N.
 * Rule 30 boolean algebra: next = left XOR (center OR right).
 */
export function stepRule30BitParallel(src: Uint32Array, dst: Uint32Array): void {
  const numWords = src.length;
  if (numWords === 0) {
    return;
  }
  for (let w = 0; w < numWords; w += 1) {
    const center = (src[w] ?? 0) >>> 0;
    const prevWord = (src[(w - 1 + numWords) % numWords] ?? 0) >>> 0;
    const nextWord = (src[(w + 1) % numWords] ?? 0) >>> 0;

    const leftBits = ((center << 1) | (prevWord >>> 31)) >>> 0;
    const rightBits = ((center >>> 1) | (nextWord << 31)) >>> 0;
    dst[w] = (leftBits ^ (center | rightBits)) >>> 0;
  }
}

export function singleCellRule30Step(src: Uint8Array, dst: Uint8Array): void {
  const n = src.length;
  for (let i = 0; i < n; i += 1) {
    const left = (src[(i - 1 + n) % n] ?? 0) & 1;
    const center = (src[i] ?? 0) & 1;
    const right = (src[(i + 1) % n] ?? 0) & 1;
    const pattern = (left << 2) | (center << 1) | right;
    // Textbook Wolfram Rule 30 = 0b00011110:
    // 111->0, 110->0, 101->0, 100->1, 011->1, 010->1, 001->1, 000->0
    dst[i] = (0b00011110 >>> pattern) & 1;
  }
}

export function packCellsToWords(cells: Uint8Array): Uint32Array {
  const numWords = Math.ceil(cells.length / 32);
  const words = new Uint32Array(numWords);
  for (let i = 0; i < cells.length; i += 1) {
    if (((cells[i] ?? 0) & 1) === 1) {
      const w = i >>> 5;
      const b = i & 31;
      words[w] = ((words[w] ?? 0) | ((1 << b) >>> 0)) >>> 0;
    }
  }
  return words;
}

export function unpackWordsToCells(words: Uint32Array, cellCount?: number): Uint8Array {
  const total = cellCount ?? words.length * 32;
  const cells = new Uint8Array(total);
  for (let i = 0; i < total; i += 1) {
    const w = i >>> 5;
    const b = i & 31;
    cells[i] = ((words[w] ?? 0) >>> b) & 1;
  }
  return cells;
}

function flipBitInWords(words: Uint32Array, bitIndex: number): void {
  const totalBits = words.length * 32;
  if (totalBits === 0) {
    return;
  }
  const safeIdx = ((bitIndex % totalBits) + totalBits) % totalBits;
  const w = safeIdx >>> 5;
  const b = safeIdx & 31;
  words[w] = ((words[w] ?? 0) ^ ((1 << b) >>> 0)) >>> 0;
}

function measureCircularDamageSpan(
  primary: Uint32Array,
  replica: Uint32Array,
): { readonly hamming: number; readonly span: number } {
  const totalCells = primary.length * 32;
  let hamming = 0;
  const activePositions: number[] = [];

  for (let w = 0; w < primary.length; w += 1) {
    const xorWord = ((primary[w] ?? 0) ^ (replica[w] ?? 0)) >>> 0;
    if (xorWord === 0) {
      continue;
    }
    hamming += popcount32(xorWord);
    for (let b = 0; b < 32; b += 1) {
      if (((xorWord >>> b) & 1) === 1) {
        activePositions.push(w * 32 + b);
      }
    }
  }

  if (activePositions.length === 0) {
    return { hamming: 0, span: 0 };
  }
  if (activePositions.length === 1) {
    return { hamming, span: 1 };
  }

  // Shortest covering arc on periodic ring = totalCells - largest empty gap
  let maxGap = 0;
  for (let i = 0; i < activePositions.length - 1; i += 1) {
    const cur = activePositions[i] ?? 0;
    const nxt = activePositions[i + 1] ?? 0;
    const gap = nxt - cur - 1;
    if (gap > maxGap) {
      maxGap = gap;
    }
  }
  const firstPos = activePositions[0] ?? 0;
  const lastPos = activePositions[activePositions.length - 1] ?? 0;
  const wrapGap = totalCells - 1 - lastPos + firstPos;
  if (wrapGap > maxGap) {
    maxGap = wrapGap;
  }

  return { hamming, span: totalCells - maxGap };
}

function countRule30Ones(words: Uint32Array): number {
  let ones = 0;
  for (const w of words) {
    ones += popcount32(w);
  }
  return ones;
}

function pushRule30HistoryRow(state: AutomataGasState): void {
  const rowBase = state.rule30WriteHead * RULE30_WORDS;
  for (let w = 0; w < RULE30_WORDS; w += 1) {
    const p = (state.rule30Primary[w] ?? 0) >>> 0;
    const r = (state.rule30Replica[w] ?? 0) >>> 0;
    state.rule30HistoryPrimary[rowBase + w] = p;
    state.rule30HistoryXor[rowBase + w] = (p ^ r) >>> 0;
  }
  state.rule30WriteHead = (state.rule30WriteHead + 1) % RULE30_HISTORY_ROWS;
  if (state.rule30RowCount < RULE30_HISTORY_ROWS) {
    state.rule30RowCount += 1;
  }

  const ones = countRule30Ones(state.rule30Primary);
  state.rule30BitDensity = ones / RULE30_CELLS;
  const dmg = measureCircularDamageSpan(state.rule30Primary, state.rule30Replica);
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
      // Dense deterministic droplet rich in head-on N+S and E+W collision pairs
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

function parseEngineMode(raw: string): AutomataEngineMode {
  return raw === "rule30" ? "rule30" : "hpp-gas";
}

function parseRule30Init(raw: string): Rule30InitMode {
  return raw === "prng-tape" ? "prng-tape" : "single-seed";
}

function syncDynamicInitParams(state: AutomataGasState, params: DeckParams): void {
  const targetRadius = numParam(params, "dropletRadius", 12);
  if (targetRadius !== state.activeDropletRadius) {
    state.activeDropletRadius = targetRadius;
    seedHppDroplet(state, targetRadius);
  }
  const targetInit = parseRule30Init(strParam(params, "rule30InitMode", "single-seed"));
  if (targetInit !== state.activeRule30Init) {
    state.activeRule30Init = targetInit;
    seedRule30Tape(state, targetInit);
  }
}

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

  createState(seed: number, params: DeckParams): AutomataGasState {
    const dropletRadius = numParam(params, "dropletRadius", 12);
    const rule30Init = parseRule30Init(strParam(params, "rule30InitMode", "single-seed"));

    let hppCanvas: HTMLCanvasElement | null = null;
    let hppCtx: CanvasRenderingContext2D | null = null;
    let hppImageData: ImageData | null = null;
    let rule30Canvas: HTMLCanvasElement | null = null;
    let rule30Ctx: CanvasRenderingContext2D | null = null;
    let rule30ImageData: ImageData | null = null;
    const isJsdom =
      typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
    if (typeof document !== "undefined" && !isJsdom) {
      hppCanvas = document.createElement("canvas");
      hppCanvas.width = HPP_WIDTH;
      hppCanvas.height = HPP_HEIGHT;
      hppCtx = hppCanvas.getContext("2d");
      if (hppCtx !== null) {
        hppImageData = hppCtx.createImageData(HPP_WIDTH, HPP_HEIGHT);
      }

      rule30Canvas = document.createElement("canvas");
      rule30Canvas.width = RULE30_CELLS;
      rule30Canvas.height = RULE30_HISTORY_ROWS;
      rule30Ctx = rule30Canvas.getContext("2d");
      if (rule30Ctx !== null) {
        rule30ImageData = rule30Ctx.createImageData(RULE30_CELLS, RULE30_HISTORY_ROWS);
      }
    }

    const hppRgba =
      hppImageData !== null ? hppImageData.data : new Uint8ClampedArray(HPP_CELLS * 4);
    const rule30Rgba =
      rule30ImageData !== null
        ? rule30ImageData.data
        : new Uint8ClampedArray(RULE30_CELLS * RULE30_HISTORY_ROWS * 4);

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
      hppRgba,
      rule30Rgba,
      hppCanvas,
      hppCtx,
      hppImageData,
      rule30Canvas,
      rule30Ctx,
      rule30ImageData,
    };

    seedHppDroplet(state, dropletRadius);
    seedRule30Tape(state, rule30Init);
    return state;
  },

  step(state: AutomataGasState, params: DeckParams, substeps = 1): void {
    syncDynamicInitParams(state, params);
    const mode = parseEngineMode(strParam(params, "engineMode", "hpp-gas"));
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
  },

  isAutoPaused(state: AutomataGasState): boolean {
    return state.pausedAtOrigin;
  },

  clearAutoPause(state: AutomataGasState): void {
    if (state.pausedAtOrigin) {
      state.pausedAtOrigin = false;
      state.hppStopAtOriginArmed = false;
      if (state.hppSignedStep === 0 && state.hppTimeReversed) {
        state.hppTimeReversed = false;
      }
    }
  },

  applyAction(state: AutomataGasState, actionId: string, params: DeckParams): void {
    const mode = parseEngineMode(strParam(params, "engineMode", "hpp-gas"));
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
      seedRule30Tape(
        state,
        parseRule30Init(strParam(params, "rule30InitMode", "single-seed")),
      );
      return;
    }

    if (actionId === "perturb-bit") {
      if (mode === "hpp-gas") {
        // Particle-conserving microstate defect (Loschmidt sensitivity probe): rotate 1 particle N->E or E->N
        for (let offset = 0; offset < HPP_CELLS; offset += 1) {
          const idx = (Math.floor(HPP_HEIGHT / 2) * HPP_WIDTH + Math.floor(HPP_WIDTH / 2) + offset) % HPP_CELLS;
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
        // Reset replica to primary and inject a fresh 1-bit defect to restart Lyapunov cone
        state.rule30Replica.set(state.rule30Primary);
        state.rule30PerturbSite = (state.rule30PerturbSite + 13) % RULE30_CELLS;
        flipBitInWords(state.rule30Replica, state.rule30PerturbSite);
        state.rule30StepsSincePerturb = 0;
        const dmg = measureCircularDamageSpan(state.rule30Primary, state.rule30Replica);
        state.rule30DamageHamming = dmg.hamming;
        state.rule30DamageSpan = dmg.span;
      }
    }
  },

  handlePointer(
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
    const mode = parseEngineMode(strParam(params, "engineMode", "hpp-gas"));

    if (mode === "hpp-gas") {
      state.pausedAtOrigin = false;
      const gx = Math.floor(clampedX * HPP_WIDTH);
      const gy = Math.floor(clampedY * HPP_HEIGHT);
      const idx = gy * HPP_WIDTH + gx;
      state.hppGrid[idx] = 0b1111;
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
    const dmg = measureCircularDamageSpan(state.rule30Primary, state.rule30Replica);
    state.rule30DamageHamming = dmg.hamming;
    state.rule30DamageSpan = dmg.span;
  },

  render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    state: AutomataGasState,
    params: DeckParams,
  ): void {
    syncDynamicInitParams(state, params);
    const mode = parseEngineMode(strParam(params, "engineMode", "hpp-gas"));
    const showOverlay = boolParam(params, "showOverlay", true);

    if (mode === "hpp-gas") {
      renderHppLattice(ctx, width, height, state, showOverlay);
    } else {
      renderRule30Worldlines(ctx, width, height, state, showOverlay);
    }
  },

  getMetrics(state: AutomataGasState, params: DeckParams): readonly DeckMetric[] {
    const mode = parseEngineMode(strParam(params, "engineMode", "hpp-gas"));

    if (mode === "hpp-gas") {
      const mismatchCells = computeHppMismatchedCells(
        state.hppGrid,
        state.initialHppGrid,
      );
      const hammingBits = computeHppBitHammingDistance(
        state.hppGrid,
        state.initialHppGrid,
      );
      const conserved = state.hppTotalParticles === state.hppInitialParticles;

      return [
        {
          label: "Time Arrow & Coordinate",
          value: state.pausedAtOrigin
            ? "HOLD AT ORIGIN | t = 0"
            : `${state.hppTimeReversed ? "REVERSED (-t)" : "FORWARD (+t)"} | t = ${state.hppSignedStep}`,
          status: state.pausedAtOrigin
            ? "ok"
            : state.hppTimeReversed
              ? "warn"
              : "ok",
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

function renderHppLattice(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: AutomataGasState,
  showOverlay: boolean,
): void {
  const { hppGrid, hppRgba } = state;

  for (let y = 0; y < HPP_HEIGHT; y += 1) {
    const onMacroRowBorder = y % HPP_MACRO_SIZE === 0;
    for (let x = 0; x < HPP_WIDTH; x += 1) {
      const idx = y * HPP_WIDTH + x;
      const p = idx * 4;
      const m = (hppGrid[idx] ?? 0) & 0x0f;
      const count = POPCOUNT_4BIT[m] ?? 0;

      if (count === 0) {
        const onGridLine = onMacroRowBorder || x % HPP_MACRO_SIZE === 0;
        hppRgba[p] = onGridLine ? 16 : 9;
        hppRgba[p + 1] = onGridLine ? 24 : 13;
        hppRgba[p + 2] = onGridLine ? 39 : 23;
        hppRgba[p + 3] = 255;
      } else if (m === 5 || m === 10) {
        // Head-on collision state highlighted in bright amber-gold
        hppRgba[p] = 251;
        hppRgba[p + 1] = 191;
        hppRgba[p + 2] = 36;
        hppRgba[p + 3] = 255;
      } else if (count === 1) {
        hppRgba[p] = 34;
        hppRgba[p + 1] = 166;
        hppRgba[p + 2] = 242;
        hppRgba[p + 3] = 255;
      } else if (count === 2) {
        hppRgba[p] = 45;
        hppRgba[p + 1] = 212;
        hppRgba[p + 2] = 191;
        hppRgba[p + 3] = 255;
      } else if (count === 3) {
        hppRgba[p] = 244;
        hppRgba[p + 1] = 114;
        hppRgba[p + 2] = 182;
        hppRgba[p + 3] = 255;
      } else {
        hppRgba[p] = 248;
        hppRgba[p + 1] = 250;
        hppRgba[p + 2] = 252;
        hppRgba[p + 3] = 255;
      }
    }
  }

  let blitted = false;
  if (
    state.hppCanvas !== null &&
    state.hppCtx !== null &&
    state.hppImageData !== null
  ) {
    state.hppCtx.putImageData(state.hppImageData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(state.hppCanvas, 0, 0, width, height);
    ctx.restore();
    blitted = true;
  }

  if (!blitted) {
    const cw = width / HPP_WIDTH;
    const ch = height / HPP_HEIGHT;
    for (let y = 0; y < HPP_HEIGHT; y += 1) {
      for (let x = 0; x < HPP_WIDTH; x += 1) {
        const p = (y * HPP_WIDTH + x) * 4;
        ctx.fillStyle = `rgb(${hppRgba[p] ?? 0}, ${hppRgba[p + 1] ?? 0}, ${hppRgba[p + 2] ?? 0})`;
        ctx.fillRect(x * cw, y * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  if (state.pausedAtOrigin) {
    const hammingBits = computeHppBitHammingDistance(
      state.hppGrid,
      state.initialHppGrid,
    );
    const badgeW = 496;
    const badgeH = 44;
    const badgeX = width - badgeW - 14;
    const badgeY = 12;
    ctx.save();
    ctx.fillStyle =
      hammingBits === 0 ? "rgba(6, 46, 36, 0.94)" : "rgba(56, 32, 8, 0.94)";
    ctx.strokeStyle = hammingBits === 0 ? "#36d399" : "#fbbf24";
    ctx.lineWidth = 1.6;
    ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
    ctx.strokeRect(badgeX, badgeY, badgeW, badgeH);

    ctx.font = "700 11.5px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillStyle = hammingBits === 0 ? "#6ee7b7" : "#fde68a";
    const headline =
      hammingBits === 0
        ? "t = 0 REACHED: EXACT INITIAL DROPLET RESTORED (0 BIT ERRORS)"
        : `t = 0 REACHED: 1-BIT DEFECT AMPLIFIED (${hammingBits} BIT ERRORS)`;
    ctx.fillText(headline, badgeX + 12, badgeY + 18);

    ctx.font = "10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(
      "Auto-paused at origin | Press Space, Step +1, or Reverse Time to resume",
      badgeX + 12,
      badgeY + 34,
    );
    ctx.restore();
  }

  if (!showOverlay) {
    return;
  }

  // Top-left color legend & interaction hint
  ctx.save();
  const legW = 356;
  const legH = 74;
  const legX = 14;
  const legY = 12;
  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 1;
  ctx.fillRect(legX, legY, legW, legH);
  ctx.strokeRect(legX, legY, legW, legH);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText("4-Bit Reversible HPP Lattice Gas", legX + 10, legY + 17);

  const swatches: readonly { readonly color: string; readonly label: string; readonly x: number }[] = [
    { color: "#22a6f2", label: "1p", x: 10 },
    { color: "#2dd4bf", label: "2p", x: 64 },
    { color: "#fbbf24", label: "Collision", x: 118 },
    { color: "#f472b6", label: "3-4p", x: 224 },
  ];
  ctx.font = "10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
  for (const sw of swatches) {
    ctx.fillStyle = sw.color;
    ctx.fillRect(legX + sw.x, legY + 26, 9, 9);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(sw.label, legX + sw.x + 13, legY + 35);
  }

  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Click or drag canvas to inject particles / flip bits", legX + 10, legY + 55);
  ctx.restore();

  // Draw entropy evolution sparkline & reversibility telemetry box
  ctx.save();
  const boxW = 304;
  const boxH = 122;
  const boxX = width - boxW - 14;
  const boxY = height - boxH - 14;

  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = state.hppTimeReversed
    ? "rgba(251, 191, 36, 0.65)"
    : "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 1.25;
  ctx.fillRect(boxX, boxY, boxW, boxH);
  ctx.strokeRect(boxX, boxY, boxW, boxH);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = state.hppTimeReversed ? "#fbbf24" : "#7dd3fc";
  const banner = state.hppTimeReversed
    ? `TIME REVERSED (-t) | t = ${state.hppSignedStep}`
    : `FORWARD EXPANSION (+t) | t = ${state.hppSignedStep}`;
  ctx.fillText(banner, boxX + 10, boxY + 18);

  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillText(
    `Coarse Entropy S: ${state.hppEntropy.toFixed(3)} bits (max 7.170)`,
    boxX + 10,
    boxY + 35,
  );

  // Sparkline plot area
  const plotX = boxX + 10;
  const plotY = boxY + 44;
  const plotW = boxW - 20;
  const plotH = 66;
  ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
  ctx.fillRect(plotX, plotY, plotW, plotH);

  const minS = Math.max(0, state.hppInitialEntropy - 0.3);
  const maxS = 7.25;
  const sRange = Math.max(0.5, maxS - minS);

  // Initial entropy S(0) reference line
  const yZero = plotY + plotH - ((state.hppInitialEntropy - minS) / sRange) * plotH;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(plotX, yZero);
  ctx.lineTo(plotX + plotW, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  const hist = state.hppEntropyHistory;
  if (hist.length > 1) {
    ctx.strokeStyle = state.hppTimeReversed ? "#fbbf24" : "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const sVal = hist[i] ?? state.hppInitialEntropy;
      const px = plotX + (i / (hist.length - 1)) * plotW;
      const py =
        plotY +
        plotH -
        Math.min(1, Math.max(0, (sVal - minS) / sRange)) * plotH;
      if (i === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }

  ctx.restore();
}

function renderRule30Worldlines(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: AutomataGasState,
  showOverlay: boolean,
): void {
  const { rule30Rgba, rule30HistoryPrimary, rule30HistoryXor } = state;
  rule30Rgba.fill(0);

  // Oldest row sits at top, newest row sits at bottom of scrolling spacetime window
  const rowsFilled = state.rule30RowCount;
  const startScreenRow = RULE30_HISTORY_ROWS - rowsFilled;

  for (let y = 0; y < startScreenRow; y += 1) {
    for (let x = 0; x < RULE30_CELLS; x += 1) {
      const p = (y * RULE30_CELLS + x) * 4;
      rule30Rgba[p] = 9;
      rule30Rgba[p + 1] = 13;
      rule30Rgba[p + 2] = 23;
      rule30Rgba[p + 3] = 255;
    }
  }

  const oldestRingRow =
    rowsFilled < RULE30_HISTORY_ROWS ? 0 : state.rule30WriteHead;

  for (let r = 0; r < rowsFilled; r += 1) {
    const ringRow = (oldestRingRow + r) % RULE30_HISTORY_ROWS;
    const screenY = startScreenRow + r;
    const wordBase = ringRow * RULE30_WORDS;

    for (let w = 0; w < RULE30_WORDS; w += 1) {
      const primWord = rule30HistoryPrimary[wordBase + w] ?? 0;
      const xorWord = rule30HistoryXor[wordBase + w] ?? 0;
      const cellBase = w * 32;

      for (let b = 0; b < 32; b += 1) {
        const x = cellBase + b;
        const p = (screenY * RULE30_CELLS + x) * 4;
        const bitVal = (primWord >>> b) & 1;
        const diffVal = (xorWord >>> b) & 1;

        if (diffVal === 1) {
          // Chaotic Lyapunov XOR damage cone between 1-bit perturbed replicas
          if (bitVal === 1) {
            rule30Rgba[p] = 251;
            rule30Rgba[p + 1] = 191;
            rule30Rgba[p + 2] = 36;
          } else {
            rule30Rgba[p] = 244;
            rule30Rgba[p + 1] = 63;
            rule30Rgba[p + 2] = 94;
          }
        } else if (bitVal === 1) {
          rule30Rgba[p] = 56;
          rule30Rgba[p + 1] = 189;
          rule30Rgba[p + 2] = 248;
        } else {
          // Subtle 32-bit word boundary guide every 32 columns
          const onWordSeam = b === 0;
          rule30Rgba[p] = onWordSeam ? 17 : 9;
          rule30Rgba[p + 1] = onWordSeam ? 25 : 13;
          rule30Rgba[p + 2] = onWordSeam ? 42 : 23;
        }
        rule30Rgba[p + 3] = 255;
      }
    }
  }

  let blitted = false;
  if (
    state.rule30Canvas !== null &&
    state.rule30Ctx !== null &&
    state.rule30ImageData !== null
  ) {
    state.rule30Ctx.putImageData(state.rule30ImageData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(state.rule30Canvas, 0, 0, width, height);
    ctx.restore();
    blitted = true;
  }

  if (!blitted) {
    const cw = width / RULE30_CELLS;
    const ch = height / RULE30_HISTORY_ROWS;
    for (let y = 0; y < RULE30_HISTORY_ROWS; y += 1) {
      for (let x = 0; x < RULE30_CELLS; x += 1) {
        const p = (y * RULE30_CELLS + x) * 4;
        ctx.fillStyle = `rgb(${rule30Rgba[p] ?? 0}, ${rule30Rgba[p + 1] ?? 0}, ${rule30Rgba[p + 2] ?? 0})`;
        ctx.fillRect(x * cw, y * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
  }

  if (!showOverlay) {
    return;
  }

  ctx.save();
  const boxW = 342;
  const boxH = 84;
  const boxX = width - boxW - 14;
  const boxY = 12;

  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
  ctx.lineWidth = 1;
  ctx.fillRect(boxX, boxY, boxW, boxH);
  ctx.strokeRect(boxX, boxY, boxW, boxH);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText("32-Bit Packed Rule 30 + Damage Cone", boxX + 10, boxY + 18);

  ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#38bdf8";
  ctx.fillText(
    `Cyan: Active bits | Density: ${(state.rule30BitDensity * 100).toFixed(1)}%`,
    boxX + 10,
    boxY + 37,
  );
  ctx.fillStyle = "#fb7185";
  ctx.fillText(
    `Amber/Rose: 1-bit XOR Cone (${state.rule30DamageSpan} cells)`,
    boxX + 10,
    boxY + 54,
  );
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Click or drag canvas to inject particles / flip bits", boxX + 10, boxY + 72);
  ctx.restore();
}
