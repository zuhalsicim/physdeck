// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import { boolParam, numParam, strParam, type DeckParams } from "../types.ts";
import {
  CANDIDATE_SHAPES,
  COARSE_HEIGHT,
  COARSE_REF_DIAM,
  COARSE_WIDTH,
  FINE_HEIGHT,
  FINE_REF_DIAM,
  FINE_WIDTH,
  LBM_Q,
  computeEquilibriumInto,
  createLattice,
  initializeLatticeEquilibrium,
  parseFieldMode,
  parseShapePreset,
  shapeDisplayLabel,
  stampShapeOnMask,
  stepLatticeD2Q9,
  type FieldMode,
  type LbmLattice,
  type ShapePreset,
} from "./lbmD2q9Kernel.ts";

export {
  CANDIDATE_SHAPES,
  COARSE_HEIGHT,
  COARSE_REF_DIAM,
  COARSE_WIDTH,
  FINE_HEIGHT,
  FINE_REF_DIAM,
  FINE_WIDTH,
  initializeLatticeEquilibrium,
  parseFieldMode,
  parseShapePreset,
  shapeDisplayLabel,
  stepLatticeD2Q9,
  type FieldMode,
  type LbmLattice,
  type ShapePreset,
};

export interface ShapeBenchmarkPair {
  readonly fine: LbmLattice;
  readonly coarse: LbmLattice;
}

export interface WindTunnelState {
  readonly seed: number;
  activeShape: ShapePreset;
  readonly fine: LbmLattice;
  readonly coarse: LbmLattice;
  readonly baseSolid: Uint8Array;
  readonly customSolid: Uint8Array;
  readonly erasedSolid: Uint8Array;
  readonly benchmarks: Record<ShapePreset, ShapeBenchmarkPair>;
  benchmarkCursor: number;
  pointerActive: boolean;
  lastPaintX: number;
  lastPaintY: number;
}

function syncObstacleMasks(state: WindTunnelState, u0: number): void {
  const fineCells = FINE_WIDTH * FINE_HEIGHT;
  for (let c = 0; c < fineCells; c += 1) {
    const prevSolid = state.fine.solid[c] ?? 0;
    const isBase = (state.baseSolid[c] ?? 0) === 1 && (state.erasedSolid[c] ?? 0) === 0;
    const nextSolid = isBase || (state.customSolid[c] ?? 0) === 1 ? 1 : 0;
    state.fine.solid[c] = nextSolid;

    if (prevSolid === 1 && nextSolid === 0) {
      state.fine.rho[c] = 1.0;
      state.fine.ux[c] = u0 * 0.5;
      state.fine.uy[c] = 0.0;
      computeEquilibriumInto(state.fine.f, c * LBM_Q, 1.0, u0 * 0.5, 0.0);
    } else if (prevSolid === 0 && nextSolid === 1) {
      state.fine.ux[c] = 0.0;
      state.fine.uy[c] = 0.0;
      state.fine.curl[c] = 0.0;
    }
  }

  for (let cy = 0; cy < COARSE_HEIGHT; cy += 1) {
    const fy = cy * 2 + 1;
    for (let cx = 0; cx < COARSE_WIDTH; cx += 1) {
      const fx = cx * 2 + 1;
      const coarseIdx = cy * COARSE_WIDTH + cx;
      const prevCoarse = state.coarse.solid[coarseIdx] ?? 0;
      const nextCoarse = state.fine.solid[fy * FINE_WIDTH + fx] ?? 0;
      state.coarse.solid[coarseIdx] = nextCoarse;
      if (prevCoarse === 1 && nextCoarse === 0) {
        state.coarse.rho[coarseIdx] = 1.0;
        state.coarse.ux[coarseIdx] = u0 * 0.5;
        state.coarse.uy[coarseIdx] = 0.0;
        computeEquilibriumInto(state.coarse.f, coarseIdx * LBM_Q, 1.0, u0 * 0.5, 0.0);
      } else if (prevCoarse === 0 && nextCoarse === 1) {
        state.coarse.ux[coarseIdx] = 0.0;
        state.coarse.uy[coarseIdx] = 0.0;
        state.coarse.curl[coarseIdx] = 0.0;
      }
    }
  }
}

export function ensureWindTunnelShapeSynced(state: WindTunnelState, params: DeckParams): void {
  const targetShape = parseShapePreset(strParam(params, "shapePreset", "cylinder"));
  if (targetShape !== state.activeShape) {
    state.activeShape = targetShape;
    state.erasedSolid.fill(0);
    stampShapeOnMask(state.baseSolid, FINE_WIDTH, FINE_HEIGHT, targetShape);
    syncObstacleMasks(state, numParam(params, "inflowSpeed", 0.09));
  }
}

export function getRankedShapes(
  state: WindTunnelState,
  gridKind: "fine" | "coarse",
): readonly { readonly shape: ShapePreset; readonly cd: number }[] {
  const entries = CANDIDATE_SHAPES.map((shape) => {
    const pair = state.benchmarks[shape];
    return { shape, cd: gridKind === "fine" ? pair.fine.dragCd : pair.coarse.dragCd };
  });
  entries.sort((a, b) => a.cd - b.cd);
  return entries;
}

export function createWindTunnelState(seed: number, params: DeckParams): WindTunnelState {
  const u0 = numParam(params, "inflowSpeed", 0.09);
  const nu = numParam(params, "viscosity", 0.03);
  const shape = parseShapePreset(strParam(params, "shapePreset", "cylinder"));

  const fine = createLattice(FINE_WIDTH, FINE_HEIGHT, FINE_REF_DIAM, shape, u0, seed);
  const coarse = createLattice(
    COARSE_WIDTH,
    COARSE_HEIGHT,
    COARSE_REF_DIAM,
    shape,
    u0,
    seed ^ 0x9e3779b9,
  );
  const baseSolid = new Uint8Array(FINE_WIDTH * FINE_HEIGHT);
  stampShapeOnMask(baseSolid, FINE_WIDTH, FINE_HEIGHT, shape);

  const benchmarks: Record<ShapePreset, ShapeBenchmarkPair> = {
    airfoil: {
      fine: createLattice(FINE_WIDTH, FINE_HEIGHT, FINE_REF_DIAM, "airfoil", u0, seed + 11),
      coarse: createLattice(COARSE_WIDTH, COARSE_HEIGHT, COARSE_REF_DIAM, "airfoil", u0, seed + 12),
    },
    cylinder: {
      fine: createLattice(FINE_WIDTH, FINE_HEIGHT, FINE_REF_DIAM, "cylinder", u0, seed + 21),
      coarse: createLattice(COARSE_WIDTH, COARSE_HEIGHT, COARSE_REF_DIAM, "cylinder", u0, seed + 22),
    },
    "bluff-wedge": {
      fine: createLattice(FINE_WIDTH, FINE_HEIGHT, FINE_REF_DIAM, "bluff-wedge", u0, seed + 31),
      coarse: createLattice(
        COARSE_WIDTH,
        COARSE_HEIGHT,
        COARSE_REF_DIAM,
        "bluff-wedge",
        u0,
        seed + 32,
      ),
    },
  };

  const coarseNu = Math.max(0.006, 0.5 * nu);
  for (const candidate of CANDIDATE_SHAPES) {
    const pair = benchmarks[candidate];
    for (let k = 0; k < 12; k += 1) {
      stepLatticeD2Q9(pair.fine, u0, nu);
      stepLatticeD2Q9(pair.fine, u0, nu);
      stepLatticeD2Q9(pair.coarse, u0, coarseNu);
    }
  }

  const state: WindTunnelState = {
    seed,
    activeShape: shape,
    fine,
    coarse,
    baseSolid,
    customSolid: new Uint8Array(FINE_WIDTH * FINE_HEIGHT),
    erasedSolid: new Uint8Array(FINE_WIDTH * FINE_HEIGHT),
    benchmarks,
    benchmarkCursor: 0,
    pointerActive: false,
    lastPaintX: 0,
    lastPaintY: 0,
  };
  syncObstacleMasks(state, u0);
  return state;
}

export function stepWindTunnel(state: WindTunnelState, params: DeckParams, substeps = 1): void {
  ensureWindTunnelShapeSynced(state, params);
  const u0 = numParam(params, "inflowSpeed", 0.09);
  const nu = numParam(params, "viscosity", 0.03);
  const coarseNu = Math.max(0.006, 0.5 * nu);
  const outerLoops = Math.max(1, Math.floor(substeps));

  for (let s = 0; s < outerLoops; s += 1) {
    for (let iter = 0; iter < 4; iter += 1) {
      stepLatticeD2Q9(state.fine, u0, nu);
    }
    for (let iter = 0; iter < 2; iter += 1) {
      stepLatticeD2Q9(state.coarse, u0, coarseNu);
    }
    const candidate =
      CANDIDATE_SHAPES[state.benchmarkCursor % CANDIDATE_SHAPES.length] ?? "cylinder";
    state.benchmarkCursor = (state.benchmarkCursor + 1) % CANDIDATE_SHAPES.length;
    const pair = state.benchmarks[candidate];
    stepLatticeD2Q9(pair.fine, u0, nu);
    stepLatticeD2Q9(pair.fine, u0, nu);
    stepLatticeD2Q9(pair.coarse, u0, coarseNu);
  }
}

export function applyWindTunnelAction(
  state: WindTunnelState,
  actionId: string,
  params: DeckParams,
): void {
  const u0 = numParam(params, "inflowSpeed", 0.09);
  if (actionId === "clear-obstacles") {
    state.customSolid.fill(0);
    state.erasedSolid.fill(0);
    syncObstacleMasks(state, u0);
    return;
  }
  if (actionId === "reset-flow") {
    const nu = numParam(params, "viscosity", 0.03);
    const coarseNu = Math.max(0.006, 0.5 * nu);
    initializeLatticeEquilibrium(state.fine, u0, state.seed);
    initializeLatticeEquilibrium(state.coarse, u0, state.seed ^ 0x9e3779b9);
    for (const candidate of CANDIDATE_SHAPES) {
      const pair = state.benchmarks[candidate];
      initializeLatticeEquilibrium(pair.fine, u0, state.seed + 17);
      initializeLatticeEquilibrium(pair.coarse, u0, state.seed + 29);
      for (let k = 0; k < 12; k += 1) {
        stepLatticeD2Q9(pair.fine, u0, nu);
        stepLatticeD2Q9(pair.fine, u0, nu);
        stepLatticeD2Q9(pair.coarse, u0, coarseNu);
      }
    }
  }
}

function paintBrushAtCell(state: WindTunnelState, gx: number, gy: number, erase: boolean): void {
  const safeX = clamp(gx, 3, FINE_WIDTH - 4);
  const safeY = clamp(gy, 1, FINE_HEIGHT - 2);
  for (let dy = -1; dy <= 1; dy += 1) {
    const yy = safeY + dy;
    if (yy < 1 || yy >= FINE_HEIGHT - 1) {
      continue;
    }
    for (let dx = -1; dx <= 1; dx += 1) {
      if (dx * dx + dy * dy > 1) {
        continue;
      }
      const xx = safeX + dx;
      if (xx < 3 || xx >= FINE_WIDTH - 3) {
        continue;
      }
      const idx = yy * FINE_WIDTH + xx;
      state.customSolid[idx] = erase ? 0 : 1;
      state.erasedSolid[idx] = erase ? 1 : 0;
    }
  }
}

export function paintWindTunnelAtNormalized(
  state: WindTunnelState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  if (!isPressed) {
    state.pointerActive = false;
    return;
  }
  ensureWindTunnelShapeSynced(state, params);
  const gx = Math.floor(clamp(normX, 0.0, 0.999999) * FINE_WIDTH);
  const gy = Math.floor(clamp(normY, 0.0, 0.999999) * FINE_HEIGHT);
  const erase = boolParam(params, "brushErase", false);

  if (state.pointerActive) {
    const steps = Math.max(
      1,
      Math.max(Math.abs(gx - state.lastPaintX), Math.abs(gy - state.lastPaintY)),
    );
    for (let s = 0; s <= steps; s += 1) {
      const t = s / steps;
      paintBrushAtCell(
        state,
        Math.round(state.lastPaintX + (gx - state.lastPaintX) * t),
        Math.round(state.lastPaintY + (gy - state.lastPaintY) * t),
        erase,
      );
    }
  } else {
    paintBrushAtCell(state, gx, gy, erase);
    state.pointerActive = true;
  }
  state.lastPaintX = gx;
  state.lastPaintY = gy;
  syncObstacleMasks(state, numParam(params, "inflowSpeed", 0.09));
}
