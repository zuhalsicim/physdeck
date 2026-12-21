// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { DeterministicRng } from "../math/prng.ts";
import { clamp } from "../math/scalar.ts";

export type ShapePreset = "cylinder" | "airfoil" | "bluff-wedge";
export type FieldMode = "vorticity" | "speed" | "pressure";

export const FINE_WIDTH = 120;
export const FINE_HEIGHT = 64;
export const COARSE_WIDTH = 60;
export const COARSE_HEIGHT = 32;

export const LBM_Q = 9;
export const FINE_REF_DIAM = 13.0;
export const COARSE_REF_DIAM = 6.5;

const CX: readonly number[] = [0, 1, 0, -1, 0, 1, -1, -1, 1];
const CY: readonly number[] = [0, 0, 1, 0, -1, 1, 1, -1, -1];
const WEIGHTS: readonly number[] = [
  4 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 9,
  1 / 36,
  1 / 36,
  1 / 36,
  1 / 36,
];
const OPP: readonly number[] = [0, 3, 4, 1, 2, 7, 8, 5, 6];
const SPECULAR_Y: readonly number[] = [0, 1, 4, 3, 2, 8, 7, 6, 5];

export const CANDIDATE_SHAPES: readonly ShapePreset[] = ["airfoil", "cylinder", "bluff-wedge"];

export interface LbmLattice {
  readonly width: number;
  readonly height: number;
  readonly refDiam: number;
  f: Float32Array;
  fNext: Float32Array;
  readonly rho: Float32Array;
  readonly ux: Float32Array;
  readonly uy: Float32Array;
  readonly curl: Float32Array;
  readonly solid: Uint8Array;
  dragCd: number;
  liftCl: number;
  rawDragForce: number;
  rawLiftForce: number;
  minRho: number;
  maxRho: number;
  stepsRun: number;
}

export function parseShapePreset(raw: string): ShapePreset {
  if (raw === "airfoil" || raw === "bluff-wedge" || raw === "cylinder") {
    return raw;
  }
  return "cylinder";
}

export function parseFieldMode(raw: string): FieldMode {
  if (raw === "speed" || raw === "pressure" || raw === "vorticity") {
    return raw;
  }
  return "vorticity";
}

export function shapeDisplayLabel(shape: ShapePreset): string {
  if (shape === "airfoil") {
    return "Airfoil";
  }
  if (shape === "bluff-wedge") {
    return "Wedge";
  }
  return "Cyl";
}

function evaluateShapeMaskPoint(normX: number, normY: number, shape: ShapePreset): boolean {
  if (shape === "cylinder") {
    const dx = normX - 30.0;
    const dy = normY - 32.0;
    return dx * dx + dy * dy <= 6.5 * 6.5;
  }
  if (shape === "airfoil") {
    const s = (normX - 20.0) / 30.0;
    if (s < 0.0 || s > 1.0) {
      return false;
    }
    const profile =
      0.2969 * Math.sqrt(s) -
      0.126 * s -
      0.3516 * s * s +
      0.2843 * s * s * s -
      0.1015 * s * s * s * s;
    const halfThickness = FINE_REF_DIAM * 0.5 * (profile / 0.2002);
    return Math.abs(normY - 32.0) <= halfThickness;
  }
  const s = (normX - 22.0) / 21.0;
  if (s < 0.0 || s > 1.0) {
    return false;
  }
  const halfHeight = FINE_REF_DIAM * 0.5 * (0.18 + 0.82 * Math.pow(s, 0.72));
  return Math.abs(normY - 32.0) <= halfHeight;
}

export function stampShapeOnMask(
  mask: Uint8Array,
  width: number,
  height: number,
  shape: ShapePreset,
): void {
  const scaleX = FINE_WIDTH / width;
  const scaleY = FINE_HEIGHT / height;
  for (let y = 0; y < height; y += 1) {
    const physY = (y + 0.5) * scaleY;
    for (let x = 0; x < width; x += 1) {
      const physX = (x + 0.5) * scaleX;
      mask[y * width + x] = evaluateShapeMaskPoint(physX, physY, shape) ? 1 : 0;
    }
  }
}

export function computeEquilibriumInto(
  dst: Float32Array,
  base: number,
  rho: number,
  ux: number,
  uy: number,
): void {
  const usq = 1.5 * (ux * ux + uy * uy);
  for (let q = 0; q < LBM_Q; q += 1) {
    const cx = CX[q] ?? 0;
    const cy = CY[q] ?? 0;
    const w = WEIGHTS[q] ?? 0;
    const cu = cx * ux + cy * uy;
    dst[base + q] = w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
  }
}

export function initializeLatticeEquilibrium(lat: LbmLattice, u0: number, seed: number): void {
  const rng = new DeterministicRng(seed);
  const { width, height } = lat;
  for (let y = 0; y < height; y += 1) {
    const yNorm = (y + 0.5) / height;
    const modePerturb = 0.04 * u0 * Math.sin(2.0 * Math.PI * yNorm);
    for (let x = 0; x < width; x += 1) {
      const c = y * width + x;
      if ((lat.solid[c] ?? 0) === 1) {
        lat.rho[c] = 1.0;
        lat.ux[c] = 0.0;
        lat.uy[c] = 0.0;
        lat.curl[c] = 0.0;
        computeEquilibriumInto(lat.f, c * LBM_Q, 1.0, 0.0, 0.0);
      } else {
        const initUy = modePerturb + (rng.nextFloat() - 0.5) * 0.002 * u0;
        lat.rho[c] = 1.0;
        lat.ux[c] = u0;
        lat.uy[c] = initUy;
        lat.curl[c] = 0.0;
        computeEquilibriumInto(lat.f, c * LBM_Q, 1.0, u0, initUy);
      }
    }
  }
  lat.fNext.set(lat.f);
  lat.dragCd = 0.0;
  lat.liftCl = 0.0;
  lat.rawDragForce = 0.0;
  lat.rawLiftForce = 0.0;
  lat.minRho = 1.0;
  lat.maxRho = 1.0;
  lat.stepsRun = 0;
}

export function createLattice(
  width: number,
  height: number,
  refDiam: number,
  shape: ShapePreset,
  u0: number,
  seed: number,
): LbmLattice {
  const cells = width * height;
  const lat: LbmLattice = {
    width,
    height,
    refDiam,
    f: new Float32Array(cells * LBM_Q),
    fNext: new Float32Array(cells * LBM_Q),
    rho: new Float32Array(cells),
    ux: new Float32Array(cells),
    uy: new Float32Array(cells),
    curl: new Float32Array(cells),
    solid: new Uint8Array(cells),
    dragCd: 0.0,
    liftCl: 0.0,
    rawDragForce: 0.0,
    rawLiftForce: 0.0,
    minRho: 1.0,
    maxRho: 1.0,
    stepsRun: 0,
  };
  stampShapeOnMask(lat.solid, width, height, shape);
  initializeLatticeEquilibrium(lat, u0, seed);
  return lat;
}

export function stepLatticeD2Q9(lat: LbmLattice, u0Raw: number, nuRaw: number): void {
  const u0 = clamp(u0Raw, 0.03, 0.16);
  const nu = clamp(nuRaw, 0.006, 0.12);
  const omega = 1.0 / (3.0 * nu + 0.5);
  const oneMinusOmega = 1.0 - omega;

  const { width, height, f, fNext, solid, rho, ux, uy, curl } = lat;
  const totalCells = width * height;

  for (let c = 0; c < totalCells; c += 1) {
    if ((solid[c] ?? 0) === 1) {
      continue;
    }
    const base = c * LBM_Q;
    const f0 = f[base] ?? 0;
    const f1 = f[base + 1] ?? 0;
    const f2 = f[base + 2] ?? 0;
    const f3 = f[base + 3] ?? 0;
    const f4 = f[base + 4] ?? 0;
    const f5 = f[base + 5] ?? 0;
    const f6 = f[base + 6] ?? 0;
    const f7 = f[base + 7] ?? 0;
    const f8 = f[base + 8] ?? 0;

    const rSum = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    const r = Number.isFinite(rSum) && rSum > 0.25 ? clamp(rSum, 0.4, 1.8) : 1.0;

    let vx = (f1 - f3 + f5 - f6 - f7 + f8) / r;
    let vy = (f2 - f4 + f5 + f6 - f7 - f8) / r;
    const speedSq = vx * vx + vy * vy;
    if (speedSq > 0.28 * 0.28) {
      const scale = 0.28 / Math.sqrt(speedSq);
      vx *= scale;
      vy *= scale;
    }

    const usq = 1.5 * (vx * vx + vy * vy);
    const feq0 = (4 / 9) * r * (1.0 - usq);
    const feq1 = (1 / 9) * r * (1.0 + 3.0 * vx + 4.5 * vx * vx - usq);
    const feq2 = (1 / 9) * r * (1.0 + 3.0 * vy + 4.5 * vy * vy - usq);
    const feq3 = (1 / 9) * r * (1.0 - 3.0 * vx + 4.5 * vx * vx - usq);
    const feq4 = (1 / 9) * r * (1.0 - 3.0 * vy + 4.5 * vy * vy - usq);
    const cu5 = vx + vy;
    const feq5 = (1 / 36) * r * (1.0 + 3.0 * cu5 + 4.5 * cu5 * cu5 - usq);
    const cu6 = -vx + vy;
    const feq6 = (1 / 36) * r * (1.0 + 3.0 * cu6 + 4.5 * cu6 * cu6 - usq);
    const cu7 = -vx - vy;
    const feq7 = (1 / 36) * r * (1.0 + 3.0 * cu7 + 4.5 * cu7 * cu7 - usq);
    const cu8 = vx - vy;
    const feq8 = (1 / 36) * r * (1.0 + 3.0 * cu8 + 4.5 * cu8 * cu8 - usq);

    const n1 = f1 - feq1;
    const n2 = f2 - feq2;
    const n3 = f3 - feq3;
    const n4 = f4 - feq4;
    const n5 = f5 - feq5;
    const n6 = f6 - feq6;
    const n7 = f7 - feq7;
    const n8 = f8 - feq8;

    const pxx = n1 + n3 + n5 + n6 + n7 + n8;
    const pyy = n2 + n4 + n5 + n6 + n7 + n8;
    const pxy = n5 - n6 + n7 - n8;

    f[base] = feq0 + oneMinusOmega * (-2 / 3) * (pxx + pyy);
    const f1Ew = (1 / 3) * pxx - (1 / 6) * pyy;
    const f1Ns = (-1 / 6) * pxx + (1 / 3) * pyy;
    const f1DiagPos = (1 / 12) * (pxx + pyy) + 0.25 * pxy;
    const f1DiagNeg = (1 / 12) * (pxx + pyy) - 0.25 * pxy;
    f[base + 1] = feq1 + oneMinusOmega * f1Ew;
    f[base + 2] = feq2 + oneMinusOmega * f1Ns;
    f[base + 3] = feq3 + oneMinusOmega * f1Ew;
    f[base + 4] = feq4 + oneMinusOmega * f1Ns;
    f[base + 5] = feq5 + oneMinusOmega * f1DiagPos;
    f[base + 6] = feq6 + oneMinusOmega * f1DiagNeg;
    f[base + 7] = feq7 + oneMinusOmega * f1DiagPos;
    f[base + 8] = feq8 + oneMinusOmega * f1DiagNeg;
  }

  fNext.fill(0.0);
  let forceX = 0.0;
  let forceY = 0.0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const c = y * width + x;
      if ((solid[c] ?? 0) === 1) {
        continue;
      }
      const base = c * LBM_Q;
      fNext[base] = (fNext[base] ?? 0) + (f[base] ?? 0);

      for (let q = 1; q < LBM_Q; q += 1) {
        const val = f[base + q] ?? 0;
        const cx = CX[q] ?? 0;
        const cy = CY[q] ?? 0;
        const nx = x + cx;
        const ny = y + cy;
        if (nx < 0 || nx >= width) {
          continue;
        }
        if (ny < 0 || ny >= height) {
          const reflQ = SPECULAR_Y[q] ?? q;
          const targetCell = y * width + nx;
          if ((solid[targetCell] ?? 0) === 1) {
            const oppQ = OPP[q] ?? q;
            fNext[base + oppQ] = (fNext[base + oppQ] ?? 0) + val;
            forceX += 2.0 * cx * val;
            forceY += 2.0 * cy * val;
          } else {
            const dstIdx = targetCell * LBM_Q + reflQ;
            fNext[dstIdx] = (fNext[dstIdx] ?? 0) + val;
          }
          continue;
        }
        const nCell = ny * width + nx;
        if ((solid[nCell] ?? 0) === 1) {
          const oppQ = OPP[q] ?? q;
          fNext[base + oppQ] = (fNext[base + oppQ] ?? 0) + val;
          forceX += 2.0 * cx * val;
          forceY += 2.0 * cy * val;
        } else {
          const dstIdx = nCell * LBM_Q + q;
          fNext[dstIdx] = (fNext[dstIdx] ?? 0) + val;
        }
      }
    }
  }

  for (let y = 0; y < height; y += 1) {
    const inCell = y * width;
    if ((solid[inCell] ?? 0) === 0) {
      const base = inCell * LBM_Q;
      const f0 = fNext[base] ?? 0;
      const f2 = fNext[base + 2] ?? 0;
      const f3 = fNext[base + 3] ?? 0;
      const f4 = fNext[base + 4] ?? 0;
      const f6 = fNext[base + 6] ?? 0;
      const f7 = fNext[base + 7] ?? 0;
      const rhoIn = clamp((f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - u0), 0.85, 1.15);
      fNext[base + 1] = f3 + (2.0 / 3.0) * rhoIn * u0;
      fNext[base + 5] = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rhoIn * u0;
      fNext[base + 8] = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rhoIn * u0;
    }

    const outCell = y * width + (width - 1);
    if ((solid[outCell] ?? 0) === 0) {
      const neighborCell = y * width + (width - 2);
      const outUx = clamp(ux[neighborCell] ?? u0, 0.0, 0.25);
      const outUy = clamp((uy[neighborCell] ?? 0) * 0.92, -0.15, 0.15);
      computeEquilibriumInto(fNext, outCell * LBM_Q, 1.0, outUx, outUy);
    }
  }

  lat.f = fNext;
  lat.fNext = f;

  let minRho = Number.POSITIVE_INFINITY;
  let maxRho = Number.NEGATIVE_INFINITY;
  const activeF = lat.f;

  for (let c = 0; c < totalCells; c += 1) {
    if ((solid[c] ?? 0) === 1) {
      rho[c] = 1.0;
      ux[c] = 0.0;
      uy[c] = 0.0;
      continue;
    }
    const base = c * LBM_Q;
    const r =
      (activeF[base] ?? 0) +
      (activeF[base + 1] ?? 0) +
      (activeF[base + 2] ?? 0) +
      (activeF[base + 3] ?? 0) +
      (activeF[base + 4] ?? 0) +
      (activeF[base + 5] ?? 0) +
      (activeF[base + 6] ?? 0) +
      (activeF[base + 7] ?? 0) +
      (activeF[base + 8] ?? 0);
    const safeR = r > 1e-6 ? r : 1.0;
    rho[c] = safeR;
    ux[c] =
      ((activeF[base + 1] ?? 0) -
        (activeF[base + 3] ?? 0) +
        (activeF[base + 5] ?? 0) -
        (activeF[base + 6] ?? 0) -
        (activeF[base + 7] ?? 0) +
        (activeF[base + 8] ?? 0)) /
      safeR;
    uy[c] =
      ((activeF[base + 2] ?? 0) -
        (activeF[base + 4] ?? 0) +
        (activeF[base + 5] ?? 0) +
        (activeF[base + 6] ?? 0) -
        (activeF[base + 7] ?? 0) -
        (activeF[base + 8] ?? 0)) /
      safeR;
    minRho = Math.min(minRho, safeR);
    maxRho = Math.max(maxRho, safeR);
  }

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const c = y * width + x;
      curl[c] =
        (solid[c] ?? 0) === 1
          ? 0.0
          : 0.5 *
            ((uy[c + 1] ?? 0) - (uy[c - 1] ?? 0) - ((ux[c + width] ?? 0) - (ux[c - width] ?? 0)));
    }
  }

  const dynHead = Math.max(1e-8, 0.5 * u0 * u0 * lat.refDiam);
  const instCd = forceX / dynHead;
  const instCl = -forceY / dynHead;

  lat.rawDragForce = forceX;
  lat.rawLiftForce = -forceY;
  lat.dragCd = lat.stepsRun === 0 ? instCd : 0.82 * lat.dragCd + 0.18 * instCd;
  lat.liftCl = lat.stepsRun === 0 ? instCl : 0.82 * lat.liftCl + 0.18 * instCl;
  lat.minRho = Number.isFinite(minRho) ? minRho : 1.0;
  lat.maxRho = Number.isFinite(maxRho) ? maxRho : 1.0;
  lat.stepsRun += 1;
}
