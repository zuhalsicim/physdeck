// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { vectorNorm2 } from "../math/vector.ts";

export interface SparseRadonMatrix {
  readonly numAngles: number;
  readonly numDetectors: number;
  readonly numRows: number;
  readonly rowOffsets: Int32Array;
  readonly colIndices: Int32Array;
  readonly values: Float64Array;
  readonly spectralNormSq: number;
}

interface EllipseSpec {
  readonly cx: number;
  readonly cy: number;
  readonly rx: number;
  readonly ry: number;
  readonly angleDeg: number;
  readonly delta: number;
}

const PHANTOM_ELLIPSES: readonly EllipseSpec[] = [
  { cx: 0.0, cy: 0.0, rx: 0.69, ry: 0.92, angleDeg: 0, delta: 1.0 },
  { cx: 0.0, cy: -0.0184, rx: 0.652, ry: 0.865, angleDeg: 0, delta: -0.78 },
  { cx: 0.22, cy: 0.0, rx: 0.12, ry: 0.32, angleDeg: -18, delta: -0.2 },
  { cx: -0.22, cy: 0.0, rx: 0.16, ry: 0.41, angleDeg: 18, delta: -0.2 },
  { cx: 0.0, cy: 0.35, rx: 0.21, ry: 0.25, angleDeg: 0, delta: 0.38 },
  { cx: 0.0, cy: 0.08, rx: 0.075, ry: 0.075, angleDeg: 0, delta: 0.3 },
  { cx: -0.09, cy: -0.58, rx: 0.075, ry: 0.05, angleDeg: 0, delta: 0.35 },
  { cx: 0.08, cy: -0.58, rx: 0.06, ry: 0.05, angleDeg: 0, delta: 0.3 },
];

export function buildSheppLoganPhantom(size: number): Float64Array {
  const out = new Float64Array(size * size);
  for (let r = 0; r < size; r += 1) {
    const y = 1.0 - (2.0 * (r + 0.5)) / size;
    for (let c = 0; c < size; c += 1) {
      const x = (2.0 * (c + 0.5)) / size - 1.0;
      let val = 0.0;
      for (const e of PHANTOM_ELLIPSES) {
        const rad = (e.angleDeg * Math.PI) / 180.0;
        const cosA = Math.cos(rad);
        const sinA = Math.sin(rad);
        const dx = x - e.cx;
        const dy = y - e.cy;
        const xr = (dx * cosA + dy * sinA) / e.rx;
        const yr = (-dx * sinA + dy * cosA) / e.ry;
        if (xr * xr + yr * yr <= 1.0) {
          val += e.delta;
        }
      }
      out[r * size + c] = Math.max(0.0, Math.min(1.0, val));
    }
  }
  return out;
}

export function radonForward(mat: SparseRadonMatrix, x: Float64Array, out: Float64Array): void {
  const { numRows, rowOffsets, colIndices, values } = mat;
  for (let i = 0; i < numRows; i += 1) {
    const start = rowOffsets[i] ?? 0;
    const end = rowOffsets[i + 1] ?? start;
    let sum = 0.0;
    for (let p = start; p < end; p += 1) {
      const col = colIndices[p] ?? 0;
      sum += (values[p] ?? 0) * (x[col] ?? 0);
    }
    out[i] = sum;
  }
}

export function radonTranspose(
  mat: SparseRadonMatrix,
  rVec: Float64Array,
  out: Float64Array,
): void {
  out.fill(0.0);
  const { numRows, rowOffsets, colIndices, values } = mat;
  for (let i = 0; i < numRows; i += 1) {
    const ri = rVec[i] ?? 0;
    if (ri === 0.0) {
      continue;
    }
    const start = rowOffsets[i] ?? 0;
    const end = rowOffsets[i + 1] ?? start;
    for (let p = start; p < end; p += 1) {
      const col = colIndices[p] ?? 0;
      out[col] = (out[col] ?? 0) + (values[p] ?? 0) * ri;
    }
  }
}

export function buildSparseRadonMatrix(
  size: number,
  numAngles: number,
  numDetectors: number,
): SparseRadonMatrix {
  const numRows = numAngles * numDetectors;
  const rowOffsets = new Int32Array(numRows + 1);
  const colsList: number[] = [];
  const valsList: number[] = [];

  const numMarchSteps = size * 2;
  const tMin = -1.35;
  const dt = 2.7 / numMarchSteps;
  const sSpan = 0.94;
  const pixelAccum = new Map<number, number>();

  let rowIdx = 0;
  for (let a = 0; a < numAngles; a += 1) {
    const theta = (a * Math.PI) / numAngles;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    for (let d = 0; d < numDetectors; d += 1) {
      const s = numDetectors > 1 ? -sSpan + (2.0 * sSpan * d) / (numDetectors - 1) : 0.0;
      pixelAccum.clear();

      for (let step = 0; step < numMarchSteps; step += 1) {
        const t = tMin + (step + 0.5) * dt;
        const x = s * cosT - t * sinT;
        const y = s * sinT + t * cosT;
        if (x < -1.0 || x > 1.0 || y < -1.0 || y > 1.0) {
          continue;
        }
        const gf = (x + 1.0) * 0.5 * size - 0.5;
        const rf = (1.0 - y) * 0.5 * size - 0.5;
        const c0 = Math.floor(gf);
        const r0 = Math.floor(rf);
        const fx = gf - c0;
        const fy = rf - r0;

        for (let dr = 0; dr <= 1; dr += 1) {
          const rr = r0 + dr;
          if (rr < 0 || rr >= size) {
            continue;
          }
          const wy = dr === 0 ? 1.0 - fy : fy;
          for (let dc = 0; dc <= 1; dc += 1) {
            const cc = c0 + dc;
            if (cc < 0 || cc >= size) {
              continue;
            }
            const w = (dc === 0 ? 1.0 - fx : fx) * wy * dt;
            if (w > 1e-9) {
              const pix = rr * size + cc;
              pixelAccum.set(pix, (pixelAccum.get(pix) ?? 0) + w);
            }
          }
        }
      }

      rowOffsets[rowIdx] = colsList.length;
      for (const [pix, weight] of pixelAccum.entries()) {
        colsList.push(pix);
        valsList.push(weight);
      }
      rowIdx += 1;
    }
  }
  rowOffsets[numRows] = colsList.length;

  const tempMat: SparseRadonMatrix = {
    numAngles,
    numDetectors,
    numRows,
    rowOffsets,
    colIndices: Int32Array.from(colsList),
    values: Float64Array.from(valsList),
    spectralNormSq: 1.0,
  };

  const nPix = size * size;
  const v = new Float64Array(nPix);
  v.fill(1.0 / Math.sqrt(nPix));
  const rv = new Float64Array(numRows);
  const rtrv = new Float64Array(nPix);
  let normSq = 1.0;

  for (let it = 0; it < 12; it += 1) {
    radonForward(tempMat, v, rv);
    radonTranspose(tempMat, rv, rtrv);
    const nextNorm = vectorNorm2(rtrv);
    if (nextNorm <= 1e-12) {
      break;
    }
    normSq = nextNorm;
    const inv = 1.0 / nextNorm;
    for (let j = 0; j < nPix; j += 1) {
      v[j] = (rtrv[j] ?? 0) * inv;
    }
  }

  return { ...tempMat, spectralNormSq: Math.max(1e-6, normSq) };
}

export function computeTikhonovH1Grad(
  field: Float64Array,
  size: number,
  outGrad: Float64Array,
): void {
  for (let r = 0; r < size; r += 1) {
    const rUp = r > 0 ? r - 1 : r;
    const rDn = r + 1 < size ? r + 1 : r;
    for (let c = 0; c < size; c += 1) {
      const cLt = c > 0 ? c - 1 : c;
      const cRt = c + 1 < size ? c + 1 : c;
      const idx = r * size + c;
      const center = field[idx] ?? 0;
      const neighbors =
        (field[rUp * size + c] ?? 0) +
        (field[rDn * size + c] ?? 0) +
        (field[r * size + cLt] ?? 0) +
        (field[r * size + cRt] ?? 0);
      outGrad[idx] = 4.55 * center - neighbors;
    }
  }
}
