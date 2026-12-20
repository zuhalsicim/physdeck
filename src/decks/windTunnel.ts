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

export type ShapePreset = "cylinder" | "airfoil" | "bluff-wedge";
export type FieldMode = "vorticity" | "speed" | "pressure";

export const FINE_WIDTH = 120;
export const FINE_HEIGHT = 64;
export const COARSE_WIDTH = 60;
export const COARSE_HEIGHT = 32;

const Q = 9;
const FINE_REF_DIAM = 13.0;
const COARSE_REF_DIAM = 6.5;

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

const CANDIDATE_SHAPES: readonly ShapePreset[] = ["airfoil", "cylinder", "bluff-wedge"];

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
  readonly rgbaBuffer: Uint8ClampedArray;
  offscreenCanvas: HTMLCanvasElement | null;
  offscreenCtx: CanvasRenderingContext2D | null;
  cachedImageData: ImageData | null;
}

const WIND_TUNNEL_WGSL = `struct LbmParams {
  width: u32,
  height: u32,
  omega: f32,
  inflow_u: f32,
};

@group(0) @binding(0) var<uniform> params: LbmParams;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> solid_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;

const CX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const CY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const W = array<f32, 9>(
  0.44444445, 0.11111111, 0.11111111, 0.11111111, 0.11111111,
  0.02777778, 0.02777778, 0.02777778, 0.02777778
);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);

fn idx(x: u32, y: u32) -> u32 {
  return y * params.width + x;
}

fn feq(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
  let cu = f32(CX[q]) * ux + f32(CY[q]) * uy;
  let usq = 1.5 * (ux * ux + uy * uy);
  return W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let c = idx(gid.x, gid.y);
  if (solid_mask[c] == 1u) {
    macro_field[c] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    return;
  }

  var pop: array<f32, 9>;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    let sx = i32(gid.x) - CX[q];
    let sy = clamp(i32(gid.y) - CY[q], 0, i32(params.height) - 1);
    if (sx < 0) {
      pop[q] = feq(q, 1.0, params.inflow_u, 0.0);
    } else if (sx >= i32(params.width)) {
      let nc = idx(max(params.width, 2u) - 2u, gid.y);
      var n_rho: f32 = 0.0;
      var n_mx: f32 = 0.0;
      var n_my: f32 = 0.0;
      for (var nq: u32 = 0u; nq < 9u; nq = nq + 1u) {
        let fv = f_in[nc * 9u + nq];
        n_rho = n_rho + fv;
        n_mx = n_mx + f32(CX[nq]) * fv;
        n_my = n_my + f32(CY[nq]) * fv;
      }
      let inv_n_rho = 1.0 / max(n_rho, 0.25);
      pop[q] = feq(
        q,
        1.0,
        clamp(n_mx * inv_n_rho, 0.0, 0.25),
        clamp(n_my * inv_n_rho, -0.15, 0.15)
      );
    } else {
      let sc = idx(u32(sx), u32(sy));
      if (solid_mask[sc] == 1u) {
        pop[q] = f_in[c * 9u + OPP[q]];
      } else {
        pop[q] = f_in[sc * 9u + q];
      }
    }
  }

  var rho: f32 = 0.0;
  var mx: f32 = 0.0;
  var my: f32 = 0.0;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    rho = rho + pop[q];
    mx = mx + f32(CX[q]) * pop[q];
    my = my + f32(CY[q]) * pop[q];
  }
  let safe_rho = max(rho, 0.25);
  let ux = clamp(mx / safe_rho, -0.3, 0.3);
  let uy = clamp(my / safe_rho, -0.3, 0.3);

  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    let eq = feq(q, safe_rho, ux, uy);
    f_out[c * 9u + q] = pop[q] - params.omega * (pop[q] - eq);
  }
  macro_field[c] = vec4<f32>(safe_rho, ux, uy, 0.0);
}
`;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function parseShapePreset(raw: string): ShapePreset {
  if (raw === "airfoil" || raw === "bluff-wedge" || raw === "cylinder") {
    return raw;
  }
  return "cylinder";
}

function parseFieldMode(raw: string): FieldMode {
  if (raw === "speed" || raw === "pressure" || raw === "vorticity") {
    return raw;
  }
  return "vorticity";
}

function shapeDisplayLabel(shape: ShapePreset): string {
  if (shape === "airfoil") {
    return "Airfoil";
  }
  if (shape === "bluff-wedge") {
    return "Wedge";
  }
  return "Cyl";
}

function evaluateShapeMaskPoint(normX: number, normY: number, shape: ShapePreset): boolean {
  // Normalized wind-tunnel coordinates in [0, 120] x [0, 64]
  if (shape === "cylinder") {
    const dx = normX - 30.0;
    const dy = normY - 32.0;
    return dx * dx + dy * dy <= 6.5 * 6.5;
  }

  if (shape === "airfoil") {
    const xLead = 20.0;
    const chord = 30.0;
    const s = (normX - xLead) / chord;
    if (s < 0.0 || s > 1.0) {
      return false;
    }
    // Symmetric NACA-style profile scaled to match frontal diameter ~13.0 lu
    const profile =
      0.2969 * Math.sqrt(s) -
      0.126 * s -
      0.3516 * s * s +
      0.2843 * s * s * s -
      0.1015 * s * s * s * s;
    const halfThickness = (FINE_REF_DIAM * 0.5) * (profile / 0.2002);
    return Math.abs(normY - 32.0) <= halfThickness;
  }

  // Bluff wedge prism: tapered forebody expanding to sharp vertical base
  const xStart = 22.0;
  const length = 21.0;
  const s = (normX - xStart) / length;
  if (s < 0.0 || s > 1.0) {
    return false;
  }
  const halfHeight = (FINE_REF_DIAM * 0.5) * (0.18 + 0.82 * Math.pow(s, 0.72));
  return Math.abs(normY - 32.0) <= halfHeight;
}

function stampShapeOnMask(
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

function computeEquilibriumInto(
  dst: Float32Array,
  base: number,
  rho: number,
  ux: number,
  uy: number,
): void {
  const usq = 1.5 * (ux * ux + uy * uy);
  for (let q = 0; q < Q; q += 1) {
    const cx = CX[q] ?? 0;
    const cy = CY[q] ?? 0;
    const w = WEIGHTS[q] ?? 0;
    const cu = cx * ux + cy * uy;
    dst[base + q] = w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
  }
}

function initializeLatticeEquilibrium(
  lat: LbmLattice,
  u0: number,
  seed: number,
): void {
  const rng = new DeterministicRng(seed);
  const { width, height } = lat;
  for (let y = 0; y < height; y += 1) {
    const yNorm = (y + 0.5) / height;
    // Deterministic transverse asymmetry triggers physical Karman vortex shedding reproducibly
    const modePerturb = 0.04 * u0 * Math.sin(2.0 * Math.PI * yNorm);
    for (let x = 0; x < width; x += 1) {
      const c = y * width + x;
      const isSolid = (lat.solid[c] ?? 0) === 1;
      if (isSolid) {
        lat.rho[c] = 1.0;
        lat.ux[c] = 0.0;
        lat.uy[c] = 0.0;
        lat.curl[c] = 0.0;
        computeEquilibriumInto(lat.f, c * Q, 1.0, 0.0, 0.0);
      } else {
        const jitter = (rng.nextFloat() - 0.5) * 0.002 * u0;
        const initUx = u0;
        const initUy = modePerturb + jitter;
        lat.rho[c] = 1.0;
        lat.ux[c] = initUx;
        lat.uy[c] = initUy;
        lat.curl[c] = 0.0;
        computeEquilibriumInto(lat.f, c * Q, 1.0, initUx, initUy);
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

function createLattice(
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
    f: new Float32Array(cells * Q),
    fNext: new Float32Array(cells * Q),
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

function stepLatticeD2Q9(lat: LbmLattice, u0Raw: number, nuRaw: number): void {
  const u0 = clamp(u0Raw, 0.03, 0.16);
  const nu = clamp(nuRaw, 0.006, 0.12);
  const tau = 3.0 * nu + 0.5;
  const omega = 1.0 / tau;
  const oneMinusOmega = 1.0 - omega;

  const { width, height, f, fNext, solid, rho, ux, uy, curl } = lat;
  const totalCells = width * height;

  // Pass 1: Regularized D2Q9 BGK collision (Latt & Chopard second-order Hermite projection)
  for (let c = 0; c < totalCells; c += 1) {
    if ((solid[c] ?? 0) === 1) {
      continue;
    }
    const base = c * Q;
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
    const maxSpeed = 0.28;
    if (speedSq > maxSpeed * maxSpeed) {
      const scale = maxSpeed / Math.sqrt(speedSq);
      vx *= scale;
      vy *= scale;
    }

    const usq = 1.5 * (vx * vx + vy * vy);

    const feq0 = (4 / 9) * r * (1.0 - usq);
    const cu1 = vx;
    const feq1 = (1 / 9) * r * (1.0 + 3.0 * cu1 + 4.5 * cu1 * cu1 - usq);
    const cu2 = vy;
    const feq2 = (1 / 9) * r * (1.0 + 3.0 * cu2 + 4.5 * cu2 * cu2 - usq);
    const cu3 = -vx;
    const feq3 = (1 / 9) * r * (1.0 + 3.0 * cu3 + 4.5 * cu3 * cu3 - usq);
    const cu4 = -vy;
    const feq4 = (1 / 9) * r * (1.0 + 3.0 * cu4 + 4.5 * cu4 * cu4 - usq);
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

    const f1_0 = (-2 / 3) * (pxx + pyy);
    const f1_ew = (1 / 3) * pxx - (1 / 6) * pyy;
    const f1_ns = (-1 / 6) * pxx + (1 / 3) * pyy;
    const f1_diagPos = (1 / 12) * (pxx + pyy) + 0.25 * pxy;
    const f1_diagNeg = (1 / 12) * (pxx + pyy) - 0.25 * pxy;

    f[base] = feq0 + oneMinusOmega * f1_0;
    f[base + 1] = feq1 + oneMinusOmega * f1_ew;
    f[base + 2] = feq2 + oneMinusOmega * f1_ns;
    f[base + 3] = feq3 + oneMinusOmega * f1_ew;
    f[base + 4] = feq4 + oneMinusOmega * f1_ns;
    f[base + 5] = feq5 + oneMinusOmega * f1_diagPos;
    f[base + 6] = feq6 + oneMinusOmega * f1_diagNeg;
    f[base + 7] = feq7 + oneMinusOmega * f1_diagPos;
    f[base + 8] = feq8 + oneMinusOmega * f1_diagNeg;
  }

  // Pass 2: Push streaming + half-way bounce-back + Ladd momentum-exchange drag/lift
  fNext.fill(0.0);
  let forceX = 0.0;
  let forceY = 0.0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const c = y * width + x;
      if ((solid[c] ?? 0) === 1) {
        continue;
      }
      const base = c * Q;
      fNext[base] = (fNext[base] ?? 0) + (f[base] ?? 0);

      for (let q = 1; q < Q; q += 1) {
        const val = f[base + q] ?? 0;
        const cx = CX[q] ?? 0;
        const cy = CY[q] ?? 0;
        const nx = x + cx;
        const ny = y + cy;

        if (nx < 0 || nx >= width) {
          continue;
        }

        if (ny < 0 || ny >= height) {
          // Free-slip specular reflection off horizontal wind-tunnel ceiling and floor
          const reflQ = SPECULAR_Y[q] ?? q;
          const targetCell = y * width + nx;
          if ((solid[targetCell] ?? 0) === 1) {
            const oppQ = OPP[q] ?? q;
            fNext[base + oppQ] = (fNext[base + oppQ] ?? 0) + val;
            forceX += 2.0 * cx * val;
            forceY += 2.0 * cy * val;
          } else {
            const dstIdx = targetCell * Q + reflQ;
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
          const dstIdx = nCell * Q + q;
          fNext[dstIdx] = (fNext[dstIdx] ?? 0) + val;
        }
      }
    }
  }

  // Pass 3: Zou-He velocity inlet (x = 0) and non-reflecting pressure outlet (x = width - 1)
  for (let y = 0; y < height; y += 1) {
    const inCell = y * width;
    if ((solid[inCell] ?? 0) === 0) {
      const base = inCell * Q;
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
      computeEquilibriumInto(fNext, outCell * Q, 1.0, outUx, outUy);
    }
  }

  // Pass 4: Swap populations and compute macroscopic density, velocity, and curl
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
    const base = c * Q;
    const f0 = activeF[base] ?? 0;
    const f1 = activeF[base + 1] ?? 0;
    const f2 = activeF[base + 2] ?? 0;
    const f3 = activeF[base + 3] ?? 0;
    const f4 = activeF[base + 4] ?? 0;
    const f5 = activeF[base + 5] ?? 0;
    const f6 = activeF[base + 6] ?? 0;
    const f7 = activeF[base + 7] ?? 0;
    const f8 = activeF[base + 8] ?? 0;

    const r = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8;
    const safeR = r > 1e-6 ? r : 1.0;
    rho[c] = safeR;
    ux[c] = (f1 - f3 + f5 - f6 - f7 + f8) / safeR;
    uy[c] = (f2 - f4 + f5 + f6 - f7 - f8) / safeR;
    if (safeR < minRho) {
      minRho = safeR;
    }
    if (safeR > maxRho) {
      maxRho = safeR;
    }
  }

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const c = y * width + x;
      if ((solid[c] ?? 0) === 1) {
        curl[c] = 0.0;
        continue;
      }
      const duyDx = (uy[c + 1] ?? 0) - (uy[c - 1] ?? 0);
      const duxDy = (ux[c + width] ?? 0) - (ux[c - width] ?? 0);
      curl[c] = 0.5 * (duyDx - duxDy);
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

function syncObstacleMasks(state: WindTunnelState, u0: number): void {
  const fineCells = FINE_WIDTH * FINE_HEIGHT;
  for (let c = 0; c < fineCells; c += 1) {
    const prevSolid = state.fine.solid[c] ?? 0;
    const isBase = (state.baseSolid[c] ?? 0) === 1 && (state.erasedSolid[c] ?? 0) === 0;
    const isCustom = (state.customSolid[c] ?? 0) === 1;
    const nextSolid = isBase || isCustom ? 1 : 0;
    state.fine.solid[c] = nextSolid;

    if (prevSolid === 1 && nextSolid === 0) {
      state.fine.rho[c] = 1.0;
      state.fine.ux[c] = u0 * 0.5;
      state.fine.uy[c] = 0.0;
      computeEquilibriumInto(state.fine.f, c * Q, 1.0, u0 * 0.5, 0.0);
    } else if (prevSolid === 0 && nextSolid === 1) {
      state.fine.ux[c] = 0.0;
      state.fine.uy[c] = 0.0;
      state.fine.curl[c] = 0.0;
    }
  }

  // Staircase center-point sub-sampling onto 60 x 32 coarse grid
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
        computeEquilibriumInto(state.coarse.f, coarseIdx * Q, 1.0, u0 * 0.5, 0.0);
      } else if (prevCoarse === 0 && nextCoarse === 1) {
        state.coarse.ux[coarseIdx] = 0.0;
        state.coarse.uy[coarseIdx] = 0.0;
        state.coarse.curl[coarseIdx] = 0.0;
      }
    }
  }
}

function paintBrushAtCell(
  state: WindTunnelState,
  gx: number,
  gy: number,
  erase: boolean,
): void {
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
      if (erase) {
        state.customSolid[idx] = 0;
        state.erasedSolid[idx] = 1;
      } else {
        state.customSolid[idx] = 1;
        state.erasedSolid[idx] = 0;
      }
    }
  }
}

function paintSegment(
  state: WindTunnelState,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  erase: boolean,
): void {
  const steps = Math.max(1, Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)));
  for (let s = 0; s <= steps; s += 1) {
    const t = s / steps;
    const gx = Math.round(x0 + (x1 - x0) * t);
    const gy = Math.round(y0 + (y1 - y0) * t);
    paintBrushAtCell(state, gx, gy, erase);
  }
}

function divergingColor(normSigned: number): readonly [number, number, number] {
  // Maps [-1, 1] through deep ocean blue -> dark slate -> warm amber/coral
  const t = clamp(normSigned, -1.0, 1.0);
  if (t < 0.0) {
    const a = -t;
    const r = Math.round(16 + (14 - 16) * a);
    const g = Math.round(24 + (145 - 24) * a);
    const b = Math.round(39 + (235 - 39) * a);
    return [r, g, b];
  }
  const r = Math.round(16 + (249 - 16) * t);
  const g = Math.round(24 + (115 - 24) * t);
  const b = Math.round(39 + (42 - 39) * t);
  return [r, g, b];
}

function sequentialSpeedColor(normZeroOne: number): readonly [number, number, number] {
  // Perceptual scientific ramp: midnight -> teal -> emerald -> gold
  const t = clamp(normZeroOne, 0.0, 1.0);
  if (t < 0.35) {
    const u = t / 0.35;
    return [
      Math.round(11 + 12 * u),
      Math.round(18 + 98 * u),
      Math.round(38 + 112 * u),
    ];
  }
  if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    return [
      Math.round(23 + 38 * u),
      Math.round(116 + 88 * u),
      Math.round(150 - 20 * u),
    ];
  }
  const u = (t - 0.7) / 0.3;
  return [
    Math.round(61 + 190 * u),
    Math.round(204 + 28 * u),
    Math.round(130 - 75 * u),
  ];
}

function sampleVelocityBilinear(
  lat: LbmLattice,
  gx: number,
  gy: number,
): readonly [number, number] {
  const x = clamp(gx, 0, lat.width - 1.001);
  const y = clamp(gy, 0, lat.height - 1.001);
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const tx = x - x0;
  const ty = y - y0;
  const x1 = Math.min(lat.width - 1, x0 + 1);
  const y1 = Math.min(lat.height - 1, y0 + 1);

  const i00 = y0 * lat.width + x0;
  const i10 = y0 * lat.width + x1;
  const i01 = y1 * lat.width + x0;
  const i11 = y1 * lat.width + x1;

  const ux0 = (lat.ux[i00] ?? 0) * (1 - tx) + (lat.ux[i10] ?? 0) * tx;
  const ux1 = (lat.ux[i01] ?? 0) * (1 - tx) + (lat.ux[i11] ?? 0) * tx;
  const uy0 = (lat.uy[i00] ?? 0) * (1 - tx) + (lat.uy[i10] ?? 0) * tx;
  const uy1 = (lat.uy[i01] ?? 0) * (1 - tx) + (lat.uy[i11] ?? 0) * tx;

  return [ux0 * (1 - ty) + ux1 * ty, uy0 * (1 - ty) + uy1 * ty];
}

function getRankedShapes(
  state: WindTunnelState,
  gridKind: "fine" | "coarse",
): readonly { readonly shape: ShapePreset; readonly cd: number }[] {
  const entries = CANDIDATE_SHAPES.map((shape) => {
    const pair = state.benchmarks[shape];
    const cd = gridKind === "fine" ? pair.fine.dragCd : pair.coarse.dragCd;
    return { shape, cd };
  });
  entries.sort((a, b) => a.cd - b.cd);
  return entries;
}

function ensureShapeSynced(state: WindTunnelState, params: DeckParams): void {
  const targetShape = parseShapePreset(strParam(params, "shapePreset", "cylinder"));
  if (targetShape !== state.activeShape) {
    state.activeShape = targetShape;
    state.erasedSolid.fill(0);
    stampShapeOnMask(state.baseSolid, FINE_WIDTH, FINE_HEIGHT, targetShape);
    const u0 = numParam(params, "inflowSpeed", 0.09);
    syncObstacleMasks(state, u0);
  }
}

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

  createState(seed: number, params: DeckParams): WindTunnelState {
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
        coarse: createLattice(
          COARSE_WIDTH,
          COARSE_HEIGHT,
          COARSE_REF_DIAM,
          "airfoil",
          u0,
          seed + 12,
        ),
      },
      cylinder: {
        fine: createLattice(FINE_WIDTH, FINE_HEIGHT, FINE_REF_DIAM, "cylinder", u0, seed + 21),
        coarse: createLattice(
          COARSE_WIDTH,
          COARSE_HEIGHT,
          COARSE_REF_DIAM,
          "cylinder",
          u0,
          seed + 22,
        ),
      },
      "bluff-wedge": {
        fine: createLattice(
          FINE_WIDTH,
          FINE_HEIGHT,
          FINE_REF_DIAM,
          "bluff-wedge",
          u0,
          seed + 31,
        ),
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

    // Short initial warmup on the 3 reference benchmark pairs so shape ordering is immediately physical
    const coarseNu = Math.max(0.006, 0.5 * nu);
    for (const candidate of CANDIDATE_SHAPES) {
      const pair = benchmarks[candidate];
      for (let k = 0; k < 12; k += 1) {
        stepLatticeD2Q9(pair.fine, u0, nu);
        stepLatticeD2Q9(pair.fine, u0, nu);
        stepLatticeD2Q9(pair.coarse, u0, coarseNu);
      }
    }

    let offscreenCanvas: HTMLCanvasElement | null = null;
    let offscreenCtx: CanvasRenderingContext2D | null = null;
    let cachedImageData: ImageData | null = null;
    const isJsdom =
      typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
    if (typeof document !== "undefined" && !isJsdom) {
      offscreenCanvas = document.createElement("canvas");
      offscreenCanvas.width = FINE_WIDTH;
      offscreenCanvas.height = FINE_HEIGHT;
      offscreenCtx = offscreenCanvas.getContext("2d");
      if (offscreenCtx !== null) {
        cachedImageData = offscreenCtx.createImageData(FINE_WIDTH, FINE_HEIGHT);
      }
    }

    const rgbaBuffer =
      cachedImageData !== null
        ? cachedImageData.data
        : new Uint8ClampedArray(FINE_WIDTH * FINE_HEIGHT * 4);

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
      rgbaBuffer,
      offscreenCanvas,
      offscreenCtx,
      cachedImageData,
    };
    syncObstacleMasks(state, u0);
    return state;
  },

  step(state: WindTunnelState, params: DeckParams, substeps = 1): void {
    ensureShapeSynced(state, params);
    const u0 = numParam(params, "inflowSpeed", 0.09);
    const nu = numParam(params, "viscosity", 0.03);
    // Match Reynolds number Re = u0 * D / nu on the half-resolution 60x32 coarse grid
    const coarseNu = Math.max(0.006, 0.5 * nu);

    const outerLoops = Math.max(1, Math.floor(substeps));
    const lbmIterationsPerStep = 4;

    for (let s = 0; s < outerLoops; s += 1) {
      for (let iter = 0; iter < lbmIterationsPerStep; iter += 1) {
        stepLatticeD2Q9(state.fine, u0, nu);
      }
      for (let iter = 0; iter < 2; iter += 1) {
        stepLatticeD2Q9(state.coarse, u0, coarseNu);
      }

      // Advance one candidate shape benchmark pair per step to keep live comparison synced to sliders
      const candidate =
        CANDIDATE_SHAPES[state.benchmarkCursor % CANDIDATE_SHAPES.length] ?? "cylinder";
      state.benchmarkCursor = (state.benchmarkCursor + 1) % CANDIDATE_SHAPES.length;
      const pair = state.benchmarks[candidate];
      stepLatticeD2Q9(pair.fine, u0, nu);
      stepLatticeD2Q9(pair.fine, u0, nu);
      stepLatticeD2Q9(pair.coarse, u0, coarseNu);
    }
  },

  applyAction(state: WindTunnelState, actionId: string, params: DeckParams): void {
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
  },

  handlePointer(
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
    ensureShapeSynced(state, params);
    const gx = Math.floor(clamp(normX, 0.0, 0.999999) * FINE_WIDTH);
    const gy = Math.floor(clamp(normY, 0.0, 0.999999) * FINE_HEIGHT);
    const erase = boolParam(params, "brushErase", false);

    if (state.pointerActive) {
      paintSegment(state, state.lastPaintX, state.lastPaintY, gx, gy, erase);
    } else {
      paintBrushAtCell(state, gx, gy, erase);
      state.pointerActive = true;
    }
    state.lastPaintX = gx;
    state.lastPaintY = gy;

    const u0 = numParam(params, "inflowSpeed", 0.09);
    syncObstacleMasks(state, u0);
  },

  render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    state: WindTunnelState,
    params: DeckParams,
  ): void {
    ensureShapeSynced(state, params);
    const u0 = Math.max(0.02, numParam(params, "inflowSpeed", 0.09));
    const fieldMode = parseFieldMode(strParam(params, "fieldMode", "vorticity"));

    const { fine, rgbaBuffer } = state;
    const curlScale = Math.max(0.008, u0 * 0.42);
    const dynPressureScale = Math.max(0.002, 0.75 * u0 * u0);

    for (let y = 0; y < FINE_HEIGHT; y += 1) {
      for (let x = 0; x < FINE_WIDTH; x += 1) {
        const c = y * FINE_WIDTH + x;
        const p = c * 4;
        if ((fine.solid[c] ?? 0) === 1) {
          const isCustom = (state.customSolid[c] ?? 0) === 1;
          const leftFluid = x > 0 && (fine.solid[c - 1] ?? 0) === 0;
          const rightFluid = x < FINE_WIDTH - 1 && (fine.solid[c + 1] ?? 0) === 0;
          const upFluid = y > 0 && (fine.solid[c - FINE_WIDTH] ?? 0) === 0;
          const downFluid = y < FINE_HEIGHT - 1 && (fine.solid[c + FINE_WIDTH] ?? 0) === 0;
          const onRim = leftFluid || rightFluid || upFluid || downFluid;

          if (isCustom) {
            rgbaBuffer[p] = onRim ? 245 : 92;
            rgbaBuffer[p + 1] = onRim ? 168 : 74;
            rgbaBuffer[p + 2] = onRim ? 58 : 54;
          } else {
            rgbaBuffer[p] = onRim ? 155 : 44;
            rgbaBuffer[p + 1] = onRim ? 210 : 56;
            rgbaBuffer[p + 2] = onRim ? 245 : 74;
          }
          rgbaBuffer[p + 3] = 255;
          continue;
        }

        let rgb: readonly [number, number, number];
        if (fieldMode === "vorticity") {
          const w = fine.curl[c] ?? 0;
          rgb = divergingColor(w / curlScale);
        } else if (fieldMode === "speed") {
          const vx = fine.ux[c] ?? 0;
          const vy = fine.uy[c] ?? 0;
          const mag = Math.sqrt(vx * vx + vy * vy) / (u0 * 1.65);
          rgb = sequentialSpeedColor(mag);
        } else {
          const deltaP = ((fine.rho[c] ?? 1.0) - 1.0) / 3.0;
          rgb = divergingColor(deltaP / dynPressureScale);
        }

        rgbaBuffer[p] = rgb[0];
        rgbaBuffer[p + 1] = rgb[1];
        rgbaBuffer[p + 2] = rgb[2];
        rgbaBuffer[p + 3] = 255;
      }
    }

    const cellW = width / FINE_WIDTH;
    const cellH = height / FINE_HEIGHT;

    let blittedViaOffscreen = false;
    if (
      state.offscreenCanvas !== null &&
      state.offscreenCtx !== null &&
      state.cachedImageData !== null
    ) {
      state.offscreenCtx.putImageData(state.cachedImageData, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(state.offscreenCanvas, 0, 0, width, height);
      ctx.restore();
      blittedViaOffscreen = true;
    }

    if (!blittedViaOffscreen) {
      for (let y = 0; y < FINE_HEIGHT; y += 1) {
        for (let x = 0; x < FINE_WIDTH; x += 1) {
          const p = (y * FINE_WIDTH + x) * 4;
          const r = rgbaBuffer[p] ?? 0;
          const g = rgbaBuffer[p + 1] ?? 0;
          const b = rgbaBuffer[p + 2] ?? 0;
          ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
          ctx.fillRect(x * cellW, y * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    }

    // Integrate RK2 streamlines across the wind tunnel
    ctx.save();
    ctx.strokeStyle = "rgba(226, 242, 255, 0.28)";
    ctx.lineWidth = 1.25;
    const seedRows = [6, 12, 18, 24, 29, 35, 40, 46, 52, 58];
    for (const sy of seedRows) {
      let gx = 2.5;
      let gy = sy + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx * cellW, gy * cellH);
      for (let stepIdx = 0; stepIdx < 165; stepIdx += 1) {
        const cellX = Math.floor(gx);
        const cellY = Math.floor(gy);
        if (
          cellX < 0 ||
          cellX >= FINE_WIDTH - 1 ||
          cellY < 1 ||
          cellY >= FINE_HEIGHT - 1 ||
          (fine.solid[cellY * FINE_WIDTH + cellX] ?? 0) === 1
        ) {
          break;
        }
        const v1 = sampleVelocityBilinear(fine, gx, gy);
        const speed1 = Math.hypot(v1[0], v1[1]);
        if (speed1 < 1e-4) {
          break;
        }
        const ds = 0.8;
        const midX = gx + 0.5 * ds * (v1[0] / speed1);
        const midY = gy + 0.5 * ds * (v1[1] / speed1);
        const v2 = sampleVelocityBilinear(fine, midX, midY);
        const speed2 = Math.hypot(v2[0], v2[1]);
        if (speed2 < 1e-4) {
          break;
        }
        gx += ds * (v2[0] / speed2);
        gy += ds * (v2[1] / speed2);
        ctx.lineTo(gx * cellW, gy * cellH);
      }
      ctx.stroke();
    }

    // Sparse velocity vector arrows
    ctx.strokeStyle = "rgba(248, 250, 252, 0.42)";
    ctx.lineWidth = 1.05;
    for (let gy = 5; gy < FINE_HEIGHT - 4; gy += 8) {
      for (let gx = 6; gx < FINE_WIDTH - 4; gx += 10) {
        const c = gy * FINE_WIDTH + gx;
        if ((fine.solid[c] ?? 0) === 1) {
          continue;
        }
        const vx = fine.ux[c] ?? 0;
        const vy = fine.uy[c] ?? 0;
        const scale = 120.0;
        const sx = (gx + 0.5) * cellW;
        const sy = (gy + 0.5) * cellH;
        const dx = clamp(vx * scale, -18, 18);
        const dy = clamp(vy * scale, -18, 18);
        const len = Math.hypot(dx, dy);
        if (len < 1.5) {
          continue;
        }
        const ex = sx + dx;
        const ey = sy + dy;
        const uxNorm = dx / len;
        const uyNorm = dy / len;

        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 4 * uxNorm - 2.4 * uyNorm, ey - 4 * uyNorm + 2.4 * uxNorm);
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 4 * uxNorm + 2.4 * uyNorm, ey - 4 * uyNorm - 2.4 * uxNorm);
        ctx.stroke();
      }
    }

    // Compact legend & fine-vs-coarse sub-cell discretization comparison panel
    const panelW = 296;
    const panelH = 122;
    const panelX = width - panelW - 14;
    const panelY = 12;
    ctx.fillStyle = "rgba(9, 13, 24, 0.84)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 1;
    ctx.fillRect(panelX, panelY, panelW, panelH);
    ctx.strokeRect(panelX, panelY, panelW, panelH);

    const modeTitle =
      fieldMode === "vorticity"
        ? "Curl omega_z (-blue | +amber)"
        : fieldMode === "speed"
          ? "Speed |u| / u0 (0 -> 1.65)"
          : "Pressure Cp (-suction | +stagnation)";

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillText(modeTitle, panelX + 10, panelY + 18);

    // Draw mini colorbar strip
    const barX = panelX + 10;
    const barY = panelY + 25;
    const barW = panelW - 20;
    const barH = 8;
    const barSteps = 32;
    for (let i = 0; i < barSteps; i += 1) {
      const frac = i / (barSteps - 1);
      const rgb =
        fieldMode === "speed"
          ? sequentialSpeedColor(frac)
          : divergingColor(frac * 2.0 - 1.0);
      ctx.fillStyle = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
      const x0 = barX + (i / barSteps) * barW;
      ctx.fillRect(x0, barY, Math.ceil(barW / barSteps) + 1, barH);
    }

    const fineOrder = getRankedShapes(state, "fine");
    const coarseOrder = getRankedShapes(state, "coarse");
    const fineStr = fineOrder
      .map((item) => `${shapeDisplayLabel(item.shape)}(${item.cd.toFixed(2)})`)
      .join(" < ");
    const coarseStr = coarseOrder
      .map((item) => `${shapeDisplayLabel(item.shape)}(${item.cd.toFixed(2)})`)
      .join(" < ");
    const rankShifted = fineOrder.some(
      (item, idx) => item.shape !== coarseOrder[idx]?.shape,
    );

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillText("Sub-Cell Discretization Drag Ranking:", panelX + 10, panelY + 51);
    ctx.fillStyle = "#7dd3fc";
    ctx.fillText(`120x64: ${fineStr}`, panelX + 10, panelY + 69);
    ctx.fillStyle = rankShifted ? "#fbbf24" : "#cbd5e1";
    ctx.fillText(` 60x32: ${coarseStr}`, panelX + 10, panelY + 86);

    ctx.fillStyle = "#94a3b8";
    const brushText = boolParam(params, "brushErase", false)
      ? "Drag canvas: erase solid obstacle cells"
      : "Drag canvas: paint custom wind-tunnel walls";
    ctx.fillText(brushText, panelX + 10, panelY + 108);

    ctx.restore();
  },

  getMetrics(state: WindTunnelState, params: DeckParams): readonly DeckMetric[] {
    ensureShapeSynced(state, params);
    const u0 = clamp(numParam(params, "inflowSpeed", 0.09), 0.03, 0.16);
    const nu = clamp(numParam(params, "viscosity", 0.03), 0.006, 0.12);
    const reynolds = (u0 * FINE_REF_DIAM) / nu;

    const fineCd = state.fine.dragCd;
    const fineCl = state.fine.liftCl;
    const coarseCd = state.coarse.dragCd;
    const denom = Math.max(0.05, Math.abs(fineCd));
    const staircaseShiftPct = ((coarseCd - fineCd) / denom) * 100.0;

    const fineOrder = getRankedShapes(state, "fine");
    const coarseOrder = getRankedShapes(state, "coarse");
    const fineOrderText = fineOrder.map((e) => shapeDisplayLabel(e.shape)).join(" < ");
    const coarseOrderText = coarseOrder.map((e) => shapeDisplayLabel(e.shape)).join(" < ");
    const rankFlipped = fineOrder.some(
      (item, idx) => item.shape !== coarseOrder[idx]?.shape,
    );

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
