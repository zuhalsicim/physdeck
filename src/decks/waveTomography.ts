import { DeterministicRng } from "../core/prng.ts";
import type {
  DeckAction,
  DeckControl,
  DeckMetric,
  DeckParams,
  DeckPreset,
  MetricStatus,
  SimulationDeck,
} from "../core/types.ts";
import { numParam, strParam } from "../core/types.ts";

export const PHANTOM_SIZE = 48;
export const NUM_DETECTORS = 44;
export const MAX_ANGLES = 36;
export const MOROZOV_TAU = 1.02;
export const OPTICS_SIZE = 64;
const HISTORY_LIMIT = 90;

export type WaveLabMode = "tomography" | "phase-optics";
export type TargetPatternId = "ring-trap" | "twin-foci" | "crosshair";

interface SparseRadonMatrix {
  readonly numAngles: number;
  readonly numDetectors: number;
  readonly numRows: number;
  readonly rowOffsets: Int32Array;
  readonly colIndices: Int32Array;
  readonly values: Float64Array;
  readonly spectralNormSq: number;
}

export interface WaveTomographyState {
  seed: number;
  tomoIteration: number;
  opticsIteration: number;

  // Sparse-angle Radon tomography state (48 x 48)
  readonly xTrue: Float64Array;
  readonly xTrueNorm: number;
  readonly unitNoiseBank: Float64Array;
  radon: SparseRadonMatrix;
  sinogramClean: Float64Array;
  sinogramNoisy: Float64Array;
  readonly xRecon: Float64Array;
  readonly xPrev: Float64Array;
  readonly residualVec: Float64Array;
  readonly gradData: Float64Array;
  readonly gradReg: Float64Array;
  cachedNumAngles: number;
  cachedNoiseSigma: number;
  residualNorm: number;
  morozovFloor: number;
  relativeL2Error: number;
  psnrDb: number;
  minRelativeL2Error: number;
  readonly residualHistory: number[];
  readonly floorHistory: number[];
  readonly relErrorHistory: number[];

  // Diffractive wave-optics phase-mask shaper state (64 x 64)
  readonly pupilAmp: Float64Array;
  readonly phaseMask: Float64Array;
  readonly targetIntensity: Float64Array;
  readonly targetAmp: Float64Array;
  readonly focalIntensity: Float64Array;
  readonly workRe: Float64Array;
  readonly workIm: Float64Array;
  readonly scratch1dRe: Float64Array;
  readonly scratch1dIm: Float64Array;
  cachedTargetPattern: TargetPatternId;
  apertureEnergy: number;
  focalEnergy: number;
  focalCorrelation: number;
  targetEfficiency: number;
  readonly correlationHistory: number[];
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

function buildColorLut(stops: readonly (readonly [number, number, number])[]): readonly string[] {
  const lut: string[] = [];
  const segments = stops.length - 1;
  for (let i = 0; i < 256; i += 1) {
    const t = (i / 255) * segments;
    const idx = Math.min(segments - 1, Math.floor(t));
    const frac = t - idx;
    const c0 = stops[idx] ?? [0, 0, 0];
    const c1 = stops[idx + 1] ?? [255, 255, 255];
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * frac);
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * frac);
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * frac);
    lut.push(`rgb(${r},${g},${b})`);
  }
  return lut;
}

const INFERNO_LUT: readonly string[] = buildColorLut([
  [8, 11, 24],
  [54, 18, 92],
  [142, 35, 106],
  [218, 86, 48],
  [249, 178, 34],
  [252, 248, 182],
]);

const PHASE_CYCLIC_LUT: readonly string[] = buildColorLut([
  [54, 130, 214],
  [24, 42, 92],
  [136, 42, 118],
  [224, 126, 78],
  [238, 226, 198],
  [110, 192, 198],
  [54, 130, 214],
]);

function clampInt(val: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.round(val)));
}

function wrapPhasePi(angle: number): number {
  let a = (angle + Math.PI) % (2.0 * Math.PI);
  if (a < 0) {
    a += 2.0 * Math.PI;
  }
  return a - Math.PI;
}

function buildSheppLoganPhantom(size: number): Float64Array {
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

function vectorNorm2(vec: Float64Array): number {
  let acc = 0.0;
  for (const v of vec) {
    acc += v * v;
  }
  return Math.sqrt(acc);
}

function radonForward(mat: SparseRadonMatrix, x: Float64Array, out: Float64Array): void {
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

function radonTranspose(mat: SparseRadonMatrix, rVec: Float64Array, out: Float64Array): void {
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

function buildSparseRadonMatrix(size: number, numAngles: number, numDetectors: number): SparseRadonMatrix {
  const numRows = numAngles * numDetectors;
  const rowOffsets = new Int32Array(numRows + 1);
  const colsList: number[] = [];
  const valsList: number[] = [];

  const numMarchSteps = size * 2;
  const tMin = -1.35;
  const tMax = 1.35;
  const dt = (tMax - tMin) / numMarchSteps;
  const sSpan = 0.94;
  const pixelAccum = new Map<number, number>();

  let rowIdx = 0;
  for (let a = 0; a < numAngles; a += 1) {
    const theta = (a * Math.PI) / numAngles;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);

    for (let d = 0; d < numDetectors; d += 1) {
      const s =
        numDetectors > 1
          ? -sSpan + (2.0 * sSpan * d) / (numDetectors - 1)
          : 0.0;
      pixelAccum.clear();

      for (let step = 0; step < numMarchSteps; step += 1) {
        const t = tMin + (step + 0.5) * dt;
        const x = s * cosT - t * sinT;
        const y = s * sinT + t * cosT;
        if (x < -1.0 || x > 1.0 || y < -1.0 || y > 1.0) {
          continue;
        }
        const gf = ((x + 1.0) * 0.5) * size - 0.5;
        const rf = ((1.0 - y) * 0.5) * size - 0.5;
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
            const wx = dc === 0 ? 1.0 - fx : fx;
            const w = wx * wy * dt;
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

  // Estimate ||R||_2^2 deterministically with 12 power-method steps on R^T R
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

  return {
    ...tempMat,
    spectralNormSq: Math.max(1e-6, normSq),
  };
}

function computeTikhonovH1Grad(field: Float64Array, size: number, outGrad: Float64Array): void {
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

/**
 * Unitary 1D Cooley-Tukey Radix-2 FFT in place on Float64Array (length must be a power of two).
 * Applies 1 / sqrt(N) normalization on both forward and inverse passes so Parseval energy is exact.
 */
export function fft1dUnitaryInPlace(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  if (n <= 1) {
    return;
  }

  let j = 0;
  for (let i = 1; i < n; i += 1) {
    let bit = n >> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tmpRe = re[i] ?? 0;
      const tmpIm = im[i] ?? 0;
      re[i] = re[j] ?? 0;
      im[i] = im[j] ?? 0;
      re[j] = tmpRe;
      im[j] = tmpIm;
    }
  }

  const sign = inverse ? 1.0 : -1.0;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angle = (sign * 2.0 * Math.PI) / len;
    const wStepRe = Math.cos(angle);
    const wStepIm = Math.sin(angle);

    for (let start = 0; start < n; start += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let k = 0; k < half; k += 1) {
        const uIdx = start + k;
        const vIdx = uIdx + half;
        const uRe = re[uIdx] ?? 0;
        const uIm = im[uIdx] ?? 0;
        const vRe = re[vIdx] ?? 0;
        const vIm = im[vIdx] ?? 0;
        const tRe = vRe * wRe - vIm * wIm;
        const tIm = vRe * wIm + vIm * wRe;

        re[uIdx] = uRe + tRe;
        im[uIdx] = uIm + tIm;
        re[vIdx] = uRe - tRe;
        im[vIdx] = uIm - tIm;

        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }

  const scale = 1.0 / Math.sqrt(n);
  for (let i = 0; i < n; i += 1) {
    re[i] = (re[i] ?? 0) * scale;
    im[i] = (im[i] ?? 0) * scale;
  }
}

let fallbackScratchRe = new Float64Array(OPTICS_SIZE);
let fallbackScratchIm = new Float64Array(OPTICS_SIZE);

/**
 * Unitary 2D Cooley-Tukey Radix-2 FFT in place on a square size x size Float64Array buffer.
 */
export function fft2dUnitaryInPlace(
  re: Float64Array,
  im: Float64Array,
  size: number,
  inverse: boolean,
  scratchRe?: Float64Array,
  scratchIm?: Float64Array,
): void {
  if (scratchRe === undefined && fallbackScratchRe.length !== size) {
    fallbackScratchRe = new Float64Array(size);
  }
  if (scratchIm === undefined && fallbackScratchIm.length !== size) {
    fallbackScratchIm = new Float64Array(size);
  }
  const lineRe = scratchRe?.length === size ? scratchRe : fallbackScratchRe;
  const lineIm = scratchIm?.length === size ? scratchIm : fallbackScratchIm;

  for (let r = 0; r < size; r += 1) {
    const rowBase = r * size;
    for (let c = 0; c < size; c += 1) {
      lineRe[c] = re[rowBase + c] ?? 0;
      lineIm[c] = im[rowBase + c] ?? 0;
    }
    fft1dUnitaryInPlace(lineRe, lineIm, inverse);
    for (let c = 0; c < size; c += 1) {
      re[rowBase + c] = lineRe[c] ?? 0;
      im[rowBase + c] = lineIm[c] ?? 0;
    }
  }

  for (let c = 0; c < size; c += 1) {
    for (let r = 0; r < size; r += 1) {
      const idx = r * size + c;
      lineRe[r] = re[idx] ?? 0;
      lineIm[r] = im[idx] ?? 0;
    }
    fft1dUnitaryInPlace(lineRe, lineIm, inverse);
    for (let r = 0; r < size; r += 1) {
      const idx = r * size + c;
      re[idx] = lineRe[r] ?? 0;
      im[idx] = lineIm[r] ?? 0;
    }
  }
}

export function fftShift2dInPlace(re: Float64Array, im: Float64Array, size: number): void {
  const half = size >> 1;
  for (let r = 0; r < half; r += 1) {
    for (let c = 0; c < half; c += 1) {
      const idxA = r * size + c;
      const idxB = (r + half) * size + (c + half);
      const tmpRe1 = re[idxA] ?? 0;
      const tmpIm1 = im[idxA] ?? 0;
      re[idxA] = re[idxB] ?? 0;
      im[idxA] = im[idxB] ?? 0;
      re[idxB] = tmpRe1;
      im[idxB] = tmpIm1;

      const idxC = r * size + (c + half);
      const idxD = (r + half) * size + c;
      const tmpRe2 = re[idxC] ?? 0;
      const tmpIm2 = im[idxC] ?? 0;
      re[idxC] = re[idxD] ?? 0;
      im[idxC] = im[idxD] ?? 0;
      re[idxD] = tmpRe2;
      im[idxD] = tmpIm2;
    }
  }
}

export function computeComplexEnergy(re: Float64Array, im: Float64Array): number {
  let sum = 0.0;
  const n = re.length;
  for (let i = 0; i < n; i += 1) {
    const vr = re[i] ?? 0;
    const vi = im[i] ?? 0;
    sum += vr * vr + vi * vi;
  }
  return sum;
}

function buildPupilAmplitude(size: number): Float64Array {
  const pupil = new Float64Array(size * size);
  let energy = 0.0;
  for (let r = 0; r < size; r += 1) {
    const ny = (2.0 * (r + 0.5)) / size - 1.0;
    for (let c = 0; c < size; c += 1) {
      const nx = (2.0 * (c + 0.5)) / size - 1.0;
      const rad = Math.hypot(nx, ny);
      let amp = 0.0;
      if (rad <= 0.92) {
        const taper = rad > 0.8 ? 0.5 * (1.0 + Math.cos(((rad - 0.8) / 0.12) * Math.PI)) : 1.0;
        amp = Math.exp(-0.95 * rad * rad) * taper;
      }
      pupil[r * size + c] = amp;
      energy += amp * amp;
    }
  }
  const scale = energy > 0 ? 1.0 / Math.sqrt(energy) : 1.0;
  for (let i = 0; i < pupil.length; i += 1) {
    pupil[i] = (pupil[i] ?? 0) * scale;
  }
  return pupil;
}

function parseTargetPattern(raw: string): TargetPatternId {
  if (raw === "twin-foci" || raw === "crosshair") {
    return raw;
  }
  return "ring-trap";
}

function parseLabMode(raw: string): WaveLabMode {
  return raw === "phase-optics" ? "phase-optics" : "tomography";
}

function buildTargetFocalPattern(
  size: number,
  pattern: TargetPatternId,
  outIntensity: Float64Array,
  outAmp: Float64Array,
): void {
  const mid = size * 0.5;
  let total = 0.0;

  for (let r = 0; r < size; r += 1) {
    const dy = r - mid;
    for (let c = 0; c < size; c += 1) {
      const dx = c - mid;
      let val: number;

      if (pattern === "ring-trap") {
        const rad = Math.hypot(dx, dy);
        const dr = rad - 11.5;
        val = Math.exp(-(dr * dr) / (2.0 * 1.85 * 1.85));
      } else if (pattern === "twin-foci") {
        const d1Sq = (dx + 11.0) * (dx + 11.0) + dy * dy;
        const d2Sq = (dx - 11.0) * (dx - 11.0) + dy * dy;
        val = Math.exp(-d1Sq / (2.0 * 2.2 * 2.2)) + Math.exp(-d2Sq / (2.0 * 2.2 * 2.2));
      } else {
        const inCrossSpan = Math.max(Math.abs(dx), Math.abs(dy)) <= 16.5;
        const hBar = inCrossSpan ? Math.exp(-(dy * dy) / (2.0 * 1.35 * 1.35)) : 0.0;
        const vBar = inCrossSpan ? Math.exp(-(dx * dx) / (2.0 * 1.35 * 1.35)) : 0.0;
        const ring = Math.exp(-Math.pow(Math.hypot(dx, dy) - 16.5, 2) / (2.0 * 1.2 * 1.2)) * 0.45;
        val = Math.max(hBar, vBar) + ring;
      }

      outIntensity[r * size + c] = val;
      total += val;
    }
  }

  const invTotal = total > 0 ? 1.0 / total : 1.0;
  for (let i = 0; i < outIntensity.length; i += 1) {
    const normI = (outIntensity[i] ?? 0) * invTotal;
    outIntensity[i] = normI;
    outAmp[i] = Math.sqrt(normI);
  }
}

function pushBounded(arr: number[], value: number): void {
  arr.push(value);
  if (arr.length > HISTORY_LIMIT) {
    arr.shift();
  }
}

function updateTomographyTelemetry(state: WaveTomographyState, recordHistory: boolean): void {
  radonForward(state.radon, state.xRecon, state.residualVec);
  const m = state.radon.numRows;
  let resSq = 0.0;
  for (let i = 0; i < m; i += 1) {
    const diff = (state.residualVec[i] ?? 0) - (state.sinogramNoisy[i] ?? 0);
    state.residualVec[i] = diff;
    resSq += diff * diff;
  }
  state.residualNorm = Math.sqrt(resSq);
  state.morozovFloor = MOROZOV_TAU * Math.sqrt(m) * state.cachedNoiseSigma;

  const n = state.xTrue.length;
  let errSq = 0.0;
  for (let j = 0; j < n; j += 1) {
    const d = (state.xRecon[j] ?? 0) - (state.xTrue[j] ?? 0);
    errSq += d * d;
  }
  const mse = errSq / n;
  const relErr = state.xTrueNorm > 0 ? Math.sqrt(errSq) / state.xTrueNorm : 0.0;
  state.relativeL2Error = relErr;
  state.psnrDb = mse > 1e-12 ? 10.0 * Math.log10(1.0 / mse) : 99.0;
  if (state.tomoIteration > 0 && relErr < state.minRelativeL2Error) {
    state.minRelativeL2Error = relErr;
  }

  if (recordHistory) {
    pushBounded(state.residualHistory, state.residualNorm);
    pushBounded(state.floorHistory, state.morozovFloor);
    pushBounded(state.relErrorHistory, state.relativeL2Error);
  }
}

function rebuildSinogramAndResetRecon(
  state: WaveTomographyState,
  numAngles: number,
  noiseSigma: number,
): void {
  if (numAngles !== state.radon.numAngles) {
    state.radon = buildSparseRadonMatrix(PHANTOM_SIZE, numAngles, NUM_DETECTORS);
    state.sinogramClean = new Float64Array(state.radon.numRows);
    state.sinogramNoisy = new Float64Array(state.radon.numRows);
    radonForward(state.radon, state.xTrue, state.sinogramClean);
  }
  const m = state.radon.numRows;
  for (let i = 0; i < m; i += 1) {
    state.sinogramNoisy[i] = (state.sinogramClean[i] ?? 0) + noiseSigma * (state.unitNoiseBank[i] ?? 0);
  }
  state.cachedNumAngles = numAngles;
  state.cachedNoiseSigma = noiseSigma;
  state.xRecon.fill(0.0);
  state.xPrev.fill(0.0);
  state.residualVec.fill(0.0);
  state.tomoIteration = 0;
  state.minRelativeL2Error = 1.0;
  state.residualHistory.length = 0;
  state.floorHistory.length = 0;
  state.relErrorHistory.length = 0;
  updateTomographyTelemetry(state, true);
}

function evaluateFraunhoferField(state: WaveTomographyState, recordHistory: boolean): void {
  const n = OPTICS_SIZE * OPTICS_SIZE;
  for (let i = 0; i < n; i += 1) {
    const amp = state.pupilAmp[i] ?? 0;
    const phi = state.phaseMask[i] ?? 0;
    state.workRe[i] = amp * Math.cos(phi);
    state.workIm[i] = amp * Math.sin(phi);
  }
  state.apertureEnergy = computeComplexEnergy(state.workRe, state.workIm);

  fft2dUnitaryInPlace(
    state.workRe,
    state.workIm,
    OPTICS_SIZE,
    false,
    state.scratch1dRe,
    state.scratch1dIm,
  );
  fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);

  let focalE = 0.0;
  let dotIT = 0.0;
  let normISq = 0.0;
  let normTSq = 0.0;
  let roiEnergy = 0.0;

  for (let i = 0; i < n; i += 1) {
    const ur = state.workRe[i] ?? 0;
    const ui = state.workIm[i] ?? 0;
    const inten = ur * ur + ui * ui;
    state.focalIntensity[i] = inten;
    focalE += inten;

    const targ = state.targetIntensity[i] ?? 0;
    dotIT += inten * targ;
    normISq += inten * inten;
    normTSq += targ * targ;
    if (targ > 0.25 / n) {
      roiEnergy += inten;
    }
  }

  state.focalEnergy = focalE;
  const denom = Math.sqrt(normISq * normTSq);
  state.focalCorrelation = denom > 1e-15 ? dotIT / denom : 0.0;
  state.targetEfficiency = focalE > 1e-15 ? roiEnergy / focalE : 0.0;

  if (recordHistory) {
    pushBounded(state.correlationHistory, state.focalCorrelation);
  }
}

function seedPhaseMask(state: WaveTomographyState): void {
  const rng = new DeterministicRng((state.seed ^ 0x51a7e913) >>> 0);
  const n = OPTICS_SIZE * OPTICS_SIZE;
  for (let i = 0; i < n; i += 1) {
    state.phaseMask[i] = rng.nextRange(-Math.PI, Math.PI);
  }
  state.opticsIteration = 0;
  state.correlationHistory.length = 0;
  evaluateFraunhoferField(state, true);
}

function stepTomographySubstep(state: WaveTomographyState, regLambda: number): void {
  const lData = state.radon.spectralNormSq;
  const lambdaEff = Math.max(0.0, regLambda) * lData * 1.35;
  const lip = lData + 8.55 * lambdaEff;
  const alpha = 1.42 / lip;
  const beta = state.tomoIteration === 0 ? 0.0 : 0.58;
  const nPix = state.xRecon.length;

  for (let inner = 0; inner < 2; inner += 1) {
    radonForward(state.radon, state.xRecon, state.residualVec);
    const m = state.radon.numRows;
    for (let i = 0; i < m; i += 1) {
      state.residualVec[i] = (state.residualVec[i] ?? 0) - (state.sinogramNoisy[i] ?? 0);
    }
    radonTranspose(state.radon, state.residualVec, state.gradData);

    if (lambdaEff > 0.0) {
      computeTikhonovH1Grad(state.xRecon, PHANTOM_SIZE, state.gradReg);
    } else {
      state.gradReg.fill(0.0);
    }

    const mom = state.tomoIteration === 0 && inner === 0 ? 0.0 : beta;
    for (let j = 0; j < nPix; j += 1) {
      const cur = state.xRecon[j] ?? 0;
      const prev = state.xPrev[j] ?? 0;
      const grad = (state.gradData[j] ?? 0) + lambdaEff * (state.gradReg[j] ?? 0);
      const next = Math.max(-0.55, Math.min(1.55, cur - alpha * grad + mom * (cur - prev)));
      state.xPrev[j] = cur;
      state.xRecon[j] = next;
    }
  }

  state.tomoIteration += 1;
  updateTomographyTelemetry(state, true);
}

function stepOpticsSubstep(state: WaveTomographyState, phaseMix: number): void {
  const n = OPTICS_SIZE * OPTICS_SIZE;

  // Forward pupil -> Fraunhofer focal plane (already present in workRe/workIm or recomputed cleanly)
  for (let i = 0; i < n; i += 1) {
    const amp = state.pupilAmp[i] ?? 0;
    const phi = state.phaseMask[i] ?? 0;
    state.workRe[i] = amp * Math.cos(phi);
    state.workIm[i] = amp * Math.sin(phi);
  }
  fft2dUnitaryInPlace(
    state.workRe,
    state.workIm,
    OPTICS_SIZE,
    false,
    state.scratch1dRe,
    state.scratch1dIm,
  );
  fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);

  // Enforce target focal amplitude while retaining diffracted focal phase
  for (let i = 0; i < n; i += 1) {
    const ur = state.workRe[i] ?? 0;
    const ui = state.workIm[i] ?? 0;
    const mag = Math.hypot(ur, ui);
    const tAmp = state.targetAmp[i] ?? 0;
    if (mag > 1e-14) {
      const scale = tAmp / mag;
      state.workRe[i] = ur * scale;
      state.workIm[i] = ui * scale;
    } else {
      state.workRe[i] = tAmp;
      state.workIm[i] = 0.0;
    }
  }

  // Inverse Fraunhofer propagation back to aperture pupil plane
  fftShift2dInPlace(state.workRe, state.workIm, OPTICS_SIZE);
  fft2dUnitaryInPlace(
    state.workRe,
    state.workIm,
    OPTICS_SIZE,
    true,
    state.scratch1dRe,
    state.scratch1dIm,
  );

  const gain = Math.max(0.1, Math.min(1.0, phaseMix));
  for (let i = 0; i < n; i += 1) {
    const gsPhi = Math.atan2(state.workIm[i] ?? 0, state.workRe[i] ?? 0);
    const curPhi = state.phaseMask[i] ?? 0;
    const delta = Math.atan2(Math.sin(gsPhi - curPhi), Math.cos(gsPhi - curPhi));
    state.phaseMask[i] = wrapPhasePi(curPhi + gain * delta);
  }

  state.opticsIteration += 1;
  evaluateFraunhoferField(state, true);
}

function morozovMetricStatus(state: WaveTomographyState): MetricStatus {
  if (state.cachedNoiseSigma <= 1e-9 || state.morozovFloor <= 1e-12) {
    return "ok";
  }
  if (state.residualNorm < state.morozovFloor) {
    return "alarm";
  }
  if (state.residualNorm > 2.6 * state.morozovFloor) {
    return "warn";
  }
  return "ok";
}

function drawScalarGrid(
  ctx: CanvasRenderingContext2D,
  field: Float64Array,
  cols: number,
  rows: number,
  px: number,
  py: number,
  pw: number,
  ph: number,
  minVal: number,
  maxVal: number,
  lut: readonly string[],
): void {
  const span = Math.max(1e-12, maxVal - minVal);
  const cellW = pw / cols;
  const cellH = ph / rows;

  for (let r = 0; r < rows; r += 1) {
    const y0 = Math.floor(py + r * cellH);
    const y1 = Math.ceil(py + (r + 1) * cellH);
    const rowBase = r * cols;
    for (let c = 0; c < cols; c += 1) {
      const v = field[rowBase + c] ?? 0;
      const norm = Math.max(0.0, Math.min(1.0, (v - minVal) / span));
      const cIdx = Math.min(255, Math.floor(norm * 255));
      ctx.fillStyle = lut[cIdx] ?? "rgb(0,0,0)";
      const x0 = Math.floor(px + c * cellW);
      const x1 = Math.ceil(px + (c + 1) * cellW);
      ctx.fillRect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
    }
  }
}

function drawPanelFrame(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  title: string,
  subtitle: string,
): void {
  ctx.fillStyle = "#0d1420";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "#24344d";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 13px Inter, Segoe UI, sans-serif";
  ctx.fillText(title, x + 12, y + 20);

  ctx.fillStyle = "#93a6c2";
  ctx.font = "11px JetBrains Mono, Consolas, monospace";
  ctx.fillText(subtitle, x + 12, y + 36);
}

function measureMonoTextWidth(ctx: CanvasRenderingContext2D, text: string): number {
  if (typeof ctx.measureText === "function") {
    return ctx.measureText(text).width;
  }
  return text.length * 6.1;
}

function drawMiniVisualKey(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  lut: readonly string[],
  lowLabel: string,
  highLabel: string,
  lines: readonly string[],
): void {
  ctx.fillStyle = "#080d15";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "#1f2e45";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const barX = x + 10;
  const barY = y + 10;
  const barW = Math.max(40, w - 20);
  const barH = 9;
  const steps = 32;
  for (let i = 0; i < steps; i += 1) {
    const cIdx = Math.min(255, Math.round((i / (steps - 1)) * 255));
    ctx.fillStyle = lut[cIdx] ?? "rgb(0,0,0)";
    const sx = barX + (i / steps) * barW;
    ctx.fillRect(sx, barY, Math.ceil(barW / steps) + 1, barH);
  }

  ctx.font = "10px JetBrains Mono, Consolas, monospace";
  ctx.fillStyle = "#8cc4ff";
  ctx.fillText(lowLabel, barX, barY + 21);
  const hiW = measureMonoTextWidth(ctx, highLabel);
  ctx.fillText(highLabel, Math.max(barX + 80, barX + barW - hiW), barY + 21);

  ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line === undefined) {
      continue;
    }
    ctx.fillStyle = i === lines.length - 1 ? "#7dd3fc" : "#b8c7dc";
    ctx.fillText(line, barX, barY + 40 + i * 16);
  }
}
function drawConvergenceChart(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  state: WaveTomographyState,
  mode: WaveLabMode,
): void {
  ctx.fillStyle = "#080d15";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "#1f2e45";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  if (mode === "tomography") {
    const resHist = state.residualHistory;
    const errHist = state.relErrorHistory;
    let maxRes = Math.max(state.morozovFloor * 1.4, 0.1);
    for (const r of resHist) {
      if (r > maxRes) {
        maxRes = r;
      }
    }

    const padL = 10;
    const padR = 10;
    const padT = 22;
    const padB = 18;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const px = x + padL;
    const py = y + padT;

    // Morozov noise floor line
    const floorY = py + plotH * (1.0 - Math.min(1.0, state.morozovFloor / maxRes));
    ctx.strokeStyle = "#fbbd23";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(px, floorY);
    ctx.lineTo(px + plotW, floorY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Residual ||R x - y||_2 curve
    if (resHist.length > 1) {
      ctx.strokeStyle = state.residualNorm < state.morozovFloor ? "#f87272" : "#4da3ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < resHist.length; i += 1) {
        const vx = px + (i / (resHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.min(1.0, (resHist[i] ?? 0) / maxRes));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    // True phantom relative L2 error curve
    if (errHist.length > 1) {
      ctx.strokeStyle = "#36d399";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < errHist.length; i += 1) {
        const vx = px + (i / (errHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.min(1.0, (errHist[i] ?? 0) / 1.15));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    const resStr = `Res:${state.residualNorm.toFixed(2)}`;
    const flrStr = `Floor:${state.morozovFloor.toFixed(2)}`;
    const errStr = `RelErr:${(state.relativeL2Error * 100).toFixed(1)}%`;

    ctx.fillStyle = state.residualNorm < state.morozovFloor ? "#f87272" : "#8cc4ff";
    ctx.fillText(resStr, x + 8, y + 14);
    ctx.fillStyle = "#fbbd23";
    ctx.fillText(flrStr, x + Math.floor(w * 0.34), y + 14);
    ctx.fillStyle = "#36d399";
    const errW = measureMonoTextWidth(ctx, errStr);
    ctx.fillText(errStr, Math.max(x + 150, x + w - 8 - errW), y + 14);

    ctx.fillStyle = "#93a6c2";
    const statusNote =
      state.residualNorm < state.morozovFloor && state.cachedNoiseSigma > 0
        ? "OVERFITTING NOISE (< MOROZOV FLOOR)"
        : "Blue: Residual | Yellow: Noise Floor";
    ctx.fillText(statusNote, x + 8, y + h - 5);
  } else {
    const corrHist = state.correlationHistory;
    const padL = 10;
    const padR = 10;
    const padT = 22;
    const padB = 18;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const px = x + padL;
    const py = y + padT;

    ctx.strokeStyle = "#36d399";
    ctx.lineWidth = 2;
    if (corrHist.length > 1) {
      ctx.beginPath();
      for (let i = 0; i < corrHist.length; i += 1) {
        const vx = px + (i / (corrHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.max(0.0, Math.min(1.0, corrHist[i] ?? 0)));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    const corrStr = `Focal Corr:${(state.focalCorrelation * 100).toFixed(1)}%`;
    const energyStr = `Parseval E:${state.focalEnergy.toFixed(4)}`;
    ctx.fillStyle = "#36d399";
    ctx.fillText(corrStr, x + 8, y + 14);
    ctx.fillStyle = "#8cc4ff";
    const energyW = measureMonoTextWidth(ctx, energyStr);
    ctx.fillText(energyStr, Math.max(x + 135, x + w - 8 - energyW), y + 14);
    ctx.fillStyle = "#93a6c2";
    ctx.fillText("Drag Panel 1 to paint phase aberrations", x + 8, y + h - 5);
  }
}

const WAVE_TOMOGRAPHY_WGSL = `
struct TomoOpticsParams {
  grid_size: u32,
  num_angles: u32,
  num_detectors: u32,
  reg_lambda: f32,
  step_alpha: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: TomoOpticsParams;
@group(0) @binding(1) var<storage, read> sinogram_residual: array<f32>;
@group(0) @binding(2) var<storage, read> recon_curr: array<f32>;
@group(0) @binding(3) var<storage, read_write> recon_next: array<f32>;
@group(0) @binding(4) var<storage, read> pupil_amp_phase: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> aperture_field: array<vec2<f32>>;

@compute @workgroup_size(8, 8, 1)
fn radon_sirt_backproject(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.grid_size;
  if (gid.x >= n || gid.y >= n) {
    return;
  }
  let idx = gid.y * n + gid.x;
  let xf = (2.0 * (f32(gid.x) + 0.5)) / f32(n) - 1.0;
  let yf = 1.0 - (2.0 * (f32(gid.y) + 0.5)) / f32(n);

  var backproj: f32 = 0.0;
  let safe_dets = max(params.num_detectors, 2u);
  let safe_angles = max(params.num_angles, 1u);
  let det_max = f32(safe_dets - 1u);
  for (var a: u32 = 0u; a < safe_angles; a = a + 1u) {
    let theta = (f32(a) * 3.14159265) / f32(safe_angles);
    let s = xf * cos(theta) + yf * sin(theta);
    let df = ((s + 0.94) / 1.88) * det_max;
    if (df >= 0.0 && df < det_max) {
      let d0 = u32(floor(df));
      let frac = df - f32(d0);
      let base = a * safe_dets + d0;
      let r0 = sinogram_residual[base];
      let r1 = sinogram_residual[base + 1u];
      backproj = backproj + ((1.0 - frac) * r0 + frac * r1) * (2.7 / f32(n * 2u));
    }
  }

  let xl = select(gid.x, gid.x - 1u, gid.x > 0u);
  let xr = select(gid.x, gid.x + 1u, gid.x + 1u < n);
  let yu = select(gid.y, gid.y - 1u, gid.y > 0u);
  let yd = select(gid.y, gid.y + 1u, gid.y + 1u < n);
  let center = recon_curr[idx];
  let neg_lap = 4.0 * center
    - recon_curr[yu * n + gid.x]
    - recon_curr[yd * n + gid.x]
    - recon_curr[gid.y * n + xl]
    - recon_curr[gid.y * n + xr];

  let grad = backproj + params.reg_lambda * neg_lap;
  recon_next[idx] = clamp(center - params.step_alpha * grad, -0.55, 1.55);
}

@compute @workgroup_size(8, 8, 1)
fn build_aperture_wavefront(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = 64u;
  if (gid.x >= m || gid.y >= m) {
    return;
  }
  let idx = gid.y * m + gid.x;
  let ap = pupil_amp_phase[idx];
  aperture_field[idx] = vec2<f32>(ap.x * cos(ap.y), ap.x * sin(ap.y));
}
`;

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "select",
    key: "labMode",
    label: "Inverse Problem Workbench",
    options: [
      { value: "tomography", label: "Sparse Radon Tomography (Morozov)" },
      { value: "phase-optics", label: "Wave-Optics Phase-Mask Shaper (2D FFT)" },
    ],
  },
  {
    kind: "slider",
    key: "numAngles",
    label: "Sparse Projection Angles",
    min: 4,
    max: 36,
    step: 1,
    unit: "views",
  },
  {
    kind: "slider",
    key: "noiseSigma",
    label: "Detector Noise (sigma)",
    min: 0.0,
    max: 0.2,
    step: 0.005,
  },
  {
    kind: "slider",
    key: "regLambda",
    label: "Regularization Weight (lambda)",
    min: 0.0,
    max: 0.25,
    step: 0.005,
  },
  {
    kind: "select",
    key: "targetPattern",
    label: "Target Focal Pattern (Optics)",
    options: [
      { value: "ring-trap", label: "Optical Vortex Ring Trap" },
      { value: "twin-foci", label: "Twin-Foci Optical Tweezers" },
      { value: "crosshair", label: "Diffractive Alignment Crosshair" },
    ],
  },
  {
    kind: "slider",
    key: "phaseMix",
    label: "Phase Update Gain (Optics)",
    min: 0.2,
    max: 1.0,
    step: 0.05,
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "restart-solver", label: "Restart Iterative Solver" },
  { id: "overfit-demo", label: "Trigger Noise Overfitting (Lambda=0)" },
  { id: "morozov-sweetspot", label: "Set Morozov Balanced Regularization" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "morozov-balanced",
    label: "Morozov Balanced CT (14 Views)",
    params: {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    },
  },
  {
    id: "noise-overfitting",
    label: "Unregularized Noise Overfitting",
    params: {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.12,
      regLambda: 0.0,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    },
  },
  {
    id: "fraunhofer-ring",
    label: "2D FFT Vortex Ring Trap",
    params: {
      labMode: "phase-optics",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.9,
    },
  },
  {
    id: "fraunhofer-tweezers",
    label: "Twin-Foci Optical Tweezers",
    params: {
      labMode: "phase-optics",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "twin-foci",
      phaseMix: 0.9,
    },
  },
];

export const waveTomographyDeck: SimulationDeck<WaveTomographyState> = {
  id: "wave-tomography",
  shortLabel: "5. Wave Optics & Tomography",
  title: "Sparse Radon Tomography & 2D FFT Phase-Mask Optics",
  domain: "Computational Imaging & Inverse Problems",
  summary:
    "Reconstructs a 48x48 phantom from noisy sparse-angle Radon projections relative to the Morozov noise floor, and shapes a 64x64 diffractive aperture phase mask through a unitary 2D Radix-2 FFT Fraunhofer propagator.",
  quickGuide: {
    howToPlay:
      "Click Trigger Noise Overfitting (Lambda=0) to watch an unregularized reconstruction fit detector noise, then click Set Morozov Balanced Regularization. Switch the workbench dropdown to Wave-Optics mode and drag Panel 1 to paint phase perturbations.",
    whatToWatch:
      "In tomography mode, once the blue residual curve drops below the dashed Morozov noise floor, further iterations fit detector noise and true phantom error climbs. In optics mode, phase updates reshape focal intensity while preserving unitary Parseval energy.",
  },
  unifiedRepos: ["differentiable-optics", "sparse-tomography-lab", "inverse-uq-bench"],
  invariantFormula:
    "Morozov Floor: ||R x - y||_2 >= tau * sqrt(m) * sigma (tau = 1.02) | Unitary 2D FFT Parseval: sum |u(x,y)|^2 == sum |U(kx,ky)|^2",
  wgslComputeSource: WAVE_TOMOGRAPHY_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
      targetPattern: "ring-trap",
      phaseMix: 0.85,
    };
  },

  createState(seed: number, params: DeckParams): WaveTomographyState {
    const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);
    const noiseSigma = Math.max(0.0, numParam(params, "noiseSigma", 0.04));
    const targetPattern = parseTargetPattern(strParam(params, "targetPattern", "ring-trap"));

    const xTrue = buildSheppLoganPhantom(PHANTOM_SIZE);
    const xTrueNorm = vectorNorm2(xTrue);

    const rng = new DeterministicRng(seed);
    const unitNoiseBank = new Float64Array(MAX_ANGLES * NUM_DETECTORS);
    for (let i = 0; i < unitNoiseBank.length; i += 1) {
      unitNoiseBank[i] = rng.nextGaussian();
    }

    const radon = buildSparseRadonMatrix(PHANTOM_SIZE, numAngles, NUM_DETECTORS);
    const sinogramClean = new Float64Array(radon.numRows);
    const sinogramNoisy = new Float64Array(radon.numRows);
    radonForward(radon, xTrue, sinogramClean);
    for (let i = 0; i < radon.numRows; i += 1) {
      sinogramNoisy[i] = (sinogramClean[i] ?? 0) + noiseSigma * (unitNoiseBank[i] ?? 0);
    }

    const pupilAmp = buildPupilAmplitude(OPTICS_SIZE);
    const targetIntensity = new Float64Array(OPTICS_SIZE * OPTICS_SIZE);
    const targetAmp = new Float64Array(OPTICS_SIZE * OPTICS_SIZE);
    buildTargetFocalPattern(OPTICS_SIZE, targetPattern, targetIntensity, targetAmp);

    const state: WaveTomographyState = {
      seed,
      tomoIteration: 0,
      opticsIteration: 0,
      xTrue,
      xTrueNorm,
      unitNoiseBank,
      radon,
      sinogramClean,
      sinogramNoisy,
      xRecon: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
      xPrev: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
      residualVec: new Float64Array(MAX_ANGLES * NUM_DETECTORS),
      gradData: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
      gradReg: new Float64Array(PHANTOM_SIZE * PHANTOM_SIZE),
      cachedNumAngles: numAngles,
      cachedNoiseSigma: noiseSigma,
      residualNorm: 0.0,
      morozovFloor: 0.0,
      relativeL2Error: 1.0,
      psnrDb: 0.0,
      minRelativeL2Error: 1.0,
      residualHistory: [],
      floorHistory: [],
      relErrorHistory: [],

      pupilAmp,
      phaseMask: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
      targetIntensity,
      targetAmp,
      focalIntensity: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
      workRe: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
      workIm: new Float64Array(OPTICS_SIZE * OPTICS_SIZE),
      scratch1dRe: new Float64Array(OPTICS_SIZE),
      scratch1dIm: new Float64Array(OPTICS_SIZE),
      cachedTargetPattern: targetPattern,
      apertureEnergy: 1.0,
      focalEnergy: 1.0,
      focalCorrelation: 0.0,
      targetEfficiency: 0.0,
      correlationHistory: [],
    };

    updateTomographyTelemetry(state, true);
    seedPhaseMask(state);
    return state;
  },

  step(state: WaveTomographyState, params: DeckParams, substeps = 1): void {
    const mode = parseLabMode(strParam(params, "labMode", "tomography"));
    const steps = Math.max(1, Math.round(substeps));

    if (mode === "tomography") {
      const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);
      const noiseSigma = Math.max(0.0, numParam(params, "noiseSigma", 0.04));
      const regLambda = Math.max(0.0, numParam(params, "regLambda", 0.04));

      if (
        numAngles !== state.cachedNumAngles ||
        Math.abs(noiseSigma - state.cachedNoiseSigma) > 1e-12
      ) {
        rebuildSinogramAndResetRecon(state, numAngles, noiseSigma);
      }

      for (let s = 0; s < steps; s += 1) {
        stepTomographySubstep(state, regLambda);
      }
    } else {
      const targetPattern = parseTargetPattern(strParam(params, "targetPattern", "ring-trap"));
      const phaseMix = numParam(params, "phaseMix", 0.85);

      if (targetPattern !== state.cachedTargetPattern) {
        buildTargetFocalPattern(OPTICS_SIZE, targetPattern, state.targetIntensity, state.targetAmp);
        state.cachedTargetPattern = targetPattern;
        evaluateFraunhoferField(state, false);
      }

      for (let s = 0; s < steps; s += 1) {
        stepOpticsSubstep(state, phaseMix);
      }
    }
  },

  applyAction(state: WaveTomographyState, actionId: string, params: DeckParams): void {
    const mode = parseLabMode(strParam(params, "labMode", "tomography"));
    const numAngles = clampInt(numParam(params, "numAngles", 14), 4, MAX_ANGLES);

    if (actionId === "restart-solver") {
      if (mode === "tomography") {
        const noiseSigma = Math.max(0.0, numParam(params, "noiseSigma", 0.04));
        rebuildSinogramAndResetRecon(state, numAngles, noiseSigma);
      } else {
        seedPhaseMask(state);
      }
    } else if (actionId === "overfit-demo") {
      params.labMode = "tomography";
      params.regLambda = 0.0;
      const curSigma = numParam(params, "noiseSigma", 0.04);
      const demoSigma = curSigma < 0.08 ? 0.12 : curSigma;
      params.noiseSigma = demoSigma;
      rebuildSinogramAndResetRecon(state, numAngles, demoSigma);
    } else if (actionId === "morozov-sweetspot") {
      params.labMode = "tomography";
      const sigma = Math.max(0.005, numParam(params, "noiseSigma", 0.04));
      const balancedLambda = Math.min(0.25, Math.max(0.03, Number((1.85 * sigma).toFixed(3))));
      params.regLambda = balancedLambda;
      rebuildSinogramAndResetRecon(state, numAngles, sigma);
    }
  },

  handlePointer(
    state: WaveTomographyState,
    normX: number,
    normY: number,
    isPressed: boolean,
    params: DeckParams,
  ): void {
    if (!isPressed) {
      return;
    }
    // Rendered square bounds inside 960 x 540 stage:
    // Panel 1 X in [27, 301], Panel 3 X in [659, 933], Square Y in [62, 336] (274 x 274 px)
    const sqY0 = 62.0 / 540.0;
    const sqYSpan = 274.0 / 540.0;
    if (normY < sqY0 - 0.015 || normY > sqY0 + sqYSpan + 0.015) {
      return;
    }
    const localY = Math.max(0.0, Math.min(1.0, (normY - sqY0) / sqYSpan));
    const mode = parseLabMode(strParam(params, "labMode", "tomography"));

    const p1X0 = 27.0 / 960.0;
    const p3X0 = 659.0 / 960.0;
    const sqXSpan = 274.0 / 960.0;

    if (mode === "phase-optics") {
      if (normX > p1X0 + sqXSpan + 0.02) {
        return;
      }
      const localX = Math.max(0.0, Math.min(1.0, (normX - p1X0) / sqXSpan));
      const cx = Math.max(0.0, Math.min(OPTICS_SIZE - 1, localX * OPTICS_SIZE - 0.5));
      const cy = Math.max(0.0, Math.min(OPTICS_SIZE - 1, localY * OPTICS_SIZE - 0.5));
      const radiusSq = 20.0;

      for (let r = 0; r < OPTICS_SIZE; r += 1) {
        const dy = r - cy;
        for (let c = 0; c < OPTICS_SIZE; c += 1) {
          const dx = c - cx;
          const distSq = dx * dx + dy * dy;
          if (distSq <= 64.0) {
            const idx = r * OPTICS_SIZE + c;
            const kick = 1.45 * Math.exp(-distSq / (2.0 * radiusSq));
            state.phaseMask[idx] = wrapPhasePi((state.phaseMask[idx] ?? 0) + kick);
          }
        }
      }
      evaluateFraunhoferField(state, false);
    } else {
      let localX: number;
      if (normX <= p1X0 + sqXSpan + 0.02) {
        localX = Math.max(0.0, Math.min(1.0, (normX - p1X0) / sqXSpan));
      } else if (normX >= p3X0 - 0.02) {
        localX = Math.max(0.0, Math.min(1.0, (normX - p3X0) / sqXSpan));
      } else {
        return;
      }
      const cx = Math.max(0.0, Math.min(PHANTOM_SIZE - 1, localX * PHANTOM_SIZE - 0.5));
      const cy = Math.max(0.0, Math.min(PHANTOM_SIZE - 1, localY * PHANTOM_SIZE - 0.5));
      for (let r = 0; r < PHANTOM_SIZE; r += 1) {
        const dy = r - cy;
        for (let c = 0; c < PHANTOM_SIZE; c += 1) {
          const dx = c - cx;
          const distSq = dx * dx + dy * dy;
          if (distSq <= 25.0) {
            const idx = r * PHANTOM_SIZE + c;
            const bump = 0.25 * Math.exp(-distSq / 8.0);
            state.xRecon[idx] = Math.min(1.55, (state.xRecon[idx] ?? 0) + bump);
          }
        }
      }
      updateTomographyTelemetry(state, false);
    }
  },

  render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    state: WaveTomographyState,
    params: DeckParams,
  ): void {
    const mode = parseLabMode(strParam(params, "labMode", "tomography"));

    ctx.fillStyle = "#06090f";
    ctx.fillRect(0, 0, width, height);

    const margin = 12;
    const gap = 12;
    const panelW = Math.floor((width - margin * 2 - gap * 2) / 3);
    const panelH = height - margin * 2;
    const p1x = margin;
    const p2x = margin + panelW + gap;
    const p3x = margin + (panelW + gap) * 2;
    const py = margin;

    const innerPad = 12;
    const headerH = 46;
    const squareBox = Math.min(panelW - innerPad * 2, Math.floor((panelH - headerH - 28) * 0.62));
    const squareOffsetX = Math.floor((panelW - squareBox) * 0.5);
    const keyY = py + headerH + squareBox + 14;
    const keyH = Math.max(80, py + panelH - keyY - 10);

    if (mode === "tomography") {
      drawPanelFrame(
        ctx,
        p1x,
        py,
        panelW,
        panelH,
        "1. Ground Truth Phantom x_true",
        `Shepp-Logan ${PHANTOM_SIZE}x${PHANTOM_SIZE} | ||x||_2 = ${state.xTrueNorm.toFixed(2)}`,
      );
      drawScalarGrid(
        ctx,
        state.xTrue,
        PHANTOM_SIZE,
        PHANTOM_SIZE,
        p1x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        0.0,
        1.0,
        INFERNO_LUT,
      );
      drawMiniVisualKey(
        ctx,
        p1x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        INFERNO_LUT,
        "0.0 Air/Void",
        "1.0 Dense Bone",
        [
          "True slice inside the CT scanner.",
          "Hidden from solver; scores RelErr.",
          "Drag Panel 1 or 3 to add recon artifact.",
        ],
      );

      let maxSino = 0.5;
      for (let i = 0; i < state.radon.numRows; i += 1) {
        const v = state.sinogramNoisy[i] ?? 0;
        if (v > maxSino) {
          maxSino = v;
        }
      }
      drawPanelFrame(
        ctx,
        p2x,
        py,
        panelW,
        panelH,
        "2. Noisy Sparse Sinogram y = R x + eta",
        `${state.radon.numAngles} views x ${NUM_DETECTORS} bins | sigma=${state.cachedNoiseSigma.toFixed(3)}`,
      );
      drawScalarGrid(
        ctx,
        state.sinogramNoisy,
        NUM_DETECTORS,
        state.radon.numAngles,
        p2x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        -0.1,
        maxSino,
        INFERNO_LUT,
      );
      drawMiniVisualKey(
        ctx,
        p2x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        INFERNO_LUT,
        "Low Ray Sum",
        `Max=${maxSino.toFixed(1)}`,
        [
          `Each row = 1 X-ray angle (${state.radon.numAngles} views).`,
          `m=${state.radon.numRows} noisy rays vs 2,304 px.`,
          "Morozov Floor = expected noise norm.",
        ],
      );

      const regLambda = numParam(params, "regLambda", 0.04);
      drawPanelFrame(
        ctx,
        p3x,
        py,
        panelW,
        panelH,
        "3. Reconstruction & Morozov Curve",
        `Iter ${state.tomoIteration} | lambda=${regLambda.toFixed(3)} | PSNR=${state.psnrDb.toFixed(1)} dB`,
      );
      drawScalarGrid(
        ctx,
        state.xRecon,
        PHANTOM_SIZE,
        PHANTOM_SIZE,
        p3x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        0.0,
        1.05,
        INFERNO_LUT,
      );

      drawConvergenceChart(
        ctx,
        p3x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        state,
        mode,
      );
    } else {
      drawPanelFrame(
        ctx,
        p1x,
        py,
        panelW,
        panelH,
        "1. Aperture Phase Mask phi(x, y)",
        `${OPTICS_SIZE}x${OPTICS_SIZE} rad in [-pi, pi] | E_in=${state.apertureEnergy.toFixed(4)}`,
      );
      drawScalarGrid(
        ctx,
        state.phaseMask,
        OPTICS_SIZE,
        OPTICS_SIZE,
        p1x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        -Math.PI,
        Math.PI,
        PHASE_CYCLIC_LUT,
      );
      drawMiniVisualKey(
        ctx,
        p1x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        PHASE_CYCLIC_LUT,
        "-pi rad",
        "+pi rad",
        [
          "Phase delay mask [-pi, pi] across pupil.",
          "2D FFT tunes phase to shape far-field.",
          "Drag Panel 1 to paint phase aberrations.",
        ],
      );

      let maxTarget = 1e-6;
      for (const v of state.targetIntensity) {
        if (v > maxTarget) {
          maxTarget = v;
        }
      }
      drawPanelFrame(
        ctx,
        p2x,
        py,
        panelW,
        panelH,
        "2. Target Focal Intensity I_target",
        `Pattern: ${state.cachedTargetPattern} (64x64 Fraunhofer)`,
      );
      drawScalarGrid(
        ctx,
        state.targetIntensity,
        OPTICS_SIZE,
        OPTICS_SIZE,
        p2x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        0.0,
        maxTarget,
        INFERNO_LUT,
      );
      drawMiniVisualKey(
        ctx,
        p2x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        INFERNO_LUT,
        "0.0 Dark",
        "Peak Focal Power",
        [
          "Desired far-field laser diffraction trap.",
          "Unitary 2D FFT redirects wave energy",
          "losslessly (sum |u|^2 = sum |U|^2 = 1).",
        ],
      );

      let maxFocal = maxTarget;
      for (const v of state.focalIntensity) {
        if (v > maxFocal) {
          maxFocal = v;
        }
      }
      drawPanelFrame(
        ctx,
        p3x,
        py,
        panelW,
        panelH,
        "3. Diffracted Focal Plane |F(A e^{i phi})|^2",
        `GS Iter ${state.opticsIteration} | Corr ${(state.focalCorrelation * 100).toFixed(1)}%`,
      );
      drawScalarGrid(
        ctx,
        state.focalIntensity,
        OPTICS_SIZE,
        OPTICS_SIZE,
        p3x + squareOffsetX,
        py + headerH + 4,
        squareBox,
        squareBox,
        0.0,
        maxFocal * 0.85,
        INFERNO_LUT,
      );

      drawConvergenceChart(
        ctx,
        p3x + innerPad,
        keyY,
        panelW - innerPad * 2,
        keyH,
        state,
        mode,
      );
    }
  },

  getMetrics(state: WaveTomographyState, params: DeckParams): readonly DeckMetric[] {
    const mode = parseLabMode(strParam(params, "labMode", "tomography"));

    if (mode === "tomography") {
      const mStatus = morozovMetricStatus(state);
      const overfitDrift = state.relativeL2Error - state.minRelativeL2Error;
      const errStatus: MetricStatus =
        mStatus === "alarm" || overfitDrift > 0.035
          ? "alarm"
          : state.relativeL2Error < 0.42
            ? "ok"
            : "warn";

      return [
        {
          label: "Data Residual ||R x - y||_2",
          value: state.residualNorm.toFixed(3),
          status: mStatus,
        },
        {
          label: "Morozov Discrepancy Floor",
          value: `${state.morozovFloor.toFixed(3)} (tau=${MOROZOV_TAU})`,
          status: mStatus,
        },
        {
          label: "True Phantom Rel L2 Error",
          value: `${(state.relativeL2Error * 100).toFixed(2)}%`,
          status: errStatus,
        },
        {
          label: "Phantom PSNR / Iteration",
          value: `${state.psnrDb.toFixed(1)} dB | k=${state.tomoIteration}`,
          status: errStatus,
        },
      ];
    }

    const parsevalDrift =
      Math.abs(state.focalEnergy - state.apertureEnergy) / Math.max(1e-12, state.apertureEnergy);
    const parsevalStatus: MetricStatus = parsevalDrift < 1e-10 ? "ok" : "alarm";
    const corrStatus: MetricStatus =
      state.focalCorrelation >= 0.78
        ? "ok"
        : state.focalCorrelation >= 0.45
          ? "warn"
          : "alarm";

    return [
      {
        label: "Target Focal Correlation",
        value: `${(state.focalCorrelation * 100).toFixed(2)}%`,
        status: corrStatus,
      },
      {
        label: "Parseval Energy Drift",
        value: parsevalDrift.toExponential(2),
        status: parsevalStatus,
      },
      {
        label: "Target ROI Diffraction Eff.",
        value: `${(state.targetEfficiency * 100).toFixed(1)}%`,
        status: state.targetEfficiency >= 0.55 ? "ok" : "warn",
      },
      {
        label: "GS Phase Step / Grid",
        value: `k=${state.opticsIteration} | ${OPTICS_SIZE}x${OPTICS_SIZE}`,
        status: "ok",
      },
    ];
  },
};
