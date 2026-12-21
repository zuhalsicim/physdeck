// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

/**
 * In-place radix-2 Cooley-Tukey complex 1D FFT (unnormalized forward transform).
 */
export function fftRadix2InPlace(real: Float64Array, imag: Float64Array): void {
  const n = real.length;
  let j = 0;
  for (let i = 1; i < n; i += 1) {
    let bit = n >> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i] ?? 0;
      const ti = imag[i] ?? 0;
      real[i] = real[j] ?? 0;
      imag[i] = imag[j] ?? 0;
      real[j] = tr;
      imag[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wLenCos = Math.cos(ang);
    const wLenSin = Math.sin(ang);

    for (let start = 0; start < n; start += len) {
      let wCos = 1.0;
      let wSin = 0.0;
      for (let k = 0; k < halfLen; k += 1) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + halfLen;
        const ur = real[evenIdx] ?? 0;
        const ui = imag[evenIdx] ?? 0;
        const or = real[oddIdx] ?? 0;
        const oi = imag[oddIdx] ?? 0;
        const vr = or * wCos - oi * wSin;
        const vi = or * wSin + oi * wCos;

        real[evenIdx] = ur + vr;
        imag[evenIdx] = ui + vi;
        real[oddIdx] = ur - vr;
        imag[oddIdx] = ui - vi;

        const nextCos = wCos * wLenCos - wSin * wLenSin;
        wSin = wCos * wLenSin + wSin * wLenCos;
        wCos = nextCos;
      }
    }
  }
}

/**
 * Unitary 1D Cooley-Tukey Radix-2 FFT in place on Float64Array (power-of-two length).
 * Applies 1 / sqrt(N) normalization on both forward and inverse passes so Parseval energy holds.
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

let fallbackScratchRe = new Float64Array(64);
let fallbackScratchIm = new Float64Array(64);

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
