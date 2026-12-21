// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const HPP_WIDTH = 128;
export const HPP_HEIGHT = 72;
export const HPP_CELLS = HPP_WIDTH * HPP_HEIGHT;

export const HPP_BIT_N = 1;
export const HPP_BIT_E = 2;
export const HPP_BIT_S = 4;
export const HPP_BIT_W = 8;

export const HPP_MACRO_SIZE = 8;
const HPP_MACRO_COLS = HPP_WIDTH / HPP_MACRO_SIZE;
const HPP_MACRO_ROWS = HPP_HEIGHT / HPP_MACRO_SIZE;
export const HPP_MACRO_COUNT = HPP_MACRO_COLS * HPP_MACRO_ROWS;

export const RULE30_WORDS = 10;
export const RULE30_CELLS = RULE30_WORDS * 32;
export const RULE30_HISTORY_ROWS = 180;

export const POPCOUNT_4BIT: readonly number[] = [
  0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
];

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
    total += POPCOUNT_4BIT[cell & 0x0f] ?? 0;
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

export function computeHppSpatialEntropy(grid: Uint8Array, macroCounts: Uint16Array): number {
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
  for (let i = 0; i < HPP_CELLS; i += 1) {
    scratch[i] = hppCollideCell(grid[i] ?? 0);
  }
  streamHppForward(scratch, grid);
}

export function stepHppReverse(grid: Uint8Array, scratch: Uint8Array): void {
  for (let i = 0; i < HPP_CELLS; i += 1) {
    scratch[i] = hppReverseVelocityMask(grid[i] ?? 0);
  }
  streamHppForward(scratch, grid);
  for (let i = 0; i < HPP_CELLS; i += 1) {
    grid[i] = hppCollideCell(hppReverseVelocityMask(grid[i] ?? 0));
  }
}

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
    dst[i] = (0b00011110 >>> pattern) & 1;
  }
}
