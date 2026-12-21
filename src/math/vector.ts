// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp, popcount32 } from "./scalar.ts";

export function vectorNorm2(vec: Iterable<number>): number {
  let acc = 0.0;
  for (const v of vec) {
    acc += v * v;
  }
  return Math.sqrt(acc);
}

export function sampleBilinear2D(
  ux: Float32Array,
  uy: Float32Array,
  width: number,
  height: number,
  gx: number,
  gy: number,
): readonly [number, number] {
  const x = clamp(gx, 0, width - 1.001);
  const y = clamp(gy, 0, height - 1.001);
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const tx = x - x0;
  const ty = y - y0;
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);

  const i00 = y0 * width + x0;
  const i10 = y0 * width + x1;
  const i01 = y1 * width + x0;
  const i11 = y1 * width + x1;

  const ux0 = (ux[i00] ?? 0) * (1 - tx) + (ux[i10] ?? 0) * tx;
  const ux1 = (ux[i01] ?? 0) * (1 - tx) + (ux[i11] ?? 0) * tx;
  const uy0 = (uy[i00] ?? 0) * (1 - tx) + (uy[i10] ?? 0) * tx;
  const uy1 = (uy[i01] ?? 0) * (1 - tx) + (uy[i11] ?? 0) * tx;

  return [ux0 * (1 - ty) + ux1 * ty, uy0 * (1 - ty) + uy1 * ty];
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

export function flipBitInWords(words: Uint32Array, bitIndex: number): void {
  const totalBits = words.length * 32;
  if (totalBits === 0) {
    return;
  }
  const safeIdx = ((bitIndex % totalBits) + totalBits) % totalBits;
  const w = safeIdx >>> 5;
  const b = safeIdx & 31;
  words[w] = ((words[w] ?? 0) ^ ((1 << b) >>> 0)) >>> 0;
}

export function measureCircularBitSpan(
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
