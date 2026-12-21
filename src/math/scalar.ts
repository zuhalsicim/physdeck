// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

const ULP_SCRATCH_VIEW = new DataView(new ArrayBuffer(4));

export function clamp(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value;
}

export function clampInt(value: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, Math.round(value)));
}

export function alignUpBytes(value: number, alignment: number): number {
  const safeAlign = Math.max(1, Math.floor(alignment));
  const rem = value % safeAlign;
  return rem === 0 ? value : value + (safeAlign - rem);
}

export function wrapPhasePi(angle: number): number {
  let wrapped = (angle + Math.PI) % (2.0 * Math.PI);
  if (wrapped < 0) {
    wrapped += 2.0 * Math.PI;
  }
  return wrapped - Math.PI;
}

export function popcount32(word: number): number {
  let v = word >>> 0;
  v = v - ((v >>> 1) & 0x55555555);
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/**
 * Computes the exact IEEE-754 binary32 ULP spacing at x using bit-level DataView inspection.
 */
export function float32Ulp(x: number): number {
  ULP_SCRATCH_VIEW.setFloat32(0, Math.abs(x), true);
  const bits = ULP_SCRATCH_VIEW.getUint32(0, true);
  if (bits >= 0x7f800000) {
    return Number.NaN;
  }
  const current = ULP_SCRATCH_VIEW.getFloat32(0, true);
  ULP_SCRATCH_VIEW.setUint32(0, bits + 1, true);
  return ULP_SCRATCH_VIEW.getFloat32(0, true) - current;
}

export function computePercentile95(values: readonly number[]): number {
  if (values.length === 0) {
    return 0.0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(0.95 * (sorted.length - 1)));
  return sorted[idx] ?? 0.0;
}

export function formatSliderValue(value: number, step: number): string {
  if (value !== 0 && Math.abs(value) < 1e-3) {
    return value.toExponential(2);
  }
  const stepStr = String(step);
  if (stepStr.includes("e-")) {
    return value.toExponential(2);
  }
  const dotIdx = stepStr.indexOf(".");
  const decimals = dotIdx >= 0 ? Math.min(6, stepStr.length - dotIdx - 1) : 0;
  return String(Number(value.toFixed(decimals)));
}

export function hexAddr(byteOffset: number): string {
  return `0x${byteOffset.toString(16).toUpperCase().padStart(6, "0")}`;
}

/**
 * Deterministic 32-bit FNV-1a digest over raw byte buffers for solver reproducibility checks.
 */
export function fnv1a32(bytes: Uint8Array): number {
  let hash = 0x811c9dc5;
  for (const b of bytes) {
    hash ^= b;
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}
