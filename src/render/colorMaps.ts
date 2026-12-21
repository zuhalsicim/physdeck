// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import type { TraceVerdict } from "../parsers/traceTypes.ts";
import {
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
} from "../solvers/vramSuballocSolver.ts";

export function divergingColor(normSigned: number): readonly [number, number, number] {
  const t = clamp(normSigned, -1.0, 1.0);
  if (t < 0.0) {
    const a = -t;
    return [
      Math.round(16 + (14 - 16) * a),
      Math.round(24 + (145 - 24) * a),
      Math.round(39 + (235 - 39) * a),
    ];
  }
  return [
    Math.round(16 + (249 - 16) * t),
    Math.round(24 + (115 - 24) * t),
    Math.round(39 + (42 - 39) * t),
  ];
}

export function sequentialSpeedColor(normZeroOne: number): readonly [number, number, number] {
  const t = clamp(normZeroOne, 0.0, 1.0);
  if (t < 0.35) {
    const u = t / 0.35;
    return [Math.round(11 + 12 * u), Math.round(18 + 98 * u), Math.round(38 + 112 * u)];
  }
  if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    return [Math.round(23 + 38 * u), Math.round(116 + 88 * u), Math.round(150 - 20 * u)];
  }
  const u = (t - 0.7) / 0.3;
  return [Math.round(61 + 190 * u), Math.round(204 + 28 * u), Math.round(130 - 75 * u)];
}

export function buildColorLut(
  stops: readonly (readonly [number, number, number])[],
): readonly string[] {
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

export const INFERNO_LUT: readonly string[] = buildColorLut([
  [8, 11, 24],
  [54, 18, 92],
  [142, 35, 106],
  [218, 86, 48],
  [249, 178, 34],
  [252, 248, 182],
]);

export const PHASE_CYCLIC_LUT: readonly string[] = buildColorLut([
  [54, 130, 214],
  [24, 42, 92],
  [136, 42, 118],
  [224, 126, 78],
  [238, 226, 198],
  [110, 192, 198],
  [54, 130, 214],
]);

export const THERMAL_ANOMALY_LUT: readonly string[] = buildColorLut([
  [10, 22, 46],
  [24, 74, 138],
  [44, 148, 178],
  [124, 206, 152],
  [238, 194, 78],
  [238, 96, 54],
]);

export function verdictBadgeColor(verdict: TraceVerdict): string {
  switch (verdict) {
    case "PASS":
      return "#36d399";
    case "HOLD":
    case "INSUFFICIENT_POWER":
      return "#fbbd23";
    case "FAIL":
      return "#f87272";
  }
}

export function vramPageCodeColor(code: number): string {
  switch (code) {
    case PAGE_LINEAR_ONLY:
      return "#3b82f6";
    case PAGE_OPTIMAL_ONLY:
      return "#10b981";
    case PAGE_SAME_KIND_SHARED:
      return "#c084fc";
    case PAGE_HAZARD_CONFLICT:
      return "#ff3b5c";
    default:
      return "#162133";
  }
}

export function vramPageCodeLabel(code: number): string {
  switch (code) {
    case PAGE_LINEAR_ONLY:
      return "Linear-only (VkBuffer)";
    case PAGE_OPTIMAL_ONLY:
      return "Optimal-only (VkImage)";
    case PAGE_SAME_KIND_SHARED:
      return "Same-Kind Shared Page";
    case PAGE_HAZARD_CONFLICT:
      return "HAZARD: Linear+Optimal Page Conflict";
    default:
      return "Free 4 KB Page";
  }
}

export function gpuJobColor(gpusRequired: number, wasBackfilled: boolean): string {
  if (wasBackfilled) {
    return "#36d399";
  }
  if (gpusRequired >= 8) {
    return "#e879f9";
  }
  if (gpusRequired === 4) {
    return "#fbbd23";
  }
  if (gpusRequired === 2) {
    return "#4da3ff";
  }
  return "#60a5fa";
}
