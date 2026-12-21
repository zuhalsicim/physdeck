// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export {
  probeWebGpuAndCompileShaders,
  type GpuCapabilityReport,
} from "../shaders/index.ts";

export interface RetinaCanvasMetrics {
  readonly cssWidth: number;
  readonly cssHeight: number;
  readonly pixelWidth: number;
  readonly pixelHeight: number;
  readonly dpr: number;
}

/**
 * Synchronizes a canvas backing store to the active HiDPI devicePixelRatio
 * bounded to [1, maxDpr] so lines, heatmaps, and typography stay crisp on Retina displays.
 */
export function syncRetinaCanvasSize(
  canvas: HTMLCanvasElement,
  cssWidth = 960,
  cssHeight = 540,
  maxDpr = 2,
): RetinaCanvasMetrics {
  const rawDpr =
    typeof window !== "undefined" && Number.isFinite(window.devicePixelRatio)
      ? window.devicePixelRatio
      : 1;
  const dpr = Math.min(maxDpr, Math.max(1, rawDpr));
  const pixelWidth = Math.max(1, Math.round(cssWidth * dpr));
  const pixelHeight = Math.max(1, Math.round(cssHeight * dpr));

  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }

  return {
    cssWidth,
    cssHeight,
    pixelWidth,
    pixelHeight,
    dpr,
  };
}
