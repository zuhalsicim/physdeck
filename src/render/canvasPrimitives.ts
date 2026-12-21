// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export { probeWebGpuAndCompileShaders, type GpuCapabilityReport } from "../shaders/index.ts";

export interface RasterBlitSurface {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8ClampedArray;
  readonly canvas: HTMLCanvasElement | null;
  readonly ctx: CanvasRenderingContext2D | null;
  readonly imageData: ImageData | null;
}

const RASTER_SURFACE_CACHE = new WeakMap<object, Map<string, RasterBlitSurface>>();

/**
 * Sizes a canvas for HiDPI / Retina displays while maintaining logical CSS coordinates.
 */
export function syncCanvasHiDpi(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  logicalWidth: number,
  logicalHeight: number,
  maxDpr = 2,
): { readonly width: number; readonly height: number; readonly dpr: number } {
  const rawDpr = typeof window !== "undefined" ? (window.devicePixelRatio || 1) : 1;
  const dpr = Math.max(1, Math.min(maxDpr, rawDpr));
  const pixelWidth = Math.round(logicalWidth * dpr);
  const pixelHeight = Math.round(logicalHeight * dpr);

  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  if (typeof ctx.setTransform === "function") {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  return { width: logicalWidth, height: logicalHeight, dpr };
}

export function getOrCreateRasterSurface(
  owner: object,
  key: string,
  width: number,
  height: number,
): RasterBlitSurface {
  let byKey = RASTER_SURFACE_CACHE.get(owner);
  if (byKey === undefined) {
    byKey = new Map<string, RasterBlitSurface>();
    RASTER_SURFACE_CACHE.set(owner, byKey);
  }
  const existing = byKey.get(key);
  if (existing?.width === width && existing.height === height) {
    return existing;
  }

  let canvas: HTMLCanvasElement | null = null;
  let ctx: CanvasRenderingContext2D | null = null;
  let imageData: ImageData | null = null;

  const isJsdom =
    typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
  if (typeof document !== "undefined" && !isJsdom) {
    canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    ctx = canvas.getContext("2d");
    if (ctx !== null && typeof ctx.createImageData === "function") {
      imageData = ctx.createImageData(width, height);
    }
  }

  const rgba = imageData !== null ? imageData.data : new Uint8ClampedArray(width * height * 4);
  const created: RasterBlitSurface = { width, height, rgba, canvas, ctx, imageData };
  byKey.set(key, created);
  return created;
}

export function blitRgbaGrid(
  targetCtx: CanvasRenderingContext2D,
  surface: RasterBlitSurface,
  destWidth: number,
  destHeight: number,
  smooth: boolean,
): void {
  if (surface.canvas !== null && surface.ctx !== null && surface.imageData !== null) {
    surface.ctx.putImageData(surface.imageData, 0, 0);
    targetCtx.save();
    targetCtx.imageSmoothingEnabled = smooth;
    if (smooth) {
      targetCtx.imageSmoothingQuality = "high";
    }
    targetCtx.drawImage(surface.canvas, 0, 0, destWidth, destHeight);
    targetCtx.restore();
    return;
  }

  const cw = destWidth / surface.width;
  const ch = destHeight / surface.height;
  const { rgba } = surface;
  for (let y = 0; y < surface.height; y += 1) {
    for (let x = 0; x < surface.width; x += 1) {
      const p = (y * surface.width + x) * 4;
      targetCtx.fillStyle = `rgb(${rgba[p] ?? 0}, ${rgba[p + 1] ?? 0}, ${rgba[p + 2] ?? 0})`;
      targetCtx.fillRect(x * cw, y * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
}

export function measureMonoTextWidth(ctx: CanvasRenderingContext2D, text: string): number {
  if (typeof ctx.measureText === "function") {
    return ctx.measureText(text).width;
  }
  return text.length * 6.1;
}

export function drawScalarGrid(
  ctx: CanvasRenderingContext2D,
  field: ArrayLike<number>,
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

export function drawPanelFrame(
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

export function drawMiniVisualKey(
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
  const steps = 32;
  for (let i = 0; i < steps; i += 1) {
    const cIdx = Math.min(255, Math.round((i / (steps - 1)) * 255));
    ctx.fillStyle = lut[cIdx] ?? "rgb(0,0,0)";
    ctx.fillRect(barX + (i / steps) * barW, barY, Math.ceil(barW / steps) + 1, 9);
  }

  ctx.font = "10px JetBrains Mono, Consolas, monospace";
  ctx.fillStyle = "#8cc4ff";
  ctx.fillText(lowLabel, barX, barY + 21);
  const hiW = measureMonoTextWidth(ctx, highLabel);
  ctx.fillText(highLabel, Math.max(barX + 80, barX + barW - hiW), barY + 21);

  ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line !== undefined) {
      ctx.fillStyle = i === lines.length - 1 ? "#7dd3fc" : "#b8c7dc";
      ctx.fillText(line, barX, barY + 40 + i * 16);
    }
  }
}
