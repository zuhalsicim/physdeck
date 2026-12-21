// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { vi } from "vitest";

export function createMockCanvasContext(): CanvasRenderingContext2D {
  const noop = (): void => {
    // Headless Canvas2D stub for deterministic render verification
  };
  return {
    fillStyle: "#000000",
    strokeStyle: "#ffffff",
    lineWidth: 1,
    font: "11px monospace",
    imageSmoothingEnabled: true,
    imageSmoothingQuality: "high",
    save: noop,
    restore: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    arc: noop,
    fill: noop,
    stroke: noop,
    setLineDash: noop,
    fillRect: noop,
    strokeRect: noop,
    fillText: noop,
    drawImage: noop,
    putImageData: noop,
    measureText: (text: string): TextMetrics => ({ width: text.length * 6 }) as TextMetrics,
    createImageData: (w: number, h: number): ImageData =>
      ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      }) as unknown as ImageData,
  } as unknown as CanvasRenderingContext2D;
}

export function installMockCanvas2d(): () => void {
  const mockCtx = createMockCanvasContext();
  const spy = vi
    .spyOn(HTMLCanvasElement.prototype, "getContext")
    .mockImplementation((() => mockCtx) as unknown as HTMLCanvasElement["getContext"]);
  return () => {
    spy.mockRestore();
  };
}
