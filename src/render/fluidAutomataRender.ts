// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import { sampleBilinear2D } from "../math/vector.ts";
import {
  HPP_HEIGHT,
  HPP_MACRO_SIZE,
  HPP_WIDTH,
  POPCOUNT_4BIT,
  RULE30_CELLS,
  RULE30_HISTORY_ROWS,
  RULE30_WORDS,
  computeHppBitHammingDistance,
  parseAutomataEngineMode,
  syncAutomataInitParams,
  type AutomataGasState,
} from "../solvers/automataGasSolver.ts";
import {
  FINE_HEIGHT,
  FINE_WIDTH,
  ensureWindTunnelShapeSynced,
  getRankedShapes,
  parseFieldMode,
  shapeDisplayLabel,
  type WindTunnelState,
} from "../solvers/windTunnelSolver.ts";
import { boolParam, numParam, strParam, type DeckParams } from "../types.ts";
import { blitRgbaGrid, getOrCreateRasterSurface } from "./canvasPrimitives.ts";
import { divergingColor, sequentialSpeedColor } from "./colorMaps.ts";

export function renderWindTunnelCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: WindTunnelState,
  params: DeckParams,
): void {
  ensureWindTunnelShapeSynced(state, params);
  const u0 = Math.max(0.02, numParam(params, "inflowSpeed", 0.09));
  const fieldMode = parseFieldMode(strParam(params, "fieldMode", "vorticity"));

  const surface = getOrCreateRasterSurface(state, "wind-fine", FINE_WIDTH, FINE_HEIGHT);
  const { fine } = state;
  const { rgba } = surface;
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

        rgba[p] = isCustom ? (onRim ? 245 : 92) : onRim ? 155 : 44;
        rgba[p + 1] = isCustom ? (onRim ? 168 : 74) : onRim ? 210 : 56;
        rgba[p + 2] = isCustom ? (onRim ? 58 : 54) : onRim ? 245 : 74;
        rgba[p + 3] = 255;
        continue;
      }

      let rgb: readonly [number, number, number];
      if (fieldMode === "vorticity") {
        rgb = divergingColor((fine.curl[c] ?? 0) / curlScale);
      } else if (fieldMode === "speed") {
        const mag = Math.hypot(fine.ux[c] ?? 0, fine.uy[c] ?? 0) / (u0 * 1.65);
        rgb = sequentialSpeedColor(mag);
      } else {
        const deltaP = ((fine.rho[c] ?? 1.0) - 1.0) / 3.0;
        rgb = divergingColor(deltaP / dynPressureScale);
      }

      rgba[p] = rgb[0];
      rgba[p + 1] = rgb[1];
      rgba[p + 2] = rgb[2];
      rgba[p + 3] = 255;
    }
  }

  blitRgbaGrid(ctx, surface, width, height, true);

  const cellW = width / FINE_WIDTH;
  const cellH = height / FINE_HEIGHT;

  ctx.save();
  ctx.strokeStyle = "rgba(226, 242, 255, 0.28)";
  ctx.lineWidth = 1.25;
  for (const sy of [6, 12, 18, 24, 29, 35, 40, 46, 52, 58]) {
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
      const v1 = sampleBilinear2D(fine.ux, fine.uy, fine.width, fine.height, gx, gy);
      const speed1 = Math.hypot(v1[0], v1[1]);
      if (speed1 < 1e-4) {
        break;
      }
      const ds = 0.8;
      const v2 = sampleBilinear2D(
        fine.ux,
        fine.uy,
        fine.width,
        fine.height,
        gx + 0.5 * ds * (v1[0] / speed1),
        gy + 0.5 * ds * (v1[1] / speed1),
      );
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

  ctx.strokeStyle = "rgba(248, 250, 252, 0.42)";
  ctx.lineWidth = 1.05;
  for (let gy = 5; gy < FINE_HEIGHT - 4; gy += 8) {
    for (let gx = 6; gx < FINE_WIDTH - 4; gx += 10) {
      const c = gy * FINE_WIDTH + gx;
      if ((fine.solid[c] ?? 0) === 1) {
        continue;
      }
      const sx = (gx + 0.5) * cellW;
      const sy = (gy + 0.5) * cellH;
      const dx = clamp((fine.ux[c] ?? 0) * 120.0, -18, 18);
      const dy = clamp((fine.uy[c] ?? 0) * 120.0, -18, 18);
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

  const barW = panelW - 20;
  for (let i = 0; i < 32; i += 1) {
    const frac = i / 31;
    const rgb = fieldMode === "speed" ? sequentialSpeedColor(frac) : divergingColor(frac * 2 - 1);
    ctx.fillStyle = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
    ctx.fillRect(panelX + 10 + (i / 32) * barW, panelY + 25, Math.ceil(barW / 32) + 1, 8);
  }

  const fineOrder = getRankedShapes(state, "fine");
  const coarseOrder = getRankedShapes(state, "coarse");
  const fineStr = fineOrder.map((e) => `${shapeDisplayLabel(e.shape)}(${e.cd.toFixed(2)})`).join(" < ");
  const coarseStr = coarseOrder.map((e) => `${shapeDisplayLabel(e.shape)}(${e.cd.toFixed(2)})`).join(" < ");
  const rankShifted = fineOrder.some((item, idx) => item.shape !== coarseOrder[idx]?.shape);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillText("Sub-Cell Discretization Drag Ranking:", panelX + 10, panelY + 51);
  ctx.fillStyle = "#7dd3fc";
  ctx.fillText(`120x64: ${fineStr}`, panelX + 10, panelY + 69);
  ctx.fillStyle = rankShifted ? "#fbbf24" : "#cbd5e1";
  ctx.fillText(` 60x32: ${coarseStr}`, panelX + 10, panelY + 86);
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(
    boolParam(params, "brushErase", false)
      ? "Drag canvas: erase solid obstacle cells"
      : "Drag canvas: paint custom wind-tunnel walls",
    panelX + 10,
    panelY + 108,
  );
  ctx.restore();
}

function renderHppLattice(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: AutomataGasState,
  showOverlay: boolean,
): void {
  const surface = getOrCreateRasterSurface(state, "hpp-grid", HPP_WIDTH, HPP_HEIGHT);
  const { hppGrid } = state;
  const { rgba } = surface;

  for (let y = 0; y < HPP_HEIGHT; y += 1) {
    const onMacroRowBorder = y % HPP_MACRO_SIZE === 0;
    for (let x = 0; x < HPP_WIDTH; x += 1) {
      const idx = y * HPP_WIDTH + x;
      const p = idx * 4;
      const m = (hppGrid[idx] ?? 0) & 0x0f;
      const count = POPCOUNT_4BIT[m] ?? 0;

      if (count === 0) {
        const onGridLine = onMacroRowBorder || x % HPP_MACRO_SIZE === 0;
        rgba[p] = onGridLine ? 16 : 9;
        rgba[p + 1] = onGridLine ? 24 : 13;
        rgba[p + 2] = onGridLine ? 39 : 23;
      } else if (m === 5 || m === 10) {
        rgba[p] = 251;
        rgba[p + 1] = 191;
        rgba[p + 2] = 36;
      } else if (count === 1) {
        rgba[p] = 34;
        rgba[p + 1] = 166;
        rgba[p + 2] = 242;
      } else if (count === 2) {
        rgba[p] = 45;
        rgba[p + 1] = 212;
        rgba[p + 2] = 191;
      } else if (count === 3) {
        rgba[p] = 244;
        rgba[p + 1] = 114;
        rgba[p + 2] = 182;
      } else {
        rgba[p] = 248;
        rgba[p + 1] = 250;
        rgba[p + 2] = 252;
      }
      rgba[p + 3] = 255;
    }
  }

  blitRgbaGrid(ctx, surface, width, height, false);

  if (state.pausedAtOrigin) {
    const hammingBits = computeHppBitHammingDistance(state.hppGrid, state.initialHppGrid);
    const badgeW = 496;
    const badgeX = width - badgeW - 14;
    ctx.save();
    ctx.fillStyle = hammingBits === 0 ? "rgba(6, 46, 36, 0.94)" : "rgba(56, 32, 8, 0.94)";
    ctx.strokeStyle = hammingBits === 0 ? "#36d399" : "#fbbf24";
    ctx.lineWidth = 1.6;
    ctx.fillRect(badgeX, 12, badgeW, 44);
    ctx.strokeRect(badgeX, 12, badgeW, 44);

    ctx.font = "700 11.5px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillStyle = hammingBits === 0 ? "#6ee7b7" : "#fde68a";
    ctx.fillText(
      hammingBits === 0
        ? "t = 0 REACHED: EXACT INITIAL DROPLET RESTORED (0 BIT ERRORS)"
        : `t = 0 REACHED: 1-BIT DEFECT AMPLIFIED (${hammingBits} BIT ERRORS)`,
      badgeX + 12,
      30,
    );
    ctx.font = "10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(
      "Auto-paused at origin | Press Space, Step +1, or Reverse Time to resume",
      badgeX + 12,
      46,
    );
    ctx.restore();
  }

  if (!showOverlay) {
    return;
  }

  ctx.save();
  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 1;
  ctx.fillRect(14, 12, 356, 74);
  ctx.strokeRect(14, 12, 356, 74);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText("4-Bit Reversible HPP Lattice Gas", 24, 29);

  ctx.font = "10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
  for (const sw of [
    { color: "#22a6f2", label: "1p", x: 24 },
    { color: "#2dd4bf", label: "2p", x: 78 },
    { color: "#fbbf24", label: "Collision", x: 132 },
    { color: "#f472b6", label: "3-4p", x: 238 },
  ]) {
    ctx.fillStyle = sw.color;
    ctx.fillRect(sw.x, 38, 9, 9);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(sw.label, sw.x + 13, 47);
  }
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Click or drag canvas to inject particles / flip bits", 24, 67);

  const boxW = 304;
  const boxH = 122;
  const boxX = width - boxW - 14;
  const boxY = height - boxH - 14;
  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = state.hppTimeReversed ? "rgba(251, 191, 36, 0.65)" : "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 1.25;
  ctx.fillRect(boxX, boxY, boxW, boxH);
  ctx.strokeRect(boxX, boxY, boxW, boxH);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = state.hppTimeReversed ? "#fbbf24" : "#7dd3fc";
  ctx.fillText(
    state.hppTimeReversed
      ? `TIME REVERSED (-t) | t = ${state.hppSignedStep}`
      : `FORWARD EXPANSION (+t) | t = ${state.hppSignedStep}`,
    boxX + 10,
    boxY + 18,
  );
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillText(`Coarse Entropy S: ${state.hppEntropy.toFixed(3)} bits (max 7.170)`, boxX + 10, boxY + 35);

  const plotX = boxX + 10;
  const plotY = boxY + 44;
  const plotW = boxW - 20;
  const plotH = 66;
  ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
  ctx.fillRect(plotX, plotY, plotW, plotH);

  const minS = Math.max(0, state.hppInitialEntropy - 0.3);
  const sRange = Math.max(0.5, 7.25 - minS);
  const yZero = plotY + plotH - ((state.hppInitialEntropy - minS) / sRange) * plotH;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(plotX, yZero);
  ctx.lineTo(plotX + plotW, yZero);
  ctx.stroke();
  ctx.setLineDash([]);

  const hist = state.hppEntropyHistory;
  if (hist.length > 1) {
    ctx.strokeStyle = state.hppTimeReversed ? "#fbbf24" : "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < hist.length; i += 1) {
      const sVal = hist[i] ?? state.hppInitialEntropy;
      const px = plotX + (i / (hist.length - 1)) * plotW;
      const py = plotY + plotH - Math.min(1, Math.max(0, (sVal - minS) / sRange)) * plotH;
      if (i === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}

function renderRule30Worldlines(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: AutomataGasState,
  showOverlay: boolean,
): void {
  const surface = getOrCreateRasterSurface(state, "rule30", RULE30_CELLS, RULE30_HISTORY_ROWS);
  const { rgba } = surface;
  rgba.fill(0);

  const rowsFilled = state.rule30RowCount;
  const startScreenRow = RULE30_HISTORY_ROWS - rowsFilled;
  for (let y = 0; y < startScreenRow; y += 1) {
    for (let x = 0; x < RULE30_CELLS; x += 1) {
      const p = (y * RULE30_CELLS + x) * 4;
      rgba[p] = 9;
      rgba[p + 1] = 13;
      rgba[p + 2] = 23;
      rgba[p + 3] = 255;
    }
  }

  const oldestRingRow = rowsFilled < RULE30_HISTORY_ROWS ? 0 : state.rule30WriteHead;
  for (let r = 0; r < rowsFilled; r += 1) {
    const ringRow = (oldestRingRow + r) % RULE30_HISTORY_ROWS;
    const screenY = startScreenRow + r;
    const wordBase = ringRow * RULE30_WORDS;

    for (let w = 0; w < RULE30_WORDS; w += 1) {
      const primWord = state.rule30HistoryPrimary[wordBase + w] ?? 0;
      const xorWord = state.rule30HistoryXor[wordBase + w] ?? 0;
      const cellBase = w * 32;

      for (let b = 0; b < 32; b += 1) {
        const p = (screenY * RULE30_CELLS + cellBase + b) * 4;
        const bitVal = (primWord >>> b) & 1;
        const diffVal = (xorWord >>> b) & 1;

        if (diffVal === 1) {
          rgba[p] = bitVal === 1 ? 251 : 244;
          rgba[p + 1] = bitVal === 1 ? 191 : 63;
          rgba[p + 2] = bitVal === 1 ? 36 : 94;
        } else if (bitVal === 1) {
          rgba[p] = 56;
          rgba[p + 1] = 189;
          rgba[p + 2] = 248;
        } else {
          const onWordSeam = b === 0;
          rgba[p] = onWordSeam ? 17 : 9;
          rgba[p + 1] = onWordSeam ? 25 : 13;
          rgba[p + 2] = onWordSeam ? 42 : 23;
        }
        rgba[p + 3] = 255;
      }
    }
  }

  blitRgbaGrid(ctx, surface, width, height, false);

  if (!showOverlay) {
    return;
  }

  ctx.save();
  const boxW = 342;
  const boxX = width - boxW - 14;
  ctx.fillStyle = "rgba(9, 13, 24, 0.86)";
  ctx.strokeStyle = "rgba(244, 63, 94, 0.45)";
  ctx.lineWidth = 1;
  ctx.fillRect(boxX, 12, boxW, 84);
  ctx.strokeRect(boxX, 12, boxW, 84);

  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText("32-Bit Packed Rule 30 + Damage Cone", boxX + 10, 30);
  ctx.font = "11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.fillStyle = "#38bdf8";
  ctx.fillText(`Cyan: Active bits | Density: ${(state.rule30BitDensity * 100).toFixed(1)}%`, boxX + 10, 49);
  ctx.fillStyle = "#fb7185";
  ctx.fillText(`Amber/Rose: 1-bit XOR Cone (${state.rule30DamageSpan} cells)`, boxX + 10, 66);
  ctx.fillStyle = "#94a3b8";
  ctx.fillText("Click or drag canvas to inject particles / flip bits", boxX + 10, 84);
  ctx.restore();
}

export function renderAutomataGasCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: AutomataGasState,
  params: DeckParams,
): void {
  syncAutomataInitParams(state, params);
  const mode = parseAutomataEngineMode(strParam(params, "engineMode", "hpp-gas"));
  const showOverlay = boolParam(params, "showOverlay", true);

  if (mode === "hpp-gas") {
    renderHppLattice(ctx, width, height, state, showOverlay);
  } else {
    renderRule30Worldlines(ctx, width, height, state, showOverlay);
  }
}
