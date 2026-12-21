// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import {
  FFB_FFT_HALF,
  FFB_FFT_SIZE,
  FFB_RATTLE_CUTOFF_HZ,
  FFB_SAMPLE_RATE_HZ,
  IDX_HUB,
  JBEAM_VERLET_LIMIT,
  JBEAM_WARN_LIMIT,
  WHEEL_RADIUS_M,
  sawtoothKerbHeightM,
  type JbeamBeam,
  type JbeamFfbState,
} from "../solvers/jbeamFfbSolver.ts";
import { numParam, type DeckParams } from "../types.ts";
import { renderVramSuballocCanvas } from "./vramSuballocRender.ts";

export { renderVramSuballocCanvas };

function beamColor(beam: JbeamBeam, isUnstableHub: boolean): string {
  if (beam.role === "spoke" && isUnstableHub) {
    return beam.strain >= 0 ? "rgba(248, 114, 114, 0.92)" : "rgba(251, 189, 35, 0.88)";
  }
  if (beam.role === "tierod") {
    return "#38bdf8";
  }
  if (beam.role === "coilover") {
    return "#fbbd23";
  }
  if (beam.role === "wishbone" || beam.role === "upright") {
    return "#9fb6d6";
  }
  const s = clamp(beam.strain * 35.0, -1.0, 1.0);
  if (s >= 0) {
    return `rgba(77, ${Math.round(140 + s * 115)}, 255, 0.82)`;
  }
  return `rgba(${Math.round(150 + -s * 105)}, 125, 92, 0.85)`;
}

function renderSuspensionLeftPanel(
  ctx: CanvasRenderingContext2D,
  panelW: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  const originX = panelW * 0.62;
  const originY = height * 0.51;
  const pxPerMeter = Math.min(panelW, height) * 0.54;
  const toPxX = (xm: number): number => originX + xm * pxPerMeter;
  const toPxY = (ym: number): number => originY - ym * pxPerMeter;

  ctx.strokeStyle = "rgba(53, 75, 110, 0.25)";
  ctx.lineWidth = 1;
  for (let gx = 24; gx < panelW; gx += 36) {
    ctx.beginPath();
    ctx.moveTo(gx, 16);
    ctx.lineTo(gx, height - 16);
    ctx.stroke();
  }
  for (let gy = 24; gy < height; gy += 36) {
    ctx.beginPath();
    ctx.moveTo(12, gy);
    ctx.lineTo(panelW - 12, gy);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(21, 31, 46, 0.85)";
  ctx.strokeStyle = "#354b6e";
  ctx.lineWidth = 1.5;
  const chLeft = toPxX(-0.62);
  const chRight = toPxX(-0.32);
  const chTop = toPxY(0.41);
  const chBot = toPxY(-0.16);
  ctx.fillRect(chLeft, chTop, chRight - chLeft, chBot - chTop);
  ctx.strokeRect(chLeft, chTop, chRight - chLeft, chBot - chTop);

  const strikeBoost = state.kerbStrikeTimerSec > 0 ? state.kerbStrikeTimerSec / 0.42 : 0;
  const baseGroundY = -WHEEL_RADIUS_M + 0.009;
  ctx.beginPath();
  for (let i = 0; i <= 110; i += 1) {
    const px = 14 + ((panelW - 28) * i) / 110;
    const xm = (px - originX) / pxPerMeter;
    const py = toPxY(baseGroundY + sawtoothKerbHeightM(state.roadPhaseCycles + xm * 1.6, strikeBoost));
    if (i === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.lineTo(panelW - 14, height - 16);
  ctx.lineTo(14, height - 16);
  ctx.closePath();
  ctx.fillStyle = "rgba(32, 45, 66, 0.72)";
  ctx.fill();

  for (let s = 0; s < 14; s += 1) {
    const x0 = 14 + ((panelW - 28) * s) / 14;
    const x1 = 14 + ((panelW - 28) * (s + 1)) / 14;
    const xmMid = ((x0 + x1) * 0.5 - originX) / pxPerMeter;
    const kerbBlock = Math.floor((state.roadPhaseCycles + xmMid * 1.6) * 2.0);
    const ym0 =
      baseGroundY +
      sawtoothKerbHeightM(state.roadPhaseCycles + ((x0 - originX) / pxPerMeter) * 1.6, strikeBoost);
    ctx.fillStyle = (kerbBlock & 1) === 0 ? "rgba(226, 74, 74, 0.85)" : "rgba(231, 238, 248, 0.82)";
    ctx.fillRect(x0, toPxY(ym0), x1 - x0 - 1, 6);
  }

  const hubUnstable = state.nodalGershgorinMax >= JBEAM_VERLET_LIMIT;
  for (const beam of state.beams) {
    const na = state.nodes[beam.a];
    const nb = state.nodes[beam.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(toPxX(na.x), toPxY(na.y));
    ctx.lineTo(toPxX(nb.x), toPxY(nb.y));
    ctx.strokeStyle = beamColor(beam, hubUnstable);
    ctx.lineWidth =
      beam.role === "wishbone" || beam.role === "coilover" || beam.role === "tierod"
        ? 3.2
        : beam.role === "upright"
          ? 2.4
          : 1.4;
    ctx.stroke();
  }

  for (let i = 0; i < state.nodes.length; i += 1) {
    const node = state.nodes[i];
    if (node === undefined) {
      continue;
    }
    const px = toPxX(node.x);
    const py = toPxY(node.y);
    const isBreach = node.gershgorinDt >= JBEAM_VERLET_LIMIT;
    const isWarn = !isBreach && node.gershgorinDt >= JBEAM_WARN_LIMIT;

    if (isBreach) {
      ctx.beginPath();
      ctx.arc(px, py, 16, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(248, 114, 114, 0.28)";
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(px, py, i === IDX_HUB ? 8.5 : node.pinned ? 5.2 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = isBreach
      ? "#f87272"
      : isWarn
        ? "#fbbd23"
        : node.pinned
          ? "#93a6c2"
          : i === IDX_HUB
            ? "#36d399"
            : "#e7eef8";
    ctx.fill();
    ctx.strokeStyle = "#090d14";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  const hubMass = numParam(params, "hubMassKg", 6.5);
  const spokeK = numParam(params, "spokeSpring", 140000);
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("2000 Hz JBeam Double-Wishbone & 36-Spoke Hub", 16, 26);

  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = hubUnstable ? "#f87272" : "#9fd0ff";
  ctx.fillText(
    `Hub: ${hubMass.toFixed(1)} kg | k_spoke: ${(spokeK / 1000).toFixed(0)} kN/m | omega_G*dt: ${state.nodalGershgorinMax.toFixed(2)}`,
    16,
    44,
  );
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(
    `Pairwise max(omega*dt): ${state.pairwiseOmegaDtMax.toFixed(2)} (limit 2.00) | Tie-rod: cyan`,
    16,
    60,
  );
  ctx.fillStyle = "#7dd3fc";
  ctx.fillText("Drag wheel hub on left panel to apply lateral force", 16, 76);

  if (hubUnstable) {
    ctx.fillStyle = "rgba(120, 22, 28, 0.86)";
    ctx.strokeStyle = "#f87272";
    ctx.lineWidth = 1.2;
    ctx.fillRect(16, height - 56, panelW - 32, 34);
    ctx.strokeRect(16, height - 56, panelW - 32, 34);
    ctx.fillStyle = "#ffe4e6";
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.fillText(
      "GERSHGORIN BREACH (>2.0): Verlet Nyquist hub blowup safely clamped",
      24,
      height - 35,
    );
  }
}

function renderOscilloscopeRightPanel(
  ctx: CanvasRenderingContext2D,
  leftX: number,
  panelW: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  const pad = 16;
  const ffbLimitNm = numParam(params, "ffbLimitNm", 9);
  const waveX = leftX + pad;
  const waveY = 38;
  const waveW = panelW - pad * 2;
  const waveH = Math.floor(height * 0.41);
  const hudBarH = 22;
  const plotTop = waveY + hudBarH;
  const plotH = waveH - hudBarH;

  ctx.fillStyle = "#0b111b";
  ctx.fillRect(waveX, waveY, waveW, waveH);
  ctx.fillStyle = "#070c14";
  ctx.fillRect(waveX + 1, waveY + 1, waveW - 2, hudBarH - 1);
  ctx.strokeStyle = "#1c2a3f";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(waveX, plotTop);
  ctx.lineTo(waveX + waveW, plotTop);
  ctx.stroke();

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Direct-Drive FFB Torque Oscilloscope (500 Hz, 256 Samples)", waveX, 24);

  const maxScaleNm = 16.0;
  const midY = plotTop + plotH * 0.5;
  const nmToY = (nm: number): number => midY - (nm / maxScaleNm) * (plotH * 0.43);

  ctx.strokeStyle = "rgba(147, 166, 194, 0.25)";
  ctx.beginPath();
  ctx.moveTo(waveX, midY);
  ctx.lineTo(waveX + waveW, midY);
  ctx.stroke();

  const topRailY = nmToY(ffbLimitNm);
  const botRailY = nmToY(-ffbLimitNm);
  ctx.fillStyle = "rgba(248, 114, 114, 0.10)";
  ctx.fillRect(waveX, plotTop, waveW, Math.max(0, topRailY - plotTop));
  ctx.fillRect(waveX, botRailY, waveW, Math.max(0, plotTop + plotH - botRailY));

  ctx.strokeStyle = "rgba(248, 114, 114, 0.78)";
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(waveX, topRailY);
  ctx.lineTo(waveX + waveW, topRailY);
  ctx.moveTo(waveX, botRailY);
  ctx.lineTo(waveX + waveW, botRailY);
  ctx.stroke();
  ctx.setLineDash([]);

  const drawRing = (ring: Float64Array, color: string, lw: number): void => {
    ctx.beginPath();
    for (let n = 0; n < FFB_FFT_SIZE; n += 1) {
      const idx = (state.ringWriteIdx + n) % FFB_FFT_SIZE;
      const val = clamp(ring[idx] ?? 0, -maxScaleNm, maxScaleNm);
      const px = waveX + (waveW * n) / (FFB_FFT_SIZE - 1);
      const py = nmToY(val);
      if (n === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.stroke();
  };

  drawRing(state.ffbRawRing, "rgba(248, 114, 114, 0.35)", 1.2);
  drawRing(state.ffbClippedRing, "#36d399", 1.8);

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.strokeRect(waveX, waveY, waveW, waveH);

  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#f87272";
  ctx.fillText(`Clip Rail: +/-${ffbLimitNm.toFixed(1)} Nm`, waveX + 8, waveY + 15);
  ctx.fillStyle = "#9fd0ff";
  ctx.fillText(
    `Live: ${state.latestFfbNm.toFixed(2)} Nm | Clip: ${(state.ffbClipRatio * 100).toFixed(1)}%`,
    waveX + waveW - 216,
    waveY + 15,
  );

  const fftY = waveY + waveH + 38;
  const fftH = height - fftY - 24;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Hann-Windowed FFB Spectrum (0 to 120 Hz, >35 Hz Rattle Zone)", waveX, fftY - 10);

  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(waveX, fftY, waveW, fftH);
  ctx.strokeRect(waveX, fftY, waveW, fftH);

  const maxFreqHz = 120.0;
  const cutoffX = waveX + (FFB_RATTLE_CUTOFF_HZ / maxFreqHz) * waveW;
  ctx.fillStyle = "rgba(248, 114, 114, 0.13)";
  ctx.fillRect(cutoffX, fftY + 1, waveX + waveW - cutoffX - 1, fftH - 2);
  ctx.strokeStyle = "rgba(248, 114, 114, 0.72)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(cutoffX, fftY);
  ctx.lineTo(cutoffX, fftY + fftH);
  ctx.stroke();
  ctx.setLineDash([]);

  const binHz = FFB_SAMPLE_RATE_HZ / FFB_FFT_SIZE;
  const maxBin = Math.min(FFB_FFT_HALF - 1, Math.floor(maxFreqHz / binHz));
  let peakSpec = 1.2;
  for (let k = 1; k <= maxBin; k += 1) {
    peakSpec = Math.max(peakSpec, state.fftSpectrum[k] ?? 0);
  }

  const barW = Math.max(2.0, waveW / maxBin - 1.2);
  for (let k = 1; k <= maxBin; k += 1) {
    const freq = k * binHz;
    const bh = clamp((state.fftSpectrum[k] ?? 0) / peakSpec, 0, 1) * (fftH - 26);
    const bx = clamp(
      waveX + (freq / maxFreqHz) * waveW - barW * 0.5,
      waveX + 1,
      waveX + waveW - barW - 1,
    );
    ctx.fillStyle = freq > FFB_RATTLE_CUTOFF_HZ ? "#f87272" : "#4da3ff";
    ctx.fillRect(bx, fftY + fftH - 16 - bh, barW, bh);
  }

  ctx.fillStyle = "#93a6c2";
  ctx.font = "10px 'JetBrains Mono', monospace";
  for (const hz of [0, 20, 35, 60, 90, 120]) {
    const tx = waveX + (hz / maxFreqHz) * waveW;
    ctx.fillText(
      `${hz} Hz`,
      Math.min(waveX + waveW - 34, Math.max(waveX + 3, tx - 12)),
      fftY + fftH - 4,
    );
  }

  ctx.fillStyle = "rgba(6, 9, 15, 0.88)";
  ctx.fillRect(cutoffX + 5, fftY + 4, 210, 17);
  ctx.fillStyle = state.rattleEnergyRatio >= 0.3 ? "#f87272" : "#36d399";
  ctx.fillText(
    `>35 Hz Rattle Energy: ${(state.rattleEnergyRatio * 100).toFixed(1)}%`,
    cutoffX + 8,
    fftY + 16,
  );
}

export function renderJbeamFfbCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const splitX = Math.floor(width * 0.5);
  renderSuspensionLeftPanel(ctx, splitX, height, state, params);

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  renderOscilloscopeRightPanel(ctx, splitX, width - splitX, height, state, params);
}
