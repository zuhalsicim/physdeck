// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  NUM_GPUS,
  STENCIL_COLS,
  STENCIL_ROWS,
  TIMELINE_COLS,
  parseSchedulerPolicy,
  type Float32FleetState,
} from "../solvers/float32FleetSolver.ts";
import {
  NUM_DETECTORS,
  OPTICS_SIZE,
  PHANTOM_SIZE,
  parseWaveLabMode,
  type WaveLabMode,
  type WaveTomographyState,
} from "../solvers/waveTomographySolver.ts";
import { numParam, strParam, type DeckParams } from "../types.ts";
import {
  drawMiniVisualKey,
  drawPanelFrame,
  drawScalarGrid,
  measureMonoTextWidth,
} from "./canvasPrimitives.ts";
import {
  INFERNO_LUT,
  PHASE_CYCLIC_LUT,
  THERMAL_ANOMALY_LUT,
  gpuJobColor,
} from "./colorMaps.ts";

function drawWaveConvergenceChart(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  state: WaveTomographyState,
  mode: WaveLabMode,
): void {
  ctx.fillStyle = "#080d15";
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = "#1f2e45";
  ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

  const plotW = Math.max(10, w - 20);
  const plotH = Math.max(10, h - 40);
  const px = x + 10;
  const py = y + 22;

  if (mode === "tomography") {
    const resHist = state.residualHistory;
    const errHist = state.relErrorHistory;
    let maxRes = Math.max(state.morozovFloor * 1.4, 0.1);
    for (const r of resHist) {
      maxRes = Math.max(maxRes, r);
    }

    const floorY = py + plotH * (1.0 - Math.min(1.0, state.morozovFloor / maxRes));
    ctx.strokeStyle = "#fbbd23";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(px, floorY);
    ctx.lineTo(px + plotW, floorY);
    ctx.stroke();
    ctx.setLineDash([]);

    if (resHist.length > 1) {
      ctx.strokeStyle = state.residualNorm < state.morozovFloor ? "#f87272" : "#4da3ff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < resHist.length; i += 1) {
        const vx = px + (i / (resHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.min(1.0, (resHist[i] ?? 0) / maxRes));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    if (errHist.length > 1) {
      ctx.strokeStyle = "#36d399";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < errHist.length; i += 1) {
        const vx = px + (i / (errHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.min(1.0, (errHist[i] ?? 0) / 1.15));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    const errStr = `RelErr:${(state.relativeL2Error * 100).toFixed(1)}%`;
    ctx.fillStyle = state.residualNorm < state.morozovFloor ? "#f87272" : "#8cc4ff";
    ctx.fillText(`Res:${state.residualNorm.toFixed(2)}`, x + 8, y + 14);
    ctx.fillStyle = "#fbbd23";
    ctx.fillText(`Floor:${state.morozovFloor.toFixed(2)}`, x + Math.floor(w * 0.34), y + 14);
    ctx.fillStyle = "#36d399";
    ctx.fillText(errStr, Math.max(x + 150, x + w - 8 - measureMonoTextWidth(ctx, errStr)), y + 14);

    ctx.fillStyle = "#93a6c2";
    ctx.fillText(
      state.residualNorm < state.morozovFloor && state.cachedNoiseSigma > 0
        ? "OVERFITTING NOISE (< MOROZOV FLOOR)"
        : "Blue: Residual | Yellow: Noise Floor",
      x + 8,
      y + h - 5,
    );
  } else {
    const corrHist = state.correlationHistory;
    if (corrHist.length > 1) {
      ctx.strokeStyle = "#36d399";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < corrHist.length; i += 1) {
        const vx = px + (i / (corrHist.length - 1)) * plotW;
        const vy = py + plotH * (1.0 - Math.max(0.0, Math.min(1.0, corrHist[i] ?? 0)));
        if (i === 0) {
          ctx.moveTo(vx, vy);
        } else {
          ctx.lineTo(vx, vy);
        }
      }
      ctx.stroke();
    }

    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    const energyStr = `Parseval E:${state.focalEnergy.toFixed(4)}`;
    ctx.fillStyle = "#36d399";
    ctx.fillText(`Focal Corr:${(state.focalCorrelation * 100).toFixed(1)}%`, x + 8, y + 14);
    ctx.fillStyle = "#8cc4ff";
    ctx.fillText(energyStr, Math.max(x + 135, x + w - 8 - measureMonoTextWidth(ctx, energyStr)), y + 14);
    ctx.fillStyle = "#93a6c2";
    ctx.fillText("Drag Panel 1 to paint phase aberrations", x + 8, y + h - 5);
  }
}

export function renderWaveTomographyCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: WaveTomographyState,
  params: DeckParams,
): void {
  const mode = parseWaveLabMode(strParam(params, "labMode", "tomography"));
  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const margin = 12;
  const gap = 12;
  const panelW = Math.floor((width - margin * 2 - gap * 2) / 3);
  const panelH = height - margin * 2;
  const p1x = margin;
  const p2x = margin + panelW + gap;
  const p3x = margin + (panelW + gap) * 2;
  const py = margin;

  const innerPad = 12;
  const headerH = 46;
  const squareBox = Math.min(panelW - innerPad * 2, Math.floor((panelH - headerH - 28) * 0.62));
  const squareOffsetX = Math.floor((panelW - squareBox) * 0.5);
  const keyY = py + headerH + squareBox + 14;
  const keyH = Math.max(80, py + panelH - keyY - 10);

  if (mode === "tomography") {
    drawPanelFrame(ctx, p1x, py, panelW, panelH, "1. Ground Truth Phantom x_true", `Shepp-Logan ${PHANTOM_SIZE}x${PHANTOM_SIZE} | ||x||_2 = ${state.xTrueNorm.toFixed(2)}`);
    drawScalarGrid(ctx, state.xTrue, PHANTOM_SIZE, PHANTOM_SIZE, p1x + squareOffsetX, py + headerH + 4, squareBox, squareBox, 0.0, 1.0, INFERNO_LUT);
    drawMiniVisualKey(ctx, p1x + innerPad, keyY, panelW - innerPad * 2, keyH, INFERNO_LUT, "0.0 Air/Void", "1.0 Dense Bone", [
      "True slice inside the CT scanner.",
      "Hidden from solver; scores RelErr.",
      "Drag Panel 1 or 3 to add recon artifact.",
    ]);

    let maxSino = 0.5;
    for (let i = 0; i < state.radon.numRows; i += 1) {
      maxSino = Math.max(maxSino, state.sinogramNoisy[i] ?? 0);
    }
    drawPanelFrame(ctx, p2x, py, panelW, panelH, "2. Noisy Sparse Sinogram y = R x + eta", `${state.radon.numAngles} views x ${NUM_DETECTORS} bins | sigma=${state.cachedNoiseSigma.toFixed(3)}`);
    drawScalarGrid(ctx, state.sinogramNoisy, NUM_DETECTORS, state.radon.numAngles, p2x + squareOffsetX, py + headerH + 4, squareBox, squareBox, -0.1, maxSino, INFERNO_LUT);
    drawMiniVisualKey(ctx, p2x + innerPad, keyY, panelW - innerPad * 2, keyH, INFERNO_LUT, "Low Ray Sum", `Max=${maxSino.toFixed(1)}`, [
      `Each row = 1 X-ray angle (${state.radon.numAngles} views).`,
      `m=${state.radon.numRows} noisy rays vs 2,304 px.`,
      "Morozov Floor = expected noise norm.",
    ]);

    const regLambda = numParam(params, "regLambda", 0.04);
    drawPanelFrame(ctx, p3x, py, panelW, panelH, "3. Reconstruction & Morozov Curve", `Iter ${state.tomoIteration} | lambda=${regLambda.toFixed(3)} | PSNR=${state.psnrDb.toFixed(1)} dB`);
    drawScalarGrid(ctx, state.xRecon, PHANTOM_SIZE, PHANTOM_SIZE, p3x + squareOffsetX, py + headerH + 4, squareBox, squareBox, 0.0, 1.05, INFERNO_LUT);
    drawWaveConvergenceChart(ctx, p3x + innerPad, keyY, panelW - innerPad * 2, keyH, state, mode);
  } else {
    drawPanelFrame(ctx, p1x, py, panelW, panelH, "1. Aperture Phase Mask phi(x, y)", `${OPTICS_SIZE}x${OPTICS_SIZE} rad in [-pi, pi] | E_in=${state.apertureEnergy.toFixed(4)}`);
    drawScalarGrid(ctx, state.phaseMask, OPTICS_SIZE, OPTICS_SIZE, p1x + squareOffsetX, py + headerH + 4, squareBox, squareBox, -Math.PI, Math.PI, PHASE_CYCLIC_LUT);
    drawMiniVisualKey(ctx, p1x + innerPad, keyY, panelW - innerPad * 2, keyH, PHASE_CYCLIC_LUT, "-pi rad", "+pi rad", [
      "Phase delay mask [-pi, pi] across pupil.",
      "2D FFT tunes phase to shape far-field.",
      "Drag Panel 1 to paint phase aberrations.",
    ]);

    let maxTarget = 1e-6;
    for (const v of state.targetIntensity) {
      maxTarget = Math.max(maxTarget, v);
    }
    drawPanelFrame(ctx, p2x, py, panelW, panelH, "2. Target Focal Intensity I_target", `Pattern: ${state.cachedTargetPattern} (64x64 Fraunhofer)`);
    drawScalarGrid(ctx, state.targetIntensity, OPTICS_SIZE, OPTICS_SIZE, p2x + squareOffsetX, py + headerH + 4, squareBox, squareBox, 0.0, maxTarget, INFERNO_LUT);
    drawMiniVisualKey(ctx, p2x + innerPad, keyY, panelW - innerPad * 2, keyH, INFERNO_LUT, "0.0 Dark", "Peak Focal Power", [
      "Desired far-field laser diffraction trap.",
      "Unitary 2D FFT redirects wave energy",
      "losslessly (sum |u|^2 = sum |U|^2 = 1).",
    ]);

    let maxFocal = maxTarget;
    for (const v of state.focalIntensity) {
      maxFocal = Math.max(maxFocal, v);
    }
    drawPanelFrame(ctx, p3x, py, panelW, panelH, "3. Diffracted Focal Plane |F(A e^{i phi})|^2", `GS Iter ${state.opticsIteration} | Corr ${(state.focalCorrelation * 100).toFixed(1)}%`);
    drawScalarGrid(ctx, state.focalIntensity, OPTICS_SIZE, OPTICS_SIZE, p3x + squareOffsetX, py + headerH + 4, squareBox, squareBox, 0.0, maxFocal * 0.85, INFERNO_LUT);
    drawWaveConvergenceChart(ctx, p3x + innerPad, keyY, panelW - innerPad * 2, keyH, state, mode);
  }
}

function drawAnomalyGrid(
  ctx: CanvasRenderingContext2D,
  mode: "raw" | "shifted" | "exact",
  state: Float32FleetState,
  px: number,
  py: number,
  pw: number,
  ph: number,
  maxAnom: number,
): void {
  const cellW = pw / STENCIL_COLS;
  const cellH = ph / STENCIL_ROWS;
  const baseK = state.cachedBaseTempK;
  const rawBase32 = Math.fround(baseK);
  const span = Math.max(1e-7, maxAnom * 1.15);

  for (let r = 0; r < STENCIL_ROWS; r += 1) {
    const y0 = Math.floor(py + r * cellH);
    const y1 = Math.ceil(py + (r + 1) * cellH);
    for (let c = 0; c < STENCIL_COLS; c += 1) {
      const idx = r * STENCIL_COLS + c;
      const anom =
        mode === "raw"
          ? (state.rawF32[idx] ?? rawBase32) - rawBase32
          : mode === "shifted"
            ? (state.shiftedF32[idx] ?? 0)
            : (state.exactF64[idx] ?? baseK) - baseK;

      const norm = Math.max(0.0, Math.min(1.0, (anom + span * 0.08) / span));
      ctx.fillStyle = THERMAL_ANOMALY_LUT[Math.min(255, Math.floor(norm * 255))] ?? "rgb(10,22,46)";

      const x0 = Math.floor(px + c * cellW);
      const x1 = Math.ceil(px + (c + 1) * cellW);
      const w = Math.max(1, x1 - x0);
      const h = Math.max(1, y1 - y0);
      ctx.fillRect(x0, y0, w, h);

      if (mode === "raw" && (state.stagnantMask[idx] ?? 0) === 1 && (r + c) % 3 === 0) {
        ctx.fillStyle = "rgba(248, 114, 114, 0.34)";
        ctx.fillRect(x0, y0, Math.max(1, w - 1), Math.max(1, h - 1));
      }
    }
  }
}

export function renderFloat32FleetCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: Float32FleetState,
  params: DeckParams,
): void {
  const policy = parseSchedulerPolicy(strParam(params, "schedulerPolicy", "backfill"));
  const forcingAmp = numParam(params, "forcingAmplitude", 6e-6);

  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const pad = 12;
  const topH = Math.floor((height - pad * 3) * 0.5);
  const botY = pad * 2 + topH;
  const botH = height - botY - pad;

  ctx.fillStyle = "#0d1420";
  ctx.fillRect(pad, pad, width - pad * 2, topH);
  ctx.strokeStyle = "#24344d";
  ctx.lineWidth = 1;
  ctx.strokeRect(pad + 0.5, pad + 0.5, width - pad * 2 - 1, topH - 1);

  const halfUlp = state.ulpAtBaseK * 0.5;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 13px Inter, Segoe UI, sans-serif";
  ctx.fillText(
    `Atmospheric 5-Point Radiative Stencil | T0 = ${state.cachedBaseTempK.toFixed(2)} K | 0.5*ulp(f32) = ${halfUlp.toExponential(2)} K | Forcing = ${forcingAmp.toExponential(2)} K/step`,
    pad + 12,
    pad + 20,
  );

  let maxAnom = Math.max(forcingAmp * 12.0, 2e-5);
  for (let i = 0; i < STENCIL_COLS * STENCIL_ROWS; i += 1) {
    maxAnom = Math.max(maxAnom, Math.abs((state.exactF64[i] ?? state.cachedBaseTempK) - state.cachedBaseTempK));
  }

  const innerGap = 12;
  const subW = Math.floor((width - pad * 2 - 24 - innerGap * 2) / 3);
  const gridY = pad + 62;
  const gridH = Math.max(70, topH - 83);

  const panels = [
    {
      mode: "raw" as const,
      title: `A. Raw Float32 (${state.cachedBaseTempK.toFixed(2)} K + dT)`,
      badge: `Stagnant: ${(state.stagnantCellFraction * 100).toFixed(1)}% (${state.stagnantCellFraction > 0.5 ? "Frozen" : "Updating"})`,
      color: state.stagnantCellFraction > 0.5 ? "#f87272" : "#fbbd23",
    },
    {
      mode: "shifted" as const,
      title: "B. Shifted Float32 (dT = T - T0)",
      badge: `RelErr vs f64: ${state.shiftedRelativeError.toExponential(1)}`,
      color: "#36d399",
    },
    {
      mode: "exact" as const,
      title: "C. Exact Float64 Ground Truth",
      badge: `Peak dT: +${maxAnom.toExponential(2)} K`,
      color: "#8cc4ff",
    },
  ];

  for (let p = 0; p < panels.length; p += 1) {
    const spec = panels[p];
    if (spec === undefined) {
      continue;
    }
    const gx = pad + 12 + p * (subW + innerGap);
    ctx.font = "600 11px JetBrains Mono, Consolas, monospace";
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(spec.title, gx, pad + 36);

    ctx.fillStyle = "#080d15";
    ctx.fillRect(gx, pad + 41, subW, 17);
    ctx.strokeStyle = "#1f2e45";
    ctx.strokeRect(gx + 0.5, pad + 41.5, subW - 1, 16);

    ctx.font = "600 10.5px JetBrains Mono, Consolas, monospace";
    ctx.fillStyle = spec.color;
    ctx.fillText(spec.badge, gx + 7, pad + 53);

    drawAnomalyGrid(ctx, spec.mode, state, gx, gridY, subW, gridH, maxAnom);
    ctx.strokeStyle = "#2b3e5c";
    ctx.strokeRect(gx + 0.5, gridY + 0.5, subW - 1, gridH - 1);
  }

  ctx.fillStyle = "#93a6c2";
  ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
  ctx.fillText(
    `Step ${state.stencilStep} | Red stipple on Panel A marks cells where dT_exact > 0 but fl32(T + dT) == T (energy loss ${(state.rawRelativeEnergyLoss * 100).toFixed(1)}%)`,
    pad + 12,
    pad + topH - 7,
  );

  ctx.fillStyle = "#0d1420";
  ctx.fillRect(pad, botY, width - pad * 2, botH);
  ctx.strokeStyle = "#24344d";
  ctx.strokeRect(pad + 0.5, botY + 0.5, width - pad * 2 - 1, botH - 1);

  const policyTitle =
    policy === "backfill"
      ? "EASY-Backfill (Shadow Reservation Packing)"
      : "Strict FIFO (Head-of-Line Barrier Blocking)";
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 13px Inter, Segoe UI, sans-serif";
  ctx.fillText(`8-GPU Cluster Discrete-Event Replay | Policy: ${policyTitle} | Tick ${state.clusterTick}`, pad + 12, botY + 20);

  const laneLabelW = 52;
  const queuePanelW = 224;
  const ganttX = pad + 12 + laneLabelW;
  const ganttW = Math.max(120, width - pad * 2 - 24 - laneLabelW - queuePanelW - 14);
  const ganttY = botY + 32;
  const ganttH = Math.max(96, botH - 56);
  const laneH = ganttH / NUM_GPUS;

  ctx.fillStyle = "#070c14";
  ctx.fillRect(ganttX, ganttY, ganttW, ganttH);

  ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
  for (let g = 0; g < NUM_GPUS; g += 1) {
    const ly = ganttY + g * laneH;
    ctx.fillStyle = "#93a6c2";
    ctx.fillText(`GPU ${g}`, pad + 14, ly + laneH * 0.68);
    ctx.strokeStyle = "#162235";
    ctx.beginPath();
    ctx.moveTo(ganttX, ly);
    ctx.lineTo(ganttX + ganttW, ly);
    ctx.stroke();
  }

  const colW = ganttW / TIMELINE_COLS;
  const startColOffset = TIMELINE_COLS - state.timeline.length;
  for (let t = 0; t < state.timeline.length; t += 1) {
    const snap = state.timeline[t];
    if (snap === undefined) {
      continue;
    }
    const cx = ganttX + (startColOffset + t) * colW;
    for (let g = 0; g < NUM_GPUS; g += 1) {
      const cell = snap.lanes[g];
      if (cell === undefined) {
        continue;
      }
      const cy = ganttY + g * laneH + 1;
      const ch = Math.max(2, laneH - 2);
      if (cell.jobId > 0) {
        ctx.fillStyle = gpuJobColor(cell.gpusRequired, cell.wasBackfilled);
        ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), ch);
        if (state.pinnedBarrierJobId !== null && cell.jobId === state.pinnedBarrierJobId) {
          ctx.fillStyle = "#fdf4ff";
          ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), 2);
        }
      } else if (cell.holBlocked) {
        ctx.fillStyle = "rgba(248, 114, 114, 0.20)";
        ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), ch);
      }
    }
  }

  ctx.strokeStyle = "#2b3e5c";
  ctx.strokeRect(ganttX + 0.5, ganttY + 0.5, ganttW - 1, ganttH - 1);

  ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
  for (const [color, text, dx] of [
    ["#60a5fa", "1-2 GPU", 0],
    ["#fbbd23", "4 GPU", 70],
    ["#e879f9", "8 GPU Barrier", 124],
    ["#36d399", "EASY-Backfilled", 230],
    ["#f87272", "HOL Blocked Idle Slot", 352],
  ] as const) {
    ctx.fillStyle = color;
    ctx.fillText(text, ganttX + dx, botY + botH - 7);
  }

  const qx = ganttX + ganttW + 14;
  const pinnedWaitIdx =
    state.pinnedBarrierJobId !== null
      ? state.waitQueue.findIndex((j) => j.id === state.pinnedBarrierJobId)
      : -1;
  const pinnedRunning =
    state.pinnedBarrierJobId !== null
      ? state.runningJobs.find((j) => j.id === state.pinnedBarrierJobId)
      : undefined;

  ctx.fillStyle = "#09101b";
  ctx.fillRect(qx, ganttY, queuePanelW, ganttH);
  ctx.strokeStyle = state.barrierFlashTicks > 0 || pinnedWaitIdx >= 0 ? "#e879f9" : "#24344d";
  ctx.lineWidth = state.barrierFlashTicks > 0 ? 1.6 : 1;
  ctx.strokeRect(qx + 0.5, ganttY + 0.5, queuePanelW - 1, ganttH - 1);
  ctx.lineWidth = 1;

  ctx.fillStyle = "#c8d7ec";
  ctx.font = "600 11px JetBrains Mono, Consolas, monospace";
  ctx.fillText(`Waiting Queue (${state.waitQueue.length} jobs)`, qx + 10, ganttY + 17);

  const maxSlots = pinnedRunning !== undefined ? 5 : 6;
  const pinOffscreen = pinnedWaitIdx >= maxSlots;
  const headCount = Math.min(pinOffscreen ? maxSlots - 1 : maxSlots, state.waitQueue.length);

  for (let i = 0; i < headCount; i += 1) {
    const qj = state.waitQueue[i];
    if (qj === undefined) {
      continue;
    }
    const ry = ganttY + 25 + i * 23;
    const isPinned = qj.id === state.pinnedBarrierJobId;
    ctx.fillStyle = isPinned
      ? "rgba(232, 121, 249, 0.28)"
      : i === 0 && qj.gpusRequired >= 4
        ? "rgba(232, 121, 249, 0.14)"
        : "#111b2b";
    ctx.fillRect(qx + 8, ry, queuePanelW - 16, 20);
    if (isPinned) {
      ctx.strokeStyle = "#e879f9";
      ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 19);
    }
    ctx.fillStyle = gpuJobColor(qj.gpusRequired, false);
    ctx.fillRect(qx + 8, ry, 4, 20);
    ctx.fillStyle = isPinned ? "#fdf4ff" : "#e7eef8";
    ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
    const suffix = isPinned ? " [NEW]" : ` w=${state.clusterTick - qj.submitTick}t`;
    ctx.fillText(`J#${qj.id} ${qj.gpusRequired}xGPU d=${qj.durationTicks}t${suffix}`, qx + 16, ry + 14);
  }

  if (pinOffscreen) {
    const pinnedJob = state.waitQueue[pinnedWaitIdx];
    if (pinnedJob !== undefined) {
      const ry = ganttY + 25 + (maxSlots - 1) * 23;
      ctx.fillStyle = "rgba(232, 121, 249, 0.28)";
      ctx.fillRect(qx + 8, ry, queuePanelW - 16, 20);
      ctx.strokeStyle = "#e879f9";
      ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 19);
      ctx.fillStyle = "#e879f9";
      ctx.fillRect(qx + 8, ry, 4, 20);
      ctx.fillStyle = "#fdf4ff";
      ctx.font = "600 10px JetBrains Mono, Consolas, monospace";
      ctx.fillText(`Pinned (#${pinnedWaitIdx + 1}): J#${pinnedJob.id} 8xGPU`, qx + 16, ry + 14);
    }
  }

  if (pinnedRunning !== undefined) {
    const ry = ganttY + ganttH - 24;
    ctx.fillStyle = "rgba(54, 211, 153, 0.18)";
    ctx.fillRect(qx + 8, ry, queuePanelW - 16, 19);
    ctx.strokeStyle = "#36d399";
    ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 18);
    ctx.fillStyle = "#6ee7b7";
    ctx.font = "600 10px JetBrains Mono, Consolas, monospace";
    ctx.fillText(`Running Barrier: J#${pinnedRunning.id} (8xGPU)`, qx + 14, ry + 13);
  }

  if (state.waitQueue.length === 0 && pinnedRunning === undefined) {
    ctx.fillStyle = "#36d399";
    ctx.font = "11px JetBrains Mono, Consolas, monospace";
    ctx.fillText("Queue drained (0 waiting)", qx + 12, ganttY + 46);
  }
}
