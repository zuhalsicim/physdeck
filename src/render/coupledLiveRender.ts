// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { JBEAM_GERSHGORIN_LIMIT } from "../math/gershgorin.ts";
import { clamp } from "../math/scalar.ts";
import {
  COUPLED_HISTORY_LEN,
  COUPLED_IDX_HUB_NODE,
  COUPLED_WHEEL_RAD_M,
  type CoupledFrameState,
} from "../solvers/coupledFrameSolver.ts";
import {
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_PAGE_COUNT,
  type VramSuballocState,
} from "../solvers/vramSuballocSolver.ts";

export function renderCoupledLiveCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: CoupledFrameState,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  const originX = splitX * 0.62;
  const originY = height * 0.53;
  const scale = Math.min(splitX, height) * 0.52;
  const toX = (xm: number): number => originX + xm * scale;
  const toY = (ym: number): number => originY - ym * scale;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Coupled 2000 Hz Soft-Body Frame (Candidate vs Repaired)", 16, 24);

  const breach = state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = breach ? "#f87272" : "#9fd0ff";
  ctx.fillText(
    `Candidate r_max: ${state.candMaxRatio.toFixed(2)} / 2.00 | Pairwise: ${state.pairwiseMaxRatio.toFixed(2)}`,
    16,
    42,
  );
  ctx.fillStyle = showRepaired ? "#36d399" : "#93a6c2";
  ctx.fillText(
    showRepaired
      ? `Repaired Fallback ON: r_rep = ${state.repMaxRatio.toFixed(2)} (teal twin overlaid)`
      : "Repaired Fallback OFF: unmitigated candidate stiffness active",
    16,
    58,
  );

  const groundY = toY(-COUPLED_WHEEL_RAD_M + 0.008);
  ctx.fillStyle = "rgba(32, 45, 66, 0.78)";
  ctx.fillRect(16, groundY, splitX - 32, height - groundY - 16);

  if (showRepaired) {
    ctx.strokeStyle = "rgba(54, 211, 153, 0.55)";
    ctx.lineWidth = 2.0;
    for (const b of state.repBeams) {
      const na = state.repNodes[b.a];
      const nb = state.repNodes[b.b];
      if (na !== undefined && nb !== undefined) {
        ctx.beginPath();
        ctx.moveTo(toX(na.x), toY(na.y));
        ctx.lineTo(toX(nb.x), toY(nb.y));
        ctx.stroke();
      }
    }
  }

  for (const b of state.candBeams) {
    const na = state.candNodes[b.a];
    const nb = state.candNodes[b.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(toX(na.x), toY(na.y));
    ctx.lineTo(toX(nb.x), toY(nb.y));
    ctx.strokeStyle =
      b.isSpoke && breach
        ? "rgba(248, 114, 114, 0.9)"
        : b.isSpoke
          ? "rgba(125, 211, 252, 0.72)"
          : "#9fb6d6";
    ctx.lineWidth = b.isSpoke ? 1.4 : 2.6;
    ctx.stroke();
  }

  for (let i = 0; i < state.candNodes.length; i += 1) {
    const node = state.candNodes[i];
    if (node === undefined) {
      continue;
    }
    ctx.beginPath();
    ctx.arc(toX(node.x), toY(node.y), i === COUPLED_IDX_HUB_NODE ? 7.5 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle =
      node.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT
        ? "#f87272"
        : node.pinned
          ? "#93a6c2"
          : i === COUPLED_IDX_HUB_NODE
            ? "#36d399"
            : "#e7eef8";
    ctx.fill();
  }

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  const rx = splitX + 16;
  const rw = width - splitX - 32;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("16 MB Vulkan Page Arena (4,096 x 4 KB Pages) & Coupled Defect", rx, 24);

  const drawPageStrip = (
    arena: VramSuballocState,
    topY: number,
    stripH: number,
    label: string,
    labelColor: string,
  ): void => {
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillStyle = labelColor;
    ctx.fillText(label, rx, topY - 5);
    ctx.fillStyle = "#0b111b";
    ctx.fillRect(rx, topY, rw, stripH);

    const bins = 128;
    const pagesPerBin = Math.floor(VRAM_PAGE_COUNT / bins);
    const binW = rw / bins;

    for (let b = 0; b < bins; b += 1) {
      let hasHazard = false;
      let hasOpt = false;
      let hasLin = false;
      let hasShared = false;
      const baseP = b * pagesPerBin;
      for (let p = 0; p < pagesPerBin; p += 1) {
        const code = arena.pageHeatmap[baseP + p] ?? 0;
        if (code === PAGE_HAZARD_CONFLICT) {
          hasHazard = true;
          break;
        } else if (code === PAGE_SAME_KIND_SHARED) {
          hasShared = true;
        } else if (code === PAGE_OPTIMAL_ONLY) {
          hasOpt = true;
        } else if (code === PAGE_LINEAR_ONLY) {
          hasLin = true;
        }
      }
      if (hasHazard || hasShared || hasOpt || hasLin) {
        ctx.fillStyle = hasHazard
          ? "#f87272"
          : hasShared
            ? "#36d399"
            : hasOpt
              ? "#fbbd23"
              : "#4da3ff";
        ctx.fillRect(rx + b * binW, topY + 2, Math.max(1.5, binW - 0.6), stripH - 4);
      }
    }
    ctx.strokeStyle = "#24334a";
    ctx.lineWidth = 1;
    ctx.strokeRect(rx, topY, rw, stripH);
  };

  drawPageStrip(
    state.candArena,
    54,
    68,
    `Candidate (256 B naive align): ${state.candArena.granularityHazardPages} aliasing pages`,
    state.candArena.granularityHazardPages > 0 ? "#f87272" : "#9fd0ff",
  );

  if (showRepaired) {
    drawPageStrip(
      state.repArena,
      148,
      68,
      `Repaired (4096 B page guard): ${state.repArena.granularityHazardPages} aliasing pages`,
      "#36d399",
    );
  } else {
    ctx.fillStyle = "#0b111b";
    ctx.strokeStyle = "#24334a";
    ctx.fillRect(rx, 148, rw, 68);
    ctx.strokeRect(rx, 148, rw, 68);
    ctx.fillStyle = "#93a6c2";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText("Enable Show Repaired Fallback to compare guarded 4 KB layout", rx + 12, 186);
  }

  const chartY = 252;
  const chartH = height - chartY - 24;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Coupled Invariant Defect Timeline (Gershgorin Excess + 4 KB Collisions)", rx, chartY - 8);
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, chartY, rw, chartH);
  ctx.strokeRect(rx, chartY, rw, chartH);

  let peakD = 2.0;
  for (let i = 0; i < COUPLED_HISTORY_LEN; i += 1) {
    peakD = Math.max(peakD, state.candDefectRing[i] ?? 0, state.repDefectRing[i] ?? 0);
  }

  const plotTrace = (ring: Float64Array, color: string): void => {
    ctx.beginPath();
    for (let n = 0; n < COUPLED_HISTORY_LEN; n += 1) {
      const val = ring[(state.ringIdx + n) % COUPLED_HISTORY_LEN] ?? 0;
      const px = rx + (rw * n) / (COUPLED_HISTORY_LEN - 1);
      const py = chartY + chartH - 14 - clamp(val / peakD, 0, 1) * (chartH - 28);
      if (n === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.9;
    ctx.stroke();
  };

  plotTrace(state.candDefectRing, "#f87272");
  if (showRepaired) {
    plotTrace(state.repDefectRing, "#36d399");
  }

  const inspectedCode =
    (showRepaired
      ? state.repArena.pageHeatmap[state.inspectedPage]
      : state.candArena.pageHeatmap[state.inspectedPage]) ?? 0;
  ctx.fillStyle = "#93a6c2";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillText(
    `Inspected 4 KB Page #${state.inspectedPage} | State code: ${inspectedCode} | Drop JSON or .jbeam anytime`,
    rx + 8,
    chartY + chartH - 4,
  );
}
