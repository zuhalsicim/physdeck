// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { JBEAM_GERSHGORIN_LIMIT } from "../math/gershgorin.ts";
import { clamp } from "../math/scalar.ts";
import type {
  ParsedJbeamOverlay,
  ParsedSuballocOverlay,
  PhysDeckTraceV1,
  TraceParseSuccess,
} from "../parsers/traceTypes.ts";
import {
  syncCoupledModeWithParams,
  type CoupledFrameState,
} from "../solvers/coupledFrameSolver.ts";
import { boolParam, type DeckParams } from "../types.ts";
import { verdictBadgeColor } from "./colorMaps.ts";
import { renderCoupledLiveCanvas } from "./coupledLiveRender.ts";

export { renderCoupledLiveCanvas };

export function renderJbeamOverlayCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  overlay: ParsedJbeamOverlay,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (const node of overlay.nodes) {
    minX = Math.min(minX, node.x);
    maxX = Math.max(maxX, node.x);
    minY = Math.min(minY, node.y);
    maxY = Math.max(maxY, node.y);
    minZ = Math.min(minZ, node.z);
    maxZ = Math.max(maxZ, node.z);
  }
  const useZ = maxY - minY < 1e-4 && maxZ - minZ >= 1e-4;
  const loV = useZ ? minZ : minY;
  const hiV = useZ ? maxZ : maxY;
  const spanU = Math.max(0.1, maxX - minX);
  const spanV = Math.max(0.1, hiV - loV);

  const pad = 44;
  const scale = Math.min((splitX - pad * 2) / spanU, (height - 110 - pad) / spanV);
  const midU = 0.5 * (minX + maxX);
  const midV = 0.5 * (loV + hiV);
  const mapU = (u: number): number => splitX * 0.5 + (u - midU) * scale;
  const mapV = (v: number): number => height * 0.55 - (v - midV) * scale;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(`JBeam 2000 Hz Graph: ${overlay.partName}`, 16, 24);
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(
    `Verdict: ${trace.verdict} | Max r_i: ${overlay.maxGershgorinRatio.toFixed(2)} | Pairwise: ${overlay.maxPairwiseRatio.toFixed(2)}`,
    16,
    42,
  );
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(
    `Nodes: ${overlay.nodes.length} | Beams: ${overlay.beams.length} | dt = ${(overlay.dtSec * 1000).toFixed(2)} ms`,
    16,
    58,
  );

  const phaseOsc = Math.sin(playheadIdx * 0.9);
  for (const b of overlay.beams) {
    const n1 = overlay.nodes[b.idx1];
    const n2 = overlay.nodes[b.idx2];
    if (n1 === undefined || n2 === undefined) {
      continue;
    }
    const edgeUnstable =
      !showRepaired &&
      (n1.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT || n2.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT);
    ctx.beginPath();
    ctx.moveTo(mapU(n1.x), mapV(useZ ? n1.z : n1.y));
    ctx.lineTo(mapU(n2.x), mapV(useZ ? n2.z : n2.y));
    ctx.strokeStyle = edgeUnstable
      ? "rgba(248, 114, 114, 0.88)"
      : showRepaired && b.repairedSpring < b.beamSpring
        ? "rgba(54, 211, 153, 0.85)"
        : "rgba(125, 211, 252, 0.68)";
    ctx.lineWidth = edgeUnstable ? 2.0 : 1.5;
    ctx.stroke();
  }

  for (const node of overlay.nodes) {
    const activeRatio = showRepaired ? node.repairedRatio : node.gershgorinRatio;
    const unstable = activeRatio > JBEAM_GERSHGORIN_LIMIT;
    const jitter = unstable ? phaseOsc * 4.5 : 0;
    const px = mapU(node.x) + jitter;
    const py = mapV(useZ ? node.z : node.y) - jitter;
    if (unstable) {
      ctx.beginPath();
      ctx.arc(px, py, 13, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(248, 114, 114, 0.25)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(px, py, node.degree >= 6 ? 6.5 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = unstable ? "#f87272" : showRepaired ? "#36d399" : "#e7eef8";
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
  ctx.fillText("Nodal Gershgorin Eigenvalue Ratio r_i = dt^2 * sum(2*k_ij / m_i)", rx, 24);

  const sortedNodes = [...overlay.nodes]
    .sort((a, b) => b.gershgorinRatio - a.gershgorinRatio)
    .slice(0, 12);
  const maxBarScale = Math.max(2.6, overlay.maxGershgorinRatio * 1.12);
  const boxY = 46;
  const boxH = height - boxY - 24;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, boxY, rw, boxH);
  ctx.strokeRect(rx, boxY, rw, boxH);

  const barStartX = rx + 92;
  const barMaxW = rw - 112;
  const limitX = barStartX + (JBEAM_GERSHGORIN_LIMIT / maxBarScale) * barMaxW;
  ctx.strokeStyle = "rgba(248, 114, 114, 0.8)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(limitX, boxY + 8);
  ctx.lineTo(limitX, boxY + boxH - 22);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#f87272";
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.fillText("r = 2.00 limit", Math.min(rx + rw - 88, limitX + 4), boxY + 18);

  const rowH = Math.min(36, Math.floor((boxH - 36) / Math.max(1, sortedNodes.length)));
  for (let i = 0; i < sortedNodes.length; i += 1) {
    const node = sortedNodes[i];
    if (node === undefined) {
      continue;
    }
    const ry = boxY + 28 + i * rowH;
    ctx.fillStyle = "#e7eef8";
    ctx.font = "10.5px 'JetBrains Mono', monospace";
    ctx.fillText(node.id.slice(0, 10), rx + 8, ry + 12);

    const candW = clamp(node.gershgorinRatio / maxBarScale, 0, 1) * barMaxW;
    ctx.fillStyle = node.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT ? "#f87272" : "#4da3ff";
    ctx.fillRect(barStartX, ry + 2, Math.max(2, candW), showRepaired ? 7 : 13);

    if (showRepaired) {
      const repW = clamp(node.repairedRatio / maxBarScale, 0, 1) * barMaxW;
      ctx.fillStyle = "#36d399";
      ctx.fillRect(barStartX, ry + 11, Math.max(2, repW), 7);
    }
  }
}

export function renderSuballocOverlayCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  overlay: ParsedSuballocOverlay,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  const stepIdx = clamp(playheadIdx, 0, Math.max(0, overlay.steps.length - 1));
  const snap = overlay.steps[stepIdx];

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(`Candidate vs Repaired Pages (Granularity ${overlay.granularity} B)`, 16, 24);
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(`Op ${stepIdx + 1}/${overlay.steps.length}: ${snap?.label ?? "idle"}`, 16, 42);

  const drawGrid = (
    states: readonly number[],
    topY: number,
    title: string,
    titleColor: string,
  ): void => {
    ctx.fillStyle = titleColor;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText(title, 16, topY - 6);

    const visible = Math.min(64, Math.max(16, states.length));
    const cols = 16;
    const rows = Math.ceil(visible / cols);
    const cellW = Math.floor((splitX - 36) / cols);
    const cellH = Math.min(24, Math.floor(150 / Math.max(1, rows)));

    for (let p = 0; p < visible; p += 1) {
      const code = states[p] ?? 0;
      ctx.fillStyle =
        code === 4
          ? "#f87272"
          : code === 3
            ? "#36d399"
            : code === 2
              ? "#fbbd23"
              : code === 1
                ? "#4da3ff"
                : "#111927";
      ctx.fillRect(
        16 + (p % cols) * cellW,
        topY + Math.floor(p / cols) * cellH,
        cellW - 2,
        cellH - 2,
      );
    }
  };

  drawGrid(
    snap?.candidatePageStates ?? [],
    78,
    `Candidate Pages (${snap?.candidateCollisionPages.length ?? 0} aliasing collisions in red)`,
    (snap?.candidateCollisionPages.length ?? 0) > 0 ? "#f87272" : "#9fd0ff",
  );
  if (showRepaired) {
    drawGrid(
      snap?.repairedPageStates ?? [],
      284,
      `Repaired Guard Pages (${snap?.repairedCollisionPages.length ?? 0} collisions)`,
      "#36d399",
    );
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
  ctx.fillText("Live Resource Byte Offsets (Candidate vs Repaired Guard)", rx, 24);

  const tableY = 38;
  const tableH = Math.min(260, Math.floor(height * 0.48));
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, tableY, rw, tableH);
  ctx.strokeRect(rx, tableY, rw, tableH);

  const blocks = (snap?.liveBlocks ?? []).slice(0, 10);
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#93a6c2";
  ctx.fillText("ID            Kind     Size     Cand Off   Repaired Off", rx + 10, tableY + 18);

  for (let i = 0; i < blocks.length; i += 1) {
    const blk = blocks[i];
    if (blk === undefined) {
      continue;
    }
    const by = tableY + 38 + i * 21;
    if (by > tableY + tableH - 8) {
      break;
    }
    ctx.fillStyle = blk.candidateAliased
      ? "#f87272"
      : blk.kind === "optimal"
        ? "#fbbd23"
        : "#9fd0ff";
    const idPad = blk.id.slice(0, 12).padEnd(13, " ");
    const kindPad = blk.kind.padEnd(8, " ");
    const sizePad = `${blk.size}B`.padEnd(8, " ");
    const candPad = String(blk.candidateOffset).padEnd(10, " ");
    const repText = showRepaired ? String(blk.repairedOffset) : "(hidden)";
    ctx.fillText(`${idPad} ${kindPad} ${sizePad} ${candPad} ${repText}`, rx + 10, by);
  }

  const timeY = tableY + tableH + 30;
  const timeH = Math.max(60, height - timeY - 24);
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Collision Timeline Across Ops (Click to Scrub Step)", rx, timeY - 8);
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, timeY, rw, timeH);
  ctx.strokeRect(rx, timeY, rw, timeH);

  const maxCol = Math.max(1, overlay.peakCandidateCollisions);
  const barSlotW = rw / Math.max(1, overlay.steps.length);
  for (let s = 0; s < overlay.steps.length; s += 1) {
    const colCount = overlay.steps[s]?.candidateCollisionPages.length ?? 0;
    const bh = (colCount / maxCol) * (timeH - 28);
    ctx.fillStyle = s === stepIdx ? "#fbbd23" : "#f87272";
    ctx.fillRect(
      rx + s * barSlotW + 2,
      timeY + timeH - 16 - bh,
      Math.max(3, barSlotW - 4),
      Math.max(2, bh),
    );
  }
}

export function renderGenericTraceV1Canvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  const frameIdx = clamp(playheadIdx, 0, Math.max(0, trace.frames.length - 1));
  const frame = trace.frames[frameIdx];
  const values = frame?.values ?? [0];
  const reference = frame?.reference;

  const lx = 16;
  const lw = splitX - 32;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(trace.title.slice(0, 52), lx, 24);
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(`${trace.verdict} | ${trace.source} (${trace.gateName})`, lx, 42);
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(frame?.label ?? `Step ${frameIdx}`, lx, 58);

  const plotY = 74;
  const plotH = height - plotY - 24;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(lx, plotY, lw, plotH);
  ctx.strokeRect(lx, plotY, lw, plotH);

  let minVal = 0;
  let maxVal = 1e-6;
  for (const v of values) {
    minVal = Math.min(minVal, v);
    maxVal = Math.max(maxVal, v);
  }
  if (showRepaired && reference !== undefined) {
    for (const rv of reference) {
      minVal = Math.min(minVal, rv);
      maxVal = Math.max(maxVal, rv);
    }
  }
  const span = Math.max(1e-6, maxVal - minVal);
  const mapValY = (v: number): number => plotY + plotH - 22 - ((v - minVal) / span) * (plotH - 44);

  if (minVal <= 0 && maxVal >= 0) {
    const zeroY = mapValY(0);
    ctx.strokeStyle = "rgba(147, 166, 194, 0.32)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(lx, zeroY);
    ctx.lineTo(lx + lw, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const drawSeries = (arr: readonly number[], color: string): void => {
    if (arr.length === 1) {
      ctx.fillStyle = color;
      ctx.fillRect(lx + 24, mapValY(arr[0] ?? 0) - 4, lw - 48, 8);
      return;
    }
    ctx.beginPath();
    for (let i = 0; i < arr.length; i += 1) {
      const px = lx + 14 + ((lw - 28) * i) / (arr.length - 1);
      const py = mapValY(arr[i] ?? 0);
      if (i === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  };

  drawSeries(values, "#f87272");
  if (showRepaired && reference !== undefined && reference.length > 0) {
    drawSeries(reference, "#36d399");
  }

  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#f87272";
  ctx.fillText("Candidate values (coral)", lx + 10, plotY + 16);
  if (showRepaired && reference !== undefined) {
    ctx.fillStyle = "#36d399";
    ctx.fillText("Repaired reference (emerald)", lx + 210, plotY + 16);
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
  ctx.fillText(
    `Frame Defect Timeline (${frameIdx + 1} of ${trace.frames.length}, Click to Scrub)`,
    rx,
    24,
  );

  const defY = 42;
  const defH = Math.min(270, Math.floor(height * 0.5));
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, defY, rw, defH);
  ctx.strokeRect(rx, defY, rw, defH);

  let maxDefect = 1e-6;
  for (const fr of trace.frames) {
    maxDefect = Math.max(maxDefect, Math.abs(fr.defect ?? 0));
  }
  const slotW = rw / Math.max(1, trace.frames.length);
  for (let i = 0; i < trace.frames.length; i += 1) {
    const bh = clamp(Math.abs(trace.frames[i]?.defect ?? 0) / maxDefect, 0.02, 1.0) * (defH - 36);
    ctx.fillStyle = i === frameIdx ? "#fbbd23" : showRepaired ? "#36d399" : "#f87272";
    ctx.fillRect(rx + i * slotW + 2, defY + defH - 18 - bh, Math.max(3, slotW - 4), bh);
  }

  const sumY = defY + defH + 22;
  const sumH = Math.max(60, height - sumY - 24);
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, sumY, rw, sumH);
  ctx.strokeRect(rx, sumY, rw, sumH);

  ctx.fillStyle = "#9fd0ff";
  ctx.font = "600 11px Inter, sans-serif";
  ctx.fillText("Gate Summary & Cross-Suite Metadata", rx + 12, sumY + 20);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "11px 'JetBrains Mono', monospace";
  const words = trace.summary.split(/\s+/u);
  let line = "";
  let lineY = sumY + 42;
  for (const w of words) {
    if (`${line} ${w}`.trim().length > 54) {
      ctx.fillText(line, rx + 12, lineY);
      line = w;
      lineY += 17;
      if (lineY > sumY + sumH - 12) {
        break;
      }
    } else {
      line = line.length === 0 ? w : `${line} ${w}`;
    }
  }
  if (line.length > 0 && lineY <= sumY + sumH - 10) {
    ctx.fillText(line, rx + 12, lineY);
  }
}

export function renderTraceParseResultCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  parsed: TraceParseSuccess,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  if (parsed.jbeamOverlay !== undefined) {
    renderJbeamOverlayCanvas(ctx, width, height, parsed.jbeamOverlay, parsed.trace, playheadIdx, showRepaired);
    return;
  }
  if (parsed.suballocOverlay !== undefined) {
    renderSuballocOverlayCanvas(ctx, width, height, parsed.suballocOverlay, parsed.trace, playheadIdx, showRepaired);
    return;
  }
  renderGenericTraceV1Canvas(ctx, width, height, parsed.trace, playheadIdx, showRepaired);
}

export function renderTraceInspectorCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: CoupledFrameState,
  params: DeckParams,
): void {
  syncCoupledModeWithParams(state, params);
  const showRepaired = boolParam(params, "showRepaired", true);

  if (state.activeParsedTrace === null) {
    ctx.fillStyle = "#06090f";
    ctx.fillRect(0, 0, width, height);
    renderCoupledLiveCanvas(ctx, width, height, state, showRepaired);
    return;
  }
  renderTraceParseResultCanvas(ctx, width, height, state.activeParsedTrace, state.playheadIdx, showRepaired);
}
