// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { hexAddr } from "../math/scalar.ts";
import {
  PAGE_FREE,
  PAGE_HAZARD_CONFLICT,
  VRAM_ARENA_BYTES,
  VRAM_CELL_H,
  VRAM_CELL_W,
  VRAM_GRID_DIM,
  VRAM_HEATMAP_H,
  VRAM_HEATMAP_W,
  VRAM_HEATMAP_X,
  VRAM_HEATMAP_Y,
  VRAM_PAGE_BYTES,
  VRAM_PAGE_COUNT,
  auditVramArena,
  parseGranularityBytes,
  syncVramGuardTransition,
  type VramSuballocState,
} from "../solvers/vramSuballocSolver.ts";
import { boolParam, type DeckParams } from "../types.ts";
import { vramPageCodeColor, vramPageCodeLabel } from "./colorMaps.ts";

export function renderVramSuballocCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: VramSuballocState,
  params: DeckParams,
): void {
  syncVramGuardTransition(state, params);
  auditVramArena(state, params);

  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const stripX = 20;
  const stripY = 44;
  const stripW = width - 40;
  const stripH = 68;
  const usedMb = (state.allocatedBytes / (1024 * 1024)).toFixed(2);
  const freeMb = (state.freeBytes / (1024 * 1024)).toFixed(2);
  const guardActive = boolParam(params, "granularityGuard", true);
  const granBytes = parseGranularityBytes(params);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    `16 MB Linear VRAM Arena (${usedMb} MB Allocated across ${state.allocations.length} blocks | ${freeMb} MB Free in ${state.freeFragmentCount} fragment${state.freeFragmentCount === 1 ? "" : "s"})`,
    stripX,
    26,
  );

  ctx.fillStyle = "#101723";
  ctx.fillRect(stripX, stripY, stripW, stripH);

  for (const freeBlk of state.freeList) {
    const fx = stripX + (freeBlk.offset / VRAM_ARENA_BYTES) * stripW;
    const fw = Math.max(1, (freeBlk.size / VRAM_ARENA_BYTES) * stripW);
    ctx.fillStyle = "#111927";
    ctx.fillRect(fx, stripY + 1, fw, stripH - 2);
  }

  for (const alloc of state.allocations) {
    const ax = stripX + (alloc.offset / VRAM_ARENA_BYTES) * stripW;
    const aw = Math.max(1.4, (alloc.size / VRAM_ARENA_BYTES) * stripW);
    ctx.fillStyle = alloc.kind === "linear" ? "#3b82f6" : "#10b981";
    ctx.fillRect(ax, stripY + 2, Math.max(1, aw - 0.5), stripH - 4);
  }

  for (let p = 0; p < VRAM_PAGE_COUNT; p += 1) {
    if ((state.pageHeatmap[p] ?? 0) === PAGE_HAZARD_CONFLICT) {
      const hx = stripX + (p / VRAM_PAGE_COUNT) * stripW;
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(hx, stripY - 5, Math.max(2.2, stripW / VRAM_PAGE_COUNT), stripH + 10);
    }
  }

  ctx.strokeStyle = "#354b6e";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(stripX, stripY, stripW, stripH);

  const insp = Math.min(VRAM_PAGE_COUNT - 1, Math.max(0, state.inspectedPage));
  const inspStripX = stripX + (insp / VRAM_PAGE_COUNT) * stripW;
  ctx.strokeStyle = "#fbbd23";
  ctx.lineWidth = 1.8;
  ctx.strokeRect(Math.max(stripX, inspStripX - 1.5), stripY - 2, 4, stripH + 4);

  ctx.fillStyle = "#93a6c2";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  for (const mb of [0, 4, 8, 12, 16]) {
    const mx = stripX + (mb / 16) * stripW;
    ctx.beginPath();
    ctx.moveTo(mx, stripY + stripH);
    ctx.lineTo(mx, stripY + stripH + 5);
    ctx.strokeStyle = "#354b6e";
    ctx.stroke();
    const label = `${mb} MB (${hexAddr(Math.min(VRAM_ARENA_BYTES, mb * 1024 * 1024))})`;
    ctx.fillText(
      label,
      Math.min(stripX + stripW - 102, Math.max(stripX, mx - 36)),
      stripY + stripH + 18,
    );
  }

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    "64 x 64 Vulkan 4 KB Page Heatmap (4,096 Pages = 16 MB)",
    VRAM_HEATMAP_X,
    VRAM_HEATMAP_Y - 22,
  );
  ctx.fillStyle = "#7dd3fc";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillText(
    "Hover or click any block or 4 KB page cell to inspect byte offsets & tiling",
    VRAM_HEATMAP_X,
    VRAM_HEATMAP_Y - 8,
  );

  ctx.fillStyle = "#0a0f18";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(VRAM_HEATMAP_X - 3, VRAM_HEATMAP_Y - 3, VRAM_HEATMAP_W + 6, VRAM_HEATMAP_H + 6);
  ctx.strokeRect(VRAM_HEATMAP_X - 3, VRAM_HEATMAP_Y - 3, VRAM_HEATMAP_W + 6, VRAM_HEATMAP_H + 6);

  for (let row = 0; row < VRAM_GRID_DIM; row += 1) {
    const cy = VRAM_HEATMAP_Y + row * VRAM_CELL_H;
    const rowOffset = row * VRAM_GRID_DIM;
    for (let col = 0; col < VRAM_GRID_DIM; col += 1) {
      const code = state.pageHeatmap[rowOffset + col] ?? PAGE_FREE;
      const cx = VRAM_HEATMAP_X + col * VRAM_CELL_W;
      ctx.fillStyle = vramPageCodeColor(code);
      ctx.fillRect(cx, cy, VRAM_CELL_W - 1, VRAM_CELL_H - 1);
      if (code === PAGE_HAZARD_CONFLICT) {
        ctx.fillStyle = "#fde047";
        ctx.fillRect(cx + 3, cy + 1, 2, 2);
      }
    }
  }

  const inspRow = Math.floor(insp / VRAM_GRID_DIM);
  const inspCol = insp % VRAM_GRID_DIM;
  ctx.strokeStyle = "#fbbd23";
  ctx.lineWidth = 1.6;
  ctx.strokeRect(
    VRAM_HEATMAP_X + inspCol * VRAM_CELL_W - 1,
    VRAM_HEATMAP_Y + inspRow * VRAM_CELL_H - 1,
    VRAM_CELL_W + 1,
    VRAM_CELL_H + 1,
  );

  const infoX = VRAM_HEATMAP_X + VRAM_HEATMAP_W + 22;
  const infoW = width - infoX - 20;
  ctx.fillStyle = "#101723";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(infoX, VRAM_HEATMAP_Y - 3, infoW, VRAM_HEATMAP_H + 6);
  ctx.strokeRect(infoX, VRAM_HEATMAP_Y - 3, infoW, VRAM_HEATMAP_H + 6);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("4 KB Page Occupancy Breakdown", infoX + 14, VRAM_HEATMAP_Y + 18);

  const legendItems = [
    { color: "#162133", label: "Free (Unallocated)", count: state.freePages },
    { color: "#3b82f6", label: "Linear-only (VkBuffer)", count: state.linearOnlyPages },
    { color: "#10b981", label: "Optimal-only (VkImage)", count: state.optimalOnlyPages },
    { color: "#c084fc", label: "Same-Kind Shared", count: state.sharedSameKindPages },
    { color: "#ff3b5c", label: "HAZARD: Linear+Optimal", count: state.hazardCells4k },
  ];

  ctx.font = "11px 'JetBrains Mono', monospace";
  for (let i = 0; i < legendItems.length; i += 1) {
    const item = legendItems[i];
    if (item === undefined) {
      continue;
    }
    const ly = VRAM_HEATMAP_Y + 34 + i * 22;
    ctx.fillStyle = item.color;
    ctx.fillRect(infoX + 14, ly - 9, 13, 13);
    ctx.strokeStyle = "#354b6e";
    ctx.strokeRect(infoX + 14, ly - 9, 13, 13);
    ctx.fillStyle = i === 4 && item.count > 0 ? "#f87272" : "#c8d7ec";
    ctx.fillText(item.label, infoX + 34, ly + 1);
    ctx.fillStyle = "#9fd0ff";
    ctx.fillText(String(item.count).padStart(4, " "), infoX + infoW - 46, ly + 1);
  }

  const auditY = VRAM_HEATMAP_Y + 158;
  ctx.strokeStyle = "#24334a";
  ctx.beginPath();
  ctx.moveTo(infoX + 12, auditY - 12);
  ctx.lineTo(infoX + infoW - 12, auditY - 12);
  ctx.stroke();

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Lean 4 Sub-Allocator Invariant Audit", infoX + 14, auditY + 6);

  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = state.overlapCount === 0 ? "#36d399" : "#f87272";
  ctx.fillText(`1. Interval Overlaps: ${state.overlapCount} (disjoint)`, infoX + 14, auditY + 26);
  ctx.fillStyle = state.granularityHazardPages === 0 ? "#36d399" : "#f87272";
  ctx.fillText(
    `2. Granularity (${granBytes} B) Hazards: ${state.granularityHazardPages}`,
    infoX + 14,
    auditY + 45,
  );
  ctx.fillStyle = "#9fd0ff";
  ctx.fillText(
    `3. Coalesced Free Blocks: ${state.freeFragmentCount} (${guardActive ? "Guard ON" : "Guard OFF"})`,
    infoX + 14,
    auditY + 64,
  );

  const inspStart = insp * VRAM_PAGE_BYTES;
  const inspEnd = inspStart + VRAM_PAGE_BYTES - 1;
  const inspCode = state.pageHeatmap[insp] ?? PAGE_FREE;
  const inspY = auditY + 94;

  ctx.strokeStyle = "#24334a";
  ctx.beginPath();
  ctx.moveTo(infoX + 12, inspY - 14);
  ctx.lineTo(infoX + infoW - 12, inspY - 14);
  ctx.stroke();

  ctx.fillStyle = "#fbbd23";
  ctx.font = "600 11.5px 'JetBrains Mono', monospace";
  ctx.fillText(`Page #${insp} [${hexAddr(inspStart)}..${hexAddr(inspEnd)}]`, infoX + 14, inspY + 4);
  ctx.fillStyle = inspCode === PAGE_HAZARD_CONFLICT ? "#f87272" : "#c8d7ec";
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillText(vramPageCodeLabel(inspCode), infoX + 14, inspY + 22);

  let residentSummary = `Ops: ${state.totalAllocs} allocs / ${state.totalFrees} frees`;
  for (const alloc of state.allocations) {
    if (alloc.offset <= inspEnd && alloc.offset + alloc.size > inspStart) {
      residentSummary = `Block #${alloc.id} (${alloc.kind}) @ ${hexAddr(alloc.offset)} (${(alloc.size / 1024).toFixed(1)} KB)`;
      break;
    }
  }
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(residentSummary, infoX + 14, inspY + 40);
}
