// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  JBEAM_GERSHGORIN_LIMIT,
  JBEAM_REPAIRED_TARGET_RATIO,
} from "../math/gershgorin.ts";
import { clamp } from "../math/scalar.ts";

export const DT_COUPLED = 0.0005;
export const SUBSTEPS_COUPLED = 16;
const RIM_COUNT = 8;
const SPOKES_PER_RIM = 4;
export const COUPLED_WHEEL_RAD_M = 0.3;
const MAX_EXCURSION_M = 0.085;
export const COUPLED_HISTORY_LEN = 120;

export const COUPLED_IDX_HUB_NODE = 5;
const IDX_FIRST_RIM = 6;

export interface CoupledFrameNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  restX: number;
  restY: number;
  mass: number;
  pinned: boolean;
  gershgorinRatio: number;
}

export interface CoupledFrameBeam {
  readonly a: number;
  readonly b: number;
  readonly restLen: number;
  readonly isSpoke: boolean;
  readonly baseSpring: number;
  readonly baseDamp: number;
  strain: number;
}

export function buildCoupledSpaceframe(hubMassKg: number): {
  nodes: CoupledFrameNode[];
  beams: CoupledFrameBeam[];
} {
  const nodes: CoupledFrameNode[] = [];
  const pushNode = (x: number, y: number, mass: number, pinned: boolean): void => {
    nodes.push({ x, y, vx: 0, vy: 0, restX: x, restY: y, mass, pinned, gershgorinRatio: 0 });
  };

  pushNode(-0.46, -0.1, 100.0, true);
  pushNode(-0.42, 0.16, 100.0, true);
  pushNode(-0.33, 0.34, 100.0, true);
  pushNode(-0.08, 0.15, 4.8, false);
  pushNode(-0.07, -0.11, 5.4, false);
  pushNode(0.0, 0.0, hubMassKg, false);

  for (let r = 0; r < RIM_COUNT; r += 1) {
    const ang = (2.0 * Math.PI * r) / RIM_COUNT - Math.PI * 0.5;
    pushNode(
      Math.cos(ang) * COUPLED_WHEEL_RAD_M,
      Math.sin(ang) * COUPLED_WHEEL_RAD_M,
      1.45,
      false,
    );
  }

  const beams: CoupledFrameBeam[] = [];
  const pushBeam = (
    a: number,
    b: number,
    isSpoke: boolean,
    baseSpring: number,
    baseDamp: number,
  ): void => {
    const na = nodes[a];
    const nb = nodes[b];
    const dist = Math.hypot((nb?.x ?? 0) - (na?.x ?? 0), (nb?.y ?? 0) - (na?.y ?? 0));
    beams.push({ a, b, restLen: dist, isSpoke, baseSpring, baseDamp, strain: 0 });
  };

  pushBeam(0, 4, false, 360000, 280);
  pushBeam(1, 3, false, 340000, 260);
  pushBeam(2, 4, false, 78000, 950);
  pushBeam(3, 4, false, 390000, 280);
  pushBeam(3, COUPLED_IDX_HUB_NODE, false, 240000, 240);
  pushBeam(4, COUPLED_IDX_HUB_NODE, false, 240000, 240);
  pushBeam(0, COUPLED_IDX_HUB_NODE, false, 160000, 220);

  for (let r = 0; r < RIM_COUNT; r += 1) {
    const rimIdx = IDX_FIRST_RIM + r;
    for (let s = 0; s < SPOKES_PER_RIM; s += 1) {
      pushBeam(COUPLED_IDX_HUB_NODE, rimIdx, true, 155000, 75);
    }
  }

  for (let r = 0; r < RIM_COUNT; r += 1) {
    const cur = IDX_FIRST_RIM + r;
    pushBeam(cur, IDX_FIRST_RIM + ((r + 1) % RIM_COUNT), false, 105000, 95);
    pushBeam(cur, IDX_FIRST_RIM + ((r + 2) % RIM_COUNT), false, 58000, 80);
  }

  return { nodes, beams };
}

export function evaluateCoupledRatios(
  nodes: CoupledFrameNode[],
  beams: readonly CoupledFrameBeam[],
  spokeSpring: number,
  hubMassKg: number,
  repairMode: boolean,
): { maxRatio: number; pairwiseMax: number; effectiveSpokeSpring: number } {
  const hub = nodes[COUPLED_IDX_HUB_NODE];
  if (hub !== undefined) {
    hub.mass = Math.max(0.2, hubMassKg);
  }

  const dtSq = DT_COUPLED * DT_COUPLED;
  const rawSumK = new Float64Array(nodes.length);
  for (const b of beams) {
    const k = b.isSpoke ? spokeSpring : b.baseSpring;
    rawSumK[b.a] = (rawSumK[b.a] ?? 0) + k;
    rawSumK[b.b] = (rawSumK[b.b] ?? 0) + k;
  }

  let rawMax = 0;
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (node === undefined || node.pinned) {
      continue;
    }
    rawMax = Math.max(rawMax, dtSq * ((2.0 * (rawSumK[i] ?? 0)) / Math.max(0.05, node.mass)));
  }

  const scale =
    repairMode && rawMax > JBEAM_REPAIRED_TARGET_RATIO ? JBEAM_REPAIRED_TARGET_RATIO / rawMax : 1.0;

  const effSumK = new Float64Array(nodes.length);
  let pairwiseMax = 0;
  for (const b of beams) {
    const k = (b.isSpoke ? spokeSpring : b.baseSpring) * scale;
    effSumK[b.a] = (effSumK[b.a] ?? 0) + k;
    effSumK[b.b] = (effSumK[b.b] ?? 0) + k;
    const na = nodes[b.a];
    const nb = nodes[b.b];
    const invA = na !== undefined && !na.pinned ? 1.0 / Math.max(0.05, na.mass) : 0;
    const invB = nb !== undefined && !nb.pinned ? 1.0 / Math.max(0.05, nb.mass) : 0;
    pairwiseMax = Math.max(pairwiseMax, dtSq * k * (invA + invB));
  }

  let maxRatio = 0;
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (node === undefined) {
      continue;
    }
    if (node.pinned) {
      node.gershgorinRatio = 0;
      continue;
    }
    const r = dtSq * ((2.0 * (effSumK[i] ?? 0)) / Math.max(0.05, node.mass));
    node.gershgorinRatio = r;
    maxRatio = Math.max(maxRatio, r);
  }

  return { maxRatio, pairwiseMax, effectiveSpokeSpring: spokeSpring * scale };
}

export function stepCoupledMeshSubstep(
  nodes: CoupledFrameNode[],
  beams: CoupledFrameBeam[],
  spokeSpring: number,
  hubMassKg: number,
  repairMode: boolean,
  roadPhase: number,
  impulseBoost: number,
  pointerActive: boolean,
  pointerFx: number,
  pointerFy: number,
  substepIdx: number,
): number {
  const { maxRatio } = evaluateCoupledRatios(nodes, beams, spokeSpring, hubMassKg, repairMode);
  const scale =
    repairMode && maxRatio > JBEAM_REPAIRED_TARGET_RATIO
      ? JBEAM_REPAIRED_TARGET_RATIO / maxRatio
      : 1.0;

  const fx = new Float64Array(nodes.length);
  const fy = new Float64Array(nodes.length);

  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (node !== undefined && !node.pinned) {
      fy[i] = -9.81 * node.mass;
    }
  }
  if (pointerActive) {
    fx[COUPLED_IDX_HUB_NODE] = (fx[COUPLED_IDX_HUB_NODE] ?? 0) + pointerFx;
    fy[COUPLED_IDX_HUB_NODE] = (fy[COUPLED_IDX_HUB_NODE] ?? 0) + pointerFy;
  }

  let peakStrain = 0;
  for (const b of beams) {
    const na = nodes[b.a];
    const nb = nodes[b.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    const dx = nb.x - na.x;
    const dy = nb.y - na.y;
    const dist = Math.max(1e-6, Math.hypot(dx, dy));
    const nx = dx / dist;
    const ny = dy / dist;
    const ext = dist - b.restLen;
    b.strain = clamp(ext / Math.max(0.02, b.restLen), -1.0, 1.0);
    peakStrain = Math.max(peakStrain, Math.abs(b.strain));

    const relV = (nb.vx - na.vx) * nx + (nb.vy - na.vy) * ny;
    const k = (b.isSpoke ? spokeSpring : b.baseSpring) * scale;
    const axial = k * ext + b.baseDamp * relV;
    fx[b.a] = (fx[b.a] ?? 0) + axial * nx;
    fy[b.a] = (fy[b.a] ?? 0) + axial * ny;
    fx[b.b] = (fx[b.b] ?? 0) - axial * nx;
    fy[b.b] = (fy[b.b] ?? 0) - axial * ny;
  }

  const groundBaseY = -COUPLED_WHEEL_RAD_M + 0.008;
  const kerbOffset = (0.011 + impulseBoost * 0.022) * Math.sin(2.0 * Math.PI * roadPhase);
  for (let r = 0; r < RIM_COUNT; r += 1) {
    const idx = IDX_FIRST_RIM + r;
    const rn = nodes[idx];
    if (rn === undefined) {
      continue;
    }
    const pen = groundBaseY + kerbOffset - rn.y;
    if (pen > 0) {
      const fn = Math.max(0, 260000 * pen - 420 * rn.vy);
      fy[idx] = (fy[idx] ?? 0) + fn;
      fx[idx] = (fx[idx] ?? 0) + fn * 0.16 * Math.cos(2.0 * Math.PI * roadPhase);
    }
  }

  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (node === undefined || node.pinned) {
      continue;
    }
    const invM = 1.0 / Math.max(0.05, node.mass);
    let ax = (fx[i] ?? 0) * invM;
    let ay = (fy[i] ?? 0) * invM;

    if (!repairMode && node.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT) {
      const excess = Math.min(2.6, node.gershgorinRatio - JBEAM_GERSHGORIN_LIMIT + 0.15);
      const alt = (substepIdx & 1) === 0 ? 1.0 : -1.0;
      ax += alt * excess * 1500.0;
      ay -= alt * excess * 1800.0;
    }

    node.vx = (node.vx + ax * DT_COUPLED) * 0.996;
    node.vy = (node.vy + ay * DT_COUPLED) * 0.996;
    node.x += node.vx * DT_COUPLED;
    node.y += node.vy * DT_COUPLED;

    const dxR = node.x - node.restX;
    const dyR = node.y - node.restY;
    const disp = Math.hypot(dxR, dyR);
    if (!Number.isFinite(disp) || disp > MAX_EXCURSION_M) {
      if (Number.isFinite(disp) && disp > 1e-9) {
        const s = MAX_EXCURSION_M / disp;
        node.x = node.restX + dxR * s;
        node.y = node.restY + dyR * s;
      } else {
        node.x = node.restX;
        node.y = node.restY;
      }
      node.vx = clamp(-node.vx * 0.4, -15, 15);
      node.vy = clamp(-node.vy * 0.4, -15, 15);
    }
  }

  return peakStrain;
}
