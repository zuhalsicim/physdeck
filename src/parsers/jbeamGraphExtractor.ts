// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { JBEAM_DEFAULT_DT_SEC } from "../math/gershgorin.ts";
import { isFiniteNum, isRecord, isUnknownArray } from "./sjsonTokenizer.ts";

export interface RawNodeDraft {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly massKg: number;
  readonly pinned: boolean;
}

export interface RawBeamDraft {
  readonly id1: string;
  readonly id2: string;
  readonly beamSpring: number;
  readonly beamDamp: number;
}

function readNodeWeightFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.nodeWeight, mod.mass_kg, mod.massKg, mod.mass];
  for (const c of candidates) {
    if (isFiniteNum(c) && c > 0) {
      return c;
    }
  }
  return fallback;
}

function readPinnedFromModifier(mod: Record<string, unknown>, fallback: boolean): boolean {
  if (typeof mod.fixed === "boolean") {
    return mod.fixed;
  }
  if (typeof mod.pinned === "boolean") {
    return mod.pinned;
  }
  return fallback;
}

function readBeamSpringFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.beamSpring, mod.spring, mod.stiffness];
  for (const c of candidates) {
    if (isFiniteNum(c) && c >= 0) {
      return c;
    }
  }
  return fallback;
}

function readBeamDampFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.beamDamp, mod.damp, mod.damping];
  for (const c of candidates) {
    if (isFiniteNum(c) && c >= 0) {
      return c;
    }
  }
  return fallback;
}

export function collectJbeamParts(
  root: Record<string, unknown>,
): { partNames: string[]; parts: Record<string, unknown>[]; dtSec: number } | null {
  const rawDt = isFiniteNum(root.dt)
    ? root.dt
    : isFiniteNum(root.dt_s)
      ? root.dt_s
      : isFiniteNum(root.physics_hz) && root.physics_hz > 0
        ? 1.0 / root.physics_hz
        : JBEAM_DEFAULT_DT_SEC;
  const dtSec = rawDt > 0 && rawDt <= 0.1 ? rawDt : JBEAM_DEFAULT_DT_SEC;

  if (Array.isArray(root.nodes) || Array.isArray(root.beams)) {
    const name = typeof root.partName === "string" ? root.partName : "jbeam_part";
    return { partNames: [name], parts: [root], dtSec };
  }

  const partNames: string[] = [];
  const parts: Record<string, unknown>[] = [];
  for (const [key, val] of Object.entries(root)) {
    if (isRecord(val) && (Array.isArray(val.nodes) || Array.isArray(val.beams))) {
      partNames.push(key);
      parts.push(val);
    }
  }
  if (parts.length === 0) {
    return null;
  }
  return { partNames, parts, dtSec };
}

export function extractDraftGraph(parts: readonly Record<string, unknown>[]): {
  nodeMap: Map<string, RawNodeDraft>;
  rawBeams: RawBeamDraft[];
} {
  const nodeMap = new Map<string, RawNodeDraft>();
  const rawBeams: RawBeamDraft[] = [];

  for (const part of parts) {
    let curWeight = 2.5;
    let curPinned = false;
    const nodesArr = isUnknownArray(part.nodes) ? part.nodes : [];

    for (const row of nodesArr) {
      if (isRecord(row)) {
        const rawId = typeof row.id === "string" ? row.id.trim() : "";
        if (rawId.length === 0) {
          curWeight = readNodeWeightFromModifier(row, curWeight);
          curPinned = readPinnedFromModifier(row, curPinned);
          continue;
        }
        const posArr = isUnknownArray(row.pos) ? row.pos : null;
        const x = isFiniteNum(row.x)
          ? row.x
          : isFiniteNum(row.posX)
            ? row.posX
            : isFiniteNum(posArr?.[0])
              ? posArr[0]
              : 0;
        const y = isFiniteNum(row.y)
          ? row.y
          : isFiniteNum(row.posY)
            ? row.posY
            : isFiniteNum(posArr?.[1])
              ? posArr[1]
              : 0;
        const z = isFiniteNum(row.z)
          ? row.z
          : isFiniteNum(row.posZ)
            ? row.posZ
            : isFiniteNum(posArr?.[2])
              ? posArr[2]
              : 0;
        nodeMap.set(rawId, {
          id: rawId,
          x,
          y,
          z,
          massKg: readNodeWeightFromModifier(row, curWeight),
          pinned: readPinnedFromModifier(row, curPinned),
        });
      } else if (isUnknownArray(row) && row.length >= 4 && typeof row[0] === "string") {
        const id = row[0].trim();
        if (id.length === 0 || (id.toLowerCase() === "id" && typeof row[1] === "string")) {
          continue;
        }
        const x = Number(row[1]);
        const y = Number(row[2]);
        const z = Number(row[3]);
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
          continue;
        }
        const tail = row[4];
        const massKg =
          isFiniteNum(tail) && tail > 0
            ? tail
            : isRecord(tail)
              ? readNodeWeightFromModifier(tail, curWeight)
              : curWeight;
        const pinned = isRecord(tail) ? readPinnedFromModifier(tail, curPinned) : curPinned;
        nodeMap.set(id, { id, x, y, z, massKg, pinned });
      }
    }

    let curSpring = 150000;
    let curDamp = 120;
    const beamsArr = isUnknownArray(part.beams) ? part.beams : [];

    for (const row of beamsArr) {
      if (isRecord(row)) {
        const rawN1 =
          typeof row.n1 === "string"
            ? row.n1
            : typeof row.id1 === "string"
              ? row.id1
              : typeof row["id1:"] === "string"
                ? row["id1:"]
                : "";
        const rawN2 =
          typeof row.n2 === "string"
            ? row.n2
            : typeof row.id2 === "string"
              ? row.id2
              : typeof row["id2:"] === "string"
                ? row["id2:"]
                : "";
        if (rawN1.trim().length === 0 || rawN2.trim().length === 0) {
          curSpring = readBeamSpringFromModifier(row, curSpring);
          curDamp = readBeamDampFromModifier(row, curDamp);
          continue;
        }
        rawBeams.push({
          id1: rawN1.trim(),
          id2: rawN2.trim(),
          beamSpring: readBeamSpringFromModifier(row, curSpring),
          beamDamp: readBeamDampFromModifier(row, curDamp),
        });
      } else if (
        isUnknownArray(row) &&
        row.length >= 2 &&
        typeof row[0] === "string" &&
        typeof row[1] === "string"
      ) {
        const id1 = row[0].trim();
        const id2 = row[1].trim();
        const lower1 = id1.toLowerCase();
        const lower2 = id2.toLowerCase();
        if (
          id1.length === 0 ||
          id2.length === 0 ||
          ((lower1 === "id1" || lower1 === "id1:" || lower1 === "n1") &&
            (lower2 === "id2" || lower2 === "id2:" || lower2 === "n2"))
        ) {
          continue;
        }
        let beamSpring = curSpring;
        let beamDamp = curDamp;
        if (isFiniteNum(row[2]) && row[2] >= 0) {
          beamSpring = row[2];
          if (isFiniteNum(row[3]) && row[3] >= 0) {
            beamDamp = row[3];
          }
        } else if (isRecord(row[2])) {
          beamSpring = readBeamSpringFromModifier(row[2], curSpring);
          beamDamp = readBeamDampFromModifier(row[2], curDamp);
        }
        rawBeams.push({ id1, id2, beamSpring, beamDamp });
      }
    }
  }

  return { nodeMap, rawBeams };
}
