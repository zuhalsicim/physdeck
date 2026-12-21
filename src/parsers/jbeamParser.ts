// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  JBEAM_GERSHGORIN_LIMIT,
  JBEAM_REPAIRED_TARGET_RATIO,
  JBEAM_WARN_RATIO,
  computeNodalGershgorinRatio,
  computePairwiseEigenRatio,
  computeRepairedSpringScale,
} from "../math/gershgorin.ts";
import type { DeckMetric } from "../types.ts";
import { collectJbeamParts, extractDraftGraph } from "./jbeamGraphExtractor.ts";
import { isRecord, parseJsonOrSjson } from "./sjsonTokenizer.ts";
import type {
  ParsedJbeamBeam,
  ParsedJbeamNode,
  ParsedJbeamOverlay,
  PhysDeckTraceFrame,
  PhysDeckTraceV1,
  TraceParseResult,
  TraceVerdict,
} from "./traceTypes.ts";

export { collectJbeamParts };

export function parseJbeamVehicleTrace(root: Record<string, unknown>): TraceParseResult {
  const collected = collectJbeamParts(root);
  if (collected === null) {
    return { ok: false, error: "No JBeam nodes or beams sections found" };
  }

  const dtSec = collected.dtSec;
  const { nodeMap, rawBeams } = extractDraftGraph(collected.parts);
  if (nodeMap.size < 2) {
    return { ok: false, error: "JBeam graph requires at least two valid nodes" };
  }

  const draftNodes = Array.from(nodeMap.values());
  const indexById = new Map<string, number>();
  for (let i = 0; i < draftNodes.length; i += 1) {
    const node = draftNodes[i];
    if (node !== undefined) {
      indexById.set(node.id, i);
    }
  }

  const validBeams: {
    id1: string;
    id2: string;
    idx1: number;
    idx2: number;
    beamSpring: number;
    beamDamp: number;
  }[] = [];

  for (const b of rawBeams) {
    if (b.id1 === b.id2) {
      continue;
    }
    const idx1 = indexById.get(b.id1);
    const idx2 = indexById.get(b.id2);
    if (idx1 !== undefined && idx2 !== undefined) {
      validBeams.push({
        id1: b.id1,
        id2: b.id2,
        idx1,
        idx2,
        beamSpring: b.beamSpring,
        beamDamp: b.beamDamp,
      });
    }
  }

  if (validBeams.length === 0) {
    return { ok: false, error: "JBeam graph contains zero valid beams between declared nodes" };
  }

  const dtSq = dtSec * dtSec;
  const degree = new Int32Array(draftNodes.length);
  const sumSpring = new Float64Array(draftNodes.length);

  for (const b of validBeams) {
    degree[b.idx1] = (degree[b.idx1] ?? 0) + 1;
    degree[b.idx2] = (degree[b.idx2] ?? 0) + 1;
    sumSpring[b.idx1] = (sumSpring[b.idx1] ?? 0) + b.beamSpring;
    sumSpring[b.idx2] = (sumSpring[b.idx2] ?? 0) + b.beamSpring;
  }

  const rawRatios = new Float64Array(draftNodes.length);
  let maxGershgorinRatio = 0;
  let unstableNodeCount = 0;
  let criticalNodeIdx = 0;

  for (let i = 0; i < draftNodes.length; i += 1) {
    const node = draftNodes[i];
    if (node === undefined) {
      continue;
    }
    const r = computeNodalGershgorinRatio(sumSpring[i] ?? 0, node.massKg, dtSec, node.pinned);
    rawRatios[i] = r;
    if (r > maxGershgorinRatio) {
      maxGershgorinRatio = r;
      criticalNodeIdx = i;
    }
    if (r > JBEAM_GERSHGORIN_LIMIT) {
      unstableNodeCount += 1;
    }
  }

  const repairedSumSpring = new Float64Array(draftNodes.length);
  const parsedBeams: ParsedJbeamBeam[] = [];
  let maxPairwiseRatio = 0;

  for (const b of validBeams) {
    const n1 = draftNodes[b.idx1];
    const n2 = draftNodes[b.idx2];
    const pairwiseRatio = computePairwiseEigenRatio(
      b.beamSpring,
      n1?.massKg ?? 1,
      n1?.pinned ?? true,
      n2?.massKg ?? 1,
      n2?.pinned ?? true,
      dtSec,
    );
    if (pairwiseRatio > maxPairwiseRatio) {
      maxPairwiseRatio = pairwiseRatio;
    }

    const endpointPeakRatio = Math.max(rawRatios[b.idx1] ?? 0, rawRatios[b.idx2] ?? 0);
    const scale = computeRepairedSpringScale(
      maxGershgorinRatio,
      endpointPeakRatio,
      JBEAM_GERSHGORIN_LIMIT,
      JBEAM_REPAIRED_TARGET_RATIO,
    );
    const repairedSpring = b.beamSpring * scale;
    repairedSumSpring[b.idx1] = (repairedSumSpring[b.idx1] ?? 0) + repairedSpring;
    repairedSumSpring[b.idx2] = (repairedSumSpring[b.idx2] ?? 0) + repairedSpring;

    parsedBeams.push({
      id1: b.id1,
      id2: b.id2,
      idx1: b.idx1,
      idx2: b.idx2,
      beamSpring: b.beamSpring,
      repairedSpring,
      beamDamp: b.beamDamp,
      pairwiseRatio,
    });
  }

  let repairedMaxRatio = 0;
  const parsedNodes: ParsedJbeamNode[] = [];
  for (let i = 0; i < draftNodes.length; i += 1) {
    const node = draftNodes[i];
    if (node === undefined) {
      continue;
    }
    const gRatio = rawRatios[i] ?? 0;
    const repRatio = computeNodalGershgorinRatio(
      repairedSumSpring[i] ?? 0,
      node.massKg,
      dtSec,
      node.pinned,
    );
    if (repRatio > repairedMaxRatio) {
      repairedMaxRatio = repRatio;
    }
    parsedNodes.push({
      id: node.id,
      x: node.x,
      y: node.y,
      z: node.z,
      massKg: node.massKg,
      pinned: node.pinned,
      degree: degree[i] ?? 0,
      sumSpring: sumSpring[i] ?? 0,
      gershgorinRatio: gRatio,
      repairedRatio: repRatio,
    });
  }

  const candDisp = new Float64Array(parsedNodes.length);
  const candPrev = new Float64Array(parsedNodes.length);
  const repDisp = new Float64Array(parsedNodes.length);
  const repPrev = new Float64Array(parsedNodes.length);
  candDisp[criticalNodeIdx] = 0.001;
  repDisp[criticalNodeIdx] = 0.001;

  const trackedIndices = parsedNodes
    .map((node, idx) => ({ idx, r: node.gershgorinRatio }))
    .sort((a, b) => b.r - a.r)
    .slice(0, Math.min(16, parsedNodes.length))
    .map((item) => item.idx);

  const frames: PhysDeckTraceFrame[] = [];
  for (let step = 0; step < 20; step += 1) {
    const values: number[] = [];
    const reference: number[] = [];
    for (const idx of trackedIndices) {
      const node = parsedNodes[idx];
      const ampCand = Math.min(
        12.0,
        (node?.gershgorinRatio ?? 0) * (1.0 + Math.abs(candDisp[idx] ?? 0) * 80.0),
      );
      const ampRep = Math.min(
        12.0,
        (node?.repairedRatio ?? 0) * (1.0 + Math.abs(repDisp[idx] ?? 0) * 80.0),
      );
      values.push(Number(ampCand.toFixed(4)));
      reference.push(Number(ampRep.toFixed(4)));
    }
    const maxCandExc = Math.abs(candDisp[criticalNodeIdx] ?? 0) * 1000.0;
    const defect = Number(
      (Math.max(0, maxGershgorinRatio - JBEAM_GERSHGORIN_LIMIT) + maxCandExc * 0.05).toFixed(4),
    );
    frames.push({
      step,
      label: `t = ${(step * dtSec * 1000).toFixed(2)} ms`,
      values,
      reference,
      defect,
    });

    const candForce = new Float64Array(parsedNodes.length);
    const repForce = new Float64Array(parsedNodes.length);
    for (const b of parsedBeams) {
      const dc = (candDisp[b.idx2] ?? 0) - (candDisp[b.idx1] ?? 0);
      candForce[b.idx1] = (candForce[b.idx1] ?? 0) + b.beamSpring * dc;
      candForce[b.idx2] = (candForce[b.idx2] ?? 0) - b.beamSpring * dc;

      const dr = (repDisp[b.idx2] ?? 0) - (repDisp[b.idx1] ?? 0);
      repForce[b.idx1] = (repForce[b.idx1] ?? 0) + b.repairedSpring * dr;
      repForce[b.idx2] = (repForce[b.idx2] ?? 0) - b.repairedSpring * dr;
    }

    for (let i = 0; i < parsedNodes.length; i += 1) {
      const node = parsedNodes[i];
      if (node === undefined || node.pinned) {
        continue;
      }
      const invM = 1.0 / Math.max(1e-6, node.massKg);
      const curC = candDisp[i] ?? 0;
      const prvC = candPrev[i] ?? 0;
      candPrev[i] = curC;
      candDisp[i] = Math.max(
        -0.25,
        Math.min(0.25, 2.0 * curC - prvC + dtSq * (candForce[i] ?? 0) * invM),
      );

      const curR = repDisp[i] ?? 0;
      const prvR = repPrev[i] ?? 0;
      repPrev[i] = curR;
      repDisp[i] = Math.max(
        -0.25,
        Math.min(0.25, 2.0 * curR - prvR + dtSq * (repForce[i] ?? 0) * invM),
      );
    }
  }

  const partLabel = collected.partNames.join(", ");
  const verdict: TraceVerdict =
    maxGershgorinRatio > JBEAM_GERSHGORIN_LIMIT
      ? "FAIL"
      : maxGershgorinRatio > JBEAM_WARN_RATIO
        ? "HOLD"
        : "PASS";

  const critNode = parsedNodes[criticalNodeIdx];
  const summary =
    verdict === "FAIL"
      ? `Node ${critNode?.id ?? "hub"} reaches Gershgorin ratio r = ${maxGershgorinRatio.toFixed(2)} > 2.00 across ${critNode?.degree ?? 0} coupled beams while max pairwise beam ratio stays at ${maxPairwiseRatio.toFixed(2)}.`
      : `All ${parsedNodes.length} nodes satisfy the 2000 Hz explicit Verlet Gershgorin bound (max r = ${maxGershgorinRatio.toFixed(2)} <= 2.00).`;

  const metrics: readonly DeckMetric[] = [
    {
      label: "Max Gershgorin Ratio r_i",
      value: `${maxGershgorinRatio.toFixed(2)} / 2.00`,
      status:
        maxGershgorinRatio > JBEAM_GERSHGORIN_LIMIT
          ? "alarm"
          : maxGershgorinRatio > JBEAM_WARN_RATIO
            ? "warn"
            : "ok",
    },
    {
      label: "Pairwise Beam Ratio Max",
      value: `${maxPairwiseRatio.toFixed(2)} / 2.00`,
      status: maxPairwiseRatio > JBEAM_GERSHGORIN_LIMIT ? "alarm" : "ok",
    },
    {
      label: "Unstable Nodes (r_i > 2.0)",
      value: `${unstableNodeCount} of ${parsedNodes.length}`,
      status: unstableNodeCount > 0 ? "alarm" : "ok",
    },
    {
      label: "Repaired Max Ratio",
      value: `${repairedMaxRatio.toFixed(2)} / 2.00`,
      status: "ok",
    },
  ];

  const overlay: ParsedJbeamOverlay = {
    partName: partLabel,
    dtSec,
    nodes: parsedNodes,
    beams: parsedBeams,
    maxGershgorinRatio,
    maxPairwiseRatio,
    unstableNodeCount,
    repairedMaxRatio,
  };

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "jbeam-loader",
    version: "1.2.0",
    title: `JBeam 2000 Hz Stability Audit (${partLabel})`,
    gateName: "physics.jbeam_2000hz_stability",
    verdict,
    summary,
    targetDeck: "jbeam-ffb",
    frames,
    metrics,
  };

  return {
    ok: true,
    detectedKind: "jbeam-vehicle",
    trace,
    compactJson: JSON.stringify(root),
    jbeamOverlay: overlay,
  };
}

export function parseJbeamString(rawText: string): TraceParseResult {
  try {
    const parsed = parseJsonOrSjson(rawText);
    if (!isRecord(parsed)) {
      return { ok: false, error: "JBeam document must be an object" };
    }
    return parseJbeamVehicleTrace(parsed);
  } catch {
    return { ok: false, error: "Invalid JSON or JBeam SJSON syntax" };
  }
}
