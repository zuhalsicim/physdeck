// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { JBEAM_GERSHGORIN_LIMIT } from "../math/gershgorin.ts";
import { DeterministicRng } from "../math/prng.ts";
import { clamp } from "../math/scalar.ts";
import { getBuiltinTrace } from "../parsers/tracePresets.ts";
import type {
  BuiltinTraceKey,
  PhysDeckTraceV1,
  TraceParseSuccess,
} from "../parsers/traceTypes.ts";
import {
  boolParam,
  numParam,
  strParam,
  type DeckMetric,
  type DeckParams,
  type MetricStatus,
} from "../types.ts";
import {
  COUPLED_HISTORY_LEN,
  COUPLED_IDX_HUB_NODE,
  COUPLED_WHEEL_RAD_M,
  DT_COUPLED,
  SUBSTEPS_COUPLED,
  buildCoupledSpaceframe,
  evaluateCoupledRatios,
  stepCoupledMeshSubstep,
  type CoupledFrameBeam,
  type CoupledFrameNode,
} from "./coupledSpaceframe.ts";
import {
  VRAM_ARENA_BYTES,
  allocateVramBlock,
  auditVramArena,
  createVramSuballocState,
  drainAllVramBlocks,
  freeVramBlockAtIndex,
  type VramResourceKind,
  type VramSuballocState,
} from "./vramSuballocSolver.ts";

export {
  COUPLED_HISTORY_LEN,
  COUPLED_IDX_HUB_NODE,
  COUPLED_WHEEL_RAD_M,
  DT_COUPLED,
  evaluateCoupledRatios,
  type CoupledFrameBeam,
  type CoupledFrameNode,
};

export interface CoupledFrameState {
  readonly seed: number;
  readonly rng: DeterministicRng;
  readonly candNodes: CoupledFrameNode[];
  readonly repNodes: CoupledFrameNode[];
  readonly candBeams: CoupledFrameBeam[];
  readonly repBeams: CoupledFrameBeam[];
  readonly candArena: VramSuballocState;
  readonly repArena: VramSuballocState;
  readonly candDefectRing: Float64Array;
  readonly repDefectRing: Float64Array;
  ringIdx: number;
  simStep: number;
  roadPhase: number;
  impulseTimer: number;
  candMaxRatio: number;
  repMaxRatio: number;
  pairwiseMaxRatio: number;
  pointerActive: boolean;
  pointerFx: number;
  pointerFy: number;
  inspectedPage: number;
  lastTraceSourceParam: string;
  hasExternalTrace: boolean;
  activeParsedTrace: TraceParseSuccess | null;
  playheadIdx: number;
}

export type TraceInspectorState = CoupledFrameState;

function stepCoupledArenas(
  state: CoupledFrameState,
  vramBurstKb: number,
  strainFactor: number,
): void {
  const arenaAuditParams: DeckParams = { pageGranularityBytes: "4096" };
  const opsCount = strainFactor > 0.025 ? 3 : 2;

  for (let op = 0; op < opsCount; op += 1) {
    const occupancy = state.candArena.allocatedBytes / VRAM_ARENA_BYTES;
    const doFree =
      state.candArena.allocations.length > 8 &&
      (occupancy > 0.52 || state.rng.nextFloat() < 0.34);

    if (doFree) {
      const frac = state.rng.nextFloat();
      const cIdx = Math.min(
        state.candArena.allocations.length - 1,
        Math.floor(frac * state.candArena.allocations.length),
      );
      freeVramBlockAtIndex(state.candArena, cIdx);
      if (state.repArena.allocations.length > 0) {
        const rIdx = Math.min(
          state.repArena.allocations.length - 1,
          Math.floor(frac * state.repArena.allocations.length),
        );
        freeVramBlockAtIndex(state.repArena, rIdx);
      }
    } else {
      const kind: VramResourceKind = (state.simStep + op) % 2 === 0 ? "linear" : "optimal";
      const subPageBlocks = 3 + state.rng.nextInt(0, 11);
      const burstBlocks = Math.max(
        4,
        Math.floor(
          ((vramBurstKb * 1024 * (0.4 + strainFactor * 3.0)) / 256) *
            state.rng.nextRange(0.25, 0.95),
        ),
      );
      const rawBlocks = op === 0 ? subPageBlocks : burstBlocks;
      const nonPageMultiple = rawBlocks % 16 === 0 ? rawBlocks + 3 : rawBlocks;
      const reqBytes = Math.min(262144, nonPageMultiple * 256);

      allocateVramBlock(state.candArena, kind, reqBytes, false, 4096);
      allocateVramBlock(state.repArena, kind, reqBytes, true, 4096);
    }
  }

  auditVramArena(state.candArena, arenaAuditParams);
  auditVramArena(state.repArena, arenaAuditParams);
}

export function syncCoupledModeWithParams(state: CoupledFrameState, params: DeckParams): void {
  const requestedMode = strParam(params, "traceSource", "coupled-live") as BuiltinTraceKey;
  if (requestedMode !== state.lastTraceSourceParam) {
    state.lastTraceSourceParam = requestedMode;
    state.hasExternalTrace = false;
    state.activeParsedTrace = getBuiltinTrace(requestedMode);
    state.playheadIdx = 0;
  } else if (
    !state.hasExternalTrace &&
    requestedMode !== "coupled-live" &&
    state.activeParsedTrace === null
  ) {
    state.activeParsedTrace = getBuiltinTrace(requestedMode);
  }
}

export function applyParsedTraceToInspectorState(
  state: CoupledFrameState,
  parsed: TraceParseSuccess,
): void {
  state.hasExternalTrace = true;
  state.activeParsedTrace = parsed;
  state.playheadIdx = 0;
}

export function computeCoupledInspectorMetrics(
  state: CoupledFrameState,
  params: DeckParams,
): readonly DeckMetric[] {
  syncCoupledModeWithParams(state, params);
  const showRepaired = boolParam(params, "showRepaired", true);
  const active = state.activeParsedTrace;

  if (active !== null) {
    const baseMetrics = active.trace.metrics;
    if (baseMetrics !== undefined && baseMetrics.length > 0) {
      return showRepaired
        ? [
            ...baseMetrics.slice(0, 3),
            { label: "Repaired Fallback", value: "Active (Side-by-Side)", status: "ok" },
          ]
        : baseMetrics;
    }

    const frameIdx = clamp(state.playheadIdx, 0, Math.max(0, active.trace.frames.length - 1));
    const curFrame = active.trace.frames[frameIdx];
    const verdictStatus: MetricStatus =
      active.trace.verdict === "PASS" ? "ok" : active.trace.verdict === "FAIL" ? "alarm" : "warn";

    return [
      {
        label: "Trace Verdict",
        value: `${active.trace.verdict} (${active.trace.source})`,
        status: verdictStatus,
      },
      { label: "Gate Identifier", value: active.trace.gateName, status: "ok" },
      {
        label: "Frame Defect",
        value: `${(curFrame?.defect ?? 0).toFixed(4)} (step ${curFrame?.step ?? 0})`,
        status: (curFrame?.defect ?? 0) > 0 && !showRepaired ? "alarm" : "ok",
      },
      {
        label: "Repaired Fallback",
        value: showRepaired ? "Enabled" : "Disabled",
        status: showRepaired ? "ok" : "warn",
      },
    ];
  }

  const spokeSpring = Math.max(10000, numParam(params, "spokeSpring", 155000));
  const hubMassKg = Math.max(0.2, numParam(params, "hubMassKg", 5.4));
  const candEval = evaluateCoupledRatios(state.candNodes, state.candBeams, spokeSpring, hubMassKg, false);
  const repEval = evaluateCoupledRatios(state.repNodes, state.repBeams, spokeSpring, hubMassKg, true);
  state.candMaxRatio = candEval.maxRatio;
  state.repMaxRatio = repEval.maxRatio;
  state.pairwiseMaxRatio = candEval.pairwiseMax;

  return [
    {
      label: "Candidate Gershgorin r_max",
      value: `${state.candMaxRatio.toFixed(2)} / 2.00`,
      status:
        state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT
          ? "alarm"
          : state.candMaxRatio > 1.65
            ? "warn"
            : "ok",
    },
    {
      label: "Candidate 4 KB Collisions",
      value: `${state.candArena.granularityHazardPages} pages`,
      status: state.candArena.granularityHazardPages > 0 ? "alarm" : "ok",
    },
    {
      label: "Repaired Frame & VRAM",
      value: showRepaired
        ? `r = ${state.repMaxRatio.toFixed(2)} | ${state.repArena.granularityHazardPages} collisions`
        : "Fallback hidden",
      status: showRepaired ? "ok" : "warn",
    },
    {
      label: "16 MB Arena Conservation",
      value: `${((state.repArena.allocatedBytes + state.repArena.freeBytes) / 1048576).toFixed(2)} MB`,
      status:
        state.repArena.allocatedBytes + state.repArena.freeBytes === VRAM_ARENA_BYTES
          ? "ok"
          : "alarm",
    },
  ];
}

export function getInspectorActiveTrace(
  state: CoupledFrameState,
  params: DeckParams,
): PhysDeckTraceV1 {
  syncCoupledModeWithParams(state, params);
  if (state.activeParsedTrace !== null) {
    return state.activeParsedTrace.trace;
  }

  const frames = [];
  for (let i = 0; i < 16; i += 1) {
    const idx = (state.ringIdx + COUPLED_HISTORY_LEN - 16 + i) % COUPLED_HISTORY_LEN;
    const candD = Number((state.candDefectRing[idx] ?? 0).toFixed(4));
    const repD = Number((state.repDefectRing[idx] ?? 0).toFixed(4));
    const stepNo = Math.max(0, state.simStep - 15 + i);
    frames.push({
      step: stepNo,
      label: `Coupled frame ${stepNo}`,
      values: [Number(state.candMaxRatio.toFixed(4)), state.candArena.granularityHazardPages, candD],
      reference: [Number(state.repMaxRatio.toFixed(4)), state.repArena.granularityHazardPages, repD],
      defect: candD,
    });
  }

  const hasBreach =
    state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT || state.candArena.granularityHazardPages > 0;

  return {
    schema: "physdeck.trace.v1",
    source: "physdeck",
    version: "1.2.0",
    title: "Coupled 2000 Hz Frame + 16 MB bufferImageGranularity Trace",
    gateName: "physdeck.coupled_frame_vram",
    verdict: hasBreach ? "FAIL" : "PASS",
    summary: hasBreach
      ? `Candidate coupled loop recorded Gershgorin r = ${state.candMaxRatio.toFixed(2)} and ${state.candArena.granularityHazardPages} 4 KB page-aliasing hazards; repaired fallback kept r = ${state.repMaxRatio.toFixed(2)} and 0 hazards.`
      : `Coupled 2000 Hz frame (r = ${state.candMaxRatio.toFixed(2)}) and 16 MB arena remain within invariant bounds.`,
    targetDeck: "trace-inspector",
    frames,
    metrics: computeCoupledInspectorMetrics(state, params),
  };
}

export function createCoupledFrameState(seed: number, params: DeckParams): CoupledFrameState {
  const rng = new DeterministicRng(seed);
  const spokeSpring = numParam(params, "spokeSpring", 155000);
  const hubMassKg = numParam(params, "hubMassKg", 5.4);
  const vramBurstKb = numParam(params, "vramBurstKb", 48);
  const traceSource = strParam(params, "traceSource", "coupled-live") as BuiltinTraceKey;

  const candMesh = buildCoupledSpaceframe(hubMassKg);
  const repMesh = buildCoupledSpaceframe(hubMassKg);
  const candArena = createVramSuballocState(seed, {
    granularityGuard: false,
    pageGranularityBytes: "4096",
    autoChurn: false,
    allocSizeKb: vramBurstKb,
  });
  const repArena = createVramSuballocState(seed, {
    granularityGuard: true,
    pageGranularityBytes: "4096",
    autoChurn: false,
    allocSizeKb: vramBurstKb,
  });

  drainAllVramBlocks(candArena);
  drainAllVramBlocks(repArena);

  const candEval = evaluateCoupledRatios(candMesh.nodes, candMesh.beams, spokeSpring, hubMassKg, false);
  const repEval = evaluateCoupledRatios(repMesh.nodes, repMesh.beams, spokeSpring, hubMassKg, true);

  const state: CoupledFrameState = {
    seed,
    rng,
    candNodes: candMesh.nodes,
    repNodes: repMesh.nodes,
    candBeams: candMesh.beams,
    repBeams: repMesh.beams,
    candArena,
    repArena,
    candDefectRing: new Float64Array(COUPLED_HISTORY_LEN),
    repDefectRing: new Float64Array(COUPLED_HISTORY_LEN),
    ringIdx: 0,
    simStep: 0,
    roadPhase: rng.nextFloat(),
    impulseTimer: 0,
    candMaxRatio: candEval.maxRatio,
    repMaxRatio: repEval.maxRatio,
    pairwiseMaxRatio: candEval.pairwiseMax,
    pointerActive: false,
    pointerFx: 0,
    pointerFy: 0,
    inspectedPage: 0,
    lastTraceSourceParam: traceSource,
    hasExternalTrace: false,
    activeParsedTrace: getBuiltinTrace(traceSource),
    playheadIdx: 0,
  };

  for (let w = 0; w < 18; w += 1) {
    stepCoupledArenas(state, vramBurstKb, 0.02);
  }
  for (let s = 0; s < 32; s += 1) {
    state.roadPhase += 12.0 * DT_COUPLED;
    stepCoupledMeshSubstep(state.candNodes, state.candBeams, spokeSpring, hubMassKg, false, state.roadPhase, 0, false, 0, 0, s);
    stepCoupledMeshSubstep(state.repNodes, state.repBeams, spokeSpring, hubMassKg, true, state.roadPhase, 0, false, 0, 0, s);
  }

  state.candDefectRing[0] =
    Math.max(0, state.candMaxRatio - JBEAM_GERSHGORIN_LIMIT) + state.candArena.granularityHazardPages;
  state.repDefectRing[0] =
    Math.max(0, state.repMaxRatio - JBEAM_GERSHGORIN_LIMIT) + state.repArena.granularityHazardPages;
  state.ringIdx = 1;
  return state;
}

export function stepCoupledFrame(
  state: CoupledFrameState,
  params: DeckParams,
  substeps = 1,
): void {
  syncCoupledModeWithParams(state, params);
  const frames = Math.max(1, Math.floor(substeps));

  if (state.activeParsedTrace !== null) {
    const totalFrames = Math.max(1, state.activeParsedTrace.trace.frames.length);
    state.playheadIdx = (state.playheadIdx + frames) % totalFrames;
    state.simStep += frames;
    return;
  }

  const spokeSpring = Math.max(10000, numParam(params, "spokeSpring", 155000));
  const hubMassKg = Math.max(0.2, numParam(params, "hubMassKg", 5.4));
  const vramBurstKb = clamp(numParam(params, "vramBurstKb", 48), 8, 256);

  for (let f = 0; f < frames; f += 1) {
    let maxStrain = 0;
    for (let s = 0; s < SUBSTEPS_COUPLED; s += 1) {
      state.roadPhase += 14.0 * DT_COUPLED;
      const boost = state.impulseTimer > 0 ? state.impulseTimer / 0.35 : 0;
      if (state.impulseTimer > 0) {
        state.impulseTimer = Math.max(0, state.impulseTimer - DT_COUPLED);
      }
      const stepIdx = state.simStep * SUBSTEPS_COUPLED + s;
      const candStrain = stepCoupledMeshSubstep(
        state.candNodes,
        state.candBeams,
        spokeSpring,
        hubMassKg,
        false,
        state.roadPhase,
        boost,
        state.pointerActive,
        state.pointerFx,
        state.pointerFy,
        stepIdx,
      );
      stepCoupledMeshSubstep(
        state.repNodes,
        state.repBeams,
        spokeSpring,
        hubMassKg,
        true,
        state.roadPhase,
        boost,
        state.pointerActive,
        state.pointerFx,
        state.pointerFy,
        stepIdx,
      );
      maxStrain = Math.max(maxStrain, candStrain);
    }

    const candEval = evaluateCoupledRatios(state.candNodes, state.candBeams, spokeSpring, hubMassKg, false);
    const repEval = evaluateCoupledRatios(state.repNodes, state.repBeams, spokeSpring, hubMassKg, true);
    state.candMaxRatio = candEval.maxRatio;
    state.repMaxRatio = repEval.maxRatio;
    state.pairwiseMaxRatio = candEval.pairwiseMax;

    stepCoupledArenas(state, vramBurstKb, maxStrain);

    state.candDefectRing[state.ringIdx] =
      Math.max(0, state.candMaxRatio - JBEAM_GERSHGORIN_LIMIT) + state.candArena.granularityHazardPages;
    state.repDefectRing[state.ringIdx] =
      Math.max(0, state.repMaxRatio - JBEAM_GERSHGORIN_LIMIT) + state.repArena.granularityHazardPages;
    state.ringIdx = (state.ringIdx + 1) % COUPLED_HISTORY_LEN;
    state.simStep += 1;
  }
}

export function applyCoupledFrameAction(
  state: CoupledFrameState,
  actionId: string,
  params: DeckParams,
): void {
  if (actionId === "inject-coupled-breach") {
    params.traceSource = "coupled-live";
    params.spokeSpring = 430000;
    params.hubMassKg = 1.6;
    params.vramBurstKb = 96;
    state.lastTraceSourceParam = "coupled-live";
    state.hasExternalTrace = false;
    state.activeParsedTrace = null;
    state.impulseTimer = 0.35;
    const hub = state.candNodes[COUPLED_IDX_HUB_NODE];
    if (hub !== undefined) {
      hub.vy += 2.6;
    }
    stepCoupledFrame(state, params, 2);
  } else if (actionId === "return-coupled-live") {
    params.traceSource = "coupled-live";
    params.spokeSpring = 155000;
    params.hubMassKg = 5.4;
    params.vramBurstKb = 48;
    state.lastTraceSourceParam = "coupled-live";
    state.hasExternalTrace = false;
    state.activeParsedTrace = null;
    state.playheadIdx = 0;
    stepCoupledFrame(state, params, 1);
  } else if (actionId === "rewind-trace") {
    state.playheadIdx = 0;
  }
}

export function interactCoupledFrameAtNormalized(
  state: CoupledFrameState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  syncCoupledModeWithParams(state, params);

  if (state.activeParsedTrace !== null) {
    const totalFrames = state.activeParsedTrace.trace.frames.length;
    if (isPressed && normX >= 0.5 && totalFrames > 0) {
      state.playheadIdx = Math.floor(clamp((normX - 0.53) / 0.44, 0, 0.9999) * totalFrames);
    }
    return;
  }

  if (normX >= 0.5) {
    state.pointerActive = false;
    const col = clamp(Math.floor(((normX - 0.53) / 0.44) * 64), 0, 63);
    const row = clamp(Math.floor(((normY - 0.14) / 0.45) * 64), 0, 63);
    state.inspectedPage = row * 64 + col;
    return;
  }

  if (!isPressed) {
    state.pointerActive = false;
    state.pointerFx = 0;
    state.pointerFy = 0;
    return;
  }

  const targetX = ((normX - 0.3) / 0.18) * 0.35;
  const targetY = ((0.52 - normY) / 0.38) * 0.35;
  const hub = state.candNodes[COUPLED_IDX_HUB_NODE];
  if (hub !== undefined) {
    state.pointerActive = true;
    state.pointerFx = clamp((targetX - hub.x) * 16000, -3200, 3200);
    state.pointerFy = clamp((targetY - hub.y) * 16000, -4000, 4000);
  }
}
