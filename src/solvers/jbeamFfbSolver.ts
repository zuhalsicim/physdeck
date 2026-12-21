// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  JBEAM_GERSHGORIN_LIMIT,
  JBEAM_WARN_RATIO,
  computeNodalGershgorinOmegaDt,
  computePairwiseOmegaDt,
} from "../math/gershgorin.ts";
import { DeterministicRng } from "../math/prng.ts";
import { clamp } from "../math/scalar.ts";
import { numParam, type DeckParams } from "../types.ts";
import {
  FFB_FFT_HALF,
  FFB_FFT_SIZE,
  FFB_RATTLE_CUTOFF_HZ,
  FFB_SAMPLE_RATE_HZ,
  IDX_HUB,
  IDX_RIM_FIRST,
  IDX_UPRIGHT_BOT,
  IDX_UPRIGHT_TOP,
  RIM_STATIONS,
  WHEEL_RADIUS_M,
  beamEffectiveDamping,
  beamEffectiveStiffness,
  buildSuspensionGraph,
  recomputeFfbSpectrum,
  sawtoothKerbHeightM,
  type BeamRole,
  type JbeamBeam,
  type JbeamNode,
} from "./jbeamMeshBuilder.ts";

export {
  FFB_FFT_HALF,
  FFB_FFT_SIZE,
  FFB_RATTLE_CUTOFF_HZ,
  FFB_SAMPLE_RATE_HZ,
  IDX_HUB,
  RIM_STATIONS,
  WHEEL_RADIUS_M,
  sawtoothKerbHeightM,
  type BeamRole,
  type JbeamBeam,
  type JbeamNode,
};

export const JBEAM_DT_PHYS = 0.0005;
const SUBSTEPS_PER_FRAME = 32;
const FFB_DECIMATION = 4;
const MAX_SAFE_EXCURSION_M = 0.082;

export const JBEAM_VERLET_LIMIT = JBEAM_GERSHGORIN_LIMIT;
export const JBEAM_WARN_LIMIT = JBEAM_WARN_RATIO;

export interface JbeamFfbState {
  readonly seed: number;
  readonly rng: DeterministicRng;
  readonly nodes: JbeamNode[];
  readonly beams: JbeamBeam[];
  readonly tierodBeamIndex: number;
  readonly ffbRawRing: Float64Array;
  readonly ffbClippedRing: Float64Array;
  readonly fftSpectrum: Float64Array;
  readonly scratchFx: Float64Array;
  readonly scratchFy: Float64Array;
  readonly scratchFxDamp: Float64Array;
  readonly scratchFyDamp: Float64Array;
  readonly scratchSumK: Float64Array;
  readonly scratchSumC: Float64Array;
  readonly scratchFftRe: Float64Array;
  readonly scratchFftIm: Float64Array;
  ringWriteIdx: number;
  physStepCounter: number;
  simTimeSec: number;
  roadPhaseCycles: number;
  wheelSpinRad: number;
  kerbStrikeTimerSec: number;
  tierodStaticForceN: number;
  nodalGershgorinMax: number;
  hubGershgorinDt: number;
  pairwiseOmegaDtMax: number;
  rattleEnergyRatio: number;
  ffbClipRatio: number;
  ffbPeakNm: number;
  latestFfbNm: number;
  clampTriggered: boolean;
  pointerForceX: number;
  pointerForceY: number;
  pointerActive: boolean;
}

export interface JbeamStabilityReport {
  readonly nodalGershgorinMax: number;
  readonly hubGershgorinDt: number;
  readonly pairwiseOmegaDtMax: number;
}

export function computeJbeamStability(
  state: JbeamFfbState,
  params: DeckParams,
): JbeamStabilityReport {
  const spokeSpring = Math.max(1000, numParam(params, "spokeSpring", 140000));
  const hubMassKg = Math.max(0.05, numParam(params, "hubMassKg", 6.5));

  const hubNode = state.nodes[IDX_HUB];
  if (hubNode !== undefined) {
    hubNode.mass = hubMassKg;
  }

  const sumStiffness = state.scratchSumK;
  sumStiffness.fill(0);
  let pairwiseMax = 0;

  for (const beam of state.beams) {
    const k = beamEffectiveStiffness(beam, spokeSpring);
    const nodeA = state.nodes[beam.a];
    const nodeB = state.nodes[beam.b];
    if (nodeA === undefined || nodeB === undefined) {
      continue;
    }
    sumStiffness[beam.a] = (sumStiffness[beam.a] ?? 0) + k;
    sumStiffness[beam.b] = (sumStiffness[beam.b] ?? 0) + k;

    const omegaPairDt = computePairwiseOmegaDt(
      k,
      nodeA.mass,
      nodeA.pinned,
      nodeB.mass,
      nodeB.pinned,
      JBEAM_DT_PHYS,
    );
    beam.pairwiseDt = omegaPairDt;
    if (omegaPairDt > pairwiseMax) {
      pairwiseMax = omegaPairDt;
    }
  }

  let nodalMax = 0;
  let hubGersh = 0;
  for (let i = 0; i < state.nodes.length; i += 1) {
    const node = state.nodes[i];
    if (node === undefined) {
      continue;
    }
    const gDt = computeNodalGershgorinOmegaDt(
      sumStiffness[i] ?? 0,
      node.mass,
      JBEAM_DT_PHYS,
      node.pinned,
    );
    node.gershgorinDt = gDt;
    if (i === IDX_HUB) {
      hubGersh = gDt;
    }
    if (gDt > nodalMax) {
      nodalMax = gDt;
    }
  }

  state.nodalGershgorinMax = nodalMax;
  state.hubGershgorinDt = hubGersh;
  state.pairwiseOmegaDtMax = pairwiseMax;

  return {
    nodalGershgorinMax: nodalMax,
    hubGershgorinDt: hubGersh,
    pairwiseOmegaDtMax: pairwiseMax,
  };
}

function updateFfbTelemetry(state: JbeamFfbState, ffbLimitNmRaw: number): void {
  const res = recomputeFfbSpectrum({
    ffbRawRing: state.ffbRawRing,
    ffbClippedRing: state.ffbClippedRing,
    fftSpectrum: state.fftSpectrum,
    scratchFftRe: state.scratchFftRe,
    scratchFftIm: state.scratchFftIm,
    ringWriteIdx: state.ringWriteIdx,
    ffbLimitNmRaw,
  });
  state.rattleEnergyRatio = res.rattleEnergyRatio;
  state.ffbClipRatio = res.ffbClipRatio;
  state.ffbPeakNm = res.ffbPeakNm;
}

function stepPhysicsSubstep(
  state: JbeamFfbState,
  params: DeckParams,
  enableKerbExcitation = true,
): void {
  const spokeSpring = Math.max(1000, numParam(params, "spokeSpring", 140000));
  const hubMassKg = Math.max(0.05, numParam(params, "hubMassKg", 6.5));
  const beamDamp = Math.max(0, numParam(params, "beamDamp", 320));
  const kerbFreqHz = Math.max(0, numParam(params, "kerbFreqHz", 12));
  const ffbLimitNm = Math.max(0.5, numParam(params, "ffbLimitNm", 9));

  const hubNode = state.nodes[IDX_HUB];
  if (hubNode !== undefined) {
    hubNode.mass = hubMassKg;
  }

  const nodeCount = state.nodes.length;
  const { scratchFx: fx, scratchFy: fy, scratchFxDamp: fxDamp, scratchFyDamp: fyDamp, scratchSumC: sumC } = state;
  fx.fill(0);
  fy.fill(0);
  fxDamp.fill(0);
  fyDamp.fill(0);
  sumC.fill(0);

  for (let i = 0; i < nodeCount; i += 1) {
    const node = state.nodes[i];
    if (node !== undefined && !node.pinned) {
      fy[i] = -9.81 * node.mass;
    }
  }
  fy[IDX_UPRIGHT_TOP] = (fy[IDX_UPRIGHT_TOP] ?? 0) - 420.0;
  fy[IDX_UPRIGHT_BOT] = (fy[IDX_UPRIGHT_BOT] ?? 0) - 520.0;

  if (state.pointerActive) {
    fx[IDX_HUB] = (fx[IDX_HUB] ?? 0) + state.pointerForceX;
    fy[IDX_HUB] = (fy[IDX_HUB] ?? 0) + state.pointerForceY;
  }

  for (const beam of state.beams) {
    const na = state.nodes[beam.a];
    const nb = state.nodes[beam.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    const dx = nb.x - na.x;
    const dy = nb.y - na.y;
    const dist = Math.max(1e-6, Math.hypot(dx, dy));
    const nx = dx / dist;
    const ny = dy / dist;
    const ext = dist - beam.restLen;
    beam.strain = clamp(ext / Math.max(0.02, beam.restLen), -1.0, 1.0);

    const relVel = (nb.vx - na.vx) * nx + (nb.vy - na.vy) * ny;
    const k = beamEffectiveStiffness(beam, spokeSpring);
    const c = beamEffectiveDamping(beam, beamDamp);
    const elasticAxial = k * ext;
    const viscousAxial = c * relVel;
    beam.axialForceN = elasticAxial + viscousAxial;

    fx[beam.a] = (fx[beam.a] ?? 0) + elasticAxial * nx;
    fy[beam.a] = (fy[beam.a] ?? 0) + elasticAxial * ny;
    fx[beam.b] = (fx[beam.b] ?? 0) - elasticAxial * nx;
    fy[beam.b] = (fy[beam.b] ?? 0) - elasticAxial * ny;

    fxDamp[beam.a] = (fxDamp[beam.a] ?? 0) + viscousAxial * nx;
    fyDamp[beam.a] = (fyDamp[beam.a] ?? 0) + viscousAxial * ny;
    fxDamp[beam.b] = (fxDamp[beam.b] ?? 0) - viscousAxial * nx;
    fyDamp[beam.b] = (fyDamp[beam.b] ?? 0) - viscousAxial * ny;
    sumC[beam.a] = (sumC[beam.a] ?? 0) + c;
    sumC[beam.b] = (sumC[beam.b] ?? 0) + c;
  }

  if (enableKerbExcitation) {
    state.roadPhaseCycles += kerbFreqHz * JBEAM_DT_PHYS;
    state.wheelSpinRad = (state.wheelSpinRad + 14.0 * JBEAM_DT_PHYS) % (2.0 * Math.PI);
  }
  const strikeBoost =
    enableKerbExcitation && state.kerbStrikeTimerSec > 0 ? state.kerbStrikeTimerSec / 0.42 : 0;
  if (enableKerbExcitation && state.kerbStrikeTimerSec > 0) {
    state.kerbStrikeTimerSec = Math.max(0, state.kerbStrikeTimerSec - JBEAM_DT_PHYS);
  }

  const baseGroundY = -WHEEL_RADIUS_M + 0.009;
  const hubX = hubNode?.x ?? 0;
  const hubY = hubNode?.y ?? 0;
  const hubVx = hubNode?.vx ?? 0;
  const hubVy = hubNode?.vy ?? 0;

  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const idx = IDX_RIM_FIRST + r;
    const rimNode = state.nodes[idx];
    if (rimNode === undefined) {
      continue;
    }
    const relX = rimNode.x - hubX;
    const relY = rimNode.y - hubY;
    const relR = Math.max(0.05, Math.hypot(relX, relY));
    const tx = -relY / relR;
    const ty = relX / relR;
    const curTheta = Math.atan2(relY, relX);
    const restTheta = Math.atan2(rimNode.restY, rimNode.restX);
    const dTheta = Math.atan2(Math.sin(curTheta - restTheta), Math.cos(curTheta - restTheta));
    const tangVel = (rimNode.vx - hubVx) * tx + (rimNode.vy - hubVy) * ty;
    const tangSpring = -4500 * WHEEL_RADIUS_M * dTheta;
    const tangDamp = -85 * tangVel;
    fx[idx] = (fx[idx] ?? 0) + tangSpring * tx;
    fy[idx] = (fy[idx] ?? 0) + tangSpring * ty;
    fxDamp[idx] = (fxDamp[idx] ?? 0) + tangDamp * tx;
    fyDamp[idx] = (fyDamp[idx] ?? 0) + tangDamp * ty;
    sumC[idx] = (sumC[idx] ?? 0) + 85;

    const spatialPhase = state.roadPhaseCycles + rimNode.x * 1.6;
    const kerbOffset = enableKerbExcitation ? sawtoothKerbHeightM(spatialPhase, strikeBoost) : 0;
    const penetration = baseGroundY + kerbOffset - rimNode.y;
    if (penetration > 0) {
      const normalForce = Math.max(0, 320000 * penetration - 540 * rimNode.vy);
      fy[idx] = (fy[idx] ?? 0) + normalForce;
      const kerbSlope = enableKerbExcitation ? Math.cos(2.0 * Math.PI * spatialPhase) : 0;
      fx[idx] = (fx[idx] ?? 0) + normalForce * (0.22 + 0.24 * kerbSlope);
    }
  }

  let anyClamped = false;
  for (let i = 0; i < nodeCount; i += 1) {
    const node = state.nodes[i];
    if (node === undefined || node.pinned) {
      continue;
    }
    const invM = 1.0 / Math.max(0.05, node.mass);
    const dampDenom = 1.0 + (sumC[i] ?? 0) * invM * JBEAM_DT_PHYS;
    let ax = ((fx[i] ?? 0) + (fxDamp[i] ?? 0) / dampDenom) * invM;
    let ay = ((fy[i] ?? 0) + (fyDamp[i] ?? 0) / dampDenom) * invM;

    if (node.gershgorinDt >= JBEAM_VERLET_LIMIT) {
      const excess = Math.min(2.5, node.gershgorinDt - JBEAM_VERLET_LIMIT + 0.18);
      const altSign = (state.physStepCounter & 1) === 0 ? 1.0 : -1.0;
      ax += altSign * excess * 1650.0;
      ay -= altSign * excess * 1950.0;
    }

    node.vx = (node.vx + ax * JBEAM_DT_PHYS) * 0.9992;
    node.vy = (node.vy + ay * JBEAM_DT_PHYS) * 0.9992;
    node.x += node.vx * JBEAM_DT_PHYS;
    node.y += node.vy * JBEAM_DT_PHYS;

    const dxRest = node.x - node.restX;
    const dyRest = node.y - node.restY;
    const disp = Math.hypot(dxRest, dyRest);
    if (!Number.isFinite(disp) || disp > MAX_SAFE_EXCURSION_M) {
      anyClamped = true;
      if (Number.isFinite(disp) && disp > 1e-9) {
        const scale = MAX_SAFE_EXCURSION_M / disp;
        node.x = node.restX + dxRest * scale;
        node.y = node.restY + dyRest * scale;
      } else {
        node.x = node.restX;
        node.y = node.restY;
      }
      node.vx = clamp(-node.vx * 0.45, -18.0, 18.0);
      node.vy = clamp(-node.vy * 0.45, -18.0, 18.0);
    }
  }

  state.clampTriggered =
    anyClamped || state.nodalGershgorinMax >= JBEAM_VERLET_LIMIT ? anyClamped : false;
  state.physStepCounter += 1;
  state.simTimeSec += JBEAM_DT_PHYS;

  if (enableKerbExcitation && state.physStepCounter % FFB_DECIMATION === 0) {
    const axialN = state.beams[state.tierodBeamIndex]?.axialForceN ?? 0;
    const rawTorqueNm = 2.2 + (axialN - state.tierodStaticForceN) * 0.0145;
    state.ffbRawRing[state.ringWriteIdx] = rawTorqueNm;
    state.ffbClippedRing[state.ringWriteIdx] = clamp(rawTorqueNm, -ffbLimitNm, ffbLimitNm);
    state.latestFfbNm = state.ffbClippedRing[state.ringWriteIdx] ?? 0;
    state.ringWriteIdx = (state.ringWriteIdx + 1) % FFB_FFT_SIZE;
  }
}

export function defaultJbeamFfbParams(): DeckParams {
  return {
    spokeSpring: 140000,
    hubMassKg: 6.5,
    beamDamp: 320,
    kerbFreqHz: 12,
    ffbLimitNm: 9,
  };
}

export function createJbeamFfbState(seed: number, params: DeckParams): JbeamFfbState {
  const rng = new DeterministicRng(seed);
  const hubMassKg = numParam(params, "hubMassKg", 6.5);
  const ffbLimitNm = numParam(params, "ffbLimitNm", 9);
  const graph = buildSuspensionGraph(hubMassKg);

  const state: JbeamFfbState = {
    seed,
    rng,
    nodes: graph.nodes,
    beams: graph.beams,
    tierodBeamIndex: graph.tierodBeamIndex,
    ffbRawRing: new Float64Array(FFB_FFT_SIZE),
    ffbClippedRing: new Float64Array(FFB_FFT_SIZE),
    fftSpectrum: new Float64Array(FFB_FFT_HALF),
    scratchFx: new Float64Array(graph.nodes.length),
    scratchFy: new Float64Array(graph.nodes.length),
    scratchFxDamp: new Float64Array(graph.nodes.length),
    scratchFyDamp: new Float64Array(graph.nodes.length),
    scratchSumK: new Float64Array(graph.nodes.length),
    scratchSumC: new Float64Array(graph.nodes.length),
    scratchFftRe: new Float64Array(FFB_FFT_SIZE),
    scratchFftIm: new Float64Array(FFB_FFT_SIZE),
    ringWriteIdx: 0,
    physStepCounter: 0,
    simTimeSec: 0,
    roadPhaseCycles: rng.nextFloat(),
    wheelSpinRad: 0,
    kerbStrikeTimerSec: 0,
    tierodStaticForceN: 0,
    nodalGershgorinMax: 0,
    hubGershgorinDt: 0,
    pairwiseOmegaDtMax: 0,
    rattleEnergyRatio: 0,
    ffbClipRatio: 0,
    ffbPeakNm: 0,
    latestFfbNm: 0,
    clampTriggered: false,
    pointerForceX: 0,
    pointerForceY: 0,
    pointerActive: false,
  };

  const settleParams: DeckParams = {
    ...params,
    spokeSpring: Math.min(200000, numParam(params, "spokeSpring", 140000)),
    hubMassKg: Math.max(4.5, hubMassKg),
    beamDamp: 750,
  };
  computeJbeamStability(state, settleParams);
  for (let s = 0; s < 520; s += 1) {
    stepPhysicsSubstep(state, settleParams, false);
  }
  state.tierodStaticForceN = state.beams[state.tierodBeamIndex]?.axialForceN ?? 0;

  computeJbeamStability(state, params);
  for (let s = 0; s < (FFB_FFT_SIZE + 48) * FFB_DECIMATION; s += 1) {
    stepPhysicsSubstep(state, params, true);
  }
  updateFfbTelemetry(state, ffbLimitNm);
  return state;
}

export function stepJbeamFfb(state: JbeamFfbState, params: DeckParams, substeps = 1): void {
  const frames = Math.max(1, Math.floor(substeps));
  computeJbeamStability(state, params);
  for (let s = 0; s < frames * SUBSTEPS_PER_FRAME; s += 1) {
    stepPhysicsSubstep(state, params);
  }
  updateFfbTelemetry(state, numParam(params, "ffbLimitNm", 9));
}

export function applyJbeamFfbAction(
  state: JbeamFfbState,
  actionId: string,
  params: DeckParams,
): void {
  if (actionId === "hit-kerb") {
    state.kerbStrikeTimerSec = 0.42;
    for (let r = 0; r < RIM_STATIONS; r += 1) {
      const node = state.nodes[IDX_RIM_FIRST + r];
      if (node !== undefined && node.y < -0.18) {
        node.vy += 2.6;
        node.vx += 0.9;
      }
    }
    stepJbeamFfb(state, params, 1);
  } else if (actionId === "pluck-hub") {
    const hub = state.nodes[IDX_HUB];
    if (hub !== undefined) {
      hub.vx += 2.4;
      hub.vy += 3.2;
    }
    stepJbeamFfb(state, params, 1);
  } else if (actionId === "inject-hub-explosion") {
    params.spokeSpring = 420000;
    params.hubMassKg = 1.8;
    params.beamDamp = 110;
    const hub = state.nodes[IDX_HUB];
    if (hub !== undefined) {
      hub.mass = 1.8;
      hub.vy += 1.4;
    }
    computeJbeamStability(state, params);
    stepJbeamFfb(state, params, 2);
  } else if (actionId === "calm-setup") {
    for (const [k, v] of Object.entries(defaultJbeamFfbParams())) {
      params[k] = v;
    }
    const fresh = createJbeamFfbState(state.seed, params);
    state.nodes.splice(0, state.nodes.length, ...fresh.nodes);
    state.beams.splice(0, state.beams.length, ...fresh.beams);
    state.ffbRawRing.set(fresh.ffbRawRing);
    state.ffbClippedRing.set(fresh.ffbClippedRing);
    state.fftSpectrum.set(fresh.fftSpectrum);
    state.ringWriteIdx = fresh.ringWriteIdx;
    state.physStepCounter = fresh.physStepCounter;
    state.simTimeSec = fresh.simTimeSec;
    state.roadPhaseCycles = fresh.roadPhaseCycles;
    state.kerbStrikeTimerSec = 0;
    state.tierodStaticForceN = fresh.tierodStaticForceN;
    state.nodalGershgorinMax = fresh.nodalGershgorinMax;
    state.hubGershgorinDt = fresh.hubGershgorinDt;
    state.pairwiseOmegaDtMax = fresh.pairwiseOmegaDtMax;
    state.rattleEnergyRatio = fresh.rattleEnergyRatio;
    state.ffbClipRatio = fresh.ffbClipRatio;
    state.ffbPeakNm = fresh.ffbPeakNm;
    state.latestFfbNm = fresh.latestFfbNm;
    state.clampTriggered = false;
  }
}

export function setJbeamPointerTarget(
  state: JbeamFfbState,
  normX: number,
  normY: number,
  isPressed: boolean,
): void {
  if (!isPressed || normX > 0.5) {
    state.pointerActive = false;
    state.pointerForceX = 0;
    state.pointerForceY = 0;
    return;
  }
  const targetX = ((normX - 0.29) / 0.2) * 0.4;
  const targetY = ((0.52 - normY) / 0.4) * 0.4;
  const hub = state.nodes[IDX_HUB];
  if (hub !== undefined) {
    state.pointerActive = true;
    state.pointerForceX = clamp((targetX - hub.x) * 18000, -3500, 3500);
    state.pointerForceY = clamp((targetY - hub.y) * 18000, -4500, 4500);
  }
}
