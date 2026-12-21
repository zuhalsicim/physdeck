// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { DeterministicRng } from "../math/prng.ts";
import { float32Ulp } from "../math/scalar.ts";
import { numParam, strParam, type DeckParams } from "../types.ts";
import {
  NUM_GPUS,
  TIMELINE_COLS,
  initializeClusterQueue,
  parseSchedulerPolicy,
  stepClusterOnce,
  type ClusterQueueFields,
  type GpuJob,
  type GpuWidth,
  type LaneCellSnapshot,
  type SchedulerPolicy,
  type TimelineColumn,
} from "./gpuClusterScheduler.ts";

export {
  NUM_GPUS,
  TIMELINE_COLS,
  float32Ulp,
  parseSchedulerPolicy,
  type GpuJob,
  type GpuWidth,
  type LaneCellSnapshot,
  type SchedulerPolicy,
  type TimelineColumn,
};

export const STENCIL_COLS = 40;
export const STENCIL_ROWS = 24;

export interface Float32FleetState extends ClusterQueueFields {
  stencilStep: number;
  cachedBaseTempK: number;
  readonly rawInitF32: Float32Array;
  readonly rawF32: Float32Array;
  readonly rawNextF32: Float32Array;
  readonly shiftedInitF32: Float32Array;
  readonly shiftedF32: Float32Array;
  readonly shiftedNextF32: Float32Array;
  readonly exactInitF64: Float64Array;
  readonly exactF64: Float64Array;
  readonly exactNextF64: Float64Array;
  readonly stagnantMask: Uint8Array;
  ulpAtBaseK: number;
  stagnantCellFraction: number;
  rawRelativeEnergyLoss: number;
  shiftedRelativeError: number;
}

function clampBaseTempK(rawTempK: number): number {
  return Math.max(-1e6, Math.min(1e6, rawTempK));
}

function recomputeStencilErrorTelemetry(state: Float32FleetState): void {
  const baseTempK = state.cachedBaseTempK;
  let addedEnergyExact = 0.0;
  let addedEnergyRaw = 0.0;
  let errShiftSq = 0.0;
  let exactAnomSq = 0.0;

  const totalCells = STENCIL_COLS * STENCIL_ROWS;
  for (let i = 0; i < totalCells; i += 1) {
    const exNow = state.exactF64[i] ?? baseTempK;
    addedEnergyExact += exNow - (state.exactInitF64[i] ?? baseTempK);
    addedEnergyRaw += (state.rawF32[i] ?? 0) - (state.rawInitF32[i] ?? 0);

    const exactAnom = exNow - baseTempK;
    const diff = (state.shiftedF32[i] ?? 0) - exactAnom;
    errShiftSq += diff * diff;
    exactAnomSq += exactAnom * exactAnom;
  }

  state.rawRelativeEnergyLoss =
    Math.abs(addedEnergyExact) > 1e-15
      ? Math.min(1.0, Math.abs(addedEnergyExact - addedEnergyRaw) / Math.abs(addedEnergyExact))
      : 0.0;
  state.shiftedRelativeError = exactAnomSq > 1e-24 ? Math.sqrt(errShiftSq / exactAnomSq) : 0.0;
}

function initializeStencilFields(state: Float32FleetState, baseTempKRaw: number): void {
  const baseTempK = clampBaseTempK(baseTempKRaw);
  const rng = new DeterministicRng((state.seed ^ 0x2f6e2b1) >>> 0);
  state.cachedBaseTempK = baseTempK;
  state.ulpAtBaseK = float32Ulp(baseTempK);
  state.stencilStep = 0;

  for (let r = 0; r < STENCIL_ROWS; r += 1) {
    const ny = (r + 0.5) / STENCIL_ROWS;
    for (let c = 0; c < STENCIL_COLS; c += 1) {
      const nx = (c + 0.5) / STENCIL_COLS;
      const idx = r * STENCIL_COLS + c;
      const wave =
        2.2e-6 * Math.sin(2.0 * Math.PI * nx) * Math.cos(Math.PI * ny) +
        0.6e-6 * (rng.nextFloat() - 0.5);
      const exactT = baseTempK + wave;
      const rawT = Math.fround(exactT);
      const shiftT = Math.fround(wave);

      state.exactInitF64[idx] = exactT;
      state.exactF64[idx] = exactT;
      state.rawInitF32[idx] = rawT;
      state.rawF32[idx] = rawT;
      state.shiftedInitF32[idx] = shiftT;
      state.shiftedF32[idx] = shiftT;
      state.stagnantMask[idx] = 0;
    }
  }

  state.stagnantCellFraction = 0.0;
  state.rawRelativeEnergyLoss = 0.0;
  state.shiftedRelativeError = 0.0;
}

function radiativeShape(col: number, row: number, stepIdx: number): number {
  const nx = (col + 0.5) / STENCIL_COLS;
  const ny = (row + 0.5) / STENCIL_ROWS;
  const drift = (stepIdx * 0.008) % 1.0;

  let dx1 = Math.abs(nx - ((0.28 + drift) % 1.0));
  if (dx1 > 0.5) {
    dx1 = 1.0 - dx1;
  }
  const plume1 = Math.exp(-(dx1 * dx1) / 0.028 - Math.pow(ny - 0.38, 2) / 0.045);

  let dx2 = Math.abs(nx - ((0.74 + drift * 0.65) % 1.0));
  if (dx2 > 0.5) {
    dx2 = 1.0 - dx2;
  }
  const plume2 = Math.exp(-(dx2 * dx2) / 0.032 - Math.pow(ny - 0.66, 2) / 0.05);

  return Math.min(1.0, 0.3 + 0.7 * Math.max(plume1, 0.85 * plume2));
}

function stepStencilOnce(
  state: Float32FleetState,
  baseTempKRaw: number,
  forcingAmplitude: number,
  diffusionAlpha: number,
): void {
  const baseTempK = clampBaseTempK(baseTempKRaw);
  if (Math.abs(baseTempK - state.cachedBaseTempK) > 1e-9) {
    initializeStencilFields(state, baseTempK);
  }

  const alpha64 = Math.max(0.005, Math.min(0.24, diffusionAlpha));
  const alpha32 = Math.fround(alpha64);
  const amp64 = Math.max(1e-7, forcingAmplitude);

  let activeUpdates = 0;
  let stagnantCount = 0;

  for (let r = 0; r < STENCIL_ROWS; r += 1) {
    const rN = r > 0 ? r - 1 : STENCIL_ROWS - 1;
    const rS = r + 1 < STENCIL_ROWS ? r + 1 : 0;

    for (let c = 0; c < STENCIL_COLS; c += 1) {
      const cW = c > 0 ? c - 1 : STENCIL_COLS - 1;
      const cE = c + 1 < STENCIL_COLS ? c + 1 : 0;

      const idx = r * STENCIL_COLS + c;
      const idxN = rN * STENCIL_COLS + c;
      const idxS = rS * STENCIL_COLS + c;
      const idxW = r * STENCIL_COLS + cW;
      const idxE = r * STENCIL_COLS + cE;

      const forcing64 = amp64 * radiativeShape(c, r, state.stencilStep);
      const forcing32 = Math.fround(forcing64);

      const cRaw = state.rawF32[idx] ?? 0;
      const lapRaw = Math.fround(
        Math.fround(
          Math.fround((state.rawF32[idxN] ?? cRaw) - cRaw) +
            Math.fround((state.rawF32[idxS] ?? cRaw) - cRaw),
        ) +
          Math.fround(
            Math.fround((state.rawF32[idxW] ?? cRaw) - cRaw) +
              Math.fround((state.rawF32[idxE] ?? cRaw) - cRaw),
          ),
      );
      const nextRaw = Math.fround(cRaw + Math.fround(Math.fround(alpha32 * lapRaw) + forcing32));
      state.rawNextF32[idx] = nextRaw;

      const cSh = state.shiftedF32[idx] ?? 0;
      const lapSh = Math.fround(
        Math.fround(
          Math.fround((state.shiftedF32[idxN] ?? cSh) - cSh) +
            Math.fround((state.shiftedF32[idxS] ?? cSh) - cSh),
        ) +
          Math.fround(
            Math.fround((state.shiftedF32[idxW] ?? cSh) - cSh) +
              Math.fround((state.shiftedF32[idxE] ?? cSh) - cSh),
          ),
      );
      state.shiftedNextF32[idx] = Math.fround(
        cSh + Math.fround(Math.fround(alpha32 * lapSh) + forcing32),
      );

      const cEx = state.exactF64[idx] ?? baseTempK;
      const lapEx =
        (state.exactF64[idxN] ?? cEx) -
        cEx +
        ((state.exactF64[idxS] ?? cEx) - cEx) +
        ((state.exactF64[idxW] ?? cEx) - cEx) +
        ((state.exactF64[idxE] ?? cEx) - cEx);
      const dTEx = alpha64 * lapEx + forcing64;
      state.exactNextF64[idx] = cEx + dTEx;

      if (Math.abs(dTEx) > 1e-13) {
        activeUpdates += 1;
        if (nextRaw === cRaw) {
          stagnantCount += 1;
          state.stagnantMask[idx] = 1;
        } else {
          state.stagnantMask[idx] = 0;
        }
      } else {
        state.stagnantMask[idx] = 0;
      }
    }
  }

  state.rawF32.set(state.rawNextF32);
  state.shiftedF32.set(state.shiftedNextF32);
  state.exactF64.set(state.exactNextF64);
  state.stencilStep += 1;

  state.stagnantCellFraction = activeUpdates > 0 ? stagnantCount / activeUpdates : 0.0;
  recomputeStencilErrorTelemetry(state);
}

export function createFloat32FleetState(seed: number, params: DeckParams): Float32FleetState {
  const baseTempK = clampBaseTempK(numParam(params, "baseTempK", 288.15));
  const n = STENCIL_COLS * STENCIL_ROWS;

  const state: Float32FleetState = {
    seed,
    stencilStep: 0,
    cachedBaseTempK: baseTempK,
    rawInitF32: new Float32Array(n),
    rawF32: new Float32Array(n),
    rawNextF32: new Float32Array(n),
    shiftedInitF32: new Float32Array(n),
    shiftedF32: new Float32Array(n),
    shiftedNextF32: new Float32Array(n),
    exactInitF64: new Float64Array(n),
    exactF64: new Float64Array(n),
    exactNextF64: new Float64Array(n),
    stagnantMask: new Uint8Array(n),
    ulpAtBaseK: float32Ulp(baseTempK),
    stagnantCellFraction: 0.0,
    rawRelativeEnergyLoss: 0.0,
    shiftedRelativeError: 0.0,
    jobRng: new DeterministicRng((seed ^ 0x9e3779b9) >>> 0),
    clusterTick: 0,
    nextJobId: 1,
    runningJobs: [],
    waitQueue: [],
    startedJobWaits: [],
    timeline: [],
    cumulativeBusyGpuTicks: 0,
    holIdleGpuTicks: 0,
    backfilledJobsCount: 0,
    completedJobsCount: 0,
    clusterUtilization: 0.0,
    p95WaitTicks: 0.0,
    pinnedBarrierJobId: null,
    barrierFlashTicks: 0,
    scratchUsedLanes: new Uint8Array(NUM_GPUS),
  };

  initializeStencilFields(state, baseTempK);
  initializeClusterQueue(state);
  return state;
}

export function stepFloat32Fleet(
  state: Float32FleetState,
  params: DeckParams,
  substeps = 1,
): void {
  const baseTempK = numParam(params, "baseTempK", 288.15);
  const forcingAmplitude = numParam(params, "forcingAmplitude", 6e-6);
  const diffusionAlpha = numParam(params, "diffusionAlpha", 0.08);
  const policy = parseSchedulerPolicy(strParam(params, "schedulerPolicy", "backfill"));
  const arrivalRate = numParam(params, "arrivalRate", 0.55);

  const count = Math.max(1, Math.round(substeps));
  for (let s = 0; s < count; s += 1) {
    stepStencilOnce(state, baseTempK, forcingAmplitude, diffusionAlpha);
    stepClusterOnce(state, policy, arrivalRate);
  }
}

export function applyFloat32FleetAction(
  state: Float32FleetState,
  actionId: string,
  params: DeckParams,
): void {
  if (actionId === "inject-micro-forcing") {
    params.baseTempK = 288.15;
    params.forcingAmplitude = 5e-6;
    initializeStencilFields(state, 288.15);
  } else if (actionId === "burst-8gpu-job") {
    const now = state.clusterTick;
    const barrierId = state.nextJobId++;
    state.pinnedBarrierJobId = barrierId;
    state.barrierFlashTicks = 24;
    state.waitQueue.push(
      {
        id: barrierId,
        gpusRequired: 8,
        durationTicks: 14,
        submitTick: now,
        startTick: null,
        endTick: null,
        assignedLanes: [],
        wasBackfilled: false,
      },
      {
        id: state.nextJobId++,
        gpusRequired: 2,
        durationTicks: 5,
        submitTick: now,
        startTick: null,
        endTick: null,
        assignedLanes: [],
        wasBackfilled: false,
      },
      {
        id: state.nextJobId++,
        gpusRequired: 1,
        durationTicks: 4,
        submitTick: now,
        startTick: null,
        endTick: null,
        assignedLanes: [],
        wasBackfilled: false,
      },
    );
  } else if (actionId === "reset-comparison") {
    initializeStencilFields(state, numParam(params, "baseTempK", 288.15));
    initializeClusterQueue(state);
  }
}

export function injectFloat32ThermalPulse(
  state: Float32FleetState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  if (!isPressed) {
    return;
  }
  const px = normX * 960.0;
  const py = normY * 540.0;
  if (py < 68.0 || py > 249.0) {
    return;
  }
  let localX = -1.0;
  for (let p = 0; p < 3; p += 1) {
    const gx = 24.0 + p * 308.0;
    if (px >= gx && px <= gx + 296.0) {
      localX = (px - gx) / 296.0;
      break;
    }
  }
  if (localX < 0.0) {
    return;
  }
  const localY = Math.max(0.0, Math.min(1.0, (py - 74.0) / 169.0));
  const forcingAmp = Math.max(1e-7, numParam(params, "forcingAmplitude", 6e-6));
  const cx = Math.max(0.0, Math.min(STENCIL_COLS - 1, localX * STENCIL_COLS - 0.5));
  const cy = Math.max(0.0, Math.min(STENCIL_ROWS - 1, localY * STENCIL_ROWS - 0.5));

  for (let r = 0; r < STENCIL_ROWS; r += 1) {
    const dy = r - cy;
    for (let c = 0; c < STENCIL_COLS; c += 1) {
      const dSq = (c - cx) * (c - cx) + dy * dy;
      if (dSq <= 16.0) {
        const idx = r * STENCIL_COLS + c;
        const pulse64 = 2.4 * forcingAmp * Math.exp(-dSq / 5.0);
        const pulse32 = Math.fround(pulse64);
        state.rawF32[idx] = Math.fround((state.rawF32[idx] ?? 0) + pulse32);
        state.shiftedF32[idx] = Math.fround((state.shiftedF32[idx] ?? 0) + pulse32);
        state.exactF64[idx] = (state.exactF64[idx] ?? state.cachedBaseTempK) + pulse64;
      }
    }
  }
  recomputeStencilErrorTelemetry(state);
}
