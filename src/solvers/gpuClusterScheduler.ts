// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { DeterministicRng } from "../math/prng.ts";
import { computePercentile95 } from "../math/scalar.ts";

export const NUM_GPUS = 8;
export const TIMELINE_COLS = 68;

export type SchedulerPolicy = "backfill" | "fifo";
export type GpuWidth = 1 | 2 | 4 | 8;

export interface GpuJob {
  readonly id: number;
  readonly gpusRequired: GpuWidth;
  readonly durationTicks: number;
  readonly submitTick: number;
  startTick: number | null;
  endTick: number | null;
  assignedLanes: readonly number[];
  wasBackfilled: boolean;
}

export interface LaneCellSnapshot {
  readonly jobId: number;
  readonly gpusRequired: number;
  readonly wasBackfilled: boolean;
  readonly holBlocked: boolean;
}

export interface TimelineColumn {
  readonly tick: number;
  readonly lanes: readonly LaneCellSnapshot[];
}

export interface ClusterQueueFields {
  seed: number;
  jobRng: DeterministicRng;
  clusterTick: number;
  nextJobId: number;
  readonly runningJobs: GpuJob[];
  readonly waitQueue: GpuJob[];
  readonly startedJobWaits: number[];
  readonly timeline: TimelineColumn[];
  cumulativeBusyGpuTicks: number;
  holIdleGpuTicks: number;
  backfilledJobsCount: number;
  completedJobsCount: number;
  clusterUtilization: number;
  p95WaitTicks: number;
  pinnedBarrierJobId: number | null;
  barrierFlashTicks: number;
  readonly scratchUsedLanes: Uint8Array;
}

export function parseSchedulerPolicy(raw: string): SchedulerPolicy {
  return raw === "fifo" ? "fifo" : "backfill";
}

export function initializeClusterQueue(state: ClusterQueueFields): void {
  state.jobRng = new DeterministicRng((state.seed ^ 0x9e3779b9) >>> 0);
  state.clusterTick = 0;
  state.nextJobId = 1;
  state.runningJobs.length = 0;
  state.waitQueue.length = 0;
  state.startedJobWaits.length = 0;
  state.timeline.length = 0;
  state.cumulativeBusyGpuTicks = 0;
  state.holIdleGpuTicks = 0;
  state.backfilledJobsCount = 0;
  state.completedJobsCount = 0;
  state.clusterUtilization = 0.0;
  state.p95WaitTicks = 0.0;
  state.pinnedBarrierJobId = null;
  state.barrierFlashTicks = 0;

  state.runningJobs.push(
    {
      id: state.nextJobId++,
      gpusRequired: 2,
      durationTicks: 16,
      submitTick: 0,
      startTick: 0,
      endTick: 16,
      assignedLanes: [0, 1],
      wasBackfilled: false,
    },
    {
      id: state.nextJobId++,
      gpusRequired: 2,
      durationTicks: 9,
      submitTick: 0,
      startTick: 0,
      endTick: 9,
      assignedLanes: [2, 3],
      wasBackfilled: false,
    },
  );

  for (const [gpusRequired, durationTicks] of [
    [8, 12],
    [2, 6],
    [2, 7],
    [1, 5],
  ] as const) {
    state.waitQueue.push({
      id: state.nextJobId++,
      gpusRequired,
      durationTicks,
      submitTick: 0,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    });
  }
}

function getFreeLanes(runningJobs: readonly GpuJob[], used: Uint8Array): number[] {
  used.fill(0);
  for (const job of runningJobs) {
    for (const lane of job.assignedLanes) {
      if (lane >= 0 && lane < NUM_GPUS) {
        used[lane] = 1;
      }
    }
  }
  const free: number[] = [];
  for (let g = 0; g < NUM_GPUS; g += 1) {
    if ((used[g] ?? 0) === 0) {
      free.push(g);
    }
  }
  return free;
}

export function stepClusterOnce(
  state: ClusterQueueFields,
  policy: SchedulerPolicy,
  arrivalRate: number,
): void {
  const now = state.clusterTick + 1;
  state.clusterTick = now;
  if (state.barrierFlashTicks > 0) {
    state.barrierFlashTicks -= 1;
  }

  for (let i = state.runningJobs.length - 1; i >= 0; i -= 1) {
    const job = state.runningJobs[i];
    if (job !== undefined && job.endTick !== null && job.endTick <= now) {
      state.runningJobs.splice(i, 1);
      state.completedJobsCount += 1;
    }
  }

  const uArrive = state.jobRng.nextFloat();
  const uWidth = state.jobRng.nextFloat();
  const uDur = state.jobRng.nextFloat();
  const effRate = Math.max(0.05, Math.min(0.95, arrivalRate));

  if (uArrive < effRate && state.waitQueue.length < 96) {
    let gpusRequired: GpuWidth;
    let durationTicks: number;
    if (uWidth < 0.36) {
      gpusRequired = 1;
      durationTicks = 4 + Math.floor(uDur * 6);
    } else if (uWidth < 0.66) {
      gpusRequired = 2;
      durationTicks = 5 + Math.floor(uDur * 7);
    } else if (uWidth < 0.84) {
      gpusRequired = 4;
      durationTicks = 8 + Math.floor(uDur * 8);
    } else {
      gpusRequired = 8;
      durationTicks = 10 + Math.floor(uDur * 9);
    }
    state.waitQueue.push({
      id: state.nextJobId++,
      gpusRequired,
      durationTicks,
      submitTick: now,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    });
  }

  const freeLanes = getFreeLanes(state.runningJobs, state.scratchUsedLanes);
  while (state.waitQueue.length > 0) {
    const head = state.waitQueue[0];
    if (head === undefined || head.gpusRequired > freeLanes.length) {
      break;
    }
    state.waitQueue.shift();
    head.startTick = now;
    head.endTick = now + head.durationTicks;
    head.assignedLanes = freeLanes.splice(0, head.gpusRequired);
    head.wasBackfilled = false;
    state.runningJobs.push(head);
    state.startedJobWaits.push(now - head.submitTick);
  }

  if (policy === "backfill" && state.waitQueue.length > 1 && freeLanes.length > 0) {
    const headJob = state.waitQueue[0];
    if (headJob !== undefined) {
      const sortedRunning = [...state.runningJobs].sort(
        (a, b) => (a.endTick ?? now) - (b.endTick ?? now),
      );
      let projectedFree = freeLanes.length;
      let shadowStartTick = now;
      for (const rj of sortedRunning) {
        const endT = rj.endTick ?? now;
        if (projectedFree >= headJob.gpusRequired && endT > shadowStartTick) {
          break;
        }
        projectedFree += rj.gpusRequired;
        shadowStartTick = endT;
      }
      let surplusAtShadow = Math.max(0, projectedFree - headJob.gpusRequired);

      for (let qIdx = 1; qIdx < state.waitQueue.length && freeLanes.length > 0; qIdx += 1) {
        const cand = state.waitQueue[qIdx];
        if (cand === undefined || cand.gpusRequired > freeLanes.length) {
          continue;
        }
        const finishesBeforeShadow = now + cand.durationTicks <= shadowStartTick;
        const fitsInSurplus = cand.gpusRequired <= surplusAtShadow;
        if (finishesBeforeShadow || fitsInSurplus) {
          if (!finishesBeforeShadow) {
            surplusAtShadow -= cand.gpusRequired;
          }
          state.waitQueue.splice(qIdx, 1);
          qIdx -= 1;
          cand.startTick = now;
          cand.endTick = now + cand.durationTicks;
          cand.assignedLanes = freeLanes.splice(0, cand.gpusRequired);
          cand.wasBackfilled = true;
          state.runningJobs.push(cand);
          state.backfilledJobsCount += 1;
          state.startedJobWaits.push(now - cand.submitTick);
        }
      }
    }
  }

  const laneCells: LaneCellSnapshot[] = Array.from({ length: NUM_GPUS }, () => ({
    jobId: 0,
    gpusRequired: 0,
    wasBackfilled: false,
    holBlocked: state.waitQueue.length > 0,
  }));

  let busyGpus = 0;
  for (const rj of state.runningJobs) {
    busyGpus += rj.gpusRequired;
    for (const lane of rj.assignedLanes) {
      if (lane >= 0 && lane < NUM_GPUS) {
        laneCells[lane] = {
          jobId: rj.id,
          gpusRequired: rj.gpusRequired,
          wasBackfilled: rj.wasBackfilled,
          holBlocked: false,
        };
      }
    }
  }

  state.cumulativeBusyGpuTicks += busyGpus;
  if (state.waitQueue.length > 0 && busyGpus < NUM_GPUS) {
    state.holIdleGpuTicks += NUM_GPUS - busyGpus;
  }
  state.clusterUtilization = state.cumulativeBusyGpuTicks / (NUM_GPUS * state.clusterTick);

  const allWaits: number[] = [...state.startedJobWaits];
  for (const wj of state.waitQueue) {
    allWaits.push(now - wj.submitTick);
  }
  state.p95WaitTicks = computePercentile95(allWaits);

  state.timeline.push({ tick: now, lanes: laneCells });
  if (state.timeline.length > TIMELINE_COLS) {
    state.timeline.shift();
  }
}
