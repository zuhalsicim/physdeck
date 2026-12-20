import { DeterministicRng } from "../core/prng.ts";
import type {
  DeckAction,
  DeckControl,
  DeckMetric,
  DeckParams,
  DeckPreset,
  MetricStatus,
  SimulationDeck,
} from "../core/types.ts";
import { numParam, strParam } from "../core/types.ts";

export const STENCIL_COLS = 40;
export const STENCIL_ROWS = 24;
export const NUM_GPUS = 8;
const TIMELINE_COLS = 68;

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

export interface Float32FleetState {
  seed: number;
  stencilStep: number;

  // Top Half: 2D Atmospheric Radiative-Diffusion Stencil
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

  // Bottom Half: 8-GPU Discrete-Event Cluster Scheduler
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

function buildThermalLut(stops: readonly (readonly [number, number, number])[]): readonly string[] {
  const lut: string[] = [];
  const segs = stops.length - 1;
  for (let i = 0; i < 256; i += 1) {
    const t = (i / 255) * segs;
    const idx = Math.min(segs - 1, Math.floor(t));
    const frac = t - idx;
    const c0 = stops[idx] ?? [0, 0, 0];
    const c1 = stops[idx + 1] ?? [255, 255, 255];
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * frac);
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * frac);
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * frac);
    lut.push(`rgb(${r},${g},${b})`);
  }
  return lut;
}

const THERMAL_ANOMALY_LUT: readonly string[] = buildThermalLut([
  [10, 22, 46],
  [24, 74, 138],
  [44, 148, 178],
  [124, 206, 152],
  [238, 194, 78],
  [238, 96, 54],
]);

const ULP_SCRATCH_VIEW = new DataView(new ArrayBuffer(4));

/**
 * Computes the exact IEEE-754 binary32 ULP spacing at x using bit-level Float32Array inspection.
 */
export function float32Ulp(x: number): number {
  ULP_SCRATCH_VIEW.setFloat32(0, Math.abs(x), true);
  const bits = ULP_SCRATCH_VIEW.getUint32(0, true);
  if (bits >= 0x7f800000) {
    return Number.NaN;
  }
  const current = ULP_SCRATCH_VIEW.getFloat32(0, true);
  ULP_SCRATCH_VIEW.setUint32(0, bits + 1, true);
  return ULP_SCRATCH_VIEW.getFloat32(0, true) - current;
}

function parseSchedulerPolicy(raw: string): SchedulerPolicy {
  return raw === "fifo" ? "fifo" : "backfill";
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
    const exInit = state.exactInitF64[i] ?? baseTempK;
    addedEnergyExact += exNow - exInit;

    const rawNow = state.rawF32[i] ?? 0;
    const rawInit = state.rawInitF32[i] ?? 0;
    addedEnergyRaw += rawNow - rawInit;

    const exactAnom = exNow - baseTempK;
    const shiftAnom = state.shiftedF32[i] ?? 0;
    const diff = shiftAnom - exactAnom;
    errShiftSq += diff * diff;
    exactAnomSq += exactAnom * exactAnom;
  }

  state.rawRelativeEnergyLoss =
    Math.abs(addedEnergyExact) > 1e-15
      ? Math.min(1.0, Math.abs(addedEnergyExact - addedEnergyRaw) / Math.abs(addedEnergyExact))
      : 0.0;
  state.shiftedRelativeError =
    exactAnomSq > 1e-24 ? Math.sqrt(errShiftSq / exactAnomSq) : 0.0;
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
      // Subtle sub-ULP initial atmospheric boundary-layer perturbation (~2.5e-6 K)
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
  const dy1 = ny - 0.38;
  const plume1 = Math.exp(-(dx1 * dx1) / 0.028 - (dy1 * dy1) / 0.045);

  let dx2 = Math.abs(nx - ((0.74 + drift * 0.65) % 1.0));
  if (dx2 > 0.5) {
    dx2 = 1.0 - dx2;
  }
  const dy2 = ny - 0.66;
  const plume2 = Math.exp(-(dx2 * dx2) / 0.032 - (dy2 * dy2) / 0.05);

  // Strictly positive in [0.30, 1.00] so every cell receives physical radiative heating each step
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

      const shape = radiativeShape(c, r, state.stencilStep);
      const forcing64 = amp64 * shape;
      const forcing32 = Math.fround(forcing64);

      // Grid A: Raw Float32Array around T0 (e.g. 288.15 K)
      const cRaw = state.rawF32[idx] ?? 0;
      const nRaw = state.rawF32[idxN] ?? cRaw;
      const sRaw = state.rawF32[idxS] ?? cRaw;
      const wRaw = state.rawF32[idxW] ?? cRaw;
      const eRaw = state.rawF32[idxE] ?? cRaw;
      const lapRaw = Math.fround(
        Math.fround(Math.fround(nRaw - cRaw) + Math.fround(sRaw - cRaw)) +
          Math.fround(Math.fround(wRaw - cRaw) + Math.fround(eRaw - cRaw)),
      );
      const dTRaw = Math.fround(Math.fround(alpha32 * lapRaw) + forcing32);
      const nextRaw = Math.fround(cRaw + dTRaw);
      state.rawNextF32[idx] = nextRaw;

      // Grid B: Shifted-origin Float32Array storing anomaly dT = T - T0 around 0.0 K
      const cSh = state.shiftedF32[idx] ?? 0;
      const nSh = state.shiftedF32[idxN] ?? cSh;
      const sSh = state.shiftedF32[idxS] ?? cSh;
      const wSh = state.shiftedF32[idxW] ?? cSh;
      const eSh = state.shiftedF32[idxE] ?? cSh;
      const lapSh = Math.fround(
        Math.fround(Math.fround(nSh - cSh) + Math.fround(sSh - cSh)) +
          Math.fround(Math.fround(wSh - cSh) + Math.fround(eSh - cSh)),
      );
      const dTSh = Math.fround(Math.fround(alpha32 * lapSh) + forcing32);
      state.shiftedNextF32[idx] = Math.fround(cSh + dTSh);

      // Grid C: Exact Float64Array ground truth
      const cEx = state.exactF64[idx] ?? baseTempK;
      const nEx = state.exactF64[idxN] ?? cEx;
      const sEx = state.exactF64[idxS] ?? cEx;
      const wEx = state.exactF64[idxW] ?? cEx;
      const eEx = state.exactF64[idxE] ?? cEx;
      const lapEx = nEx - cEx + (sEx - cEx) + (wEx - cEx) + (eEx - cEx);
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

function initializeClusterQueue(state: Float32FleetState): void {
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

  // Seed realistic initial cluster state: 4 GPUs busy on staggered jobs, 4 GPUs free,
  // with an 8-GPU barrier job followed by backfill-eligible 2-GPU and 1-GPU jobs.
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

  state.waitQueue.push(
    {
      id: state.nextJobId++,
      gpusRequired: 8,
      durationTicks: 12,
      submitTick: 0,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    },
    {
      id: state.nextJobId++,
      gpusRequired: 2,
      durationTicks: 6,
      submitTick: 0,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    },
    {
      id: state.nextJobId++,
      gpusRequired: 2,
      durationTicks: 7,
      submitTick: 0,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    },
    {
      id: state.nextJobId++,
      gpusRequired: 1,
      durationTicks: 5,
      submitTick: 0,
      startTick: null,
      endTick: null,
      assignedLanes: [],
      wasBackfilled: false,
    },
  );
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

function computePercentile95(values: readonly number[]): number {
  if (values.length === 0) {
    return 0.0;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor(0.95 * (sorted.length - 1)));
  return sorted[idx] ?? 0.0;
}

function stepClusterOnce(
  state: Float32FleetState,
  policy: SchedulerPolicy,
  arrivalRate: number,
): void {
  const now = state.clusterTick + 1;
  state.clusterTick = now;
  if (state.barrierFlashTicks > 0) {
    state.barrierFlashTicks -= 1;
  }

  // 1. Retire finished jobs at tick `now`
  for (let i = state.runningJobs.length - 1; i >= 0; i -= 1) {
    const job = state.runningJobs[i];
    if (job !== undefined && job.endTick !== null && job.endTick <= now) {
      state.runningJobs.splice(i, 1);
      state.completedJobsCount += 1;
    }
  }

  // 2. Deterministic job arrival stream (identical RNG draws regardless of scheduler policy)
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

  // 3. Dispatch head of queue in FIFO order while enough GPUs are free
  const freeLanes = getFreeLanes(state.runningJobs, state.scratchUsedLanes);
  while (state.waitQueue.length > 0) {
    const head = state.waitQueue[0];
    if (head === undefined || head.gpusRequired > freeLanes.length) {
      break;
    }
    state.waitQueue.shift();
    const assigned = freeLanes.splice(0, head.gpusRequired);
    head.startTick = now;
    head.endTick = now + head.durationTicks;
    head.assignedLanes = assigned;
    head.wasBackfilled = false;
    state.runningJobs.push(head);
    state.startedJobWaits.push(now - head.submitTick);
  }

  // 4. EASY-Backfill reservation & out-of-order packing without delaying the head-of-queue job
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
          const assigned = freeLanes.splice(0, cand.gpusRequired);
          cand.startTick = now;
          cand.endTick = now + cand.durationTicks;
          cand.assignedLanes = assigned;
          cand.wasBackfilled = true;
          state.runningJobs.push(cand);
          state.backfilledJobsCount += 1;
          state.startedJobWaits.push(now - cand.submitTick);
        }
      }
    }
  }

  // 5. Record GPU utilization, HOL idle slots, p95 wait, and 8-lane timeline snapshot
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

function drawAnomalyGrid(
  ctx: CanvasRenderingContext2D,
  mode: "raw" | "shifted" | "exact",
  state: Float32FleetState,
  px: number,
  py: number,
  pw: number,
  ph: number,
  maxAnom: number,
): void {
  const cellW = pw / STENCIL_COLS;
  const cellH = ph / STENCIL_ROWS;
  const baseK = state.cachedBaseTempK;
  const rawBase32 = Math.fround(baseK);
  const span = Math.max(1e-7, maxAnom * 1.15);

  for (let r = 0; r < STENCIL_ROWS; r += 1) {
    const y0 = Math.floor(py + r * cellH);
    const y1 = Math.ceil(py + (r + 1) * cellH);
    for (let c = 0; c < STENCIL_COLS; c += 1) {
      const idx = r * STENCIL_COLS + c;
      let anom: number;
      if (mode === "raw") {
        anom = (state.rawF32[idx] ?? rawBase32) - rawBase32;
      } else if (mode === "shifted") {
        anom = state.shiftedF32[idx] ?? 0;
      } else {
        anom = (state.exactF64[idx] ?? baseK) - baseK;
      }

      const norm = Math.max(0.0, Math.min(1.0, (anom + span * 0.08) / span));
      const cIdx = Math.min(255, Math.floor(norm * 255));
      ctx.fillStyle = THERMAL_ANOMALY_LUT[cIdx] ?? "rgb(10,22,46)";

      const x0 = Math.floor(px + c * cellW);
      const x1 = Math.ceil(px + (c + 1) * cellW);
      const w = Math.max(1, x1 - x0);
      const h = Math.max(1, y1 - y0);
      ctx.fillRect(x0, y0, w, h);

      if (mode === "raw" && (state.stagnantMask[idx] ?? 0) === 1 && (r + c) % 3 === 0) {
        ctx.fillStyle = "rgba(248, 114, 114, 0.34)";
        ctx.fillRect(x0, y0, Math.max(1, w - 1), Math.max(1, h - 1));
      }
    }
  }
}

function jobColor(gpusRequired: number, wasBackfilled: boolean): string {
  if (wasBackfilled) {
    return "#36d399";
  }
  if (gpusRequired >= 8) {
    return "#e879f9";
  }
  if (gpusRequired === 4) {
    return "#fbbd23";
  }
  if (gpusRequired === 2) {
    return "#4da3ff";
  }
  return "#60a5fa";
}

const FLOAT32_FLEET_WGSL = `
struct StencilParams {
  cols: u32,
  rows: u32,
  base_temp_k: f32,
  alpha: f32,
  forcing_amp: f32,
  step_idx: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> cfg: StencilParams;
@group(0) @binding(1) var<storage, read> raw_temp_curr: array<f32>;
@group(0) @binding(2) var<storage, read_write> raw_temp_next: array<f32>;
@group(0) @binding(3) var<storage, read> shifted_anom_curr: array<f32>;
@group(0) @binding(4) var<storage, read_write> shifted_anom_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> stagnant_flag: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn step_mixed_precision_stencil(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cfg.cols || gid.y >= cfg.rows) {
    return;
  }
  let c = gid.x;
  let r = gid.y;
  let cw = select(c - 1u, cfg.cols - 1u, c == 0u);
  let ce = select(c + 1u, 0u, c + 1u == cfg.cols);
  let rn = select(r - 1u, cfg.rows - 1u, r == 0u);
  let rs = select(r + 1u, 0u, r + 1u == cfg.rows);

  let idx = r * cfg.cols + c;
  let idx_n = rn * cfg.cols + c;
  let idx_s = rs * cfg.cols + c;
  let idx_w = r * cfg.cols + cw;
  let idx_e = r * cfg.cols + ce;

  let nx = (f32(c) + 0.5) / f32(cfg.cols);
  let ny = (f32(r) + 0.5) / f32(cfg.rows);
  let plume = exp(-((nx - 0.35) * (nx - 0.35)) / 0.03 - ((ny - 0.45) * (ny - 0.45)) / 0.05);
  let forcing = cfg.forcing_amp * (0.3 + 0.7 * plume);

  // Raw f32 around 288.15 K (ulp = 3.0518e-5 K: sub-half-ulp updates vanish)
  let t_c = raw_temp_curr[idx];
  let lap_raw = (raw_temp_curr[idx_n] - t_c) + (raw_temp_curr[idx_s] - t_c)
              + (raw_temp_curr[idx_w] - t_c) + (raw_temp_curr[idx_e] - t_c);
  let t_next = t_c + (cfg.alpha * lap_raw + forcing);
  raw_temp_next[idx] = t_next;
  stagnant_flag[idx] = select(0u, 1u, t_next == t_c);

  // Shifted-origin f32 anomaly dT = T - base_temp_k preserves full 24-bit mantissa near 0.0
  let dt_c = shifted_anom_curr[idx];
  let lap_sh = (shifted_anom_curr[idx_n] - dt_c) + (shifted_anom_curr[idx_s] - dt_c)
             + (shifted_anom_curr[idx_w] - dt_c) + (shifted_anom_curr[idx_e] - dt_c);
  shifted_anom_next[idx] = dt_c + (cfg.alpha * lap_sh + forcing);
}
`;

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "slider",
    key: "baseTempK",
    label: "Baseline Temperature (T0)",
    min: 250,
    max: 310,
    step: 0.05,
    unit: "K",
  },
  {
    kind: "slider",
    key: "forcingAmplitude",
    label: "Radiative Micro-Forcing (dT/step)",
    min: 1e-6,
    max: 8e-5,
    step: 1e-6,
    unit: "K",
  },
  {
    kind: "slider",
    key: "diffusionAlpha",
    label: "5-Point Diffusion Weight",
    min: 0.01,
    max: 0.2,
    step: 0.01,
  },
  {
    kind: "select",
    key: "schedulerPolicy",
    label: "8-GPU Cluster Scheduler Policy",
    options: [
      { value: "backfill", label: "EASY-Backfill (Reservation-Aware)" },
      { value: "fifo", label: "Strict FIFO (Head-of-Line Blocking)" },
    ],
  },
  {
    kind: "slider",
    key: "arrivalRate",
    label: "Multi-GPU Job Arrival Rate",
    min: 0.2,
    max: 0.9,
    step: 0.05,
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "inject-micro-forcing", label: "Set Stagnating 5e-6 K Forcing" },
  { id: "burst-8gpu-job", label: "Enqueue 8-GPU Barrier Job" },
  { id: "reset-comparison", label: "Reset Stencil & Queue" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "stagnation-288k",
    label: "288.15 K Float32 Stagnation (6e-6 K)",
    params: {
      baseTempK: 288.15,
      forcingAmplitude: 6e-6,
      diffusionAlpha: 0.08,
      schedulerPolicy: "backfill",
      arrivalRate: 0.55,
    },
  },
  {
    id: "above-half-ulp",
    label: "Above Half-ULP Forcing (4.5e-5 K)",
    params: {
      baseTempK: 288.15,
      forcingAmplitude: 4.5e-5,
      diffusionAlpha: 0.08,
      schedulerPolicy: "backfill",
      arrivalRate: 0.55,
    },
  },
  {
    id: "fifo-hol-drain",
    label: "Strict FIFO Head-of-Line Blocking",
    params: {
      baseTempK: 288.15,
      forcingAmplitude: 6e-6,
      diffusionAlpha: 0.08,
      schedulerPolicy: "fifo",
      arrivalRate: 0.65,
    },
  },
  {
    id: "easy-backfill-pack",
    label: "EASY-Backfill High-Load Packing",
    params: {
      baseTempK: 288.15,
      forcingAmplitude: 6e-6,
      diffusionAlpha: 0.08,
      schedulerPolicy: "backfill",
      arrivalRate: 0.65,
    },
  },
];

export const float32FleetDeck: SimulationDeck<Float32FleetState> = {
  id: "float32-fleet",
  shortLabel: "6. Float32 & GPU Fleet",
  title: "IEEE-754 Float32 Update Stagnation & 8-GPU Queue Backfill",
  domain: "Numerical Precision & Systems Scheduling",
  summary:
    "Runs a 2D radiative-diffusion stencil around 288.15 K in raw float32, shifted-origin float32 (T - T0), and float64 to show sub-half-ULP update loss, alongside an 8-GPU discrete-event scheduler comparing strict FIFO head-of-line blocking against EASY-Backfill.",
  quickGuide: {
    howToPlay:
      "Compare Panels A, B, and C under 5e-6 K heating increments, or drag across the top grids to add a warm pulse. In the bottom panel, click Enqueue 8-GPU Barrier Job and switch the scheduler policy between EASY-Backfill and Strict FIFO.",
    whatToWatch:
      "Near 288.15 K, adjacent float32 values sit 3.05e-5 K apart, so 5e-6 K updates round back to zero in Panel A (marked in red) while shifted float32 in Panel B tracks float64 closely. Below, green EASY-Backfill jobs fill idle GPUs without delaying the reserved 8-GPU barrier.",
  },
  unifiedRepos: [
    "mixed-precision-stencils",
    "float32-explorable",
    "gpu-fleet-scheduling",
    "when-tests-pass",
  ],
  invariantFormula:
    "ulp(288.15_f32) = 3.0518e-5 K (|dT| < 1.5259e-5 K => fl32(T + dT) == T) | EASY-Backfill: start(J) <= t_shadow || gpus(J) <= surplus(t_shadow)",
  wgslComputeSource: FLOAT32_FLEET_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,

  defaultParams(): DeckParams {
    return {
      baseTempK: 288.15,
      forcingAmplitude: 6e-6,
      diffusionAlpha: 0.08,
      schedulerPolicy: "backfill",
      arrivalRate: 0.55,
    };
  },

  createState(seed: number, params: DeckParams): Float32FleetState {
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
  },

  step(state: Float32FleetState, params: DeckParams, substeps = 1): void {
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
  },

  applyAction(state: Float32FleetState, actionId: string, params: DeckParams): void {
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
      const baseTempK = numParam(params, "baseTempK", 288.15);
      initializeStencilFields(state, baseTempK);
      initializeClusterQueue(state);
    }
  },

  handlePointer(
    state: Float32FleetState,
    normX: number,
    normY: number,
    isPressed: boolean,
    params: DeckParams,
  ): void {
    if (!isPressed) {
      return;
    }
    // Rendered top stencil sub-panels on 960 x 540 stage:
    // gx = 24 + p * 308, subW = 296 (p in 0..2); gridY = 74, gridH = 169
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
        const dx = c - cx;
        const dSq = dx * dx + dy * dy;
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
  },

  render(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
    state: Float32FleetState,
    params: DeckParams,
  ): void {
    const policy = parseSchedulerPolicy(strParam(params, "schedulerPolicy", "backfill"));
    const forcingAmp = numParam(params, "forcingAmplitude", 6e-6);

    ctx.fillStyle = "#06090f";
    ctx.fillRect(0, 0, width, height);

    const pad = 12;
    const topH = Math.floor((height - pad * 3) * 0.5);
    const botY = pad * 2 + topH;
    const botH = height - botY - pad;

    // --- TOP HALF: Three Parallel Stencil Precision Panels ---
    ctx.fillStyle = "#0d1420";
    ctx.fillRect(pad, pad, width - pad * 2, topH);
    ctx.strokeStyle = "#24344d";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad + 0.5, pad + 0.5, width - pad * 2 - 1, topH - 1);

    const halfUlp = state.ulpAtBaseK * 0.5;
    ctx.fillStyle = "#e7eef8";
    ctx.font = "600 13px Inter, Segoe UI, sans-serif";
    ctx.fillText(
      `Atmospheric 5-Point Radiative Stencil | T0 = ${state.cachedBaseTempK.toFixed(2)} K | 0.5*ulp(f32) = ${halfUlp.toExponential(2)} K | Forcing = ${forcingAmp.toExponential(2)} K/step`,
      pad + 12,
      pad + 20,
    );

    let maxAnom = Math.max(forcingAmp * 12.0, 2e-5);
    const totalCells = STENCIL_COLS * STENCIL_ROWS;
    for (let i = 0; i < totalCells; i += 1) {
      const a = Math.abs((state.exactF64[i] ?? state.cachedBaseTempK) - state.cachedBaseTempK);
      if (a > maxAnom) {
        maxAnom = a;
      }
    }

    const innerGap = 12;
    const subW = Math.floor((width - pad * 2 - 24 - innerGap * 2) / 3);
    const gridY = pad + 62;
    const gridH = Math.max(70, topH - 83);

    const panels: readonly {
      readonly mode: "raw" | "shifted" | "exact";
      readonly title: string;
      readonly badge: string;
      readonly color: string;
    }[] = [
      {
        mode: "raw",
        title: `A. Raw Float32 (${state.cachedBaseTempK.toFixed(2)} K + dT)`,
        badge: `Stagnant: ${(state.stagnantCellFraction * 100).toFixed(1)}% (${state.stagnantCellFraction > 0.5 ? "Frozen" : "Updating"})`,
        color: state.stagnantCellFraction > 0.5 ? "#f87272" : "#fbbd23",
      },
      {
        mode: "shifted",
        title: "B. Shifted Float32 (dT = T - T0)",
        badge: `RelErr vs f64: ${state.shiftedRelativeError.toExponential(1)}`,
        color: "#36d399",
      },
      {
        mode: "exact",
        title: "C. Exact Float64 Ground Truth",
        badge: `Peak dT: +${maxAnom.toExponential(2)} K`,
        color: "#8cc4ff",
      },
    ];

    for (let p = 0; p < panels.length; p += 1) {
      const spec = panels[p];
      if (spec === undefined) {
        continue;
      }
      const gx = pad + 12 + p * (subW + innerGap);
      ctx.font = "600 11px JetBrains Mono, Consolas, monospace";
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(spec.title, gx, pad + 36);

      ctx.fillStyle = "#080d15";
      ctx.fillRect(gx, pad + 41, subW, 17);
      ctx.strokeStyle = "#1f2e45";
      ctx.strokeRect(gx + 0.5, pad + 41.5, subW - 1, 16);

      ctx.font = "600 10.5px JetBrains Mono, Consolas, monospace";
      ctx.fillStyle = spec.color;
      ctx.fillText(spec.badge, gx + 7, pad + 53);

      drawAnomalyGrid(ctx, spec.mode, state, gx, gridY, subW, gridH, maxAnom);
      ctx.strokeStyle = "#2b3e5c";
      ctx.strokeRect(gx + 0.5, gridY + 0.5, subW - 1, gridH - 1);
    }

    ctx.fillStyle = "#93a6c2";
    ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
    ctx.fillText(
      `Step ${state.stencilStep} | Red stipple on Panel A marks cells where dT_exact > 0 but fl32(T + dT) == T (energy loss ${(state.rawRelativeEnergyLoss * 100).toFixed(1)}%)`,
      pad + 12,
      pad + topH - 7,
    );

    // --- BOTTOM HALF: 8-GPU Cluster Discrete-Event Scheduler ---
    ctx.fillStyle = "#0d1420";
    ctx.fillRect(pad, botY, width - pad * 2, botH);
    ctx.strokeStyle = "#24344d";
    ctx.strokeRect(pad + 0.5, botY + 0.5, width - pad * 2 - 1, botH - 1);

    const policyTitle =
      policy === "backfill"
        ? "EASY-Backfill (Shadow Reservation Packing)"
        : "Strict FIFO (Head-of-Line Barrier Blocking)";
    ctx.fillStyle = "#e7eef8";
    ctx.font = "600 13px Inter, Segoe UI, sans-serif";
    ctx.fillText(
      `8-GPU Cluster Discrete-Event Replay | Policy: ${policyTitle} | Tick ${state.clusterTick}`,
      pad + 12,
      botY + 20,
    );

    const laneLabelW = 52;
    const queuePanelW = 224;
    const ganttX = pad + 12 + laneLabelW;
    const ganttW = Math.max(120, width - pad * 2 - 24 - laneLabelW - queuePanelW - 14);
    const ganttY = botY + 32;
    const ganttH = Math.max(96, botH - 56);
    const laneH = ganttH / NUM_GPUS;

    ctx.fillStyle = "#070c14";
    ctx.fillRect(ganttX, ganttY, ganttW, ganttH);

    // Lane labels GPU 0 .. GPU 7
    ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
    for (let g = 0; g < NUM_GPUS; g += 1) {
      const ly = ganttY + g * laneH;
      ctx.fillStyle = "#93a6c2";
      ctx.fillText(`GPU ${g}`, pad + 14, ly + laneH * 0.68);
      ctx.strokeStyle = "#162235";
      ctx.beginPath();
      ctx.moveTo(ganttX, ly);
      ctx.lineTo(ganttX + ganttW, ly);
      ctx.stroke();
    }

    // Draw rolling timeline columns across the 8 GPU lanes
    const colW = ganttW / TIMELINE_COLS;
    const startColOffset = TIMELINE_COLS - state.timeline.length;
    for (let t = 0; t < state.timeline.length; t += 1) {
      const snap = state.timeline[t];
      if (snap === undefined) {
        continue;
      }
      const cx = ganttX + (startColOffset + t) * colW;
      for (let g = 0; g < NUM_GPUS; g += 1) {
        const cell = snap.lanes[g];
        if (cell === undefined) {
          continue;
        }
        const cy = ganttY + g * laneH + 1;
        const ch = Math.max(2, laneH - 2);
        if (cell.jobId > 0) {
          ctx.fillStyle = jobColor(cell.gpusRequired, cell.wasBackfilled);
          ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), ch);
          if (state.pinnedBarrierJobId !== null && cell.jobId === state.pinnedBarrierJobId) {
            ctx.fillStyle = "#fdf4ff";
            ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), 2);
          }
        } else if (cell.holBlocked) {
          ctx.fillStyle = "rgba(248, 114, 114, 0.20)";
          ctx.fillRect(cx, cy, Math.max(1.5, colW - 0.6), ch);
        }
      }
    }

    ctx.strokeStyle = "#2b3e5c";
    ctx.strokeRect(ganttX + 0.5, ganttY + 0.5, ganttW - 1, ganttH - 1);

    // Legend underneath Gantt
    ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
    ctx.fillStyle = "#60a5fa";
    ctx.fillText("1-2 GPU", ganttX, botY + botH - 7);
    ctx.fillStyle = "#fbbd23";
    ctx.fillText("4 GPU", ganttX + 70, botY + botH - 7);
    ctx.fillStyle = "#e879f9";
    ctx.fillText("8 GPU Barrier", ganttX + 124, botY + botH - 7);
    ctx.fillStyle = "#36d399";
    ctx.fillText("EASY-Backfilled", ganttX + 230, botY + botH - 7);
    ctx.fillStyle = "#f87272";
    ctx.fillText("HOL Blocked Idle Slot", ganttX + 352, botY + botH - 7);

    // Waiting Queue Inspector Card on the right
    const qx = ganttX + ganttW + 14;
    const pinnedWaitIdx =
      state.pinnedBarrierJobId !== null
        ? state.waitQueue.findIndex((j) => j.id === state.pinnedBarrierJobId)
        : -1;
    const pinnedRunning =
      state.pinnedBarrierJobId !== null
        ? state.runningJobs.find((j) => j.id === state.pinnedBarrierJobId)
        : undefined;

    ctx.fillStyle = "#09101b";
    ctx.fillRect(qx, ganttY, queuePanelW, ganttH);
    ctx.strokeStyle =
      state.barrierFlashTicks > 0 || pinnedWaitIdx >= 0 ? "#e879f9" : "#24344d";
    ctx.lineWidth = state.barrierFlashTicks > 0 ? 1.6 : 1;
    ctx.strokeRect(qx + 0.5, ganttY + 0.5, queuePanelW - 1, ganttH - 1);
    ctx.lineWidth = 1;

    ctx.fillStyle = "#c8d7ec";
    ctx.font = "600 11px JetBrains Mono, Consolas, monospace";
    ctx.fillText(`Waiting Queue (${state.waitQueue.length} jobs)`, qx + 10, ganttY + 17);

    const maxSlots = pinnedRunning !== undefined ? 5 : 6;
    const pinOffscreen = pinnedWaitIdx >= maxSlots;
    const headCount = Math.min(pinOffscreen ? maxSlots - 1 : maxSlots, state.waitQueue.length);

    for (let i = 0; i < headCount; i += 1) {
      const qj = state.waitQueue[i];
      if (qj === undefined) {
        continue;
      }
      const ry = ganttY + 25 + i * 23;
      const waitTicks = state.clusterTick - qj.submitTick;
      const isPinned = qj.id === state.pinnedBarrierJobId;
      ctx.fillStyle = isPinned
        ? "rgba(232, 121, 249, 0.28)"
        : i === 0 && qj.gpusRequired >= 4
          ? "rgba(232, 121, 249, 0.14)"
          : "#111b2b";
      ctx.fillRect(qx + 8, ry, queuePanelW - 16, 20);
      if (isPinned) {
        ctx.strokeStyle = "#e879f9";
        ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 19);
      }

      ctx.fillStyle = jobColor(qj.gpusRequired, false);
      ctx.fillRect(qx + 8, ry, 4, 20);

      ctx.fillStyle = isPinned ? "#fdf4ff" : "#e7eef8";
      ctx.font = "10.5px JetBrains Mono, Consolas, monospace";
      const suffix = isPinned ? " [NEW]" : ` w=${waitTicks}t`;
      ctx.fillText(
        `J#${qj.id} ${qj.gpusRequired}xGPU d=${qj.durationTicks}t${suffix}`,
        qx + 16,
        ry + 14,
      );
    }

    if (pinOffscreen) {
      const pinnedJob = state.waitQueue[pinnedWaitIdx];
      if (pinnedJob !== undefined) {
        const ry = ganttY + 25 + (maxSlots - 1) * 23;
        ctx.fillStyle = "rgba(232, 121, 249, 0.28)";
        ctx.fillRect(qx + 8, ry, queuePanelW - 16, 20);
        ctx.strokeStyle = "#e879f9";
        ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 19);
        ctx.fillStyle = "#e879f9";
        ctx.fillRect(qx + 8, ry, 4, 20);
        ctx.fillStyle = "#fdf4ff";
        ctx.font = "600 10px JetBrains Mono, Consolas, monospace";
        ctx.fillText(
          `Pinned (#${pinnedWaitIdx + 1}): J#${pinnedJob.id} 8xGPU`,
          qx + 16,
          ry + 14,
        );
      }
    }

    if (pinnedRunning !== undefined) {
      const ry = ganttY + ganttH - 24;
      ctx.fillStyle = "rgba(54, 211, 153, 0.18)";
      ctx.fillRect(qx + 8, ry, queuePanelW - 16, 19);
      ctx.strokeStyle = "#36d399";
      ctx.strokeRect(qx + 8.5, ry + 0.5, queuePanelW - 17, 18);
      ctx.fillStyle = "#6ee7b7";
      ctx.font = "600 10px JetBrains Mono, Consolas, monospace";
      ctx.fillText(`Running Barrier: J#${pinnedRunning.id} (8xGPU)`, qx + 14, ry + 13);
    }

    if (state.waitQueue.length === 0 && pinnedRunning === undefined) {
      ctx.fillStyle = "#36d399";
      ctx.font = "11px JetBrains Mono, Consolas, monospace";
      ctx.fillText("Queue drained (0 waiting)", qx + 12, ganttY + 46);
    }
  },

  getMetrics(state: Float32FleetState, params: DeckParams): readonly DeckMetric[] {
    const policy = parseSchedulerPolicy(strParam(params, "schedulerPolicy", "backfill"));

    const stagPct = state.stagnantCellFraction * 100.0;
    const stagStatus: MetricStatus =
      stagPct > 50.0 ? "alarm" : stagPct > 10.0 ? "warn" : "ok";

    const shiftStatus: MetricStatus =
      state.shiftedRelativeError < 1e-3 ? "ok" : "alarm";

    const utilPct = state.clusterUtilization * 100.0;
    const utilStatus: MetricStatus =
      utilPct >= 74.0 ? "ok" : utilPct >= 55.0 ? "warn" : "alarm";

    const waitStatus: MetricStatus =
      state.p95WaitTicks <= 16 ? "ok" : state.p95WaitTicks <= 30 ? "warn" : "alarm";

    return [
      {
        label: "Raw Float32 Stagnant Cells",
        value: `${stagPct.toFixed(1)}% (loss ${(state.rawRelativeEnergyLoss * 100).toFixed(0)}%)`,
        status: stagStatus,
      },
      {
        label: "Shifted Float32 Rel Error",
        value: `${state.shiftedRelativeError.toExponential(2)} vs f64`,
        status: shiftStatus,
      },
      {
        label: `8-GPU Util (${policy.toUpperCase()})`,
        value: `${utilPct.toFixed(1)}% (bf=${state.backfilledJobsCount})`,
        status: utilStatus,
      },
      {
        label: "Tail p95 Queue Wait",
        value: `${state.p95WaitTicks.toFixed(0)} ticks (q=${state.waitQueue.length})`,
        status: waitStatus,
      },
    ];
  },
};
