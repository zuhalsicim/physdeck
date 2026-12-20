import { describe, expect, it } from "vitest";
import type { DeckAction, DeckControl, DeckParams, DeckPreset } from "../src/core/types.ts";
import { float32FleetDeck, float32Ulp } from "../src/decks/float32Fleet.ts";
import {
  computeComplexEnergy,
  fft2dUnitaryInPlace,
  OPTICS_SIZE,
  waveTomographyDeck,
} from "../src/decks/waveTomography.ts";

interface DeckTextSurface {
  readonly shortLabel: string;
  readonly title: string;
  readonly domain: string;
  readonly summary: string;
  readonly quickGuide: { readonly howToPlay: string; readonly whatToWatch: string };
  readonly invariantFormula: string;
  readonly wgslComputeSource: string;
  readonly actions: readonly DeckAction[];
  readonly presets: readonly DeckPreset[];
  readonly controls: readonly DeckControl[];
}

describe("Deck 5: waveTomographyDeck (Sparse Radon Tomography & 2D FFT Wave Optics)", () => {
  it("reduces sparse-angle Radon reconstruction residual and relative L2 error over 25 iterations", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.04,
      regLambda: 0.04,
    };
    const state = waveTomographyDeck.createState(2026, params);
    const initialResidual = state.residualNorm;
    const initialRelError = state.relativeL2Error;

    waveTomographyDeck.step(state, params, 25);

    expect(state.tomoIteration).toBe(25);
    expect(state.residualNorm).toBeLessThan(initialResidual * 0.45);
    expect(state.relativeL2Error).toBeLessThan(initialRelError * 0.65);
    expect(state.residualNorm).toBeGreaterThanOrEqual(state.morozovFloor);

    const metrics = waveTomographyDeck.getMetrics(state, params);
    expect(metrics[0]?.status).toBe("ok");
  });

  it("triggers Morozov discrepancy alarm when regLambda = 0 overfits high detector noise (sigma = 0.12)", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "tomography",
      numAngles: 14,
      noiseSigma: 0.12,
      regLambda: 0.0,
    };
    const state = waveTomographyDeck.createState(4242, params);

    for (let i = 0; i < 45; i += 1) {
      waveTomographyDeck.step(state, params, 1);
    }

    expect(state.residualNorm).toBeLessThan(state.morozovFloor);
    const overfitMetrics = waveTomographyDeck.getMetrics(state, params);
    expect(overfitMetrics[0]?.status).toBe("alarm");
    expect(overfitMetrics[1]?.status).toBe("alarm");

    // Applying Morozov balanced regularization keeps residual above the Morozov noise floor
    waveTomographyDeck.applyAction?.(state, "morozov-sweetspot", params);
    waveTomographyDeck.step(state, params, 45);
    expect(state.residualNorm).toBeGreaterThanOrEqual(state.morozovFloor);
    const balancedMetrics = waveTomographyDeck.getMetrics(state, params);
    expect(balancedMetrics[0]?.status).toBe("ok");
  });

  it("preserves Parseval energy in unitary 2D Radix-2 FFT and improves focal correlation over 15 GS steps", () => {
    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "phase-optics",
      targetPattern: "ring-trap",
      phaseMix: 0.9,
    };
    const state = waveTomographyDeck.createState(777, params);
    const initialCorrelation = state.focalCorrelation;

    expect(Math.abs(state.focalEnergy - state.apertureEnergy)).toBeLessThan(1e-12);

    for (let step = 0; step < 15; step += 1) {
      waveTomographyDeck.step(state, params, 1);
      expect(Math.abs(state.focalEnergy - state.apertureEnergy)).toBeLessThan(1e-12);
    }

    expect(state.opticsIteration).toBe(15);
    expect(state.focalCorrelation).toBeGreaterThan(initialCorrelation + 0.35);
    expect(state.focalCorrelation).toBeGreaterThan(0.75);
  });

  it("inverts 2D Cooley-Tukey FFT accurately and responds to interactive pointer phase perturbations", () => {
    const n = OPTICS_SIZE * OPTICS_SIZE;
    const origRe = new Float64Array(n);
    const origIm = new Float64Array(n);
    const workRe = new Float64Array(n);
    const workIm = new Float64Array(n);

    for (let i = 0; i < n; i += 1) {
      const r = Math.sin(i * 0.13) * Math.cos(i * 0.07);
      const im = Math.cos(i * 0.11) * 0.5;
      origRe[i] = r;
      origIm[i] = im;
      workRe[i] = r;
      workIm[i] = im;
    }

    const energyBefore = computeComplexEnergy(workRe, workIm);
    fft2dUnitaryInPlace(workRe, workIm, OPTICS_SIZE, false);
    const energyFreq = computeComplexEnergy(workRe, workIm);
    expect(energyFreq).toBeCloseTo(energyBefore, 10);

    fft2dUnitaryInPlace(workRe, workIm, OPTICS_SIZE, true);
    let maxDiff = 0.0;
    for (let i = 0; i < n; i += 1) {
      const dr = Math.abs((workRe[i] ?? 0) - (origRe[i] ?? 0));
      const di = Math.abs((workIm[i] ?? 0) - (origIm[i] ?? 0));
      maxDiff = Math.max(maxDiff, dr, di);
    }
    expect(maxDiff).toBeLessThan(1e-12);

    const params: DeckParams = {
      ...waveTomographyDeck.defaultParams(),
      labMode: "phase-optics",
      targetPattern: "twin-foci",
    };
    const state = waveTomographyDeck.createState(99, params);
    waveTomographyDeck.step(state, params, 10);
    const corrBeforePointer = state.focalCorrelation;
    waveTomographyDeck.handlePointer?.(state, 0.18, 0.5, true, params);
    expect(state.focalCorrelation).not.toBe(corrBeforePointer);
    expect(Math.abs(state.focalEnergy - state.apertureEnergy)).toBeLessThan(1e-12);

    // Bottom edge of Panel 1 square (y = 334 / 540) reaches bottom rows of 64x64 phaseMask,
    // whereas clicking below the square inside the legend (y = 440 / 540) does not mutate phaseMask
    const snapshotBeforeBottom = new Float64Array(state.phaseMask);
    waveTomographyDeck.handlePointer?.(state, 164 / 960, 334 / 540, true, params);
    let bottomRowsChanged = 0;
    for (let r = 58; r < OPTICS_SIZE; r += 1) {
      for (let c = 0; c < OPTICS_SIZE; c += 1) {
        if (state.phaseMask[r * OPTICS_SIZE + c] !== snapshotBeforeBottom[r * OPTICS_SIZE + c]) {
          bottomRowsChanged += 1;
        }
      }
    }
    expect(bottomRowsChanged).toBeGreaterThan(5);

    const snapshotBeforeLegend = new Float64Array(state.phaseMask);
    waveTomographyDeck.handlePointer?.(state, 164 / 960, 440 / 540, true, params);
    expect(state.phaseMask).toEqual(snapshotBeforeLegend);
  });
});

describe("Deck 6: float32FleetDeck (IEEE-754 Float32 Stagnation & 8-GPU Scheduler)", () => {
  it("exhibits >90% raw Float32Array stagnation at 288.15 K and 5e-6 K forcing while shifted Float32 tracks Float64 within <1e-3", () => {
    expect(float32Ulp(288.15)).toBeCloseTo(1.0 / 32768.0, 10);

    const params: DeckParams = {
      ...float32FleetDeck.defaultParams(),
      baseTempK: 288.15,
      forcingAmplitude: 5e-6,
      diffusionAlpha: 0.08,
    };
    const state = float32FleetDeck.createState(2026, params);
    float32FleetDeck.step(state, params, 40);

    expect(state.stagnantCellFraction).toBeGreaterThan(0.9);
    expect(state.rawRelativeEnergyLoss).toBeGreaterThan(0.9);
    expect(state.shiftedRelativeError).toBeLessThan(1e-3);

    const metrics = float32FleetDeck.getMetrics(state, params);
    expect(metrics[0]?.status).toBe("alarm");
    expect(metrics[1]?.status).toBe("ok");
  });

  it("wakes raw Float32Array updates when forcing exceeds half-ULP and restores stagnation via inject-micro-forcing action", () => {
    const params: DeckParams = {
      ...float32FleetDeck.defaultParams(),
      baseTempK: 288.15,
      forcingAmplitude: 5e-5,
      diffusionAlpha: 0.08,
    };
    const state = float32FleetDeck.createState(31415, params);
    float32FleetDeck.step(state, params, 15);
    expect(state.stagnantCellFraction).toBeLessThan(0.25);

    float32FleetDeck.applyAction?.(state, "inject-micro-forcing", params);
    float32FleetDeck.step(state, params, 15);
    expect(params.forcingAmplitude).toBe(5e-6);
    expect(state.stagnantCellFraction).toBeGreaterThan(0.9);
  });

  it("achieves higher or equal 8-GPU cluster utilization under EASY-Backfill than FIFO on identical job seeds with 8-GPU barriers", () => {
    const seeds = [42, 1337, 2026];
    let strictlyHigherCount = 0;

    for (const seed of seeds) {
      const fifoParams: DeckParams = {
        ...float32FleetDeck.defaultParams(),
        schedulerPolicy: "fifo",
        arrivalRate: 0.65,
      };
      const backfillParams: DeckParams = {
        ...float32FleetDeck.defaultParams(),
        schedulerPolicy: "backfill",
        arrivalRate: 0.65,
      };

      const fifoState = float32FleetDeck.createState(seed, fifoParams);
      const backfillState = float32FleetDeck.createState(seed, backfillParams);

      float32FleetDeck.step(fifoState, fifoParams, 12);
      float32FleetDeck.step(backfillState, backfillParams, 12);

      float32FleetDeck.applyAction?.(fifoState, "burst-8gpu-job", fifoParams);
      float32FleetDeck.applyAction?.(backfillState, "burst-8gpu-job", backfillParams);
      expect(fifoState.pinnedBarrierJobId).not.toBeNull();
      expect(fifoState.barrierFlashTicks).toBeGreaterThan(0);

      float32FleetDeck.step(fifoState, fifoParams, 48);
      float32FleetDeck.step(backfillState, backfillParams, 48);

      expect(backfillState.clusterUtilization).toBeGreaterThanOrEqual(fifoState.clusterUtilization);
      expect(backfillState.backfilledJobsCount).toBeGreaterThan(0);
      if (backfillState.clusterUtilization > fifoState.clusterUtilization) {
        strictlyHigherCount += 1;
      }
    }

    expect(strictlyHigherCount).toBeGreaterThan(0);
  });

  it("never exceeds 8 busy GPUs and never delays head-of-queue job past its shadow reservation under EASY-Backfill", () => {
    const params: DeckParams = {
      ...float32FleetDeck.defaultParams(),
      schedulerPolicy: "backfill",
      arrivalRate: 0.85,
    };
    const state = float32FleetDeck.createState(20261220, params);

    const shadowReservationByJobId = new Map<number, number>();

    const computeShadowTick = (): void => {
      const head = state.waitQueue[0];
      if (!head || shadowReservationByJobId.has(head.id)) {
        return;
      }
      let freeNow = 8;
      for (const rj of state.runningJobs) {
        freeNow -= rj.gpusRequired;
      }
      if (freeNow >= head.gpusRequired) {
        shadowReservationByJobId.set(head.id, state.clusterTick);
        return;
      }
      const sorted = [...state.runningJobs].sort(
        (a, b) => (a.endTick ?? state.clusterTick) - (b.endTick ?? state.clusterTick),
      );
      let proj = freeNow;
      let shadow = state.clusterTick;
      for (const rj of sorted) {
        proj += rj.gpusRequired;
        shadow = rj.endTick ?? state.clusterTick;
        if (proj >= head.gpusRequired) {
          break;
        }
      }
      shadowReservationByJobId.set(head.id, shadow);
    };

    computeShadowTick();

    for (let tick = 0; tick < 180; tick += 1) {
      if (tick % 35 === 10) {
        float32FleetDeck.applyAction?.(state, "burst-8gpu-job", params);
      }
      float32FleetDeck.step(state, params, 1);

      // Verify capacity <= 8 and disjoint lane assignments in [0, 7]
      const laneSet = new Set<number>();
      let busyGpus = 0;
      for (const rj of state.runningJobs) {
        busyGpus += rj.gpusRequired;
        expect(rj.assignedLanes.length).toBe(rj.gpusRequired);
        for (const lane of rj.assignedLanes) {
          expect(lane).toBeGreaterThanOrEqual(0);
          expect(lane).toBeLessThan(8);
          expect(laneSet.has(lane)).toBe(false);
          laneSet.add(lane);
        }
        const reservedShadow = shadowReservationByJobId.get(rj.id);
        if (reservedShadow !== undefined && rj.startTick !== null) {
          expect(rj.startTick).toBeLessThanOrEqual(reservedShadow);
        }
      }
      expect(busyGpus).toBeLessThanOrEqual(8);

      computeShadowTick();
    }

    expect(state.backfilledJobsCount).toBeGreaterThan(5);
    expect(shadowReservationByJobId.size).toBeGreaterThan(5);
  });

  it("validates presets, WGSL compute kernels, and punctuation hygiene across both decks", () => {
    const emDash = String.fromCharCode(0x2014);
    const bang = String.fromCharCode(0x21);

    const waveParams = waveTomographyDeck.defaultParams();
    const waveState = waveTomographyDeck.createState(101, waveParams);
    waveTomographyDeck.step(waveState, waveParams, 3);
    expect(waveTomographyDeck.getMetrics(waveState, waveParams).length).toBe(4);

    const fleetParams = float32FleetDeck.defaultParams();
    const fleetState = float32FleetDeck.createState(101, fleetParams);
    float32FleetDeck.step(fleetState, fleetParams, 3);
    expect(float32FleetDeck.getMetrics(fleetState, fleetParams).length).toBe(4);

    const surfaces: readonly DeckTextSurface[] = [waveTomographyDeck, float32FleetDeck];
    for (const deck of surfaces) {
      const textsToCheck: string[] = [
        deck.shortLabel,
        deck.title,
        deck.domain,
        deck.summary,
        deck.quickGuide.howToPlay,
        deck.quickGuide.whatToWatch,
        deck.invariantFormula,
        deck.wgslComputeSource,
        ...deck.actions.map((a) => a.label),
        ...deck.presets.map((p) => p.label),
        ...deck.controls.map((c) => c.label),
      ];

      for (const text of textsToCheck) {
        expect(text.includes(emDash)).toBe(false);
        expect(text.includes(bang)).toBe(false);
      }
      expect(deck.wgslComputeSource).toContain("@compute");
    }

    // Render both decks cleanly on a 960x540 Canvas2D stub, including pinned offscreen 8-GPU barrier
    const noop = (): void => {
      // Headless Canvas2D render stub
    };
    const stubCtx = {
      fillStyle: "#000",
      strokeStyle: "#fff",
      lineWidth: 1,
      font: "11px monospace",
      fillRect: noop,
      strokeRect: noop,
      beginPath: noop,
      moveTo: noop,
      lineTo: noop,
      stroke: noop,
      setLineDash: noop,
      fillText: noop,
      measureText: (t: string): TextMetrics => ({ width: t.length * 6 }) as TextMetrics,
    } as unknown as CanvasRenderingContext2D;

    waveTomographyDeck.render(stubCtx, 960, 540, waveState, waveParams);
    waveTomographyDeck.render(stubCtx, 960, 540, waveState, {
      ...waveParams,
      labMode: "phase-optics",
    });

    for (let b = 0; b < 4; b += 1) {
      float32FleetDeck.applyAction?.(fleetState, "burst-8gpu-job", fleetParams);
    }
    float32FleetDeck.render(stubCtx, 960, 540, fleetState, fleetParams);
  });
});
