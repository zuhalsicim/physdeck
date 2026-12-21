// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { float32FleetDeck, float32Ulp } from "../../src/decks/float32Fleet.ts";
import type { DeckParams } from "../../src/types.ts";
import { createMockCanvasContext } from "../helpers/mockCanvas.ts";

describe("src/solvers/float32FleetSolver (IEEE-754 Float32 Stagnation & 8-GPU Scheduler)", () => {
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

  it("achieves higher or equal 8-GPU utilization under EASY-Backfill than FIFO and respects shadow reservations", () => {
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

      float32FleetDeck.step(fifoState, fifoParams, 48);
      float32FleetDeck.step(backfillState, backfillParams, 48);

      expect(backfillState.clusterUtilization).toBeGreaterThanOrEqual(fifoState.clusterUtilization);
      expect(backfillState.backfilledJobsCount).toBeGreaterThan(0);
      if (backfillState.clusterUtilization > fifoState.clusterUtilization) {
        strictlyHigherCount += 1;
      }
    }
    expect(strictlyHigherCount).toBeGreaterThan(0);

    const stressParams: DeckParams = {
      ...float32FleetDeck.defaultParams(),
      schedulerPolicy: "backfill",
      arrivalRate: 0.85,
    };
    const stressState = float32FleetDeck.createState(20261220, stressParams);
    for (let tick = 0; tick < 120; tick += 1) {
      if (tick % 35 === 10) {
        float32FleetDeck.applyAction?.(stressState, "burst-8gpu-job", stressParams);
      }
      float32FleetDeck.step(stressState, stressParams, 1);
      let busyGpus = 0;
      const laneSet = new Set<number>();
      for (const rj of stressState.runningJobs) {
        busyGpus += rj.gpusRequired;
        for (const lane of rj.assignedLanes) {
          expect(laneSet.has(lane)).toBe(false);
          laneSet.add(lane);
        }
      }
      expect(busyGpus).toBeLessThanOrEqual(8);
    }

    const ctx = createMockCanvasContext();
    float32FleetDeck.render(ctx, 960, 540, stressState, stressParams);
  });
});
