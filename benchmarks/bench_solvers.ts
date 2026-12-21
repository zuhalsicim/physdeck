// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { ALL_DECKS } from "../src/index.ts";

interface SolverBenchmarkRow {
  readonly deckId: string;
  readonly steps: number;
  readonly elapsedMs: number;
  readonly stepsPerSec: number;
}

const STEP_BUDGET_BY_DECK: Readonly<Record<string, number>> = {
  "wind-tunnel": 40,
  "automata-gas": 160,
  "jbeam-ffb": 120,
  "vram-suballoc": 160,
  "wave-tomography": 45,
  "float32-fleet": 140,
  "trace-inspector": 120,
};

const rows: SolverBenchmarkRow[] = [];

for (const deck of ALL_DECKS) {
  const params = deck.defaultParams();
  const state = deck.createState(2026, params);

  // Deterministic 4-step warmup
  deck.step(state, params, 4);

  const steps = STEP_BUDGET_BY_DECK[deck.id] ?? 60;
  const t0 = performance.now();
  deck.step(state, params, steps);
  const elapsedMs = Math.max(0.001, performance.now() - t0);
  const stepsPerSec = (steps / elapsedMs) * 1000;

  const metrics = deck.getMetrics(state, params);
  if (
    !Number.isFinite(stepsPerSec) ||
    stepsPerSec <= 0 ||
    metrics.length === 0 ||
    metrics.some((m) => m.value.includes("NaN"))
  ) {
    throw new Error(`Invalid benchmark telemetry on solver "${deck.id}".`);
  }

  rows.push({
    deckId: deck.id,
    steps,
    elapsedMs,
    stepsPerSec,
  });
}

console.log("PhysDeck v1.2.0 Deterministic CPU Solver Throughput");
console.log("------------------------------------------------------------------");
for (const row of rows) {
  console.log(
    `${row.deckId.padEnd(18)} | ${String(row.steps).padStart(4)} steps | ${row.elapsedMs.toFixed(2).padStart(7)} ms | ${row.stepsPerSec.toFixed(1).padStart(9)} steps/s`,
  );
}
