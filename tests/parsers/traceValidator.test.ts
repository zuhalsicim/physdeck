// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  buildPhysDeckExportSnapshot,
  getBuiltinTrace,
  parseTraceInput,
  type PhysDeckTraceV1,
} from "../../src/parsers/index.ts";

describe("src/parsers/traceValidator & tracePresets (physdeck.trace.v1 schema & snapshots)", () => {
  it("parses cross-suite physdeck.trace.v1 JSON across all verdicts, supports snake_case fields, and rejects malformed inputs safely", () => {
    const verdicts = ["PASS", "HOLD", "INSUFFICIENT_POWER", "FAIL"] as const;
    for (const verdict of verdicts) {
      const sample: PhysDeckTraceV1 = {
        schema: "physdeck.trace.v1",
        source: "invaria",
        version: "1.2.0",
        title: `Thermal Conservation Gate (${verdict})`,
        gateName: "physics.thermal_conservation",
        verdict,
        summary: "Audited 1D steady-state finite-volume heat balance.",
        targetDeck: "trace-inspector",
        frames: [
          {
            step: 0,
            label: "Interior profile",
            values: [300.0, 314.2, 319.8, 300.0],
            reference: [300.0, 312.5, 312.5, 300.0],
            defect: 0.042,
          },
        ],
        metrics: [{ label: "Boundary Flux Drift", value: "4.2%", status: "warn" }],
      };

      const parsed = parseTraceInput(JSON.stringify(sample));
      expect(parsed.ok).toBe(true);
      if (parsed.ok) {
        expect(parsed.detectedKind).toBe("physdeck-trace-v1");
        expect(parsed.trace.verdict).toBe(verdict);
        expect(parsed.trace.gateName).toBe("physics.thermal_conservation");
        expect(parsed.trace.frames.length).toBe(1);
      }
    }

    const snakeRes = parseTraceInput(
      JSON.stringify({
        schema: "physdeck.trace.v1",
        source: "invaria",
        version: "1.2.0",
        title: "Float32 Stagnation",
        gate_name: "precision.float32_stagnation",
        target_deck: "float32-fleet",
        verdict: "FAIL",
        summary: "Sub-half-ULP updates lost on 288.15 K baseline.",
        frames: [{ step: 1, label: "Stencil", values: [288.15, 288.15] }],
      }),
    );
    expect(snakeRes.ok).toBe(true);
    if (snakeRes.ok) {
      expect(snakeRes.trace.gateName).toBe("precision.float32_stagnation");
      expect(snakeRes.trace.targetDeck).toBe("float32-fleet");
    }

    expect(parseTraceInput("").ok).toBe(false);
    expect(parseTraceInput("   ").ok).toBe(false);
    expect(parseTraceInput("{{{broken json").ok).toBe(false);
    expect(parseTraceInput("[1, 2, 3]").ok).toBe(false);
    expect(parseTraceInput('{"schema":"physdeck.trace.v99"}').ok).toBe(false);
    expect(
      parseTraceInput('{"schema":"physdeck.trace.v1","gateName":"","verdict":"PASS","frames":[]}')
        .ok,
    ).toBe(false);
    expect(
      parseTraceInput(
        '{"schema":"physdeck.trace.v1","gateName":"g","verdict":"BOGUS","frames":[]}',
      ).ok,
    ).toBe(false);
    expect(
      parseTraceInput(
        '{"schema":"physdeck.trace.v1","gateName":"g","verdict":"PASS","frames":[{}]}',
      ).ok,
    ).toBe(false);
    expect(parseTraceInput('{"unrelated": 123}').ok).toBe(false);
  });

  it("loads all 4 built-in flagship trace presets and round-trips buildPhysDeckExportSnapshot at version 1.2.0", () => {
    for (const key of [
      "pasteur-kink",
      "zeroth-wedge",
      "beamng-hub",
      "traverse-aliasing",
    ] as const) {
      const preset = getBuiltinTrace(key);
      expect(preset).not.toBeNull();
      expect(preset?.ok).toBe(true);
      expect((preset?.trace.frames.length ?? 0) > 0).toBe(true);
    }
    expect(getBuiltinTrace("coupled-live")).toBeNull();

    const snap = buildPhysDeckExportSnapshot({
      deckId: "wind-tunnel",
      title: "Wind Tunnel",
      seed: 42,
      stepCount: 15,
      params: { inflowSpeed: 0.09 },
      metrics: [{ label: "Cd", value: "1.24", status: "ok" }],
    });
    expect(snap.version).toBe("1.2.0");
    expect(snap.schema).toBe("physdeck.trace.v1");

    const reimported = parseTraceInput(JSON.stringify(snap));
    expect(reimported.ok).toBe(true);
    if (reimported.ok) {
      expect(reimported.trace.verdict).toBe("PASS");
      expect(reimported.trace.version).toBe("1.2.0");
    }
  });

  it("labels the zeroth-wedge preset with the maxima of the frames it draws", () => {
    const trace = getBuiltinTrace("zeroth-wedge")?.trace;
    const frames = trace?.frames ?? [];
    const metricValue = (label: string): string =>
      trace?.metrics?.find((metric) => metric.label === label)?.value ?? "";

    const empirical = /^(\+\d+\.\d{3}) > 0$/u.exec(metricValue("Empirical Wedge Max dV/dt"));
    const maxValue = Math.max(...frames.flatMap((frame) => frame.values));
    expect(Number(empirical?.[1])).toBeCloseTo(maxValue, 3);

    const certified = /^(-\d+\.\d{3}) < 0$/u.exec(metricValue("Lean 4 SOS Max dV/dt"));
    const maxReference = Math.max(...frames.flatMap((frame) => frame.reference ?? []));
    expect(Number(certified?.[1])).toBeCloseTo(maxReference, 3);
  });
});
