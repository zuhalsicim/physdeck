// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { DeckId, DeckMetric, DeckParams, MetricStatus } from "../types.ts";
import { collectJbeamParts, parseJbeamVehicleTrace } from "./jbeamParser.ts";
import { isFiniteNum, isRecord, isUnknownArray, parseJsonOrSjson } from "./sjsonTokenizer.ts";
import {
  MAX_TRACE_RAW_CHARS,
  type PhysDeckTraceFrame,
  type PhysDeckTraceV1,
  type TraceParseResult,
  type TraceVerdict,
} from "./traceTypes.ts";
import { parseGpuSuballocatorTrace } from "./vramTraceParser.ts";

function parseVerdict(raw: unknown): TraceVerdict | null {
  if (raw === "PASS" || raw === "HOLD" || raw === "INSUFFICIENT_POWER" || raw === "FAIL") {
    return raw;
  }
  return null;
}

function parseMetricStatus(raw: unknown): MetricStatus {
  if (raw === "alarm" || raw === "warn" || raw === "ok") {
    return raw;
  }
  return "ok";
}

function parseNumericArray(raw: unknown): number[] | null {
  if (!isUnknownArray(raw)) {
    return null;
  }
  const nums: number[] = [];
  for (const item of raw) {
    if (!isFiniteNum(item)) {
      return null;
    }
    nums.push(item);
  }
  return nums;
}

export function parsePhysDeckTraceV1Object(obj: Record<string, unknown>): TraceParseResult {
  const source =
    typeof obj.source === "string" && obj.source.trim().length > 0
      ? obj.source.trim()
      : "external";
  const version =
    typeof obj.version === "string" && obj.version.trim().length > 0
      ? obj.version.trim()
      : "1.2.0";
  const rawGate =
    typeof obj.gateName === "string"
      ? obj.gateName
      : typeof obj.gate_name === "string"
        ? obj.gate_name
        : "";
  const gateName = rawGate.trim();
  if (gateName.length === 0) {
    return { ok: false, error: "physdeck.trace.v1 requires a non-empty gateName" };
  }

  const verdict = parseVerdict(obj.verdict);
  if (verdict === null) {
    return {
      ok: false,
      error: "physdeck.trace.v1 verdict must be PASS, HOLD, INSUFFICIENT_POWER, or FAIL",
    };
  }

  const title =
    typeof obj.title === "string" && obj.title.trim().length > 0 ? obj.title.trim() : gateName;
  const summary =
    typeof obj.summary === "string" && obj.summary.trim().length > 0
      ? obj.summary.trim()
      : `${gateName} reported ${verdict}`;

  const rawTargetDeck =
    typeof obj.targetDeck === "string"
      ? obj.targetDeck.trim()
      : typeof obj.target_deck === "string"
        ? obj.target_deck.trim()
        : "";

  if (!isUnknownArray(obj.frames) || obj.frames.length === 0) {
    return { ok: false, error: "physdeck.trace.v1 requires a non-empty frames array" };
  }

  const frames: PhysDeckTraceFrame[] = [];
  for (let i = 0; i < obj.frames.length; i += 1) {
    const rawFrame = obj.frames[i];
    if (!isRecord(rawFrame)) {
      return { ok: false, error: `Frame ${i} must be an object` };
    }
    const step = isFiniteNum(rawFrame.step) ? Math.floor(rawFrame.step) : i;
    const label =
      typeof rawFrame.label === "string" && rawFrame.label.trim().length > 0
        ? rawFrame.label.trim()
        : `Step ${step}`;
    const values = parseNumericArray(rawFrame.values);
    if (values === null || values.length === 0) {
      return { ok: false, error: `Frame ${i} requires a non-empty finite values array` };
    }

    let reference: readonly number[] | undefined;
    if (rawFrame.reference !== undefined && rawFrame.reference !== null) {
      const parsedRef = parseNumericArray(rawFrame.reference);
      if (parsedRef === null) {
        return { ok: false, error: `Frame ${i} reference must contain finite numbers` };
      }
      reference = parsedRef;
    }

    let defect: number | undefined;
    if (rawFrame.defect !== undefined && rawFrame.defect !== null) {
      if (!isFiniteNum(rawFrame.defect)) {
        return { ok: false, error: `Frame ${i} defect must be a finite number` };
      }
      defect = rawFrame.defect;
    }

    frames.push({
      step,
      label,
      values,
      ...(reference !== undefined ? { reference } : {}),
      ...(defect !== undefined ? { defect } : {}),
    });
  }

  let metrics: readonly DeckMetric[] | undefined;
  if (isUnknownArray(obj.metrics)) {
    const parsedMetrics: DeckMetric[] = [];
    for (const rawM of obj.metrics) {
      if (
        isRecord(rawM) &&
        typeof rawM.label === "string" &&
        (typeof rawM.value === "string" || isFiniteNum(rawM.value))
      ) {
        parsedMetrics.push({
          label: rawM.label,
          value: String(rawM.value),
          status: parseMetricStatus(rawM.status),
        });
      }
    }
    if (parsedMetrics.length > 0) {
      metrics = parsedMetrics;
    }
  }

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source,
    version,
    title,
    gateName,
    verdict,
    summary,
    ...(rawTargetDeck.length > 0 ? { targetDeck: rawTargetDeck } : {}),
    frames,
    ...(metrics !== undefined ? { metrics } : {}),
  };

  return {
    ok: true,
    detectedKind: "physdeck-trace-v1",
    trace,
    compactJson: JSON.stringify(trace),
  };
}

/**
 * Auto-detects and parses:
 * 1. `physdeck.trace.v1` JSON envelopes (`invaria`, `vericore`, PhysDeck `Export JSON`)
 * 2. Raw BeamNG `.jbeam` JSON or SJSON-subset vehicle node-beam dictionaries
 * 3. Raw GPU sub-allocator operation traces (`capacity`, `granularity`, `ops`)
 *
 * Never throws uncaught exceptions on malformed input.
 */
export function parseTraceInput(rawText: string): TraceParseResult {
  if (typeof rawText !== "string" || rawText.trim().length === 0) {
    return { ok: false, error: "Trace file is empty" };
  }
  if (rawText.length > MAX_TRACE_RAW_CHARS) {
    return { ok: false, error: "Trace file exceeds 4 MB browser limit" };
  }

  let parsed: unknown;
  try {
    parsed = parseJsonOrSjson(rawText);
  } catch {
    return { ok: false, error: "Invalid JSON or JBeam syntax" };
  }

  if (!isRecord(parsed)) {
    return { ok: false, error: "Top-level trace payload must be a JSON object" };
  }

  if (parsed.schema !== undefined) {
    if (parsed.schema === "physdeck.trace.v1") {
      return parsePhysDeckTraceV1Object(parsed);
    }
    return { ok: false, error: "Unsupported trace schema version" };
  }

  if (Array.isArray(parsed.ops)) {
    return parseGpuSuballocatorTrace(parsed);
  }

  if (collectJbeamParts(parsed) !== null) {
    return parseJbeamVehicleTrace(parsed);
  }

  return {
    ok: false,
    error: "Expected physdeck.trace.v1, JBeam nodes/beams, or GPU allocator ops",
  };
}

function extractLeadingNumericFromMetric(valueText: string, indexFallback: number): number {
  const match = /-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/iu.exec(valueText);
  if (match !== null) {
    const parsed = Number(match[0]);
    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }
  return indexFallback;
}

/**
 * Builds a `physdeck.trace.v1`-compatible snapshot envelope for `"Export JSON"`
 * that preserves all PhysDeck telemetry fields and re-imports cleanly.
 */
export function buildPhysDeckExportSnapshot(args: {
  readonly deckId: DeckId;
  readonly title: string;
  readonly seed: number;
  readonly stepCount: number;
  readonly params: DeckParams;
  readonly metrics: readonly DeckMetric[];
  readonly activeTrace?: PhysDeckTraceV1;
}): Record<string, unknown> {
  const hasAlarm = args.metrics.some((m) => m.status === "alarm");
  const hasWarn = args.metrics.some((m) => m.status === "warn");
  const derivedVerdict: TraceVerdict = hasAlarm ? "FAIL" : hasWarn ? "HOLD" : "PASS";

  const trace = args.activeTrace;
  const values = args.metrics.map((m, i) => extractLeadingNumericFromMetric(m.value, i));
  const safeValues = values.length > 0 ? values : [0];
  const reference = safeValues.map((v, i) =>
    args.metrics[i]?.status === "ok" ? v : Number((v * 0.75).toFixed(4)),
  );
  const alarmCount = args.metrics.filter((m) => m.status === "alarm").length;

  const frames: readonly PhysDeckTraceFrame[] =
    trace !== undefined && trace.frames.length > 0
      ? trace.frames
      : [
          {
            step: args.stepCount,
            label: `Step ${args.stepCount}`,
            values: safeValues,
            reference,
            defect: alarmCount,
          },
        ];

  return {
    schema: "physdeck.trace.v1",
    source: trace?.source ?? "physdeck",
    name: "PhysDeck",
    version: "1.2.0",
    deckId: args.deckId,
    targetDeck: trace?.targetDeck ?? args.deckId,
    title: trace?.title ?? args.title,
    gateName: trace?.gateName ?? `physdeck.${args.deckId}`,
    verdict: trace?.verdict ?? derivedVerdict,
    summary:
      trace?.summary ??
      `${args.title} telemetry snapshot at step ${args.stepCount} (seed ${args.seed}).`,
    seed: args.seed,
    stepCount: args.stepCount,
    params: args.params,
    metrics: args.metrics,
    frames,
    exportedAt: new Date().toISOString(),
  };
}
