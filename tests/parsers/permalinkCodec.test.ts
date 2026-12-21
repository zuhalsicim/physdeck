// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  MAX_TRACE_PERMALINK_CHARS,
  decodeBase64UrlUtf8,
  decodePermalinkHash,
  decodeTracePermalinkParam,
  encodeBase64UrlUtf8,
  encodePermalinkHash,
  encodeTracePermalinkParam,
  type PhysDeckTraceV1,
} from "../../src/parsers/index.ts";

describe("src/parsers/permalinkCodec (#deck=&seed= and #trace=<base64url>)", () => {
  it("defaults seed to 42 (never 0) when seed hash parameter is absent, empty, or non-positive", () => {
    const defaults = { viscosity: 0.03 };
    expect(decodePermalinkHash("", "wind-tunnel", () => defaults).seed).toBe(42);
    expect(decodePermalinkHash("#", "wind-tunnel", () => defaults).seed).toBe(42);
    expect(decodePermalinkHash("#deck=jbeam-ffb", "wind-tunnel", () => defaults).seed).toBe(42);
    expect(decodePermalinkHash("#deck=jbeam-ffb&seed=", "wind-tunnel", () => defaults).seed).toBe(
      42,
    );
    expect(decodePermalinkHash("#seed=0", "wind-tunnel", () => defaults).seed).toBe(42);
    expect(decodePermalinkHash("#seed=-12", "wind-tunnel", () => defaults).seed).toBe(42);
  });

  it("round-trips all 7 frozen deck slugs, seed, and typed parameters via URL hash", () => {
    const slugs = [
      "wind-tunnel",
      "automata-gas",
      "jbeam-ffb",
      "vram-suballoc",
      "wave-tomography",
      "float32-fleet",
      "trace-inspector",
    ] as const;

    const defaults = { viscosity: 0.04, showVorticity: true, mode: "vorticity" };
    for (const slug of slugs) {
      const hash = encodePermalinkHash(slug, 2026, {
        viscosity: 0.08,
        showVorticity: false,
        mode: "pressure",
      });
      const decoded = decodePermalinkHash(hash, "wind-tunnel", () => defaults);
      expect(decoded.deckId).toBe(slug);
      expect(decoded.seed).toBe(2026);
      expect(decoded.params.viscosity).toBeCloseTo(0.08, 6);
      expect(decoded.params.showVorticity).toBe(false);
      expect(decoded.params.mode).toBe("pressure");
    }
  });

  it("round-trips UTF-8 #trace=<base64url> payloads, guards >8 KB traces, and rejects corrupt base64 without throwing", () => {
    const unicodeText = '{"note":"Δt = 0.5 ms, Prüfgröße r_i <= 2.0, Kirchhain"}';
    const b64 = encodeBase64UrlUtf8(unicodeText);
    expect(b64.includes("+")).toBe(false);
    expect(b64.includes("/")).toBe(false);
    expect(b64.includes("=")).toBe(false);
    expect(decodeBase64UrlUtf8(b64)).toBe(unicodeText);

    const tracePayload: PhysDeckTraceV1 = {
      schema: "physdeck.trace.v1",
      source: "vericore",
      version: "1.2.0",
      title: "Kleene SQL NOT IN Soundness",
      gateName: "sql.not_in_nullable",
      verdict: "FAIL",
      summary: "Nullable subquery column alters NOT IN truth table under NULL witness.",
      frames: [{ step: 0, label: "Witness row", values: [1, 0], reference: [0, 0], defect: 1 }],
    };

    const param = encodeTracePermalinkParam(tracePayload);
    expect(param).not.toBeNull();
    const roundTripped = decodeTracePermalinkParam(param ?? "");
    expect(roundTripped.ok).toBe(true);
    if (roundTripped.ok) {
      expect(roundTripped.trace.gateName).toBe("sql.not_in_nullable");
      expect(roundTripped.trace.source).toBe("vericore");
    }

    const hugeFrames = Array.from({ length: 240 }, (_, idx) => ({
      step: idx,
      label: `Long frame label ${idx} with padding`,
      values: [idx * 0.1, idx * 0.2, idx * 0.3, idx * 0.4],
    }));
    const hugeTrace: PhysDeckTraceV1 = { ...tracePayload, frames: hugeFrames };
    expect(encodeTracePermalinkParam(hugeTrace, MAX_TRACE_PERMALINK_CHARS)).toBeNull();

    expect(decodeBase64UrlUtf8("")).toBeNull();
    expect(decodeBase64UrlUtf8("a")).toBeNull();
    expect(decodeBase64UrlUtf8("bad$$$chars")).toBeNull();
    expect(decodeTracePermalinkParam("%%%not_base64%%%").ok).toBe(false);
  });
});
