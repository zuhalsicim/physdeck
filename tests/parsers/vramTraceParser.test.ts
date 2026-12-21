// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { parseTraceInput } from "../../src/parsers/index.ts";

describe("src/parsers/vramTraceParser (Vulkan bufferImageGranularity allocator trace parser)", () => {
  it("parses raw GPU sub-allocator trace JSON and flags 4 KB bufferImageGranularity linear/optimal collisions", () => {
    const rawSuballoc = JSON.stringify({
      capacity: 32768,
      granularity: 4096,
      ops: [
        { op: "alloc", id: "u0", kind: "linear", size: 1024, align: 256 },
        { op: "alloc", id: "tex0", kind: "optimal", size: 2048, align: 256 },
        { op: "alloc", id: "u1", kind: "linear", size: 512, align: 256 },
        { op: "free", id: "u0" },
        { op: "alloc", id: "tex1", kind: "optimal", size: 512, align: 256 },
      ],
    });

    const parsed = parseTraceInput(rawSuballoc);
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) {
      return;
    }
    expect(parsed.detectedKind).toBe("gpu-suballocator");
    expect(parsed.trace.verdict).toBe("FAIL");
    expect(parsed.suballocOverlay?.peakCandidateCollisions ?? 0).toBeGreaterThanOrEqual(1);
    expect(parsed.suballocOverlay?.peakRepairedCollisions).toBe(0);

    const step1Blocks = parsed.suballocOverlay?.steps[1]?.liveBlocks ?? [];
    const tex0 = step1Blocks.find((b) => b.id === "tex0");
    expect(tex0?.candidateOffset).toBe(1024);
    expect(tex0?.repairedOffset).toBe(4096);
    expect(tex0?.candidateAliased).toBe(true);
  });

  it("reports PASS on non-aliasing homogeneous resource traces and rejects empty ops arrays", () => {
    const homogeneous = JSON.stringify({
      capacity: 16384,
      granularity: 4096,
      ops: [
        { op: "alloc", id: "b0", kind: "linear", size: 512, align: 256 },
        { op: "alloc", id: "b1", kind: "linear", size: 512, align: 256 },
      ],
    });
    const okParsed = parseTraceInput(homogeneous);
    expect(okParsed.ok).toBe(true);
    if (okParsed.ok) {
      expect(okParsed.trace.verdict).toBe("PASS");
      expect(okParsed.suballocOverlay?.peakCandidateCollisions).toBe(0);
    }

    expect(parseTraceInput(JSON.stringify({ capacity: 16384, granularity: 4096, ops: [] })).ok).toBe(
      false,
    );
  });
});
