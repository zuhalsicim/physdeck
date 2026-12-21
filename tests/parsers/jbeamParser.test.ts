// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { JBEAM_GERSHGORIN_LIMIT } from "../../src/math/gershgorin.ts";
import { parseJsonOrSjson, parseTraceInput } from "../../src/parsers/index.ts";

describe("src/parsers/jbeamParser & sjsonTokenizer (.jbeam JSON/SJSON & 2000 Hz Gershgorin audit)", () => {
  it("parses raw BeamNG .jbeam SJSON-subset files and detects 2000 Hz coupled Gershgorin r_i > 2.0 hub breaches", () => {
    const sjsonJbeam = `
    {
      // BeamNG 2000 Hz front hub test part
      /* Multi-spoke light hub where each spoke is pairwise stable but nodal sum > 2.0 */
      covet_hub_F: {
        nodes: [
          ["id", "posX", "posY", "posZ"]
          {nodeWeight: 1.0}
          ["hub0", 0.0, 0.0, 0.30,]
          {nodeWeight: 12.0}
          ["r0", 0.30, 0.0, 0.30]
          ["r1", -0.30, 0.0, 0.30]
          ["r2", 0.0, 0.30, 0.30]
          ["r3", 0.0, -0.30, 0.30]
          ["r4", 0.21, 0.21, 0.30]
          ["r5", -0.21, -0.21, 0.30,]
        ]
        beams: [
          ["id1:", "id2:"]
          {beamSpring: 900000, beamDamp: 65, beamDeform: FLT_MAX}
          ["hub0", "r0"]
          ["hub0", "r1"]
          ["hub0", "r2"]
          ["hub0", "r3"]
          ["hub0", "r4"]
          ["hub0", "r5",]
        ],
      }
    }
    `;

    const res = parseTraceInput(sjsonJbeam);
    expect(res.ok).toBe(true);
    if (!res.ok) {
      return;
    }

    expect(res.detectedKind).toBe("jbeam-vehicle");
    expect(res.trace.verdict).toBe("FAIL");
    expect(res.jbeamOverlay).toBeDefined();

    const overlay = res.jbeamOverlay;
    expect(overlay?.maxGershgorinRatio).toBeCloseTo(2.7, 5);
    expect(overlay?.maxPairwiseRatio ?? 99).toBeLessThan(0.3);
    expect(overlay?.unstableNodeCount).toBe(1);
    expect(overlay?.repairedMaxRatio ?? 99).toBeLessThanOrEqual(1.600001);
    expect(overlay?.repairedMaxRatio ?? 99).toBeLessThan(JBEAM_GERSHGORIN_LIMIT);
  });

  it("handles stable .jbeam object-array payloads cleanly and rejects malformed .jbeam inputs without throwing", () => {
    const stableJbeam = JSON.stringify({
      nodes: [
        { id: "n0", x: 0, y: 0, z: 0, mass: 8.0 },
        { id: "n1", x: 0.4, y: 0, z: 0, mass: 8.0 },
      ],
      beams: [{ n1: "n0", n2: "n1", beamSpring: 120000, beamDamp: 40 }],
    });
    const okRes = parseTraceInput(stableJbeam);
    expect(okRes.ok).toBe(true);
    if (okRes.ok) {
      expect(okRes.detectedKind).toBe("jbeam-vehicle");
      expect(okRes.trace.verdict).toBe("PASS");
      expect(okRes.jbeamOverlay?.unstableNodeCount).toBe(0);
    }

    // Dangling beam references or zero valid beams fail closed with a clean error message
    const noValidBeams = JSON.stringify({
      nodes: [{ id: "only0", x: 0, y: 0, z: 0, mass: 4.0 }],
      beams: [{ n1: "only0", n2: "missing_node", beamSpring: 100000 }],
    });
    const badRes = parseTraceInput(noValidBeams);
    expect(badRes.ok).toBe(false);

    // Unterminated string or unbalanced braces in SJSON tokenizer throws inside parseJsonOrSjson, caught by parseTraceInput
    expect(() => parseJsonOrSjson('{unterminated: "abc')).toThrow();
    expect(parseTraceInput('{unterminated: "abc').ok).toBe(false);
    expect(parseTraceInput("{nodes: [[1]], beams: []}").ok).toBe(false);
  });
});
