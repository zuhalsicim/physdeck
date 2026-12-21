// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  PHYSDECK_TRACE_VIEWER_TAG,
  PhysDeckTraceViewerElement,
  registerPhysDeckTraceViewer,
} from "../../src/embed/index.ts";
import { encodeTracePermalinkParam } from "../../src/parsers/permalinkCodec.ts";
import { installMockCanvas2d } from "../helpers/mockCanvas.ts";

describe("src/embed/<physdeck-trace-viewer> Custom Element", () => {
  afterEach(() => {
    document.body.innerHTML = "";
    vi.restoreAllMocks();
  });

  it("registers <physdeck-trace-viewer> idempotently and renders preset, inline JSON, .jbeam, and #trace= inside Shadow DOM", () => {
    const restoreCanvas = installMockCanvas2d();
    try {
      registerPhysDeckTraceViewer();
      registerPhysDeckTraceViewer();
      expect(customElements.get(PHYSDECK_TRACE_VIEWER_TAG)).toBe(PhysDeckTraceViewerElement);

      // 1. Mount via preset="traverse-aliasing"
      const el = new PhysDeckTraceViewerElement();
      el.setAttribute("preset", "traverse-aliasing");
      document.body.appendChild(el);

      expect(el.shadowRoot).not.toBeNull();
      expect(el.parsedTrace?.detectedKind).toBe("gpu-suballocator");
      expect(el.shadowRoot?.querySelector(".verdict-pill")?.textContent).toBe("FAIL");
      expect(el.shadowRoot?.querySelectorAll(".viewer-metric").length).toBeGreaterThanOrEqual(4);

      // Scrubbing & repaired toggle emit composed CustomEvents
      let frameEvents = 0;
      el.addEventListener("physdeck-frame-change", () => {
        frameEvents += 1;
      });
      el.stepFrame(1);
      expect(el.frameIndex).toBe(1);
      el.showRepaired = false;
      expect(el.showRepaired).toBe(false);
      expect(frameEvents).toBe(2);

      // 2. Programmatic loadTrace() with raw .jbeam SJSON
      const jbeamRes = el.loadTrace(`
        {
          hub_test: {
            nodes: [
              ["id", "posX", "posY", "posZ"]
              {nodeWeight: 1.0}
              ["h0", 0, 0, 0]
              {nodeWeight: 10.0}
              ["r0", 0.3, 0, 0]
              ["r1", -0.3, 0, 0]
            ]
            beams: [
              ["id1:", "id2:"]
              {beamSpring: 2600000, beamDamp: 70}
              ["h0", "r0"]
              ["h0", "r1"]
            ]
          }
        }
      `);
      expect(jbeamRes.ok).toBe(true);
      expect(el.parsedTrace?.detectedKind).toBe("jbeam-vehicle");

      // 3. Attribute trace="#trace=<base64url>"
      const sampleJson = JSON.stringify({
        schema: "physdeck.trace.v1",
        source: "vericore",
        version: "1.2.0",
        title: "Embedded Permalink Trace",
        gateName: "prob.frechet_bounds",
        verdict: "PASS",
        summary: "Exact rational interval bounds satisfied.",
        frames: [
          { step: 0, label: "Clause 0", values: [0.4, 0.6], reference: [0.4, 0.6], defect: 0 },
          { step: 1, label: "Clause 1", values: [0.5, 0.5], reference: [0.5, 0.5], defect: 0 },
        ],
      });
      const b64 = encodeTracePermalinkParam(sampleJson) ?? "";
      el.setAttribute("trace", `#trace=${b64}`);
      expect(el.parsedTrace?.trace.gateName).toBe("prob.frechet_bounds");
      expect(el.shadowRoot?.querySelector(".verdict-pill")?.textContent).toBe("PASS");

      // 4. Malformed input surfaces error alert inside Shadow DOM without throwing
      const badRes = el.loadTrace("{{{not valid");
      expect(badRes.ok).toBe(false);
      expect(el.errorMessage).not.toBeNull();
      const errBox = el.shadowRoot?.querySelector<HTMLElement>(".viewer-error");
      expect(errBox?.hidden).toBe(false);

      // 5. Mount examples/03_embed_trace_viewer.html directly in DOM and verify both viewers upgrade
      const exampleHtml = fs.readFileSync(
        path.resolve(import.meta.dirname, "../../examples/03_embed_trace_viewer.html"),
        "utf8",
      );
      const container = document.createElement("div");
      container.innerHTML = exampleHtml;
      document.body.appendChild(container);
      const upgraded = container.querySelectorAll(PHYSDECK_TRACE_VIEWER_TAG);
      expect(upgraded.length).toBe(2);
      for (const node of upgraded) {
        expect(node instanceof PhysDeckTraceViewerElement).toBe(true);
        expect(node.shadowRoot?.querySelector(".verdict-pill")?.textContent).toBe("FAIL");
      }
    } finally {
      restoreCanvas();
    }
  });
});
