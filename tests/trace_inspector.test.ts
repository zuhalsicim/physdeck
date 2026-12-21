import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  JBEAM_GERSHGORIN_LIMIT,
  MAX_TRACE_PERMALINK_CHARS,
  decodeBase64UrlUtf8,
  decodeTracePermalinkParam,
  encodeBase64UrlUtf8,
  encodeTracePermalinkParam,
  parseTraceInput,
  type PhysDeckTraceV1,
} from "../src/core/traceFormat.ts";
import type { DeckParams } from "../src/core/types.ts";
import { ALL_DECKS } from "../src/decks/index.ts";
import { traceInspectorDeck } from "../src/decks/traceInspector.ts";
import { VRAM_ARENA_BYTES } from "../src/decks/vramSuballoc.ts";
import { bootstrapStudio } from "../src/main.ts";

function installMockCanvas2d(): () => void {
  const noop = (): void => {
    // Headless Canvas2D stub
  };
  const mockCtx = {
    fillStyle: "#000",
    strokeStyle: "#fff",
    lineWidth: 1,
    font: "11px monospace",
    imageSmoothingEnabled: true,
    imageSmoothingQuality: "high",
    save: noop,
    restore: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    arc: noop,
    fill: noop,
    stroke: noop,
    setLineDash: noop,
    fillRect: noop,
    strokeRect: noop,
    fillText: noop,
    drawImage: noop,
    putImageData: noop,
    measureText: (text: string): TextMetrics => ({ width: text.length * 6 }) as TextMetrics,
    createImageData: (w: number, h: number): ImageData =>
      ({
        width: w,
        height: h,
        data: new Uint8ClampedArray(w * h * 4),
      }) as unknown as ImageData,
  };

  const spy = vi
    .spyOn(HTMLCanvasElement.prototype, "getContext")
    .mockImplementation((() => mockCtx) as unknown as HTMLCanvasElement["getContext"]);
  return () => {
    spy.mockRestore();
  };
}

describe("PhysDeckTrace v1 schema, .jbeam & GPU allocator loaders, and #trace permalinks", () => {
  afterEach(() => {
    window.location.hash = "";
    vi.restoreAllMocks();
  });

  it("parses cross-suite physdeck.trace.v1 JSON across all verdicts and rejects malformed payloads safely", () => {
    const verdicts = ["PASS", "HOLD", "INSUFFICIENT_POWER", "FAIL"] as const;
    for (const verdict of verdicts) {
      const sample: PhysDeckTraceV1 = {
        schema: "physdeck.trace.v1",
        source: "invaria",
        version: "1.1.0",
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

    // Also supports snake_case gate_name and target_deck from Python exporters
    const snakeRes = parseTraceInput(
      JSON.stringify({
        schema: "physdeck.trace.v1",
        source: "invaria",
        version: "1.1.0",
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

    // Malformed inputs never throw uncaught exceptions
    expect(parseTraceInput("").ok).toBe(false);
    expect(parseTraceInput("{{{broken json").ok).toBe(false);
    expect(parseTraceInput('{"schema":"physdeck.trace.v99"}').ok).toBe(false);
    expect(
      parseTraceInput(
        '{"schema":"physdeck.trace.v1","gateName":"g","verdict":"BOGUS","frames":[]}',
      ).ok,
    ).toBe(false);
    expect(parseTraceInput('{"unrelated": 123}').ok).toBe(false);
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
      version: "1.1.0",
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

    // Oversized > 8 KB trace returns null for permalink encoding so URLs remain clean
    const hugeFrames = Array.from({ length: 240 }, (_, idx) => ({
      step: idx,
      label: `Long frame label ${idx} with padding`,
      values: [idx * 0.1, idx * 0.2, idx * 0.3, idx * 0.4],
    }));
    const hugeTrace: PhysDeckTraceV1 = {
      ...tracePayload,
      frames: hugeFrames,
    };
    expect(
      encodeTracePermalinkParam(hugeTrace, MAX_TRACE_PERMALINK_CHARS),
    ).toBeNull();

    // Corrupt base64 strings fail closed cleanly
    expect(decodeBase64UrlUtf8("")).toBeNull();
    expect(decodeBase64UrlUtf8("a")).toBeNull();
    expect(decodeBase64UrlUtf8("bad$$$chars")).toBeNull();
    expect(decodeTracePermalinkParam("%%%not_base64%%%").ok).toBe(false);
  });

  it("parses raw BeamNG .jbeam JSON and SJSON-subset files and detects 2000 Hz coupled Gershgorin r_i > 2.0 hub breaches", () => {
    // SJSON-subset with // and /* */ comments, unquoted keys, modifier rows, missing commas, trailing commas, and FLT_MAX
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
    // At dt = 0.0005 (dt^2 = 2.5e-7): 6 beams * 900,000 = 5,400,000 N/m on 1.0 kg hub
    // r_hub = 2.5e-7 * (2 * 5,400,000 / 1.0) = 2.70 > 2.0 (unstable)
    // Pairwise single beam: 2.5e-7 * 900,000 * (1/1.0 + 1/12.0) = 0.24375 < 2.0
    expect(overlay?.maxGershgorinRatio).toBeCloseTo(2.7, 5);
    expect(overlay?.maxPairwiseRatio ?? 99).toBeLessThan(0.3);
    expect(overlay?.unstableNodeCount).toBe(1);
    expect(overlay?.repairedMaxRatio ?? 99).toBeLessThanOrEqual(1.600001);
    expect(overlay?.repairedMaxRatio ?? 99).toBeLessThan(JBEAM_GERSHGORIN_LIMIT);
  });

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
    // Candidate naive 256 B align places tex0 at offset 1024 (same 4096 B page 0 as linear u0),
    // whereas Repaired two-sided granularity guard advances tex0 to offset 4096 (page 1).
    expect(tex0?.candidateOffset).toBe(1024);
    expect(tex0?.repairedOffset).toBe(4096);
    expect(tex0?.candidateAliased).toBe(true);
  });
});

describe("Deck 7: traceInspectorDeck & Studio File/Drop/Permalink Integration", () => {
  afterEach(() => {
    window.location.hash = "";
    vi.restoreAllMocks();
  });

  it("steps coupled 2000 Hz frame + 16 MB arena deterministically and exercises all 4 built-in cross-suite presets", () => {
    const paramsA = traceInspectorDeck.defaultParams();
    const stateA = traceInspectorDeck.createState(2026, { ...paramsA });
    const stateB = traceInspectorDeck.createState(2026, { ...paramsA });

    traceInspectorDeck.step(stateA, paramsA, 12);
    traceInspectorDeck.step(stateB, paramsA, 12);

    expect(stateA.candMaxRatio).toBeCloseTo(stateB.candMaxRatio, 12);
    expect(stateA.candArena.allocatedBytes).toBe(stateB.candArena.allocatedBytes);
    expect(stateA.repArena.granularityHazardPages).toBe(0);
    expect(stateA.repArena.allocatedBytes + stateA.repArena.freeBytes).toBe(VRAM_ARENA_BYTES);

    // Inject coupled breach: candidate breaches > 2.0 while repaired fallback stays <= 1.60 with 0 hazards
    const breachParams: DeckParams = { ...paramsA };
    traceInspectorDeck.applyAction?.(stateA, "inject-coupled-breach", breachParams);
    expect(stateA.candMaxRatio).toBeGreaterThan(2.0);
    expect(stateA.repMaxRatio).toBeLessThanOrEqual(1.6001);
    expect(stateA.repArena.granularityHazardPages).toBe(0);

    // Verify all 4 required cross-suite built-in presets exist and render cleanly with showRepaired true & false
    const presetLabels = traceInspectorDeck.presets.map((p) => p.label);
    expect(presetLabels).toEqual([
      "Pasteur Tesseract Adjoint Kink",
      "Zeroth Slow-Manifold Lyapunov Wedge",
      "BeamNG 36-Spoke Hub Instability",
      "Traverse 4 KB Page Aliasing",
    ]);

    const restoreCanvas = installMockCanvas2d();
    try {
      const canvas = document.createElement("canvas");
      canvas.width = 960;
      canvas.height = 540;
      const ctx = canvas.getContext("2d");
      expect(ctx).not.toBeNull();
      if (!ctx) {
        return;
      }

      traceInspectorDeck.handlePointer?.(stateA, 0.25, 0.45, true, breachParams);
      traceInspectorDeck.handlePointer?.(stateA, 0.72, 0.3, false, breachParams);
      traceInspectorDeck.render(ctx, 960, 540, stateA, breachParams);
      traceInspectorDeck.render(ctx, 960, 540, stateA, { ...breachParams, showRepaired: false });

      for (const preset of traceInspectorDeck.presets) {
        const pParams: DeckParams = { ...traceInspectorDeck.defaultParams(), ...preset.params };
        const pState = traceInspectorDeck.createState(77, pParams);
        traceInspectorDeck.step(pState, pParams, 3);
        traceInspectorDeck.handlePointer?.(pState, 0.75, 0.5, true, pParams);
        traceInspectorDeck.render(ctx, 960, 540, pState, pParams);
        traceInspectorDeck.render(ctx, 960, 540, pState, { ...pParams, showRepaired: false });
        const mOn = traceInspectorDeck.getMetrics(pState, pParams);
        const mOff = traceInspectorDeck.getMetrics(pState, { ...pParams, showRepaired: false });
        expect(mOn.length).toBeGreaterThanOrEqual(4);
        expect(mOff.length).toBeGreaterThanOrEqual(4);
      }
    } finally {
      restoreCanvas();
    }
  });

  it("loads traces via Load Trace JSON file input, drag-and-drop, #trace=<base64url> startup hash, and Export JSON re-import", async () => {
    const restoreCanvas = installMockCanvas2d();
    vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    let copiedClipboard = "";
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: vi.fn((txt: string) => {
          copiedClipboard = txt;
          return Promise.resolve();
        }),
      },
    });

    // 1. Startup with malformed #trace= shows calm toast without throwing
    window.location.hash = "#trace=%%%corrupt_payload%%%";
    const rootBad = document.createElement("div");
    document.body.appendChild(rootBad);
    const ctrlBad = bootstrapStudio(rootBad);
    const badToast = rootBad.querySelector<HTMLElement>("#toast-msg")?.textContent ?? "";
    expect(badToast).toContain("Invalid trace permalink ignored");
    expect(badToast.includes("!")).toBe(false);
    ctrlBad.dispose();
    rootBad.remove();

    // 2. Startup with valid #trace=<base64url> opens straight into Deck 7
    const miniJbeam = JSON.stringify({
      nodes: [
        { id: "hub", x: 0, y: 0, z: 0, mass: 1.0 },
        { id: "r1", x: 0.3, y: 0, z: 0, mass: 10.0 },
        { id: "r2", x: -0.3, y: 0, z: 0, mass: 10.0 },
      ],
      beams: [
        { n1: "hub", n2: "r1", beamSpring: 2600000, beamDamp: 80 },
        { n1: "hub", n2: "r2", beamSpring: 2600000, beamDamp: 80 },
      ],
    });
    const encodedJbeam = encodeTracePermalinkParam(miniJbeam);
    expect(encodedJbeam).not.toBeNull();

    window.location.hash = `#trace=${encodedJbeam ?? ""}`;
    const root = document.createElement("div");
    document.body.appendChild(root);
    const controller = bootstrapStudio(root);

    try {
      const deckTitle = root.querySelector<HTMLElement>("#deck-title");
      const toast = root.querySelector<HTMLElement>("#toast-msg");
      expect(deckTitle?.textContent).toContain("Trace Inspector");
      expect(window.location.hash).toContain("deck=trace-inspector");
      expect(window.location.hash).toContain("trace=");

      // Switch back to Deck 1 via keyboard '1', clearing trace= from hash
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "1", bubbles: true }));
      expect(window.location.hash).toContain("deck=wind-tunnel");
      expect(window.location.hash).not.toContain("trace=");

      // 3. Export JSON from Deck 1, then re-import that exact exported JSON via drag-and-drop onto root
      const exportBtn = root.querySelector<HTMLButtonElement>("#export-btn");
      exportBtn?.click();
      await Promise.resolve();
      expect(copiedClipboard).toContain('"schema": "physdeck.trace.v1"');
      expect(copiedClipboard).toContain('"version": "1.1.0"');

      const dropEv = Object.assign(new Event("drop", { bubbles: true, cancelable: true }), {
        dataTransfer: {
          files: [],
          getData: (mime: string) => (mime === "application/json" ? copiedClipboard : ""),
        },
      });
      root.dispatchEvent(dropEv);
      expect(window.location.hash).toContain("deck=trace-inspector");
      expect(window.location.hash).toContain("trace=");
      expect(toast?.textContent).toBe("Trace loaded into Deck 7");

      // 4. Invalid JSON drop shows calm toast without crashing
      const badDropEv = Object.assign(new Event("drop", { bubbles: true, cancelable: true }), {
        dataTransfer: {
          files: [],
          getData: () => "{not-valid-json",
        },
      });
      root.dispatchEvent(badDropEv);
      expect(toast?.textContent).toContain("Invalid trace JSON");
      expect((toast?.textContent ?? "").includes("!")).toBe(false);

      // 5. Load Trace JSON hidden file input loads a GPU sub-allocator file and switches to Deck 7
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "2", bubbles: true }));
      expect(window.location.hash).toContain("deck=automata-gas");

      const suballocJson = JSON.stringify({
        capacity: 16384,
        granularity: 4096,
        ops: [
          { op: "alloc", kind: "linear", size: 1024, align: 256 },
          { op: "alloc", kind: "optimal", size: 1024, align: 256 },
        ],
      });
      const fileInput = root.querySelector<HTMLInputElement>("#trace-file-input");
      expect(fileInput).not.toBeNull();
      const mockFile = new File([suballocJson], "traverse-trace.json", {
        type: "application/json",
      });
      if (fileInput) {
        Object.defineProperty(fileInput, "files", {
          configurable: true,
          value: [mockFile],
        });
        fileInput.dispatchEvent(new Event("change", { bubbles: true }));
        await new Promise((r) => setTimeout(r, 15));
      }
      expect(window.location.hash).toContain("deck=trace-inspector");
      expect(window.location.hash).toContain("trace=");

      // Toggle Show Repaired Fallback checkbox and verify hash preserves trace= alongside p.showRepaired=false
      const repairToggle = root.querySelector<HTMLInputElement>(
        'input[data-param-key="showRepaired"]',
      );
      expect(repairToggle?.checked).toBe(true);
      if (repairToggle) {
        repairToggle.checked = false;
        repairToggle.dispatchEvent(new Event("change", { bubbles: true }));
      }
      expect(window.location.hash).toContain("p.showRepaired=false");
      expect(window.location.hash).toContain("trace=");
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });

  it("enforces zero em-dashes, zero exclamation marks in prose/UI, and zero banned repository links across all 7 decks and README", () => {
    const bannedRepos = new Set([
      "dist-sciml-lab",
      "geo-med-vision",
      "mol-equivariant-pipeline",
      "lean4-sql-rewrite-guard",
      "Spinfood",
      "mailbox-env",
      "int4-gemv-cuda",
      "spec-decode-under-load",
    ]);
    const emDash = "\u2014";

    expect(ALL_DECKS.length).toBe(7);
    for (const deck of ALL_DECKS) {
      for (const repo of deck.unifiedRepos) {
        expect(bannedRepos.has(repo)).toBe(false);
      }
      const uiStrings = [
        deck.shortLabel,
        deck.title,
        deck.domain,
        deck.summary,
        deck.quickGuide.howToPlay,
        deck.quickGuide.whatToWatch,
        deck.invariantFormula,
        deck.wgslComputeSource,
        ...deck.controls.map((c) => c.label),
        ...deck.actions.map((a) => a.label),
        ...deck.presets.map((p) => p.label),
      ];
      for (const s of uiStrings) {
        expect(s.includes(emDash)).toBe(false);
        expect(s.includes("!")).toBe(false);
      }
    }

    const readmeText = fs.readFileSync(
      path.resolve(import.meta.dirname, "../README.md"),
      "utf8",
    );
    expect(readmeText.includes(emDash)).toBe(false);
    expect(readmeText.includes("!")).toBe(false);
    for (const banned of bannedRepos) {
      expect(readmeText.includes(banned)).toBe(false);
    }
  });
});
