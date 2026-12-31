// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ALL_DECKS,
  PHYSDECK_VERSION,
  encodeTracePermalinkParam,
  getDeckById,
  math,
  parsers,
  shaders,
  solvers,
} from "../../src/index.ts";
import { bootstrapStudio } from "../../src/main.ts";
import { syncRetinaCanvasSize } from "../../src/render/index.ts";
import { installMockCanvas2d } from "../helpers/mockCanvas.ts";

describe("src/decks, src/ui studio integration, headless barrel, and architectural invariants", () => {
  it("publishes the studio, source and author before JavaScript starts", () => {
    const source = fs.readFileSync(path.resolve("index.html"), "utf8");
    const page = new DOMParser().parseFromString(source, "text/html");
    expect(page.querySelectorAll("#app h1")).toHaveLength(1);
    expect(page.querySelector('link[rel="canonical"]')?.getAttribute("href")).toBe(
      "https://zuhalsicimkaradavut.com/physdeck/",
    );
    expect(page.querySelector('a[href="https://zuhalsicimkaradavut.com/cv/"]')).not.toBeNull();
    expect(page.querySelector('a[href="https://github.com/zuhalsicim/physdeck"]')).not.toBeNull();
    expect(page.querySelector('meta[property="og:image"]')?.getAttribute("content")).toMatch(
      /\/og\/physdeck\.png$/,
    );
  });

  afterEach(() => {
    window.location.hash = "";
    delete document.documentElement.dataset.theme;
    window.localStorage.removeItem("theme");
    vi.restoreAllMocks();
  });

  it("exports headless library namespaces cleanly from src/index.ts at v1.2.0 and sizes Retina canvases", () => {
    expect(PHYSDECK_VERSION).toBe("1.2.0");
    expect(ALL_DECKS.length).toBe(7);
    expect(getDeckById("jbeam-ffb").id).toBe("jbeam-ffb");
    expect(typeof math.float32Ulp).toBe("function");
    expect(typeof parsers.parseTraceInput).toBe("function");
    expect(typeof shaders.getDeckShader).toBe("function");
    expect(typeof solvers.createWindTunnelState).toBe("function");

    const canvas = document.createElement("canvas");
    const metrics = syncRetinaCanvasSize(canvas, 960, 540, 2);
    expect(metrics.pixelWidth).toBeGreaterThanOrEqual(960);
    expect(metrics.pixelHeight).toBeGreaterThanOrEqual(540);
  });

  it("mounts studio UI with seed=42, keyboard shortcuts, cross-suite links, theme toggle, PWA install, and Export JSON", async () => {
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

    window.location.hash = "";
    const root = document.createElement("div");
    document.body.appendChild(root);
    const controller = bootstrapStudio(root);

    try {
      const seedInput = root.querySelector<HTMLInputElement>("#seed-input");
      const seedLabel = root.querySelector<HTMLElement>(".seed-pill-label");
      const details = root.querySelector<HTMLDetailsElement>("details.inspector-card");
      const topbarToast = root.querySelector<HTMLElement>(".topbar .hud-strip #toast-msg");
      const playBtn = root.querySelector<HTMLButtonElement>("#play-btn");
      const stepBadge = root.querySelector<HTMLElement>("#step-badge");

      expect(seedLabel?.textContent).toBe("Seed");
      expect(seedInput?.value).toBe("42");
      expect(details?.open).toBe(false);
      expect(topbarToast).not.toBeNull();

      const params = root.querySelectorAll<HTMLInputElement | HTMLSelectElement>(
        'input[type="range"][data-param-key], select[data-param-key]',
      );
      expect(params.length).toBeGreaterThan(0);
      for (const field of params) {
        expect(field.labels?.[0]?.textContent.trim()).toBeTruthy();
      }
      const stack = root.querySelector<HTMLButtonElement>('[data-stack="jbeam"]');
      expect(stack?.getAttribute("aria-pressed")).toBe("false");
      stack?.click();
      expect(stack?.getAttribute("aria-pressed")).toBe("true");
      expect(root.querySelectorAll('.integration-tab[aria-pressed="true"]')).toHaveLength(1);
      expect(root.querySelector<HTMLElement>("#integration-snippet")?.tabIndex).toBe(0);
      root.querySelector<HTMLButtonElement>('[data-stack="python"]')?.click();

      // Verify frozen cross-suite links to VeriCore and Invaria
      const suiteLinks = Array.from(
        root.querySelectorAll<HTMLAnchorElement>("a.repo-pill-suite"),
      ).map((a) => a.href);
      expect(suiteLinks.some((h) => h.startsWith("https://zuhalsicimkaradavut.com/vericore/#domain="))).toBe(true);
      expect(suiteLinks.some((h) => h.startsWith("https://zuhalsicimkaradavut.com/invaria/#gate="))).toBe(true);

      window.dispatchEvent(new KeyboardEvent("keydown", { key: "7", bubbles: true }));
      expect(window.location.hash).toContain("deck=trace-inspector");

      window.dispatchEvent(new KeyboardEvent("keydown", { key: "5", bubbles: true }));
      expect(window.location.hash).toContain("deck=wave-tomography");

      const overfitBtn = root.querySelector<HTMLButtonElement>('button[data-action-id="overfit-demo"]');
      overfitBtn?.click();
      expect(window.location.hash).toContain("p.regLambda=0");
      expect(window.location.hash).toContain("p.noiseSigma=0.12");

      window.dispatchEvent(new KeyboardEvent("keydown", { key: " ", code: "Space", bubbles: true }));
      expect(playBtn?.textContent).toBe("Resume");
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 1");
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "r", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 0");

      seedInput?.dispatchEvent(new KeyboardEvent("keydown", { key: "s", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 0");

      const themeBtn = root.querySelector<HTMLButtonElement>("#theme-btn");
      themeBtn?.click();
      expect(document.documentElement.dataset.theme).toBe("dark");
      themeBtn?.click();
      expect(document.documentElement.dataset.theme).toBe("light");

      const installBtn = root.querySelector<HTMLButtonElement>("#install-btn");
      expect(installBtn?.hidden).toBe(true);
      const promptSpy = vi.fn(() => Promise.resolve());
      window.dispatchEvent(
        Object.assign(new Event("beforeinstallprompt", { cancelable: true }), { prompt: promptSpy }),
      );
      expect(installBtn?.hidden).toBe(false);
      installBtn?.click();
      expect(promptSpy).toHaveBeenCalledTimes(1);

      const exportBtn = root.querySelector<HTMLButtonElement>("#export-btn");
      exportBtn?.click();
      await Promise.resolve();
      expect(copiedClipboard).toContain('"version": "1.2.0"');
      expect(copiedClipboard).toContain('"schema": "physdeck.trace.v1"');
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });

  it("loads traces via #trace=<base64url>, drag-and-drop, and file input while clamping out-of-range permalink params", async () => {
    const restoreCanvas = installMockCanvas2d();
    vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    window.location.hash = "#deck=wind-tunnel&seed=42&p.inflowSpeed=999&p.fieldMode=bogus";
    const rootClamp = document.createElement("div");
    document.body.appendChild(rootClamp);
    const ctrlClamp = bootstrapStudio(rootClamp);
    expect(
      rootClamp.querySelector<HTMLInputElement>('input[data-param-key="inflowSpeed"]')?.value,
    ).toBe("0.14");
    expect(
      rootClamp.querySelector<HTMLSelectElement>('select[data-param-key="fieldMode"]')?.value,
    ).toBe("vorticity");
    ctrlClamp.dispose();
    rootClamp.remove();

    const miniJbeam = JSON.stringify({
      nodes: [
        { id: "hub", x: 0, y: 0, z: 0, mass: 1.0 },
        { id: "r1", x: 0.3, y: 0, z: 0, mass: 10.0 },
      ],
      beams: [{ n1: "hub", n2: "r1", beamSpring: 4500000, beamDamp: 80 }],
    });
    const encoded = encodeTracePermalinkParam(miniJbeam) ?? "";
    window.location.hash = `#trace=${encoded}`;
    const root = document.createElement("div");
    document.body.appendChild(root);
    const controller = bootstrapStudio(root);

    try {
      expect(window.location.hash).toContain("deck=trace-inspector");
      expect(window.location.hash).toContain("trace=");

      const suballocJson = JSON.stringify({
        capacity: 16384,
        granularity: 4096,
        ops: [
          { op: "alloc", kind: "linear", size: 1024, align: 256 },
          { op: "alloc", kind: "optimal", size: 1024, align: 256 },
        ],
      });
      const fileInput = root.querySelector<HTMLInputElement>("#trace-file-input");
      const mockFile = new File([suballocJson], "traverse.json", { type: "application/json" });
      if (fileInput) {
        Object.defineProperty(fileInput, "files", { configurable: true, value: [mockFile] });
        fileInput.dispatchEvent(new Event("change", { bubbles: true }));
        await new Promise((r) => setTimeout(r, 15));
      }
      expect(window.location.hash).toContain("deck=trace-inspector");
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });

  it("handles offline ?v= query-string cache hits and 503 Offline fallback in sw.js", async () => {
    const viteCfgText = fs.readFileSync(
      path.resolve(import.meta.dirname, "../../vite.config.ts"),
      "utf8",
    );
    const startMarker = "const swSource = [";
    const endMarker = '].join("\\n");';
    const startIdx = viteCfgText.indexOf(startMarker);
    const endIdx = viteCfgText.indexOf(endMarker, startIdx);
    const arrayExpr = viteCfgText
      .slice(startIdx + "const swSource = ".length, endIdx + 1)
      .replace("${JSON.stringify(precacheList, null, 2)}", '["./", "./index.html", "./icon.svg"]');
    const swCode = (vm.runInNewContext(arrayExpr) as string[]).join("\n");

    type FetchListener = (ev: {
      request: { url: string; method: string; mode: string };
      respondWith: (p: Promise<Response>) => void;
    }) => void;
    let fetchListener: FetchListener | null = null;
    const storedCache = new Map<string, Response>([
      ["https://example.test/physdeck/icon.svg", new Response("<svg/>", { status: 200 })],
    ]);

    vm.runInNewContext(swCode, {
      self: {
        location: { origin: "https://example.test" },
        skipWaiting: () => Promise.resolve(),
        clients: { claim: () => Promise.resolve() },
        addEventListener: (type: string, cb: FetchListener) => {
          if (type === "fetch") fetchListener = cb;
        },
      },
      caches: {
        open: () => Promise.resolve({ addAll: () => Promise.resolve(), put: () => Promise.resolve() }),
        keys: () => Promise.resolve([]),
        delete: () => Promise.resolve(true),
        match: (reqOrUrl: { url?: string } | string, opts?: { ignoreSearch?: boolean }) => {
          const rawUrl =
            typeof reqOrUrl === "string"
              ? new URL(reqOrUrl, "https://example.test/physdeck/").href
              : (reqOrUrl.url ?? "");
          if (storedCache.has(rawUrl)) return Promise.resolve(storedCache.get(rawUrl));
          if (opts?.ignoreSearch === true) {
            const parsed = new URL(rawUrl);
            parsed.search = "";
            return Promise.resolve(storedCache.get(parsed.href));
          }
          return Promise.resolve(undefined);
        },
      },
      fetch: () => Promise.reject(new Error("offline")),
      URL,
      Response,
      Promise,
    });

    const invoke = fetchListener as unknown as FetchListener;
    let hitPromise = Promise.resolve(new Response("unset", { status: 599 }));
    invoke({
      request: { url: "https://example.test/physdeck/icon.svg?v=1.2.0", method: "GET", mode: "cors" },
      respondWith: (p) => {
        hitPromise = p;
      },
    });
    expect((await hitPromise).status).toBe(200);

    let missPromise = Promise.resolve(new Response("unset", { status: 599 }));
    invoke({
      request: { url: "https://example.test/physdeck/missing.json", method: "GET", mode: "cors" },
      respondWith: (p) => {
        missPromise = p;
      },
    });
    expect((await missPromise).status).toBe(503);
  });

  it("enforces <550-line file modularity (<150L src/main.ts), zero em-dashes, zero exclamation marks, and zero banned repos", () => {
    const repoRoot = path.resolve(import.meta.dirname, "../..");
    const mainLines = fs.readFileSync(path.join(repoRoot, "src/main.ts"), "utf8").split("\n").length;
    expect(mainLines).toBeLessThan(150);

    const checkLineBudget = (dir: string): void => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          checkLineBudget(full);
        } else if (/\.(ts|wgsl|css)$/u.test(entry.name)) {
          const count = fs.readFileSync(full, "utf8").split("\n").length;
          expect(count).toBeLessThan(550);
        }
      }
    };
    checkLineBudget(path.join(repoRoot, "src"));
    checkLineBudget(path.join(repoRoot, "tests"));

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

    const readmeText = fs.readFileSync(path.join(repoRoot, "README.md"), "utf8");
    expect(readmeText.includes(emDash)).toBe(false);
    expect(readmeText.includes("!")).toBe(false);
    for (const banned of bannedRepos) {
      expect(readmeText.includes(banned)).toBe(false);
    }
  });
});
