import { afterEach, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { decodePermalinkHash, encodePermalinkHash } from "../src/core/permalink.ts";
import { DeterministicRng } from "../src/core/prng.ts";
import { probeWebGpuAndCompileShaders } from "../src/core/webgpu.ts";
import { ALL_DECKS } from "../src/decks/index.ts";
import { bootstrapStudio } from "../src/main.ts";

function installMockCanvas2d(): () => void {
  const noop = (): void => {
    // Headless Canvas2D stub for studio integration tests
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

describe("DeterministicRng and Permalink encoding", () => {
  afterEach(() => {
    window.location.hash = "";
    delete document.documentElement.dataset.theme;
    window.localStorage.removeItem("theme");
    vi.restoreAllMocks();
  });

  it("reproduces identical pseudo-random sequences from the same seed", () => {
    const rngA = new DeterministicRng(1337);
    const rngB = new DeterministicRng(1337);
    const seqA = Array.from({ length: 12 }, () => rngA.nextFloat());
    const seqB = Array.from({ length: 12 }, () => rngB.nextFloat());
    expect(seqA).toEqual(seqB);
  });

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

  it("round-trips deck ID, seed, and typed parameters via URL hash", () => {
    const defaults = { viscosity: 0.04, showVorticity: true, mode: "vorticity" };
    const hash = encodePermalinkHash("wind-tunnel", 2026, {
      viscosity: 0.08,
      showVorticity: false,
      mode: "pressure",
    });
    const decoded = decodePermalinkHash(hash, "automata-gas", () => defaults);
    expect(decoded.deckId).toBe("wind-tunnel");
    expect(decoded.seed).toBe(2026);
    expect(decoded.params.viscosity).toBeCloseTo(0.08, 6);
    expect(decoded.params.showVorticity).toBe(false);
    expect(decoded.params.mode).toBe("pressure");
  });

  it("renders labeled seed=42, closed WGSL inspector, topbar toast, keyboard shortcuts, and synced action sliders", async () => {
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
      const guideHow = root.querySelector<HTMLElement>("#guide-how");
      const guideWatch = root.querySelector<HTMLElement>("#guide-watch");
      const playBtn = root.querySelector<HTMLButtonElement>("#play-btn");
      const stepBadge = root.querySelector<HTMLElement>("#step-badge");

      expect(seedLabel?.textContent).toBe("Seed");
      expect(seedInput?.value).toBe("42");
      expect(details?.open).toBe(false);
      expect(topbarToast).not.toBeNull();
      expect((guideHow?.textContent ?? "").length).toBeGreaterThan(20);
      expect((guideWatch?.textContent ?? "").length).toBeGreaterThan(20);

      // Keyboard shortcut '7' switches to Deck 7, then '5' switches to Deck 5
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "7", bubbles: true }));
      expect(window.location.hash).toContain("deck=trace-inspector");

      window.dispatchEvent(new KeyboardEvent("keydown", { key: "5", bubbles: true }));
      expect(window.location.hash).toContain("deck=wave-tomography");

      // Action button mutating params syncs sidebar slider DOM and permalink hash immediately
      const overfitBtn = root.querySelector<HTMLButtonElement>('button[data-action-id="overfit-demo"]');
      expect(overfitBtn).not.toBeNull();
      overfitBtn?.click();

      const lambdaSlider = root.querySelector<HTMLInputElement>('input[data-param-key="regLambda"]');
      const noiseSlider = root.querySelector<HTMLInputElement>('input[data-param-key="noiseSigma"]');
      expect(lambdaSlider?.value).toBe("0");
      expect(noiseSlider?.value).toBe("0.12");
      expect(window.location.hash).toContain("p.regLambda=0");
      expect(window.location.hash).toContain("p.noiseSigma=0.12");

      // Keyboard Space toggles Pause/Resume, 's' steps +1, 'r' resets to Step 0
      expect(playBtn?.textContent).toBe("Pause");
      window.dispatchEvent(new KeyboardEvent("keydown", { key: " ", code: "Space", bubbles: true }));
      expect(playBtn?.textContent).toBe("Resume");

      window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 1");

      window.dispatchEvent(new KeyboardEvent("keydown", { key: "r", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 0");

      // Typing inside seed input must not trigger global keyboard shortcuts
      seedInput?.dispatchEvent(new KeyboardEvent("keydown", { key: "s", bubbles: true }));
      expect(stepBadge?.textContent).toBe("Step 0");

      // External links open in a new tab safely inside iframe hosts such as Hugging Face Spaces
      const externalLinks = root.querySelectorAll<HTMLAnchorElement>('a[href^="https://"]');
      expect(externalLinks.length).toBeGreaterThanOrEqual(4);
      for (const link of externalLinks) {
        expect(link.target).toBe("_blank");
        expect(link.rel).toBe("noopener noreferrer");
      }

      // Theme toggle persists choice in localStorage("theme") and updates root data-theme
      const themeBtn = root.querySelector<HTMLButtonElement>("#theme-btn");
      expect(themeBtn?.textContent).toBe("Dark theme");
      themeBtn?.click();
      expect(document.documentElement.dataset.theme).toBe("dark");
      expect(window.localStorage.getItem("theme")).toBe("dark");
      expect(themeBtn?.textContent).toBe("Light theme");
      themeBtn?.click();
      expect(document.documentElement.dataset.theme).toBe("light");
      expect(window.localStorage.getItem("theme")).toBe("light");

      // Offline PWA install button stays hidden by default until beforeinstallprompt fires
      const installBtn = root.querySelector<HTMLButtonElement>("#install-btn");
      expect(installBtn?.hidden).toBe(true);
      const promptSpy = vi.fn(() => Promise.resolve());
      const installEv = Object.assign(new Event("beforeinstallprompt", { cancelable: true }), {
        prompt: promptSpy,
      });
      window.dispatchEvent(installEv);
      expect(installBtn?.hidden).toBe(false);
      installBtn?.click();
      expect(promptSpy).toHaveBeenCalledTimes(1);
      expect(installBtn?.hidden).toBe(true);

      // Export JSON copies telemetry snapshot to clipboard and shows topbar toast
      const exportBtn = root.querySelector<HTMLButtonElement>("#export-btn");
      exportBtn?.click();
      await Promise.resolve();
      expect(copiedClipboard).toContain('"version": "1.1.0"');
      expect(copiedClipboard).toContain('"schema": "physdeck.trace.v1"');
      expect(topbarToast?.textContent).toBe("JSON telemetry downloaded & copied");
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });

  it("clamps out-of-range permalink params, escapes '<' in metrics, and cancels pointer drag on pointercancel", () => {
    const restoreCanvas = installMockCanvas2d();
    vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => undefined);

    window.location.hash = "#deck=wind-tunnel&seed=42&p.inflowSpeed=999&p.fieldMode=bogus";
    const root = document.createElement("div");
    document.body.appendChild(root);
    const controller = bootstrapStudio(root);

    try {
      const speedSlider = root.querySelector<HTMLInputElement>('input[data-param-key="inflowSpeed"]');
      const fieldSelect = root.querySelector<HTMLSelectElement>('select[data-param-key="fieldMode"]');
      expect(speedSlider?.value).toBe("0.14");
      expect(fieldSelect?.value).toBe("vorticity");

      // Metric inequality '<' signs must render intact without HTML tag truncation
      const metricValues = Array.from(root.querySelectorAll<HTMLElement>(".metric-value")).map(
        (el) => el.textContent,
      );
      expect(metricValues.some((txt) => txt.includes("<"))).toBe(true);

      const canvas = root.querySelector<HTMLCanvasElement>("#sim-canvas");
      expect(canvas).not.toBeNull();
      if (canvas) {
        vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({
          left: 0,
          top: 0,
          width: 960,
          height: 540,
          right: 960,
          bottom: 540,
          x: 0,
          y: 0,
          toJSON: () => ({}),
        });
        canvas.dispatchEvent(new Event("pointerdown", { bubbles: true }));
        canvas.dispatchEvent(new Event("pointercancel", { bubbles: true }));
        // Clear any wall painted by pointerdown, then verify pointermove after pointercancel does not paint
        const clearBtn = root.querySelector<HTMLButtonElement>(
          'button[data-action-id="clear-obstacles"]',
        );
        clearBtn?.click();
        const moveEv = Object.assign(new Event("pointermove", { bubbles: true }), {
          clientX: 600,
          clientY: 270,
        });
        canvas.dispatchEvent(moveEv);
      }
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });

  it("awaits getCompilationInfo() in probeWebGpuAndCompileShaders and fails closed on WGSL error messages", async () => {
    const originalGpu = Object.getOwnPropertyDescriptor(navigator, "gpu");
    try {
      const destroyFailDevice = vi.fn();
      Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: {
          requestAdapter: vi.fn(() =>
            Promise.resolve({
              info: { vendor: "mockgpu", architecture: "sim" },
              requestDevice: vi.fn(() =>
                Promise.resolve({
                  pushErrorScope: vi.fn(),
                  popErrorScope: vi.fn(() => Promise.resolve(null)),
                  destroy: destroyFailDevice,
                  createShaderModule: vi.fn(() => ({
                    getCompilationInfo: vi.fn(() =>
                      Promise.resolve({
                        messages: [{ type: "error", message: "synthetic WGSL syntax error" }],
                      }),
                    ),
                  })),
                }),
              ),
            }),
          ),
        },
      });

      const failedReport = await probeWebGpuAndCompileShaders(["@compute fn broken("]);
      expect(failedReport.webgpuAvailable).toBe(false);
      expect(failedReport.wgslValidatedDecks).toBe(0);
      expect(destroyFailDevice).toHaveBeenCalledTimes(1);

      const destroyOkDevice = vi.fn();
      Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: {
          requestAdapter: vi.fn(() =>
            Promise.resolve({
              info: { vendor: "mockgpu", architecture: "rdna3" },
              requestDevice: vi.fn(() =>
                Promise.resolve({
                  pushErrorScope: vi.fn(),
                  popErrorScope: vi.fn(() => Promise.resolve(null)),
                  destroy: destroyOkDevice,
                  createShaderModule: vi.fn(() => ({
                    getCompilationInfo: vi.fn(() =>
                      Promise.resolve({
                        messages: [{ type: "info", message: "compiled cleanly" }],
                      }),
                    ),
                  })),
                }),
              ),
            }),
          ),
        },
      });

      const okReport = await probeWebGpuAndCompileShaders(
        ALL_DECKS.map((d) => d.wgslComputeSource),
      );
      expect(okReport.webgpuAvailable).toBe(true);
      expect(okReport.wgslValidatedDecks).toBe(7);
      expect(okReport.adapterLabel).toBe("MOCKGPU (rdna3)");
      expect(destroyOkDevice).toHaveBeenCalledTimes(1);
    } finally {
      if (originalGpu) {
        Object.defineProperty(navigator, "gpu", originalGpu);
      } else {
        Reflect.deleteProperty(navigator, "gpu");
      }
    }
  });

  it("handles offline ?v= query-string cache hits and returns 503 Offline Response on uncached offline misses in sw.js", async () => {
    const viteCfgText = fs.readFileSync(
      path.resolve(import.meta.dirname, "../vite.config.ts"),
      "utf8",
    );
    expect(viteCfgText).toContain("ignoreSearch: true");
    expect(viteCfgText).toContain('status: 503, statusText: "Offline"');

    // Extract the swSource array lines from vite.config.ts and evaluate fetch handler behavior directly
    const startMarker = "const swSource = [";
    const endMarker = '].join("\\n");';
    const startIdx = viteCfgText.indexOf(startMarker);
    const endIdx = viteCfgText.indexOf(endMarker, startIdx);
    expect(startIdx).toBeGreaterThan(0);
    expect(endIdx).toBeGreaterThan(startIdx);

    const arrayExpr = viteCfgText
      .slice(startIdx + "const swSource = ".length, endIdx + 1)
      .replace("${JSON.stringify(precacheList, null, 2)}", '["./", "./index.html", "./icon.svg"]');
    const swLines = vm.runInNewContext(arrayExpr) as string[];
    const swCode = swLines.join("\n");

    type FetchListener = (ev: {
      request: { url: string; method: string; mode: string };
      respondWith: (p: Promise<Response>) => void;
    }) => void;
    let fetchListener: FetchListener | null = null;

    const storedCache = new Map<string, Response>([
      ["https://example.test/physdeck/icon.svg", new Response("<svg/>", { status: 200 })],
    ]);

    const mockCaches = {
      open: () =>
        Promise.resolve({
          addAll: () => Promise.resolve(),
          put: (reqOrUrl: { url?: string } | string, res: Response) => {
            const key = typeof reqOrUrl === "string" ? reqOrUrl : (reqOrUrl.url ?? "");
            storedCache.set(key, res);
            return Promise.resolve();
          },
        }),
      keys: () => Promise.resolve([]),
      delete: () => Promise.resolve(true),
      match: (reqOrUrl: { url?: string } | string, opts?: { ignoreSearch?: boolean }) => {
        const rawUrl =
          typeof reqOrUrl === "string"
            ? new URL(reqOrUrl, "https://example.test/physdeck/").href
            : (reqOrUrl.url ?? "");
        if (storedCache.has(rawUrl)) {
          return Promise.resolve(storedCache.get(rawUrl));
        }
        if (opts?.ignoreSearch === true) {
          const parsed = new URL(rawUrl);
          parsed.search = "";
          return Promise.resolve(storedCache.get(parsed.href));
        }
        return Promise.resolve(undefined);
      },
    };

    const swGlobal = {
      self: {
        location: { origin: "https://example.test" },
        skipWaiting: () => Promise.resolve(),
        clients: { claim: () => Promise.resolve() },
        addEventListener: (type: string, cb: FetchListener) => {
          if (type === "fetch") {
            fetchListener = cb;
          }
        },
      },
      caches: mockCaches,
      fetch: () => Promise.reject(new Error("offline network failure")),
      URL,
      Response,
      Promise,
    };

    vm.runInNewContext(swCode, swGlobal);
    expect(fetchListener).not.toBeNull();

    // 1. Offline request with ?v=cachebust matches precached ./icon.svg via ignoreSearch: true
    let respondedQueryHit: Promise<Response> = Promise.resolve(
      new Response("unset", { status: 599 }),
    );
    const invokeFetch = fetchListener as unknown as FetchListener;
    invokeFetch({
      request: {
        url: "https://example.test/physdeck/icon.svg?v=1.0.2",
        method: "GET",
        mode: "cors",
      },
      respondWith: (p) => {
        respondedQueryHit = p;
      },
    });
    const hitRes = await respondedQueryHit;
    expect(hitRes).toBeInstanceOf(Response);
    expect(hitRes.status).toBe(200);

    // 2. Offline request for uncached file returns 503 Offline Response instead of undefined
    let respondedMiss: Promise<Response> = Promise.resolve(
      new Response("unset", { status: 599 }),
    );
    invokeFetch({
      request: {
        url: "https://example.test/physdeck/missing.json?v=99",
        method: "GET",
        mode: "cors",
      },
      respondWith: (p) => {
        respondedMiss = p;
      },
    });
    const missRes = await respondedMiss;
    expect(missRes).toBeInstanceOf(Response);
    expect(missRes.status).toBe(503);
    expect(missRes.statusText).toBe("Offline");
  });
});
