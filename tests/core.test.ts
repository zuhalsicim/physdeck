import { afterEach, describe, expect, it, vi } from "vitest";
import { decodePermalinkHash, encodePermalinkHash } from "../src/core/permalink.ts";
import { DeterministicRng } from "../src/core/prng.ts";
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

      // Keyboard shortcut '5' switches to Deck 5 (Wave Optics & Tomography)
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
      expect(copiedClipboard).toContain('"version": "1.0.2"');
      expect(topbarToast?.textContent).toBe("JSON telemetry downloaded & copied");
    } finally {
      controller.dispose();
      root.remove();
      restoreCanvas();
    }
  });
});
