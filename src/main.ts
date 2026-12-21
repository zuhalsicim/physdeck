import "./styles.css";
import {
  MAX_PERMALINK_HASH_CHARS,
  decodePermalinkHash,
  encodePermalinkHash,
} from "./core/permalink.ts";
import {
  buildPhysDeckExportSnapshot,
  decodeTracePermalinkParam,
  encodeTracePermalinkParam,
  parseTraceInput,
  type TraceParseSuccess,
} from "./core/traceFormat.ts";
import {
  boolParam,
  type DeckControl,
  type DeckId,
  type DeckParams,
  type SimulationDeck,
} from "./core/types.ts";
import { probeWebGpuAndCompileShaders } from "./core/webgpu.ts";
import { ALL_DECKS, getDeckById } from "./decks/index.ts";
import {
  applyParsedTraceToInspectorState,
  getInspectorActiveTrace,
  type TraceInspectorState,
} from "./decks/traceInspector.ts";

function escapeHtml(raw: string): string {
  return raw
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function readBlobText(blob: Blob): Promise<string> {
  if (typeof blob.text === "function") {
    return blob.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (): void => {
      resolve(typeof reader.result === "string" ? reader.result : "");
    };
    reader.onerror = (): void => {
      reject(new Error("Unable to read trace blob"));
    };
    reader.readAsText(blob);
  });
}

function sanitizeParamsForControls(
  controls: readonly DeckControl[],
  defaults: DeckParams,
  raw: DeckParams,
): DeckParams {
  const sanitized: DeckParams = { ...defaults, ...raw };
  for (const ctrl of controls) {
    const val = sanitized[ctrl.key];
    if (ctrl.kind === "slider") {
      const fallback =
        typeof defaults[ctrl.key] === "number" ? (defaults[ctrl.key] as number) : ctrl.min;
      const num = typeof val === "number" && Number.isFinite(val) ? val : fallback;
      sanitized[ctrl.key] = Math.min(ctrl.max, Math.max(ctrl.min, num));
    } else if (ctrl.kind === "select") {
      const valid = typeof val === "string" && ctrl.options.some((opt) => opt.value === val);
      if (!valid) {
        const fallback =
          typeof defaults[ctrl.key] === "string"
            ? (defaults[ctrl.key] as string)
            : (ctrl.options[0]?.value ?? "");
        sanitized[ctrl.key] = fallback;
      }
    } else {
      sanitized[ctrl.key] = Boolean(val);
    }
  }
  return sanitized;
}

export interface StudioController {
  dispose(): void;
}

interface BeforeInstallPromptEvent extends Event {
  prompt(): Promise<void>;
  readonly userChoice?: Promise<{ outcome: "accepted" | "dismissed" }>;
}

function repoUrl(repoLabel: string): string {
  if (repoLabel === "float32-explorable") {
    return "https://zuhalsicimkaradavut.com/float32/";
  }
  if (repoLabel.startsWith("Scientia-finita/")) {
    return `https://github.com/${repoLabel}`;
  }
  return `https://github.com/zuhalsicim/${repoLabel}`;
}

interface CrossSuitePair {
  readonly vericoreDomain: string;
  readonly invariaGate: string;
}

function resolveCrossSuitePair(
  deckId: DeckId,
  externalParsed: TraceParseSuccess | null,
  params: DeckParams,
): CrossSuitePair {
  if (deckId === "wind-tunnel") {
    return { vericoreDomain: "cps", invariaGate: "physics.symplectic_energy" };
  }
  if (deckId === "automata-gas") {
    return { vericoreDomain: "automata", invariaGate: "precision.reduction_determinism" };
  }
  if (deckId === "jbeam-ffb") {
    return { vericoreDomain: "cps", invariaGate: "physics.jbeam_2000hz_stability" };
  }
  if (deckId === "vram-suballoc") {
    return { vericoreDomain: "gpu_alloc", invariaGate: "precision.krylov_defect" };
  }
  if (deckId === "wave-tomography") {
    return { vericoreDomain: "prob", invariaGate: "optics.nyquist_propagation" };
  }
  if (deckId === "float32-fleet") {
    return { vericoreDomain: "storage", invariaGate: "precision.float32_stagnation" };
  }
  const gateHint =
    externalParsed !== null
      ? externalParsed.trace.gateName.toLowerCase()
      : typeof params.traceSource === "string"
        ? params.traceSource.toLowerCase()
        : "";
  if (gateHint.includes("gpu") || gateHint.includes("aliasing") || gateHint.includes("traverse")) {
    return { vericoreDomain: "gpu_alloc", invariaGate: "precision.krylov_defect" };
  }
  if (gateHint.includes("jbeam") || gateHint.includes("beamng")) {
    return { vericoreDomain: "cps", invariaGate: "physics.jbeam_2000hz_stability" };
  }
  if (gateHint.includes("prob") || gateHint.includes("frechet")) {
    return { vericoreDomain: "prob", invariaGate: "stats.Frechet_prob_bounds" };
  }
  if (gateHint.includes("sql")) {
    return { vericoreDomain: "sql", invariaGate: "safety.tenant_log_isolation" };
  }
  if (gateHint.includes("pasteur") || gateHint.includes("kink") || gateHint.includes("thermal")) {
    return { vericoreDomain: "cps", invariaGate: "physics.thermal_conservation" };
  }
  return { vericoreDomain: "cps", invariaGate: "geometry.oriented_aabb_clearance" };
}

function formatSliderValue(value: number, step: number): string {
  if (value !== 0 && Math.abs(value) < 1e-3) {
    return value.toExponential(2);
  }
  const stepStr = String(step);
  if (stepStr.includes("e-")) {
    return value.toExponential(2);
  }
  const dotIdx = stepStr.indexOf(".");
  const decimals = dotIdx >= 0 ? Math.min(6, stepStr.length - dotIdx - 1) : 0;
  return String(Number(value.toFixed(decimals)));
}

function applyStoredTheme(): void {
  try {
    const stored = window.localStorage.getItem("theme");
    if (stored === "light" || stored === "dark") {
      document.documentElement.dataset.theme = stored;
    }
  } catch {
    // Ignore storage access restrictions in private contexts.
  }
}

function resolveEffectiveTheme(): "light" | "dark" {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === "dark" || explicit === "light") {
    return explicit;
  }
  if (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  ) {
    return "dark";
  }
  return "light";
}

export function bootstrapStudio(root: HTMLElement): StudioController {
  applyStoredTheme();

  const defaultDeck = ALL_DECKS[0];
  if (defaultDeck === undefined) {
    throw new Error("No simulation decks registered.");
  }

  const initial = decodePermalinkHash(
    window.location.hash,
    defaultDeck.id,
    (id) => getDeckById(id).defaultParams(),
  );

  let activeDeck: SimulationDeck = getDeckById(initial.deckId);
  let activeSeed: number = initial.seed;
  let activeParams: DeckParams = sanitizeParamsForControls(
    activeDeck.controls,
    activeDeck.defaultParams(),
    initial.params,
  );
  let activeState: unknown = activeDeck.createState(activeSeed, activeParams);
  let activeTraceB64: string | null = null;
  let activeExternalParsed: TraceParseSuccess | null = null;
  let isRunning = true;
  let stepCount = 0;
  let isPointerDown = false;
  let rafId = 0;
  let disposed = false;

  root.innerHTML = `
    <div class="studio-shell">
      <header class="topbar">
        <div class="topbar-nav">
          <nav class="breadcrumb" aria-label="Breadcrumb and external links">
            <a href="https://zuhalsicimkaradavut.com/" target="_blank" rel="noopener noreferrer">Zuhal Karadavut</a>
            <span class="nav-sep" aria-hidden="true">/</span>
            <span class="nav-current">PhysDeck</span>
            <span class="nav-sep" aria-hidden="true">&middot;</span>
            <a href="https://github.com/zuhalsicim/physdeck" target="_blank" rel="noopener noreferrer">GitHub</a>
            <span class="nav-sep" aria-hidden="true">&middot;</span>
            <a href="https://huggingface.co/spaces/ZuhalSicim/physdeck" target="_blank" rel="noopener noreferrer">Hugging Face Space</a>
          </nav>
          <div class="topbar-controls">
            <button id="install-btn" class="btn btn-quiet" type="button" hidden>Install offline app</button>
            <button id="theme-btn" class="btn btn-quiet" type="button" aria-label="Toggle color theme">Dark theme</button>
          </div>
        </div>
        <div class="topbar-main">
          <div class="brand-group">
            <h1>Seven Interactive Physical and Systems Simulations</h1>
            <p class="brand-lede">Switch between seven real-time browser simulations with keys 1 to 7, Space to pause, S to single-step, and R to reset.</p>
          </div>
          <div class="hud-strip">
            <span id="gpu-badge" class="badge badge-gpu">Probing WebGPU...</span>
            <span id="fps-badge" class="badge">60 FPS | 0.00 ms/step</span>
            <span id="step-badge" class="badge">Step 0</span>
            <button id="share-btn" class="btn btn-primary" type="button">Copy permalink</button>
            <button id="load-trace-btn" class="btn" type="button">Load Trace JSON</button>
            <input
              id="trace-file-input"
              type="file"
              accept=".json,.jbeam,application/json"
              aria-label="Load trace JSON or JBeam file"
              hidden
            />
            <button id="export-btn" class="btn" type="button">Export JSON</button>
            <div id="toast-msg" class="toast" role="status" aria-live="polite"></div>
          </div>
        </div>
      </header>
      <nav id="deck-tabs" class="deck-tabs" aria-label="Simulations"></nav>
      <main class="workspace">
        <section class="stage-column">
          <div class="stage-header">
            <div class="stage-title-row">
              <h2 id="deck-title"></h2>
              <div id="deck-repos" class="repo-pills"></div>
            </div>
            <p id="deck-summary"></p>
          </div>
          <div class="quick-guide" aria-label="Simulation guide">
            <div class="guide-item">
              <span class="guide-heading">How to test it</span>
              <span id="guide-how" class="guide-text"></span>
            </div>
            <div class="guide-item">
              <span class="guide-heading">What to watch</span>
              <span id="guide-watch" class="guide-text"></span>
            </div>
          </div>
          <div class="canvas-card">
            <canvas id="sim-canvas" class="sim-canvas" width="960" height="540"></canvas>
          </div>
          <div id="metrics-grid" class="metrics-grid"></div>
        </section>
        <aside class="sidebar">
          <div>
            <h3 class="section-title">Run controls</h3>
            <div class="transport-row">
              <button id="play-btn" class="btn btn-primary" type="button">Pause</button>
              <button id="step-btn" class="btn" type="button">Step +1</button>
              <button id="reset-btn" class="btn" type="button">Reset</button>
              <label class="seed-pill" for="seed-input">
                <span class="seed-pill-label">Seed</span>
                <input
                  id="seed-input"
                  class="seed-input"
                  type="number"
                  min="1"
                  max="4294967295"
                  aria-label="Random seed"
                />
              </label>
            </div>
          </div>
          <div id="actions-block">
            <h3 class="section-title">Actions</h3>
            <div id="actions-row" class="action-row"></div>
          </div>
          <div id="presets-block">
            <h3 class="section-title">Presets</h3>
            <div id="presets-row" class="preset-row"></div>
          </div>
          <div>
            <h3 class="section-title">Parameters</h3>
            <div id="controls-list" class="controls-list"></div>
          </div>
        </aside>
        <div class="inspector-stack">
          <section class="integration-card" aria-label="Integrate into your stack">
            <div class="integration-head">
              <span class="integration-eyebrow">Integrate into your stack (3-line drop-in)</span>
              <div class="integration-tabs" role="tablist" aria-label="Target stack">
                <button type="button" class="integration-tab active" data-stack="python">Python / PyTorch / JAX / Warp</button>
                <button type="button" class="integration-tab" data-stack="jbeam">BeamNG / Sim-Racing (.jbeam)</button>
                <button type="button" class="integration-tab" data-stack="vulkan">Vulkan / Rust / C++20</button>
                <button type="button" class="integration-tab" data-stack="ci">CI PR Permalink (#trace=)</button>
              </div>
              <button id="copy-stack-btn" class="btn btn-quiet" type="button">Copy snippet</button>
            </div>
            <pre id="integration-snippet" class="integration-pre"></pre>
          </section>
          <details class="inspector-card">
            <summary>Governing equation &amp; WebGPU WGSL kernel</summary>
            <div id="invariant-formula" class="invariant-line"></div>
            <pre id="wgsl-source" class="wgsl-pre"></pre>
          </details>
        </div>
      </main>
    </div>
  `;

  const studioShell = root.querySelector<HTMLElement>(".studio-shell");
  const installBtn = root.querySelector<HTMLButtonElement>("#install-btn");
  const themeBtn = root.querySelector<HTMLButtonElement>("#theme-btn");
  const gpuBadge = root.querySelector<HTMLElement>("#gpu-badge");
  const fpsBadge = root.querySelector<HTMLElement>("#fps-badge");
  const stepBadge = root.querySelector<HTMLElement>("#step-badge");
  const tabsEl = root.querySelector<HTMLElement>("#deck-tabs");
  const titleEl = root.querySelector<HTMLElement>("#deck-title");
  const summaryEl = root.querySelector<HTMLElement>("#deck-summary");
  const reposEl = root.querySelector<HTMLElement>("#deck-repos");
  const guideHowEl = root.querySelector<HTMLElement>("#guide-how");
  const guideWatchEl = root.querySelector<HTMLElement>("#guide-watch");
  const canvas = root.querySelector<HTMLCanvasElement>("#sim-canvas");
  const metricsEl = root.querySelector<HTMLElement>("#metrics-grid");
  const invariantEl = root.querySelector<HTMLElement>("#invariant-formula");
  const wgslEl = root.querySelector<HTMLElement>("#wgsl-source");
  const integrationSnippetEl = root.querySelector<HTMLElement>("#integration-snippet");
  const copyStackBtn = root.querySelector<HTMLButtonElement>("#copy-stack-btn");
  const stackTabBtns = root.querySelectorAll<HTMLButtonElement>(".integration-tab");
  const playBtn = root.querySelector<HTMLButtonElement>("#play-btn");
  const stepBtn = root.querySelector<HTMLButtonElement>("#step-btn");
  const resetBtn = root.querySelector<HTMLButtonElement>("#reset-btn");
  const seedInput = root.querySelector<HTMLInputElement>("#seed-input");
  const actionsBlock = root.querySelector<HTMLElement>("#actions-block");
  const actionsRow = root.querySelector<HTMLElement>("#actions-row");
  const presetsRow = root.querySelector<HTMLElement>("#presets-row");
  const controlsList = root.querySelector<HTMLElement>("#controls-list");
  const shareBtn = root.querySelector<HTMLButtonElement>("#share-btn");
  const loadTraceBtn = root.querySelector<HTMLButtonElement>("#load-trace-btn");
  const traceFileInput = root.querySelector<HTMLInputElement>("#trace-file-input");
  const exportBtn = root.querySelector<HTMLButtonElement>("#export-btn");
  const toastEl = root.querySelector<HTMLElement>("#toast-msg");

  if (
    !studioShell ||
    !installBtn ||
    !themeBtn ||
    !gpuBadge ||
    !fpsBadge ||
    !stepBadge ||
    !tabsEl ||
    !titleEl ||
    !summaryEl ||
    !reposEl ||
    !guideHowEl ||
    !guideWatchEl ||
    !canvas ||
    !metricsEl ||
    !invariantEl ||
    !wgslEl ||
    !integrationSnippetEl ||
    !copyStackBtn ||
    !playBtn ||
    !stepBtn ||
    !resetBtn ||
    !seedInput ||
    !actionsBlock ||
    !actionsRow ||
    !presetsRow ||
    !controlsList ||
    !shareBtn ||
    !loadTraceBtn ||
    !traceFileInput ||
    !exportBtn ||
    !toastEl
  ) {
    throw new Error("PhysDeck DOM initialization incomplete.");
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas2D context unavailable.");
  }

  const syncThemeButton = (): void => {
    const current = resolveEffectiveTheme();
    themeBtn.textContent = current === "dark" ? "Light theme" : "Dark theme";
    themeBtn.setAttribute("aria-pressed", current === "dark" ? "true" : "false");
  };

  syncThemeButton();

  const STACK_SNIPPETS = {
    python: [
      "# Drop onto PyTorch, JAX, NVIDIA Warp (__dlpack__), xarray, or Arrow:",
      "import invaria",
      'rep = invaria.check("physics.thermal_conservation", q_in=inflow, q_out=outflow)',
      'rep.to_physdeck_trace("failure_trace.json")  # or print(rep.to_physdeck_permalink())',
    ].join("\n"),
    jbeam: [
      "// 1. Drag any .jbeam vehicle file directly onto this browser window (Deck 7), or",
      "// 2. Gate 2000 Hz coupled Verlet stability & >35 Hz FFB rattle headless in CI:",
      'rep = invaria.check("physics.jbeam_2000hz_stability", dt_s=0.0005, nodes=nodes, beams=beams)',
      "assert not rep.verdict.is_blocking, rep.to_physdeck_permalink()",
    ].join("\n"),
    vulkan: [
      '// C11 / C++20 (#include "vericore.h") or Rust (0 crates.io deps, 57 Lean 4 theorems):',
      "use vericore::gpu_alloc::{ResourceKind, SubAllocator};",
      "let mut heap = SubAllocator::new(16 * 1024 * 1024, dev_limits.buffer_image_granularity)?;",
      "let tex = heap.alloc(size, align, ResourceKind::Optimal)?; // Or drop JSON trace here",
    ].join("\n"),
    ci: [
      "# Emit a zero-server visual replay URL inside GitHub Actions / PR comments:",
      'import base64, json; trace = {"schema": "physdeck.trace.v1", "source": "ci", "version": "1.1.0",',
      '  "title": "Rollout drift", "gateName": "sim.energy", "verdict": "FAIL", "summary": "Drift > 1e-3",',
      '  "frames": [{"step": 0, "label": "t=0", "values": [1.0, 1.04], "reference": [1.0, 1.0]}]}',
      'b64 = base64.urlsafe_b64encode(json.dumps(trace).encode()).decode().rstrip("=")',
      'print(f"https://zuhalsicimkaradavut.com/physdeck/#trace={b64}")',
    ].join("\n"),
  } as const;

  let activeStackKey: keyof typeof STACK_SNIPPETS = "python";
  const renderStackSnippet = (): void => {
    integrationSnippetEl.textContent = STACK_SNIPPETS[activeStackKey];
    for (const btn of stackTabBtns) {
      const isSelected = btn.dataset.stack === activeStackKey;
      btn.classList.toggle("active", isSelected);
      btn.setAttribute("aria-selected", isSelected ? "true" : "false");
    }
  };
  renderStackSnippet();

  for (const btn of stackTabBtns) {
    btn.addEventListener("click", () => {
      const key = btn.dataset.stack;
      if (key === "python" || key === "jbeam" || key === "vulkan" || key === "ci") {
        activeStackKey = key;
        renderStackSnippet();
      }
    });
  }

  copyStackBtn.addEventListener("click", () => {
    const text = integrationSnippetEl.textContent;
    if ("clipboard" in navigator && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(text).then(
        () => {
          toastEl.textContent = "Integration snippet copied";
        },
        () => {
          toastEl.textContent = "Copy failed";
        },
      );
    }
  });

  themeBtn.addEventListener("click", () => {
    const nextTheme = resolveEffectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = nextTheme;
    try {
      window.localStorage.setItem("theme", nextTheme);
    } catch {
      // Ignore storage access restrictions in private contexts.
    }
    syncThemeButton();
  });

  const syncPlayButtonLabel = (): void => {
    playBtn.textContent = isRunning ? "Pause" : "Resume";
  };

  const showToast = (msg: string): void => {
    toastEl.textContent = msg;
    window.setTimeout(() => {
      if (toastEl.textContent === msg) {
        toastEl.textContent = "";
      }
    }, 3000);
  };

  const syncUrlHash = (): void => {
    const hash = encodePermalinkHash(
      activeDeck.id,
      activeSeed,
      activeParams,
      activeTraceB64 ?? undefined,
    );
    window.history.replaceState(null, "", hash);
  };

  const renderMetricsDom = (): void => {
    const metrics = activeDeck.getMetrics(activeState, activeParams);
    metricsEl.classList.toggle("metrics-six", metrics.length >= 6);
    metricsEl.innerHTML = metrics
      .map(
        (m) => `
        <div class="metric-card status-${m.status}">
          <div class="metric-label">${escapeHtml(m.label)}</div>
          <div class="metric-value">${escapeHtml(m.value)}</div>
        </div>
      `,
      )
      .join("");
  };

  const rebuildControls = (): void => {
    controlsList.innerHTML = "";
    for (const ctrl of activeDeck.controls) {
      const wrap = document.createElement("div");
      wrap.className = "control-item";

      if (ctrl.kind === "slider") {
        const current =
          typeof activeParams[ctrl.key] === "number"
            ? (activeParams[ctrl.key] as number)
            : ctrl.min;
        const unitSuffix = ctrl.unit ? ` ${ctrl.unit}` : "";
        const labelRow = document.createElement("div");
        labelRow.className = "control-label-row";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = ctrl.label;
        const valSpan = document.createElement("span");
        valSpan.className = "control-val";
        valSpan.textContent = `${formatSliderValue(current, ctrl.step)}${unitSuffix}`;
        labelRow.append(nameSpan, valSpan);

        const input = document.createElement("input");
        input.type = "range";
        input.min = String(ctrl.min);
        input.max = String(ctrl.max);
        input.step = String(ctrl.step);
        input.value = String(current);
        input.dataset.paramKey = ctrl.key;
        input.addEventListener("input", () => {
          const v = Number(input.value);
          activeParams[ctrl.key] = v;
          valSpan.textContent = `${formatSliderValue(v, ctrl.step)}${unitSuffix}`;
          syncUrlHash();
          if (!isRunning) {
            activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
            renderMetricsDom();
          }
        });

        wrap.append(labelRow, input);
      } else if (ctrl.kind === "select") {
        const current =
          typeof activeParams[ctrl.key] === "string"
            ? (activeParams[ctrl.key] as string)
            : (ctrl.options[0]?.value ?? "");
        const labelRow = document.createElement("div");
        labelRow.className = "control-label-row";
        labelRow.textContent = ctrl.label;

        const select = document.createElement("select");
        select.dataset.paramKey = ctrl.key;
        for (const opt of ctrl.options) {
          const o = document.createElement("option");
          o.value = opt.value;
          o.textContent = opt.label;
          o.selected = opt.value === current;
          select.appendChild(o);
        }
        select.addEventListener("change", () => {
          activeParams[ctrl.key] = select.value;
          if (activeDeck.id === "trace-inspector" && ctrl.key === "traceSource") {
            activeTraceB64 = null;
            activeExternalParsed = null;
          }
          syncUrlHash();
          if (!isRunning) {
            activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
            renderMetricsDom();
          }
        });
        wrap.append(labelRow, select);
      } else {
        const current = Boolean(activeParams[ctrl.key]);
        const label = document.createElement("label");
        label.className = "control-label-row";
        const span = document.createElement("span");
        span.textContent = ctrl.label;
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = current;
        cb.dataset.paramKey = ctrl.key;
        cb.addEventListener("change", () => {
          activeParams[ctrl.key] = cb.checked;
          syncUrlHash();
          if (!isRunning) {
            activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
            renderMetricsDom();
          }
        });
        label.append(span, cb);
        wrap.appendChild(label);
      }

      controlsList.appendChild(wrap);
    }
  };

  const rebuildDeckUi = (): void => {
    tabsEl.innerHTML = "";
    for (const deck of ALL_DECKS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `deck-tab${deck.id === activeDeck.id ? " active" : ""}`;
      btn.textContent = deck.shortLabel;
      btn.addEventListener("click", () => {
        switchDeck(deck.id);
      });
      tabsEl.appendChild(btn);
    }

    titleEl.textContent = `${activeDeck.title} (${activeDeck.domain})`;
    summaryEl.textContent = activeDeck.summary;
    guideHowEl.textContent = activeDeck.quickGuide.howToPlay;
    guideWatchEl.textContent = activeDeck.quickGuide.whatToWatch;
    const pair = resolveCrossSuitePair(activeDeck.id, activeExternalParsed, activeParams);
    const crossPills = [
      `<a class="repo-pill repo-pill-suite" href="https://zuhalsicimkaradavut.com/vericore/#domain=${escapeHtml(pair.vericoreDomain)}" target="_blank" rel="noopener noreferrer">Lean 4 &amp; Rust in VeriCore</a>`,
      `<a class="repo-pill repo-pill-suite" href="https://zuhalsicimkaradavut.com/invaria/#gate=${escapeHtml(pair.invariaGate)}" target="_blank" rel="noopener noreferrer">Python check in Invaria</a>`,
    ].join("");
    reposEl.innerHTML =
      crossPills +
      activeDeck.unifiedRepos
        .map(
          (r) =>
            `<a class="repo-pill" href="${escapeHtml(repoUrl(r))}" target="_blank" rel="noopener noreferrer">${escapeHtml(r)}</a>`,
        )
        .join("");

    invariantEl.textContent = `Governing relation: ${activeDeck.invariantFormula}`;
    wgslEl.textContent = activeDeck.wgslComputeSource.trim();
    seedInput.value = String(activeSeed);

    actionsRow.innerHTML = "";
    actionsBlock.style.display = activeDeck.actions.length > 0 ? "block" : "none";
    for (const action of activeDeck.actions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn";
      btn.textContent = action.label;
      btn.dataset.actionId = action.id;
      btn.addEventListener("click", () => {
        const wasAutoPaused = activeDeck.isAutoPaused?.(activeState) === true;
        activeDeck.applyAction?.(activeState, action.id, activeParams);
        if (
          activeDeck.id === "trace-inspector" &&
          !(activeState as TraceInspectorState).hasExternalTrace
        ) {
          activeTraceB64 = null;
          activeExternalParsed = null;
        }
        if (wasAutoPaused && activeDeck.isAutoPaused?.(activeState) !== true && !isRunning) {
          isRunning = true;
          syncPlayButtonLabel();
        }
        rebuildControls();
        syncUrlHash();
        activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
        renderMetricsDom();
      });
      actionsRow.appendChild(btn);
    }

    presetsRow.innerHTML = "";
    for (const preset of activeDeck.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn";
      btn.textContent = preset.label;
      btn.dataset.presetId = preset.id;
      btn.addEventListener("click", () => {
        activeTraceB64 = null;
        activeExternalParsed = null;
        activeParams = { ...activeDeck.defaultParams(), ...preset.params };
        activeState = activeDeck.createState(activeSeed, activeParams);
        stepCount = 0;
        stepBadge.textContent = "Step 0";
        rebuildControls();
        syncUrlHash();
        activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
        renderMetricsDom();
      });
      presetsRow.appendChild(btn);
    }

    rebuildControls();
    renderMetricsDom();
  };

  const switchDeck = (id: DeckId): void => {
    isPointerDown = false;
    activeTraceB64 = null;
    activeExternalParsed = null;
    activeDeck = getDeckById(id);
    activeParams = { ...activeDeck.defaultParams() };
    activeState = activeDeck.createState(activeSeed, activeParams);
    stepCount = 0;
    stepBadge.textContent = "Step 0";
    syncUrlHash();
    rebuildDeckUi();
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
  };

  const loadParsedTraceIntoInspector = (
    parsed: TraceParseSuccess,
    preferredB64?: string,
  ): boolean => {
    isPointerDown = false;
    const preserveShowRepaired =
      activeDeck.id === "trace-inspector"
        ? boolParam(activeParams, "showRepaired", true)
        : true;
    activeDeck = getDeckById("trace-inspector");
    activeParams = {
      ...activeDeck.defaultParams(),
      showRepaired: preserveShowRepaired,
    };
    activeState = activeDeck.createState(activeSeed, activeParams);
    applyParsedTraceToInspectorState(activeState as TraceInspectorState, parsed);
    activeExternalParsed = parsed;

    const candidateB64 = preferredB64 ?? encodeTracePermalinkParam(parsed.compactJson);
    if (
      candidateB64 !== null &&
      encodePermalinkHash("trace-inspector", activeSeed, activeParams, candidateB64).includes(
        "trace=",
      )
    ) {
      activeTraceB64 = candidateB64;
    } else {
      activeTraceB64 = null;
    }

    stepCount = 0;
    stepBadge.textContent = "Step 0";
    syncUrlHash();
    rebuildDeckUi();
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    return activeTraceB64 !== null;
  };

  const ingestExternalTraceText = (rawText: string): void => {
    const parsed = parseTraceInput(rawText);
    if (!parsed.ok) {
      showToast(`Invalid trace JSON: ${parsed.error}`);
      return;
    }
    const inUrl = loadParsedTraceIntoInspector(parsed);
    showToast(
      inUrl
        ? "Trace loaded into Deck 7"
        : "Trace loaded locally (permalink omitted above 8 KB)",
    );
  };

  const togglePlayPause = (): void => {
    if (!isRunning && activeDeck.isAutoPaused?.(activeState) === true) {
      activeDeck.clearAutoPause?.(activeState);
    }
    isRunning = !isRunning;
    syncPlayButtonLabel();
  };

  const triggerSingleStep = (): void => {
    if (activeDeck.isAutoPaused?.(activeState) === true) {
      activeDeck.clearAutoPause?.(activeState);
    }
    activeDeck.step(activeState, activeParams, 1);
    stepCount += 1;
    stepBadge.textContent = `Step ${stepCount}`;
    if (activeDeck.isAutoPaused?.(activeState) === true) {
      isRunning = false;
      syncPlayButtonLabel();
    }
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    renderMetricsDom();
  };

  const triggerReset = (): void => {
    isPointerDown = false;
    activeState = activeDeck.createState(activeSeed, activeParams);
    if (activeDeck.id === "trace-inspector" && activeExternalParsed !== null) {
      applyParsedTraceToInspectorState(
        activeState as TraceInspectorState,
        activeExternalParsed,
      );
    }
    stepCount = 0;
    stepBadge.textContent = "Step 0";
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    renderMetricsDom();
  };

  playBtn.addEventListener("click", () => {
    togglePlayPause();
  });

  stepBtn.addEventListener("click", () => {
    triggerSingleStep();
  });

  resetBtn.addEventListener("click", () => {
    triggerReset();
  });

  seedInput.addEventListener("change", () => {
    const parsed = Number(seedInput.value);
    if (Number.isFinite(parsed) && parsed > 0 && (parsed >>> 0) > 0) {
      activeSeed = parsed >>> 0;
      seedInput.value = String(activeSeed);
      activeState = activeDeck.createState(activeSeed, activeParams);
      if (activeDeck.id === "trace-inspector" && activeExternalParsed !== null) {
        applyParsedTraceToInspectorState(
          activeState as TraceInspectorState,
          activeExternalParsed,
        );
      }
      stepCount = 0;
      stepBadge.textContent = "Step 0";
      syncUrlHash();
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      renderMetricsDom();
    } else {
      seedInput.value = String(activeSeed);
    }
  });

  shareBtn.addEventListener("click", () => {
    syncUrlHash();
    const url = window.location.href;
    if ("clipboard" in navigator && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(url).then(
        () => {
          showToast("Permalink copied to clipboard");
        },
        () => {
          showToast(`Permalink ready: ${window.location.hash}`);
        },
      );
    } else {
      showToast(`Permalink ready: ${window.location.hash}`);
    }
  });

  loadTraceBtn.addEventListener("click", () => {
    traceFileInput.click();
  });

  traceFileInput.addEventListener("change", () => {
    const selected = traceFileInput.files?.[0];
    traceFileInput.value = "";
    if (selected === undefined) {
      return;
    }
    void readBlobText(selected).then(
      (txt) => {
        ingestExternalTraceText(txt);
      },
      () => {
        showToast("Unable to read selected trace file");
      },
    );
  });

  const onDragOver = (ev: DragEvent): void => {
    ev.preventDefault();
    studioShell.classList.add("drag-over");
  };
  const onDragLeave = (ev: DragEvent): void => {
    const next = ev.relatedTarget;
    if (next === null || !(next instanceof Node) || !root.contains(next)) {
      studioShell.classList.remove("drag-over");
    }
  };
  const onDrop = (ev: DragEvent): void => {
    ev.preventDefault();
    studioShell.classList.remove("drag-over");
    const droppedFile = ev.dataTransfer?.files[0];
    if (droppedFile !== undefined) {
      void readBlobText(droppedFile).then(
        (txt) => {
          ingestExternalTraceText(txt);
        },
        () => {
          showToast("Unable to read dropped trace file");
        },
      );
      return;
    }
    const rawJson =
      ev.dataTransfer?.getData("application/json") ??
      ev.dataTransfer?.getData("text/plain") ??
      "";
    if (rawJson.trim().length > 0) {
      ingestExternalTraceText(rawJson);
    }
  };

  root.addEventListener("dragenter", onDragOver);
  root.addEventListener("dragover", onDragOver);
  root.addEventListener("dragleave", onDragLeave);
  root.addEventListener("drop", onDrop);

  exportBtn.addEventListener("click", () => {
    const activeTrace =
      activeDeck.id === "trace-inspector"
        ? getInspectorActiveTrace(activeState as TraceInspectorState, activeParams)
        : undefined;
    const snapshot = buildPhysDeckExportSnapshot({
      deckId: activeDeck.id,
      title: activeDeck.title,
      seed: activeSeed,
      stepCount,
      params: activeParams,
      metrics: activeDeck.getMetrics(activeState, activeParams),
      ...(activeTrace !== undefined ? { activeTrace } : {}),
    });
    const jsonText = JSON.stringify(snapshot, null, 2);

    const isJsdom =
      typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
    let downloaded = false;
    if (!isJsdom && typeof URL.createObjectURL === "function") {
      try {
        const blob = new Blob([jsonText], {
          type: "application/json",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `physdeck-${activeDeck.id}-seed${activeSeed}.json`;
        a.click();
        URL.revokeObjectURL(url);
        downloaded = true;
      } catch {
        downloaded = false;
      }
    }

    if ("clipboard" in navigator && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(jsonText).then(
        () => {
          showToast("JSON telemetry downloaded & copied");
        },
        () => {
          showToast(downloaded ? "JSON telemetry downloaded" : "JSON export failed");
        },
      );
    } else {
      showToast("JSON telemetry downloaded");
    }
  });

  const dispatchPointer = (ev: PointerEvent, pressed: boolean): void => {
    if (!activeDeck.handlePointer) {
      return;
    }
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    const nx = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
    const ny = Math.min(1, Math.max(0, (ev.clientY - rect.top) / rect.height));
    activeDeck.handlePointer(activeState, nx, ny, pressed, activeParams);
    if (!isRunning) {
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      if (pressed) {
        renderMetricsDom();
      }
    }
  };

  canvas.addEventListener("pointerdown", (ev) => {
    isPointerDown = true;
    if (typeof canvas.setPointerCapture === "function") {
      try {
        canvas.setPointerCapture(ev.pointerId);
      } catch {
        // Ignore synthetic or cancelled pointer capture errors.
      }
    }
    dispatchPointer(ev, true);
  });
  canvas.addEventListener("pointermove", (ev) => {
    dispatchPointer(ev, isPointerDown);
  });
  const endPointerInteraction = (ev: PointerEvent): void => {
    if (!isPointerDown) {
      return;
    }
    isPointerDown = false;
    dispatchPointer(ev, false);
  };
  canvas.addEventListener("pointerup", endPointerInteraction);
  canvas.addEventListener("pointercancel", endPointerInteraction);
  canvas.addEventListener("lostpointercapture", endPointerInteraction);

  const onKeyDown = (ev: KeyboardEvent): void => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) {
      return;
    }
    const target = ev.target instanceof HTMLElement ? ev.target : null;
    const tag = target?.tagName ?? "";
    if (
      tag === "INPUT" ||
      tag === "SELECT" ||
      tag === "TEXTAREA" ||
      target?.isContentEditable === true
    ) {
      return;
    }

    if (ev.code === "Space" || ev.key === " ") {
      if (tag === "SUMMARY" || tag === "A" || tag === "BUTTON") {
        return;
      }
      ev.preventDefault();
      togglePlayPause();
      return;
    }

    if (ev.key === "s" || ev.key === "S") {
      ev.preventDefault();
      triggerSingleStep();
      return;
    }

    if (ev.key === "r" || ev.key === "R") {
      ev.preventDefault();
      triggerReset();
      return;
    }

    if (ev.key >= "1" && ev.key <= "7") {
      const idx = Number(ev.key) - 1;
      const deck = ALL_DECKS[idx];
      if (deck !== undefined) {
        ev.preventDefault();
        switchDeck(deck.id);
      }
    }
  };

  let deferredInstallPrompt: BeforeInstallPromptEvent | null = null;
  const onBeforeInstallPrompt = (ev: Event): void => {
    ev.preventDefault();
    deferredInstallPrompt = ev as BeforeInstallPromptEvent;
    installBtn.hidden = false;
  };
  const onAppInstalled = (): void => {
    deferredInstallPrompt = null;
    installBtn.hidden = true;
    showToast("Offline app installed");
  };
  installBtn.addEventListener("click", () => {
    const promptEvent = deferredInstallPrompt;
    if (!promptEvent) {
      return;
    }
    deferredInstallPrompt = null;
    installBtn.hidden = true;
    void promptEvent.prompt();
  });
  window.addEventListener("beforeinstallprompt", onBeforeInstallPrompt);
  window.addEventListener("appinstalled", onAppInstalled);

  const isJsdomRuntime =
    typeof navigator !== "undefined" && navigator.userAgent.toLowerCase().includes("jsdom");
  if (!isJsdomRuntime && "serviceWorker" in navigator && window.self === window.top) {
    void navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => undefined);
  }

  window.addEventListener("keydown", onKeyDown);

  void probeWebGpuAndCompileShaders(ALL_DECKS.map((d) => d.wgslComputeSource)).then(
    (report) => {
      if (!disposed) {
        gpuBadge.textContent = report.modeLabel;
        gpuBadge.title = report.adapterLabel;
      }
    },
  );

  if (initial.traceParam !== undefined) {
    const startupParsed = decodeTracePermalinkParam(initial.traceParam);
    if (startupParsed.ok) {
      loadParsedTraceIntoInspector(
        startupParsed,
        initial.traceParam.length <= MAX_PERMALINK_HASH_CHARS
          ? initial.traceParam
          : undefined,
      );
    } else {
      activeTraceB64 = null;
      syncUrlHash();
      rebuildDeckUi();
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      showToast("Invalid trace permalink ignored");
    }
  } else {
    rebuildDeckUi();
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
  }

  let lastFrameTs = performance.now();
  let smoothedComputeMs = 0.6;
  let smoothedFrameInterval = 16.67;
  let lastHudUpdateTs = 0;

  const tick = (now: number): void => {
    if (disposed) {
      return;
    }
    const dtFrame = Math.max(1, now - lastFrameTs);
    lastFrameTs = now;
    smoothedFrameInterval = smoothedFrameInterval * 0.9 + dtFrame * 0.1;

    if (isRunning) {
      const t0 = performance.now();
      activeDeck.step(activeState, activeParams, 1);
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      const elapsed = performance.now() - t0;
      smoothedComputeMs = smoothedComputeMs * 0.88 + elapsed * 0.12;
      stepCount += 1;

      if (activeDeck.isAutoPaused?.(activeState) === true) {
        isRunning = false;
        syncPlayButtonLabel();
        renderMetricsDom();
        showToast("Auto-paused at t = 0: initial microstate restored");
      }
    }

    if (now - lastHudUpdateTs > 120) {
      lastHudUpdateTs = now;
      const fps = Math.min(120, Math.round(1000 / smoothedFrameInterval));
      fpsBadge.textContent = `${fps} FPS | ${smoothedComputeMs.toFixed(2)} ms/step`;
      stepBadge.textContent = `Step ${stepCount}`;
      renderMetricsDom();
    }

    rafId = window.requestAnimationFrame(tick);
  };

  rafId = window.requestAnimationFrame(tick);

  return {
    dispose(): void {
      disposed = true;
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("beforeinstallprompt", onBeforeInstallPrompt);
      window.removeEventListener("appinstalled", onAppInstalled);
      root.removeEventListener("dragenter", onDragOver);
      root.removeEventListener("dragover", onDragOver);
      root.removeEventListener("dragleave", onDragLeave);
      root.removeEventListener("drop", onDrop);
    },
  };
}

const appRoot = document.querySelector<HTMLElement>("#app");
if (appRoot) {
  bootstrapStudio(appRoot);
}
