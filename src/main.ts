import "./styles.css";
import { decodePermalinkHash, encodePermalinkHash } from "./core/permalink.ts";
import type { DeckId, DeckParams, SimulationDeck } from "./core/types.ts";
import { probeWebGpuAndCompileShaders } from "./core/webgpu.ts";
import { ALL_DECKS, getDeckById } from "./decks/index.ts";

function repoUrl(repoLabel: string): string {
  if (repoLabel.startsWith("Scientia-finita/")) {
    return `https://github.com/${repoLabel}`;
  }
  return `https://github.com/zuhalsicim/${repoLabel}`;
}

function bootstrapStudio(root: HTMLElement): void {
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
  let activeParams: DeckParams = { ...initial.params };
  let activeState: unknown = activeDeck.createState(activeSeed, activeParams);
  let isRunning = true;
  let stepCount = 0;
  let isPointerDown = false;

  root.innerHTML = `
    <div class="studio-shell">
      <header class="topbar">
        <div class="brand">
          <h1>PhysDeck</h1>
          <span>Interactive WebGPU &amp; Scientific Simulation Studio (12 Unified Repositories)</span>
        </div>
        <div class="hud-strip">
          <span id="gpu-badge" class="badge badge-gpu">Probing WebGPU...</span>
          <span id="fps-badge" class="badge">60 FPS | 0.0 ms</span>
          <span id="step-badge" class="badge">Step 0</span>
          <button id="share-btn" class="btn btn-primary" type="button">Copy Permalink</button>
          <button id="export-btn" class="btn" type="button">Export JSON</button>
        </div>
      </header>
      <nav id="deck-tabs" class="deck-tabs" aria-label="Simulation Decks"></nav>
      <main class="workspace">
        <section class="stage-column">
          <div class="stage-header">
            <h2 id="deck-title"></h2>
            <p id="deck-summary"></p>
            <div id="deck-repos" class="repo-pills"></div>
          </div>
          <div class="canvas-card">
            <canvas id="sim-canvas" class="sim-canvas" width="960" height="540"></canvas>
          </div>
          <div id="metrics-grid" class="metrics-grid"></div>
          <details class="inspector-card" open>
            <summary>Mathematical Invariant &amp; WebGPU WGSL Compute Kernel</summary>
            <div id="invariant-formula" class="invariant-line"></div>
            <pre id="wgsl-source" class="wgsl-pre"></pre>
          </details>
        </section>
        <aside class="sidebar">
          <div>
            <p class="section-title">Transport &amp; Deterministic Seed</p>
            <div class="transport-row">
              <button id="play-btn" class="btn btn-primary" type="button">Pause</button>
              <button id="step-btn" class="btn" type="button">Step +1</button>
              <button id="reset-btn" class="btn" type="button">Reset</button>
              <input id="seed-input" class="seed-input" type="number" min="1" max="4294967295" aria-label="Random Seed" style="width: 96px;" />
            </div>
          </div>
          <div id="actions-block">
            <p class="section-title">Interactive Deck Actions</p>
            <div id="actions-row" class="action-row"></div>
          </div>
          <div id="presets-block">
            <p class="section-title">Benchmark Presets</p>
            <div id="presets-row" class="preset-row"></div>
          </div>
          <div>
            <p class="section-title">Physical &amp; Solver Parameters</p>
            <div id="controls-list" class="controls-list"></div>
          </div>
          <div id="toast-msg" class="toast" role="status" aria-live="polite"></div>
        </aside>
      </main>
    </div>
  `;

  const gpuBadge = root.querySelector<HTMLElement>("#gpu-badge");
  const fpsBadge = root.querySelector<HTMLElement>("#fps-badge");
  const stepBadge = root.querySelector<HTMLElement>("#step-badge");
  const tabsEl = root.querySelector<HTMLElement>("#deck-tabs");
  const titleEl = root.querySelector<HTMLElement>("#deck-title");
  const summaryEl = root.querySelector<HTMLElement>("#deck-summary");
  const reposEl = root.querySelector<HTMLElement>("#deck-repos");
  const canvas = root.querySelector<HTMLCanvasElement>("#sim-canvas");
  const metricsEl = root.querySelector<HTMLElement>("#metrics-grid");
  const invariantEl = root.querySelector<HTMLElement>("#invariant-formula");
  const wgslEl = root.querySelector<HTMLElement>("#wgsl-source");
  const playBtn = root.querySelector<HTMLButtonElement>("#play-btn");
  const stepBtn = root.querySelector<HTMLButtonElement>("#step-btn");
  const resetBtn = root.querySelector<HTMLButtonElement>("#reset-btn");
  const seedInput = root.querySelector<HTMLInputElement>("#seed-input");
  const actionsBlock = root.querySelector<HTMLElement>("#actions-block");
  const actionsRow = root.querySelector<HTMLElement>("#actions-row");
  const presetsRow = root.querySelector<HTMLElement>("#presets-row");
  const controlsList = root.querySelector<HTMLElement>("#controls-list");
  const shareBtn = root.querySelector<HTMLButtonElement>("#share-btn");
  const exportBtn = root.querySelector<HTMLButtonElement>("#export-btn");
  const toastEl = root.querySelector<HTMLElement>("#toast-msg");

  if (
    !gpuBadge ||
    !fpsBadge ||
    !stepBadge ||
    !tabsEl ||
    !titleEl ||
    !summaryEl ||
    !reposEl ||
    !canvas ||
    !metricsEl ||
    !invariantEl ||
    !wgslEl ||
    !playBtn ||
    !stepBtn ||
    !resetBtn ||
    !seedInput ||
    !actionsBlock ||
    !actionsRow ||
    !presetsRow ||
    !controlsList ||
    !shareBtn ||
    !exportBtn ||
    !toastEl
  ) {
    throw new Error("Studio DOM initialization incomplete.");
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas2D context unavailable.");
  }

  const showToast = (msg: string): void => {
    toastEl.textContent = msg;
    window.setTimeout(() => {
      if (toastEl.textContent === msg) {
        toastEl.textContent = "";
      }
    }, 2600);
  };

  const syncUrlHash = (): void => {
    const hash = encodePermalinkHash(activeDeck.id, activeSeed, activeParams);
    window.history.replaceState(null, "", hash);
  };

  const renderMetricsDom = (): void => {
    const metrics = activeDeck.getMetrics(activeState, activeParams);
    metricsEl.innerHTML = metrics
      .map(
        (m) => `
        <div class="metric-card status-${m.status}">
          <div class="metric-label">${m.label}</div>
          <div class="metric-value">${m.value}</div>
        </div>
      `,
      )
      .join("");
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
    reposEl.innerHTML = activeDeck.unifiedRepos
      .map(
        (r) =>
          `<a class="repo-pill" href="${repoUrl(r)}" target="_blank" rel="noopener noreferrer">${r}</a>`,
      )
      .join("");

    invariantEl.textContent = `Invariant: ${activeDeck.invariantFormula}`;
    wgslEl.textContent = activeDeck.wgslComputeSource.trim();
    seedInput.value = String(activeSeed);

    actionsRow.innerHTML = "";
    actionsBlock.style.display = activeDeck.actions.length > 0 ? "block" : "none";
    for (const action of activeDeck.actions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn";
      btn.textContent = action.label;
      btn.addEventListener("click", () => {
        activeDeck.applyAction?.(activeState, action.id, activeParams);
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
      btn.addEventListener("click", () => {
        activeParams = { ...activeDeck.defaultParams(), ...preset.params };
        activeState = activeDeck.createState(activeSeed, activeParams);
        stepCount = 0;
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
        valSpan.textContent = `${current}${unitSuffix}`;
        labelRow.append(nameSpan, valSpan);

        const input = document.createElement("input");
        input.type = "range";
        input.min = String(ctrl.min);
        input.max = String(ctrl.max);
        input.step = String(ctrl.step);
        input.value = String(current);
        input.addEventListener("input", () => {
          const v = Number(input.value);
          activeParams[ctrl.key] = v;
          valSpan.textContent = `${v}${unitSuffix}`;
          syncUrlHash();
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
        for (const opt of ctrl.options) {
          const o = document.createElement("option");
          o.value = opt.value;
          o.textContent = opt.label;
          o.selected = opt.value === current;
          select.appendChild(o);
        }
        select.addEventListener("change", () => {
          activeParams[ctrl.key] = select.value;
          syncUrlHash();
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
        cb.addEventListener("change", () => {
          activeParams[ctrl.key] = cb.checked;
          syncUrlHash();
        });
        label.append(span, cb);
        wrap.appendChild(label);
      }

      controlsList.appendChild(wrap);
    }
  };

  const switchDeck = (id: DeckId): void => {
    activeDeck = getDeckById(id);
    activeParams = { ...activeDeck.defaultParams() };
    activeState = activeDeck.createState(activeSeed, activeParams);
    stepCount = 0;
    syncUrlHash();
    rebuildDeckUi();
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
  };

  playBtn.addEventListener("click", () => {
    isRunning = !isRunning;
    playBtn.textContent = isRunning ? "Pause" : "Resume";
  });

  stepBtn.addEventListener("click", () => {
    activeDeck.step(activeState, activeParams, 1);
    stepCount += 1;
    stepBadge.textContent = `Step ${stepCount}`;
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    renderMetricsDom();
  });

  resetBtn.addEventListener("click", () => {
    activeState = activeDeck.createState(activeSeed, activeParams);
    stepCount = 0;
    stepBadge.textContent = "Step 0";
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    renderMetricsDom();
  });

  seedInput.addEventListener("change", () => {
    const parsed = Number(seedInput.value);
    if (Number.isFinite(parsed) && parsed > 0) {
      activeSeed = parsed >>> 0;
      activeState = activeDeck.createState(activeSeed, activeParams);
      stepCount = 0;
      syncUrlHash();
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      renderMetricsDom();
    }
  });

  shareBtn.addEventListener("click", () => {
    syncUrlHash();
    const url = window.location.href;
    if ("clipboard" in navigator) {
      void navigator.clipboard.writeText(url).then(
        () => {
          showToast("Permalink copied to clipboard.");
        },
        () => {
          showToast(window.location.hash);
        },
      );
    } else {
      showToast(window.location.hash);
    }
  });

  exportBtn.addEventListener("click", () => {
    const snapshot = {
      studio: "PhysDeck",
      version: "0.1.0",
      deckId: activeDeck.id,
      title: activeDeck.title,
      seed: activeSeed,
      stepCount,
      params: activeParams,
      metrics: activeDeck.getMetrics(activeState, activeParams),
      exportedAt: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `physdeck-${activeDeck.id}-seed${activeSeed}.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported deterministic JSON telemetry.");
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
      renderMetricsDom();
    }
  };

  canvas.addEventListener("pointerdown", (ev) => {
    isPointerDown = true;
    canvas.setPointerCapture(ev.pointerId);
    dispatchPointer(ev, true);
  });
  canvas.addEventListener("pointermove", (ev) => {
    if (isPointerDown) {
      dispatchPointer(ev, true);
    }
  });
  canvas.addEventListener("pointerup", (ev) => {
    isPointerDown = false;
    dispatchPointer(ev, false);
  });

  void probeWebGpuAndCompileShaders(ALL_DECKS.map((d) => d.wgslComputeSource)).then(
    (report) => {
      gpuBadge.textContent = report.modeLabel;
      gpuBadge.title = report.adapterLabel;
    },
  );

  rebuildDeckUi();
  activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);

  let lastFrameTs = performance.now();
  let smoothedComputeMs = 0.6;
  let smoothedFrameInterval = 16.67;
  let lastHudUpdateTs = 0;

  const tick = (now: number): void => {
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
    }

    if (now - lastHudUpdateTs > 120) {
      lastHudUpdateTs = now;
      const fps = Math.min(120, Math.round(1000 / smoothedFrameInterval));
      fpsBadge.textContent = `${fps} FPS | ${smoothedComputeMs.toFixed(2)} ms/step`;
      stepBadge.textContent = `Step ${stepCount}`;
      renderMetricsDom();
    }

    window.requestAnimationFrame(tick);
  };

  window.requestAnimationFrame(tick);
}

const appRoot = document.querySelector<HTMLElement>("#app");
if (appRoot) {
  bootstrapStudio(appRoot);
}
