// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const STUDIO_SHELL_HTML = `
  <div class="studio-shell">
    <header class="topbar">
      <div class="topbar-nav">
        <nav class="breadcrumb" aria-label="Breadcrumb and external links">
          <a href="https://zuhalsicimkaradavut.com/" target="_blank" rel="noopener noreferrer">Zuhal Karadavut</a>
          <span class="nav-sep" aria-hidden="true">/</span>
          <span class="nav-current">PhysDeck</span>
          <span class="nav-sep" aria-hidden="true">&middot;</span>
          <a href="https://zuhalsicimkaradavut.com/cv/" target="_blank" rel="noopener noreferrer">CV</a>
          <span class="nav-sep" aria-hidden="true">&middot;</span>
          <a href="https://github.com/zuhalsicim/physdeck" target="_blank" rel="noopener noreferrer">GitHub</a>
          <span class="nav-sep" aria-hidden="true">&middot;</span>
          <a href="https://huggingface.co/spaces/ZuhalSicim/physdeck" target="_blank" rel="noopener noreferrer">Hugging Face Space</a>
        </nav>
        <div class="topbar-controls">
          <button id="install-btn" class="btn btn-quiet" type="button" hidden>Install offline app</button>
          <button id="theme-btn" class="btn btn-quiet" type="button">Dark theme</button>
        </div>
      </div>
      <div class="topbar-main">
        <div class="brand-group">
          <h1>Seven simulations you can inspect one step at a time</h1>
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
            <div class="integration-tabs" role="group" aria-label="Target stack">
              <button type="button" class="integration-tab active" data-stack="python">Python / PyTorch / JAX / Warp</button>
              <button type="button" class="integration-tab" data-stack="jbeam">BeamNG / Sim-Racing (.jbeam)</button>
              <button type="button" class="integration-tab" data-stack="vulkan">Vulkan / Rust / C++20</button>
              <button type="button" class="integration-tab" data-stack="ci">CI PR Permalink (#trace=)</button>
            </div>
            <button id="copy-stack-btn" class="btn btn-quiet" type="button">Copy snippet</button>
          </div>
          <pre id="integration-snippet" class="integration-pre" tabindex="0"></pre>
        </section>
        <details class="inspector-card">
          <summary>Governing equation &amp; WGSL kernel (compiled, not dispatched)</summary>
          <div id="invariant-formula" class="invariant-line"></div>
          <pre id="wgsl-source" class="wgsl-pre"></pre>
        </details>
      </div>
    </main>
  </div>
`;

function requireEl<T extends Element>(
  root: ParentNode,
  selector: string,
  ctor: abstract new () => T,
): T {
  const el = root.querySelector(selector);
  if (!(el instanceof ctor)) {
    throw new Error(`PhysDeck DOM initialization missing ${selector}.`);
  }
  return el;
}

export interface StudioDomRefs {
  readonly studioShell: HTMLElement;
  readonly installBtn: HTMLButtonElement;
  readonly themeBtn: HTMLButtonElement;
  readonly gpuBadge: HTMLElement;
  readonly fpsBadge: HTMLElement;
  readonly stepBadge: HTMLElement;
  readonly tabsEl: HTMLElement;
  readonly titleEl: HTMLElement;
  readonly summaryEl: HTMLElement;
  readonly reposEl: HTMLElement;
  readonly guideHowEl: HTMLElement;
  readonly guideWatchEl: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  readonly ctx: CanvasRenderingContext2D;
  readonly metricsEl: HTMLElement;
  readonly invariantEl: HTMLElement;
  readonly wgslEl: HTMLElement;
  readonly integrationSnippetEl: HTMLElement;
  readonly copyStackBtn: HTMLButtonElement;
  readonly stackTabBtns: NodeListOf<HTMLButtonElement>;
  readonly playBtn: HTMLButtonElement;
  readonly stepBtn: HTMLButtonElement;
  readonly resetBtn: HTMLButtonElement;
  readonly seedInput: HTMLInputElement;
  readonly actionsBlock: HTMLElement;
  readonly actionsRow: HTMLElement;
  readonly presetsRow: HTMLElement;
  readonly controlsList: HTMLElement;
  readonly shareBtn: HTMLButtonElement;
  readonly loadTraceBtn: HTMLButtonElement;
  readonly traceFileInput: HTMLInputElement;
  readonly exportBtn: HTMLButtonElement;
  readonly toastEl: HTMLElement;
}

export function mountStudioDom(root: HTMLElement): StudioDomRefs {
  root.innerHTML = STUDIO_SHELL_HTML;
  const canvas = requireEl(root, "#sim-canvas", HTMLCanvasElement);
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas2D context unavailable.");
  }
  return {
    studioShell: requireEl(root, ".studio-shell", HTMLElement),
    installBtn: requireEl(root, "#install-btn", HTMLButtonElement),
    themeBtn: requireEl(root, "#theme-btn", HTMLButtonElement),
    gpuBadge: requireEl(root, "#gpu-badge", HTMLElement),
    fpsBadge: requireEl(root, "#fps-badge", HTMLElement),
    stepBadge: requireEl(root, "#step-badge", HTMLElement),
    tabsEl: requireEl(root, "#deck-tabs", HTMLElement),
    titleEl: requireEl(root, "#deck-title", HTMLElement),
    summaryEl: requireEl(root, "#deck-summary", HTMLElement),
    reposEl: requireEl(root, "#deck-repos", HTMLElement),
    guideHowEl: requireEl(root, "#guide-how", HTMLElement),
    guideWatchEl: requireEl(root, "#guide-watch", HTMLElement),
    canvas,
    ctx,
    metricsEl: requireEl(root, "#metrics-grid", HTMLElement),
    invariantEl: requireEl(root, "#invariant-formula", HTMLElement),
    wgslEl: requireEl(root, "#wgsl-source", HTMLElement),
    integrationSnippetEl: requireEl(root, "#integration-snippet", HTMLElement),
    copyStackBtn: requireEl(root, "#copy-stack-btn", HTMLButtonElement),
    stackTabBtns: root.querySelectorAll<HTMLButtonElement>(".integration-tab"),
    playBtn: requireEl(root, "#play-btn", HTMLButtonElement),
    stepBtn: requireEl(root, "#step-btn", HTMLButtonElement),
    resetBtn: requireEl(root, "#reset-btn", HTMLButtonElement),
    seedInput: requireEl(root, "#seed-input", HTMLInputElement),
    actionsBlock: requireEl(root, "#actions-block", HTMLElement),
    actionsRow: requireEl(root, "#actions-row", HTMLElement),
    presetsRow: requireEl(root, "#presets-row", HTMLElement),
    controlsList: requireEl(root, "#controls-list", HTMLElement),
    shareBtn: requireEl(root, "#share-btn", HTMLButtonElement),
    loadTraceBtn: requireEl(root, "#load-trace-btn", HTMLButtonElement),
    traceFileInput: requireEl(root, "#trace-file-input", HTMLInputElement),
    exportBtn: requireEl(root, "#export-btn", HTMLButtonElement),
    toastEl: requireEl(root, "#toast-msg", HTMLElement),
  };
}
