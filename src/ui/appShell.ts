// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { ALL_DECKS, getDeckById } from "../decks/index.ts";
import {
  applyParsedTraceToInspectorState,
  getInspectorActiveTrace,
  type TraceInspectorState,
} from "../decks/traceInspector.ts";
import {
  MAX_PERMALINK_HASH_CHARS,
  decodePermalinkHash,
  decodeTracePermalinkParam,
  encodePermalinkHash,
  encodeTracePermalinkParam,
} from "../parsers/permalinkCodec.ts";
import type { TraceParseSuccess } from "../parsers/traceTypes.ts";
import { parseTraceInput } from "../parsers/traceValidator.ts";
import { probeWebGpuAndCompileShaders } from "../render/webgpuProbe.ts";
import { boolParam, type DeckId, type DeckParams, type SimulationDeck } from "../types.ts";
import { bindStackIntegrationTabs, renderRepoAndSuitePills } from "./crossSuiteLinks.ts";
import {
  renderDeckTabs,
  renderMetricsCards,
  renderParameterControls,
  sanitizeParamsForControls,
} from "./deckNav.ts";
import { bindStudioKeyboardShortcuts } from "./keyboardShortcuts.ts";
import {
  applyStoredTheme,
  bindPwaInstallAndServiceWorker,
  bindThemeToggle,
} from "./pwaInstall.ts";
import { mountStudioDom } from "./studioTemplate.ts";
import { bindTraceFileAndDropzone, triggerTraceJsonExport } from "./traceDropzone.ts";

export interface StudioController {
  dispose(): void;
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

  const dom = mountStudioDom(root);
  const { canvas, ctx } = dom;

  bindThemeToggle(dom.themeBtn);
  bindStackIntegrationTabs(
    dom.integrationSnippetEl,
    dom.stackTabBtns,
    dom.copyStackBtn,
    dom.toastEl,
  );

  const syncPlayButtonLabel = (): void => {
    dom.playBtn.textContent = isRunning ? "Pause" : "Resume";
  };

  const showToast = (msg: string): void => {
    dom.toastEl.textContent = msg;
    window.setTimeout(() => {
      if (dom.toastEl.textContent === msg) {
        dom.toastEl.textContent = "";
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
    renderMetricsCards(dom.metricsEl, activeDeck.getMetrics(activeState, activeParams));
  };

  const rebuildControls = (): void => {
    renderParameterControls({
      controlsList: dom.controlsList,
      controls: activeDeck.controls,
      activeParams,
      onParamMutated: (key, value) => {
        activeParams[key] = value;
        if (activeDeck.id === "trace-inspector" && key === "traceSource") {
          activeTraceB64 = null;
          activeExternalParsed = null;
        }
        syncUrlHash();
        if (!isRunning) {
          activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
          renderMetricsDom();
        }
      },
    });
  };

  const switchDeck = (id: DeckId): void => {
    isPointerDown = false;
    activeTraceB64 = null;
    activeExternalParsed = null;
    activeDeck = getDeckById(id);
    activeParams = { ...activeDeck.defaultParams() };
    activeState = activeDeck.createState(activeSeed, activeParams);
    stepCount = 0;
    dom.stepBadge.textContent = "Step 0";
    syncUrlHash();
    rebuildDeckUi();
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
  };

  function rebuildDeckUi(): void {
    renderDeckTabs(dom.tabsEl, ALL_DECKS, activeDeck.id, switchDeck);
    dom.titleEl.textContent = `${activeDeck.title} (${activeDeck.domain})`;
    dom.summaryEl.textContent = activeDeck.summary;
    dom.guideHowEl.textContent = activeDeck.quickGuide.howToPlay;
    dom.guideWatchEl.textContent = activeDeck.quickGuide.whatToWatch;
    dom.reposEl.innerHTML = renderRepoAndSuitePills(
      activeDeck.id,
      activeDeck.unifiedRepos,
      activeExternalParsed,
      activeParams,
    );
    dom.invariantEl.textContent = `Governing relation: ${activeDeck.invariantFormula}`;
    dom.wgslEl.textContent = activeDeck.wgslComputeSource.trim();
    dom.seedInput.value = String(activeSeed);

    dom.actionsRow.innerHTML = "";
    dom.actionsBlock.style.display = activeDeck.actions.length > 0 ? "block" : "none";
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
      dom.actionsRow.appendChild(btn);
    }

    dom.presetsRow.innerHTML = "";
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
        dom.stepBadge.textContent = "Step 0";
        rebuildControls();
        syncUrlHash();
        activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
        renderMetricsDom();
      });
      dom.presetsRow.appendChild(btn);
    }

    rebuildControls();
    renderMetricsDom();
  }

  const loadParsedTraceIntoInspector = (
    parsed: TraceParseSuccess,
    preferredB64?: string,
  ): boolean => {
    isPointerDown = false;
    const preserveShowRepaired =
      activeDeck.id === "trace-inspector" ? boolParam(activeParams, "showRepaired", true) : true;
    activeDeck = getDeckById("trace-inspector");
    activeParams = { ...activeDeck.defaultParams(), showRepaired: preserveShowRepaired };
    activeState = activeDeck.createState(activeSeed, activeParams);
    applyParsedTraceToInspectorState(activeState as TraceInspectorState, parsed);
    activeExternalParsed = parsed;

    const candidateB64 = preferredB64 ?? encodeTracePermalinkParam(parsed.compactJson);
    const candidateHash =
      candidateB64 !== null
        ? encodePermalinkHash("trace-inspector", activeSeed, activeParams, candidateB64)
        : "";
    activeTraceB64 = candidateHash.includes("trace=") ? candidateB64 : null;

    stepCount = 0;
    dom.stepBadge.textContent = "Step 0";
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
      inUrl ? "Trace loaded into Deck 7" : "Trace loaded locally (permalink omitted above 8 KB)",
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
    dom.stepBadge.textContent = `Step ${stepCount}`;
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
      applyParsedTraceToInspectorState(activeState as TraceInspectorState, activeExternalParsed);
    }
    stepCount = 0;
    dom.stepBadge.textContent = "Step 0";
    activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
    renderMetricsDom();
  };

  dom.playBtn.addEventListener("click", togglePlayPause);
  dom.stepBtn.addEventListener("click", triggerSingleStep);
  dom.resetBtn.addEventListener("click", triggerReset);

  dom.seedInput.addEventListener("change", () => {
    const parsed = Number(dom.seedInput.value);
    if (Number.isFinite(parsed) && parsed > 0 && (parsed >>> 0) > 0) {
      activeSeed = parsed >>> 0;
      dom.seedInput.value = String(activeSeed);
      activeState = activeDeck.createState(activeSeed, activeParams);
      if (activeDeck.id === "trace-inspector" && activeExternalParsed !== null) {
        applyParsedTraceToInspectorState(activeState as TraceInspectorState, activeExternalParsed);
      }
      stepCount = 0;
      dom.stepBadge.textContent = "Step 0";
      syncUrlHash();
      activeDeck.render(ctx, canvas.width, canvas.height, activeState, activeParams);
      renderMetricsDom();
    } else {
      dom.seedInput.value = String(activeSeed);
    }
  });

  dom.shareBtn.addEventListener("click", () => {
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

  dom.exportBtn.addEventListener("click", () => {
    const activeTrace =
      activeDeck.id === "trace-inspector"
        ? getInspectorActiveTrace(activeState as TraceInspectorState, activeParams)
        : undefined;
    triggerTraceJsonExport({
      deckId: activeDeck.id,
      title: activeDeck.title,
      seed: activeSeed,
      stepCount,
      params: activeParams,
      metrics: activeDeck.getMetrics(activeState, activeParams),
      ...(activeTrace !== undefined ? { activeTrace } : {}),
      showToast,
    });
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

  const unbindDropzone = bindTraceFileAndDropzone({
    root,
    studioShell: dom.studioShell,
    loadTraceBtn: dom.loadTraceBtn,
    traceFileInput: dom.traceFileInput,
    onIngestTraceText: ingestExternalTraceText,
    showToast,
  });
  const unbindPwa = bindPwaInstallAndServiceWorker(dom.installBtn, showToast);
  const unbindKeys = bindStudioKeyboardShortcuts({
    decks: ALL_DECKS,
    onTogglePlayPause: togglePlayPause,
    onSingleStep: triggerSingleStep,
    onReset: triggerReset,
    onSelectDeck: switchDeck,
  });

  void probeWebGpuAndCompileShaders(ALL_DECKS.map((d) => d.wgslComputeSource)).then((report) => {
    if (!disposed) {
      dom.gpuBadge.textContent = report.modeLabel;
      dom.gpuBadge.title = report.adapterLabel;
    }
  });

  if (initial.traceParam !== undefined) {
    const startupParsed = decodeTracePermalinkParam(initial.traceParam);
    if (startupParsed.ok) {
      loadParsedTraceIntoInspector(
        startupParsed,
        initial.traceParam.length <= MAX_PERMALINK_HASH_CHARS ? initial.traceParam : undefined,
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
      dom.fpsBadge.textContent = `${fps} FPS | ${smoothedComputeMs.toFixed(2)} ms/step`;
      dom.stepBadge.textContent = `Step ${stepCount}`;
      renderMetricsDom();
    }

    rafId = window.requestAnimationFrame(tick);
  };

  rafId = window.requestAnimationFrame(tick);

  return {
    dispose(): void {
      disposed = true;
      window.cancelAnimationFrame(rafId);
      unbindKeys();
      unbindPwa();
      unbindDropzone();
    },
  };
}
