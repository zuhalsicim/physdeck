// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { clamp } from "../math/scalar.ts";
import { decodeTracePermalinkParam } from "../parsers/permalinkCodec.ts";
import { getBuiltinTrace } from "../parsers/tracePresets.ts";
import type {
  PhysDeckTraceV1,
  TraceParseResult,
  TraceParseSuccess,
} from "../parsers/traceTypes.ts";
import { parseTraceInput } from "../parsers/traceValidator.ts";
import { renderTraceParseResultCanvas } from "../render/traceInspectorRender.ts";
import type { DeckMetric } from "../types.ts";
import { TRACE_VIEWER_SHADOW_CSS } from "./traceViewerStyles.ts";

export const PHYSDECK_TRACE_VIEWER_TAG = "physdeck-trace-viewer";

class HeadlessElementFallback {
  public readonly isConnected = false;
}

const SafeHTMLElement: typeof HTMLElement =
  typeof HTMLElement !== "undefined"
    ? HTMLElement
    : (HeadlessElementFallback as unknown as typeof HTMLElement);

function parsePresetAttr(raw: string | null): TraceParseSuccess | null {
  if (
    raw === "pasteur-kink" ||
    raw === "zeroth-wedge" ||
    raw === "beamng-hub" ||
    raw === "traverse-aliasing"
  ) {
    return getBuiltinTrace(raw);
  }
  return null;
}

function parseFlexibleTraceString(raw: string): TraceParseResult {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return { ok: false, error: "Empty trace input" };
  }
  if (trimmed.startsWith("{") || trimmed.includes(":")) {
    return parseTraceInput(trimmed);
  }
  const cleanB64 = trimmed.startsWith("#trace=")
    ? trimmed.slice("#trace=".length)
    : trimmed.startsWith("trace=")
      ? trimmed.slice("trace=".length)
      : trimmed;
  const decoded = decodeTracePermalinkParam(cleanB64);
  if (decoded.ok) {
    return decoded;
  }
  return parseTraceInput(trimmed);
}

/**
 * Zero-dependency Shadow DOM Custom Element `<physdeck-trace-viewer>` for embedding
 * `physdeck.trace.v1` JSON, raw BeamNG `.jbeam` files, or Vulkan sub-allocator traces
 * with candidate-vs-repaired scrubbing inside any documentation page or dashboard.
 */
export class PhysDeckTraceViewerElement extends SafeHTMLElement {
  public static readonly observedAttributes: readonly string[] = [
    "trace",
    "preset",
    "show-repaired",
    "frame",
    "autoplay",
    "theme",
  ];

  private shadowMounted = false;
  private activeParsed: TraceParseSuccess | null = null;
  private lastError: string | null = null;
  private currentFrame = 0;
  private repairedVisible = true;
  private playing = false;
  private playTimerId: ReturnType<typeof setInterval> | null = null;

  private titleEl: HTMLElement | null = null;
  private metaEl: HTMLElement | null = null;
  private verdictEl: HTMLElement | null = null;
  private canvasEl: HTMLCanvasElement | null = null;
  private playBtnEl: HTMLButtonElement | null = null;
  private stepBtnEl: HTMLButtonElement | null = null;
  private scrubberEl: HTMLInputElement | null = null;
  private frameLabelEl: HTMLElement | null = null;
  private repairCheckboxEl: HTMLInputElement | null = null;
  private metricsGridEl: HTMLElement | null = null;
  private errorBoxEl: HTMLElement | null = null;

  public get parsedTrace(): TraceParseSuccess | null {
    return this.activeParsed;
  }

  public get errorMessage(): string | null {
    return this.lastError;
  }

  public get frameIndex(): number {
    return this.currentFrame;
  }

  public set frameIndex(value: number) {
    const maxIdx = Math.max(0, (this.activeParsed?.trace.frames.length ?? 1) - 1);
    this.currentFrame = clamp(Math.floor(value), 0, maxIdx);
    this.renderView();
    this.emitFrameChange();
  }

  public get showRepaired(): boolean {
    return this.repairedVisible;
  }

  public set showRepaired(value: boolean) {
    this.repairedVisible = value;
    if (this.repairCheckboxEl !== null) {
      this.repairCheckboxEl.checked = this.repairedVisible;
    }
    this.renderView();
    this.emitFrameChange();
  }

  public connectedCallback(): void {
    this.ensureShadowDom();
    this.syncFromAttributesAndContent();
    if (this.getAttribute("autoplay") === "true") {
      this.startPlayback();
    }
  }

  public disconnectedCallback(): void {
    this.stopPlayback();
  }

  public attributeChangedCallback(
    name: string,
    oldValue: string | null,
    newValue: string | null,
  ): void {
    if (oldValue === newValue || !this.shadowMounted) {
      return;
    }
    if (name === "show-repaired") {
      this.repairedVisible = newValue !== "false" && newValue !== "0";
      if (this.repairCheckboxEl !== null) {
        this.repairCheckboxEl.checked = this.repairedVisible;
      }
      this.renderView();
      return;
    }
    if (name === "frame") {
      const parsedIdx = Number(newValue ?? "0");
      if (Number.isFinite(parsedIdx)) {
        this.frameIndex = parsedIdx;
      }
      return;
    }
    if (name === "autoplay") {
      if (newValue === "true") {
        this.startPlayback();
      } else {
        this.stopPlayback();
      }
      return;
    }
    if (name === "trace" || name === "preset") {
      this.syncFromAttributesAndContent();
    }
  }

  public loadTrace(input: string | PhysDeckTraceV1): TraceParseResult {
    this.ensureShadowDom();
    const raw = typeof input === "string" ? input : JSON.stringify(input);
    const result = parseFlexibleTraceString(raw);
    if (result.ok) {
      this.applyLoadedTrace(result);
    } else {
      this.lastError = result.error;
      this.renderView();
    }
    return result;
  }

  public stepFrame(delta = 1): void {
    const count = this.activeParsed?.trace.frames.length ?? 0;
    if (count <= 0) {
      return;
    }
    this.currentFrame = (((this.currentFrame + Math.trunc(delta)) % count) + count) % count;
    this.renderView();
    this.emitFrameChange();
  }

  private applyLoadedTrace(parsed: TraceParseSuccess): void {
    this.activeParsed = parsed;
    this.lastError = null;
    const requestedFrame = Number(this.getAttribute("frame") ?? "0");
    const maxIdx = Math.max(0, parsed.trace.frames.length - 1);
    this.currentFrame = Number.isFinite(requestedFrame)
      ? clamp(Math.floor(requestedFrame), 0, maxIdx)
      : 0;
    this.renderView();
    if (typeof CustomEvent === "function") {
      this.dispatchEvent(
        new CustomEvent("physdeck-trace-load", {
          detail: parsed,
          bubbles: true,
          composed: true,
        }),
      );
    }
  }

  private emitFrameChange(): void {
    if (typeof CustomEvent === "function") {
      this.dispatchEvent(
        new CustomEvent("physdeck-frame-change", {
          detail: { frameIndex: this.currentFrame, showRepaired: this.repairedVisible },
          bubbles: true,
          composed: true,
        }),
      );
    }
  }

  private syncFromAttributesAndContent(): void {
    const repAttr = this.getAttribute("show-repaired");
    if (repAttr !== null) {
      this.repairedVisible = repAttr !== "false" && repAttr !== "0";
      if (this.repairCheckboxEl !== null) {
        this.repairCheckboxEl.checked = this.repairedVisible;
      }
    }

    const traceAttr = this.getAttribute("trace");
    if (traceAttr !== null && traceAttr.trim().length > 0) {
      this.loadTrace(traceAttr);
      return;
    }

    const presetParsed = parsePresetAttr(this.getAttribute("preset"));
    if (presetParsed !== null) {
      this.applyLoadedTrace(presetParsed);
      return;
    }

    const scriptChild = this.querySelector('script[type="application/json"]');
    const inlineText = (scriptChild?.textContent ?? this.textContent).trim();
    if (inlineText.length > 0) {
      this.loadTrace(inlineText);
      return;
    }

    const fallbackPreset = getBuiltinTrace("beamng-hub");
    if (fallbackPreset !== null) {
      this.applyLoadedTrace(fallbackPreset);
    }
  }

  private startPlayback(): void {
    if (this.playing) {
      return;
    }
    this.playing = true;
    if (this.playBtnEl !== null) {
      this.playBtnEl.textContent = "Pause";
    }
    this.playTimerId = setInterval(() => {
      this.stepFrame(1);
    }, 220);
  }

  private stopPlayback(): void {
    this.playing = false;
    if (this.playTimerId !== null) {
      clearInterval(this.playTimerId);
      this.playTimerId = null;
    }
    if (this.playBtnEl !== null) {
      this.playBtnEl.textContent = "Play";
    }
  }

  private ensureShadowDom(): void {
    if (this.shadowMounted) {
      return;
    }
    const shadow = this.shadowRoot ?? this.attachShadow({ mode: "open" });
    shadow.innerHTML = `
      <style>${TRACE_VIEWER_SHADOW_CSS}</style>
      <div class="viewer-card" part="card">
        <div class="viewer-head">
          <div>
            <h3 class="viewer-title" part="title">PhysDeck Trace Viewer</h3>
            <div class="viewer-meta" part="meta"></div>
          </div>
          <span class="verdict-pill" part="verdict">READY</span>
        </div>
        <div class="viewer-error" role="alert" hidden></div>
        <div class="viewer-canvas-wrap">
          <canvas class="viewer-canvas" width="960" height="540"></canvas>
        </div>
        <div class="viewer-toolbar">
          <button type="button" class="viewer-btn" data-role="play">Play</button>
          <button type="button" class="viewer-btn" data-role="step">Step +1</button>
          <input type="range" class="viewer-scrubber" min="0" max="0" step="1" value="0" aria-label="Trace frame scrubber" />
          <span data-role="frame-label">Frame 1 / 1</span>
          <label class="viewer-toggle">
            <input type="checkbox" data-role="repaired" checked />
            <span>Show repaired fallback</span>
          </label>
        </div>
        <div class="viewer-metrics" part="metrics"></div>
      </div>
    `;

    this.titleEl = shadow.querySelector<HTMLElement>(".viewer-title");
    this.metaEl = shadow.querySelector<HTMLElement>(".viewer-meta");
    this.verdictEl = shadow.querySelector<HTMLElement>(".verdict-pill");
    this.canvasEl = shadow.querySelector<HTMLCanvasElement>(".viewer-canvas");
    this.playBtnEl = shadow.querySelector<HTMLButtonElement>('button[data-role="play"]');
    this.stepBtnEl = shadow.querySelector<HTMLButtonElement>('button[data-role="step"]');
    this.scrubberEl = shadow.querySelector<HTMLInputElement>(".viewer-scrubber");
    this.frameLabelEl = shadow.querySelector<HTMLElement>('[data-role="frame-label"]');
    this.repairCheckboxEl = shadow.querySelector<HTMLInputElement>('input[data-role="repaired"]');
    this.metricsGridEl = shadow.querySelector<HTMLElement>(".viewer-metrics");
    this.errorBoxEl = shadow.querySelector<HTMLElement>(".viewer-error");

    this.playBtnEl?.addEventListener("click", () => {
      if (this.playing) {
        this.stopPlayback();
      } else {
        this.startPlayback();
      }
    });
    this.stepBtnEl?.addEventListener("click", () => {
      this.stopPlayback();
      this.stepFrame(1);
    });
    this.scrubberEl?.addEventListener("input", () => {
      this.stopPlayback();
      this.frameIndex = Number(this.scrubberEl?.value ?? "0");
    });
    this.repairCheckboxEl?.addEventListener("change", () => {
      this.showRepaired = Boolean(this.repairCheckboxEl?.checked);
    });

    this.shadowMounted = true;
  }

  private computeDisplayMetrics(parsed: TraceParseSuccess): readonly DeckMetric[] {
    const base = parsed.trace.metrics;
    if (base !== undefined && base.length > 0) {
      return this.repairedVisible
        ? [
            ...base.slice(0, 3),
            { label: "Repaired Fallback", value: "Active (Side-by-Side)", status: "ok" },
          ]
        : base;
    }
    const frame = parsed.trace.frames[this.currentFrame];
    return [
      {
        label: "Trace Verdict",
        value: `${parsed.trace.verdict} (${parsed.trace.source})`,
        status:
          parsed.trace.verdict === "PASS"
            ? "ok"
            : parsed.trace.verdict === "FAIL"
              ? "alarm"
              : "warn",
      },
      { label: "Gate", value: parsed.trace.gateName, status: "ok" },
      {
        label: "Frame Defect",
        value: (frame?.defect ?? 0).toFixed(4),
        status: (frame?.defect ?? 0) > 0 && !this.repairedVisible ? "alarm" : "ok",
      },
      {
        label: "Repaired Fallback",
        value: this.repairedVisible ? "Enabled" : "Hidden",
        status: this.repairedVisible ? "ok" : "warn",
      },
    ];
  }

  private renderView(): void {
    if (!this.shadowMounted) {
      return;
    }

    if (this.errorBoxEl !== null) {
      this.errorBoxEl.hidden = this.lastError === null;
      this.errorBoxEl.textContent =
        this.lastError !== null ? `Invalid trace input: ${this.lastError}` : "";
    }

    const parsed = this.activeParsed;
    if (parsed === null) {
      return;
    }

    const { trace } = parsed;
    const totalFrames = Math.max(1, trace.frames.length);
    const clampedIdx = clamp(this.currentFrame, 0, totalFrames - 1);
    const frame = trace.frames[clampedIdx];

    if (this.titleEl !== null) {
      this.titleEl.textContent = trace.title;
    }
    if (this.metaEl !== null) {
      this.metaEl.textContent = `${trace.source} · ${trace.gateName} · ${frame?.label ?? `Step ${clampedIdx}`}`;
    }
    if (this.verdictEl !== null) {
      this.verdictEl.textContent = trace.verdict;
      this.verdictEl.className = `verdict-pill verdict-${trace.verdict}`;
    }
    if (this.scrubberEl !== null) {
      this.scrubberEl.max = String(totalFrames - 1);
      this.scrubberEl.value = String(clampedIdx);
    }
    if (this.frameLabelEl !== null) {
      this.frameLabelEl.textContent = `Frame ${clampedIdx + 1} / ${totalFrames}`;
    }

    const ctx = this.canvasEl?.getContext("2d");
    if (this.canvasEl !== null && ctx !== null && ctx !== undefined) {
      renderTraceParseResultCanvas(
        ctx,
        this.canvasEl.width,
        this.canvasEl.height,
        parsed,
        clampedIdx,
        this.repairedVisible,
      );
    }

    if (this.metricsGridEl !== null) {
      this.metricsGridEl.innerHTML = "";
      for (const m of this.computeDisplayMetrics(parsed)) {
        const card = document.createElement("div");
        card.className = `viewer-metric status-${m.status}`;
        const label = document.createElement("div");
        label.className = "viewer-metric-label";
        label.textContent = m.label;
        const val = document.createElement("div");
        val.className = "viewer-metric-value";
        val.textContent = m.value;
        card.append(label, val);
        this.metricsGridEl.appendChild(card);
      }
    }
  }
}

export function registerPhysDeckTraceViewer(tagName = PHYSDECK_TRACE_VIEWER_TAG): void {
  if (typeof customElements === "undefined") {
    return;
  }
  if (!customElements.get(tagName)) {
    customElements.define(tagName, PhysDeckTraceViewerElement);
  }
}
