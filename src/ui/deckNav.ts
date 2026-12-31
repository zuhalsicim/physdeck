// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type {
  DeckControl,
  DeckId,
  DeckMetric,
  DeckParams,
  SimulationDeck,
} from "../types.ts";
import { escapeHtml } from "./crossSuiteLinks.ts";

export function sanitizeParamsForControls(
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

export function formatSliderValue(value: number, step: number): string {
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

export function renderDeckTabs(
  tabsEl: HTMLElement,
  decks: readonly SimulationDeck[],
  activeDeckId: DeckId,
  onSelectDeck: (id: DeckId) => void,
): void {
  tabsEl.innerHTML = "";
  for (const deck of decks) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `deck-tab${deck.id === activeDeckId ? " active" : ""}`;
    btn.textContent = deck.shortLabel;
    btn.addEventListener("click", () => {
      onSelectDeck(deck.id);
    });
    tabsEl.appendChild(btn);
  }
}

export function renderMetricsCards(
  metricsEl: HTMLElement,
  metrics: readonly DeckMetric[],
): void {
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
}

export function renderParameterControls(args: {
  readonly controlsList: HTMLElement;
  readonly controls: readonly DeckControl[];
  readonly activeParams: DeckParams;
  readonly onParamMutated: (key: string, value: number | string | boolean) => void;
}): void {
  const { controlsList, controls, activeParams, onParamMutated } = args;
  controlsList.innerHTML = "";

  for (const ctrl of controls) {
    const wrap = document.createElement("div");
    wrap.className = "control-item";
    const fieldId = `deck-param-${ctrl.key}`;

    if (ctrl.kind === "slider") {
      const current =
        typeof activeParams[ctrl.key] === "number"
          ? (activeParams[ctrl.key] as number)
          : ctrl.min;
      const unitSuffix = ctrl.unit ? ` ${ctrl.unit}` : "";
      const labelRow = document.createElement("div");
      labelRow.className = "control-label-row";
      const nameLabel = document.createElement("label");
      nameLabel.htmlFor = fieldId;
      nameLabel.textContent = ctrl.label;
      const valSpan = document.createElement("span");
      valSpan.className = "control-val";
      valSpan.textContent = `${formatSliderValue(current, ctrl.step)}${unitSuffix}`;
      labelRow.append(nameLabel, valSpan);

      const input = document.createElement("input");
      input.id = fieldId;
      input.type = "range";
      input.min = String(ctrl.min);
      input.max = String(ctrl.max);
      input.step = String(ctrl.step);
      input.value = String(current);
      input.dataset.paramKey = ctrl.key;
      input.addEventListener("input", () => {
        const v = Number(input.value);
        valSpan.textContent = `${formatSliderValue(v, ctrl.step)}${unitSuffix}`;
        onParamMutated(ctrl.key, v);
      });

      wrap.append(labelRow, input);
    } else if (ctrl.kind === "select") {
      const current =
        typeof activeParams[ctrl.key] === "string"
          ? (activeParams[ctrl.key] as string)
          : (ctrl.options[0]?.value ?? "");
      const labelRow = document.createElement("label");
      labelRow.className = "control-label-row";
      labelRow.htmlFor = fieldId;
      labelRow.textContent = ctrl.label;

      const select = document.createElement("select");
      select.id = fieldId;
      select.dataset.paramKey = ctrl.key;
      for (const opt of ctrl.options) {
        const o = document.createElement("option");
        o.value = opt.value;
        o.textContent = opt.label;
        o.selected = opt.value === current;
        select.appendChild(o);
      }
      select.addEventListener("change", () => {
        onParamMutated(ctrl.key, select.value);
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
        onParamMutated(ctrl.key, cb.checked);
      });
      label.append(span, cb);
      wrap.appendChild(label);
    }

    controlsList.appendChild(wrap);
  }
}
