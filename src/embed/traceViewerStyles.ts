// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const TRACE_VIEWER_SHADOW_CSS = `
:host {
  display: block;
  box-sizing: border-box;
  --pd-bg: #faf8f5;
  --pd-card: #ffffff;
  --pd-subtle: #f3f1ec;
  --pd-ink: #18181b;
  --pd-muted: #52525b;
  --pd-border: #e4e4e7;
  --pd-teal: #0f766e;
  --pd-teal-soft: #f0fdfa;
  --pd-red: #c83e2b;
  --pd-red-soft: #fef2f2;
  --pd-amber: #b45309;
  --pd-amber-soft: #fffbeb;
  --pd-font-sans: Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
  --pd-font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-family: var(--pd-font-sans);
  color: var(--pd-ink);
}

:host([theme="dark"]) {
  --pd-bg: #0f1114;
  --pd-card: #15181e;
  --pd-subtle: #1c2028;
  --pd-ink: #e8e6e1;
  --pd-muted: #a1a6b0;
  --pd-border: #2a2e35;
  --pd-teal: #5eead4;
  --pd-teal-soft: rgba(94, 234, 212, 0.12);
  --pd-red: #ff8a75;
  --pd-red-soft: rgba(255, 138, 117, 0.12);
  --pd-amber: #f0b35c;
  --pd-amber-soft: rgba(240, 179, 92, 0.12);
}

@media (prefers-color-scheme: dark) {
  :host(:not([theme="light"])) {
    --pd-bg: #0f1114;
    --pd-card: #15181e;
    --pd-subtle: #1c2028;
    --pd-ink: #e8e6e1;
    --pd-muted: #a1a6b0;
    --pd-border: #2a2e35;
    --pd-teal: #5eead4;
    --pd-teal-soft: rgba(94, 234, 212, 0.12);
    --pd-red: #ff8a75;
    --pd-red-soft: rgba(255, 138, 117, 0.12);
    --pd-amber: #f0b35c;
    --pd-amber-soft: rgba(240, 179, 92, 0.12);
  }
}

.viewer-card {
  background: var(--pd-card);
  border: 1px solid var(--pd-border);
  border-top: 2px solid var(--pd-teal);
  border-radius: 4px;
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.viewer-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 10px;
}

.viewer-title {
  margin: 0;
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--pd-ink);
}

.viewer-meta {
  font-family: var(--pd-font-mono);
  font-size: 0.74rem;
  color: var(--pd-muted);
}

.verdict-pill {
  font-family: var(--pd-font-mono);
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 3px;
  border: 1px solid var(--pd-border);
}

.verdict-PASS {
  color: var(--pd-teal);
  background: var(--pd-teal-soft);
  border-color: var(--pd-teal);
}

.verdict-FAIL {
  color: var(--pd-red);
  background: var(--pd-red-soft);
  border-color: var(--pd-red);
}

.verdict-HOLD,
.verdict-INSUFFICIENT_POWER {
  color: var(--pd-amber);
  background: var(--pd-amber-soft);
  border-color: var(--pd-amber);
}

.viewer-canvas-wrap {
  background: #06090f;
  border: 1px solid var(--pd-border);
  border-radius: 3px;
  overflow: hidden;
}

.viewer-canvas {
  display: block;
  width: 100%;
  height: auto;
  aspect-ratio: 16 / 9;
}

.viewer-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  font-family: var(--pd-font-mono);
  font-size: 0.75rem;
}

.viewer-btn {
  appearance: none;
  font-family: var(--pd-font-sans);
  font-size: 0.75rem;
  font-weight: 600;
  padding: 4px 10px;
  border-radius: 3px;
  border: 1px solid var(--pd-border);
  background: var(--pd-bg);
  color: var(--pd-ink);
  cursor: pointer;
}

.viewer-btn:hover {
  border-color: var(--pd-teal);
  background: var(--pd-teal-soft);
}

.viewer-scrubber {
  flex: 1 1 140px;
  accent-color: var(--pd-teal);
  cursor: pointer;
}

.viewer-toggle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  color: var(--pd-ink);
}

.viewer-toggle input {
  accent-color: var(--pd-teal);
}

.viewer-metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 6px;
}

.viewer-metric {
  background: var(--pd-subtle);
  border: 1px solid var(--pd-border);
  border-left: 3px solid var(--pd-teal);
  border-radius: 3px;
  padding: 5px 8px;
}

.viewer-metric.status-warn {
  border-left-color: var(--pd-amber);
  background: var(--pd-amber-soft);
}

.viewer-metric.status-alarm {
  border-left-color: var(--pd-red);
  background: var(--pd-red-soft);
}

.viewer-metric-label {
  font-size: 0.69rem;
  font-weight: 600;
  color: var(--pd-muted);
}

.viewer-metric-value {
  font-family: var(--pd-font-mono);
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--pd-ink);
}

.viewer-error {
  font-family: var(--pd-font-mono);
  font-size: 0.76rem;
  color: var(--pd-red);
  background: var(--pd-red-soft);
  border: 1px solid var(--pd-red);
  border-radius: 3px;
  padding: 6px 9px;
}

.viewer-error[hidden] {
  display: none;
}
`;
