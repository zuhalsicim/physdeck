// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { TraceParseSuccess } from "../parsers/traceTypes.ts";
import type { DeckId, DeckParams } from "../types.ts";

export function escapeHtml(raw: string): string {
  return raw
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function repoUrl(repoLabel: string): string {
  if (repoLabel === "float32-explorable") {
    return "https://zuhalsicimkaradavut.com/float32/";
  }
  if (repoLabel.startsWith("Scientia-finita/")) {
    return `https://github.com/${repoLabel}`;
  }
  return `https://github.com/zuhalsicim/${repoLabel}`;
}

export interface CrossSuitePair {
  readonly vericoreDomain: string;
  readonly invariaGate: string;
}

export function resolveCrossSuitePair(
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

export function renderRepoAndSuitePills(
  deckId: DeckId,
  unifiedRepos: readonly string[],
  externalParsed: TraceParseSuccess | null,
  params: DeckParams,
): string {
  const pair = resolveCrossSuitePair(deckId, externalParsed, params);
  const crossPills = [
    `<a class="repo-pill repo-pill-suite" href="https://zuhalsicimkaradavut.com/vericore/#domain=${escapeHtml(pair.vericoreDomain)}" target="_blank" rel="noopener noreferrer">Lean 4 &amp; Rust in VeriCore</a>`,
    `<a class="repo-pill repo-pill-suite" href="https://zuhalsicimkaradavut.com/invaria/#gate=${escapeHtml(pair.invariaGate)}" target="_blank" rel="noopener noreferrer">Python check in Invaria</a>`,
  ].join("");
  const repoLinks = unifiedRepos
    .map(
      (r) =>
        `<a class="repo-pill" href="${escapeHtml(repoUrl(r))}" target="_blank" rel="noopener noreferrer">${escapeHtml(r)}</a>`,
    )
    .join("");
  return crossPills + repoLinks;
}

export const STACK_SNIPPETS = {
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
    'import base64, json; trace = {"schema": "physdeck.trace.v1", "source": "ci", "version": "1.2.0",',
    '  "title": "Rollout drift", "gateName": "sim.energy", "verdict": "FAIL", "summary": "Drift > 1e-3",',
    '  "frames": [{"step": 0, "label": "t=0", "values": [1.0, 1.04], "reference": [1.0, 1.0]}]}',
    'b64 = base64.urlsafe_b64encode(json.dumps(trace).encode()).decode().rstrip("=")',
    'print(f"https://zuhalsicimkaradavut.com/physdeck/#trace={b64}")',
  ].join("\n"),
} as const;

export type StackSnippetKey = keyof typeof STACK_SNIPPETS;

export function bindStackIntegrationTabs(
  snippetEl: HTMLElement,
  tabBtns: NodeListOf<HTMLButtonElement>,
  copyBtn: HTMLButtonElement,
  toastEl: HTMLElement,
): void {
  let activeKey: StackSnippetKey = "python";
  const syncView = (): void => {
    snippetEl.textContent = STACK_SNIPPETS[activeKey];
    for (const btn of tabBtns) {
      const isSelected = btn.dataset.stack === activeKey;
      btn.classList.toggle("active", isSelected);
      btn.setAttribute("aria-selected", isSelected ? "true" : "false");
    }
  };
  syncView();

  for (const btn of tabBtns) {
    btn.addEventListener("click", () => {
      const key = btn.dataset.stack;
      if (key === "python" || key === "jbeam" || key === "vulkan" || key === "ci") {
        activeKey = key;
        syncView();
      }
    });
  }

  copyBtn.addEventListener("click", () => {
    const text = snippetEl.textContent;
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
}
