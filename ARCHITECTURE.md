# PhysDeck Architecture (`v1.2.0`)

PhysDeck separates pure numerical solvers, untrusted trace parsers, WGSL compute shaders, Canvas2D field renderers, and DOM controllers into isolated layers. Every solver and parser runs headlessly in Node.js (`>= 24`) with zero browser globals, while the interactive studio and `<physdeck-trace-viewer>` Custom Element mount those same deterministic engines in the browser.

## Dataflow Overview

```mermaid
flowchart LR
  Inputs["URL Hash (#deck, #seed, #trace) or Dropped File (.json, .jbeam)"] --> Parsers["src/parsers (Schema, SJSON .jbeam, Vulkan Ops, Base64url)"]
  Math["src/math (Mulberry32 PRNG, Radix-2 2D FFT, Gershgorin, IEEE-754 ULP)"] --> Solvers["src/solvers (7 Zero-DOM Deterministic Reference Solvers)"]
  Parsers --> Solvers
  Shaders["src/shaders (7 .wgsl Kernels + WebGPU Validator)"] --> Decks["src/decks (7 Thin Deck Controllers)"]
  Solvers --> Decks
  Render["src/render (Canvas2D Field Plotters, Color Maps, HiDPI Sizing)"] --> Decks
  Decks --> Studio["src/ui + src/main.ts (Interactive Browser Studio & PWA)"]
  Parsers --> Embed["src/embed (<physdeck-trace-viewer> Shadow DOM Custom Element)"]
  Render --> Embed
```

## Subsystem Directory Map

| Directory | Responsibility | DOM Dependency |
| :--- | :--- | :--- |
| `src/types.ts` | Shared `SimulationDeck`, control, metric, and frozen `DeckId` slug contracts | None |
| `src/math/` | Deterministic Mulberry32 PRNG, scalar/ULP/FNV-1a helpers, 1D/2D unitary Cooley-Tukey FFT, explicit Verlet Gershgorin bounds | None |
| `src/shaders/` | Seven standalone `.wgsl` compute kernels, TypeScript shader registry (`SHADER_REGISTRY`), and `probeWebGpuAndCompileShaders()` | Optional `navigator.gpu` |
| `src/parsers/` | `physdeck.trace.v1` validator, BeamNG `.jbeam` JSON/SJSON tokenizer and 2000 Hz repair pass, Vulkan `bufferImageGranularity` replay parser, built-in trace presets, `#trace=<base64url>` codec | None |
| `src/solvers/` | Seven deterministic CPU physics and systems solvers (`windTunnel`, `automataGas`, `jbeamFfb`, `vramSuballoc`, `waveTomography`, `float32Fleet`, `coupledFrame`) | None |
| `src/render/` | Canvas2D heatmaps, streamlines, oscilloscopes, spectrum plotters, color maps, Retina HiDPI sizing, and WebGPU capability probe re-exports | `CanvasRenderingContext2D` |
| `src/decks/` | Thin `SimulationDeck` descriptors wiring `solvers/`, `shaders/`, and `render/` | `CanvasRenderingContext2D` |
| `src/ui/` | Studio shell template, deck tabs, keyboard shortcuts, drag-and-drop trace loader, theme toggle, PWA install prompt, and cross-suite links (`VeriCore` and `Invaria`) | Browser DOM |
| `src/styles/` | Design tokens (`tokens.css`), shell layout (`layout.css`), sidebar controls (`controls.css`), and deck stage (`decks.css`) | CSS |
| `src/embed/` | Zero-dependency `<physdeck-trace-viewer>` Custom Element encapsulated inside Shadow DOM | Browser Custom Elements (safe Node stub) |
| `src/index.ts` | Headless library and Web Component barrel exported via `package.json` `"exports"` | None at import time |
| `src/main.ts` | `<150`-line web studio entrypoint importing `src/styles.css`, registering `<physdeck-trace-viewer>`, and mounting `#app` | Browser DOM |

## Adding a New Solver and Deck

1. **Pure Solver (`src/solvers/`):** Implement `createState(seed, params)` and `step(state, params, substeps)` using `DeterministicRng` from `src/math/prng.ts` and typed `Float32Array` / `Float64Array` / `Uint32Array` buffers. Keep the solver free of `window` and `document` references.
2. **WGSL Compute Kernel (`src/shaders/`):** Add the `.wgsl` file with the 2-line Apache-2.0 SPDX header, export its string constant in `src/shaders/`, and register its entry points in `SHADER_REGISTRY`. `tests/shaders/shaderRegistry.test.ts` enforces byte-for-byte parity between `.wgsl` files on disk and `SHADER_REGISTRY`.
3. **Renderer (`src/render/`):** Add a pure `render(ctx, width, height, state, params)` routine targeting a `960 x 540` logical coordinate frame.
4. **Deck Controller (`src/decks/`) & Mirrored Test (`tests/solvers/`):** Wire metadata, controls, presets, and `getMetrics()` in `src/decks/`, register the deck in `ALL_DECKS`, and add a matching `tests/solvers/<name>.test.ts` file plus a benchmark entry in `benchmarks/bench_solvers.ts`.

## `physdeck.trace.v1` and `<physdeck-trace-viewer>`

`parseTraceInput(rawText)` in `src/parsers/traceValidator.ts` auto-detects three input formats without throwing uncaught exceptions on malformed payloads:

1. **`physdeck.trace.v1` JSON envelopes** emitted by Python `invaria`, Rust/C `vericore`, CI scripts, or PhysDeck's `Export JSON` button (`schema`, `source`, `version`, `gateName`, `verdict`, `summary`, `frames`, optional `metrics`).
2. **Raw BeamNG `.jbeam` JSON or SJSON-subset vehicle files** (supporting `//` and `/* */` comments, unquoted keys, modifier rows, optional commas, and `FLT_MAX`), computing nodal Gershgorin ratios $r_i = \Delta t^2 \sum_j (2 k_{ij} / m_i)$ against a conservative 2000 Hz audit bound ($r_i \le 2.0$, stricter than the explicit Verlet limit $r_i < 4$; see README Scope and Limits) alongside repaired spoke stiffnesses.
3. **Vulkan GPU sub-allocator operation traces** (`capacity`, `granularity`, `ops`), comparing naive 256-byte linear/optimal placement against a two-sided `bufferImageGranularity` page guard.

Payloads whose compact UTF-8 base64url representation fits within 8 KB encode into `#trace=<base64url>` URL hashes for zero-server CI failure permalinks. Any application or documentation page can also render traces inline by calling `registerPhysDeckTraceViewer()` from `physdeck/embed` and placing `<physdeck-trace-viewer>` with a `preset`, `trace`, or `<script type="application/json">` child.
