# PhysDeck (`v1.2.0`)

<p>
  <a href="https://github.com/zuhalsicim/physdeck/releases/latest"><img src="https://img.shields.io/github/v/release/zuhalsicim/physdeck" alt="Latest Release"></a>
  <a href="https://zuhalsicimkaradavut.com/physdeck/"><img src="https://img.shields.io/badge/Live%20Demo-physdeck-1d4ed8" alt="Live Demo"></a>
  <a href="https://huggingface.co/spaces/ZuhalSicim/physdeck"><img src="https://img.shields.io/badge/Hugging_Face-Space-yellow" alt="Hugging Face Space"></a>
  <a href="https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-1B6B73.svg" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://zuhalsicimkaradavut.com/physdeck/"><img src="docs/physdeck-hero.png" alt="PhysDeck v1.2.0: Interactive WebGPU and CPU physics and precision trace studio" width="100%"></a>
</p>

PhysDeck is an interactive browser studio, headless TypeScript solver and parser library, and `<physdeck-trace-viewer>` Web Component for inspecting physical and systems invariants in real time. It ships seven WGSL compute kernels next to deterministic CPU solvers; the kernels are only compile-checked through WebGPU, while every simulation step runs on the CPU solvers, so simulation failures from CI, `.jbeam` vehicle files, and Vulkan sub-allocator traces replay side-by-side against their repaired fallbacks without a backend server.

- **Live Web Studio (0-second open):** [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/)
- **Hugging Face Space:** [https://huggingface.co/spaces/ZuhalSicim/physdeck](https://huggingface.co/spaces/ZuhalSicim/physdeck)
- **Offline PWA & Attested Static Bundle:** [`physdeck-v1.2.0-web-dist.zip`](https://github.com/zuhalsicim/physdeck/releases/tag/v1.2.0) (installable offline PWA with `SHA256SUMS.txt` and GitHub build provenance attestation)
- **Headless Library & Web Component:** Import `physdeck/solvers`, `physdeck/parsers`, `physdeck/shaders`, `physdeck/math`, or `physdeck/embed` directly in Node.js `>= 24` or browser apps ([`ARCHITECTURE.md`](./ARCHITECTURE.md))
- **Companion Verification Libraries:** Formal Lean 4 and zero-unsafe Rust proofs in [VeriCore](https://zuhalsicimkaradavut.com/vericore/) and Python runtime invariant gates in [Invaria](https://zuhalsicimkaradavut.com/invaria/)

---

## What It Is For

1. **Game Physics `2000 Hz` `.jbeam` Hub Stability and Direct-Drive FFB Rattle:** Drag raw BeamNG `.jbeam` JSON or SJSON files onto Deck 7 (or audit them headlessly in CI) to catch multi-spoke wheel-hub assemblies whose pairwise beam ratios pass (`r_pair < 2.0`) while coupled nodal Gershgorin ratios exceed the `2000 Hz` audit bound (`r_i > 2.0`, a conservative threshold; see Scope and Limits), and inspect `> 35 Hz` steering tie-rod rattle on a `500 Hz` Hann-windowed FFT spectrum.
2. **Vulkan `4 KB` `bufferImageGranularity` Allocator Tracing:** Replay linear (`VkBuffer`) and optimal-tiled (`VkImage`) allocation logs to isolate `4 KB` and `64 KB` page-aliasing collisions between naive `256 B` sub-allocators and two-sided granularity guards across a `16 MB` (`4,096`-page) arena.
3. **Zero-Server CI Visual Failure Replay (`invaria` and `vericore`):** When a Python `invaria` conservation check or a Rust/C `vericore` invariant fails in GitHub Actions, the test log prints a self-contained `https://zuhalsicimkaradavut.com/physdeck/#trace=<base64url>` permalink that opens directly into candidate-vs-repaired scrubbing in any reviewer's browser.
4. **Inverse-Problem Overfitting and Mixed-Precision Stagnation Diagnostics:** Test sparse-angle Radon tomography against the Morozov discrepancy noise floor (`||A x - b||_2 >= tau * sqrt(M) * sigma`) and measure IEEE-754 `float32` sub-half-ULP update loss on `288.15 K` atmospheric stencils alongside shifted-anomaly `float32` state representations.

---

## How PhysDeck Compares to Existing Tools

| Capability | Scalar `pytest` / `cargo test` Assertions | Static Matplotlib / Jupyter Plots | RenderDoc / Vulkan Memory Visualizer | Desktop Simulation GUIs (ParaView, BeamNG Editor) | PhysDeck (`v1.2.0`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Zero-install browser replay from a CI URL (`#trace=`)** | Text traceback only | Requires notebook server or image artifacts | Requires local desktop binary and capture file | Requires multi-GB desktop install | Opens instantaneously from URL hash or offline PWA |
| **Candidate vs. repaired side-by-side scrubbing** | Manual print comparison | Static multi-subplot script per failure | Single capture state inspection | Manual reload between candidate configs | Built-in live toggle across all trace formats |
| **Embeddable Shadow DOM `<physdeck-trace-viewer>`** | No | Static exported PNG/SVG | No | No | Drop-in Custom Element with zero runtime deps |
| **Headless deterministic Node.js solver & parser API** | Language-native test runner | Python kernel required | Offline CLI capture tools | Heavy native runtime | Native Node `>= 24` TypeScript modules |
| **Full 3D production mesh / hardware GPU driver capture** | Depends on bindings | Offline post-processing | Full hardware Vulkan/D3D12 frame capture | Full 3D vehicle & continuum solvers | Scoped to 2D lattices and reduced-order diagnostic graphs |

---

## Drop Into Your Codebase in 3 Lines

### 1. Headless TypeScript Parser or Solver (`Node.js >= 24`)

```ts
import fs from "node:fs";
import { parseTraceInput } from "./src/parsers/index.ts";

const audit = parseTraceInput(fs.readFileSync("covet_suspension_F.jbeam", "utf8"));
if (audit.ok && audit.jbeamOverlay) console.log(audit.jbeamOverlay.unstableNodeCount, audit.trace.verdict);
```

### 2. Embed `<physdeck-trace-viewer>` in Any Docs Page or Dashboard

```html
<script type="module">
  import { registerPhysDeckTraceViewer } from "./src/embed/index.ts";
  registerPhysDeckTraceViewer();
</script>
<physdeck-trace-viewer preset="traverse-aliasing" show-repaired="true"></physdeck-trace-viewer>
```

### 3. Emit a Zero-Server `#trace=<base64url>` Permalink from CI

```python
import base64, json
trace = {"schema": "physdeck.trace.v1", "source": "ci", "version": "1.2.0", "gateName": "physics.thermal",
         "verdict": "FAIL", "frames": [{"step": 0, "values": [300.0, 319.8], "reference": [300.0, 312.5], "defect": 0.042}]}
print("https://zuhalsicimkaradavut.com/physdeck/#trace=" + base64.urlsafe_b64encode(json.dumps(trace).encode()).decode().rstrip("="))
```

---

## Seven Interactive Simulations

Every simulation accepts deterministic `#deck=<slug>&seed=<uint32>` deep-links and exposes both its governing relation and its WGSL compute kernel (compile-checked, not dispatched) directly in the studio inspector.

| Deck | Slug & Live Deep-Link | Governing Relation & Failure Mode | Solver & WGSL Kernel |
| :--- | :--- | :--- | :--- |
| **1. Sub-Cell LBM Wind Tunnel** | [`#deck=wind-tunnel&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=wind-tunnel&seed=42) | D2Q9 BGK Navier-Stokes lattice comparing fine (`120 x 64`) vs. coarse (`60 x 32`) momentum-exchange drag rankings across cylinder, airfoil, and wedge obstacles | `windTunnelSolver.ts` / `windTunnel.wgsl` |
| **2. Reversible Lattice Gas & Rule 30** | [`#deck=automata-gas&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=automata-gas&seed=42) | Exact `0`-bit Hamming state restoration under HPP time reversal alongside chaotic `1`-bit Lyapunov damage cones in `32`-bit packed Rule 30 | `automataGasSolver.ts` / `automataGas.wgsl` |
| **3. 2000 Hz JBeam & Sim-Racing FFB** | [`#deck=jbeam-ffb&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=jbeam-ffb&seed=42) | Coupled nodal Gershgorin bound $\omega_G \Delta t = \sqrt{2 \sum_j k_{ij} / m_i}\,\Delta t < 2.0$ at $\Delta t = 0.5\text{ ms}$ plus `500 Hz` tie-rod FFB clipping and `> 35 Hz` rattle FFT | `jbeamFfbSolver.ts` / `jbeamFfb.wgsl` |
| **4. Vulkan VRAM Sub-Allocator** | [`#deck=vram-suballoc&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=vram-suballoc&seed=42) | Disjoint free-list coalescing and two-sided `bufferImageGranularity` (`1 KB`, `4 KB`, `64 KB`) page-aliasing guard across `4,096` pages (`16 MB`) | `vramSuballocSolver.ts` / `vramSuballoc.wgsl` |
| **5. Sparse Radon & 2D FFT Optics** | [`#deck=wave-tomography&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=wave-tomography&seed=42) | Accelerated SIRT + Tikhonov $H^1$ tomography stopping at the Morozov discrepancy floor, paired with unitary 2D Radix-2 FFT Gerchberg-Saxton phase retrieval | `waveTomographySolver.ts` / `waveTomography.wgsl` |
| **6. Float32 Stagnation & 8-GPU Fleet** | [`#deck=float32-fleet&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42) | IEEE-754 `binary32` sub-half-ULP stagnation ($\text{ULP}(288.15) = 2^{-15}\text{ K}$) vs. anomaly-shifted `float32`, paired with EASY-Backfill vs. FIFO `8`-GPU scheduling | `float32FleetSolver.ts` / `float32Fleet.wgsl` |
| **7. Coupled Frame & Trace Inspector** | [`#deck=trace-inspector&seed=42`](https://zuhalsicimkaradavut.com/physdeck/#deck=trace-inspector&seed=42) | Coupled `2000 Hz` wheel-hub + `16 MB` VRAM loop plus universal replay of `physdeck.trace.v1` JSON, BeamNG `.jbeam` files, and GPU allocator traces | `coupledFrameSolver.ts` / `traceInspector.wgsl` |

---

## Repository Architecture

```text
physdeck/
├── src/
│   ├── index.ts          # Headless library & Web Component barrel (physdeck v1.2.0)
│   ├── main.ts           # Thin (<50L) browser studio entrypoint
│   ├── types.ts          # Frozen DeckId slugs, control schemas, and metric contracts
│   ├── math/             # Deterministic Mulberry32 PRNG, Radix-2 2D FFT, Gershgorin, scalar/ULP
│   ├── shaders/          # 7 standalone .wgsl compute kernels + WebGPU compilation validator
│   ├── solvers/          # 7 zero-DOM deterministic TypeScript physics & systems solvers
│   ├── parsers/          # physdeck.trace.v1 validator, .jbeam SJSON parser, Vulkan trace parser, #trace codec
│   ├── render/           # Canvas2D field renderers, oscilloscopes, color maps, HiDPI sizing
│   ├── decks/            # 7 thin interactive deck controllers + deck registry
│   ├── ui/               # Studio shell, deck tabs, keyboard shortcuts, trace dropzone, PWA install
│   ├── styles/           # Split tokens.css, layout.css, controls.css, and decks.css
│   └── embed/            # <physdeck-trace-viewer> zero-dependency Shadow DOM Custom Element
├── tests/                # 1:1 mirrored Vitest suite (math, shaders, solvers, parsers, decks, embed)
├── examples/             # Runnable headless .jbeam audit, Vulkan granularity check, and HTML embed
├── benchmarks/           # Deterministic steps/sec throughput benchmark across all 7 CPU solvers
└── scripts/              # Apache-2.0 SPDX header + LF checker and example verification runner
```

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the full subsystem dataflow diagram and extension guide.

---

## Build, Test, and Benchmark

Requires **Node.js `>= 24.0.0`** and **npm `>= 11`**:

```bash
npm ci
npm run lint           # Enforce 2-line Apache-2.0 SPDX headers, LF endings, and strict ESLint
npm run typecheck      # Browser and Node TypeScript strict typecheck
npm test               # Run 1:1 mirrored Vitest unit and integration suite
npm run test:examples  # Execute headless Node examples and <physdeck-trace-viewer> HTML check
npm run bench          # Measure deterministic steps/sec across all 7 CPU reference solvers
npm run build          # Build static dist/ bundle with relative ./assets/ paths and offline sw.js
```

---

## Scope and Limits

- **Diagnostic Resolution vs. Production Solvers:** PhysDeck uses 2D lattices (`120 x 64` D2Q9 LBM, `128 x 72` HPP gas, `48 x 48` Radon phantom, `64 x 64` Fraunhofer pupil) and reduced-order `2000 Hz` node-beam subgraphs so every frame steps in under `2 ms` on CPU fallback and replays smoothly inside any browser tab. It complements, rather than replaces, full 3D Navier-Stokes solvers, full-vehicle BeamNG contact/plasticity simulations, and hardware GPU profilers such as RenderDoc.
- **URL Permalink Payload Cap:** `#trace=<base64url>` permalinks cap encoded hashes at `8 KB` so URLs paste reliably into GitHub PR comments and issue trackers; traces up to `4 MB` load locally via drag-and-drop, `Load Trace JSON`, or `<physdeck-trace-viewer>`.
- **Scripted Instability Kick on Decks 3 and 7:** The stability detectors are real: nodal Gershgorin values are computed from the live stiffnesses and masses (`computeJbeamStability`, `evaluateCoupledRatios`, `.jbeam` parser). The blow-up cue is partly scripted. Once a node crosses the threshold, `src/solvers/jbeamFfbSolver.ts` (Deck 3) and `src/solvers/coupledSpaceframe.ts` (Deck 7, candidate frame only) add an alternating-sign acceleration scaled by the excess, and excursions are clamped. A Gershgorin value only bounds the highest frequency, so crossing it does not prove divergence: in a 150-frame headless run of Deck 3 with the added term removed, the shipped "Nodal Gershgorin Hub Breach" preset (`omega_G * dt = 2.15`) stays stable, the integrator is still stable at `omega_G * dt = 3.2`, and it diverges on its own at `4.5` (nothing in between was sampled). Read the red banner as "conservative bound crossed", not as a measured divergence. Deck 7 uses the same pattern and was not measured.
- **Two Different Gershgorin Thresholds:** Deck 3 reports `omega_G * dt = sqrt(2 * sum_j k_ij / m_i) * dt` and compares it to `2.0`, which is the Verlet limit `omega * dt < 2` applied to the Gershgorin bound. The `.jbeam` parser, the trace format and Deck 7 report `r_i = dt^2 * 2 * sum_j k_ij / m_i = (omega_G * dt)^2` and compare it to `2.0`. That is stricter, because the same limit would be `r_i < 4.0`, so `r_i > 2.0` is a conservative audit bound and flags a node earlier than Deck 3's `/ 2.00` readout does. The two `2.0` values are not the same threshold.
- **WebGPU Is a Compile Check, Not an Execution Path:** When `navigator.gpu` is available, the studio compiles each deck's WGSL kernel (`createShaderModule` plus `getCompilationInfo`) and the header badge reads "N WGSL kernels compile · simulation runs on CPU". No compute pipeline is created and nothing is dispatched; every deck is stepped by the deterministic TypeScript solvers on the CPU and drawn on Canvas2D, with or without WebGPU, so results and seed reproducibility do not depend on the GPU. When `navigator.gpu` is unavailable (headless CI, mobile WebViews, or browsers with WebGPU disabled) the kernels are not compiled and the badge reads "CPU Fallback". Running the kernels on the GPU is not implemented.

---

## Related Verification & Scientific Computing Suites

- **Blackwell `sm_120` Precision Atlas & Interactive Browser Labs:** [Blackwell sm_120 Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) · [Raw HF Dataset](https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench) · [All Interactive Labs & Portfolio](https://zuhalsicimkaradavut.com/)
- **Core Suites:** [invaria](https://github.com/zuhalsicim/invaria) (`v1.3.0`) · [sql-rewrite-scorecard](https://github.com/zuhalsicim/sql-rewrite-scorecard) (`v1.8.0`, [Interactive SQL 3VL Lab](https://zuhalsicimkaradavut.com/sql-null/)) · [vericore](https://github.com/zuhalsicim/vericore) ([WASM Kernel](https://zuhalsicimkaradavut.com/vericore/)) · [tunnel-taught](https://github.com/zuhalsicim/tunnel-taught) ([WebGPU Wind Tunnel](https://zuhalsicimkaradavut.com/tunnel-taught/)) · [when-tests-pass](https://github.com/zuhalsicim/when-tests-pass) ([WASM Mysteries](https://zuhalsicimkaradavut.com/when-tests-pass/)) · [physdeck](https://github.com/zuhalsicim/physdeck)
- **Blackwell `sm_120` Domain Audits:** [volumetric-dose-audit](https://github.com/zuhalsicim/volumetric-dose-audit) · [qec-lindblad-audit](https://github.com/zuhalsicim/qec-lindblad-audit) · [causal-tipping-audit](https://github.com/zuhalsicim/causal-tipping-audit) · [federated-clinical-audit](https://github.com/zuhalsicim/federated-clinical-audit) · [ecmwf-s2s-quest](https://github.com/zuhalsicim/ecmwf-s2s-quest)

If this project helped catch a silent bug or inspired a check in your workflow, starring the repository helps others find it. More interactive labs and write-ups live at [zuhalsicimkaradavut.com](https://zuhalsicimkaradavut.com/).

## License and Citation

Licensed under the [Apache License, Version 2.0](./LICENSE) (see [`NOTICE`](./NOTICE)). Citation metadata is provided in [`CITATION.cff`](./CITATION.cff) (ORCID: `0009-0008-0228-3282`).
