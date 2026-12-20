# PhysDeck

[![CI and Pages](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/zuhalsicim/physdeck?color=34d399)](https://github.com/zuhalsicim/physdeck/releases)
[![Live Studio](https://img.shields.io/badge/Try_Live_in_Browser-zuhalsicimkaradavut.com%2Fphysdeck-4da3ff)](https://zuhalsicimkaradavut.com/physdeck/)
[![Open in GitHub Codespaces](https://img.shields.io/badge/Codespaces-Open_Interactive_Dev-1f2937?logo=github)](https://codespaces.new/zuhalsicim/physdeck)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

PhysDeck (`v1.0.0`) is an interactive browser simulation studio unifying 12 scientific computing, fluid dynamics, soft-body vehicle physics, Vulkan VRAM sub-allocation, wave optics, and IEEE-754 floating-point precision repositories into 6 real-time playable simulation decks.

**Try it right now in your browser (zero install):** [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/)

Each deck pairs a WebGPU WGSL compute kernel specification with an automatic deterministic CPU and Canvas2D execution path so every desktop (`1280x775`) and mobile (`390x844`) device runs smoothly at 60 FPS, with frame-time telemetry (`ms/step`), plain-English onboarding guides (`Try This` and `What You Are Seeing`), deterministic `#deck=...&seed=...` permalink sharing, and one-click JSON benchmark export with automatic clipboard copy.

## Jump Directly Into Any Live Simulation Deck

| Live Browser Link | Physical & Systems Mechanism | Interactive Guide | Unified Repositories |
| :--- | :--- | :--- | :--- |
| [**1. D2Q9 Wind Tunnel**](https://zuhalsicimkaradavut.com/physdeck/#deck=wind-tunnel&seed=42) | Regularized D2Q9 BGK fluid solver comparing fine (`120x64`) and staircase coarse (`60x32`) drag rankings. | Drag on the tunnel to paint or erase solid walls and switch between Cylinder, Airfoil, and Wedge. | `tunnel-taught` |
| [**2. Reversible Lattice Gas & Automata**](https://zuhalsicimkaradavut.com/physdeck/#deck=automata-gas&seed=42) | Time-reversible 4-bit HPP lattice gas alongside a 32-bit word-packed Rule 30 cellular automaton tracking 1-bit Lyapunov spread. | Click **Reverse Time** after expansion to watch spatial entropy unwind and auto-pause at `t = 0` with `0` bit errors. | `Scientia-finita`, `Scientia-finita/automata` |
| [**3. 2000 Hz Soft-Body JBeam & FFB**](https://zuhalsicimkaradavut.com/physdeck/#deck=jbeam-ffb&seed=42) | 26-node double-wishbone and 36-spoke wheel hub integrated at `2000 Hz` against the nodal Gershgorin Verlet bound with a `500 Hz` FFB torque and `>35 Hz` FFT rattle oscilloscope. | Drag the green wheel hub to apply lateral force, trigger kerb strikes or hub impulses, and test Gershgorin breach presets. | `beamng-jbeam-stability-verifier` |
| [**4. Vulkan VRAM Sub-Allocator**](https://zuhalsicimkaradavut.com/physdeck/#deck=vram-suballoc&seed=42) | Sorted free-list `16 MB` GPU memory arena across `4,096` `4 KB` pages auditing neighbor coalescing and Lean 4 `bufferImageGranularity` separation. | Hover or click any block on the `16 MB` strip or `64x64` page grid to inspect live byte offsets and Linear/Optimal tiling hazards. | `gpu-suballoc-lean4` |
| [**5. Wave Optics & Sparse Tomography**](https://zuhalsicimkaradavut.com/physdeck/#deck=wave-tomography&seed=42) | Sparse-angle Radon reconstructor tracking data residual against the Morozov discrepancy noise floor, plus a unitary 2D Radix-2 FFT Fraunhofer phase-mask shaper. | Compare unregularized noise overfitting (`lambda = 0`) against Morozov regularization, or drag Panel 1 in optics mode to paint phase aberrations. | `differentiable-optics`, `sparse-tomography-lab`, `inverse-uq-bench` |
| [**6. Float32 Stagnation & GPU Fleet**](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42) | Parallel `float32`, shifted-origin `float32 (T - T0)`, and `float64` atmospheric stencils around `288.15 K`, paired with an 8-GPU FIFO vs EASY-Backfill cluster scheduler. | Drag across the top grids to inject micro-heating pulses and enqueue `8-GPU` barrier jobs to compare shadow-reservation backfill packing. | `mixed-precision-stencils`, `float32-explorable`, `gpu-fleet-scheduling`, `when-tests-pass` |

## Keyboard Shortcuts

When focus is outside form inputs and dropdowns:

- `1` through `6`: Switch directly to Simulation Deck 1 through 6
- `Space`: Pause or Resume live simulation
- `S`: Advance a single deterministic simulation step (`Step +1`)
- `R`: Reset the active deck to `Step 0` with the active seed

## Run Offline from Release Bundle or Source

### Option A: Self-Contained Release Bundle (Zero Build Step)

Download `physdeck-v1.0.0-web-dist.zip` from [GitHub Releases](https://github.com/zuhalsicim/physdeck/releases), extract it, and serve it over any static HTTP server:

```bash
python3 -m http.server 8080
```

### Option B: Local Development & Verification

Requires Node.js `>= 24` (or open directly in [GitHub Codespaces](https://codespaces.new/zuhalsicim/physdeck)):

```bash
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run dev
```

## License

MIT License. See [LICENSE](LICENSE).
