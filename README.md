# PhysDeck

[![CI and Pages](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml)
[![Live Studio](https://img.shields.io/badge/Live_Studio-zuhalsicimkaradavut.com%2Fphysdeck-4da3ff)](https://zuhalsicimkaradavut.com/physdeck/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

PhysDeck (`v0.2.0`) is an interactive browser simulation studio unifying 12 scientific computing, fluid dynamics, soft-body vehicle physics, Vulkan VRAM sub-allocation, wave optics, and IEEE-754 floating-point precision repositories into 6 real-time playable simulation decks.

Live studio: [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/)

Each deck pairs a WebGPU WGSL compute kernel specification with an automatic deterministic CPU and Canvas2D execution path so every desktop (`1280x775`) and mobile (`390x844`) device runs smoothly at 60 FPS, with frame-time telemetry (`ms/step`), plain-English onboarding guides (`Try This` and `What You Are Seeing`), deterministic `#deck=...&seed=...` permalink sharing, and one-click JSON benchmark export with automatic clipboard copy.

## Six Interactive Simulation Decks (12 Unified Repositories)

| Deck | Physical & Systems Mechanism | Interactive Guide | Unified Repositories |
| :--- | :--- | :--- | :--- |
| **1. 2D Lattice-Boltzmann Wind Tunnel** | Regularized D2Q9 BGK fluid solver comparing fine (`120x64`) and staircase coarse (`60x32`) drag rankings. | Drag on the tunnel to paint or erase solid walls and switch between Cylinder, Airfoil, and Wedge. | `tunnel-taught` |
| **2. Bit-Parallel Automata & Reversible Gas** | Time-reversible 4-bit HPP lattice gas alongside a 32-bit word-packed Rule 30 cellular automaton tracking 1-bit Lyapunov spread. | Click **Reverse Time** after expansion to watch spatial entropy unwind and auto-pause at `t = 0` with `0` bit errors. | `Scientia-finita`, `Scientia-finita/automata` |
| **3. 2000 Hz Soft-Body JBeam & FFB** | 26-node double-wishbone and 36-spoke wheel hub integrated at `2000 Hz` against the nodal Gershgorin Verlet bound with a `500 Hz` FFB torque and `>35 Hz` FFT rattle oscilloscope. | Drag the green wheel hub to apply lateral force, trigger kerb strikes or hub impulses, and test Gershgorin breach presets. | `beamng-jbeam-stability-verifier` |
| **4. Vulkan VRAM Sub-Allocator** | Sorted free-list `16 MB` GPU memory arena across `4,096` `4 KB` pages auditing neighbor coalescing and Lean 4 `bufferImageGranularity` separation. | Hover or click any block on the `16 MB` strip or `64x64` page grid to inspect live byte offsets and Linear/Optimal tiling hazards. | `gpu-suballoc-lean4` |
| **5. Wave Optics & Sparse Tomography** | Sparse-angle Radon reconstructor tracking data residual against the Morozov discrepancy noise floor, plus a unitary 2D Radix-2 FFT Fraunhofer phase-mask shaper. | Compare unregularized noise overfitting (`lambda = 0`) against Morozov regularization, or drag Panel 1 in optics mode to paint phase aberrations. | `differentiable-optics`, `sparse-tomography-lab`, `inverse-uq-bench` |
| **6. Float32 Stagnation & GPU Fleet** | Parallel `float32`, shifted-origin `float32 (T - T0)`, and `float64` atmospheric stencils around `288.15 K`, paired with an 8-GPU FIFO vs EASY-Backfill cluster scheduler. | Drag across the top grids to inject micro-heating pulses and enqueue `8-GPU` barrier jobs to compare shadow-reservation backfill packing. | `mixed-precision-stencils`, `float32-explorable`, `gpu-fleet-scheduling`, `when-tests-pass` |

## Keyboard Shortcuts

When focus is outside form inputs and dropdowns:

- `1` through `6`: Switch directly to Simulation Deck 1 through 6
- `Space`: Pause or Resume live simulation
- `S`: Advance a single deterministic simulation step (`Step +1`)
- `R`: Reset the active deck to `Step 0` with the active seed

## Architecture & Rendering Optimizations

- **Zero Per-Frame Heap Churn:** Persistent cached `ImageData` buffers and preallocated typed-array scratch workspaces (`Float32Array`, `Float64Array`, `Uint16Array`, `Uint8Array`) across LBM CFD, bit-parallel automata, 2000 Hz JBeam substeps, 2D Radix-2 FFTs, and 4,096-page VRAM audits.
- **Deterministic Reproducibility:** Mulberry32 PRNG seeded via URL hash (`#deck=...&seed=42&p....`), keeping every preset, action button, slider control, and permalink synchronized.
- **WebGPU WGSL + CPU Parity:** Compiles all 6 WGSL compute kernels when a WebGPU adapter is available while guaranteeing identical deterministic Canvas2D rendering everywhere.

## Local Development & Verification

Requires Node.js `>= 24`.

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
