# PhysDeck

[![CI and Pages](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml/badge.svg)](https://github.com/zuhalsicim/physdeck/actions/workflows/ci.yml)
[![Live Studio](https://img.shields.io/badge/Live_Studio-zuhalsicimkaradavut.com%2Fphysdeck-4da3ff)](https://zuhalsicimkaradavut.com/physdeck/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

PhysDeck is an interactive browser simulation studio unifying 12 scientific computing, fluid dynamics, soft-body vehicle physics, Vulkan VRAM sub-allocation, wave optics, and IEEE-754 floating-point precision repositories into 6 real-time playable simulation decks.

Live studio: [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/)

Each deck pairs a WebGPU WGSL compute kernel specification with an automatic deterministic CPU and Canvas2D execution path so every device runs smoothly at 60 FPS, with frame-time telemetry (`ms/step`), deterministic `#deck=...&seed=...` permalink sharing, and one-click JSON benchmark export.

## Six Interactive Simulation Decks (12 Unified Repositories)

| Deck | Physical & Systems Mechanism | Unified Repositories |
| :--- | :--- | :--- |
| **1. 2D Lattice-Boltzmann Wind Tunnel** | D2Q9 BGK fluid solver with interactive obstacle painting, vorticity and pressure fields, and a live coarse-versus-fine grid drag ranking inversion monitor. | `tunnel-taught` |
| **2. Bit-Parallel Automata & Time-Reversible Lattice Gas** | Packed 32-bit word Rule 30 cellular automaton alongside a deterministic HPP lattice gas with one-click **Reverse Time** proving exact microscopic entropy unwinding. | `Scientia-finita`, `Scientia-finita/automata` |
| **3. 2000 Hz Soft-Body JBeam & Sim-Racing FFB Oscilloscope** | Node-beam vehicle suspension integrated at `2000 Hz` across the nodal Gershgorin / explicit Verlet stability limit with a live `>35 Hz` FFT force-feedback wheel-rattle and clipping oscilloscope. | `beamng-jbeam-stability-verifier` |
| **4. Vulkan VRAM Sub-Allocator & Granularity Heatmap** | Interactive `16 MB` GPU memory block strip visualizing free-list coalescing and `4 KB` `bufferImageGranularity` page aliasing hazards between `Linear` buffers and `Optimal` tiled images. | `gpu-suballoc-lean4` |
| **5. Wave Optics & Sparse Tomography Reconstructor** | Angular-spectrum phase-mask beam shaper and sparse-angle Radon sinogram reconstructor tracking residual norm against the Morozov discrepancy noise floor. | `differentiable-optics`, `sparse-tomography-lab`, `inverse-uq-bench` |
| **6. Float32 Climate Stagnation & GPU Fleet Queue Replay** | Side-by-side `float32`, shifted-origin `float32 (T - 288.15 K)`, and `float64` atmospheric stencil accumulation paired with a discrete-event GPU cluster queue visualizer. | `mixed-precision-stencils`, `float32-explorable`, `gpu-fleet-scheduling`, `when-tests-pass` |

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
