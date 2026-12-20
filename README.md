# PhysDeck

PhysDeck runs six interactive physical and systems simulations in the browser to test fluid drag discretization, time-reversible discrete mechanics, 2000 Hz soft-body Verlet stability, Vulkan page-granularity sub-allocation, regularized inverse problems, and IEEE-754 float32 rounding stagnation. Each simulation pairs its governing WebGPU WGSL compute kernel with a seeded deterministic CPU execution path so numerical behavior, invariants, and `#deck=...&seed=...` state snapshots stay reproducible across machines with or without a WebGPU adapter.

Open in the browser:

- Web monograph host: [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/)
- Hugging Face Space: [https://huggingface.co/spaces/ZuhalSicim/physdeck](https://huggingface.co/spaces/ZuhalSicim/physdeck)

## Simulations and direct links

| Simulation | Mechanism tested | Interactive check | Source repositories |
| :--- | :--- | :--- | :--- |
| [1. 2D Lattice-Boltzmann Wind Tunnel](https://zuhalsicimkaradavut.com/physdeck/#deck=wind-tunnel&seed=42) | Regularized D2Q9 BGK fluid solver comparing momentum-exchange drag on a `120x64` fine grid against a `60x32` staircase-discretized coarse grid. | Paint or erase solid walls in the tunnel and compare cylinder, airfoil, and wedge drag orderings across both grids. | `tunnel-taught` |
| [2. Time-Reversible HPP Gas & Rule 30](https://zuhalsicimkaradavut.com/physdeck/#deck=automata-gas&seed=42) | 4-bit time-reversible HPP lattice gas alongside a 32-bit word-packed Rule 30 cellular automaton tracking 1-bit difference cones. | Expand the central gas square, reverse time back to `t = 0` with zero bit errors, or inject a single-bit perturbation. | `Scientia-finita`, `Scientia-finita/automata` |
| [3. 2000 Hz Soft-Body JBeam & FFB](https://zuhalsicimkaradavut.com/physdeck/#deck=jbeam-ffb&seed=42) | 26-node double-wishbone suspension and 36-spoke wheel hub stepped at `2000 Hz` against the nodal Gershgorin Verlet stability bound, with `500 Hz` steering torque and `>35 Hz` spectrum plots. | Drag the wheel hub, strike a sawtooth kerb, and test a hub-spoke stiffness setup where single beams look stable while the hub sum breaches `2.0`. | `beamng-jbeam-stability-verifier` |
| [4. Vulkan VRAM Sub-Allocator](https://zuhalsicimkaradavut.com/physdeck/#deck=vram-suballoc&seed=42) | Sorted free-list `16 MB` memory arena across `4,096` pages of `4 KB` checking interval disjointness, neighbor coalescing, and `bufferImageGranularity` separation. | Inspect pages on the `16 MB` bar or `64x64` grid and disable the page guard to expose linear/optimal aliasing cells. | `gpu-suballoc-lean4` |
| [5. Sparse Tomography & Wave Optics](https://zuhalsicimkaradavut.com/physdeck/#deck=wave-tomography&seed=42) | Sparse-angle Radon reconstruction relative to the Morozov discrepancy noise floor, paired with a unitary 2D Radix-2 FFT Fraunhofer phase-mask propagator. | Set `lambda = 0` under noisy projections to watch residual drop below the Morozov floor while phantom error rises, or paint aperture phase perturbations. | `differentiable-optics`, `sparse-tomography-lab`, `inverse-uq-bench` |
| [6. Float32 Stagnation & 8-GPU Queue](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42) | 2D radiative-diffusion stencil around `288.15 K` in raw `float32`, shifted `float32 (T - T0)`, and `float64`, paired with an 8-GPU FIFO and EASY-Backfill job scheduler. | Apply `5e-6 K` sub-half-ULP heating increments and enqueue an `8-GPU` barrier job under strict FIFO and EASY-Backfill policies. | `mixed-precision-stencils`, `float32-explorable`, `gpu-fleet-scheduling`, `when-tests-pass` |

## Keyboard shortcuts

When focus is outside form inputs and dropdowns:

- `1` to `6`: switch between simulations 1 to 6
- `Space`: pause or resume
- `S`: advance one deterministic step (`Step +1`)
- `R`: reset the active simulation to `Step 0` with the current seed

## Run locally or offline

The production bundle uses relative asset paths (`./assets/...`), so the same `dist/` directory runs under a subpath (`/physdeck/`), inside a Hugging Face static Space, or from a local static file server.

### Serve a release bundle offline

Download `physdeck-v1.0.3-web-dist.zip` from [GitHub Releases](https://github.com/zuhalsicim/physdeck/releases), extract it, and run any static HTTP server inside the extracted folder:

```bash
python3 -m http.server 8080
```

### Build and verify from source

Requires Node.js `>= 24`:

```bash
npm ci
npm run lint
npm run typecheck
npm test
npm run build
npm run dev
```

## Scope and limits

- **2D interactive grid resolutions:** The browser simulations use compact 2D grids (`120x64` and `60x32` for D2Q9 lattice-Boltzmann flow, `128x72` for HPP lattice gas, `48x48` for Radon tomography, `64x64` for 2D FFT Fraunhofer optics, and `40x24` for the radiative-diffusion stencil) chosen to hold 60 FPS in a browser tab. They demonstrate the underlying discretization and rounding mechanisms rather than full 3D resolved continuum benchmarks; larger offline sweeps live in the linked source repositories.
- **Linearized 26-node JBeam suspension slice:** The `2000 Hz` soft-body model represents one double-wishbone corner and 36-spoke wheel hub (26 nodes) to isolate nodal Gershgorin degree accumulation against pairwise beam checks, rather than a full multi-hundred-node vehicle chassis mesh with nonlinear tire contact.
- **WebGPU shader validation and deterministic CPU fallback:** On browsers with WebGPU enabled, PhysDeck probes the adapter and compiles all six WGSL compute kernels at startup, while stepping the live 60 FPS interactive loop and Canvas2D plots through the seeded deterministic CPU solver so state hashes, single-step inspection, and headless test runs remain bit-reproducible everywhere, including browsers and mobile devices where WebGPU compute dispatch is absent.

## License

MIT License. See [LICENSE](LICENSE).
