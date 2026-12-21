# PhysDeck

PhysDeck (`v1.1.0`) is a zero-install browser lab for seeing and debugging numerical, physical, and GPU-memory failures that pass ordinary unit tests.

- **Try in 0 seconds (live in browser):** [https://zuhalsicimkaradavut.com/physdeck/](https://zuhalsicimkaradavut.com/physdeck/) · [Hugging Face Space](https://huggingface.co/spaces/ZuhalSicim/physdeck)
- **Install offline in 1 click:** Click **Install offline app** in the top bar (PWA), or download `physdeck-v1.1.0-web-dist.zip` from [GitHub Releases](https://github.com/zuhalsicim/physdeck/releases).
- **Bring your own trace:** Drag and drop any `invaria` `GateReport.to_physdeck_trace()` JSON, raw BeamNG `.jbeam` vehicle file, or Vulkan sub-allocator trace onto the window to scrub frame-by-frame between the failing run and the repaired fallback, then click **Copy permalink** (`#trace=<base64url>`) to share the exact bug state in a URL.

## Why use PhysDeck over static logs or assertions

1. **See the failure mechanism immediately:** Instead of a scalar `AssertionError`, watch coarse-grid drag rankings flip in a wind tunnel, `2000 Hz` multi-spoke wheel hubs breach the coupled Verlet stability bound `2.0`, `4 KB` Vulkan pages collide between linear buffers and tiled textures, or `5e-6 K` heating updates vanish into `float32` rounding around `288.15 K`.
2. **Paired WebGPU WGSL + bit-exact CPU execution:** Every simulation validates its governing WebGPU WGSL compute shader and steps a seeded deterministic CPU reference solver, so `#deck=...&seed=...` and `#trace=...` links reproduce identically on laptops, servers, and phones with or without a WebGPU adapter.
3. **Closed loop with Python and Rust CI:** Failing checks in [`invaria`](https://github.com/zuhalsicim/invaria) and [`vericore`](https://github.com/zuhalsicim/vericore) export `physdeck.trace.v1` JSON that opens directly in Deck 7.

## Simulations and direct links

| Simulation | Mechanism tested | Interactive check | Source repositories |
| :--- | :--- | :--- | :--- |
| [1. 2D Lattice-Boltzmann Wind Tunnel](https://zuhalsicimkaradavut.com/physdeck/#deck=wind-tunnel&seed=42) | Regularized D2Q9 BGK fluid solver comparing momentum-exchange drag on a `120x64` fine grid against a `60x32` staircase-discretized coarse grid. | Paint or erase solid walls in the tunnel and compare cylinder, airfoil, and wedge drag orderings across both grids. | `tunnel-taught` |
| [2. Time-Reversible HPP Gas & Rule 30](https://zuhalsicimkaradavut.com/physdeck/#deck=automata-gas&seed=42) | 4-bit time-reversible HPP lattice gas alongside a 32-bit word-packed Rule 30 cellular automaton tracking 1-bit difference cones. | Expand the central gas square, reverse time back to `t = 0` with zero bit errors, or inject a single-bit perturbation. | `Scientia-finita`, `Scientia-finita/automata` |
| [3. 2000 Hz Soft-Body JBeam & FFB](https://zuhalsicimkaradavut.com/physdeck/#deck=jbeam-ffb&seed=42) | 26-node double-wishbone suspension and 36-spoke wheel hub stepped at `2000 Hz` against the nodal Gershgorin Verlet stability bound, with `500 Hz` steering torque and `>35 Hz` spectrum plots. | Drag the wheel hub, strike a sawtooth kerb, and test a hub-spoke stiffness setup where single beams look stable while the hub sum breaches `2.0`. | `beamng-jbeam-stability-verifier` |
| [4. Vulkan VRAM Sub-Allocator](https://zuhalsicimkaradavut.com/physdeck/#deck=vram-suballoc&seed=42) | Sorted free-list `16 MB` memory arena across `4,096` pages of `4 KB` checking interval disjointness, neighbor coalescing, and `bufferImageGranularity` separation. | Inspect pages on the `16 MB` bar or `64x64` grid and disable the page guard to expose linear/optimal aliasing cells. | `gpu-suballoc-lean4` |
| [5. Sparse Tomography & Wave Optics](https://zuhalsicimkaradavut.com/physdeck/#deck=wave-tomography&seed=42) | Sparse-angle Radon reconstruction relative to the Morozov discrepancy noise floor, paired with a unitary 2D Radix-2 FFT Fraunhofer phase-mask propagator. | Set `lambda = 0` under noisy projections to watch residual drop below the Morozov floor while phantom error rises, or paint aperture phase perturbations. | `differentiable-optics`, `sparse-tomography-lab`, `inverse-uq-bench` |
| [6. Float32 Stagnation & 8-GPU Queue](https://zuhalsicimkaradavut.com/physdeck/#deck=float32-fleet&seed=42) | 2D radiative-diffusion stencil around `288.15 K` in raw `float32`, shifted `float32 (T - T0)`, and `float64`, paired with an 8-GPU FIFO and EASY-Backfill job scheduler. | Apply `5e-6 K` sub-half-ULP heating increments and enqueue an `8-GPU` barrier job under strict FIFO and EASY-Backfill policies. | `mixed-precision-stencils`, `float32-explorable`, `gpu-fleet-scheduling`, `when-tests-pass` |
| [7. Coupled Frame, VRAM & Trace Inspector](https://zuhalsicimkaradavut.com/physdeck/#deck=trace-inspector&seed=42) | Coupled `2000 Hz` soft-body wheel-hub frame streaming mixed linear/optimal allocations into a `16 MB` `bufferImageGranularity` arena, paired with side-by-side candidate vs repaired trace replay. | Load `Pasteur Tesseract Adjoint Kink`, `Zeroth Slow-Manifold Lyapunov Wedge`, `BeamNG 36-Spoke Hub Instability`, or `Traverse 4 KB Page Aliasing`, or drop external `.jbeam` and JSON traces. | `invaria`, `vericore`, `beamng-jbeam-stability-verifier`, `gpu-suballoc-lean4` |

## Cross-suite trace import and `#trace=<base64url>` permalinks

Click **Load Trace JSON** in the top bar or drop a file anywhere onto the window to open Deck 7 and compare candidate execution against a repaired fallback:

- **`physdeck.trace.v1` envelopes:** Emitted by `invaria` (`GateReport.to_physdeck_trace()`), `vericore`, and PhysDeck's own **Export JSON** button (`PASS`, `HOLD`, `INSUFFICIENT_POWER`, or `FAIL`).
- **Raw BeamNG `.jbeam` JSON or SJSON-subset vehicle files:** Parses node coordinates, `nodeWeight` masses, and `(id1, id2, beamSpring, beamDamp)` beams at `2000 Hz` (`dt = 0.0005 s`), computes each node's coupled explicit Verlet Gershgorin eigenvalue ratio `r_i = dt^2 * sum_j (2 * k_ij / m_i)` (`unstable` when `r_i > 2.0`), and synthesizes a repaired stiffness profile (`r_i <= 1.60`).
- **Raw GPU sub-allocator operation traces:** Replays `{"capacity": ..., "granularity": 4096, "ops": [{"op": "alloc", "kind": "linear" | "optimal", "size": ..., "align": ...}, ...]}` to flag `4 KB` `bufferImageGranularity` page-aliasing collisions alongside a two-sided page-guarded layout.

When a loaded trace fits under `8 KB` encoded, PhysDeck updates `#trace=<base64url>` automatically so **Copy permalink** shares a self-contained link to the exact bug trace.

## Keyboard shortcuts

When focus is outside form inputs and dropdowns:

- `1` to `7`: switch between simulations 1 to 7
- `Space`: pause or resume
- `S`: advance one deterministic step (`Step +1`)
- `R`: reset the active simulation to `Step 0` with the current seed

## Run locally or offline

The production bundle uses relative asset paths (`./assets/...`), so the same `dist/` directory runs under a subpath (`/physdeck/`), inside a Hugging Face static Space, or from a local static file server.

### Serve a release bundle offline

Download `physdeck-v1.1.0-web-dist.zip` from [GitHub Releases](https://github.com/zuhalsicim/physdeck/releases), extract it, and run any static HTTP server inside the extracted folder:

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
- **Linearized JBeam suspension and SJSON subset:** Deck 3 steps a 26-node double-wishbone corner and 36-spoke wheel hub, while Deck 7's `.jbeam` loader evaluates nodal Gershgorin eigenvalue ratios on JSON and SJSON-subset `nodes` and `beams` sections without nonlinear tire-ground contact or cross-file slot inheritance.
- **WebGPU shader validation and deterministic CPU fallback:** On browsers with WebGPU enabled, PhysDeck probes the adapter and compiles all seven WGSL compute kernels at startup, while stepping the live 60 FPS interactive loop and Canvas2D plots through the seeded deterministic CPU solver so state hashes, single-step inspection, and headless test runs remain bit-reproducible everywhere, including browsers and mobile devices where WebGPU compute dispatch is absent.

## License

MIT License. See [LICENSE](LICENSE).
