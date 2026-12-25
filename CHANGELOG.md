# Changelog

All notable changes to PhysDeck are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Header badge now reads "N WGSL kernels compile · simulation runs on CPU" instead of "WebGPU Active (N WGSL kernels ready)": the WGSL kernels are only compile-checked through WebGPU and every simulation step runs on the CPU solvers. README, `index.html`, `manifest.webmanifest` and `package.json` descriptions say the same.
- Decks 3 and 7 and the README now state that the breach detectors are computed from live stiffnesses while the instability cue (an alternating-sign acceleration past the threshold) is partly scripted, and that Deck 3 compares `omega_G * dt` to 2.0 while the `.jbeam` parser, trace format and Deck 7 compare `r_i = (omega_G * dt)^2` to 2.0 (a stricter audit bound).

### Fixed
- The `zeroth-wedge` trace preset now computes both `Max dV/dt` metrics from the frames it draws. The SOS metric was a typed `-0.862` while its reference curve peaks at `-1.132`; the empirical `+0.098` is unchanged.

## [1.2.0] - 2026-12-21

### Added
- Headless library barrel (`src/index.ts`) and `package.json` subpath `"exports"` (`physdeck`, `physdeck/math`, `physdeck/shaders`, `physdeck/solvers`, `physdeck/parsers`, `physdeck/embed`, `physdeck/decks`) compatible with Node.js `>= 24` native TypeScript stripping.
- Zero-dependency `<physdeck-trace-viewer>` Custom Element (`PhysDeckTraceViewerElement` and `registerPhysDeckTraceViewer()`) rendering `physdeck.trace.v1` JSON, BeamNG `.jbeam` meshes, Vulkan sub-allocator traces, and `#trace=<base64url>` payloads inside Shadow DOM.
- Standalone `.wgsl` compute shader files (`src/shaders/*.wgsl`) paired with `SHADER_REGISTRY` and byte-for-byte parity tests.
- Runnable headless examples (`examples/01_audit_jbeam_headless.ts`, `examples/02_verify_vram_granularity.ts`, `examples/03_embed_trace_viewer.html`) and deterministic solver throughput benchmark (`benchmarks/bench_solvers.ts`) verified in CI.
- Build provenance attestation (`actions/attest-build-provenance`), `SHA256SUMS.txt`, `zizmor` workflow security auditing, `typos` spell-checking, and `scripts/check_spdx.mjs` header enforcement.
- `ARCHITECTURE.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `NOTICE`, `cliff.toml`, `.typos.toml`, and `.github/pull_request_template.md`.

### Changed
- Refactored monolithic `src/main.ts`, `src/core/traceFormat.ts`, `src/styles.css`, and `src/decks/*.ts` into modular architectural layers (`math`, `shaders`, `solvers`, `parsers`, `render`, `ui`, `decks`, `embed`, `styles`) with every file under 550 lines and `src/main.ts` under 50 lines.
- Replaced batched `tests/*.test.ts` files with a 1:1 mirrored `tests/{math,shaders,solvers,parsers,decks,embed}` suite.
- Relicensed repository under `Apache-2.0` with 2-line SPDX headers across all `.ts`, `.js`, `.mjs`, `.wgsl`, and `.css` files.

## [1.1.1] - 2026-12-20

### Added
- Dynamic cross-suite deep-links connecting every simulation deck and trace preset to its corresponding formal proof domain in `VeriCore` and Python runtime gate in `Invaria`.

## [1.1.0] - 2026-12-19

### Added
- Deck 7 (`trace-inspector`): coupled 2000 Hz wheel-hub frame and 16 MB Vulkan `bufferImageGranularity` arena plus universal replay of `physdeck.trace.v1` JSON, raw BeamNG `.jbeam` SJSON files, and GPU sub-allocator traces.
- Zero-server `#trace=<base64url>` permalink codec, drag-and-drop trace ingestion, light/dark monograph theme toggle, and offline PWA service worker (`sw.js`).

## [1.0.0] - 2026-12-18

### Added
- Initial release of six real-time browser simulations pairing WebGPU WGSL compute kernels with deterministic CPU solvers (`wind-tunnel`, `automata-gas`, `jbeam-ffb`, `vram-suballoc`, `wave-tomography`, `float32-fleet`), `#deck=&seed=` URL state, and static release packaging.
