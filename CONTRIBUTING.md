# Contributing to PhysDeck

Contributions fixing numerical edge cases, WGSL shader compatibility, parser resilience, or accessibility issues are welcome.

## Prerequisites

- **Node.js `>= 24.0.0`** (uses native TypeScript type-stripping for headless examples and benchmarks)
- **npm `>= 11`**

Install dependencies cleanly from the lockfile:

```bash
npm ci
```

## Verification Suite

Run every check locally before opening a pull request:

```bash
npm run lint           # Apache-2.0 SPDX headers, LF line endings, and strict type-checked ESLint
npm run typecheck      # Browser (tsconfig.json) and Node/test (tsconfig.node.json) TypeScript checks
npm test               # 1:1 mirrored Vitest suite
npm run test:examples  # Headless Node examples + <physdeck-trace-viewer> HTML embed check
npm run bench          # Deterministic throughput benchmark across all 7 CPU solvers
npm run build          # Static production bundle + offline PWA service worker in dist/
```

## Architectural and Hygiene Rules

1. **SPDX License Headers and LF Line Endings:** Every `.ts`, `.js`, `.mjs`, `.wgsl`, and `.css` file must begin with the 2-line Apache-2.0 SPDX header (`// Copyright 2026 Zuhal Karadavut` and `// SPDX-License-Identifier: Apache-2.0`, or `/* ... */` in CSS), and every text file must use LF (`\n`) line endings. `node scripts/check_spdx.mjs` enforces both automatically during `npm run lint`.
2. **Modular File Size Budget:** Keep individual modules focused (target under 350 to 450 lines, hard ceiling 550 lines, and `src/main.ts` under 150 lines). Never mix DOM code into `src/math/`, `src/parsers/`, or `src/solvers/`.
3. **Frozen Cross-Suite Contract:** Do not break `#deck=<slug>&seed=<n>` for any of the 7 deck slugs, `#trace=<base64url>` decoding, `physdeck.trace.v1` JSON schema compatibility, relative `./assets/...` paths in `dist/`, or cross-suite deep-links to `VeriCore` and `Invaria`.
4. **Determinism:** Seed every simulation state through `DeterministicRng` (`src/math/prng.ts`). Never call `Math.random()` inside solvers or parsers.

## License

By submitting a contribution, you agree that your contribution will be licensed under the [Apache License, Version 2.0](./LICENSE).
