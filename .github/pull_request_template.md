## Summary

- Describe the numerical mechanism, parser behavior, rendering change, or bug fixed.

## Verification Checklist

- [ ] 2-line Apache-2.0 SPDX headers and LF (`\n`) line endings pass (`npm run lint`)
- [ ] TypeScript strict browser and Node checks pass (`npm run typecheck`)
- [ ] Mirrored Vitest suite passes (`npm test`)
- [ ] Headless examples and `<physdeck-trace-viewer>` embed check pass (`npm run test:examples`)
- [ ] Deterministic CPU solver throughput benchmark passes (`npm run bench`)
- [ ] Production static bundle and offline PWA service worker build cleanly (`npm run build`)
- [ ] Frozen URL hash (`#deck=`, `#seed=`, `#trace=`) and `physdeck.trace.v1` contracts remain backwards-compatible
