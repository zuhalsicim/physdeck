# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.2.x` | Yes |
| `< 1.2.0` | No |

## Execution and Trust Boundary

PhysDeck runs entirely client-side in the browser (or headlessly as a zero-network TypeScript library in Node.js) with zero telemetry servers, cookies, or external runtime CDN dependencies:

- **Untrusted Trace and `.jbeam` Inputs:** `parseTraceInput()` enforces a 4 MB character cap (`MAX_TRACE_RAW_CHARS`), validates base64url alphabet and UTF-8 byte sequences with `TextDecoder(..., { fatal: true })`, parses JSON and BeamNG SJSON with a dedicated deterministic tokenizer (`src/parsers/sjsonTokenizer.ts`) without `eval` or `Function`, and fails closed with structured `{ ok: false, error }` results.
- **DOM and Embed Isolation:** Dynamic metric cards escape `&`, `<`, `>`, and `"` before rendering, external links set `target="_blank"` with `rel="noopener noreferrer"`, and `<physdeck-trace-viewer>` isolates its styles and controls inside Shadow DOM.
- **Supply-Chain Provenance:** GitHub Actions workflows pin third-party actions to full 40-character commit SHAs, audit workflows with `zizmor`, and attest release artifacts (`physdeck-v*-web-dist.zip` and `SHA256SUMS.txt`) via GitHub build provenance attestations.

## Reporting a Vulnerability

Please do not report security vulnerabilities in public GitHub issues. Instead, use [GitHub Private Vulnerability Reporting](https://github.com/zuhalsicim/physdeck/security/advisories/new) or email `sicimzuhal@gmail.com` with a minimal reproduction payload (such as a malformed trace JSON, `.jbeam` snippet, or `#trace=` URL). You can expect an initial response within 72 hours.
