import type { DeckId, DeckMetric, DeckParams, MetricStatus } from "./types.ts";

export const MAX_TRACE_PERMALINK_CHARS = 8192;
export const MAX_TRACE_DECODE_B64_CHARS = 65536;
export const MAX_TRACE_RAW_CHARS = 4_000_000;

export const JBEAM_DEFAULT_DT_SEC = 0.0005;
export const JBEAM_GERSHGORIN_LIMIT = 2.0;
export const JBEAM_WARN_RATIO = 1.65;
export const JBEAM_REPAIRED_TARGET_RATIO = 1.6;

export type TraceVerdict = "PASS" | "HOLD" | "INSUFFICIENT_POWER" | "FAIL";

export interface PhysDeckTraceFrame {
  readonly step: number;
  readonly label: string;
  readonly values: readonly number[];
  readonly reference?: readonly number[];
  readonly defect?: number;
}

export interface PhysDeckTraceV1 {
  readonly schema: "physdeck.trace.v1";
  readonly source: string;
  readonly version: string;
  readonly title: string;
  readonly gateName: string;
  readonly verdict: "PASS" | "HOLD" | "INSUFFICIENT_POWER" | "FAIL";
  readonly summary: string;
  readonly targetDeck?: string;
  readonly frames: readonly PhysDeckTraceFrame[];
  readonly metrics?: readonly DeckMetric[];
}

export interface ParsedJbeamNode {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly massKg: number;
  readonly pinned: boolean;
  readonly degree: number;
  readonly sumSpring: number;
  readonly gershgorinRatio: number;
  readonly repairedRatio: number;
}

export interface ParsedJbeamBeam {
  readonly id1: string;
  readonly id2: string;
  readonly idx1: number;
  readonly idx2: number;
  readonly beamSpring: number;
  readonly repairedSpring: number;
  readonly beamDamp: number;
  readonly pairwiseRatio: number;
}

export interface ParsedJbeamOverlay {
  readonly partName: string;
  readonly dtSec: number;
  readonly nodes: readonly ParsedJbeamNode[];
  readonly beams: readonly ParsedJbeamBeam[];
  readonly maxGershgorinRatio: number;
  readonly maxPairwiseRatio: number;
  readonly unstableNodeCount: number;
  readonly repairedMaxRatio: number;
}

export type SuballocResourceKind = "linear" | "optimal";

export interface ParsedSuballocBlock {
  readonly id: string;
  readonly kind: SuballocResourceKind;
  readonly size: number;
  readonly align: number;
  readonly candidateOffset: number;
  readonly repairedOffset: number;
  readonly candidateAliased: boolean;
}

export interface ParsedSuballocStepSnapshot {
  readonly step: number;
  readonly label: string;
  readonly liveBlocks: readonly ParsedSuballocBlock[];
  readonly candidatePageStates: readonly number[];
  readonly repairedPageStates: readonly number[];
  readonly candidateCollisionPages: readonly number[];
  readonly repairedCollisionPages: readonly number[];
  readonly candidateOverlapCount: number;
  readonly candidateUsedBytes: number;
  readonly repairedUsedBytes: number;
}

export interface ParsedSuballocOverlay {
  readonly capacity: number;
  readonly granularity: number;
  readonly pageCount: number;
  readonly opCount: number;
  readonly steps: readonly ParsedSuballocStepSnapshot[];
  readonly peakCandidateCollisions: number;
  readonly peakRepairedCollisions: number;
}

export type DetectedTraceKind =
  | "physdeck-trace-v1"
  | "jbeam-vehicle"
  | "gpu-suballocator";

export interface TraceParseSuccess {
  readonly ok: true;
  readonly detectedKind: DetectedTraceKind;
  readonly trace: PhysDeckTraceV1;
  readonly compactJson: string;
  readonly jbeamOverlay?: ParsedJbeamOverlay;
  readonly suballocOverlay?: ParsedSuballocOverlay;
}

export interface TraceParseFailure {
  readonly ok: false;
  readonly error: string;
}

export type TraceParseResult = TraceParseSuccess | TraceParseFailure;

function isRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function isUnknownArray(val: unknown): val is readonly unknown[] {
  return Array.isArray(val);
}

function isFiniteNum(val: unknown): val is number {
  return typeof val === "number" && Number.isFinite(val);
}

function alignUp(value: number, alignment: number): number {
  const safeAlign = Math.max(1, Math.floor(alignment));
  const rem = value % safeAlign;
  return rem === 0 ? value : value + (safeAlign - rem);
}

/**
 * UTF-8 safe URL-base64 encoder (`+` -> `-`, `/` -> `_`, stripped `=` padding).
 */
export function encodeBase64UrlUtf8(text: string): string {
  const bytes = new TextEncoder().encode(text);
  const chunkSize = 0x4000;
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
    let bin = "";
    for (const b of slice) {
      bin += String.fromCharCode(b);
    }
    chunks.push(bin);
  }
  const base64 = btoa(chunks.join(""));
  return base64.replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/u, "");
}

/**
 * UTF-8 safe URL-base64 decoder. Returns null on malformed characters,
 * oversized payloads, padding anomalies, or invalid UTF-8 byte sequences.
 */
export function decodeBase64UrlUtf8(encoded: string): string | null {
  const trimmed = encoded.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > MAX_TRACE_DECODE_B64_CHARS ||
    !/^[A-Za-z0-9\-_]+={0,2}$/u.test(trimmed)
  ) {
    return null;
  }

  const stripped = trimmed.replace(/=+$/u, "");
  const mod = stripped.length % 4;
  if (mod === 1) {
    return null;
  }
  const padLen = mod === 0 ? 0 : 4 - mod;
  const standard = stripped.replaceAll("-", "+").replaceAll("_", "/") + "=".repeat(padLen);

  try {
    const binary = atob(standard);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

/**
 * Encodes a trace or compact JSON text as a `#trace=<base64url>` parameter value
 * when the encoded result stays within the URL length budget (default 8 KB).
 */
export function encodeTracePermalinkParam(
  traceOrCompactJson: PhysDeckTraceV1 | string,
  maxChars = MAX_TRACE_PERMALINK_CHARS,
): string | null {
  const jsonText =
    typeof traceOrCompactJson === "string"
      ? traceOrCompactJson
      : JSON.stringify(traceOrCompactJson);
  if (jsonText.length === 0 || jsonText.length > maxChars * 2) {
    return null;
  }
  const encoded = encodeBase64UrlUtf8(jsonText);
  return encoded.length <= maxChars ? encoded : null;
}

/**
 * Decodes and parses a `#trace=<base64url>` value without ever throwing.
 */
export function decodeTracePermalinkParam(encoded: string): TraceParseResult {
  const decoded = decodeBase64UrlUtf8(encoded);
  if (decoded === null) {
    return {
      ok: false,
      error: "Malformed base64url trace parameter",
    };
  }
  return parseTraceInput(decoded);
}

interface SjsonToken {
  readonly kind:
    | "lbrace"
    | "rbrace"
    | "lbrack"
    | "rbrack"
    | "colon"
    | "comma"
    | "string"
    | "bare";
  readonly text: string;
}

function tokenizeSjson(input: string): SjsonToken[] | null {
  const tokens: SjsonToken[] = [];
  const n = input.length;
  let i = 0;

  while (i < n) {
    const ch = input[i];
    if (ch === undefined) {
      break;
    }

    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n" || ch === "\uFEFF") {
      i += 1;
      continue;
    }

    // Strip // line comments and /* block comments */ common in BeamNG .jbeam files
    if (ch === "/" && input[i + 1] === "/") {
      i += 2;
      while (i < n && input[i] !== "\n") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && input[i + 1] === "*") {
      i += 2;
      let closed = false;
      while (i + 1 < n) {
        if (input[i] === "*" && input[i + 1] === "/") {
          i += 2;
          closed = true;
          break;
        }
        i += 1;
      }
      if (!closed) {
        return null;
      }
      continue;
    }

    if (ch === "{") {
      tokens.push({ kind: "lbrace", text: "{" });
      i += 1;
      continue;
    }
    if (ch === "}") {
      tokens.push({ kind: "rbrace", text: "}" });
      i += 1;
      continue;
    }
    if (ch === "[") {
      tokens.push({ kind: "lbrack", text: "[" });
      i += 1;
      continue;
    }
    if (ch === "]") {
      tokens.push({ kind: "rbrack", text: "]" });
      i += 1;
      continue;
    }
    if (ch === ":") {
      tokens.push({ kind: "colon", text: ":" });
      i += 1;
      continue;
    }
    if (ch === "," || ch === ";") {
      tokens.push({ kind: "comma", text: "," });
      i += 1;
      continue;
    }

    if (ch === '"') {
      let rawStr = '"';
      i += 1;
      let terminated = false;
      while (i < n) {
        const sc = input[i];
        if (sc === undefined) {
          break;
        }
        if (sc === "\\") {
          const nextChar = input[i + 1];
          if (nextChar === undefined) {
            return null;
          }
          rawStr += sc + nextChar;
          i += 2;
          continue;
        }
        if (sc === '"') {
          rawStr += '"';
          i += 1;
          terminated = true;
          break;
        }
        if (sc === "\n" || sc === "\r") {
          return null;
        }
        rawStr += sc;
        i += 1;
      }
      if (!terminated) {
        return null;
      }
      tokens.push({ kind: "string", text: rawStr });
      continue;
    }

    // Bare number, literal, or SJSON identifier
    let bare = "";
    while (i < n) {
      const bc = input[i];
      if (
        bc === undefined ||
        bc === " " ||
        bc === "\t" ||
        bc === "\r" ||
        bc === "\n" ||
        bc === "{" ||
        bc === "}" ||
        bc === "[" ||
        bc === "]" ||
        bc === ":" ||
        bc === "," ||
        bc === ";" ||
        bc === '"' ||
        (bc === "/" && (input[i + 1] === "/" || input[i + 1] === "*"))
      ) {
        break;
      }
      bare += bc;
      i += 1;
    }
    if (bare.length === 0) {
      return null;
    }
    tokens.push({ kind: "bare", text: bare });
  }

  return tokens;
}

function isValueEnd(kind: SjsonToken["kind"]): boolean {
  return kind === "string" || kind === "bare" || kind === "rbrace" || kind === "rbrack";
}

function isValueOrKeyStart(kind: SjsonToken["kind"]): boolean {
  return kind === "string" || kind === "bare" || kind === "lbrace" || kind === "lbrack";
}

function formatBareValue(raw: string): string {
  if (raw === "true" || raw === "false" || raw === "null") {
    return raw;
  }
  const normalized = raw.startsWith("+") ? raw.slice(1) : raw;
  const leadingZeroFloat = normalized.startsWith(".")
    ? `0${normalized}`
    : normalized.startsWith("-.")
      ? `-0.${normalized.slice(2)}`
      : normalized;
  if (/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/u.test(leadingZeroFloat)) {
    return leadingZeroFloat;
  }
  return JSON.stringify(raw);
}

/**
 * Parses standard JSON or BeamNG SJSON-subset syntax (line/block comments,
 * trailing commas, newline-delimited entries without commas, and unquoted keys).
 */
export function parseJsonOrSjson(raw: string): unknown {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error("Empty input");
  }
  try {
    return JSON.parse(trimmed) as unknown;
  } catch {
    // Fall back to SJSON token normalization
  }

  const rawTokens = tokenizeSjson(trimmed);
  if (rawTokens === null || rawTokens.length === 0) {
    throw new Error("Malformed JSON or SJSON tokens");
  }

  // Wrap top-level key-value SJSON files that omit outer braces
  const firstTok = rawTokens[0];
  const secondTok = rawTokens[1];
  const tokens: SjsonToken[] =
    firstTok !== undefined &&
    (firstTok.kind === "string" || firstTok.kind === "bare") &&
    secondTok?.kind === "colon"
      ? [{ kind: "lbrace", text: "{" }, ...rawTokens, { kind: "rbrace", text: "}" }]
      : rawTokens;

  // Strip redundant or trailing commas and insert missing commas between adjacent values
  const cleaned: SjsonToken[] = [];
  for (const tok of tokens) {
    const prev = cleaned[cleaned.length - 1];
    if (tok.kind === "comma") {
      if (
        prev === undefined ||
        prev.kind === "comma" ||
        prev.kind === "lbrace" ||
        prev.kind === "lbrack" ||
        prev.kind === "colon"
      ) {
        continue;
      }
      cleaned.push(tok);
      continue;
    }

    if ((tok.kind === "rbrace" || tok.kind === "rbrack") && prev?.kind === "comma") {
      cleaned.pop();
    } else if (
      prev !== undefined &&
      isValueEnd(prev.kind) &&
      isValueOrKeyStart(tok.kind)
    ) {
      cleaned.push({ kind: "comma", text: "," });
    }

    cleaned.push(tok);
  }

  if (cleaned[cleaned.length - 1]?.kind === "comma") {
    cleaned.pop();
  }

  const out: string[] = [];
  for (let idx = 0; idx < cleaned.length; idx += 1) {
    const tok = cleaned[idx];
    if (tok === undefined) {
      continue;
    }
    if (tok.kind === "bare") {
      const next = cleaned[idx + 1];
      if (next?.kind === "colon") {
        out.push(JSON.stringify(tok.text));
      } else {
        out.push(formatBareValue(tok.text));
      }
    } else {
      out.push(tok.text);
    }
  }

  return JSON.parse(out.join("")) as unknown;
}

function parseVerdict(raw: unknown): TraceVerdict | null {
  if (
    raw === "PASS" ||
    raw === "HOLD" ||
    raw === "INSUFFICIENT_POWER" ||
    raw === "FAIL"
  ) {
    return raw;
  }
  return null;
}

function parseMetricStatus(raw: unknown): MetricStatus {
  if (raw === "alarm" || raw === "warn" || raw === "ok") {
    return raw;
  }
  return "ok";
}

function parseNumericArray(raw: unknown): number[] | null {
  if (!isUnknownArray(raw)) {
    return null;
  }
  const nums: number[] = [];
  for (const item of raw) {
    if (!isFiniteNum(item)) {
      return null;
    }
    nums.push(item);
  }
  return nums;
}

function parsePhysDeckTraceV1Object(obj: Record<string, unknown>): TraceParseResult {
  const source = typeof obj.source === "string" && obj.source.trim().length > 0
    ? obj.source.trim()
    : "external";
  const version = typeof obj.version === "string" && obj.version.trim().length > 0
    ? obj.version.trim()
    : "1.1.0";
  const rawGate = typeof obj.gateName === "string"
    ? obj.gateName
    : typeof obj.gate_name === "string"
      ? obj.gate_name
      : "";
  const gateName = rawGate.trim();
  if (gateName.length === 0) {
    return { ok: false, error: "physdeck.trace.v1 requires a non-empty gateName" };
  }

  const verdict = parseVerdict(obj.verdict);
  if (verdict === null) {
    return {
      ok: false,
      error: "physdeck.trace.v1 verdict must be PASS, HOLD, INSUFFICIENT_POWER, or FAIL",
    };
  }

  const title = typeof obj.title === "string" && obj.title.trim().length > 0
    ? obj.title.trim()
    : gateName;
  const summary = typeof obj.summary === "string" && obj.summary.trim().length > 0
    ? obj.summary.trim()
    : `${gateName} reported ${verdict}`;

  const rawTargetDeck = typeof obj.targetDeck === "string"
    ? obj.targetDeck.trim()
    : typeof obj.target_deck === "string"
      ? obj.target_deck.trim()
      : "";

  if (!isUnknownArray(obj.frames) || obj.frames.length === 0) {
    return { ok: false, error: "physdeck.trace.v1 requires a non-empty frames array" };
  }

  const frames: PhysDeckTraceFrame[] = [];
  for (let i = 0; i < obj.frames.length; i += 1) {
    const rawFrame = obj.frames[i];
    if (!isRecord(rawFrame)) {
      return { ok: false, error: `Frame ${i} must be an object` };
    }
    const step = isFiniteNum(rawFrame.step) ? Math.floor(rawFrame.step) : i;
    const label =
      typeof rawFrame.label === "string" && rawFrame.label.trim().length > 0
        ? rawFrame.label.trim()
        : `Step ${step}`;
    const values = parseNumericArray(rawFrame.values);
    if (values === null || values.length === 0) {
      return { ok: false, error: `Frame ${i} requires a non-empty finite values array` };
    }

    let reference: readonly number[] | undefined;
    if (rawFrame.reference !== undefined && rawFrame.reference !== null) {
      const parsedRef = parseNumericArray(rawFrame.reference);
      if (parsedRef === null) {
        return { ok: false, error: `Frame ${i} reference must contain finite numbers` };
      }
      reference = parsedRef;
    }

    let defect: number | undefined;
    if (rawFrame.defect !== undefined && rawFrame.defect !== null) {
      if (!isFiniteNum(rawFrame.defect)) {
        return { ok: false, error: `Frame ${i} defect must be a finite number` };
      }
      defect = rawFrame.defect;
    }

    const builtFrame: PhysDeckTraceFrame = {
      step,
      label,
      values,
      ...(reference !== undefined ? { reference } : {}),
      ...(defect !== undefined ? { defect } : {}),
    };
    frames.push(builtFrame);
  }

  let metrics: readonly DeckMetric[] | undefined;
  if (isUnknownArray(obj.metrics)) {
    const parsedMetrics: DeckMetric[] = [];
    for (const rawM of obj.metrics) {
      if (
        isRecord(rawM) &&
        typeof rawM.label === "string" &&
        (typeof rawM.value === "string" || isFiniteNum(rawM.value))
      ) {
        parsedMetrics.push({
          label: rawM.label,
          value: String(rawM.value),
          status: parseMetricStatus(rawM.status),
        });
      }
    }
    if (parsedMetrics.length > 0) {
      metrics = parsedMetrics;
    }
  }

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source,
    version,
    title,
    gateName,
    verdict,
    summary,
    ...(rawTargetDeck.length > 0 ? { targetDeck: rawTargetDeck } : {}),
    frames,
    ...(metrics !== undefined ? { metrics } : {}),
  };

  return {
    ok: true,
    detectedKind: "physdeck-trace-v1",
    trace,
    compactJson: JSON.stringify(trace),
  };
}

interface RawNodeDraft {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly massKg: number;
  readonly pinned: boolean;
}

interface RawBeamDraft {
  readonly id1: string;
  readonly id2: string;
  readonly beamSpring: number;
  readonly beamDamp: number;
}

function readNodeWeightFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.nodeWeight, mod.mass_kg, mod.massKg, mod.mass];
  for (const c of candidates) {
    if (isFiniteNum(c) && c > 0) {
      return c;
    }
  }
  return fallback;
}

function readPinnedFromModifier(mod: Record<string, unknown>, fallback: boolean): boolean {
  if (typeof mod.fixed === "boolean") {
    return mod.fixed;
  }
  if (typeof mod.pinned === "boolean") {
    return mod.pinned;
  }
  return fallback;
}

function readBeamSpringFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.beamSpring, mod.spring, mod.stiffness];
  for (const c of candidates) {
    if (isFiniteNum(c) && c >= 0) {
      return c;
    }
  }
  return fallback;
}

function readBeamDampFromModifier(mod: Record<string, unknown>, fallback: number): number {
  const candidates = [mod.beamDamp, mod.damp, mod.damping];
  for (const c of candidates) {
    if (isFiniteNum(c) && c >= 0) {
      return c;
    }
  }
  return fallback;
}

function collectJbeamParts(
  root: Record<string, unknown>,
): { partNames: string[]; parts: Record<string, unknown>[]; dtSec: number } | null {
  const rawDt = isFiniteNum(root.dt)
    ? root.dt
    : isFiniteNum(root.dt_s)
      ? root.dt_s
      : isFiniteNum(root.physics_hz) && root.physics_hz > 0
        ? 1.0 / root.physics_hz
        : JBEAM_DEFAULT_DT_SEC;
  const dtSec = rawDt > 0 && rawDt <= 0.1 ? rawDt : JBEAM_DEFAULT_DT_SEC;

  if (Array.isArray(root.nodes) || Array.isArray(root.beams)) {
    const name = typeof root.partName === "string" ? root.partName : "jbeam_part";
    return { partNames: [name], parts: [root], dtSec };
  }

  const partNames: string[] = [];
  const parts: Record<string, unknown>[] = [];
  for (const [key, val] of Object.entries(root)) {
    if (isRecord(val) && (Array.isArray(val.nodes) || Array.isArray(val.beams))) {
      partNames.push(key);
      parts.push(val);
    }
  }
  if (parts.length === 0) {
    return null;
  }
  return { partNames, parts, dtSec };
}

function parseJbeamVehicleTrace(root: Record<string, unknown>): TraceParseResult {
  const collected = collectJbeamParts(root);
  if (collected === null) {
    return { ok: false, error: "No JBeam nodes or beams sections found" };
  }

  const dtSec = collected.dtSec;
  const nodeMap = new Map<string, RawNodeDraft>();
  const rawBeams: RawBeamDraft[] = [];

  for (const part of collected.parts) {
    let curWeight = 2.5;
    let curPinned = false;
    const nodesArr = isUnknownArray(part.nodes) ? part.nodes : [];

    for (const row of nodesArr) {
      if (isRecord(row)) {
        const rawId = typeof row.id === "string" ? row.id.trim() : "";
        if (rawId.length === 0) {
          curWeight = readNodeWeightFromModifier(row, curWeight);
          curPinned = readPinnedFromModifier(row, curPinned);
          continue;
        }
        const id = rawId;
        const posArr = isUnknownArray(row.pos) ? row.pos : null;
        const x = isFiniteNum(row.x)
          ? row.x
          : isFiniteNum(row.posX)
            ? row.posX
            : isFiniteNum(posArr?.[0])
              ? posArr[0]
              : 0;
        const y = isFiniteNum(row.y)
          ? row.y
          : isFiniteNum(row.posY)
            ? row.posY
            : isFiniteNum(posArr?.[1])
              ? posArr[1]
              : 0;
        const z = isFiniteNum(row.z)
          ? row.z
          : isFiniteNum(row.posZ)
            ? row.posZ
            : isFiniteNum(posArr?.[2])
              ? posArr[2]
              : 0;
        const massKg = readNodeWeightFromModifier(row, curWeight);
        const pinned = readPinnedFromModifier(row, curPinned);
        nodeMap.set(id, { id, x, y, z, massKg, pinned });
      } else if (isUnknownArray(row) && row.length >= 4) {
        const first = row[0];
        if (typeof first !== "string") {
          continue;
        }
        const id = first.trim();
        // Skip BeamNG table header rows such as ["id", "posX", "posY", "posZ"]
        if (
          id.length === 0 ||
          (id.toLowerCase() === "id" && typeof row[1] === "string")
        ) {
          continue;
        }
        const x = Number(row[1]);
        const y = Number(row[2]);
        const z = Number(row[3]);
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
          continue;
        }
        let massKg = curWeight;
        let pinned = curPinned;
        const tail = row[4];
        if (isFiniteNum(tail) && tail > 0) {
          massKg = tail;
        } else if (isRecord(tail)) {
          massKg = readNodeWeightFromModifier(tail, curWeight);
          pinned = readPinnedFromModifier(tail, curPinned);
        }
        nodeMap.set(id, { id, x, y, z, massKg, pinned });
      }
    }

    let curSpring = 150000;
    let curDamp = 120;
    const beamsArr = isUnknownArray(part.beams) ? part.beams : [];

    for (const row of beamsArr) {
      if (isRecord(row)) {
        const rawN1 =
          typeof row.n1 === "string"
            ? row.n1
            : typeof row.id1 === "string"
              ? row.id1
              : typeof row["id1:"] === "string"
                ? row["id1:"]
                : "";
        const rawN2 =
          typeof row.n2 === "string"
            ? row.n2
            : typeof row.id2 === "string"
              ? row.id2
              : typeof row["id2:"] === "string"
                ? row["id2:"]
                : "";
        if (rawN1.trim().length === 0 || rawN2.trim().length === 0) {
          curSpring = readBeamSpringFromModifier(row, curSpring);
          curDamp = readBeamDampFromModifier(row, curDamp);
          continue;
        }
        const beamSpring = readBeamSpringFromModifier(row, curSpring);
        const beamDamp = readBeamDampFromModifier(row, curDamp);
        rawBeams.push({
          id1: rawN1.trim(),
          id2: rawN2.trim(),
          beamSpring,
          beamDamp,
        });
      } else if (isUnknownArray(row) && row.length >= 2) {
        const first = row[0];
        const second = row[1];
        if (typeof first !== "string" || typeof second !== "string") {
          continue;
        }
        const id1 = first.trim();
        const id2 = second.trim();
        const lower1 = id1.toLowerCase();
        const lower2 = id2.toLowerCase();
        if (
          id1.length === 0 ||
          id2.length === 0 ||
          ((lower1 === "id1" || lower1 === "id1:" || lower1 === "n1") &&
            (lower2 === "id2" || lower2 === "id2:" || lower2 === "n2"))
        ) {
          continue;
        }
        let beamSpring = curSpring;
        let beamDamp = curDamp;
        if (isFiniteNum(row[2]) && row[2] >= 0) {
          beamSpring = row[2];
          if (isFiniteNum(row[3]) && row[3] >= 0) {
            beamDamp = row[3];
          }
        } else if (isRecord(row[2])) {
          beamSpring = readBeamSpringFromModifier(row[2], curSpring);
          beamDamp = readBeamDampFromModifier(row[2], curDamp);
        }
        rawBeams.push({ id1, id2, beamSpring, beamDamp });
      }
    }
  }

  if (nodeMap.size < 2) {
    return { ok: false, error: "JBeam graph requires at least two valid nodes" };
  }

  const draftNodes = Array.from(nodeMap.values());
  const indexById = new Map<string, number>();
  for (let i = 0; i < draftNodes.length; i += 1) {
    const nd = draftNodes[i];
    if (nd !== undefined) {
      indexById.set(nd.id, i);
    }
  }

  const validBeams: {
    id1: string;
    id2: string;
    idx1: number;
    idx2: number;
    beamSpring: number;
    beamDamp: number;
  }[] = [];

  for (const b of rawBeams) {
    if (b.id1 === b.id2) {
      continue;
    }
    const idx1 = indexById.get(b.id1);
    const idx2 = indexById.get(b.id2);
    if (idx1 === undefined || idx2 === undefined) {
      continue;
    }
    validBeams.push({
      id1: b.id1,
      id2: b.id2,
      idx1,
      idx2,
      beamSpring: b.beamSpring,
      beamDamp: b.beamDamp,
    });
  }

  if (validBeams.length === 0) {
    return { ok: false, error: "JBeam graph contains zero valid beams between declared nodes" };
  }

  const dtSq = dtSec * dtSec;
  const degree = new Int32Array(draftNodes.length);
  const sumSpring = new Float64Array(draftNodes.length);

  for (const b of validBeams) {
    degree[b.idx1] = (degree[b.idx1] ?? 0) + 1;
    degree[b.idx2] = (degree[b.idx2] ?? 0) + 1;
    sumSpring[b.idx1] = (sumSpring[b.idx1] ?? 0) + b.beamSpring;
    sumSpring[b.idx2] = (sumSpring[b.idx2] ?? 0) + b.beamSpring;
  }

  const rawRatios = new Float64Array(draftNodes.length);
  let maxGershgorinRatio = 0;
  let unstableNodeCount = 0;
  let criticalNodeIdx = 0;

  for (let i = 0; i < draftNodes.length; i += 1) {
    const nd = draftNodes[i];
    if (nd === undefined || nd.pinned) {
      rawRatios[i] = 0;
      continue;
    }
    // r_i = dt^2 * sum_j (2 * k_ij / m_i)
    const r = dtSq * ((2.0 * (sumSpring[i] ?? 0)) / Math.max(1e-6, nd.massKg));
    rawRatios[i] = r;
    if (r > maxGershgorinRatio) {
      maxGershgorinRatio = r;
      criticalNodeIdx = i;
    }
    if (r > JBEAM_GERSHGORIN_LIMIT) {
      unstableNodeCount += 1;
    }
  }

  // Compute repaired beam stiffnesses guaranteeing r_i <= JBEAM_REPAIRED_TARGET_RATIO (1.60 < 2.0)
  const repairedSumSpring = new Float64Array(draftNodes.length);
  const parsedBeams: ParsedJbeamBeam[] = [];
  let maxPairwiseRatio = 0;

  for (const b of validBeams) {
    const n1 = draftNodes[b.idx1];
    const n2 = draftNodes[b.idx2];
    const inv1 = n1 !== undefined && !n1.pinned ? 1.0 / Math.max(1e-6, n1.massKg) : 0;
    const inv2 = n2 !== undefined && !n2.pinned ? 1.0 / Math.max(1e-6, n2.massKg) : 0;
    const pairwiseRatio = dtSq * b.beamSpring * (inv1 + inv2);
    if (pairwiseRatio > maxPairwiseRatio) {
      maxPairwiseRatio = pairwiseRatio;
    }

    const endpointPeakRatio = Math.max(rawRatios[b.idx1] ?? 0, rawRatios[b.idx2] ?? 0);
    const scale =
      maxGershgorinRatio > JBEAM_GERSHGORIN_LIMIT &&
      endpointPeakRatio > JBEAM_REPAIRED_TARGET_RATIO
        ? JBEAM_REPAIRED_TARGET_RATIO / endpointPeakRatio
        : 1.0;
    const repairedSpring = b.beamSpring * scale;
    repairedSumSpring[b.idx1] = (repairedSumSpring[b.idx1] ?? 0) + repairedSpring;
    repairedSumSpring[b.idx2] = (repairedSumSpring[b.idx2] ?? 0) + repairedSpring;

    parsedBeams.push({
      id1: b.id1,
      id2: b.id2,
      idx1: b.idx1,
      idx2: b.idx2,
      beamSpring: b.beamSpring,
      repairedSpring,
      beamDamp: b.beamDamp,
      pairwiseRatio,
    });
  }

  let repairedMaxRatio = 0;
  const parsedNodes: ParsedJbeamNode[] = [];
  for (let i = 0; i < draftNodes.length; i += 1) {
    const nd = draftNodes[i];
    if (nd === undefined) {
      continue;
    }
    const gRatio = rawRatios[i] ?? 0;
    const repRatio = nd.pinned
      ? 0
      : dtSq * ((2.0 * (repairedSumSpring[i] ?? 0)) / Math.max(1e-6, nd.massKg));
    if (repRatio > repairedMaxRatio) {
      repairedMaxRatio = repRatio;
    }
    parsedNodes.push({
      id: nd.id,
      x: nd.x,
      y: nd.y,
      z: nd.z,
      massKg: nd.massKg,
      pinned: nd.pinned,
      degree: degree[i] ?? 0,
      sumSpring: sumSpring[i] ?? 0,
      gershgorinRatio: gRatio,
      repairedRatio: repRatio,
    });
  }

  // Simulate 20 explicit Verlet 2000 Hz substeps around rest from a 1 mm impulse on criticalNodeIdx
  const simSteps = 20;
  const candDisp = new Float64Array(parsedNodes.length);
  const candPrev = new Float64Array(parsedNodes.length);
  const repDisp = new Float64Array(parsedNodes.length);
  const repPrev = new Float64Array(parsedNodes.length);
  candDisp[criticalNodeIdx] = 0.001;
  repDisp[criticalNodeIdx] = 0.001;

  const trackedIndices = parsedNodes
    .map((node, idx) => ({ idx, r: node.gershgorinRatio }))
    .sort((a, b) => b.r - a.r)
    .slice(0, Math.min(16, parsedNodes.length))
    .map((item) => item.idx);

  const frames: PhysDeckTraceFrame[] = [];
  for (let step = 0; step < simSteps; step += 1) {
    const values: number[] = [];
    const reference: number[] = [];
    for (const idx of trackedIndices) {
      const nd = parsedNodes[idx];
      // Report coupled nodal amplification / Gershgorin envelope
      const ampCand = Math.min(12.0, (nd?.gershgorinRatio ?? 0) * (1.0 + Math.abs(candDisp[idx] ?? 0) * 80.0));
      const ampRep = Math.min(12.0, (nd?.repairedRatio ?? 0) * (1.0 + Math.abs(repDisp[idx] ?? 0) * 80.0));
      values.push(Number(ampCand.toFixed(4)));
      reference.push(Number(ampRep.toFixed(4)));
    }
    const maxCandExc = Math.abs(candDisp[criticalNodeIdx] ?? 0) * 1000.0;
    const defect = Number(
      (Math.max(0, maxGershgorinRatio - JBEAM_GERSHGORIN_LIMIT) + maxCandExc * 0.05).toFixed(4),
    );
    frames.push({
      step,
      label: `t = ${(step * dtSec * 1000).toFixed(2)} ms`,
      values,
      reference,
      defect,
    });

    // Advance 1D linearized nodal displacement along coupled spring modes
    const candForce = new Float64Array(parsedNodes.length);
    const repForce = new Float64Array(parsedNodes.length);
    for (const b of parsedBeams) {
      const dc = (candDisp[b.idx2] ?? 0) - (candDisp[b.idx1] ?? 0);
      candForce[b.idx1] = (candForce[b.idx1] ?? 0) + b.beamSpring * dc;
      candForce[b.idx2] = (candForce[b.idx2] ?? 0) - b.beamSpring * dc;

      const dr = (repDisp[b.idx2] ?? 0) - (repDisp[b.idx1] ?? 0);
      repForce[b.idx1] = (repForce[b.idx1] ?? 0) + b.repairedSpring * dr;
      repForce[b.idx2] = (repForce[b.idx2] ?? 0) - b.repairedSpring * dr;
    }

    for (let i = 0; i < parsedNodes.length; i += 1) {
      const nd = parsedNodes[i];
      if (nd === undefined || nd.pinned) {
        continue;
      }
      const invM = 1.0 / Math.max(1e-6, nd.massKg);
      const curC = candDisp[i] ?? 0;
      const prvC = candPrev[i] ?? 0;
      const nextC = Math.max(-0.25, Math.min(0.25, 2.0 * curC - prvC + dtSq * (candForce[i] ?? 0) * invM));
      candPrev[i] = curC;
      candDisp[i] = nextC;

      const curR = repDisp[i] ?? 0;
      const prvR = repPrev[i] ?? 0;
      const nextR = Math.max(-0.25, Math.min(0.25, 2.0 * curR - prvR + dtSq * (repForce[i] ?? 0) * invM));
      repPrev[i] = curR;
      repDisp[i] = nextR;
    }
  }

  const partLabel = collected.partNames.join(", ");
  const verdict: TraceVerdict =
    maxGershgorinRatio > JBEAM_GERSHGORIN_LIMIT
      ? "FAIL"
      : maxGershgorinRatio > JBEAM_WARN_RATIO
        ? "HOLD"
        : "PASS";

  const critNode = parsedNodes[criticalNodeIdx];
  const summary =
    verdict === "FAIL"
      ? `Node ${critNode?.id ?? "hub"} reaches Gershgorin ratio r = ${maxGershgorinRatio.toFixed(2)} > 2.00 across ${critNode?.degree ?? 0} coupled beams while max pairwise beam ratio stays at ${maxPairwiseRatio.toFixed(2)}.`
      : `All ${parsedNodes.length} nodes satisfy the 2000 Hz explicit Verlet Gershgorin bound (max r = ${maxGershgorinRatio.toFixed(2)} <= 2.00).`;

  const metrics: readonly DeckMetric[] = [
    {
      label: "Max Gershgorin Ratio r_i",
      value: `${maxGershgorinRatio.toFixed(2)} / 2.00`,
      status:
        maxGershgorinRatio > JBEAM_GERSHGORIN_LIMIT
          ? "alarm"
          : maxGershgorinRatio > JBEAM_WARN_RATIO
            ? "warn"
            : "ok",
    },
    {
      label: "Pairwise Beam Ratio Max",
      value: `${maxPairwiseRatio.toFixed(2)} / 2.00`,
      status: maxPairwiseRatio > JBEAM_GERSHGORIN_LIMIT ? "alarm" : "ok",
    },
    {
      label: "Unstable Nodes (r_i > 2.0)",
      value: `${unstableNodeCount} of ${parsedNodes.length}`,
      status: unstableNodeCount > 0 ? "alarm" : "ok",
    },
    {
      label: "Repaired Max Ratio",
      value: `${repairedMaxRatio.toFixed(2)} / 2.00`,
      status: "ok",
    },
  ];

  const overlay: ParsedJbeamOverlay = {
    partName: partLabel,
    dtSec,
    nodes: parsedNodes,
    beams: parsedBeams,
    maxGershgorinRatio,
    maxPairwiseRatio,
    unstableNodeCount,
    repairedMaxRatio,
  };

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "jbeam-loader",
    version: "1.1.0",
    title: `JBeam 2000 Hz Stability Audit (${partLabel})`,
    gateName: "physics.jbeam_2000hz_stability",
    verdict,
    summary,
    targetDeck: "jbeam-ffb",
    frames,
    metrics,
  };

  return {
    ok: true,
    detectedKind: "jbeam-vehicle",
    trace,
    compactJson: JSON.stringify(root),
    jbeamOverlay: overlay,
  };
}

interface InternalLiveAlloc {
  readonly id: string;
  readonly kind: SuballocResourceKind;
  readonly offset: number;
  readonly size: number;
  readonly align: number;
}

interface InternalFreeInterval {
  offset: number;
  size: number;
}

function insertAllocByOffset(list: InternalLiveAlloc[], item: InternalLiveAlloc): void {
  let idx = 0;
  while (idx < list.length && (list[idx]?.offset ?? 0) < item.offset) {
    idx += 1;
  }
  list.splice(idx, 0, item);
}

function removeAndCoalesceFreeList(
  freeList: InternalFreeInterval[],
  offset: number,
  size: number,
): void {
  let idx = 0;
  while (idx < freeList.length && (freeList[idx]?.offset ?? 0) < offset) {
    idx += 1;
  }
  const restored: InternalFreeInterval = { offset, size };
  freeList.splice(idx, 0, restored);

  const right = freeList[idx + 1];
  if (restored.offset + restored.size === right?.offset) {
    restored.size += right.size;
    freeList.splice(idx + 1, 1);
  }
  if (idx > 0) {
    const left = freeList[idx - 1];
    if (left !== undefined && left.offset + left.size === restored.offset) {
      left.size += restored.size;
      freeList.splice(idx, 1);
    }
  }
}

function allocateFromFreeList(
  liveAllocs: InternalLiveAlloc[],
  freeList: InternalFreeInterval[],
  id: string,
  kind: SuballocResourceKind,
  size: number,
  align: number,
  guardGranularity: boolean,
  granularity: number,
  explicitOffset?: number,
): InternalLiveAlloc | null {
  if (explicitOffset !== undefined && !guardGranularity) {
    // Carve explicit offset directly from any overlapping free intervals so recorded allocator offsets replay verbatim
    const end = explicitOffset + size;
    for (let i = freeList.length - 1; i >= 0; i -= 1) {
      const blk = freeList[i];
      if (blk === undefined) {
        continue;
      }
      const bStart = blk.offset;
      const bEnd = blk.offset + blk.size;
      if (explicitOffset < bEnd && end > bStart) {
        const pieces: InternalFreeInterval[] = [];
        if (explicitOffset > bStart) {
          pieces.push({ offset: bStart, size: explicitOffset - bStart });
        }
        if (end < bEnd) {
          pieces.push({ offset: end, size: bEnd - end });
        }
        freeList.splice(i, 1, ...pieces);
      }
    }
    const placed: InternalLiveAlloc = { id, kind, offset: explicitOffset, size, align };
    insertAllocByOffset(liveAllocs, placed);
    return placed;
  }

  for (let i = 0; i < freeList.length; i += 1) {
    const blk = freeList[i];
    if (blk === undefined || blk.size < size) {
      continue;
    }
    const freeStart = blk.offset;
    const freeEnd = freeStart + blk.size;
    let candStart = alignUp(freeStart, align);
    let maxAllowedEnd = freeEnd;

    if (guardGranularity) {
      // Find immediate left neighbor
      let prev: InternalLiveAlloc | undefined;
      for (const a of liveAllocs) {
        if (a.offset + a.size <= freeStart) {
          prev = a;
        } else {
          break;
        }
      }
      if (prev !== undefined && prev.kind !== kind) {
        const prevPage = Math.floor((prev.offset + prev.size - 1) / granularity);
        const minSafe = (prevPage + 1) * granularity;
        if (candStart < minSafe) {
          candStart = alignUp(minSafe, align);
        }
      }

      // Find immediate right neighbor
      let next: InternalLiveAlloc | undefined;
      for (const a of liveAllocs) {
        if (a.offset >= freeEnd) {
          next = a;
          break;
        }
      }
      if (next !== undefined && next.kind !== kind) {
        const nextPage = Math.floor(next.offset / granularity);
        const maxSafe = nextPage * granularity;
        if (maxSafe < maxAllowedEnd) {
          maxAllowedEnd = maxSafe;
        }
      }
    }

    if (candStart + size <= maxAllowedEnd) {
      const pieces: InternalFreeInterval[] = [];
      if (candStart > freeStart) {
        pieces.push({ offset: freeStart, size: candStart - freeStart });
      }
      if (candStart + size < freeEnd) {
        pieces.push({ offset: candStart + size, size: freeEnd - (candStart + size) });
      }
      freeList.splice(i, 1, ...pieces);
      const placed: InternalLiveAlloc = { id, kind, offset: candStart, size, align };
      insertAllocByOffset(liveAllocs, placed);
      return placed;
    }
  }

  return null;
}

function auditSuballocPages(
  liveAllocs: readonly InternalLiveAlloc[],
  capacity: number,
  granularity: number,
): {
  pageStates: number[];
  collisionPages: number[];
  overlapCount: number;
  usedBytes: number;
  collisionSet: Set<number>;
} {
  const pageCount = Math.max(1, Math.min(4096, Math.ceil(capacity / granularity)));
  const linCount = new Int32Array(pageCount);
  const optCount = new Int32Array(pageCount);

  let overlapCount = 0;
  let usedBytes = 0;

  for (let i = 0; i < liveAllocs.length; i += 1) {
    const a = liveAllocs[i];
    if (a === undefined) {
      continue;
    }
    usedBytes += a.size;
    if (a.offset < 0 || a.offset + a.size > capacity) {
      overlapCount += 1;
    }
    if (i + 1 < liveAllocs.length) {
      const nxt = liveAllocs[i + 1];
      if (nxt !== undefined && a.offset + a.size > nxt.offset) {
        overlapCount += 1;
      }
    }

    const p0 = Math.max(0, Math.floor(a.offset / granularity));
    const p1 = Math.min(pageCount - 1, Math.floor((a.offset + Math.max(1, a.size) - 1) / granularity));
    for (let p = p0; p <= p1; p += 1) {
      if (a.kind === "linear") {
        linCount[p] = (linCount[p] ?? 0) + 1;
      } else {
        optCount[p] = (optCount[p] ?? 0) + 1;
      }
    }
  }

  // Page codes match Deck 4: 0=free, 1=linear, 2=optimal, 3=same-kind shared, 4=collision
  const pageStates: number[] = [];
  const collisionPages: number[] = [];
  const collisionSet = new Set<number>();

  for (let p = 0; p < pageCount; p += 1) {
    const l = linCount[p] ?? 0;
    const o = optCount[p] ?? 0;
    if (l > 0 && o > 0) {
      pageStates.push(4);
      collisionPages.push(p);
      collisionSet.add(p);
    } else if (l + o > 1) {
      pageStates.push(3);
    } else if (l === 1) {
      pageStates.push(1);
    } else if (o === 1) {
      pageStates.push(2);
    } else {
      pageStates.push(0);
    }
  }

  return { pageStates, collisionPages, overlapCount, usedBytes, collisionSet };
}

function parseResourceKind(raw: unknown): SuballocResourceKind {
  if (raw === "optimal" || raw === "image" || raw === "texture" || raw === 1) {
    return "optimal";
  }
  return "linear";
}

function parseGpuSuballocatorTrace(root: Record<string, unknown>): TraceParseResult {
  if (!isUnknownArray(root.ops) || root.ops.length === 0) {
    return { ok: false, error: "GPU sub-allocator trace requires a non-empty ops array" };
  }

  const rawGran = isFiniteNum(root.granularity)
    ? root.granularity
    : isFiniteNum(root.bufferImageGranularity)
      ? root.bufferImageGranularity
      : isFiniteNum(root.pageGranularityBytes)
        ? root.pageGranularityBytes
        : 4096;
  const granularity = Math.max(64, Math.floor(rawGran));

  let totalRequested = 0;
  for (const op of root.ops) {
    if (isRecord(op) && isFiniteNum(op.size) && op.size > 0) {
      totalRequested += Math.floor(op.size) + granularity;
    }
  }

  const rawCap = isFiniteNum(root.capacity)
    ? root.capacity
    : isFiniteNum(root.arenaBytes)
      ? root.arenaBytes
      : Math.max(65536, alignUp(totalRequested * 2, granularity));
  const capacity = Math.max(granularity * 2, Math.floor(rawCap));
  // Ensure repaired arena has enough headroom if a tight toy capacity was passed
  const repairedCapacity = Math.max(capacity, alignUp(totalRequested * 2, granularity));

  const candLive: InternalLiveAlloc[] = [];
  const candFree: InternalFreeInterval[] = [{ offset: 0, size: capacity }];
  const repLive: InternalLiveAlloc[] = [];
  const repFree: InternalFreeInterval[] = [{ offset: 0, size: repairedCapacity }];

  const steps: ParsedSuballocStepSnapshot[] = [];
  const frames: PhysDeckTraceFrame[] = [];
  let peakCandidateCollisions = 0;
  let peakRepairedCollisions = 0;
  let totalCandidateOverlaps = 0;

  for (let i = 0; i < root.ops.length; i += 1) {
    const rawOp = root.ops[i];
    if (!isRecord(rawOp)) {
      return { ok: false, error: `Allocator op ${i} must be an object` };
    }
    const opType = typeof rawOp.op === "string" ? rawOp.op.trim().toLowerCase() : "alloc";
    let stepLabel: string;

    if (opType === "free" || opType === "dealloc" || opType === "release") {
      const targetId =
        typeof rawOp.id === "string" || isFiniteNum(rawOp.id)
          ? String(rawOp.id)
          : isFiniteNum(rawOp.index) && candLive[Math.floor(rawOp.index)] !== undefined
            ? (candLive[Math.floor(rawOp.index)]?.id ?? "")
            : (candLive[0]?.id ?? "");

      const cIdx = candLive.findIndex((a) => a.id === targetId);
      if (cIdx >= 0) {
        const removed = candLive.splice(cIdx, 1)[0];
        if (removed !== undefined) {
          removeAndCoalesceFreeList(candFree, removed.offset, removed.size);
        }
      }
      const rIdx = repLive.findIndex((a) => a.id === targetId);
      if (rIdx >= 0) {
        const removedR = repLive.splice(rIdx, 1)[0];
        if (removedR !== undefined) {
          removeAndCoalesceFreeList(repFree, removedR.offset, removedR.size);
        }
      }
      stepLabel = `free(${targetId || String(i)})`;
    } else if (opType === "alloc" || opType === "allocate") {
      if (!isFiniteNum(rawOp.size) || rawOp.size <= 0) {
        return { ok: false, error: `Allocator alloc op ${i} requires a positive size` };
      }
      const size = Math.max(1, Math.floor(rawOp.size));
      const align =
        isFiniteNum(rawOp.align) && rawOp.align > 0
          ? Math.floor(rawOp.align)
          : isFiniteNum(rawOp.alignment) && rawOp.alignment > 0
            ? Math.floor(rawOp.alignment)
            : 256;
      const kind = parseResourceKind(rawOp.kind ?? rawOp.resourceKind ?? rawOp.tiling);
      const id =
        typeof rawOp.id === "string" || isFiniteNum(rawOp.id)
          ? String(rawOp.id)
          : `b${i}`;
      const explicitOffset =
        isFiniteNum(rawOp.offset) && rawOp.offset >= 0 ? Math.floor(rawOp.offset) : undefined;

      allocateFromFreeList(
        candLive,
        candFree,
        id,
        kind,
        size,
        align,
        false,
        granularity,
        explicitOffset,
      );
      allocateFromFreeList(repLive, repFree, id, kind, size, align, true, granularity);
      stepLabel = `alloc ${id} (${kind}, ${size} B)`;
    } else {
      return { ok: false, error: `Unsupported allocator op '${opType}' at index ${i}` };
    }

    const displayCap = Math.max(capacity, ...repLive.map((b) => alignUp(b.offset + b.size, granularity)));
    const candAudit = auditSuballocPages(candLive, displayCap, granularity);
    const repAudit = auditSuballocPages(repLive, displayCap, granularity);

    peakCandidateCollisions = Math.max(
      peakCandidateCollisions,
      candAudit.collisionPages.length,
    );
    peakRepairedCollisions = Math.max(peakRepairedCollisions, repAudit.collisionPages.length);
    totalCandidateOverlaps += candAudit.overlapCount;

    const repById = new Map<string, InternalLiveAlloc>();
    for (const rb of repLive) {
      repById.set(rb.id, rb);
    }

    const mergedBlocks: ParsedSuballocBlock[] = candLive.map((cb) => {
      const p0 = Math.floor(cb.offset / granularity);
      const p1 = Math.floor((cb.offset + Math.max(1, cb.size) - 1) / granularity);
      let aliased = false;
      for (let p = p0; p <= p1; p += 1) {
        if (candAudit.collisionSet.has(p)) {
          aliased = true;
          break;
        }
      }
      const rb = repById.get(cb.id);
      return {
        id: cb.id,
        kind: cb.kind,
        size: cb.size,
        align: cb.align,
        candidateOffset: cb.offset,
        repairedOffset: rb?.offset ?? cb.offset,
        candidateAliased: aliased,
      };
    });

    const visiblePages = Math.min(32, candAudit.pageStates.length);
    steps.push({
      step: i,
      label: stepLabel,
      liveBlocks: mergedBlocks,
      candidatePageStates: candAudit.pageStates,
      repairedPageStates: repAudit.pageStates,
      candidateCollisionPages: candAudit.collisionPages,
      repairedCollisionPages: repAudit.collisionPages,
      candidateOverlapCount: candAudit.overlapCount,
      candidateUsedBytes: candAudit.usedBytes,
      repairedUsedBytes: repAudit.usedBytes,
    });

    frames.push({
      step: i,
      label: stepLabel,
      values: candAudit.pageStates.slice(0, visiblePages),
      reference: repAudit.pageStates.slice(0, visiblePages),
      defect: candAudit.collisionPages.length + candAudit.overlapCount,
    });
  }

  const pageCount = Math.max(1, Math.min(4096, Math.ceil(capacity / granularity)));
  const hasViolation = peakCandidateCollisions > 0 || totalCandidateOverlaps > 0;
  const verdict: TraceVerdict = hasViolation ? "FAIL" : "PASS";
  const summary = hasViolation
    ? `Detected ${peakCandidateCollisions} peak ${granularity} B bufferImageGranularity linear/optimal page-aliasing collisions across ${root.ops.length} allocator ops; two-sided page guard reduces collisions to ${peakRepairedCollisions}.`
    : `All ${root.ops.length} sub-allocator operations preserve disjoint byte intervals and ${granularity} B bufferImageGranularity separation.`;

  const lastStep = steps[steps.length - 1];
  const metrics: readonly DeckMetric[] = [
    {
      label: "4 KB Page-Aliasing Collisions",
      value: `${lastStep?.candidateCollisionPages.length ?? 0} live (${peakCandidateCollisions} peak)`,
      status: peakCandidateCollisions > 0 ? "alarm" : "ok",
    },
    {
      label: "Repaired Guard Collisions",
      value: `${peakRepairedCollisions} pages`,
      status: peakRepairedCollisions > 0 ? "alarm" : "ok",
    },
    {
      label: "Interval Overlaps",
      value: `${totalCandidateOverlaps}`,
      status: totalCandidateOverlaps > 0 ? "alarm" : "ok",
    },
    {
      label: "Granularity & Ops",
      value: `${granularity} B (${root.ops.length} ops)`,
      status: "ok",
    },
  ];

  const suballocOverlay: ParsedSuballocOverlay = {
    capacity,
    granularity,
    pageCount,
    opCount: root.ops.length,
    steps,
    peakCandidateCollisions,
    peakRepairedCollisions,
  };

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "gpu-suballoc-loader",
    version: "1.1.0",
    title: `Vulkan Sub-Allocator Trace (${granularity} B Granularity)`,
    gateName: "gpu_alloc.buffer_image_granularity",
    verdict,
    summary,
    targetDeck: "vram-suballoc",
    frames,
    metrics,
  };

  return {
    ok: true,
    detectedKind: "gpu-suballocator",
    trace,
    compactJson: JSON.stringify(root),
    suballocOverlay,
  };
}

/**
 * Auto-detects and parses:
 * 1. `physdeck.trace.v1` JSON envelopes (Invaria v1.1.0, VeriCore v1.1.0, PhysDeck Export JSON)
 * 2. Raw BeamNG `.jbeam` JSON or SJSON-subset vehicle node-beam dictionaries
 * 3. Raw GPU sub-allocator operation traces (`capacity`, `granularity`, `ops`)
 *
 * Never throws uncaught exceptions on malformed input.
 */
export function parseTraceInput(rawText: string): TraceParseResult {
  if (typeof rawText !== "string" || rawText.trim().length === 0) {
    return { ok: false, error: "Trace file is empty" };
  }
  if (rawText.length > MAX_TRACE_RAW_CHARS) {
    return { ok: false, error: "Trace file exceeds 4 MB browser limit" };
  }

  let parsed: unknown;
  try {
    parsed = parseJsonOrSjson(rawText);
  } catch {
    return { ok: false, error: "Invalid JSON or JBeam syntax" };
  }

  if (!isRecord(parsed)) {
    return { ok: false, error: "Top-level trace payload must be a JSON object" };
  }

  if (parsed.schema !== undefined) {
    if (parsed.schema === "physdeck.trace.v1") {
      return parsePhysDeckTraceV1Object(parsed);
    }
    return { ok: false, error: "Unsupported trace schema version" };
  }

  if (Array.isArray(parsed.ops)) {
    return parseGpuSuballocatorTrace(parsed);
  }

  if (collectJbeamParts(parsed) !== null) {
    return parseJbeamVehicleTrace(parsed);
  }

  return {
    ok: false,
    error: "Expected physdeck.trace.v1, JBeam nodes/beams, or GPU allocator ops",
  };
}

function extractLeadingNumericFromMetric(valueText: string, indexFallback: number): number {
  const match = /-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/iu.exec(valueText);
  if (match !== null) {
    const parsed = Number(match[0]);
    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }
  return indexFallback;
}

/**
 * Builds a `physdeck.trace.v1`-compatible snapshot envelope for `"Export JSON"`
 * that preserves all existing PhysDeck telemetry fields and re-imports cleanly.
 */
export function buildPhysDeckExportSnapshot(args: {
  readonly deckId: DeckId;
  readonly title: string;
  readonly seed: number;
  readonly stepCount: number;
  readonly params: DeckParams;
  readonly metrics: readonly DeckMetric[];
  readonly activeTrace?: PhysDeckTraceV1;
}): Record<string, unknown> {
  const hasAlarm = args.metrics.some((m) => m.status === "alarm");
  const hasWarn = args.metrics.some((m) => m.status === "warn");
  const derivedVerdict: TraceVerdict = hasAlarm ? "FAIL" : hasWarn ? "HOLD" : "PASS";

  const trace = args.activeTrace;
  const values = args.metrics.map((m, i) => extractLeadingNumericFromMetric(m.value, i));
  const safeValues = values.length > 0 ? values : [0];
  const reference = safeValues.map((v, i) =>
    args.metrics[i]?.status === "ok" ? v : Number((v * 0.75).toFixed(4)),
  );
  const alarmCount = args.metrics.filter((m) => m.status === "alarm").length;

  const frames: readonly PhysDeckTraceFrame[] =
    trace !== undefined && trace.frames.length > 0
      ? trace.frames
      : [
          {
            step: args.stepCount,
            label: `Step ${args.stepCount}`,
            values: safeValues,
            reference,
            defect: alarmCount,
          },
        ];

  return {
    schema: "physdeck.trace.v1",
    source: trace?.source ?? "physdeck",
    name: "PhysDeck",
    version: "1.1.0",
    deckId: args.deckId,
    targetDeck: trace?.targetDeck ?? args.deckId,
    title: trace?.title ?? args.title,
    gateName: trace?.gateName ?? `physdeck.${args.deckId}`,
    verdict: trace?.verdict ?? derivedVerdict,
    summary:
      trace?.summary ??
      `${args.title} telemetry snapshot at step ${args.stepCount} (seed ${args.seed}).`,
    seed: args.seed,
    stepCount: args.stepCount,
    params: args.params,
    metrics: args.metrics,
    frames,
    exportedAt: new Date().toISOString(),
  };
}
