// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { ALL_DECK_IDS, type DeckId, type DeckParams } from "../types.ts";
import {
  MAX_TRACE_DECODE_B64_CHARS,
  MAX_TRACE_PERMALINK_CHARS,
  type PhysDeckTraceV1,
  type TraceParseResult,
} from "./traceTypes.ts";
import { parseTraceInput } from "./traceValidator.ts";

export const MAX_PERMALINK_HASH_CHARS = 8192;

const VALID_DECK_IDS = new Set<DeckId>(ALL_DECK_IDS);

export interface PermalinkState {
  readonly deckId: DeckId;
  readonly seed: number;
  readonly params: DeckParams;
  readonly traceParam?: string;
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

export function encodePermalinkHash(
  deckId: DeckId,
  seed: number,
  params: DeckParams,
  traceParam?: string,
): string {
  const search = new URLSearchParams();
  search.set("deck", deckId);
  search.set("seed", String(seed >>> 0));
  const sortedKeys = Object.keys(params).sort();
  for (const key of sortedKeys) {
    const val = params[key];
    if (val !== undefined) {
      search.set(`p.${key}`, String(val));
    }
  }
  if (traceParam !== undefined && traceParam.length > 0 && deckId === "trace-inspector") {
    const withTrace = new URLSearchParams(search);
    withTrace.set("trace", traceParam);
    const candidateHash = `#${withTrace.toString()}`;
    if (candidateHash.length <= MAX_PERMALINK_HASH_CHARS) {
      return candidateHash;
    }
  }
  return `#${search.toString()}`;
}

export function decodePermalinkHash(
  hash: string,
  fallbackDeckId: DeckId,
  defaultParamsForDeck: (deckId: DeckId) => DeckParams,
): PermalinkState {
  const clean = hash.startsWith("#") ? hash.slice(1) : hash;
  const search = new URLSearchParams(clean);
  const rawTrace = search.get("trace");
  const trimmedTrace = rawTrace !== null ? rawTrace.trim() : "";
  const hasTrace = trimmedTrace.length > 0;

  const rawDeck = search.get("deck") as DeckId | null;
  const deckId: DeckId =
    rawDeck !== null && VALID_DECK_IDS.has(rawDeck)
      ? rawDeck
      : hasTrace
        ? "trace-inspector"
        : fallbackDeckId;

  const seedParam = search.get("seed");
  const rawSeed =
    seedParam !== null && seedParam.trim() !== "" ? Number(seedParam) : Number.NaN;
  const seed =
    Number.isFinite(rawSeed) && rawSeed > 0 && (rawSeed >>> 0) > 0
      ? rawSeed >>> 0
      : 42;

  const defaults = defaultParamsForDeck(deckId);
  const merged: DeckParams = { ...defaults };

  for (const [k, v] of search.entries()) {
    if (!k.startsWith("p.")) {
      continue;
    }
    const paramKey = k.slice(2);
    const defaultVal = defaults[paramKey];
    if (typeof defaultVal === "number") {
      const parsed = Number(v);
      if (Number.isFinite(parsed)) {
        merged[paramKey] = parsed;
      }
    } else if (typeof defaultVal === "boolean") {
      merged[paramKey] = v === "true" || v === "1";
    } else if (typeof defaultVal === "string") {
      merged[paramKey] = v;
    }
  }

  if (hasTrace) {
    return { deckId, seed, params: merged, traceParam: trimmedTrace };
  }
  return { deckId, seed, params: merged };
}
