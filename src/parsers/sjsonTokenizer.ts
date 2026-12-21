// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export function isRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

export function isUnknownArray(val: unknown): val is readonly unknown[] {
  return Array.isArray(val);
}

export function isFiniteNum(val: unknown): val is number {
  return typeof val === "number" && Number.isFinite(val);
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
    // Fall back to SJSON token normalization.
  }

  const rawTokens = tokenizeSjson(trimmed);
  if (rawTokens === null || rawTokens.length === 0) {
    throw new Error("Malformed JSON or SJSON tokens");
  }

  const firstTok = rawTokens[0];
  const secondTok = rawTokens[1];
  const tokens: SjsonToken[] =
    firstTok !== undefined &&
    (firstTok.kind === "string" || firstTok.kind === "bare") &&
    secondTok?.kind === "colon"
      ? [{ kind: "lbrace", text: "{" }, ...rawTokens, { kind: "rbrace", text: "}" }]
      : rawTokens;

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
