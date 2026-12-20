import type { DeckId, DeckParams } from "./types.ts";

const VALID_DECK_IDS = new Set<DeckId>([
  "wind-tunnel",
  "automata-gas",
  "jbeam-ffb",
  "vram-suballoc",
  "wave-tomography",
  "float32-fleet",
]);

export interface PermalinkState {
  readonly deckId: DeckId;
  readonly seed: number;
  readonly params: DeckParams;
}

export function encodePermalinkHash(
  deckId: DeckId,
  seed: number,
  params: DeckParams,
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
  return `#${search.toString()}`;
}

export function decodePermalinkHash(
  hash: string,
  fallbackDeckId: DeckId,
  defaultParamsForDeck: (deckId: DeckId) => DeckParams,
): PermalinkState {
  const clean = hash.startsWith("#") ? hash.slice(1) : hash;
  const search = new URLSearchParams(clean);
  const rawDeck = search.get("deck") as DeckId | null;
  const deckId: DeckId =
    rawDeck !== null && VALID_DECK_IDS.has(rawDeck) ? rawDeck : fallbackDeckId;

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

  return { deckId, seed, params: merged };
}
