// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { DeckId, SimulationDeck } from "../types.ts";

export interface KeyboardShortcutHandlers {
  readonly decks: readonly SimulationDeck[];
  readonly onTogglePlayPause: () => void;
  readonly onSingleStep: () => void;
  readonly onReset: () => void;
  readonly onSelectDeck: (deckId: DeckId) => void;
}

export function bindStudioKeyboardShortcuts(handlers: KeyboardShortcutHandlers): () => void {
  const onKeyDown = (ev: KeyboardEvent): void => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) {
      return;
    }
    const target = ev.target instanceof HTMLElement ? ev.target : null;
    const tag = target?.tagName ?? "";
    if (
      tag === "INPUT" ||
      tag === "SELECT" ||
      tag === "TEXTAREA" ||
      target?.isContentEditable === true
    ) {
      return;
    }

    if (ev.code === "Space" || ev.key === " ") {
      if (tag === "SUMMARY" || tag === "A" || tag === "BUTTON") {
        return;
      }
      ev.preventDefault();
      handlers.onTogglePlayPause();
      return;
    }

    if (ev.key === "s" || ev.key === "S") {
      ev.preventDefault();
      handlers.onSingleStep();
      return;
    }

    if (ev.key === "r" || ev.key === "R") {
      ev.preventDefault();
      handlers.onReset();
      return;
    }

    if (ev.key >= "1" && ev.key <= "7") {
      const idx = Number(ev.key) - 1;
      const deck = handlers.decks[idx];
      if (deck !== undefined) {
        ev.preventDefault();
        handlers.onSelectDeck(deck.id);
      }
    }
  };

  window.addEventListener("keydown", onKeyDown);
  return () => {
    window.removeEventListener("keydown", onKeyDown);
  };
}
