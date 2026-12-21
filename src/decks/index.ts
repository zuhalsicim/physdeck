import type { DeckId, SimulationDeck } from "../core/types.ts";
import { automataGasDeck } from "./automataGas.ts";
import { float32FleetDeck } from "./float32Fleet.ts";
import { jbeamFfbDeck } from "./jbeamFfb.ts";
import { traceInspectorDeck } from "./traceInspector.ts";
import { vramSuballocDeck } from "./vramSuballoc.ts";
import { waveTomographyDeck } from "./waveTomography.ts";
import { windTunnelDeck } from "./windTunnel.ts";

export const ALL_DECKS: readonly SimulationDeck[] = [
  windTunnelDeck,
  automataGasDeck,
  jbeamFfbDeck,
  vramSuballocDeck,
  waveTomographyDeck,
  float32FleetDeck,
  traceInspectorDeck,
];

export function getDeckById(id: DeckId): SimulationDeck {
  const found = ALL_DECKS.find((d) => d.id === id);
  if (found === undefined) {
    const fallback = ALL_DECKS[0];
    if (fallback === undefined) {
      throw new Error("ALL_DECKS is empty.");
    }
    return fallback;
  }
  return found;
}
