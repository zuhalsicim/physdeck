import { describe, expect, it } from "vitest";
import { decodePermalinkHash, encodePermalinkHash } from "../src/core/permalink.ts";
import { DeterministicRng } from "../src/core/prng.ts";

describe("DeterministicRng and Permalink encoding", () => {
  it("reproduces identical pseudo-random sequences from the same seed", () => {
    const rngA = new DeterministicRng(1337);
    const rngB = new DeterministicRng(1337);
    const seqA = Array.from({ length: 12 }, () => rngA.nextFloat());
    const seqB = Array.from({ length: 12 }, () => rngB.nextFloat());
    expect(seqA).toEqual(seqB);
  });

  it("round-trips deck ID, seed, and typed parameters via URL hash", () => {
    const defaults = { viscosity: 0.04, showVorticity: true, mode: "vorticity" };
    const hash = encodePermalinkHash("wind-tunnel", 2026, {
      viscosity: 0.08,
      showVorticity: false,
      mode: "pressure",
    });
    const decoded = decodePermalinkHash(hash, "automata-gas", () => defaults);
    expect(decoded.deckId).toBe("wind-tunnel");
    expect(decoded.seed).toBe(2026);
    expect(decoded.params.viscosity).toBeCloseTo(0.08, 6);
    expect(decoded.params.showVorticity).toBe(false);
    expect(decoded.params.mode).toBe("pressure");
  });
});
