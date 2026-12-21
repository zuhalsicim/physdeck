// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

/**
 * Deterministic Mulberry32 PRNG for reproducible physics and workload seeds
 * across URL permalinks, headless Node scripts, and Vitest suites.
 */
export class DeterministicRng {
  private state: number;

  public constructor(seed: number) {
    this.state = seed >>> 0;
    if (this.state === 0) {
      this.state = 0x6d2b79f5;
    }
  }

  public nextUint32(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }

  public nextFloat(): number {
    return this.nextUint32() / 4294967296;
  }

  public nextRange(min: number, max: number): number {
    return min + (max - min) * this.nextFloat();
  }

  public nextInt(minInclusive: number, maxExclusive: number): number {
    if (maxExclusive <= minInclusive) {
      return minInclusive;
    }
    return minInclusive + (this.nextUint32() % (maxExclusive - minInclusive));
  }

  public nextGaussian(): number {
    const u1 = Math.max(1e-12, this.nextFloat());
    const u2 = this.nextFloat();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
}
