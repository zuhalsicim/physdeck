// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import {
  DeterministicRng,
  JBEAM_GERSHGORIN_LIMIT,
  alignUpBytes,
  clamp,
  clampInt,
  computeComplexEnergy,
  computeNodalGershgorinOmegaDt,
  computeNodalGershgorinRatio,
  computePairwiseEigenRatio,
  computePairwiseOmegaDt,
  computePercentile95,
  computeRepairedSpringScale,
  fft1dUnitaryInPlace,
  fft2dUnitaryInPlace,
  fftRadix2InPlace,
  fftShift2dInPlace,
  flipBitInWords,
  float32Ulp,
  fnv1a32,
  formatSliderValue,
  hexAddr,
  measureCircularBitSpan,
  packCellsToWords,
  popcount32,
  sampleBilinear2D,
  unpackWordsToCells,
  vectorNorm2,
  wrapPhasePi,
} from "../../src/math/index.ts";

describe("src/math primitives (PRNG, scalar, vector, FFT, Gershgorin)", () => {
  it("reproduces identical pseudo-random sequences and uniform integers from DeterministicRng", () => {
    const rngA = new DeterministicRng(1337);
    const rngB = new DeterministicRng(1337);
    const seqA = Array.from({ length: 16 }, () => rngA.nextFloat());
    const seqB = Array.from({ length: 16 }, () => rngB.nextFloat());
    expect(seqA).toEqual(seqB);

    for (let i = 0; i < 40; i += 1) {
      const val = rngA.nextInt(3, 9);
      expect(val).toBeGreaterThanOrEqual(3);
      expect(val).toBeLessThan(9);
    }

    // Seed 0 normalizes safely to a non-zero internal state
    const rngZero = new DeterministicRng(0);
    expect(rngZero.nextUint32()).toBeGreaterThan(0);
  });

  it("validates scalar clamping, alignment, binary32 ULP spacing, FNV-1a hashes, and bit packing", () => {
    expect(clamp(-5, 0, 10)).toBe(0);
    expect(clamp(15, 0, 10)).toBe(10);
    expect(clamp(4.2, 0, 10)).toBeCloseTo(4.2, 12);
    expect(clampInt(3.7, 0, 10)).toBe(4);

    expect(alignUpBytes(1025, 4096)).toBe(4096);
    expect(alignUpBytes(4096, 4096)).toBe(4096);
    expect(alignUpBytes(0, 256)).toBe(0);

    expect(wrapPhasePi(3 * Math.PI)).toBeCloseTo(-Math.PI, 12);
    expect(popcount32(0xffffffff)).toBe(32);
    expect(popcount32(0x00010011)).toBe(3);

    expect(float32Ulp(1.0)).toBeCloseTo(Math.pow(2, -23), 15);
    expect(float32Ulp(288.15)).toBeCloseTo(1.0 / 32768.0, 10);
    expect(Number.isNaN(float32Ulp(Number.POSITIVE_INFINITY))).toBe(true);

    expect(computePercentile95([])).toBe(0);
    expect(computePercentile95([1, 2, 3, 4, 100])).toBe(4);
    expect(formatSliderValue(0.00005, 0.00001)).toBe("5.00e-5");
    expect(formatSliderValue(1.25, 0.05)).toBe("1.25");
    expect(hexAddr(4096)).toBe("0x001000");

    const digestA = fnv1a32(new Uint8Array([1, 2, 3, 4]));
    const digestB = fnv1a32(new Uint8Array([1, 2, 3, 5]));
    expect(digestA).not.toBe(digestB);
    expect(digestA).toBe(fnv1a32(new Uint8Array([1, 2, 3, 4])));

    expect(vectorNorm2([3, 4])).toBeCloseTo(5, 12);
    const [bx, by] = sampleBilinear2D(
      new Float32Array([0, 2, 0, 2]),
      new Float32Array([0, 0, 4, 4]),
      2,
      2,
      0.5,
      0.5,
    );
    expect(bx).toBeCloseTo(1.0, 5);
    expect(by).toBeCloseTo(2.0, 5);

    const bits = new Uint8Array(64);
    bits[0] = 1;
    bits[63] = 1;
    const packed = packCellsToWords(bits);
    const replica = new Uint32Array(packed);
    flipBitInWords(replica, 0);
    flipBitInWords(replica, 63);
    const span = measureCircularBitSpan(packed, replica);
    expect(span.hamming).toBe(2);
    expect(span.span).toBe(2);
    expect(unpackWordsToCells(packed, 64)).toEqual(bits);
  });

  it("preserves Parseval energy and exact inversion across 1D and 2D Radix-2 FFTs", () => {
    const n1 = 16;
    const r1 = new Float64Array(n1);
    const i1 = new Float64Array(n1);
    r1[0] = 1;
    fftRadix2InPlace(r1, i1);
    for (let k = 0; k < n1; k += 1) {
      expect(r1[k]).toBeCloseTo(1.0, 12);
      expect(i1[k]).toBeCloseTo(0.0, 12);
    }

    const lineRe = Float64Array.from({ length: 32 }, (_, idx) => Math.cos(idx * 0.2));
    const lineIm = Float64Array.from({ length: 32 }, (_, idx) => Math.sin(idx * 0.1));
    const lineOrig = new Float64Array(lineRe);
    const e1Before = computeComplexEnergy(lineRe, lineIm);
    fft1dUnitaryInPlace(lineRe, lineIm, false);
    expect(computeComplexEnergy(lineRe, lineIm)).toBeCloseTo(e1Before, 11);
    fft1dUnitaryInPlace(lineRe, lineIm, true);
    for (let k = 0; k < 32; k += 1) {
      expect(lineRe[k]).toBeCloseTo(lineOrig[k] ?? 0, 11);
    }

    const size = 16;
    const re2 = Float64Array.from({ length: size * size }, (_, k) => Math.sin(k * 0.17));
    const im2 = Float64Array.from({ length: size * size }, (_, k) => Math.cos(k * 0.09) * 0.4);
    const orig2 = new Float64Array(re2);
    const e2Before = computeComplexEnergy(re2, im2);
    fft2dUnitaryInPlace(re2, im2, size, false);
    expect(computeComplexEnergy(re2, im2)).toBeCloseTo(e2Before, 10);
    fftShift2dInPlace(re2, im2, size);
    fftShift2dInPlace(re2, im2, size);
    fft2dUnitaryInPlace(re2, im2, size, true);
    for (let k = 0; k < re2.length; k += 1) {
      expect(re2[k]).toBeCloseTo(orig2[k] ?? 0, 11);
    }
  });

  it("computes coupled nodal Gershgorin ratios vs pairwise bounds and repair stiffness scaling", () => {
    const sumK = 6 * 900_000;
    const rHub = computeNodalGershgorinRatio(sumK, 1.0, 0.0005, false);
    const rPinned = computeNodalGershgorinRatio(sumK, 1.0, 0.0005, true);
    const rPair = computePairwiseEigenRatio(900_000, 1.0, false, 12.0, false, 0.0005);

    expect(rHub).toBeCloseTo(2.7, 6);
    expect(rPinned).toBe(0);
    expect(rPair).toBeCloseTo(0.24375, 6);
    expect(rHub).toBeGreaterThan(JBEAM_GERSHGORIN_LIMIT);
    expect(rPair).toBeLessThan(JBEAM_GERSHGORIN_LIMIT);

    expect(computeNodalGershgorinOmegaDt(sumK, 1.0, 0.0005)).toBeCloseTo(Math.sqrt(2.7), 6);
    expect(computePairwiseOmegaDt(900_000, 1.0, false, 12.0, false, 0.0005)).toBeCloseTo(
      Math.sqrt(0.24375),
      6,
    );

    const scale = computeRepairedSpringScale(rHub, rHub);
    expect(rHub * scale).toBeCloseTo(1.6, 6);
    expect(computeRepairedSpringScale(1.2, 1.2)).toBe(1.0);
  });
});
