import { describe, expect, it } from "vitest";
import type { DeckAction, DeckControl, DeckPreset } from "../src/core/types.ts";
import { computeJbeamStability, jbeamFfbDeck } from "../src/decks/jbeamFfb.ts";
import {
  PAGE_HAZARD_CONFLICT,
  VRAM_ARENA_BYTES,
  VRAM_PAGE_COUNT,
  allocateVramBlock,
  auditVramArena,
  freeVramBlockAtIndex,
  vramSuballocDeck,
} from "../src/decks/vramSuballoc.ts";

interface MockCanvas2D {
  fillStyle: string;
  strokeStyle: string;
  lineWidth: number;
  font: string;
  fillRect: () => void;
  strokeRect: () => void;
  beginPath: () => void;
  closePath: () => void;
  moveTo: () => void;
  lineTo: () => void;
  arc: () => void;
  fill: () => void;
  stroke: () => void;
  fillText: () => void;
  setLineDash: () => void;
}

interface DeckTextSurface {
  readonly shortLabel: string;
  readonly title: string;
  readonly domain: string;
  readonly summary: string;
  readonly quickGuide: { readonly howToPlay: string; readonly whatToWatch: string };
  readonly invariantFormula: string;
  readonly wgslComputeSource: string;
  readonly controls: readonly DeckControl[];
  readonly actions: readonly DeckAction[];
  readonly presets: readonly DeckPreset[];
}

function createMockCanvasContext(): MockCanvas2D {
  const noop = (): void => {
    // No-op canvas primitive for deterministic headless render verification
  };
  return {
    fillStyle: "#000000",
    strokeStyle: "#000000",
    lineWidth: 1,
    font: "12px sans-serif",
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    arc: noop,
    fill: noop,
    stroke: noop,
    fillText: noop,
    setLineDash: noop,
  };
}

describe("Deck 3: jbeamFfbDeck (2000 Hz JBeam & Sim-Racing FFB)", () => {
  it("reports ok Gershgorin status on default GT3 setup and alarm when hubMassKg=1.8 and spokeSpring=420000 while pairwise stays lower", () => {
    const defaultParams = jbeamFfbDeck.defaultParams();
    const state = jbeamFfbDeck.createState(101, defaultParams);
    const defaultMetrics = jbeamFfbDeck.getMetrics(state, defaultParams);

    const gershDefault = defaultMetrics[0];
    const pairDefault = defaultMetrics[1];
    expect(gershDefault?.status).toBe("ok");
    expect(pairDefault?.status).toBe("ok");
    expect(state.nodalGershgorinMax).toBeLessThan(1.65);
    expect(state.pairwiseOmegaDtMax).toBeLessThan(state.nodalGershgorinMax);

    const breachParams = {
      ...defaultParams,
      hubMassKg: 1.8,
      spokeSpring: 420000,
    };
    const breachReport = computeJbeamStability(state, breachParams);
    const breachMetrics = jbeamFfbDeck.getMetrics(state, breachParams);

    expect(breachReport.nodalGershgorinMax).toBeGreaterThan(2.0);
    expect(breachReport.pairwiseOmegaDtMax).toBeLessThan(2.0);
    expect(breachReport.pairwiseOmegaDtMax).toBeLessThan(breachReport.nodalGershgorinMax);
    expect(breachMetrics[0]?.status).toBe("alarm");
    expect(breachMetrics[1]?.status).toBe("ok");
  });

  it("safely clamps explicit Verlet node excursions under Gershgorin breach without NaN values", () => {
    const params = jbeamFfbDeck.defaultParams();
    const state = jbeamFfbDeck.createState(202, params);

    jbeamFfbDeck.applyAction?.(state, "inject-hub-explosion", params);
    jbeamFfbDeck.step(state, params, 25);

    expect(state.nodalGershgorinMax).toBeGreaterThan(2.0);
    for (const node of state.nodes) {
      expect(Number.isFinite(node.x)).toBe(true);
      expect(Number.isFinite(node.y)).toBe(true);
      expect(Number.isFinite(node.vx)).toBe(true);
      expect(Number.isFinite(node.vy)).toBe(true);
    }
    for (const sample of state.ffbClippedRing) {
      expect(Number.isFinite(sample)).toBe(true);
    }

    jbeamFfbDeck.applyAction?.(state, "calm-setup", params);
    const restoredMetrics = jbeamFfbDeck.getMetrics(state, params);
    expect(restoredMetrics[0]?.status).toBe("ok");
  });

  it("raises the Hann-windowed FFT >35 Hz rattle energy metric cleanly above threshold under 48 Hz kerb excitation", () => {
    const lowFreqParams = {
      ...jbeamFfbDeck.defaultParams(),
      kerbFreqHz: 12,
    };
    const lowState = jbeamFfbDeck.createState(303, lowFreqParams);
    jbeamFfbDeck.step(lowState, lowFreqParams, 16);
    const lowRattle = lowState.rattleEnergyRatio;
    const lowMetrics = jbeamFfbDeck.getMetrics(lowState, lowFreqParams);
    expect(lowRattle).toBeLessThan(0.22);
    expect(lowMetrics[2]?.status).toBe("ok");

    const highFreqParams = {
      ...jbeamFfbDeck.defaultParams(),
      kerbFreqHz: 48,
    };
    const highState = jbeamFfbDeck.createState(303, highFreqParams);
    jbeamFfbDeck.step(highState, highFreqParams, 36);
    const highRattle = highState.rattleEnergyRatio;
    const highMetrics = jbeamFfbDeck.getMetrics(highState, highFreqParams);

    expect(highRattle).toBeGreaterThan(0.4);
    expect(highRattle).toBeGreaterThan(lowRattle * 2.5);
    expect(highMetrics[2]?.status).toBe("alarm");
  });

  it("detects FFB saturation clipping when direct-drive torque limit is lowered during a kerb strike", () => {
    const params = {
      ...jbeamFfbDeck.defaultParams(),
      ffbLimitNm: 4.0,
      kerbFreqHz: 22,
    };
    const state = jbeamFfbDeck.createState(404, params);
    jbeamFfbDeck.applyAction?.(state, "hit-kerb", params);
    jbeamFfbDeck.step(state, params, 10);

    expect(state.ffbPeakNm).toBeLessThanOrEqual(4.0001);
    expect(state.ffbClipRatio).toBeGreaterThan(0);

    jbeamFfbDeck.applyAction?.(state, "pluck-hub", params);
    expect(Number.isFinite(state.latestFfbNm)).toBe(true);
  });

  it("remains damping-stable without excursion clamping at maximum beamDamp=1800 and low hubMassKg=1.5, and places 48 Hz kerb peak near 48 Hz", () => {
    const highDampParams = {
      ...jbeamFfbDeck.defaultParams(),
      spokeSpring: 80000,
      hubMassKg: 1.5,
      beamDamp: 1800,
      kerbFreqHz: 14,
    };
    const dampState = jbeamFfbDeck.createState(515, highDampParams);
    expect(dampState.nodalGershgorinMax).toBeLessThan(2.0);
    jbeamFfbDeck.step(dampState, highDampParams, 24);
    expect(dampState.clampTriggered).toBe(false);
    for (const node of dampState.nodes) {
      expect(Number.isFinite(node.vx)).toBe(true);
      expect(Math.hypot(node.vx, node.vy)).toBeLessThan(15.0);
    }

    // Verify 48 Hz kerb excitation produces dominant >35 Hz FFT bin near 48 Hz (or 96 Hz sawtooth harmonic)
    const rattleParams = {
      ...jbeamFfbDeck.defaultParams(),
      kerbFreqHz: 48,
      ffbLimitNm: 15,
    };
    const rattleState = jbeamFfbDeck.createState(616, rattleParams);
    jbeamFfbDeck.step(rattleState, rattleParams, 24);
    const binHz = 500 / 256;
    let maxBin = 1;
    let maxMag = -1;
    for (let k = 18; k < 64; k += 1) {
      const mag = rattleState.fftSpectrum[k] ?? 0;
      if (mag > maxMag) {
        maxMag = mag;
        maxBin = k;
      }
    }
    const peakHz = maxBin * binHz;
    const nearFundamentalOr2nd =
      Math.abs(peakHz - 48) <= 4.0 || Math.abs(peakHz - 96) <= 4.0;
    expect(nearFundamentalOr2nd).toBe(true);

    // Defensive negative permalink parameter resilience (zero NaNs)
    const hostileParams = {
      spokeSpring: -50000,
      hubMassKg: -2,
      beamDamp: -100,
      kerbFreqHz: -10,
      ffbLimitNm: -4,
    };
    const hostileReport = computeJbeamStability(dampState, hostileParams);
    expect(Number.isFinite(hostileReport.nodalGershgorinMax)).toBe(true);
    expect(Number.isFinite(hostileReport.pairwiseOmegaDtMax)).toBe(true);
  });
});

describe("Deck 4: vramSuballocDeck (Vulkan VRAM Sub-Allocator & 4 KB Page Heatmap)", () => {
  it("executes 300 mixed Linear + Optimal allocs/frees with granularityGuard=true at 0 overlaps and 0 hazards, then coalesces to 1 block of 16,777,216 bytes on drain-all", () => {
    const params = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: true,
      pageGranularityBytes: "4096",
      allocSizeKb: 48,
    };
    const state = vramSuballocDeck.createState(505, params);

    for (let op = 0; op < 300; op += 1) {
      const doFree =
        state.allocations.length > 0 &&
        (state.allocatedBytes > VRAM_ARENA_BYTES * 0.65 || state.rng.nextFloat() < 0.38);

      if (doFree) {
        const idx = state.rng.nextInt(0, state.allocations.length);
        freeVramBlockAtIndex(state, idx);
      } else {
        const kind = op % 2 === 0 ? "linear" : "optimal";
        const sizeBytes = (3 + state.rng.nextInt(0, 45)) * 256;
        allocateVramBlock(state, kind, sizeBytes, true, 4096);
      }

      const audit = auditVramArena(state, params);
      expect(audit.overlapCount).toBe(0);
      expect(audit.granularityHazardPages).toBe(0);
      expect(audit.hazardCells4k).toBe(0);
      expect(audit.allocatedBytes + audit.freeBytes).toBe(VRAM_ARENA_BYTES);
    }

    vramSuballocDeck.applyAction?.(state, "drain-all", params);
    const drainedAudit = auditVramArena(state, params);
    expect(state.allocations.length).toBe(0);
    expect(drainedAudit.overlapCount).toBe(0);
    expect(drainedAudit.granularityHazardPages).toBe(0);
    expect(drainedAudit.freeFragmentCount).toBe(1);
    expect(drainedAudit.freeBytes).toBe(16_777_216);
    expect(drainedAudit.freePages).toBe(VRAM_PAGE_COUNT);
  });

  it("deterministically detects Linear+Optimal 4 KB page-aliasing hazards when granularityGuard is false", () => {
    const params = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: false,
      pageGranularityBytes: "4096",
      allocSizeKb: 16,
    };
    const state = vramSuballocDeck.createState(606, params);
    vramSuballocDeck.applyAction?.(state, "alloc-burst", params);

    const audit = auditVramArena(state, params);
    const metrics = vramSuballocDeck.getMetrics(state, params);

    expect(audit.overlapCount).toBe(0);
    expect(audit.granularityHazardPages).toBeGreaterThanOrEqual(1);
    expect(audit.hazardCells4k).toBeGreaterThanOrEqual(1);
    expect(metrics[1]?.status).toBe("alarm");

    let heatmapHazards = 0;
    for (let p = 0; p < VRAM_PAGE_COUNT; p += 1) {
      if (state.pageHeatmap[p] === PAGE_HAZARD_CONFLICT) {
        heatmapHazards += 1;
      }
    }
    expect(heatmapHazards).toBe(audit.hazardCells4k);
  });

  it("maintains zero 64 KB granularity hazards under high-granularity stress and eliminates hazards when guard is re-enabled", () => {
    const stressParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: true,
      pageGranularityBytes: "65536",
      allocSizeKb: 96,
    };
    const stressState = vramSuballocDeck.createState(707, stressParams);
    vramSuballocDeck.step(stressState, stressParams, 30);
    vramSuballocDeck.applyAction?.(stressState, "free-half", stressParams);
    vramSuballocDeck.applyAction?.(stressState, "alloc-burst", stressParams);

    const stressAudit = auditVramArena(stressState, stressParams);
    expect(stressAudit.overlapCount).toBe(0);
    expect(stressAudit.granularityHazardPages).toBe(0);

    // Verify transition from unguarded hazard state back to guarded zero-hazard state
    const toggleParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: false,
      pageGranularityBytes: "4096",
      allocSizeKb: 12,
    };
    const toggleState = vramSuballocDeck.createState(808, toggleParams);
    expect(toggleState.granularityHazardPages).toBeGreaterThanOrEqual(1);

    toggleParams.granularityGuard = true;
    vramSuballocDeck.step(toggleState, toggleParams, 2);
    expect(toggleState.granularityHazardPages).toBe(0);
    expect(toggleState.overlapCount).toBe(0);
  });

  it("accurately audits 1024 B sub-page separation and highlights 65536 B cross-cell hazards on the 4 KB heatmap", () => {
    // 1. 1024 B granularity: 16,384 granularity pages fit in scratchGranMasks
    const gran1kParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: true,
      pageGranularityBytes: "1024",
      autoChurn: false,
    };
    const state1k = vramSuballocDeck.createState(1024, gran1kParams);
    vramSuballocDeck.applyAction?.(state1k, "drain-all", gran1kParams);

    // Place Linear in [0, 1024) and Optimal in [1024, 2048): share 4 KB page 0 safely across separate 1 KB sub-pages
    const a1 = allocateVramBlock(state1k, "linear", 1024, true, 1024);
    const a2 = allocateVramBlock(state1k, "optimal", 1024, true, 1024);
    expect(a1?.offset).toBe(0);
    expect(a2?.offset).toBe(1024);
    const safe1kAudit = auditVramArena(state1k, gran1kParams);
    expect(safe1kAudit.granularityHazardPages).toBe(0);
    expect(safe1kAudit.hazardCells4k).toBe(0);

    // Unguarded 512 B Linear + 512 B Optimal inside 1 KB sub-page #2 [2048, 3072) of 4 KB cell 0 triggers hazard
    const a3 = allocateVramBlock(state1k, "linear", 512, false, 1024);
    const a4 = allocateVramBlock(state1k, "optimal", 512, false, 1024);
    expect(a3?.offset).toBe(2048);
    expect(a4?.offset).toBe(2560);
    const hazard1kAudit = auditVramArena(state1k, gran1kParams);
    expect(hazard1kAudit.granularityHazardPages).toBe(1);
    expect(hazard1kAudit.hazardCells4k).toBe(1);
    expect(state1k.pageHeatmap[0]).toBe(PAGE_HAZARD_CONFLICT);

    // 2. 65536 B (64 KB) granularity: Linear at [0, 4096) and Optimal at [8192, 12288) (separated by free 4 KB page 1)
    // share 64 KB granularity window 0, so BOTH occupied 4 KB heatmap cells (0 and 2) light up red
    const gran64kParams = {
      ...vramSuballocDeck.defaultParams(),
      granularityGuard: false,
      pageGranularityBytes: "65536",
      autoChurn: false,
    };
    const state64k = vramSuballocDeck.createState(65536, gran64kParams);
    vramSuballocDeck.applyAction?.(state64k, "drain-all", gran64kParams);

    allocateVramBlock(state64k, "linear", 4096, false, 65536);
    const spacer = allocateVramBlock(state64k, "linear", 4096, false, 65536);
    allocateVramBlock(state64k, "optimal", 4096, false, 65536);
    expect(spacer?.offset).toBe(4096);
    freeVramBlockAtIndex(state64k, 1);

    const hazard64kAudit = auditVramArena(state64k, gran64kParams);
    expect(hazard64kAudit.granularityHazardPages).toBe(1);
    expect(hazard64kAudit.hazardCells4k).toBe(2);
    expect(state64k.pageHeatmap[0]).toBe(PAGE_HAZARD_CONFLICT);
    expect(state64k.pageHeatmap[1]).toBe(0);
    expect(state64k.pageHeatmap[2]).toBe(PAGE_HAZARD_CONFLICT);
  });

  it("supports live hover inspection (isPressed=false) on both 16 MB strip and 64x64 heatmap without mutating allocations", () => {
    const params = vramSuballocDeck.defaultParams();
    const state = vramSuballocDeck.createState(818, params);
    const liveCountBefore = state.allocations.length;
    const allocOpsBefore = state.totalAllocs;
    const freeOpsBefore = state.totalFrees;

    // Hover across top 16 MB strip (x ~= 50%, y ~= 75px / 540px)
    vramSuballocDeck.handlePointer?.(state, 0.5, 75 / 540, false, params);
    const stripPage = state.inspectedPage;
    expect(stripPage).toBeGreaterThan(1500);
    expect(stripPage).toBeLessThan(2600);

    // Hover across 64x64 page heatmap (x ~= 120px / 960px, y ~= 250px / 540px)
    vramSuballocDeck.handlePointer?.(state, 120 / 960, 250 / 540, false, params);
    expect(state.inspectedPage).not.toBe(stripPage);
    expect(state.allocations.length).toBe(liveCountBefore);
    expect(state.totalAllocs).toBe(allocOpsBefore);
    expect(state.totalFrees).toBe(freeOpsBefore);
  });

  it("renders both decks cleanly onto a 960x540 canvas and enforces clean UI copy constraints", () => {
    const ctx = createMockCanvasContext();
    const emDash = String.fromCharCode(0x2014);
    const bang = String.fromCharCode(0x21);

    const jParams = jbeamFfbDeck.defaultParams();
    const jState = jbeamFfbDeck.createState(909, jParams);
    jbeamFfbDeck.handlePointer?.(jState, 0.25, 0.45, true, jParams);
    jbeamFfbDeck.step(jState, jParams, 1);
    jbeamFfbDeck.handlePointer?.(jState, 0.25, 0.45, false, jParams);
    Reflect.apply(jbeamFfbDeck.render.bind(jbeamFfbDeck), jbeamFfbDeck, [
      ctx,
      960,
      540,
      jState,
      jParams,
    ]);

    const vParams = vramSuballocDeck.defaultParams();
    const vState = vramSuballocDeck.createState(910, vParams);
    vramSuballocDeck.handlePointer?.(vState, 0.3, 0.5, true, vParams);
    Reflect.apply(vramSuballocDeck.render.bind(vramSuballocDeck), vramSuballocDeck, [
      ctx,
      960,
      540,
      vState,
      vParams,
    ]);

    const surfaces: readonly DeckTextSurface[] = [jbeamFfbDeck, vramSuballocDeck];
    for (const deck of surfaces) {
      const texts = [
        deck.shortLabel,
        deck.title,
        deck.domain,
        deck.summary,
        deck.quickGuide.howToPlay,
        deck.quickGuide.whatToWatch,
        deck.invariantFormula,
        deck.wgslComputeSource,
        ...deck.controls.map((c) => c.label),
        ...deck.actions.map((a) => a.label),
        ...deck.presets.map((p) => p.label),
      ];
      for (const t of texts) {
        expect(t.includes(emDash)).toBe(false);
        expect(t.includes(bang)).toBe(false);
      }
      expect(deck.wgslComputeSource).toContain("@compute");
    }
  });
});
