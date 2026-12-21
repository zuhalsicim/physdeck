import { DeterministicRng } from "../core/prng.ts";
import {
  JBEAM_GERSHGORIN_LIMIT,
  JBEAM_REPAIRED_TARGET_RATIO,
  parseTraceInput,
  type ParsedJbeamOverlay,
  type ParsedSuballocOverlay,
  type PhysDeckTraceV1,
  type TraceParseSuccess,
} from "../core/traceFormat.ts";
import {
  boolParam,
  numParam,
  strParam,
  type DeckAction,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type DeckPreset,
  type MetricStatus,
  type SimulationDeck,
} from "../core/types.ts";
import {
  PAGE_HAZARD_CONFLICT,
  PAGE_LINEAR_ONLY,
  PAGE_OPTIMAL_ONLY,
  PAGE_SAME_KIND_SHARED,
  VRAM_ARENA_BYTES,
  VRAM_PAGE_COUNT,
  allocateVramBlock,
  auditVramArena,
  drainAllVramBlocks,
  freeVramBlockAtIndex,
  vramSuballocDeck,
  type VramResourceKind,
  type VramSuballocState,
} from "./vramSuballoc.ts";

const DT_COUPLED = 0.0005;
const SUBSTEPS_COUPLED = 16;
const RIM_COUNT = 8;
const SPOKES_PER_RIM = 4;
const WHEEL_RAD_M = 0.3;
const MAX_EXCURSION_M = 0.085;
const HISTORY_LEN = 120;

const IDX_HUB_NODE = 5;
const IDX_FIRST_RIM = 6;

interface CoupledFrameNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  restX: number;
  restY: number;
  mass: number;
  pinned: boolean;
  gershgorinRatio: number;
}

interface CoupledFrameBeam {
  readonly a: number;
  readonly b: number;
  readonly restLen: number;
  readonly isSpoke: boolean;
  readonly baseSpring: number;
  readonly baseDamp: number;
  strain: number;
}

export type BuiltinTraceKey =
  | "coupled-live"
  | "pasteur-kink"
  | "zeroth-wedge"
  | "beamng-hub"
  | "traverse-aliasing";

export interface TraceInspectorState {
  readonly seed: number;
  readonly rng: DeterministicRng;
  readonly candNodes: CoupledFrameNode[];
  readonly repNodes: CoupledFrameNode[];
  readonly candBeams: CoupledFrameBeam[];
  readonly repBeams: CoupledFrameBeam[];
  readonly candArena: VramSuballocState;
  readonly repArena: VramSuballocState;
  readonly candDefectRing: Float64Array;
  readonly repDefectRing: Float64Array;
  ringIdx: number;
  simStep: number;
  roadPhase: number;
  impulseTimer: number;
  candMaxRatio: number;
  repMaxRatio: number;
  pairwiseMaxRatio: number;
  pointerActive: boolean;
  pointerFx: number;
  pointerFy: number;
  inspectedPage: number;
  lastTraceSourceParam: string;
  hasExternalTrace: boolean;
  activeParsedTrace: TraceParseSuccess | null;
  playheadIdx: number;
}

const TRACE_INSPECTOR_WGSL = `struct CoupledNode {
  pos : vec2<f32>,
  vel : vec2<f32>,
  mass : f32,
  sumSpring : f32,
  pinned : u32,
  pad0 : u32,
};

struct ArenaAlloc {
  offset : u32,
  size : u32,
  kind : u32,
  repairedOffset : u32,
};

struct InspectorUniforms {
  dt : f32,
  repairedTarget : f32,
  nodeCount : u32,
  allocCount : u32,
  granularity : u32,
  pageCount : u32,
  showRepaired : u32,
  pad1 : u32,
};

@group(0) @binding(0) var<storage, read_write> nodes : array<CoupledNode>;
@group(0) @binding(1) var<storage, read> allocs : array<ArenaAlloc>;
@group(0) @binding(2) var<storage, read_write> pageDefects : array<u32>;
@group(0) @binding(3) var<uniform> cfg : InspectorUniforms;

@compute @workgroup_size(64)
fn audit_coupled_trace(@builtin(global_invocation_id) gid : vec3<u32>) {
  let idx = gid.x;
  if (idx < cfg.nodeCount) {
    var nd = nodes[idx];
    let invM = 1.0 / max(nd.mass, 0.05);
    let ratio = cfg.dt * cfg.dt * (2.0 * nd.sumSpring * invM);
    let scale = select(1.0, min(1.0, cfg.repairedTarget / max(ratio, 1e-6)), cfg.showRepaired == 1u);
    if (nd.pinned == 0u) {
      let accel = -nd.pos * (nd.sumSpring * scale * invM);
      nd.vel = (nd.vel + accel * cfg.dt) * 0.998;
      nd.pos = nd.pos + nd.vel * cfg.dt;
      nodes[idx] = nd;
    }
  }

  if (idx < cfg.pageCount) {
    let gran = max(cfg.granularity, 256u);
    let pStart = idx * gran;
    let pEnd = pStart + gran;
    var linHits : u32 = 0u;
    var optHits : u32 = 0u;
    for (var i : u32 = 0u; i < cfg.allocCount; i = i + 1u) {
      let a = allocs[i];
      let off = select(a.offset, a.repairedOffset, cfg.showRepaired == 1u);
      let aEnd = off + a.size;
      if (off < pEnd && aEnd > pStart) {
        if (a.kind == 0u) {
          linHits = linHits + 1u;
        } else {
          optHits = optHits + 1u;
        }
      }
    }
    pageDefects[idx] = select(0u, 1u, linHits > 0u && optHits > 0u);
  }
}
`;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function buildPasteurAdjointKinkTrace(): TraceParseSuccess {
  // Spherical electron thermal transport Spitzer-Harm hard min(|q_SH|, q_FS) C^0 kink vs smooth Larsen L_p (p = 4)
  const frames = [];
  const radialShells = 20;
  for (let step = 0; step < 18; step += 1) {
    const frontShift = 0.72 + step * 0.045;
    const values: number[] = [];
    const reference: number[] = [];
    let maxKinkDefect = 0;

    for (let r = 0; r < radialShells; r += 1) {
      const xi = 0.22 + (r / (radialShells - 1)) * 2.15 * frontShift;
      // Smooth Larsen p=4 flux derivative d(q_eff)/d(xi) = (1 + xi^4)^(-5/4)
      const p = 4.0;
      const smoothGrad = Math.pow(1.0 + Math.pow(xi, p), -(p + 1.0) / p);
      // Hard min(|q_SH|, q_FS) flux derivative drops discontinuously from 1 to 0 at xi = 1.0,
      // plus finite-volume face-crossing VJP spike right on the saturation shell
      const crossingSpike = Math.abs(xi - 1.0) < 0.09 ? -0.38 : 0.0;
      const hardGrad = xi < 1.0 ? 1.0 + crossingSpike : 0.0 + crossingSpike;

      values.push(Number(hardGrad.toFixed(4)));
      reference.push(Number(smoothGrad.toFixed(4)));
      maxKinkDefect = Math.max(maxKinkDefect, Math.abs(hardGrad - smoothGrad));
    }

    frames.push({
      step,
      label: `Marshak pulse step ${step} (front xi_max = ${(2.37 * frontShift).toFixed(2)})`,
      values,
      reference,
      defect: Number(maxKinkDefect.toFixed(4)),
    });
  }

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "fusion-transport-tesseract",
    version: "1.1.0",
    title: "Pasteur Tesseract Spitzer-Harm Adjoint Kink",
    gateName: "tesseract.spitzer_harm_vjp_kink",
    verdict: "FAIL",
    summary:
      "Hard min(|q_SH|, q_FS) flux clipping creates a C0 saturation kink across |q_SH| = q_FS (jax.vjp vs central-FD error 1.44e-2); smooth Larsen L4 limiter restores 1.70e-10 adjoint accuracy.",
    targetDeck: "trace-inspector",
    frames,
    metrics: [
      { label: "Candidate VJP vs FD Error", value: "1.44e-2 (kink)", status: "alarm" },
      { label: "Larsen L4 Repaired VJP", value: "1.70e-10", status: "ok" },
      { label: "Spherical Energy Drift", value: "2.63e-14", status: "ok" },
      { label: "Peak Flux Ratio |q_SH|/q_FS", value: "3.62", status: "warn" },
    ],
  };

  return {
    ok: true,
    detectedKind: "physdeck-trace-v1",
    trace,
    compactJson: JSON.stringify(trace),
  };
}

function buildZerothLyapunovWedgeTrace(): TraceParseSuccess {
  // Two-timescale Hurwitz system: dx1 = 0.05*x1 + 10*x2 - 4*x1^3, dx2 = -x1 - 10*x2 - 4*x2^3
  // Empirical candidate V_emp = x1^2 + (114424/9837)*x2^2 breaches dV/dt > 0 inside slow-manifold wedge near x2 ~ -0.005*x1
  // Repaired exact rational SOS certificate V_sos = x1^2 + 1.25*x1*x2 + 5.5*x2^2 keeps dV/dt < 0 everywhere
  const cEmp = 114424.0 / 9837.0;
  const frames = [];
  const angleSamples = 21;

  for (let step = 0; step < 16; step += 1) {
    const radius = 0.04 + step * 0.015;
    const values: number[] = [];
    const reference: number[] = [];
    let maxPositiveDrift = 0;

    for (let k = 0; k < angleSamples; k += 1) {
      // Zoom angular sweep across the narrow slow-manifold wedge theta in [-0.035, +0.025] rad
      const theta = -0.035 + (k / (angleSamples - 1)) * 0.06;
      const x1 = radius * Math.cos(theta);
      const x2 = radius * Math.sin(theta);
      const rSq = Math.max(1e-12, x1 * x1 + x2 * x2);

      const dx1 = 0.05 * x1 + 10.0 * x2 - 4.0 * x1 * x1 * x1;
      const dx2 = -x1 - 10.0 * x2 - 4.0 * x2 * x2 * x2;

      const dVemp = (2.0 * x1 * dx1 + 2.0 * cEmp * x2 * dx2) / rSq;
      const dVsos =
        ((2.0 * x1 + 1.25 * x2) * dx1 + (1.25 * x1 + 11.0 * x2) * dx2) / rSq;

      values.push(Number(dVemp.toFixed(4)));
      reference.push(Number(dVsos.toFixed(4)));
      if (dVemp > maxPositiveDrift) {
        maxPositiveDrift = dVemp;
      }
    }

    frames.push({
      step,
      label: `Slow-manifold radius r = ${radius.toFixed(3)}`,
      values,
      reference,
      defect: Number(maxPositiveDrift.toFixed(4)),
    });
  }

  const trace: PhysDeckTraceV1 = {
    schema: "physdeck.trace.v1",
    source: "lyapunov-lean4-certificate",
    version: "1.1.0",
    title: "Zeroth Slow-Manifold Lyapunov Wedge Falsification",
    gateName: "lyapunov.slow_manifold_sos",
    verdict: "FAIL",
    summary:
      "Empirical float64 quadratic candidate passes 10,000 uniform samples yet admits positive Lie derivative dV/dt > 0 inside an origin-attached slow-manifold wedge (area < 4e-5); exact rational Lean 4 SOS certificate proves dV/dt < 0.",
    targetDeck: "trace-inspector",
    frames,
    metrics: [
      { label: "Empirical Wedge Max dV/dt", value: "+0.098 > 0", status: "alarm" },
      { label: "Lean 4 SOS Max dV/dt", value: "-0.862 < 0", status: "ok" },
      { label: "Uniform Grid False Pass", value: "10000 / 10000", status: "warn" },
      { label: "Rational Coercivity d1", value: "327 / 352", status: "ok" },
    ],
  };

  return {
    ok: true,
    detectedKind: "physdeck-trace-v1",
    trace,
    compactJson: JSON.stringify(trace),
  };
}

function buildBeamngHubInstabilityTrace(): TraceParseSuccess {
  const nodes: unknown[] = [
    ["id", "posX", "posY", "posZ"],
    { nodeWeight: 80.0, fixed: true },
    ["ch_low", -0.45, -0.1, 0.0],
    ["ch_high", -0.42, 0.18, 0.0],
    { nodeWeight: 1.8, fixed: false },
    ["hub_f", 0.0, 0.0, 0.0],
    { nodeWeight: 1.35, fixed: false },
  ];
  const beams: unknown[] = [
    ["id1:", "id2:"],
    { beamSpring: 340000, beamDamp: 260 },
    ["ch_low", "hub_f"],
    ["ch_high", "hub_f"],
    { beamSpring: 420000, beamDamp: 80 },
  ];

  const rimStations = 18;
  for (let i = 0; i < rimStations; i += 1) {
    const ang = (2.0 * Math.PI * i) / rimStations;
    const rx = Number((Math.cos(ang) * 0.32).toFixed(4));
    const ry = Number((Math.sin(ang) * 0.32).toFixed(4));
    nodes.push([`rw_${i}`, rx, ry, 0.0]);
    // Dual-flange inner & outer spokes (36 spokes total on hub_f)
    beams.push(["hub_f", `rw_${i}`]);
    beams.push([`rw_${i}`, "hub_f", { beamSpring: 420000, beamDamp: 80 }]);
  }
  for (let i = 0; i < rimStations; i += 1) {
    const nxt = (i + 1) % rimStations;
    beams.push([`rw_${i}`, `rw_${nxt}`, { beamSpring: 110000, beamDamp: 110 }]);
  }

  const jbeamDoc = {
    gt3_wheelhub_36spoke: {
      nodes,
      beams,
    },
  };
  const parsed = parseTraceInput(JSON.stringify(jbeamDoc));
  if (!parsed.ok) {
    throw new Error(`Built-in JBeam preset failed validation: ${parsed.error}`);
  }
  return {
    ...parsed,
    trace: {
      ...parsed.trace,
      source: "beamng-jbeam-stability-verifier",
      title: "BeamNG 36-Spoke Wheel Hub Gershgorin Breach",
    },
  };
}

function buildTraversePageAliasingTrace(): TraceParseSuccess {
  const allocatorDoc = {
    capacity: 65536,
    granularity: 4096,
    ops: [
      { op: "alloc", id: "ubuf_frame", kind: "linear", size: 1280, align: 256 },
      { op: "alloc", id: "albedo_mip0", kind: "optimal", size: 2048, align: 256 },
      { op: "alloc", id: "idx_staging", kind: "linear", size: 1536, align: 256 },
      { op: "alloc", id: "normal_mip0", kind: "optimal", size: 2560, align: 256 },
      { op: "alloc", id: "skin_matrices", kind: "linear", size: 1024, align: 256 },
      { op: "alloc", id: "shadow_tile", kind: "optimal", size: 3072, align: 256 },
      { op: "free", id: "idx_staging" },
      { op: "alloc", id: "roughness_tile", kind: "optimal", size: 1024, align: 256 },
      { op: "alloc", id: "indirect_cmd", kind: "linear", size: 768, align: 256 },
      { op: "alloc", id: "decal_atlas", kind: "optimal", size: 2048, align: 256 },
    ],
  };

  const parsed = parseTraceInput(JSON.stringify(allocatorDoc));
  if (!parsed.ok) {
    throw new Error(`Built-in sub-allocator preset failed validation: ${parsed.error}`);
  }
  return {
    ...parsed,
    trace: {
      ...parsed.trace,
      source: "vericore.gpu_alloc",
      title: "Traverse 4 KB bufferImageGranularity Page Aliasing",
    },
  };
}

const BUILTIN_TRACE_CACHE = new Map<BuiltinTraceKey, TraceParseSuccess>();

function getBuiltinTrace(key: BuiltinTraceKey): TraceParseSuccess | null {
  if (key === "coupled-live") {
    return null;
  }
  const hit = BUILTIN_TRACE_CACHE.get(key);
  if (hit !== undefined) {
    return hit;
  }
  let created: TraceParseSuccess;
  switch (key) {
    case "pasteur-kink":
      created = buildPasteurAdjointKinkTrace();
      break;
    case "zeroth-wedge":
      created = buildZerothLyapunovWedgeTrace();
      break;
    case "beamng-hub":
      created = buildBeamngHubInstabilityTrace();
      break;
    case "traverse-aliasing":
      created = buildTraversePageAliasingTrace();
      break;
  }
  BUILTIN_TRACE_CACHE.set(key, created);
  return created;
}

function buildCoupledSpaceframe(hubMassKg: number): {
  nodes: CoupledFrameNode[];
  beams: CoupledFrameBeam[];
} {
  const nodes: CoupledFrameNode[] = [];
  const pushNode = (x: number, y: number, mass: number, pinned: boolean): void => {
    nodes.push({
      x,
      y,
      vx: 0,
      vy: 0,
      restX: x,
      restY: y,
      mass,
      pinned,
      gershgorinRatio: 0,
    });
  };

  // 0..2: Pinned chassis spaceframe anchors
  pushNode(-0.46, -0.1, 100.0, true);
  pushNode(-0.42, 0.16, 100.0, true);
  pushNode(-0.33, 0.34, 100.0, true);

  // 3..4: Upright upper & lower ball joints
  pushNode(-0.08, 0.15, 4.8, false);
  pushNode(-0.07, -0.11, 5.4, false);

  // 5: Central wheel hub
  pushNode(0.0, 0.0, hubMassKg, false);

  // 6..13: 8 rim stations around wheel perimeter
  for (let r = 0; r < RIM_COUNT; r += 1) {
    const ang = (2.0 * Math.PI * r) / RIM_COUNT - Math.PI * 0.5;
    pushNode(Math.cos(ang) * WHEEL_RAD_M, Math.sin(ang) * WHEEL_RAD_M, 1.45, false);
  }

  const beams: CoupledFrameBeam[] = [];
  const pushBeam = (
    a: number,
    b: number,
    isSpoke: boolean,
    baseSpring: number,
    baseDamp: number,
  ): void => {
    const na = nodes[a];
    const nb = nodes[b];
    const dist = Math.hypot((nb?.x ?? 0) - (na?.x ?? 0), (nb?.y ?? 0) - (na?.y ?? 0));
    beams.push({
      a,
      b,
      restLen: dist,
      isSpoke,
      baseSpring,
      baseDamp,
      strain: 0,
    });
  };

  // Wishbones, coilover, upright triangle, and hub carrier bearings
  pushBeam(0, 4, false, 360000, 280);
  pushBeam(1, 3, false, 340000, 260);
  pushBeam(2, 4, false, 78000, 950);
  pushBeam(3, 4, false, 390000, 280);
  pushBeam(3, IDX_HUB_NODE, false, 240000, 240);
  pushBeam(4, IDX_HUB_NODE, false, 240000, 240);
  pushBeam(0, IDX_HUB_NODE, false, 160000, 220);

  // 32 spokes (4 flange spokes per rim station) coupling rim to hub
  for (let r = 0; r < RIM_COUNT; r += 1) {
    const rimIdx = IDX_FIRST_RIM + r;
    for (let s = 0; s < SPOKES_PER_RIM; s += 1) {
      pushBeam(IDX_HUB_NODE, rimIdx, true, 155000, 75);
    }
  }

  // Rim perimeter belt & cross chords
  for (let r = 0; r < RIM_COUNT; r += 1) {
    const cur = IDX_FIRST_RIM + r;
    const nxt1 = IDX_FIRST_RIM + ((r + 1) % RIM_COUNT);
    const nxt2 = IDX_FIRST_RIM + ((r + 2) % RIM_COUNT);
    pushBeam(cur, nxt1, false, 105000, 95);
    pushBeam(cur, nxt2, false, 58000, 80);
  }

  return { nodes, beams };
}

function evaluateCoupledRatios(
  nodes: CoupledFrameNode[],
  beams: readonly CoupledFrameBeam[],
  spokeSpring: number,
  hubMassKg: number,
  repairMode: boolean,
): { maxRatio: number; pairwiseMax: number; effectiveSpokeSpring: number } {
  const hub = nodes[IDX_HUB_NODE];
  if (hub !== undefined) {
    hub.mass = Math.max(0.2, hubMassKg);
  }

  const dtSq = DT_COUPLED * DT_COUPLED;
  const rawSumK = new Float64Array(nodes.length);
  for (const b of beams) {
    const k = b.isSpoke ? spokeSpring : b.baseSpring;
    rawSumK[b.a] = (rawSumK[b.a] ?? 0) + k;
    rawSumK[b.b] = (rawSumK[b.b] ?? 0) + k;
  }

  let rawMax = 0;
  for (let i = 0; i < nodes.length; i += 1) {
    const nd = nodes[i];
    if (nd === undefined || nd.pinned) {
      continue;
    }
    const r = dtSq * ((2.0 * (rawSumK[i] ?? 0)) / Math.max(0.05, nd.mass));
    if (r > rawMax) {
      rawMax = r;
    }
  }

  const scale =
    repairMode && rawMax > JBEAM_REPAIRED_TARGET_RATIO
      ? JBEAM_REPAIRED_TARGET_RATIO / rawMax
      : 1.0;
  const effectiveSpokeSpring = spokeSpring * scale;

  const effSumK = new Float64Array(nodes.length);
  let pairwiseMax = 0;
  for (const b of beams) {
    const k = (b.isSpoke ? spokeSpring : b.baseSpring) * scale;
    effSumK[b.a] = (effSumK[b.a] ?? 0) + k;
    effSumK[b.b] = (effSumK[b.b] ?? 0) + k;
    const na = nodes[b.a];
    const nb = nodes[b.b];
    const invA = na !== undefined && !na.pinned ? 1.0 / Math.max(0.05, na.mass) : 0;
    const invB = nb !== undefined && !nb.pinned ? 1.0 / Math.max(0.05, nb.mass) : 0;
    const pairR = dtSq * k * (invA + invB);
    if (pairR > pairwiseMax) {
      pairwiseMax = pairR;
    }
  }

  let maxRatio = 0;
  for (let i = 0; i < nodes.length; i += 1) {
    const nd = nodes[i];
    if (nd === undefined) {
      continue;
    }
    if (nd.pinned) {
      nd.gershgorinRatio = 0;
      continue;
    }
    const r = dtSq * ((2.0 * (effSumK[i] ?? 0)) / Math.max(0.05, nd.mass));
    nd.gershgorinRatio = r;
    if (r > maxRatio) {
      maxRatio = r;
    }
  }

  return { maxRatio, pairwiseMax, effectiveSpokeSpring };
}

function stepCoupledMeshSubstep(
  nodes: CoupledFrameNode[],
  beams: CoupledFrameBeam[],
  spokeSpring: number,
  hubMassKg: number,
  repairMode: boolean,
  roadPhase: number,
  impulseBoost: number,
  pointerActive: boolean,
  pointerFx: number,
  pointerFy: number,
  substepIdx: number,
): number {
  const { maxRatio } = evaluateCoupledRatios(nodes, beams, spokeSpring, hubMassKg, repairMode);
  const scale =
    repairMode && maxRatio > JBEAM_REPAIRED_TARGET_RATIO
      ? JBEAM_REPAIRED_TARGET_RATIO / maxRatio
      : 1.0;

  const fx = new Float64Array(nodes.length);
  const fy = new Float64Array(nodes.length);

  for (let i = 0; i < nodes.length; i += 1) {
    const nd = nodes[i];
    if (nd !== undefined && !nd.pinned) {
      fy[i] = -9.81 * nd.mass;
    }
  }
  if (pointerActive) {
    fx[IDX_HUB_NODE] = (fx[IDX_HUB_NODE] ?? 0) + pointerFx;
    fy[IDX_HUB_NODE] = (fy[IDX_HUB_NODE] ?? 0) + pointerFy;
  }

  let peakStrain = 0;
  for (const b of beams) {
    const na = nodes[b.a];
    const nb = nodes[b.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    const dx = nb.x - na.x;
    const dy = nb.y - na.y;
    const dist = Math.max(1e-6, Math.hypot(dx, dy));
    const nx = dx / dist;
    const ny = dy / dist;
    const ext = dist - b.restLen;
    b.strain = clamp(ext / Math.max(0.02, b.restLen), -1.0, 1.0);
    peakStrain = Math.max(peakStrain, Math.abs(b.strain));

    const relV = (nb.vx - na.vx) * nx + (nb.vy - na.vy) * ny;
    const k = (b.isSpoke ? spokeSpring : b.baseSpring) * scale;
    const axial = k * ext + b.baseDamp * relV;
    fx[b.a] = (fx[b.a] ?? 0) + axial * nx;
    fy[b.a] = (fy[b.a] ?? 0) + axial * ny;
    fx[b.b] = (fx[b.b] ?? 0) - axial * nx;
    fy[b.b] = (fy[b.b] ?? 0) - axial * ny;
  }

  // Kerb ground contact on bottom rim stations
  const groundBaseY = -WHEEL_RAD_M + 0.008;
  const kerbOffset =
    (0.011 + impulseBoost * 0.022) * Math.sin(2.0 * Math.PI * roadPhase);
  for (let r = 0; r < RIM_COUNT; r += 1) {
    const idx = IDX_FIRST_RIM + r;
    const rn = nodes[idx];
    if (rn === undefined) {
      continue;
    }
    const pen = groundBaseY + kerbOffset - rn.y;
    if (pen > 0) {
      const fn = Math.max(0, 260000 * pen - 420 * rn.vy);
      fy[idx] = (fy[idx] ?? 0) + fn;
      fx[idx] = (fx[idx] ?? 0) + fn * 0.16 * Math.cos(2.0 * Math.PI * roadPhase);
    }
  }

  for (let i = 0; i < nodes.length; i += 1) {
    const nd = nodes[i];
    if (nd === undefined || nd.pinned) {
      continue;
    }
    const invM = 1.0 / Math.max(0.05, nd.mass);
    let ax = (fx[i] ?? 0) * invM;
    let ay = (fy[i] ?? 0) * invM;

    if (!repairMode && nd.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT) {
      const excess = Math.min(2.6, nd.gershgorinRatio - JBEAM_GERSHGORIN_LIMIT + 0.15);
      const alt = (substepIdx & 1) === 0 ? 1.0 : -1.0;
      ax += alt * excess * 1500.0;
      ay -= alt * excess * 1800.0;
    }

    nd.vx = (nd.vx + ax * DT_COUPLED) * 0.996;
    nd.vy = (nd.vy + ay * DT_COUPLED) * 0.996;
    nd.x += nd.vx * DT_COUPLED;
    nd.y += nd.vy * DT_COUPLED;

    const dxR = nd.x - nd.restX;
    const dyR = nd.y - nd.restY;
    const disp = Math.hypot(dxR, dyR);
    if (!Number.isFinite(disp) || disp > MAX_EXCURSION_M) {
      if (Number.isFinite(disp) && disp > 1e-9) {
        const s = MAX_EXCURSION_M / disp;
        nd.x = nd.restX + dxR * s;
        nd.y = nd.restY + dyR * s;
      } else {
        nd.x = nd.restX;
        nd.y = nd.restY;
      }
      nd.vx = clamp(-nd.vx * 0.4, -15, 15);
      nd.vy = clamp(-nd.vy * 0.4, -15, 15);
    }
  }

  return peakStrain;
}

function stepCoupledArenas(
  state: TraceInspectorState,
  vramBurstKb: number,
  strainFactor: number,
): void {
  const arenaAuditParams: DeckParams = { pageGranularityBytes: "4096" };
  const opsCount = strainFactor > 0.025 ? 3 : 2;

  for (let op = 0; op < opsCount; op += 1) {
    const occupancy = state.candArena.allocatedBytes / VRAM_ARENA_BYTES;
    const doFree =
      state.candArena.allocations.length > 8 &&
      (occupancy > 0.52 || state.rng.nextFloat() < 0.34);

    if (doFree) {
      const frac = state.rng.nextFloat();
      const cIdx = Math.min(
        state.candArena.allocations.length - 1,
        Math.floor(frac * state.candArena.allocations.length),
      );
      freeVramBlockAtIndex(state.candArena, cIdx);
      if (state.repArena.allocations.length > 0) {
        const rIdx = Math.min(
          state.repArena.allocations.length - 1,
          Math.floor(frac * state.repArena.allocations.length),
        );
        freeVramBlockAtIndex(state.repArena, rIdx);
      }
    } else {
      const kind: VramResourceKind =
        (state.simStep + op) % 2 === 0 ? "linear" : "optimal";
      // Non-4KB-multiple sub-page deformed mesh buffers & streamed decal tiles expose aliasing when unguarded
      const subPageBlocks = 3 + state.rng.nextInt(0, 11);
      const burstBlocks = Math.max(
        4,
        Math.floor(((vramBurstKb * 1024 * (0.4 + strainFactor * 3.0)) / 256) * state.rng.nextRange(0.25, 0.95)),
      );
      const rawBlocks = op === 0 ? subPageBlocks : burstBlocks;
      const nonPageMultiple = rawBlocks % 16 === 0 ? rawBlocks + 3 : rawBlocks;
      const reqBytes = Math.min(262144, nonPageMultiple * 256);

      allocateVramBlock(state.candArena, kind, reqBytes, false, 4096);
      allocateVramBlock(state.repArena, kind, reqBytes, true, 4096);
    }
  }

  auditVramArena(state.candArena, arenaAuditParams);
  auditVramArena(state.repArena, arenaAuditParams);
}

function syncModeWithParams(state: TraceInspectorState, params: DeckParams): void {
  const requestedMode = strParam(params, "traceSource", "coupled-live") as BuiltinTraceKey;
  if (requestedMode !== state.lastTraceSourceParam) {
    state.lastTraceSourceParam = requestedMode;
    state.hasExternalTrace = false;
    state.activeParsedTrace = getBuiltinTrace(requestedMode);
    state.playheadIdx = 0;
  } else if (!state.hasExternalTrace && requestedMode !== "coupled-live" && state.activeParsedTrace === null) {
    state.activeParsedTrace = getBuiltinTrace(requestedMode);
  }
}

/**
 * Loads an externally parsed `physdeck.trace.v1`, `.jbeam`, or GPU sub-allocator trace
 * directly into Deck 7 state.
 */
export function applyParsedTraceToInspectorState(
  state: TraceInspectorState,
  parsed: TraceParseSuccess,
): void {
  state.hasExternalTrace = true;
  state.activeParsedTrace = parsed;
  state.playheadIdx = 0;
}

/**
 * Returns the active `PhysDeckTraceV1` trace when Deck 7 is inspecting a built-in
 * or externally loaded trace, or synthesizes a live coupled trace snapshot otherwise.
 */
export function getInspectorActiveTrace(
  state: TraceInspectorState,
  params: DeckParams,
): PhysDeckTraceV1 {
  syncModeWithParams(state, params);
  if (state.activeParsedTrace !== null) {
    return state.activeParsedTrace.trace;
  }

  const frames = [];
  for (let i = 0; i < 16; i += 1) {
    const idx = (state.ringIdx + HISTORY_LEN - 16 + i) % HISTORY_LEN;
    const candD = Number((state.candDefectRing[idx] ?? 0).toFixed(4));
    const repD = Number((state.repDefectRing[idx] ?? 0).toFixed(4));
    frames.push({
      step: Math.max(0, state.simStep - 15 + i),
      label: `Coupled frame ${Math.max(0, state.simStep - 15 + i)}`,
      values: [
        Number(state.candMaxRatio.toFixed(4)),
        state.candArena.granularityHazardPages,
        candD,
      ],
      reference: [
        Number(state.repMaxRatio.toFixed(4)),
        state.repArena.granularityHazardPages,
        repD,
      ],
      defect: candD,
    });
  }

  const hasBreach =
    state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT ||
    state.candArena.granularityHazardPages > 0;

  return {
    schema: "physdeck.trace.v1",
    source: "physdeck",
    version: "1.1.0",
    title: "Coupled 2000 Hz Frame + 16 MB bufferImageGranularity Trace",
    gateName: "physdeck.coupled_frame_vram",
    verdict: hasBreach ? "FAIL" : "PASS",
    summary: hasBreach
      ? `Candidate coupled loop recorded Gershgorin r = ${state.candMaxRatio.toFixed(2)} and ${state.candArena.granularityHazardPages} 4 KB page-aliasing hazards; repaired fallback kept r = ${state.repMaxRatio.toFixed(2)} and 0 hazards.`
      : `Coupled 2000 Hz frame (r = ${state.candMaxRatio.toFixed(2)}) and 16 MB arena remain within invariant bounds.`,
    targetDeck: "trace-inspector",
    frames,
    metrics: getMetrics(state, params),
  };
}

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "toggle",
    key: "showRepaired",
    label: "Show Repaired Fallback",
  },
  {
    kind: "select",
    key: "traceSource",
    label: "Simulation or Trace Preset",
    options: [
      { value: "coupled-live", label: "Coupled 2000 Hz Frame + 16 MB VRAM" },
      { value: "pasteur-kink", label: "Pasteur Tesseract Adjoint Kink" },
      { value: "zeroth-wedge", label: "Zeroth Slow-Manifold Lyapunov Wedge" },
      { value: "beamng-hub", label: "BeamNG 36-Spoke Hub Instability" },
      { value: "traverse-aliasing", label: "Traverse 4 KB Page Aliasing" },
    ],
  },
  {
    kind: "slider",
    key: "spokeSpring",
    label: "Frame Spoke Stiffness",
    min: 100000,
    max: 460000,
    step: 5000,
    unit: "N/m",
  },
  {
    kind: "slider",
    key: "hubMassKg",
    label: "Wheel Hub Node Mass",
    min: 1.4,
    max: 10.0,
    step: 0.1,
    unit: "kg",
  },
  {
    kind: "slider",
    key: "vramBurstKb",
    label: "VRAM Stream Envelope",
    min: 8,
    max: 192,
    step: 8,
    unit: "KB",
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "inject-coupled-breach", label: "Inject Hub + 4 KB Aliasing Spike" },
  { id: "return-coupled-live", label: "Run Coupled Frame + VRAM Sim" },
  { id: "rewind-trace", label: "Rewind Trace Playhead" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "pasteur-tesseract-kink",
    label: "Pasteur Tesseract Adjoint Kink",
    params: {
      showRepaired: true,
      traceSource: "pasteur-kink",
      spokeSpring: 155000,
      hubMassKg: 5.4,
      vramBurstKb: 48,
    },
  },
  {
    id: "zeroth-lyapunov-wedge",
    label: "Zeroth Slow-Manifold Lyapunov Wedge",
    params: {
      showRepaired: true,
      traceSource: "zeroth-wedge",
      spokeSpring: 155000,
      hubMassKg: 5.4,
      vramBurstKb: 48,
    },
  },
  {
    id: "beamng-36-spoke-hub",
    label: "BeamNG 36-Spoke Hub Instability",
    params: {
      showRepaired: true,
      traceSource: "beamng-hub",
      spokeSpring: 420000,
      hubMassKg: 1.8,
      vramBurstKb: 64,
    },
  },
  {
    id: "traverse-4kb-aliasing",
    label: "Traverse 4 KB Page Aliasing",
    params: {
      showRepaired: true,
      traceSource: "traverse-aliasing",
      spokeSpring: 155000,
      hubMassKg: 5.4,
      vramBurstKb: 48,
    },
  },
];

function defaultParams(): DeckParams {
  return {
    showRepaired: true,
    traceSource: "coupled-live",
    spokeSpring: 155000,
    hubMassKg: 5.4,
    vramBurstKb: 48,
  };
}

function createState(seed: number, params: DeckParams): TraceInspectorState {
  const rng = new DeterministicRng(seed);
  const spokeSpring = numParam(params, "spokeSpring", 155000);
  const hubMassKg = numParam(params, "hubMassKg", 5.4);
  const vramBurstKb = numParam(params, "vramBurstKb", 48);
  const traceSource = strParam(params, "traceSource", "coupled-live") as BuiltinTraceKey;

  const candMesh = buildCoupledSpaceframe(hubMassKg);
  const repMesh = buildCoupledSpaceframe(hubMassKg);

  const candArena = vramSuballocDeck.createState(seed, {
    granularityGuard: false,
    pageGranularityBytes: "4096",
    autoChurn: false,
    allocSizeKb: vramBurstKb,
  });
  const repArena = vramSuballocDeck.createState(seed, {
    granularityGuard: true,
    pageGranularityBytes: "4096",
    autoChurn: false,
    allocSizeKb: vramBurstKb,
  });

  // Reset both arenas and seed identical coupled workload stream so comparison is apples-to-apples
  drainAllVramBlocks(candArena);
  drainAllVramBlocks(repArena);

  const candEval = evaluateCoupledRatios(
    candMesh.nodes,
    candMesh.beams,
    spokeSpring,
    hubMassKg,
    false,
  );
  const repEval = evaluateCoupledRatios(
    repMesh.nodes,
    repMesh.beams,
    spokeSpring,
    hubMassKg,
    true,
  );

  const state: TraceInspectorState = {
    seed,
    rng,
    candNodes: candMesh.nodes,
    repNodes: repMesh.nodes,
    candBeams: candMesh.beams,
    repBeams: repMesh.beams,
    candArena,
    repArena,
    candDefectRing: new Float64Array(HISTORY_LEN),
    repDefectRing: new Float64Array(HISTORY_LEN),
    ringIdx: 0,
    simStep: 0,
    roadPhase: rng.nextFloat(),
    impulseTimer: 0,
    candMaxRatio: candEval.maxRatio,
    repMaxRatio: repEval.maxRatio,
    pairwiseMaxRatio: candEval.pairwiseMax,
    pointerActive: false,
    pointerFx: 0,
    pointerFy: 0,
    inspectedPage: 0,
    lastTraceSourceParam: traceSource,
    hasExternalTrace: false,
    activeParsedTrace: getBuiltinTrace(traceSource),
    playheadIdx: 0,
  };

  for (let w = 0; w < 18; w += 1) {
    stepCoupledArenas(state, vramBurstKb, 0.02);
  }
  for (let s = 0; s < 32; s += 1) {
    state.roadPhase += 12.0 * DT_COUPLED;
    stepCoupledMeshSubstep(
      state.candNodes,
      state.candBeams,
      spokeSpring,
      hubMassKg,
      false,
      state.roadPhase,
      0,
      false,
      0,
      0,
      s,
    );
    stepCoupledMeshSubstep(
      state.repNodes,
      state.repBeams,
      spokeSpring,
      hubMassKg,
      true,
      state.roadPhase,
      0,
      false,
      0,
      0,
      s,
    );
  }

  state.candDefectRing[0] =
    Math.max(0, state.candMaxRatio - JBEAM_GERSHGORIN_LIMIT) +
    state.candArena.granularityHazardPages;
  state.repDefectRing[0] =
    Math.max(0, state.repMaxRatio - JBEAM_GERSHGORIN_LIMIT) +
    state.repArena.granularityHazardPages;
  state.ringIdx = 1;

  return state;
}

function step(state: TraceInspectorState, params: DeckParams, substeps = 1): void {
  syncModeWithParams(state, params);
  const frames = Math.max(1, Math.floor(substeps));

  if (state.activeParsedTrace !== null) {
    const totalFrames = Math.max(1, state.activeParsedTrace.trace.frames.length);
    state.playheadIdx = (state.playheadIdx + frames) % totalFrames;
    state.simStep += frames;
    return;
  }

  const spokeSpring = Math.max(10000, numParam(params, "spokeSpring", 155000));
  const hubMassKg = Math.max(0.2, numParam(params, "hubMassKg", 5.4));
  const vramBurstKb = clamp(numParam(params, "vramBurstKb", 48), 8, 256);

  for (let f = 0; f < frames; f += 1) {
    let maxStrain = 0;
    for (let s = 0; s < SUBSTEPS_COUPLED; s += 1) {
      state.roadPhase += 14.0 * DT_COUPLED;
      const boost = state.impulseTimer > 0 ? state.impulseTimer / 0.35 : 0;
      if (state.impulseTimer > 0) {
        state.impulseTimer = Math.max(0, state.impulseTimer - DT_COUPLED);
      }

      const candStrain = stepCoupledMeshSubstep(
        state.candNodes,
        state.candBeams,
        spokeSpring,
        hubMassKg,
        false,
        state.roadPhase,
        boost,
        state.pointerActive,
        state.pointerFx,
        state.pointerFy,
        state.simStep * SUBSTEPS_COUPLED + s,
      );
      stepCoupledMeshSubstep(
        state.repNodes,
        state.repBeams,
        spokeSpring,
        hubMassKg,
        true,
        state.roadPhase,
        boost,
        state.pointerActive,
        state.pointerFx,
        state.pointerFy,
        state.simStep * SUBSTEPS_COUPLED + s,
      );
      maxStrain = Math.max(maxStrain, candStrain);
    }

    const candEval = evaluateCoupledRatios(
      state.candNodes,
      state.candBeams,
      spokeSpring,
      hubMassKg,
      false,
    );
    const repEval = evaluateCoupledRatios(
      state.repNodes,
      state.repBeams,
      spokeSpring,
      hubMassKg,
      true,
    );
    state.candMaxRatio = candEval.maxRatio;
    state.repMaxRatio = repEval.maxRatio;
    state.pairwiseMaxRatio = candEval.pairwiseMax;

    stepCoupledArenas(state, vramBurstKb, maxStrain);

    state.candDefectRing[state.ringIdx] =
      Math.max(0, state.candMaxRatio - JBEAM_GERSHGORIN_LIMIT) +
      state.candArena.granularityHazardPages;
    state.repDefectRing[state.ringIdx] =
      Math.max(0, state.repMaxRatio - JBEAM_GERSHGORIN_LIMIT) +
      state.repArena.granularityHazardPages;
    state.ringIdx = (state.ringIdx + 1) % HISTORY_LEN;
    state.simStep += 1;
  }
}

function applyAction(state: TraceInspectorState, actionId: string, params: DeckParams): void {
  if (actionId === "inject-coupled-breach") {
    params.traceSource = "coupled-live";
    params.spokeSpring = 430000;
    params.hubMassKg = 1.6;
    params.vramBurstKb = 96;
    state.lastTraceSourceParam = "coupled-live";
    state.hasExternalTrace = false;
    state.activeParsedTrace = null;
    state.impulseTimer = 0.35;
    const hub = state.candNodes[IDX_HUB_NODE];
    if (hub !== undefined) {
      hub.vy += 2.6;
    }
    step(state, params, 2);
  } else if (actionId === "return-coupled-live") {
    params.traceSource = "coupled-live";
    params.spokeSpring = 155000;
    params.hubMassKg = 5.4;
    params.vramBurstKb = 48;
    state.lastTraceSourceParam = "coupled-live";
    state.hasExternalTrace = false;
    state.activeParsedTrace = null;
    state.playheadIdx = 0;
    step(state, params, 1);
  } else if (actionId === "rewind-trace") {
    state.playheadIdx = 0;
  }
}

function handlePointer(
  state: TraceInspectorState,
  normX: number,
  normY: number,
  isPressed: boolean,
  params: DeckParams,
): void {
  syncModeWithParams(state, params);

  if (state.activeParsedTrace !== null) {
    const totalFrames = state.activeParsedTrace.trace.frames.length;
    if (isPressed && normX >= 0.5 && totalFrames > 0) {
      const rel = clamp((normX - 0.53) / 0.44, 0, 0.9999);
      state.playheadIdx = Math.floor(rel * totalFrames);
    }
    return;
  }

  if (normX >= 0.5) {
    state.pointerActive = false;
    const col = clamp(Math.floor(((normX - 0.53) / 0.44) * 64), 0, 63);
    const row = clamp(Math.floor(((normY - 0.14) / 0.45) * 64), 0, 63);
    state.inspectedPage = row * 64 + col;
    return;
  }

  if (!isPressed) {
    state.pointerActive = false;
    state.pointerFx = 0;
    state.pointerFy = 0;
    return;
  }

  const targetX = ((normX - 0.3) / 0.18) * 0.35;
  const targetY = ((0.52 - normY) / 0.38) * 0.35;
  const hub = state.candNodes[IDX_HUB_NODE];
  if (hub !== undefined) {
    state.pointerActive = true;
    state.pointerFx = clamp((targetX - hub.x) * 16000, -3200, 3200);
    state.pointerFy = clamp((targetY - hub.y) * 16000, -4000, 4000);
  }
}

function verdictBadgeColor(verdict: PhysDeckTraceV1["verdict"]): string {
  switch (verdict) {
    case "PASS":
      return "#36d399";
    case "HOLD":
    case "INSUFFICIENT_POWER":
      return "#fbbd23";
    case "FAIL":
      return "#f87272";
  }
}

function renderCoupledLiveCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: TraceInspectorState,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);

  // Left Panel: Coupled 2000 Hz Spaceframe & Hub (Candidate vs Repaired overlay)
  const originX = splitX * 0.62;
  const originY = height * 0.53;
  const scale = Math.min(splitX, height) * 0.52;
  const toX = (xm: number): number => originX + xm * scale;
  const toY = (ym: number): number => originY - ym * scale;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Coupled 2000 Hz Soft-Body Frame (Candidate vs Repaired)", 16, 24);

  const breach = state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT;
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = breach ? "#f87272" : "#9fd0ff";
  ctx.fillText(
    `Candidate r_max: ${state.candMaxRatio.toFixed(2)} / 2.00 | Pairwise: ${state.pairwiseMaxRatio.toFixed(2)}`,
    16,
    42,
  );
  ctx.fillStyle = showRepaired ? "#36d399" : "#93a6c2";
  ctx.fillText(
    showRepaired
      ? `Repaired Fallback ON: r_rep = ${state.repMaxRatio.toFixed(2)} (teal twin overlaid)`
      : "Repaired Fallback OFF: unmitigated candidate stiffness active",
    16,
    58,
  );

  // Kerb ground strip
  const groundY = toY(-WHEEL_RAD_M + 0.008);
  ctx.fillStyle = "rgba(32, 45, 66, 0.78)";
  ctx.fillRect(16, groundY, splitX - 32, height - groundY - 16);

  // Draw Repaired mesh twin first in calm emerald when showRepaired is ON
  if (showRepaired) {
    ctx.strokeStyle = "rgba(54, 211, 153, 0.55)";
    ctx.lineWidth = 2.0;
    for (const b of state.repBeams) {
      const na = state.repNodes[b.a];
      const nb = state.repNodes[b.b];
      if (na === undefined || nb === undefined) {
        continue;
      }
      ctx.beginPath();
      ctx.moveTo(toX(na.x), toY(na.y));
      ctx.lineTo(toX(nb.x), toY(nb.y));
      ctx.stroke();
    }
  }

  // Draw Candidate mesh
  for (const b of state.candBeams) {
    const na = state.candNodes[b.a];
    const nb = state.candNodes[b.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(toX(na.x), toY(na.y));
    ctx.lineTo(toX(nb.x), toY(nb.y));
    ctx.strokeStyle =
      b.isSpoke && breach
        ? "rgba(248, 114, 114, 0.9)"
        : b.isSpoke
          ? "rgba(125, 211, 252, 0.72)"
          : "#9fb6d6";
    ctx.lineWidth = b.isSpoke ? 1.4 : 2.6;
    ctx.stroke();
  }

  for (let i = 0; i < state.candNodes.length; i += 1) {
    const nd = state.candNodes[i];
    if (nd === undefined) {
      continue;
    }
    const px = toX(nd.x);
    const py = toY(nd.y);
    const nodeBreach = nd.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT;
    ctx.beginPath();
    ctx.arc(px, py, i === IDX_HUB_NODE ? 7.5 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = nodeBreach
      ? "#f87272"
      : nd.pinned
        ? "#93a6c2"
        : i === IDX_HUB_NODE
          ? "#36d399"
          : "#e7eef8";
    ctx.fill();
  }

  // Divider
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  // Right Panel: 16 MB bufferImageGranularity Arena Comparison + Coupled Defect History
  const rx = splitX + 16;
  const rw = width - splitX - 32;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("16 MB Vulkan Page Arena (4,096 x 4 KB Pages) & Coupled Defect", rx, 24);

  const drawPageStrip = (
    arena: VramSuballocState,
    topY: number,
    stripH: number,
    label: string,
    labelColor: string,
  ): void => {
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillStyle = labelColor;
    ctx.fillText(label, rx, topY - 5);

    ctx.fillStyle = "#0b111b";
    ctx.fillRect(rx, topY, rw, stripH);
    const bins = 128;
    const pagesPerBin = Math.floor(VRAM_PAGE_COUNT / bins);
    const binW = rw / bins;

    for (let b = 0; b < bins; b += 1) {
      let hasHazard = false;
      let hasOpt = false;
      let hasLin = false;
      let hasShared = false;
      const baseP = b * pagesPerBin;
      for (let p = 0; p < pagesPerBin; p += 1) {
        const code = arena.pageHeatmap[baseP + p] ?? 0;
        if (code === PAGE_HAZARD_CONFLICT) {
          hasHazard = true;
          break;
        } else if (code === PAGE_SAME_KIND_SHARED) {
          hasShared = true;
        } else if (code === PAGE_OPTIMAL_ONLY) {
          hasOpt = true;
        } else if (code === PAGE_LINEAR_ONLY) {
          hasLin = true;
        }
      }
      if (hasHazard) {
        ctx.fillStyle = "#f87272";
      } else if (hasShared) {
        ctx.fillStyle = "#36d399";
      } else if (hasOpt) {
        ctx.fillStyle = "#fbbd23";
      } else if (hasLin) {
        ctx.fillStyle = "#4da3ff";
      } else {
        continue;
      }
      ctx.fillRect(rx + b * binW, topY + 2, Math.max(1.5, binW - 0.6), stripH - 4);
    }
    ctx.strokeStyle = "#24334a";
    ctx.lineWidth = 1;
    ctx.strokeRect(rx, topY, rw, stripH);
  };

  drawPageStrip(
    state.candArena,
    54,
    68,
    `Candidate (256 B naive align): ${state.candArena.granularityHazardPages} aliasing pages`,
    state.candArena.granularityHazardPages > 0 ? "#f87272" : "#9fd0ff",
  );

  if (showRepaired) {
    drawPageStrip(
      state.repArena,
      148,
      68,
      `Repaired (4096 B page guard): ${state.repArena.granularityHazardPages} aliasing pages`,
      "#36d399",
    );
  } else {
    ctx.fillStyle = "#0b111b";
    ctx.strokeStyle = "#24334a";
    ctx.fillRect(rx, 148, rw, 68);
    ctx.strokeRect(rx, 148, rw, 68);
    ctx.fillStyle = "#93a6c2";
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText("Enable Show Repaired Fallback to compare guarded 4 KB layout", rx + 12, 186);
  }

  // Rolling coupled defect chart at bottom right
  const chartY = 252;
  const chartH = height - chartY - 24;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Coupled Invariant Defect Timeline (Gershgorin Excess + 4 KB Collisions)", rx, chartY - 8);

  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, chartY, rw, chartH);
  ctx.strokeRect(rx, chartY, rw, chartH);

  let peakD = 2.0;
  for (let i = 0; i < HISTORY_LEN; i += 1) {
    peakD = Math.max(peakD, state.candDefectRing[i] ?? 0, state.repDefectRing[i] ?? 0);
  }

  const plotTrace = (ring: Float64Array, color: string, lineW: number): void => {
    ctx.beginPath();
    for (let n = 0; n < HISTORY_LEN; n += 1) {
      const idx = (state.ringIdx + n) % HISTORY_LEN;
      const val = ring[idx] ?? 0;
      const px = rx + (rw * n) / (HISTORY_LEN - 1);
      const py = chartY + chartH - 14 - clamp(val / peakD, 0, 1) * (chartH - 28);
      if (n === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.stroke();
  };

  plotTrace(state.candDefectRing, "#f87272", 1.9);
  if (showRepaired) {
    plotTrace(state.repDefectRing, "#36d399", 1.9);
  }

  const inspectedCode =
    (showRepaired ? state.repArena.pageHeatmap[state.inspectedPage] : state.candArena.pageHeatmap[state.inspectedPage]) ?? 0;
  ctx.fillStyle = "#93a6c2";
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillText(
    `Inspected 4 KB Page #${state.inspectedPage} | State code: ${inspectedCode} | Drop JSON or .jbeam anytime`,
    rx + 8,
    chartY + chartH - 4,
  );
}

function renderJbeamOverlayCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  overlay: ParsedJbeamOverlay,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);

  // Compute 2D bounding box across X and Y (falling back to X and Z if Y span is tiny)
  let minX = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let minZ = Number.POSITIVE_INFINITY;
  let maxZ = Number.NEGATIVE_INFINITY;

  for (const nd of overlay.nodes) {
    minX = Math.min(minX, nd.x);
    maxX = Math.max(maxX, nd.x);
    minY = Math.min(minY, nd.y);
    maxY = Math.max(maxY, nd.y);
    minZ = Math.min(minZ, nd.z);
    maxZ = Math.max(maxZ, nd.z);
  }
  const useZ = maxY - minY < 1e-4 && maxZ - minZ >= 1e-4;
  const loV = useZ ? minZ : minY;
  const hiV = useZ ? maxZ : maxY;
  const spanU = Math.max(0.1, maxX - minX);
  const spanV = Math.max(0.1, hiV - loV);

  const pad = 44;
  const scale = Math.min((splitX - pad * 2) / spanU, (height - 110 - pad) / spanV);
  const midU = 0.5 * (minX + maxX);
  const midV = 0.5 * (loV + hiV);
  const cx = splitX * 0.5;
  const cy = height * 0.55;

  const mapU = (u: number): number => cx + (u - midU) * scale;
  const mapV = (v: number): number => cy - (v - midV) * scale;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(`JBeam 2000 Hz Graph: ${overlay.partName}`, 16, 24);
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(
    `Verdict: ${trace.verdict} | Max r_i: ${overlay.maxGershgorinRatio.toFixed(2)} | Pairwise: ${overlay.maxPairwiseRatio.toFixed(2)}`,
    16,
    42,
  );
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(
    `Nodes: ${overlay.nodes.length} | Beams: ${overlay.beams.length} | dt = ${(overlay.dtSec * 1000).toFixed(2)} ms`,
    16,
    58,
  );

  const phaseOsc = Math.sin(playheadIdx * 0.9);
  for (const b of overlay.beams) {
    const n1 = overlay.nodes[b.idx1];
    const n2 = overlay.nodes[b.idx2];
    if (n1 === undefined || n2 === undefined) {
      continue;
    }
    const v1 = useZ ? n1.z : n1.y;
    const v2 = useZ ? n2.z : n2.y;
    const edgeUnstable =
      !showRepaired &&
      (n1.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT ||
        n2.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT);
    ctx.beginPath();
    ctx.moveTo(mapU(n1.x), mapV(v1));
    ctx.lineTo(mapU(n2.x), mapV(v2));
    ctx.strokeStyle = edgeUnstable
      ? "rgba(248, 114, 114, 0.88)"
      : showRepaired && b.repairedSpring < b.beamSpring
        ? "rgba(54, 211, 153, 0.85)"
        : "rgba(125, 211, 252, 0.68)";
    ctx.lineWidth = edgeUnstable ? 2.0 : 1.5;
    ctx.stroke();
  }

  for (const nd of overlay.nodes) {
    const activeRatio = showRepaired ? nd.repairedRatio : nd.gershgorinRatio;
    const unstable = activeRatio > JBEAM_GERSHGORIN_LIMIT;
    const jitter = unstable ? phaseOsc * 4.5 : 0;
    const px = mapU(nd.x) + jitter;
    const py = mapV(useZ ? nd.z : nd.y) - jitter;
    if (unstable) {
      ctx.beginPath();
      ctx.arc(px, py, 13, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(248, 114, 114, 0.25)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(px, py, nd.degree >= 6 ? 6.5 : 4.2, 0, Math.PI * 2);
    ctx.fillStyle = unstable ? "#f87272" : showRepaired ? "#36d399" : "#e7eef8";
    ctx.fill();
  }

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  // Right Panel: Per-Node Gershgorin Eigenvalue Ratio r_i Bar Comparison (Candidate vs Repaired)
  const rx = splitX + 16;
  const rw = width - splitX - 32;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Nodal Gershgorin Eigenvalue Ratio r_i = dt^2 * sum(2*k_ij / m_i)", rx, 24);

  const sortedNodes = [...overlay.nodes]
    .sort((a, b) => b.gershgorinRatio - a.gershgorinRatio)
    .slice(0, 12);
  const maxBarScale = Math.max(2.6, overlay.maxGershgorinRatio * 1.12);

  const boxY = 46;
  const boxH = height - boxY - 24;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, boxY, rw, boxH);
  ctx.strokeRect(rx, boxY, rw, boxH);

  // Verlet limit r = 2.0 vertical threshold line
  const barStartX = rx + 92;
  const barMaxW = rw - 112;
  const limitX = barStartX + (JBEAM_GERSHGORIN_LIMIT / maxBarScale) * barMaxW;
  ctx.strokeStyle = "rgba(248, 114, 114, 0.8)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(limitX, boxY + 8);
  ctx.lineTo(limitX, boxY + boxH - 22);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#f87272";
  ctx.font = "10px 'JetBrains Mono', monospace";
  ctx.fillText("r = 2.00 limit", Math.min(rx + rw - 88, limitX + 4), boxY + 18);

  const rowH = Math.min(36, Math.floor((boxH - 36) / Math.max(1, sortedNodes.length)));
  for (let i = 0; i < sortedNodes.length; i += 1) {
    const nd = sortedNodes[i];
    if (nd === undefined) {
      continue;
    }
    const ry = boxY + 28 + i * rowH;
    ctx.fillStyle = "#e7eef8";
    ctx.font = "10.5px 'JetBrains Mono', monospace";
    ctx.fillText(nd.id.slice(0, 10), rx + 8, ry + 12);

    const candW = clamp(nd.gershgorinRatio / maxBarScale, 0, 1) * barMaxW;
    ctx.fillStyle = nd.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT ? "#f87272" : "#4da3ff";
    ctx.fillRect(barStartX, ry + 2, Math.max(2, candW), showRepaired ? 7 : 13);

    if (showRepaired) {
      const repW = clamp(nd.repairedRatio / maxBarScale, 0, 1) * barMaxW;
      ctx.fillStyle = "#36d399";
      ctx.fillRect(barStartX, ry + 11, Math.max(2, repW), 7);
    }
  }
}

function renderSuballocOverlayCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  overlay: ParsedSuballocOverlay,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  const stepIdx = clamp(playheadIdx, 0, Math.max(0, overlay.steps.length - 1));
  const snap = overlay.steps[stepIdx];

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    `Candidate vs Repaired Pages (Granularity ${overlay.granularity} B)`,
    16,
    24,
  );
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(
    `Op ${stepIdx + 1}/${overlay.steps.length}: ${snap?.label ?? "idle"}`,
    16,
    42,
  );

  const drawGrid = (
    states: readonly number[],
    topY: number,
    title: string,
    titleColor: string,
  ): void => {
    ctx.fillStyle = titleColor;
    ctx.font = "11px 'JetBrains Mono', monospace";
    ctx.fillText(title, 16, topY - 6);

    const visible = Math.min(64, Math.max(16, states.length));
    const cols = 16;
    const rows = Math.ceil(visible / cols);
    const cellW = Math.floor((splitX - 36) / cols);
    const cellH = Math.min(24, Math.floor(150 / Math.max(1, rows)));

    for (let p = 0; p < visible; p += 1) {
      const code = states[p] ?? 0;
      const c = p % cols;
      const r = Math.floor(p / cols);
      const px = 16 + c * cellW;
      const py = topY + r * cellH;
      if (code === 4) {
        ctx.fillStyle = "#f87272";
      } else if (code === 3) {
        ctx.fillStyle = "#36d399";
      } else if (code === 2) {
        ctx.fillStyle = "#fbbd23";
      } else if (code === 1) {
        ctx.fillStyle = "#4da3ff";
      } else {
        ctx.fillStyle = "#111927";
      }
      ctx.fillRect(px, py, cellW - 2, cellH - 2);
    }
  };

  drawGrid(
    snap?.candidatePageStates ?? [],
    78,
    `Candidate Pages (${snap?.candidateCollisionPages.length ?? 0} aliasing collisions in red)`,
    (snap?.candidateCollisionPages.length ?? 0) > 0 ? "#f87272" : "#9fd0ff",
  );

  if (showRepaired) {
    drawGrid(
      snap?.repairedPageStates ?? [],
      284,
      `Repaired Guard Pages (${snap?.repairedCollisionPages.length ?? 0} collisions)`,
      "#36d399",
    );
  }

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  // Right Panel: Live Allocation Block Offset Table & Step Collision Timeline
  const rx = splitX + 16;
  const rw = width - splitX - 32;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Live Resource Byte Offsets (Candidate vs Repaired Guard)", rx, 24);

  const tableY = 38;
  const tableH = 260;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, tableY, rw, tableH);
  ctx.strokeRect(rx, tableY, rw, tableH);

  const blocks = (snap?.liveBlocks ?? []).slice(0, 10);
  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#93a6c2";
  ctx.fillText("ID            Kind     Size     Cand Off   Repaired Off", rx + 10, tableY + 18);

  for (let i = 0; i < blocks.length; i += 1) {
    const blk = blocks[i];
    if (blk === undefined) {
      continue;
    }
    const by = tableY + 38 + i * 21;
    ctx.fillStyle = blk.candidateAliased ? "#f87272" : blk.kind === "optimal" ? "#fbbd23" : "#9fd0ff";
    const idPad = blk.id.slice(0, 12).padEnd(13, " ");
    const kindPad = blk.kind.padEnd(8, " ");
    const sizePad = `${blk.size}B`.padEnd(8, " ");
    const candPad = String(blk.candidateOffset).padEnd(10, " ");
    const repText = showRepaired ? String(blk.repairedOffset) : "(hidden)";
    ctx.fillText(`${idPad} ${kindPad} ${sizePad} ${candPad} ${repText}`, rx + 10, by);
  }

  // Step collision defect timeline
  const timeY = 328;
  const timeH = height - timeY - 24;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Collision Timeline Across Ops (Click to Scrub Step)", rx, timeY - 8);
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, timeY, rw, timeH);
  ctx.strokeRect(rx, timeY, rw, timeH);

  const maxCol = Math.max(1, overlay.peakCandidateCollisions);
  const barSlotW = rw / Math.max(1, overlay.steps.length);
  for (let s = 0; s < overlay.steps.length; s += 1) {
    const st = overlay.steps[s];
    const colCount = st?.candidateCollisionPages.length ?? 0;
    const bh = (colCount / maxCol) * (timeH - 28);
    const bx = rx + s * barSlotW + 2;
    ctx.fillStyle = s === stepIdx ? "#fbbd23" : "#f87272";
    ctx.fillRect(bx, timeY + timeH - 16 - bh, Math.max(3, barSlotW - 4), Math.max(2, bh));
  }
}

function renderGenericTraceV1Canvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  trace: PhysDeckTraceV1,
  playheadIdx: number,
  showRepaired: boolean,
): void {
  const splitX = Math.floor(width * 0.5);
  const frameIdx = clamp(playheadIdx, 0, Math.max(0, trace.frames.length - 1));
  const frame = trace.frames[frameIdx];
  const values = frame?.values ?? [0];
  const reference = frame?.reference;

  // Left Panel: Active Frame Vector Profile (Candidate values vs Repaired reference)
  const lx = 16;
  const lw = splitX - 32;
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(trace.title.slice(0, 52), lx, 24);

  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = verdictBadgeColor(trace.verdict);
  ctx.fillText(
    `${trace.verdict} | ${trace.source} (${trace.gateName})`,
    lx,
    42,
  );
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(frame?.label ?? `Step ${frameIdx}`, lx, 58);

  const plotY = 74;
  const plotH = height - plotY - 24;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(lx, plotY, lw, plotH);
  ctx.strokeRect(lx, plotY, lw, plotH);

  let minVal = 0;
  let maxVal = 1e-6;
  for (const v of values) {
    minVal = Math.min(minVal, v);
    maxVal = Math.max(maxVal, v);
  }
  if (showRepaired && reference !== undefined) {
    for (const rv of reference) {
      minVal = Math.min(minVal, rv);
      maxVal = Math.max(maxVal, rv);
    }
  }
  const span = Math.max(1e-6, maxVal - minVal);
  const mapValY = (v: number): number =>
    plotY + plotH - 22 - ((v - minVal) / span) * (plotH - 44);

  // Zero reference line when range straddles 0
  if (minVal <= 0 && maxVal >= 0) {
    const zeroY = mapValY(0);
    ctx.strokeStyle = "rgba(147, 166, 194, 0.32)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(lx, zeroY);
    ctx.lineTo(lx + lw, zeroY);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const drawSeries = (arr: readonly number[], color: string): void => {
    if (arr.length === 1) {
      const y = mapValY(arr[0] ?? 0);
      ctx.fillStyle = color;
      ctx.fillRect(lx + 24, y - 4, lw - 48, 8);
      return;
    }
    ctx.beginPath();
    for (let i = 0; i < arr.length; i += 1) {
      const px = lx + 14 + ((lw - 28) * i) / (arr.length - 1);
      const py = mapValY(arr[i] ?? 0);
      if (i === 0) {
        ctx.moveTo(px, py);
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  };

  drawSeries(values, "#f87272");
  if (showRepaired && reference !== undefined && reference.length > 0) {
    drawSeries(reference, "#36d399");
  }

  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#f87272";
  ctx.fillText("Candidate values (coral)", lx + 10, plotY + 16);
  if (showRepaired && reference !== undefined) {
    ctx.fillStyle = "#36d399";
    ctx.fillText("Repaired reference (emerald)", lx + 210, plotY + 16);
  }

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  // Right Panel: Multi-Frame Defect Timeline + Trace Summary Card
  const rx = splitX + 16;
  const rw = width - splitX - 32;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText(
    `Frame Defect Timeline (${frameIdx + 1} of ${trace.frames.length}, Click to Scrub)`,
    rx,
    24,
  );

  const defY = 42;
  const defH = 270;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, defY, rw, defH);
  ctx.strokeRect(rx, defY, rw, defH);

  let maxDefect = 1e-6;
  for (const fr of trace.frames) {
    maxDefect = Math.max(maxDefect, Math.abs(fr.defect ?? 0));
  }

  const slotW = rw / Math.max(1, trace.frames.length);
  for (let i = 0; i < trace.frames.length; i += 1) {
    const d = Math.abs(trace.frames[i]?.defect ?? 0);
    const bh = clamp(d / maxDefect, 0.02, 1.0) * (defH - 36);
    const bx = rx + i * slotW + 2;
    ctx.fillStyle = i === frameIdx ? "#fbbd23" : showRepaired ? "#36d399" : "#f87272";
    ctx.fillRect(bx, defY + defH - 18 - bh, Math.max(3, slotW - 4), bh);
  }

  // Summary text box
  const sumY = 334;
  const sumH = height - sumY - 24;
  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.fillRect(rx, sumY, rw, sumH);
  ctx.strokeRect(rx, sumY, rw, sumH);

  ctx.fillStyle = "#9fd0ff";
  ctx.font = "600 11px Inter, sans-serif";
  ctx.fillText("Gate Summary & Cross-Suite Metadata", rx + 12, sumY + 20);

  ctx.fillStyle = "#e7eef8";
  ctx.font = "11px 'JetBrains Mono', monospace";
  const words = trace.summary.split(/\s+/u);
  let line = "";
  let lineY = sumY + 42;
  for (const w of words) {
    if ((line + " " + w).trim().length > 54) {
      ctx.fillText(line, rx + 12, lineY);
      line = w;
      lineY += 17;
      if (lineY > sumY + sumH - 12) {
        break;
      }
    } else {
      line = line.length === 0 ? w : `${line} ${w}`;
    }
  }
  if (line.length > 0 && lineY <= sumY + sumH - 10) {
    ctx.fillText(line, rx + 12, lineY);
  }
}

function render(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: TraceInspectorState,
  params: DeckParams,
): void {
  syncModeWithParams(state, params);
  const showRepaired = boolParam(params, "showRepaired", true);

  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const active = state.activeParsedTrace;
  if (active === null) {
    renderCoupledLiveCanvas(ctx, width, height, state, showRepaired);
    return;
  }

  if (active.jbeamOverlay !== undefined) {
    renderJbeamOverlayCanvas(
      ctx,
      width,
      height,
      active.jbeamOverlay,
      active.trace,
      state.playheadIdx,
      showRepaired,
    );
    return;
  }

  if (active.suballocOverlay !== undefined) {
    renderSuballocOverlayCanvas(
      ctx,
      width,
      height,
      active.suballocOverlay,
      active.trace,
      state.playheadIdx,
      showRepaired,
    );
    return;
  }

  renderGenericTraceV1Canvas(
    ctx,
    width,
    height,
    active.trace,
    state.playheadIdx,
    showRepaired,
  );
}

function getMetrics(state: TraceInspectorState, params: DeckParams): readonly DeckMetric[] {
  syncModeWithParams(state, params);
  const showRepaired = boolParam(params, "showRepaired", true);
  const active = state.activeParsedTrace;

  if (active !== null) {
    const baseMetrics = active.trace.metrics;
    if (baseMetrics !== undefined && baseMetrics.length > 0) {
      if (!showRepaired) {
        return baseMetrics;
      }
      return [
        ...baseMetrics.slice(0, 3),
        {
          label: "Repaired Fallback",
          value: "Active (Side-by-Side)",
          status: "ok",
        },
      ];
    }

    const frameIdx = clamp(
      state.playheadIdx,
      0,
      Math.max(0, active.trace.frames.length - 1),
    );
    const curFrame = active.trace.frames[frameIdx];
    const verdictStatus: MetricStatus =
      active.trace.verdict === "PASS"
        ? "ok"
        : active.trace.verdict === "FAIL"
          ? "alarm"
          : "warn";

    return [
      {
        label: "Trace Verdict",
        value: `${active.trace.verdict} (${active.trace.source})`,
        status: verdictStatus,
      },
      {
        label: "Gate Identifier",
        value: active.trace.gateName,
        status: "ok",
      },
      {
        label: "Frame Defect",
        value: `${(curFrame?.defect ?? 0).toFixed(4)} (step ${curFrame?.step ?? 0})`,
        status: (curFrame?.defect ?? 0) > 0 && !showRepaired ? "alarm" : "ok",
      },
      {
        label: "Repaired Fallback",
        value: showRepaired ? "Enabled" : "Disabled",
        status: showRepaired ? "ok" : "warn",
      },
    ];
  }

  const spokeSpring = Math.max(10000, numParam(params, "spokeSpring", 155000));
  const hubMassKg = Math.max(0.2, numParam(params, "hubMassKg", 5.4));
  const candEval = evaluateCoupledRatios(
    state.candNodes,
    state.candBeams,
    spokeSpring,
    hubMassKg,
    false,
  );
  const repEval = evaluateCoupledRatios(
    state.repNodes,
    state.repBeams,
    spokeSpring,
    hubMassKg,
    true,
  );
  state.candMaxRatio = candEval.maxRatio;
  state.repMaxRatio = repEval.maxRatio;
  state.pairwiseMaxRatio = candEval.pairwiseMax;

  const candStatus: MetricStatus =
    state.candMaxRatio > JBEAM_GERSHGORIN_LIMIT
      ? "alarm"
      : state.candMaxRatio > 1.65
        ? "warn"
        : "ok";

  const hazardStatus: MetricStatus =
    state.candArena.granularityHazardPages > 0 ? "alarm" : "ok";

  return [
    {
      label: "Candidate Gershgorin r_max",
      value: `${state.candMaxRatio.toFixed(2)} / 2.00`,
      status: candStatus,
    },
    {
      label: "Candidate 4 KB Collisions",
      value: `${state.candArena.granularityHazardPages} pages`,
      status: hazardStatus,
    },
    {
      label: "Repaired Frame & VRAM",
      value: showRepaired
        ? `r = ${state.repMaxRatio.toFixed(2)} | ${state.repArena.granularityHazardPages} collisions`
        : "Fallback hidden",
      status: showRepaired ? "ok" : "warn",
    },
    {
      label: "16 MB Arena Conservation",
      value: `${((state.repArena.allocatedBytes + state.repArena.freeBytes) / 1048576).toFixed(2)} MB`,
      status:
        state.repArena.allocatedBytes + state.repArena.freeBytes === VRAM_ARENA_BYTES
          ? "ok"
          : "alarm",
    },
  ];
}

export const traceInspectorDeck: SimulationDeck<TraceInspectorState> = {
  id: "trace-inspector",
  shortLabel: "7. Coupled Frame & Trace",
  title: "Coupled 2000 Hz Frame, VRAM Budget & Trace Inspector",
  domain: "Coupled Physics-VRAM & Cross-Suite Replay",
  summary:
    "Couples a 2000 Hz soft-body wheel-hub frame to a 16 MB Vulkan bufferImageGranularity page arena while replaying cross-suite physdeck.trace.v1 reports, raw BeamNG .jbeam meshes, and GPU sub-allocator traces side-by-side against their repaired fallbacks.",
  quickGuide: {
    howToPlay:
      "Drag the wheel hub on the left, click any of the four cross-suite presets, or use Load Trace JSON and window drag-and-drop to inspect a physdeck.trace.v1, .jbeam, or GPU sub-allocator file.",
    whatToWatch:
      "Toggle Show Repaired Fallback to compare candidate breaches (Gershgorin r_i > 2.0, 4 KB linear/optimal page collisions, Spitzer-Harm VJP kinks, or slow-manifold Lyapunov drift) against repaired execution.",
  },
  unifiedRepos: [
    "invaria",
    "vericore",
    "beamng-jbeam-stability-verifier",
    "gpu-suballoc-lean4",
  ],
  invariantFormula:
    "r_i = dt^2 * sum_j(2 * k_ij / m_i) <= 2.0  AND  (diff_kind(a, b) => page_G(a) < page_G(b))",
  wgslComputeSource: TRACE_INSPECTOR_WGSL,
  controls: CONTROLS,
  actions: ACTIONS,
  presets: PRESETS,
  defaultParams,
  createState,
  step,
  applyAction,
  handlePointer,
  render,
  getMetrics,
};
