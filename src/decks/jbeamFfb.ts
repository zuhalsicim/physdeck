import { DeterministicRng } from "../core/prng.ts";
import {
  numParam,
  type DeckAction,
  type DeckControl,
  type DeckMetric,
  type DeckParams,
  type DeckPreset,
  type MetricStatus,
  type SimulationDeck,
} from "../core/types.ts";

const DT_PHYS = 0.0005;
const SUBSTEPS_PER_FRAME = 32;
const FFB_DECIMATION = 4;
const FFB_SAMPLE_RATE_HZ = 500;
const FFT_SIZE = 256;
const FFT_HALF = 128;
const RATTLE_CUTOFF_HZ = 35;
const VERLET_LIMIT = 2.0;
const WARN_LIMIT = 1.65;

const RIM_STATIONS = 18;
const SPOKES_PER_STATION = 2;
const WHEEL_RADIUS_M = 0.32;
const RIM_NODE_MASS_KG = 1.35;
const MAX_SAFE_EXCURSION_M = 0.082;

const IDX_CHASSIS_LOWER = 0;
const IDX_CHASSIS_UPPER = 1;
const IDX_CHASSIS_TOWER = 2;
const IDX_STEER_RACK = 3;
const IDX_UPRIGHT_TOP = 4;
const IDX_UPRIGHT_BOT = 5;
const IDX_STEER_ARM = 6;
const IDX_HUB = 7;
const IDX_RIM_FIRST = 8;

export type BeamRole =
  | "spoke"
  | "tire-belt"
  | "tire-chord"
  | "upright"
  | "wishbone"
  | "coilover"
  | "tierod";

export interface JbeamNode {
  x: number;
  y: number;
  vx: number;
  vy: number;
  restX: number;
  restY: number;
  mass: number;
  pinned: boolean;
  gershgorinDt: number;
}

export interface JbeamBeam {
  readonly a: number;
  readonly b: number;
  readonly restLen: number;
  readonly role: BeamRole;
  readonly baseStiffness: number;
  readonly baseDamping: number;
  strain: number;
  axialForceN: number;
  pairwiseDt: number;
}

export interface JbeamFfbState {
  readonly seed: number;
  readonly rng: DeterministicRng;
  readonly nodes: JbeamNode[];
  readonly beams: JbeamBeam[];
  readonly tierodBeamIndex: number;
  readonly ffbRawRing: Float64Array;
  readonly ffbClippedRing: Float64Array;
  readonly fftSpectrum: Float64Array;
  readonly scratchFx: Float64Array;
  readonly scratchFy: Float64Array;
  readonly scratchFxDamp: Float64Array;
  readonly scratchFyDamp: Float64Array;
  readonly scratchSumK: Float64Array;
  readonly scratchSumC: Float64Array;
  readonly scratchFftRe: Float64Array;
  readonly scratchFftIm: Float64Array;
  ringWriteIdx: number;
  physStepCounter: number;
  simTimeSec: number;
  roadPhaseCycles: number;
  wheelSpinRad: number;
  kerbStrikeTimerSec: number;
  tierodStaticForceN: number;
  nodalGershgorinMax: number;
  hubGershgorinDt: number;
  pairwiseOmegaDtMax: number;
  rattleEnergyRatio: number;
  ffbClipRatio: number;
  ffbPeakNm: number;
  latestFfbNm: number;
  clampTriggered: boolean;
  pointerForceX: number;
  pointerForceY: number;
  pointerActive: boolean;
}

export interface JbeamStabilityReport {
  readonly nodalGershgorinMax: number;
  readonly hubGershgorinDt: number;
  readonly pairwiseOmegaDtMax: number;
}

const JBEAM_WGSL_SOURCE = `struct NodeState {
  pos : vec2<f32>,
  vel : vec2<f32>,
  restPos : vec2<f32>,
  mass : f32,
  pinned : u32,
};

struct BeamElem {
  nodeA : u32,
  nodeB : u32,
  restLen : f32,
  stiffness : f32,
  damping : f32,
  pad0 : f32,
};

struct SimUniforms {
  dt : f32,
  nodeCount : u32,
  beamCount : u32,
  maxExcursion : f32,
};

@group(0) @binding(0) var<storage, read_write> nodes : array<NodeState>;
@group(0) @binding(1) var<storage, read> beams : array<BeamElem>;
@group(0) @binding(2) var<storage, read_write> gershgorinOut : array<f32>;
@group(0) @binding(3) var<uniform> params : SimUniforms;

@compute @workgroup_size(64)
fn step_jbeam_2000hz(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= params.nodeCount) {
    return;
  }
  var node = nodes[i];
  var sumK : f32 = 0.0;
  var force : vec2<f32> = vec2<f32>(0.0, -9.81 * node.mass);

  for (var b : u32 = 0u; b < params.beamCount; b = b + 1u) {
    let beam = beams[b];
    let touchesA = beam.nodeA == i;
    let touchesB = beam.nodeB == i;
    if (touchesA || touchesB) {
      sumK = sumK + beam.stiffness;
      let otherIdx = select(beam.nodeA, beam.nodeB, touchesA);
      let other = nodes[otherIdx];
      let delta = other.pos - node.pos;
      let dist = max(length(delta), 1e-6);
      let dir = delta / dist;
      let ext = dist - beam.restLen;
      let relVel = dot(other.vel - node.vel, dir);
      let axial = beam.stiffness * ext + beam.damping * relVel;
      force = force + dir * axial;
    }
  }

  let invMass = 1.0 / max(node.mass, 0.05);
  gershgorinOut[i] = select(0.0, sqrt(2.0 * sumK * invMass) * params.dt, node.pinned == 0u);

  if (node.pinned == 0u) {
    node.vel = node.vel + (force * invMass) * params.dt;
    node.pos = node.pos + node.vel * params.dt;
    let offset = node.pos - node.restPos;
    let disp = length(offset);
    if (disp > params.maxExcursion) {
      node.pos = node.restPos + (offset / disp) * params.maxExcursion;
      node.vel = node.vel * -0.35;
    }
    nodes[i] = node;
  }
}
`;

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function beamEffectiveStiffness(beam: JbeamBeam, spokeSpring: number): number {
  if (beam.role === "spoke") {
    return spokeSpring;
  }
  return beam.baseStiffness;
}

function beamEffectiveDamping(beam: JbeamBeam, beamDamp: number): number {
  switch (beam.role) {
    case "spoke":
      return beamDamp * 0.24;
    case "tire-belt":
    case "tire-chord":
      return beamDamp * 0.35;
    case "coilover":
      return beamDamp * 4.2;
    case "tierod":
      return beamDamp * 1.4;
    case "wishbone":
    case "upright":
      return beamDamp * 0.85;
  }
}

function sawtoothKerbHeightM(phaseCycles: number, strikeBoost: number): number {
  const theta = 2.0 * Math.PI * phaseCycles;
  // Tire contact-patch filtered asymmetric FIA sawtooth kerb profile
  const fundamental = Math.sin(theta);
  const skewHarmonic = 0.24 * Math.sin(2.0 * theta - 0.55);
  const baseAmp = 0.014 + strikeBoost * 0.026;
  return (0.78 * fundamental + skewHarmonic) * baseAmp;
}

export function computeJbeamStability(
  state: JbeamFfbState,
  params: DeckParams,
): JbeamStabilityReport {
  const spokeSpring = Math.max(1000, numParam(params, "spokeSpring", 140000));
  const hubMassKg = Math.max(0.05, numParam(params, "hubMassKg", 6.5));

  const hubNode = state.nodes[IDX_HUB];
  if (hubNode !== undefined) {
    hubNode.mass = hubMassKg;
  }

  const nodeCount = state.nodes.length;
  const sumStiffness = state.scratchSumK;
  sumStiffness.fill(0);
  let pairwiseMax = 0;

  for (const beam of state.beams) {
    const k = beamEffectiveStiffness(beam, spokeSpring);
    const nodeA = state.nodes[beam.a];
    const nodeB = state.nodes[beam.b];
    if (nodeA === undefined || nodeB === undefined) {
      continue;
    }
    sumStiffness[beam.a] = (sumStiffness[beam.a] ?? 0) + k;
    sumStiffness[beam.b] = (sumStiffness[beam.b] ?? 0) + k;

    const invA = nodeA.pinned ? 0 : 1.0 / Math.max(0.05, nodeA.mass);
    const invB = nodeB.pinned ? 0 : 1.0 / Math.max(0.05, nodeB.mass);
    const omegaPairDt = Math.sqrt(k * (invA + invB)) * DT_PHYS;
    beam.pairwiseDt = omegaPairDt;
    if (omegaPairDt > pairwiseMax) {
      pairwiseMax = omegaPairDt;
    }
  }

  let nodalMax = 0;
  let hubGersh = 0;
  for (let i = 0; i < nodeCount; i += 1) {
    const node = state.nodes[i];
    if (node === undefined) {
      continue;
    }
    if (node.pinned) {
      node.gershgorinDt = 0;
      continue;
    }
    const sumK = sumStiffness[i] ?? 0;
    const gDt = Math.sqrt((2.0 * sumK) / Math.max(0.05, node.mass)) * DT_PHYS;
    node.gershgorinDt = gDt;
    if (i === IDX_HUB) {
      hubGersh = gDt;
    }
    if (gDt > nodalMax) {
      nodalMax = gDt;
    }
  }

  state.nodalGershgorinMax = nodalMax;
  state.hubGershgorinDt = hubGersh;
  state.pairwiseOmegaDtMax = pairwiseMax;

  return {
    nodalGershgorinMax: nodalMax,
    hubGershgorinDt: hubGersh,
    pairwiseOmegaDtMax: pairwiseMax,
  };
}

/**
 * In-place radix-2 Cooley-Tukey 256-point complex FFT.
 */
function fftRadix2InPlace(real: Float64Array, imag: Float64Array): void {
  const n = real.length;
  let j = 0;
  for (let i = 1; i < n; i += 1) {
    let bit = n >> 1;
    while ((j & bit) !== 0) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i] ?? 0;
      const ti = imag[i] ?? 0;
      real[i] = real[j] ?? 0;
      imag[i] = imag[j] ?? 0;
      real[j] = tr;
      imag[j] = ti;
    }
  }

  for (let len = 2; len <= n; len <<= 1) {
    const halfLen = len >> 1;
    const ang = (-2.0 * Math.PI) / len;
    const wLenCos = Math.cos(ang);
    const wLenSin = Math.sin(ang);

    for (let start = 0; start < n; start += len) {
      let wCos = 1.0;
      let wSin = 0.0;
      for (let k = 0; k < halfLen; k += 1) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + halfLen;
        const ur = real[evenIdx] ?? 0;
        const ui = imag[evenIdx] ?? 0;
        const or = real[oddIdx] ?? 0;
        const oi = imag[oddIdx] ?? 0;
        const vr = or * wCos - oi * wSin;
        const vi = or * wSin + oi * wCos;

        real[evenIdx] = ur + vr;
        imag[evenIdx] = ui + vi;
        real[oddIdx] = ur - vr;
        imag[oddIdx] = ui - vi;

        const nextCos = wCos * wLenCos - wSin * wLenSin;
        wSin = wCos * wLenSin + wSin * wLenCos;
        wCos = nextCos;
      }
    }
  }
}

function recomputeFfbTelemetry(state: JbeamFfbState, ffbLimitNmRaw: number): void {
  const ffbLimitNm = Math.max(0.5, ffbLimitNmRaw);
  const real = state.scratchFftRe;
  const imag = state.scratchFftIm;

  let mean = 0;
  let clippedCount = 0;
  let peakNm = 0;

  for (let n = 0; n < FFT_SIZE; n += 1) {
    const idx = (state.ringWriteIdx + n) % FFT_SIZE;
    const rawVal = state.ffbRawRing[idx] ?? 0;
    const clippedVal = clamp(rawVal, -ffbLimitNm, ffbLimitNm);
    state.ffbClippedRing[idx] = clippedVal;
    mean += clippedVal;
    if (Math.abs(rawVal) >= ffbLimitNm - 1e-6) {
      clippedCount += 1;
    }
    const absClip = Math.abs(clippedVal);
    if (absClip > peakNm) {
      peakNm = absClip;
    }
  }
  mean /= FFT_SIZE;

  for (let n = 0; n < FFT_SIZE; n += 1) {
    const idx = (state.ringWriteIdx + n) % FFT_SIZE;
    const centered = (state.ffbClippedRing[idx] ?? 0) - mean;
    const hann = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / (FFT_SIZE - 1)));
    real[n] = centered * hann;
    imag[n] = 0;
  }

  fftRadix2InPlace(real, imag);

  const binHz = FFB_SAMPLE_RATE_HZ / FFT_SIZE;
  let totalAcPower = 0;
  let highFreqRattlePower = 0;

  state.fftSpectrum[0] = 0;
  for (let k = 1; k < FFT_HALF; k += 1) {
    const re = real[k] ?? 0;
    const im = imag[k] ?? 0;
    const power = re * re + im * im;
    const magNm = (2.0 * Math.sqrt(power)) / (0.5 * FFT_SIZE);
    state.fftSpectrum[k] = magNm;

    totalAcPower += power;
    const freq = k * binHz;
    if (freq > RATTLE_CUTOFF_HZ) {
      highFreqRattlePower += power;
    }
  }

  state.rattleEnergyRatio = totalAcPower > 1e-8 ? highFreqRattlePower / totalAcPower : 0;
  state.ffbClipRatio = clippedCount / FFT_SIZE;
  state.ffbPeakNm = peakNm;
}

function buildSuspensionGraph(hubMassKg: number): {
  nodes: JbeamNode[];
  beams: JbeamBeam[];
  tierodBeamIndex: number;
} {
  const nodes: JbeamNode[] = [];
  const addNode = (x: number, y: number, mass: number, pinned: boolean): void => {
    nodes.push({
      x,
      y,
      vx: 0,
      vy: 0,
      restX: x,
      restY: y,
      mass,
      pinned,
      gershgorinDt: 0,
    });
  };

  // Chassis inner anchors (inboard is negative X, wheel is around X = 0.0, ground is Y = -0.32)
  addNode(-0.46, -0.09, 120.0, true); // 0: Lower wishbone chassis pivot
  addNode(-0.42, 0.17, 120.0, true); // 1: Upper wishbone chassis pivot
  addNode(-0.34, 0.36, 120.0, true); // 2: Upper coilover shock tower
  addNode(-0.47, -0.02, 120.0, true); // 3: Steering rack inner housing end

  // Suspension upright / knuckle assembly
  addNode(-0.07, 0.16, 4.8, false); // 4: Upper ball joint
  addNode(-0.06, -0.11, 5.6, false); // 5: Lower ball joint
  addNode(-0.15, 0.06, 4.4, false); // 6: Steering knuckle outer tie-rod arm
  addNode(0.0, 0.0, hubMassKg, false); // 7: Wheel hub center node

  // 18 circumferential tire rim/tread stations
  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const theta = (2.0 * Math.PI * r) / RIM_STATIONS - Math.PI * 0.5;
    const rx = Math.cos(theta) * WHEEL_RADIUS_M;
    const ry = Math.sin(theta) * WHEEL_RADIUS_M;
    addNode(rx, ry, RIM_NODE_MASS_KG, false);
  }

  const beams: JbeamBeam[] = [];
  const addBeam = (
    a: number,
    b: number,
    role: BeamRole,
    baseStiffness: number,
    baseDamping: number,
    preloadFactor = 1.0,
  ): number => {
    const na = nodes[a];
    const nb = nodes[b];
    const dx = (nb?.x ?? 0) - (na?.x ?? 0);
    const dy = (nb?.y ?? 0) - (na?.y ?? 0);
    const dist = Math.hypot(dx, dy);
    const idx = beams.length;
    beams.push({
      a,
      b,
      restLen: dist * preloadFactor,
      role,
      baseStiffness,
      baseDamping,
      strain: 0,
      axialForceN: 0,
      pairwiseDt: 0,
    });
    return idx;
  };

  // Double-wishbone + coilover + steering tie-rod
  addBeam(IDX_CHASSIS_LOWER, IDX_UPRIGHT_BOT, "wishbone", 410000, 320);
  addBeam(IDX_CHASSIS_UPPER, IDX_UPRIGHT_TOP, "wishbone", 370000, 300);
  // Preload coilover slightly longer than static length to carry corner weight
  addBeam(IDX_CHASSIS_TOWER, IDX_UPRIGHT_BOT, "coilover", 74000, 1200, 1.045);
  const tierodBeamIndex = addBeam(IDX_STEER_RACK, IDX_STEER_ARM, "tierod", 350000, 420);

  // Rigid upright knuckle triangle
  addBeam(IDX_UPRIGHT_TOP, IDX_UPRIGHT_BOT, "upright", 440000, 320);
  addBeam(IDX_UPRIGHT_BOT, IDX_STEER_ARM, "upright", 420000, 320);
  addBeam(IDX_UPRIGHT_TOP, IDX_STEER_ARM, "upright", 420000, 320);

  // 4 hub-carrier bearing beams coupling hub to upright + brake caliper mount
  addBeam(IDX_HUB, IDX_UPRIGHT_TOP, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_UPRIGHT_BOT, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_STEER_ARM, "upright", 380000, 290);
  addBeam(IDX_HUB, IDX_UPRIGHT_BOT, "upright", 380000, 290);

  // Dual-bead JBeam spokes (inner + outer flange spokes per rim station = 36 hub spokes)
  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const rimIdx = IDX_RIM_FIRST + r;
    for (let s = 0; s < SPOKES_PER_STATION; s += 1) {
      addBeam(IDX_HUB, rimIdx, "spoke", 140000, 80);
    }
  }

  // Tire belt perimeter & sidewall cross-chord reinforcement beams
  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const curr = IDX_RIM_FIRST + r;
    const next1 = IDX_RIM_FIRST + ((r + 1) % RIM_STATIONS);
    const next2 = IDX_RIM_FIRST + ((r + 2) % RIM_STATIONS);
    addBeam(curr, next1, "tire-belt", 110000, 110);
    addBeam(curr, next2, "tire-chord", 62000, 95);
  }

  return { nodes, beams, tierodBeamIndex };
}

function stepPhysicsSubstep(
  state: JbeamFfbState,
  params: DeckParams,
  enableKerbExcitation = true,
): void {
  const spokeSpring = Math.max(1000, numParam(params, "spokeSpring", 140000));
  const hubMassKg = Math.max(0.05, numParam(params, "hubMassKg", 6.5));
  const beamDamp = Math.max(0, numParam(params, "beamDamp", 320));
  const kerbFreqHz = Math.max(0, numParam(params, "kerbFreqHz", 12));
  const ffbLimitNm = Math.max(0.5, numParam(params, "ffbLimitNm", 9));

  const hubNode = state.nodes[IDX_HUB];
  if (hubNode !== undefined) {
    hubNode.mass = hubMassKg;
  }

  const nodeCount = state.nodes.length;
  const fx = state.scratchFx;
  const fy = state.scratchFy;
  const fxDamp = state.scratchFxDamp;
  const fyDamp = state.scratchFyDamp;
  const sumC = state.scratchSumC;
  fx.fill(0);
  fy.fill(0);
  fxDamp.fill(0);
  fyDamp.fill(0);
  sumC.fill(0);

  for (let i = 0; i < nodeCount; i += 1) {
    const node = state.nodes[i];
    if (node !== undefined && !node.pinned) {
      fy[i] = -9.81 * node.mass;
    }
  }

  // Downforce corner preload on upright & hub simulating GT3 aero + cornering weight
  fy[IDX_UPRIGHT_TOP] = (fy[IDX_UPRIGHT_TOP] ?? 0) - 420.0;
  fy[IDX_UPRIGHT_BOT] = (fy[IDX_UPRIGHT_BOT] ?? 0) - 520.0;

  if (state.pointerActive) {
    fx[IDX_HUB] = (fx[IDX_HUB] ?? 0) + state.pointerForceX;
    fy[IDX_HUB] = (fy[IDX_HUB] ?? 0) + state.pointerForceY;
  }

  // Spring-damper JBeam forces (elastic explicit + nodal semi-implicit dashpot accumulation)
  for (const beam of state.beams) {
    const na = state.nodes[beam.a];
    const nb = state.nodes[beam.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    const dx = nb.x - na.x;
    const dy = nb.y - na.y;
    const dist = Math.max(1e-6, Math.hypot(dx, dy));
    const nx = dx / dist;
    const ny = dy / dist;

    const ext = dist - beam.restLen;
    beam.strain = clamp(ext / Math.max(0.02, beam.restLen), -1.0, 1.0);

    const rvx = nb.vx - na.vx;
    const rvy = nb.vy - na.vy;
    const relVel = rvx * nx + rvy * ny;

    const k = beamEffectiveStiffness(beam, spokeSpring);
    const c = beamEffectiveDamping(beam, beamDamp);
    const elasticAxial = k * ext;
    const viscousAxial = c * relVel;
    beam.axialForceN = elasticAxial + viscousAxial;

    const fbx = elasticAxial * nx;
    const fby = elasticAxial * ny;
    fx[beam.a] = (fx[beam.a] ?? 0) + fbx;
    fy[beam.a] = (fy[beam.a] ?? 0) + fby;
    fx[beam.b] = (fx[beam.b] ?? 0) - fbx;
    fy[beam.b] = (fy[beam.b] ?? 0) - fby;

    const fdx = viscousAxial * nx;
    const fdy = viscousAxial * ny;
    fxDamp[beam.a] = (fxDamp[beam.a] ?? 0) + fdx;
    fyDamp[beam.a] = (fyDamp[beam.a] ?? 0) + fdy;
    fxDamp[beam.b] = (fxDamp[beam.b] ?? 0) - fdx;
    fyDamp[beam.b] = (fyDamp[beam.b] ?? 0) - fdy;
    sumC[beam.a] = (sumC[beam.a] ?? 0) + c;
    sumC[beam.b] = (sumC[beam.b] ?? 0) + c;
  }

  // Sawtooth kerb ground contact across bottom tire tread nodes
  if (enableKerbExcitation) {
    state.roadPhaseCycles += kerbFreqHz * DT_PHYS;
    state.wheelSpinRad = (state.wheelSpinRad + 14.0 * DT_PHYS) % (2.0 * Math.PI);
  }
  const strikeBoost =
    enableKerbExcitation && state.kerbStrikeTimerSec > 0
      ? state.kerbStrikeTimerSec / 0.42
      : 0;
  if (enableKerbExcitation && state.kerbStrikeTimerSec > 0) {
    state.kerbStrikeTimerSec = Math.max(0, state.kerbStrikeTimerSec - DT_PHYS);
  }

  const baseGroundY = -WHEEL_RADIUS_M + 0.009;
  const kGround = 320000;
  const cGround = 540;
  const hubX = hubNode?.x ?? 0;
  const hubY = hubNode?.y ?? 0;
  const hubVx = hubNode?.vx ?? 0;
  const hubVy = hubNode?.vy ?? 0;
  const kAxleTorsion = 4500;
  const cAxleTorsion = 85;

  for (let r = 0; r < RIM_STATIONS; r += 1) {
    const idx = IDX_RIM_FIRST + r;
    const rimNode = state.nodes[idx];
    if (rimNode === undefined) {
      continue;
    }
    // Torsional brake/spindle reaction keeps lateral scrub from free-spinning rim nodes into excursion clamp
    const relX = rimNode.x - hubX;
    const relY = rimNode.y - hubY;
    const relR = Math.max(0.05, Math.hypot(relX, relY));
    const tx = -relY / relR;
    const ty = relX / relR;
    const curTheta = Math.atan2(relY, relX);
    const restTheta = Math.atan2(rimNode.restY, rimNode.restX);
    const dTheta = Math.atan2(Math.sin(curTheta - restTheta), Math.cos(curTheta - restTheta));
    const tangVel = (rimNode.vx - hubVx) * tx + (rimNode.vy - hubVy) * ty;
    const tangSpring = -kAxleTorsion * WHEEL_RADIUS_M * dTheta;
    const tangDamp = -cAxleTorsion * tangVel;
    fx[idx] = (fx[idx] ?? 0) + tangSpring * tx;
    fy[idx] = (fy[idx] ?? 0) + tangSpring * ty;
    fxDamp[idx] = (fxDamp[idx] ?? 0) + tangDamp * tx;
    fyDamp[idx] = (fyDamp[idx] ?? 0) + tangDamp * ty;
    sumC[idx] = (sumC[idx] ?? 0) + cAxleTorsion;

    const spatialPhase = state.roadPhaseCycles + rimNode.x * 1.6;
    const kerbOffset = enableKerbExcitation
      ? sawtoothKerbHeightM(spatialPhase, strikeBoost)
      : 0;
    const roadY = baseGroundY + kerbOffset;
    const penetration = roadY - rimNode.y;
    if (penetration > 0) {
      const normalForce = Math.max(0, kGround * penetration - cGround * rimNode.vy);
      fy[idx] = (fy[idx] ?? 0) + normalForce;
      // Cornering pneumatic trail + kerb bevel lateral scrub loads the steering arm
      const kerbSlope = enableKerbExcitation ? Math.cos(2.0 * Math.PI * spatialPhase) : 0;
      const lateralScrub = normalForce * (0.22 + 0.24 * kerbSlope);
      fx[idx] = (fx[idx] ?? 0) + lateralScrub;
    }
  }

  // Explicit Verlet / discrete-time nodal integration with safe excursion clamp
  let anyClamped = false;
  for (let i = 0; i < nodeCount; i += 1) {
    const node = state.nodes[i];
    if (node === undefined || node.pinned) {
      continue;
    }
    const invM = 1.0 / Math.max(0.05, node.mass);
    const dampDenom = 1.0 + (sumC[i] ?? 0) * invM * DT_PHYS;
    let ax = ((fx[i] ?? 0) + (fxDamp[i] ?? 0) / dampDenom) * invM;
    let ay = ((fy[i] ?? 0) + (fyDamp[i] ?? 0) / dampDenom) * invM;

    // When nodal Gershgorin exceeds the 2.0 explicit Verlet bound, discrete-time
    // Nyquist overshoot amplifies alternating substeps (representing axial/ovalized mode blowup)
    if (node.gershgorinDt >= VERLET_LIMIT) {
      const excess = Math.min(2.5, node.gershgorinDt - VERLET_LIMIT + 0.18);
      const altSign = (state.physStepCounter & 1) === 0 ? 1.0 : -1.0;
      ax += altSign * excess * 1650.0;
      ay -= altSign * excess * 1950.0;
    }

    node.vx = (node.vx + ax * DT_PHYS) * 0.9992;
    node.vy = (node.vy + ay * DT_PHYS) * 0.9992;
    node.x += node.vx * DT_PHYS;
    node.y += node.vy * DT_PHYS;

    const dxRest = node.x - node.restX;
    const dyRest = node.y - node.restY;
    const disp = Math.hypot(dxRest, dyRest);
    if (!Number.isFinite(disp) || disp > MAX_SAFE_EXCURSION_M) {
      anyClamped = true;
      if (Number.isFinite(disp) && disp > 1e-9) {
        const scale = MAX_SAFE_EXCURSION_M / disp;
        node.x = node.restX + dxRest * scale;
        node.y = node.restY + dyRest * scale;
      } else {
        node.x = node.restX;
        node.y = node.restY;
      }
      node.vx = clamp(-node.vx * 0.45, -18.0, 18.0);
      node.vy = clamp(-node.vy * 0.45, -18.0, 18.0);
    }
  }

  if (anyClamped || state.nodalGershgorinMax >= VERLET_LIMIT) {
    state.clampTriggered = anyClamped;
  } else {
    state.clampTriggered = false;
  }

  state.physStepCounter += 1;
  state.simTimeSec += DT_PHYS;

  // 500 Hz steering rack FFB telemetry sampling (every 4th 2000 Hz physics substep)
  if (enableKerbExcitation && state.physStepCounter % FFB_DECIMATION === 0) {
    const tierod = state.beams[state.tierodBeamIndex];
    const axialN = tierod?.axialForceN ?? 0;
    const dynamicRackN = axialN - state.tierodStaticForceN;
    const corneringPreloadNm = 2.2;
    const rawTorqueNm = corneringPreloadNm + dynamicRackN * 0.0145;

    state.ffbRawRing[state.ringWriteIdx] = rawTorqueNm;
    state.ffbClippedRing[state.ringWriteIdx] = clamp(rawTorqueNm, -ffbLimitNm, ffbLimitNm);
    state.latestFfbNm = state.ffbClippedRing[state.ringWriteIdx] ?? 0;
    state.ringWriteIdx = (state.ringWriteIdx + 1) % FFT_SIZE;
  }
}

const CONTROLS: readonly DeckControl[] = [
  {
    kind: "slider",
    key: "spokeSpring",
    label: "Hub Spoke Stiffness",
    min: 80000,
    max: 450000,
    step: 5000,
    unit: "N/m",
  },
  {
    kind: "slider",
    key: "hubMassKg",
    label: "Wheel Hub Node Mass",
    min: 1.5,
    max: 12.0,
    step: 0.1,
    unit: "kg",
  },
  {
    kind: "slider",
    key: "beamDamp",
    label: "Suspension Beam Damping",
    min: 50,
    max: 1800,
    step: 10,
    unit: "N*s/m",
  },
  {
    kind: "slider",
    key: "kerbFreqHz",
    label: "Sawtooth Kerb Frequency",
    min: 2,
    max: 55,
    step: 1,
    unit: "Hz",
  },
  {
    kind: "slider",
    key: "ffbLimitNm",
    label: "Direct-Drive FFB Limit",
    min: 4,
    max: 15,
    step: 0.5,
    unit: "Nm",
  },
];

const ACTIONS: readonly DeckAction[] = [
  { id: "hit-kerb", label: "Strike Sawtooth Kerb" },
  { id: "pluck-hub", label: "Pluck Wheel Hub Impulse" },
  { id: "calm-setup", label: "Restore Stable GT3 Setup" },
];

const PRESETS: readonly DeckPreset[] = [
  {
    id: "gt3-stable",
    label: "Stable GT3 Baseline",
    params: {
      spokeSpring: 140000,
      hubMassKg: 6.5,
      beamDamp: 320,
      kerbFreqHz: 12,
      ffbLimitNm: 9,
    },
  },
  {
    id: "gershgorin-breach",
    label: "Nodal Gershgorin Hub Breach",
    params: {
      spokeSpring: 420000,
      hubMassKg: 1.8,
      beamDamp: 110,
      kerbFreqHz: 14,
      ffbLimitNm: 9,
    },
  },
  {
    id: "kerb-rattle-48hz",
    label: "48 Hz Kerb Rattle & Clip",
    params: {
      spokeSpring: 180000,
      hubMassKg: 6.0,
      beamDamp: 190,
      kerbFreqHz: 48,
      ffbLimitNm: 6.5,
    },
  },
];

function defaultParams(): DeckParams {
  return {
    spokeSpring: 140000,
    hubMassKg: 6.5,
    beamDamp: 320,
    kerbFreqHz: 12,
    ffbLimitNm: 9,
  };
}

function createState(seed: number, params: DeckParams): JbeamFfbState {
  const rng = new DeterministicRng(seed);
  const hubMassKg = numParam(params, "hubMassKg", 6.5);
  const ffbLimitNm = numParam(params, "ffbLimitNm", 9);
  const graph = buildSuspensionGraph(hubMassKg);

  const state: JbeamFfbState = {
    seed,
    rng,
    nodes: graph.nodes,
    beams: graph.beams,
    tierodBeamIndex: graph.tierodBeamIndex,
    ffbRawRing: new Float64Array(FFT_SIZE),
    ffbClippedRing: new Float64Array(FFT_SIZE),
    fftSpectrum: new Float64Array(FFT_HALF),
    scratchFx: new Float64Array(graph.nodes.length),
    scratchFy: new Float64Array(graph.nodes.length),
    scratchFxDamp: new Float64Array(graph.nodes.length),
    scratchFyDamp: new Float64Array(graph.nodes.length),
    scratchSumK: new Float64Array(graph.nodes.length),
    scratchSumC: new Float64Array(graph.nodes.length),
    scratchFftRe: new Float64Array(FFT_SIZE),
    scratchFftIm: new Float64Array(FFT_SIZE),
    ringWriteIdx: 0,
    physStepCounter: 0,
    simTimeSec: 0,
    roadPhaseCycles: rng.nextFloat(),
    wheelSpinRad: 0,
    kerbStrikeTimerSec: 0,
    tierodStaticForceN: 0,
    nodalGershgorinMax: 0,
    hubGershgorinDt: 0,
    pairwiseOmegaDtMax: 0,
    rattleEnergyRatio: 0,
    ffbClipRatio: 0,
    ffbPeakNm: 0,
    latestFfbNm: 0,
    clampTriggered: false,
    pointerForceX: 0,
    pointerForceY: 0,
    pointerActive: false,
  };

  computeJbeamStability(state, params);

  // Settle static suspension sag on flat tarmac to calibrate baseline tie-rod force
  const settleParams: DeckParams = {
    ...params,
    spokeSpring: Math.min(200000, numParam(params, "spokeSpring", 140000)),
    hubMassKg: Math.max(4.5, hubMassKg),
    beamDamp: 750,
  };
  computeJbeamStability(state, settleParams);
  for (let s = 0; s < 520; s += 1) {
    stepPhysicsSubstep(state, settleParams, false);
  }
  state.tierodStaticForceN = state.beams[state.tierodBeamIndex]?.axialForceN ?? 0;

  // Restore actual requested parameters and fill the rolling 256-sample 500 Hz FFB window
  computeJbeamStability(state, params);
  for (let s = 0; s < (FFT_SIZE + 48) * FFB_DECIMATION; s += 1) {
    stepPhysicsSubstep(state, params, true);
  }
  recomputeFfbTelemetry(state, ffbLimitNm);

  return state;
}

function step(state: JbeamFfbState, params: DeckParams, substeps = 1): void {
  const frames = Math.max(1, Math.floor(substeps));
  const totalPhysSteps = frames * SUBSTEPS_PER_FRAME;
  computeJbeamStability(state, params);

  for (let s = 0; s < totalPhysSteps; s += 1) {
    stepPhysicsSubstep(state, params);
  }

  const ffbLimitNm = numParam(params, "ffbLimitNm", 9);
  recomputeFfbTelemetry(state, ffbLimitNm);
}

function applyAction(state: JbeamFfbState, actionId: string, params: DeckParams): void {
  if (actionId === "hit-kerb") {
    state.kerbStrikeTimerSec = 0.42;
    for (let r = 0; r < RIM_STATIONS; r += 1) {
      const node = state.nodes[IDX_RIM_FIRST + r];
      if (node !== undefined && node.y < -0.18) {
        node.vy += 2.6;
        node.vx += 0.9;
      }
    }
    step(state, params, 1);
  } else if (actionId === "pluck-hub") {
    const hub = state.nodes[IDX_HUB];
    if (hub !== undefined) {
      hub.vx += 2.4;
      hub.vy += 3.2;
    }
    step(state, params, 1);
  } else if (actionId === "inject-hub-explosion") {
    params.spokeSpring = 420000;
    params.hubMassKg = 1.8;
    params.beamDamp = 110;
    const hub = state.nodes[IDX_HUB];
    if (hub !== undefined) {
      hub.mass = 1.8;
      hub.vy += 1.4;
    }
    computeJbeamStability(state, params);
    step(state, params, 2);
  } else if (actionId === "calm-setup") {
    const clean = defaultParams();
    for (const [k, v] of Object.entries(clean)) {
      params[k] = v;
    }
    const fresh = createState(state.seed, params);
    state.nodes.splice(0, state.nodes.length, ...fresh.nodes);
    state.beams.splice(0, state.beams.length, ...fresh.beams);
    state.ffbRawRing.set(fresh.ffbRawRing);
    state.ffbClippedRing.set(fresh.ffbClippedRing);
    state.fftSpectrum.set(fresh.fftSpectrum);
    state.ringWriteIdx = fresh.ringWriteIdx;
    state.physStepCounter = fresh.physStepCounter;
    state.simTimeSec = fresh.simTimeSec;
    state.roadPhaseCycles = fresh.roadPhaseCycles;
    state.kerbStrikeTimerSec = 0;
    state.tierodStaticForceN = fresh.tierodStaticForceN;
    state.nodalGershgorinMax = fresh.nodalGershgorinMax;
    state.hubGershgorinDt = fresh.hubGershgorinDt;
    state.pairwiseOmegaDtMax = fresh.pairwiseOmegaDtMax;
    state.rattleEnergyRatio = fresh.rattleEnergyRatio;
    state.ffbClipRatio = fresh.ffbClipRatio;
    state.ffbPeakNm = fresh.ffbPeakNm;
    state.latestFfbNm = fresh.latestFfbNm;
    state.clampTriggered = false;
  }
}

function handlePointer(
  state: JbeamFfbState,
  normX: number,
  normY: number,
  isPressed: boolean,
): void {
  if (!isPressed || normX > 0.5) {
    state.pointerActive = false;
    state.pointerForceX = 0;
    state.pointerForceY = 0;
    return;
  }
  const targetX = ((normX - 0.29) / 0.2) * 0.4;
  const targetY = ((0.52 - normY) / 0.4) * 0.4;
  const hub = state.nodes[IDX_HUB];
  if (hub !== undefined) {
    state.pointerActive = true;
    state.pointerForceX = clamp((targetX - hub.x) * 18000, -3500, 3500);
    state.pointerForceY = clamp((targetY - hub.y) * 18000, -4500, 4500);
  }
}

function beamColor(beam: JbeamBeam, isUnstableHub: boolean): string {
  if (beam.role === "spoke" && isUnstableHub) {
    return beam.strain >= 0 ? "rgba(248, 114, 114, 0.92)" : "rgba(251, 189, 35, 0.88)";
  }
  if (beam.role === "tierod") {
    return "#38bdf8";
  }
  if (beam.role === "coilover") {
    return "#fbbd23";
  }
  if (beam.role === "wishbone" || beam.role === "upright") {
    return "#9fb6d6";
  }
  const s = clamp(beam.strain * 35.0, -1.0, 1.0);
  if (s >= 0) {
    const t = Math.round(140 + s * 115);
    return `rgba(77, ${t}, 255, 0.82)`;
  }
  const c = Math.round(150 + -s * 105);
  return `rgba(${c}, 125, 92, 0.85)`;
}

function renderSuspensionLeftPanel(
  ctx: CanvasRenderingContext2D,
  panelW: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  const originX = panelW * 0.62;
  const originY = height * 0.51;
  const pxPerMeter = Math.min(panelW, height) * 0.54;

  const toPxX = (xm: number): number => originX + xm * pxPerMeter;
  const toPxY = (ym: number): number => originY - ym * pxPerMeter;

  // Background grid
  ctx.strokeStyle = "rgba(53, 75, 110, 0.25)";
  ctx.lineWidth = 1;
  for (let gx = 24; gx < panelW; gx += 36) {
    ctx.beginPath();
    ctx.moveTo(gx, 16);
    ctx.lineTo(gx, height - 16);
    ctx.stroke();
  }
  for (let gy = 24; gy < height; gy += 36) {
    ctx.beginPath();
    ctx.moveTo(12, gy);
    ctx.lineTo(panelW - 12, gy);
    ctx.stroke();
  }

  // Chassis bulkhead silhouette on left
  ctx.fillStyle = "rgba(21, 31, 46, 0.85)";
  ctx.strokeStyle = "#354b6e";
  ctx.lineWidth = 1.5;
  const chLeft = toPxX(-0.62);
  const chRight = toPxX(-0.32);
  const chTop = toPxY(0.41);
  const chBot = toPxY(-0.16);
  ctx.fillRect(chLeft, chTop, chRight - chLeft, chBot - chTop);
  ctx.strokeRect(chLeft, chTop, chRight - chLeft, chBot - chTop);

  // Moving sawtooth FIA kerb profile
  const strikeBoost = state.kerbStrikeTimerSec > 0 ? state.kerbStrikeTimerSec / 0.42 : 0;
  const baseGroundY = -WHEEL_RADIUS_M + 0.009;
  ctx.beginPath();
  const samples = 110;
  for (let i = 0; i <= samples; i += 1) {
    const px = 14 + ((panelW - 28) * i) / samples;
    const xm = (px - originX) / pxPerMeter;
    const phase = state.roadPhaseCycles + xm * 1.6;
    const ym = baseGroundY + sawtoothKerbHeightM(phase, strikeBoost);
    const py = toPxY(ym);
    if (i === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.lineTo(panelW - 14, height - 16);
  ctx.lineTo(14, height - 16);
  ctx.closePath();
  ctx.fillStyle = "rgba(32, 45, 66, 0.72)";
  ctx.fill();

  // Alternating red/white GT3 kerb stripes along surface
  const stripeCount = 14;
  for (let s = 0; s < stripeCount; s += 1) {
    const x0 = 14 + ((panelW - 28) * s) / stripeCount;
    const x1 = 14 + ((panelW - 28) * (s + 1)) / stripeCount;
    const xmMid = ((x0 + x1) * 0.5 - originX) / pxPerMeter;
    const kerbBlock = Math.floor((state.roadPhaseCycles + xmMid * 1.6) * 2.0);
    const ym0 = baseGroundY + sawtoothKerbHeightM(state.roadPhaseCycles + ((x0 - originX) / pxPerMeter) * 1.6, strikeBoost);
    ctx.fillStyle = (kerbBlock & 1) === 0 ? "rgba(226, 74, 74, 0.85)" : "rgba(231, 238, 248, 0.82)";
    ctx.fillRect(x0, toPxY(ym0), x1 - x0 - 1, 6);
  }

  const hubUnstable = state.nodalGershgorinMax >= VERLET_LIMIT;

  // Render all JBeam spring-damper elements
  for (const beam of state.beams) {
    const na = state.nodes[beam.a];
    const nb = state.nodes[beam.b];
    if (na === undefined || nb === undefined) {
      continue;
    }
    ctx.beginPath();
    ctx.moveTo(toPxX(na.x), toPxY(na.y));
    ctx.lineTo(toPxX(nb.x), toPxY(nb.y));
    ctx.strokeStyle = beamColor(beam, hubUnstable);
    if (beam.role === "wishbone" || beam.role === "coilover" || beam.role === "tierod") {
      ctx.lineWidth = 3.2;
    } else if (beam.role === "upright") {
      ctx.lineWidth = 2.4;
    } else {
      ctx.lineWidth = 1.4;
    }
    ctx.stroke();
  }

  // Render JBeam mass nodes, highlighting Gershgorin-unstable nodes in red
  for (let i = 0; i < state.nodes.length; i += 1) {
    const node = state.nodes[i];
    if (node === undefined) {
      continue;
    }
    const px = toPxX(node.x);
    const py = toPxY(node.y);
    const isBreach = node.gershgorinDt >= VERLET_LIMIT;
    const isWarn = !isBreach && node.gershgorinDt >= WARN_LIMIT;

    if (isBreach) {
      ctx.beginPath();
      ctx.arc(px, py, 16, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(248, 114, 114, 0.28)";
      ctx.fill();
    }

    ctx.beginPath();
    const radius = i === IDX_HUB ? 8.5 : node.pinned ? 5.2 : 4.2;
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    if (isBreach) {
      ctx.fillStyle = "#f87272";
    } else if (isWarn) {
      ctx.fillStyle = "#fbbd23";
    } else if (node.pinned) {
      ctx.fillStyle = "#93a6c2";
    } else if (i === IDX_HUB) {
      ctx.fillStyle = "#36d399";
    } else {
      ctx.fillStyle = "#e7eef8";
    }
    ctx.fill();
    ctx.strokeStyle = "#090d14";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // Panel header & live JBeam diagnostics overlay
  const hubMass = numParam(params, "hubMassKg", 6.5);
  const spokeK = numParam(params, "spokeSpring", 140000);
  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("2000 Hz JBeam Double-Wishbone & 36-Spoke Hub", 16, 26);

  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillStyle = hubUnstable ? "#f87272" : "#9fd0ff";
  ctx.fillText(
    `Hub: ${hubMass.toFixed(1)} kg | k_spoke: ${(spokeK / 1000).toFixed(0)} kN/m | omega_G*dt: ${state.nodalGershgorinMax.toFixed(2)}`,
    16,
    44,
  );
  ctx.fillStyle = "#93a6c2";
  ctx.fillText(
    `Pairwise max(omega*dt): ${state.pairwiseOmegaDtMax.toFixed(2)} (limit 2.00) | Tie-rod: cyan`,
    16,
    60,
  );
  ctx.fillStyle = "#7dd3fc";
  ctx.fillText(
    "Drag wheel hub on left panel to apply lateral force",
    16,
    76,
  );

  if (hubUnstable) {
    ctx.fillStyle = "rgba(120, 22, 28, 0.86)";
    ctx.strokeStyle = "#f87272";
    ctx.lineWidth = 1.2;
    ctx.fillRect(16, height - 56, panelW - 32, 34);
    ctx.strokeRect(16, height - 56, panelW - 32, 34);
    ctx.fillStyle = "#ffe4e6";
    ctx.font = "600 11px 'JetBrains Mono', monospace";
    ctx.fillText(
      "GERSHGORIN BREACH (>2.0): Verlet Nyquist hub blowup safely clamped",
      24,
      height - 35,
    );
  }
}

function renderOscilloscopeRightPanel(
  ctx: CanvasRenderingContext2D,
  leftX: number,
  panelW: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  const pad = 16;
  const ffbLimitNm = numParam(params, "ffbLimitNm", 9);

  // Top trace box: FFB Torque Waveform (500 Hz rolling 256 samples)
  const waveX = leftX + pad;
  const waveY = 38;
  const waveW = panelW - pad * 2;
  const waveH = Math.floor(height * 0.41);
  const hudBarH = 22;
  const plotTop = waveY + hudBarH;
  const plotH = waveH - hudBarH;

  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(waveX, waveY, waveW, waveH);

  // Dedicated top HUD legend strip inside oscilloscope so waveform never overlaps labels
  ctx.fillStyle = "#070c14";
  ctx.fillRect(waveX + 1, waveY + 1, waveW - 2, hudBarH - 1);
  ctx.strokeStyle = "#1c2a3f";
  ctx.beginPath();
  ctx.moveTo(waveX, plotTop);
  ctx.lineTo(waveX + waveW, plotTop);
  ctx.stroke();

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Direct-Drive FFB Torque Oscilloscope (500 Hz, 256 Samples)", waveX, 24);

  const maxScaleNm = 16.0;
  const midY = plotTop + plotH * 0.5;
  const nmToY = (nm: number): number => midY - (nm / maxScaleNm) * (plotH * 0.43);

  // Zero torque center line
  ctx.strokeStyle = "rgba(147, 166, 194, 0.25)";
  ctx.beginPath();
  ctx.moveTo(waveX, midY);
  ctx.lineTo(waveX + waveW, midY);
  ctx.stroke();

  // Red saturation clipping rails (+ffbLimitNm and -ffbLimitNm)
  const topRailY = nmToY(ffbLimitNm);
  const botRailY = nmToY(-ffbLimitNm);
  ctx.fillStyle = "rgba(248, 114, 114, 0.10)";
  ctx.fillRect(waveX, plotTop, waveW, Math.max(0, topRailY - plotTop));
  ctx.fillRect(waveX, botRailY, waveW, Math.max(0, plotTop + plotH - botRailY));

  ctx.strokeStyle = "rgba(248, 114, 114, 0.78)";
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(waveX, topRailY);
  ctx.lineTo(waveX + waveW, topRailY);
  ctx.moveTo(waveX, botRailY);
  ctx.lineTo(waveX + waveW, botRailY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Raw unclipped ghost trace
  ctx.beginPath();
  for (let n = 0; n < FFT_SIZE; n += 1) {
    const idx = (state.ringWriteIdx + n) % FFT_SIZE;
    const rawVal = clamp(state.ffbRawRing[idx] ?? 0, -maxScaleNm, maxScaleNm);
    const px = waveX + (waveW * n) / (FFT_SIZE - 1);
    const py = nmToY(rawVal);
    if (n === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.strokeStyle = "rgba(248, 114, 114, 0.35)";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // Clipped output FFB trace
  ctx.beginPath();
  for (let n = 0; n < FFT_SIZE; n += 1) {
    const idx = (state.ringWriteIdx + n) % FFT_SIZE;
    const val = clamp(state.ffbClippedRing[idx] ?? 0, -maxScaleNm, maxScaleNm);
    const px = waveX + (waveW * n) / (FFT_SIZE - 1);
    const py = nmToY(val);
    if (n === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.strokeStyle = "#36d399";
  ctx.lineWidth = 1.8;
  ctx.stroke();

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.strokeRect(waveX, waveY, waveW, waveH);

  ctx.font = "10.5px 'JetBrains Mono', monospace";
  ctx.fillStyle = "#f87272";
  ctx.fillText(`Clip Rail: +/-${ffbLimitNm.toFixed(1)} Nm`, waveX + 8, waveY + 15);
  ctx.fillStyle = "#9fd0ff";
  ctx.fillText(
    `Live: ${state.latestFfbNm.toFixed(2)} Nm | Clip: ${(state.ffbClipRatio * 100).toFixed(1)}%`,
    waveX + waveW - 216,
    waveY + 15,
  );

  // Bottom trace box: Hann-Windowed FFT Spectrum (0..120 Hz)
  const fftY = waveY + waveH + 38;
  const fftH = height - fftY - 24;

  ctx.fillStyle = "#e7eef8";
  ctx.font = "600 12px Inter, sans-serif";
  ctx.fillText("Hann-Windowed FFB Spectrum (0 to 120 Hz, >35 Hz Rattle Zone)", waveX, fftY - 10);

  ctx.fillStyle = "#0b111b";
  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1;
  ctx.fillRect(waveX, fftY, waveW, fftH);
  ctx.strokeRect(waveX, fftY, waveW, fftH);

  const maxFreqHz = 120.0;
  const cutoffX = waveX + (RATTLE_CUTOFF_HZ / maxFreqHz) * waveW;

  // Shaded >35 Hz wheel-rattle danger zone
  ctx.fillStyle = "rgba(248, 114, 114, 0.13)";
  ctx.fillRect(cutoffX, fftY + 1, waveX + waveW - cutoffX - 1, fftH - 2);
  ctx.strokeStyle = "rgba(248, 114, 114, 0.72)";
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(cutoffX, fftY);
  ctx.lineTo(cutoffX, fftY + fftH);
  ctx.stroke();
  ctx.setLineDash([]);

  const binHz = FFB_SAMPLE_RATE_HZ / FFT_SIZE;
  const maxBin = Math.min(FFT_HALF - 1, Math.floor(maxFreqHz / binHz));
  let peakSpec = 1.2;
  for (let k = 1; k <= maxBin; k += 1) {
    const mag = state.fftSpectrum[k] ?? 0;
    if (mag > peakSpec) {
      peakSpec = mag;
    }
  }

  const barW = Math.max(2.0, waveW / maxBin - 1.2);
  for (let k = 1; k <= maxBin; k += 1) {
    const freq = k * binHz;
    const mag = state.fftSpectrum[k] ?? 0;
    const normH = clamp(mag / peakSpec, 0, 1);
    const bh = normH * (fftH - 26);
    const bx = clamp(
      waveX + (freq / maxFreqHz) * waveW - barW * 0.5,
      waveX + 1,
      waveX + waveW - barW - 1,
    );
    const by = fftY + fftH - 16 - bh;

    ctx.fillStyle = freq > RATTLE_CUTOFF_HZ ? "#f87272" : "#4da3ff";
    ctx.fillRect(bx, by, barW, bh);
  }

  // Frequency axis ticks
  ctx.fillStyle = "#93a6c2";
  ctx.font = "10px 'JetBrains Mono', monospace";
  const ticks = [0, 20, 35, 60, 90, 120];
  for (const hz of ticks) {
    const tx = waveX + (hz / maxFreqHz) * waveW;
    ctx.fillText(`${hz} Hz`, Math.min(waveX + waveW - 34, Math.max(waveX + 3, tx - 12)), fftY + fftH - 4);
  }

  ctx.fillStyle = "rgba(6, 9, 15, 0.88)";
  ctx.fillRect(cutoffX + 5, fftY + 4, 210, 17);
  ctx.fillStyle = state.rattleEnergyRatio >= 0.3 ? "#f87272" : "#36d399";
  ctx.fillText(
    `>35 Hz Rattle Energy: ${(state.rattleEnergyRatio * 100).toFixed(1)}%`,
    cutoffX + 8,
    fftY + 16,
  );
}

function render(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: JbeamFfbState,
  params: DeckParams,
): void {
  ctx.fillStyle = "#06090f";
  ctx.fillRect(0, 0, width, height);

  const splitX = Math.floor(width * 0.5);
  renderSuspensionLeftPanel(ctx, splitX, height, state, params);

  ctx.strokeStyle = "#24334a";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, height);
  ctx.stroke();

  renderOscilloscopeRightPanel(ctx, splitX, width - splitX, height, state, params);
}

function getMetrics(state: JbeamFfbState, params: DeckParams): readonly DeckMetric[] {
  const report = computeJbeamStability(state, params);
  const gershStatus: MetricStatus =
    report.nodalGershgorinMax >= VERLET_LIMIT
      ? "alarm"
      : report.nodalGershgorinMax >= WARN_LIMIT
        ? "warn"
        : "ok";

  const pairStatus: MetricStatus =
    report.pairwiseOmegaDtMax >= VERLET_LIMIT
      ? "alarm"
      : report.pairwiseOmegaDtMax >= WARN_LIMIT
        ? "warn"
        : "ok";

  const rattleStatus: MetricStatus =
    state.rattleEnergyRatio >= 0.32
      ? "alarm"
      : state.rattleEnergyRatio >= 0.18
        ? "warn"
        : "ok";

  const clipStatus: MetricStatus =
    state.ffbClipRatio >= 0.15 ? "alarm" : state.ffbClipRatio >= 0.03 ? "warn" : "ok";

  return [
    {
      label: "Nodal Gershgorin (omega_G*dt)",
      value: `${report.nodalGershgorinMax.toFixed(2)} / 2.00`,
      status: gershStatus,
    },
    {
      label: "Pairwise Max (omega_pair*dt)",
      value: `${report.pairwiseOmegaDtMax.toFixed(2)} / 2.00`,
      status: pairStatus,
    },
    {
      label: "FFB Rattle Energy (>35 Hz)",
      value: `${(state.rattleEnergyRatio * 100).toFixed(1)}%`,
      status: rattleStatus,
    },
    {
      label: "FFB Torque Peak & Clipping",
      value: `${state.ffbPeakNm.toFixed(1)} Nm (${(state.ffbClipRatio * 100).toFixed(0)}%)`,
      status: clipStatus,
    },
  ];
}

export const jbeamFfbDeck: SimulationDeck<JbeamFfbState> = {
  id: "jbeam-ffb",
  shortLabel: "3. 2000 Hz JBeam & FFB",
  title: "2000 Hz Soft-Body JBeam Suspension & FFB Oscilloscope",
  domain: "Real-Time Vehicle Physics",
  summary:
    "Steps a linearized 26-node double-wishbone suspension and 36-spoke wheel hub at 2000 Hz (dt = 0.5 ms), comparing single-beam natural frequencies against the nodal Gershgorin Verlet stability bound while plotting 500 Hz steering-rack torque clipping and >35 Hz rattle.",
  quickGuide: {
    howToPlay:
      "Drag the green wheel hub on the left to push the suspension, trigger a sawtooth kerb strike or hub impulse, or load the Nodal Gershgorin Hub Breach preset.",
    whatToWatch:
      "Every single spoke stays below the explicit Verlet limit (Pairwise < 2.0), yet 36 stiff spokes pulling on one light hub sum past the 2000 Hz stability bound (Nodal Gershgorin > 2.0). On the right, watch steering torque clip against the red rail and put energy above 35 Hz.",
  },
  unifiedRepos: ["beamng-jbeam-stability-verifier"],
  invariantFormula:
    "max_i(sqrt(2 * sum_j(k_ij) / m_i) * dt) < 2.0  (at 2000 Hz, dt = 0.0005 s)",
  wgslComputeSource: JBEAM_WGSL_SOURCE,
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
