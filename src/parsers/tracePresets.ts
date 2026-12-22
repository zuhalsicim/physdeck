// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type {
  BuiltinTraceKey,
  PhysDeckTraceV1,
  TraceParseSuccess,
} from "./traceTypes.ts";
import { parseTraceInput } from "./traceValidator.ts";

export const ALL_BUILTIN_TRACE_KEYS: readonly Exclude<BuiltinTraceKey, "coupled-live">[] = [
  "pasteur-kink",
  "zeroth-wedge",
  "beamng-hub",
  "traverse-aliasing",
];

export function buildPasteurAdjointKinkTrace(): TraceParseSuccess {
  const frames = [];
  const radialShells = 20;
  for (let step = 0; step < 18; step += 1) {
    const frontShift = 0.72 + step * 0.045;
    const values: number[] = [];
    const reference: number[] = [];
    let maxKinkDefect = 0;

    for (let r = 0; r < radialShells; r += 1) {
      const xi = 0.22 + (r / (radialShells - 1)) * 2.15 * frontShift;
      const p = 4.0;
      const smoothGrad = Math.pow(1.0 + Math.pow(xi, p), -(p + 1.0) / p);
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
    version: "1.2.0",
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

export function buildZerothLyapunovWedgeTrace(): TraceParseSuccess {
  const cEmp = 114424.0 / 9837.0;
  const frames = [];
  const angleSamples = 21;
  let maxEmpirical = Number.NEGATIVE_INFINITY;
  let maxSos = Number.NEGATIVE_INFINITY;

  for (let step = 0; step < 16; step += 1) {
    const radius = 0.04 + step * 0.015;
    const values: number[] = [];
    const reference: number[] = [];
    let maxPositiveDrift = 0;

    for (let k = 0; k < angleSamples; k += 1) {
      const theta = -0.035 + (k / (angleSamples - 1)) * 0.06;
      const x1 = radius * Math.cos(theta);
      const x2 = radius * Math.sin(theta);
      const rSq = Math.max(1e-12, x1 * x1 + x2 * x2);

      const dx1 = 0.05 * x1 + 10.0 * x2 - 4.0 * x1 * x1 * x1;
      const dx2 = -x1 - 10.0 * x2 - 4.0 * x2 * x2 * x2;

      const dVemp = (2.0 * x1 * dx1 + 2.0 * cEmp * x2 * dx2) / rSq;
      const dVsos = ((2.0 * x1 + 1.25 * x2) * dx1 + (1.25 * x1 + 11.0 * x2) * dx2) / rSq;

      values.push(Number(dVemp.toFixed(4)));
      reference.push(Number(dVsos.toFixed(4)));
      maxEmpirical = Math.max(maxEmpirical, dVemp);
      maxSos = Math.max(maxSos, dVsos);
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
    version: "1.2.0",
    title: "Zeroth Slow-Manifold Lyapunov Wedge Falsification",
    gateName: "lyapunov.slow_manifold_sos",
    verdict: "FAIL",
    summary:
      "Empirical float64 quadratic candidate passes 10,000 uniform samples yet admits positive Lie derivative dV/dt > 0 inside an origin-attached slow-manifold wedge (area < 4e-5); exact rational Lean 4 SOS certificate proves dV/dt < 0.",
    targetDeck: "trace-inspector",
    frames,
    metrics: [
      { label: "Empirical Wedge Max dV/dt", value: `+${maxEmpirical.toFixed(3)} > 0`, status: "alarm" },
      { label: "Lean 4 SOS Max dV/dt", value: `${maxSos.toFixed(3)} < 0`, status: "ok" },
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

export function buildBeamngHubInstabilityTrace(): TraceParseSuccess {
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

export function buildTraversePageAliasingTrace(): TraceParseSuccess {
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

export function getBuiltinTrace(key: BuiltinTraceKey): TraceParseSuccess | null {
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
