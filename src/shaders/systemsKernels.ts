// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const JBEAM_FFB_WGSL = `struct NodeState {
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

export const VRAM_SUBALLOC_WGSL = `struct GpuAlloc {
  offset : u32,
  size : u32,
  kind : u32,
  allocId : u32,
};

struct AuditUniforms {
  allocCount : u32,
  granularityBytes : u32,
  arenaBytes : u32,
  pageCount4k : u32,
};

@group(0) @binding(0) var<storage, read> allocs : array<GpuAlloc>;
@group(0) @binding(1) var<storage, read_write> pageStateOut : array<u32>;
@group(0) @binding(2) var<storage, read_write> overlapFlags : array<u32>;
@group(0) @binding(3) var<uniform> audit : AuditUniforms;

@compute @workgroup_size(64)
fn audit_vram_pages(@builtin(global_invocation_id) gid : vec3<u32>) {
  let pageIdx = gid.x;
  if (pageIdx >= audit.pageCount4k) {
    return;
  }

  let pageStart = pageIdx * 4096u;
  let pageEnd = pageStart + 4096u;
  let safeGran = max(audit.granularityBytes, 256u);

  var linearHits4k : u32 = 0u;
  var optimalHits4k : u32 = 0u;
  var subLinMask : u32 = 0u;
  var subOptMask : u32 = 0u;

  if (safeGran >= 4096u) {
    let granStart = (pageStart / safeGran) * safeGran;
    let granEnd = granStart + safeGran;
    for (var i : u32 = 0u; i < audit.allocCount; i = i + 1u) {
      let a = allocs[i];
      let aEnd = a.offset + a.size;
      if (a.offset < pageEnd && aEnd > pageStart) {
        if (a.kind == 0u) {
          linearHits4k = linearHits4k + 1u;
        } else {
          optimalHits4k = optimalHits4k + 1u;
        }
      }
      if (a.offset < granEnd && aEnd > granStart) {
        if (a.kind == 0u) {
          subLinMask = 1u;
        } else {
          subOptMask = 1u;
        }
      }
    }
  } else {
    let subPages = min(16u, 4096u / safeGran);
    for (var i : u32 = 0u; i < audit.allocCount; i = i + 1u) {
      let a = allocs[i];
      let aEnd = a.offset + a.size;
      if (a.offset < pageEnd && aEnd > pageStart) {
        if (a.kind == 0u) {
          linearHits4k = linearHits4k + 1u;
        } else {
          optimalHits4k = optimalHits4k + 1u;
        }
        for (var s : u32 = 0u; s < subPages; s = s + 1u) {
          let sStart = pageStart + s * safeGran;
          let sEnd = sStart + safeGran;
          if (a.offset < sEnd && aEnd > sStart) {
            let bit = 1u << s;
            if (a.kind == 0u) {
              subLinMask = subLinMask | bit;
            } else {
              subOptMask = subOptMask | bit;
            }
          }
        }
      }
    }
  }

  var stateCode : u32 = 0u;
  let totalHits = linearHits4k + optimalHits4k;
  if ((subLinMask & subOptMask) > 0u && totalHits > 0u) {
    stateCode = 4u;
  } else if (totalHits > 1u) {
    stateCode = 3u;
  } else if (linearHits4k == 1u) {
    stateCode = 1u;
  } else if (optimalHits4k == 1u) {
    stateCode = 2u;
  }
  pageStateOut[pageIdx] = stateCode;

  if (pageIdx < audit.allocCount && pageIdx + 1u < audit.allocCount) {
    let left = allocs[pageIdx];
    let right = allocs[pageIdx + 1u];
    overlapFlags[pageIdx] = select(0u, 1u, left.offset + left.size > right.offset);
  }
}
`;

export const TRACE_INSPECTOR_WGSL = `struct CoupledNode {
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
    var node = nodes[idx];
    let invM = 1.0 / max(node.mass, 0.05);
    let ratio = cfg.dt * cfg.dt * (2.0 * node.sumSpring * invM);
    let scale = select(1.0, min(1.0, cfg.repairedTarget / max(ratio, 1e-6)), cfg.showRepaired == 1u);
    if (node.pinned == 0u) {
      let accel = -node.pos * (node.sumSpring * scale * invM);
      node.vel = (node.vel + accel * cfg.dt) * 0.998;
      node.pos = node.pos + node.vel * cfg.dt;
      nodes[idx] = node;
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
