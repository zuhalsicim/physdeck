// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct CoupledNode {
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
