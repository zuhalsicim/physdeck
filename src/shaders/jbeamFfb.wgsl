// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct NodeState {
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
