// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct LbmParams {
  width: u32,
  height: u32,
  omega: f32,
  inflow_u: f32,
};

@group(0) @binding(0) var<uniform> params: LbmParams;
@group(0) @binding(1) var<storage, read> f_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(3) var<storage, read> solid_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> macro_field: array<vec4<f32>>;

const CX = array<i32, 9>(0, 1, 0, -1, 0, 1, -1, -1, 1);
const CY = array<i32, 9>(0, 0, 1, 0, -1, 1, 1, -1, -1);
const W = array<f32, 9>(
  0.44444445, 0.11111111, 0.11111111, 0.11111111, 0.11111111,
  0.02777778, 0.02777778, 0.02777778, 0.02777778
);
const OPP = array<u32, 9>(0u, 3u, 4u, 1u, 2u, 7u, 8u, 5u, 6u);

fn idx(x: u32, y: u32) -> u32 {
  return y * params.width + x;
}

fn feq(q: u32, rho: f32, ux: f32, uy: f32) -> f32 {
  let cu = f32(CX[q]) * ux + f32(CY[q]) * uy;
  let usq = 1.5 * (ux * ux + uy * uy);
  return W[q] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - usq);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let c = idx(gid.x, gid.y);
  if (solid_mask[c] == 1u) {
    macro_field[c] = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    return;
  }

  var pop: array<f32, 9>;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    let sx = i32(gid.x) - CX[q];
    let sy = clamp(i32(gid.y) - CY[q], 0, i32(params.height) - 1);
    if (sx < 0) {
      pop[q] = feq(q, 1.0, params.inflow_u, 0.0);
    } else if (sx >= i32(params.width)) {
      let nc = idx(max(params.width, 2u) - 2u, gid.y);
      var n_rho: f32 = 0.0;
      var n_mx: f32 = 0.0;
      var n_my: f32 = 0.0;
      for (var nq: u32 = 0u; nq < 9u; nq = nq + 1u) {
        let fv = f_in[nc * 9u + nq];
        n_rho = n_rho + fv;
        n_mx = n_mx + f32(CX[nq]) * fv;
        n_my = n_my + f32(CY[nq]) * fv;
      }
      let inv_n_rho = 1.0 / max(n_rho, 0.25);
      pop[q] = feq(
        q,
        1.0,
        clamp(n_mx * inv_n_rho, 0.0, 0.25),
        clamp(n_my * inv_n_rho, -0.15, 0.15)
      );
    } else {
      let sc = idx(u32(sx), u32(sy));
      if (solid_mask[sc] == 1u) {
        pop[q] = f_in[c * 9u + OPP[q]];
      } else {
        pop[q] = f_in[sc * 9u + q];
      }
    }
  }

  var rho: f32 = 0.0;
  var mx: f32 = 0.0;
  var my: f32 = 0.0;
  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    rho = rho + pop[q];
    mx = mx + f32(CX[q]) * pop[q];
    my = my + f32(CY[q]) * pop[q];
  }
  let safe_rho = max(rho, 0.25);
  let ux = clamp(mx / safe_rho, -0.3, 0.3);
  let uy = clamp(my / safe_rho, -0.3, 0.3);

  for (var q: u32 = 0u; q < 9u; q = q + 1u) {
    let eq = feq(q, safe_rho, ux, uy);
    f_out[c * 9u + q] = pop[q] - params.omega * (pop[q] - eq);
  }
  macro_field[c] = vec4<f32>(safe_rho, ux, uy, 0.0);
}
