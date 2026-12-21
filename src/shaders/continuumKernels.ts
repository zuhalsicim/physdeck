// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

export const WIND_TUNNEL_WGSL = `struct LbmParams {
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
`;

export const AUTOMATA_GAS_WGSL = `struct DiscreteParams {
  hpp_width: u32,
  hpp_height: u32,
  reverse_mode: u32,
  rule30_words: u32,
};

@group(0) @binding(0) var<uniform> params: DiscreteParams;
@group(0) @binding(1) var<storage, read> hpp_in: array<u32>;
@group(0) @binding(2) var<storage, read_write> hpp_out: array<u32>;
@group(0) @binding(3) var<storage, read> r30_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> r30_out: array<u32>;

fn hpp_collide(mask: u32) -> u32 {
  if (mask == 5u) {
    return 10u;
  }
  if (mask == 10u) {
    return 5u;
  }
  return mask;
}

fn hpp_reverse_vel(mask: u32) -> u32 {
  return (((mask & 3u) << 2u) | ((mask & 12u) >> 2u)) & 15u;
}

fn hpp_cell(x: u32, y: u32) -> u32 {
  return y * params.hpp_width + x;
}

@compute @workgroup_size(8, 8, 1)
fn step_hpp_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.hpp_width || gid.y >= params.hpp_height) {
    return;
  }
  let w = params.hpp_width;
  let h = params.hpp_height;
  let x = gid.x;
  let y = gid.y;

  let yn = select(y - 1u, h - 1u, y == 0u);
  let ys = select(y + 1u, 0u, y + 1u == h);
  let xw = select(x - 1u, w - 1u, x == 0u);
  let xe = select(x + 1u, 0u, x + 1u == w);

  if (params.reverse_mode == 0u) {
    let from_s = hpp_collide(hpp_in[hpp_cell(x, ys)]) & 1u;
    let from_w = hpp_collide(hpp_in[hpp_cell(xw, y)]) & 2u;
    let from_n = hpp_collide(hpp_in[hpp_cell(x, yn)]) & 4u;
    let from_e = hpp_collide(hpp_in[hpp_cell(xe, y)]) & 8u;
    hpp_out[hpp_cell(x, y)] = from_s | from_w | from_n | from_e;
  } else {
    let inv_n = hpp_in[hpp_cell(x, yn)] & 1u;
    let inv_e = hpp_in[hpp_cell(xe, y)] & 2u;
    let inv_s = hpp_in[hpp_cell(x, ys)] & 4u;
    let inv_w = hpp_in[hpp_cell(xw, y)] & 8u;
    hpp_out[hpp_cell(x, y)] = hpp_collide(inv_n | inv_e | inv_s | inv_w);
  }
}

@compute @workgroup_size(64, 1, 1)
fn step_rule30_words(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.rule30_words;
  if (gid.x >= n) {
    return;
  }
  let idx = gid.x;
  let prev_idx = select(idx - 1u, n - 1u, idx == 0u);
  let next_idx = select(idx + 1u, 0u, idx + 1u == n);

  let center = r30_in[idx];
  let prev = r30_in[prev_idx];
  let next = r30_in[next_idx];

  let left_bits = (center << 1u) | (prev >> 31u);
  let right_bits = (center >> 1u) | (next << 31u);
  r30_out[idx] = left_bits ^ (center | right_bits);
}
`;

export const WAVE_TOMOGRAPHY_WGSL = `struct TomoOpticsParams {
  grid_size: u32,
  num_angles: u32,
  num_detectors: u32,
  reg_lambda: f32,
  step_alpha: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
};

@group(0) @binding(0) var<uniform> params: TomoOpticsParams;
@group(0) @binding(1) var<storage, read> sinogram_residual: array<f32>;
@group(0) @binding(2) var<storage, read> recon_curr: array<f32>;
@group(0) @binding(3) var<storage, read_write> recon_next: array<f32>;
@group(0) @binding(4) var<storage, read> pupil_amp_phase: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> aperture_field: array<vec2<f32>>;

@compute @workgroup_size(8, 8, 1)
fn radon_sirt_backproject(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.grid_size;
  if (gid.x >= n || gid.y >= n) {
    return;
  }
  let idx = gid.y * n + gid.x;
  let xf = (2.0 * (f32(gid.x) + 0.5)) / f32(n) - 1.0;
  let yf = 1.0 - (2.0 * (f32(gid.y) + 0.5)) / f32(n);

  var backproj: f32 = 0.0;
  let safe_dets = max(params.num_detectors, 2u);
  let safe_angles = max(params.num_angles, 1u);
  let det_max = f32(safe_dets - 1u);
  for (var a: u32 = 0u; a < safe_angles; a = a + 1u) {
    let theta = (f32(a) * 3.14159265) / f32(safe_angles);
    let s = xf * cos(theta) + yf * sin(theta);
    let df = ((s + 0.94) / 1.88) * det_max;
    if (df >= 0.0 && df < det_max) {
      let d0 = u32(floor(df));
      let frac = df - f32(d0);
      let base = a * safe_dets + d0;
      let r0 = sinogram_residual[base];
      let r1 = sinogram_residual[base + 1u];
      backproj = backproj + ((1.0 - frac) * r0 + frac * r1) * (2.7 / f32(n * 2u));
    }
  }

  let xl = select(gid.x, gid.x - 1u, gid.x > 0u);
  let xr = select(gid.x, gid.x + 1u, gid.x + 1u < n);
  let yu = select(gid.y, gid.y - 1u, gid.y > 0u);
  let yd = select(gid.y, gid.y + 1u, gid.y + 1u < n);
  let center = recon_curr[idx];
  let neg_lap = 4.0 * center
    - recon_curr[yu * n + gid.x]
    - recon_curr[yd * n + gid.x]
    - recon_curr[gid.y * n + xl]
    - recon_curr[gid.y * n + xr];

  let grad = backproj + params.reg_lambda * neg_lap;
  recon_next[idx] = clamp(center - params.step_alpha * grad, -0.55, 1.55);
}

@compute @workgroup_size(8, 8, 1)
fn build_aperture_wavefront(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = 64u;
  if (gid.x >= m || gid.y >= m) {
    return;
  }
  let idx = gid.y * m + gid.x;
  let ap = pupil_amp_phase[idx];
  aperture_field[idx] = vec2<f32>(ap.x * cos(ap.y), ap.x * sin(ap.y));
}
`;

export const FLOAT32_FLEET_WGSL = `struct StencilParams {
  cols: u32,
  rows: u32,
  base_temp_k: f32,
  alpha: f32,
  forcing_amp: f32,
  step_idx: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> cfg: StencilParams;
@group(0) @binding(1) var<storage, read> raw_temp_curr: array<f32>;
@group(0) @binding(2) var<storage, read_write> raw_temp_next: array<f32>;
@group(0) @binding(3) var<storage, read> shifted_anom_curr: array<f32>;
@group(0) @binding(4) var<storage, read_write> shifted_anom_next: array<f32>;
@group(0) @binding(5) var<storage, read_write> stagnant_flag: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn step_mixed_precision_stencil(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cfg.cols || gid.y >= cfg.rows) {
    return;
  }
  let c = gid.x;
  let r = gid.y;
  let cw = select(c - 1u, cfg.cols - 1u, c == 0u);
  let ce = select(c + 1u, 0u, c + 1u == cfg.cols);
  let rn = select(r - 1u, cfg.rows - 1u, r == 0u);
  let rs = select(r + 1u, 0u, r + 1u == cfg.rows);

  let idx = r * cfg.cols + c;
  let idx_n = rn * cfg.cols + c;
  let idx_s = rs * cfg.cols + c;
  let idx_w = r * cfg.cols + cw;
  let idx_e = r * cfg.cols + ce;

  let nx = (f32(c) + 0.5) / f32(cfg.cols);
  let ny = (f32(r) + 0.5) / f32(cfg.rows);
  let plume = exp(-((nx - 0.35) * (nx - 0.35)) / 0.03 - ((ny - 0.45) * (ny - 0.45)) / 0.05);
  let forcing = cfg.forcing_amp * (0.3 + 0.7 * plume);

  let t_c = raw_temp_curr[idx];
  let lap_raw = (raw_temp_curr[idx_n] - t_c) + (raw_temp_curr[idx_s] - t_c)
              + (raw_temp_curr[idx_w] - t_c) + (raw_temp_curr[idx_e] - t_c);
  let t_next = t_c + (cfg.alpha * lap_raw + forcing);
  raw_temp_next[idx] = t_next;
  stagnant_flag[idx] = select(0u, 1u, t_next == t_c);

  let dt_c = shifted_anom_curr[idx];
  let lap_sh = (shifted_anom_curr[idx_n] - dt_c) + (shifted_anom_curr[idx_s] - dt_c)
             + (shifted_anom_curr[idx_w] - dt_c) + (shifted_anom_curr[idx_e] - dt_c);
  shifted_anom_next[idx] = dt_c + (cfg.alpha * lap_sh + forcing);
}
`;
