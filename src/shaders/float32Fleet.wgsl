// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct StencilParams {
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
