// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct TomoOpticsParams {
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
