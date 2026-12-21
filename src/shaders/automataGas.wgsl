// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct DiscreteParams {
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
