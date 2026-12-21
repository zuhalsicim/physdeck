// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

struct GpuAlloc {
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
