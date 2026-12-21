// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import {
  allocateVramBlock,
  auditVramArena,
  createVramSuballocState,
  parseTraceInput,
} from "../src/index.ts";

const VULKAN_SUBALLOC_TRACE = JSON.stringify({
  capacity: 32768,
  granularity: 4096,
  ops: [
    { op: "alloc", id: "ubo_camera", kind: "linear", size: 1024, align: 256 },
    { op: "alloc", id: "albedo_mip0", kind: "optimal", size: 2048, align: 256 },
    { op: "alloc", id: "staging_lut", kind: "linear", size: 512, align: 256 },
    { op: "free", id: "ubo_camera" },
    { op: "alloc", id: "normal_mip0", kind: "optimal", size: 1024, align: 256 },
  ],
});

const parsed = parseTraceInput(VULKAN_SUBALLOC_TRACE);
if (
  !parsed.ok ||
  parsed.detectedKind !== "gpu-suballocator" ||
  parsed.suballocOverlay === undefined
) {
  throw new Error("Expected GPU sub-allocator trace overlay.");
}

const sub = parsed.suballocOverlay;
console.log(
  `Vulkan bufferImageGranularity = ${sub.granularity} B | arena = ${sub.capacity} B`,
);
console.log(
  `Candidate 4 KB page collisions: ${sub.peakCandidateCollisions} | Repaired guard collisions: ${sub.peakRepairedCollisions}`,
);

const finalStep = sub.steps[sub.steps.length - 1];
for (const block of finalStep?.liveBlocks ?? []) {
  console.log(
    `  block=${block.id} (${block.kind}, ${block.size} B): naiveOffset=${block.candidateOffset} B vs guardedOffset=${block.repairedOffset} B`,
  );
}

// Headless arena solver cross-check with granularityGuard enabled
const arenaParams = {
  granularityGuard: true,
  pageGranularityBytes: "4096",
  allocSizeKb: 16,
  autoChurn: false,
};
const arena = createVramSuballocState(2026, arenaParams);
allocateVramBlock(arena, "linear", 1024, true, 4096);
allocateVramBlock(arena, "optimal", 2048, true, 4096);
const audit = auditVramArena(arena, arenaParams);

if (
  sub.peakCandidateCollisions < 1 ||
  sub.peakRepairedCollisions !== 0 ||
  audit.granularityHazardPages !== 0 ||
  audit.overlapCount !== 0
) {
  throw new Error("Vulkan bufferImageGranularity verification failed.");
}
