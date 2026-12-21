// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { JBEAM_GERSHGORIN_LIMIT, parseTraceInput } from "../src/index.ts";

const SAMPLE_MULTI_SPOKE_JBEAM = `
{
  // 2000 Hz explicit Verlet front wheel-hub assembly (dt = 0.5 ms)
  gt3_hub_front: {
    nodes: [
      ["id", "posX", "posY", "posZ"]
      {nodeWeight: 1.1}
      ["hub_fl", 0.0, 0.0, 0.31]
      {nodeWeight: 11.5}
      ["rim_0", 0.32, 0.00, 0.31]
      ["rim_1", -0.32, 0.00, 0.31]
      ["rim_2", 0.00, 0.32, 0.31]
      ["rim_3", 0.00, -0.32, 0.31]
      ["rim_4", 0.23, 0.23, 0.31]
      ["rim_5", -0.23, -0.23, 0.31]
    ]
    beams: [
      ["id1:", "id2:"]
      {beamSpring: 920000, beamDamp: 70, beamDeform: FLT_MAX}
      ["hub_fl", "rim_0"]
      ["hub_fl", "rim_1"]
      ["hub_fl", "rim_2"]
      ["hub_fl", "rim_3"]
      ["hub_fl", "rim_4"]
      ["hub_fl", "rim_5"]
    ]
  }
}
`;

const parsed = parseTraceInput(SAMPLE_MULTI_SPOKE_JBEAM);
if (!parsed.ok || parsed.detectedKind !== "jbeam-vehicle" || parsed.jbeamOverlay === undefined) {
  throw new Error("Expected JBeam vehicle stability audit overlay.");
}

const overlay = parsed.jbeamOverlay;
console.log(`Audited JBeam part (${overlay.nodes.length} nodes, ${overlay.beams.length} beams)`);
console.log(
  `Max coupled Gershgorin r_i = ${overlay.maxGershgorinRatio.toFixed(3)} (limit ${JBEAM_GERSHGORIN_LIMIT.toFixed(2)}), max pairwise = ${overlay.maxPairwiseRatio.toFixed(3)}`,
);
console.log(
  `Unstable nodes: ${overlay.unstableNodeCount} | Repaired max r_i = ${overlay.repairedMaxRatio.toFixed(3)}`,
);

for (const node of overlay.nodes) {
  if (node.gershgorinRatio > JBEAM_GERSHGORIN_LIMIT) {
    console.log(
      `  [BREACH] node=${node.id} mass=${node.massKg.toFixed(2)} kg r_i=${node.gershgorinRatio.toFixed(3)} -> repaired=${node.repairedRatio.toFixed(3)}`,
    );
  }
}

const firstBeam = overlay.beams[0];
if (firstBeam !== undefined) {
  console.log(
    `  [REPAIR] spoke beamSpring ${firstBeam.beamSpring.toFixed(0)} N/m -> ${firstBeam.repairedSpring.toFixed(0)} N/m`,
  );
}

if (
  overlay.unstableNodeCount !== 1 ||
  overlay.maxGershgorinRatio <= JBEAM_GERSHGORIN_LIMIT ||
  overlay.repairedMaxRatio >= JBEAM_GERSHGORIN_LIMIT
) {
  throw new Error("JBeam headless stability invariants did not hold.");
}
