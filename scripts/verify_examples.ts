// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import {
  PHYSDECK_TRACE_VIEWER_TAG,
  PhysDeckTraceViewerElement,
  getBuiltinTrace,
  parseTraceInput,
  type BuiltinTraceKey,
} from "../src/index.ts";

const ROOT_DIR = path.resolve(import.meta.dirname, "..");

function runTsExample(relPath: string, expectedSubstrings: readonly string[]): void {
  const absPath = path.join(ROOT_DIR, relPath);
  const stdout = execFileSync(process.execPath, [absPath], {
    cwd: ROOT_DIR,
    encoding: "utf8",
  });
  for (const needle of expectedSubstrings) {
    if (!stdout.includes(needle)) {
      throw new Error(`${relPath} output missing expected marker "${needle}".\nGot:\n${stdout}`);
    }
  }
  console.log(`[OK] ${relPath}`);
}

function verifyHtmlEmbedExampleHeadless(): void {
  const htmlPath = path.join(ROOT_DIR, "examples/03_embed_trace_viewer.html");
  const html = fs.readFileSync(htmlPath, "utf8");

  if (!html.includes(`<${PHYSDECK_TRACE_VIEWER_TAG}`) || !html.includes("registerPhysDeckTraceViewer")) {
    throw new Error("03_embed_trace_viewer.html missing <physdeck-trace-viewer> registration");
  }
  if (typeof PhysDeckTraceViewerElement !== "function") {
    throw new Error("PhysDeckTraceViewerElement class failed headless Node import");
  }

  const presetMatch = /preset="([a-z-]+)"/u.exec(html);
  const presetKey = (presetMatch?.[1] ?? "") as BuiltinTraceKey;
  const presetParsed = getBuiltinTrace(presetKey);
  if (presetParsed === null) {
    throw new Error(`Invalid preset="${presetKey}" in 03_embed_trace_viewer.html`);
  }

  const scriptMatch = /<script type="application\/json">([\s\S]*?)<\/script>/u.exec(html);
  const inlineJson = scriptMatch?.[1]?.trim() ?? "";
  const inlineParsed = parseTraceInput(inlineJson);
  if (!inlineParsed.ok || inlineParsed.trace.gateName !== "physics.thermal_conservation") {
    throw new Error("Invalid inline physdeck.trace.v1 JSON in 03_embed_trace_viewer.html");
  }

  console.log("[OK] examples/03_embed_trace_viewer.html");
}

runTsExample("examples/01_audit_jbeam_headless.ts", [
  "Audited JBeam part",
  "[BREACH] node=hub_fl",
  "[REPAIR] spoke beamSpring",
]);

runTsExample("examples/02_verify_vram_granularity.ts", [
  "Vulkan bufferImageGranularity = 4096 B",
  "Repaired guard collisions: 0",
]);

verifyHtmlEmbedExampleHeadless();
