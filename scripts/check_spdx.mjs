// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import path from "node:path";

const ROOT_DIR = path.resolve(import.meta.dirname, "..");
const IGNORED_DIRS = new Set([".git", "node_modules", "dist", "coverage"]);

const SLASH_HEADER_EXTS = new Set([".ts", ".js", ".mjs", ".wgsl"]);
const CSS_HEADER_EXTS = new Set([".css"]);
const LF_CHECK_EXTS = new Set([
  ".ts",
  ".js",
  ".mjs",
  ".wgsl",
  ".css",
  ".html",
  ".json",
  ".md",
  ".yml",
  ".yaml",
  ".toml",
  ".cff",
]);

const EXPECTED_SLASH_L1 = "// Copyright 2026 Zuhal Karadavut";
const EXPECTED_SLASH_L2 = "// SPDX-License-Identifier: Apache-2.0";
const EXPECTED_CSS_L1 = "/* Copyright 2026 Zuhal Karadavut */";
const EXPECTED_CSS_L2 = "/* SPDX-License-Identifier: Apache-2.0 */";

const failures = [];
let checkedSpdxCount = 0;

function walk(dir) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    if (IGNORED_DIRS.has(entry.name)) {
      continue;
    }
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(fullPath);
      continue;
    }
    const ext = path.extname(entry.name);
    const relPath = path.relative(ROOT_DIR, fullPath).replaceAll("\\", "/");

    if (
      LF_CHECK_EXTS.has(ext) ||
      entry.name === "LICENSE" ||
      entry.name === "NOTICE"
    ) {
      const text = fs.readFileSync(fullPath, "utf8");
      if (text.includes("\r\n")) {
        failures.push(`${relPath}: contains CRLF (\\r\\n) line endings; expected LF (\\n)`);
      }

      if (SLASH_HEADER_EXTS.has(ext)) {
        checkedSpdxCount += 1;
        const [line1 = "", line2 = ""] = text.split("\n", 3);
        if (line1 !== EXPECTED_SLASH_L1 || line2 !== EXPECTED_SLASH_L2) {
          failures.push(
            `${relPath}: missing 2-line Apache-2.0 SPDX header (${EXPECTED_SLASH_L1} / ${EXPECTED_SLASH_L2})`,
          );
        }
      } else if (CSS_HEADER_EXTS.has(ext)) {
        checkedSpdxCount += 1;
        const [line1 = "", line2 = ""] = text.split("\n", 3);
        if (line1 !== EXPECTED_CSS_L1 || line2 !== EXPECTED_CSS_L2) {
          failures.push(
            `${relPath}: missing 2-line CSS Apache-2.0 SPDX header (${EXPECTED_CSS_L1} / ${EXPECTED_CSS_L2})`,
          );
        }
      }
    }
  }
}

walk(ROOT_DIR);

if (failures.length > 0) {
  console.error(`SPDX / LF check failed (${failures.length} issue(s)):`);
  for (const msg of failures) {
    console.error(`  - ${msg}`);
  }
  process.exit(1);
}

console.log(`SPDX Apache-2.0 headers and LF endings verified across ${checkedSpdxCount} source files.`);
