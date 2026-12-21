// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { ALL_DECK_IDS } from "../../src/types.ts";
import {
  ALL_WGSL_SHADERS,
  SHADER_REGISTRY,
  getDeckShader,
  probeWebGpuAndCompileShaders,
} from "../../src/shaders/index.ts";

describe("src/shaders WGSL registry and WebGPU compilation validator", () => {
  it("keeps all 7 .wgsl files on disk synchronized with SHADER_REGISTRY after stripping SPDX headers", () => {
    expect(ALL_WGSL_SHADERS.length).toBe(7);

    for (const deckId of ALL_DECK_IDS) {
      const desc = SHADER_REGISTRY[deckId];
      expect(desc.deckId).toBe(deckId);
      expect(getDeckShader(deckId)).toBe(desc.source);
      expect(desc.source).toContain("@compute");
      expect(desc.source.includes("\u2014")).toBe(false);
      expect(desc.source.includes("!")).toBe(false);

      for (const entryPoint of desc.entryPoints) {
        expect(desc.source).toContain(`fn ${entryPoint}(`);
      }

      const diskPath = path.resolve(import.meta.dirname, "../../src/shaders", desc.wgslFile);
      expect(fs.existsSync(diskPath)).toBe(true);
      const diskWgsl = fs
        .readFileSync(diskPath, "utf8")
        .replace(/^\/\/ Copyright 2026 Zuhal Karadavut\n\/\/ SPDX-License-Identifier: Apache-2\.0\n+/u, "")
        .trim();
      expect(diskWgsl).toBe(desc.source.trim());
    }
  });

  it("awaits getCompilationInfo() in probeWebGpuAndCompileShaders, destroys test device, and fails closed on WGSL errors", async () => {
    const originalGpu = Object.getOwnPropertyDescriptor(navigator, "gpu");
    try {
      Reflect.deleteProperty(navigator, "gpu");
      const noGpuReport = await probeWebGpuAndCompileShaders();
      expect(noGpuReport.webgpuAvailable).toBe(false);
      expect(noGpuReport.wgslValidatedDecks).toBe(0);

      const destroyFailDevice = vi.fn();
      Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: {
          requestAdapter: vi.fn(() =>
            Promise.resolve({
              info: { vendor: "mockgpu", architecture: "sim" },
              requestDevice: vi.fn(() =>
                Promise.resolve({
                  pushErrorScope: vi.fn(),
                  popErrorScope: vi.fn(() => Promise.resolve(null)),
                  destroy: destroyFailDevice,
                  createShaderModule: vi.fn(() => ({
                    getCompilationInfo: vi.fn(() =>
                      Promise.resolve({
                        messages: [{ type: "error", message: "synthetic WGSL syntax error" }],
                      }),
                    ),
                  })),
                }),
              ),
            }),
          ),
        },
      });

      const failedReport = await probeWebGpuAndCompileShaders(["@compute fn broken("]);
      expect(failedReport.webgpuAvailable).toBe(false);
      expect(failedReport.wgslValidatedDecks).toBe(0);
      expect(destroyFailDevice).toHaveBeenCalledTimes(1);

      const destroyOkDevice = vi.fn();
      Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: {
          requestAdapter: vi.fn(() =>
            Promise.resolve({
              info: { vendor: "mockgpu", architecture: "rdna3" },
              requestDevice: vi.fn(() =>
                Promise.resolve({
                  pushErrorScope: vi.fn(),
                  popErrorScope: vi.fn(() => Promise.resolve(null)),
                  destroy: destroyOkDevice,
                  createShaderModule: vi.fn(() => ({
                    getCompilationInfo: vi.fn(() =>
                      Promise.resolve({
                        messages: [{ type: "info", message: "compiled cleanly" }],
                      }),
                    ),
                  })),
                }),
              ),
            }),
          ),
        },
      });

      const okReport = await probeWebGpuAndCompileShaders(ALL_WGSL_SHADERS);
      expect(okReport.webgpuAvailable).toBe(true);
      expect(okReport.wgslValidatedDecks).toBe(7);
      expect(okReport.adapterLabel).toBe("MOCKGPU (rdna3)");
      expect(destroyOkDevice).toHaveBeenCalledTimes(1);
    } finally {
      if (originalGpu) {
        Object.defineProperty(navigator, "gpu", originalGpu);
      } else {
        Reflect.deleteProperty(navigator, "gpu");
      }
    }
  });
});
