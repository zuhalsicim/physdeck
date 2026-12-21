// Copyright 2026 Zuhal Karadavut
// SPDX-License-Identifier: Apache-2.0

import type { DeckId } from "../types.ts";
import {
  AUTOMATA_GAS_WGSL,
  FLOAT32_FLEET_WGSL,
  WAVE_TOMOGRAPHY_WGSL,
  WIND_TUNNEL_WGSL,
} from "./continuumKernels.ts";
import {
  JBEAM_FFB_WGSL,
  TRACE_INSPECTOR_WGSL,
  VRAM_SUBALLOC_WGSL,
} from "./systemsKernels.ts";

export {
  AUTOMATA_GAS_WGSL,
  FLOAT32_FLEET_WGSL,
  JBEAM_FFB_WGSL,
  TRACE_INSPECTOR_WGSL,
  VRAM_SUBALLOC_WGSL,
  WAVE_TOMOGRAPHY_WGSL,
  WIND_TUNNEL_WGSL,
};

export interface ShaderDescriptor {
  readonly deckId: DeckId;
  readonly wgslFile: string;
  readonly entryPoints: readonly string[];
  readonly source: string;
}

export const SHADER_REGISTRY: Readonly<Record<DeckId, ShaderDescriptor>> = {
  "wind-tunnel": {
    deckId: "wind-tunnel",
    wgslFile: "windTunnel.wgsl",
    entryPoints: ["main"],
    source: WIND_TUNNEL_WGSL,
  },
  "automata-gas": {
    deckId: "automata-gas",
    wgslFile: "automataGas.wgsl",
    entryPoints: ["step_hpp_gas", "step_rule30_words"],
    source: AUTOMATA_GAS_WGSL,
  },
  "jbeam-ffb": {
    deckId: "jbeam-ffb",
    wgslFile: "jbeamFfb.wgsl",
    entryPoints: ["step_jbeam_2000hz"],
    source: JBEAM_FFB_WGSL,
  },
  "vram-suballoc": {
    deckId: "vram-suballoc",
    wgslFile: "vramSuballoc.wgsl",
    entryPoints: ["audit_vram_pages"],
    source: VRAM_SUBALLOC_WGSL,
  },
  "wave-tomography": {
    deckId: "wave-tomography",
    wgslFile: "waveTomography.wgsl",
    entryPoints: ["radon_sirt_backproject", "build_aperture_wavefront"],
    source: WAVE_TOMOGRAPHY_WGSL,
  },
  "float32-fleet": {
    deckId: "float32-fleet",
    wgslFile: "float32Fleet.wgsl",
    entryPoints: ["step_mixed_precision_stencil"],
    source: FLOAT32_FLEET_WGSL,
  },
  "trace-inspector": {
    deckId: "trace-inspector",
    wgslFile: "traceInspector.wgsl",
    entryPoints: ["audit_coupled_trace"],
    source: TRACE_INSPECTOR_WGSL,
  },
};

export const ALL_WGSL_SHADERS: readonly string[] = [
  WIND_TUNNEL_WGSL,
  AUTOMATA_GAS_WGSL,
  JBEAM_FFB_WGSL,
  VRAM_SUBALLOC_WGSL,
  WAVE_TOMOGRAPHY_WGSL,
  FLOAT32_FLEET_WGSL,
  TRACE_INSPECTOR_WGSL,
];

export function getDeckShader(deckId: DeckId): string {
  return SHADER_REGISTRY[deckId].source;
}

export interface GpuCapabilityReport {
  readonly webgpuAvailable: boolean;
  readonly adapterLabel: string;
  readonly wgslValidatedDecks: number;
  readonly modeLabel: string;
}

/**
 * Probes WebGPU adapter availability and compiles each WGSL compute shader
 * when an adapter is present, falling back cleanly to deterministic CPU + Canvas2D
 * on browsers or headless environments without WebGPU.
 *
 * Compilation only validates the kernels: no compute pipeline is created and nothing
 * is dispatched. Every simulation step runs on the CPU solvers in `src/solvers`.
 */
export async function probeWebGpuAndCompileShaders(
  wgslShaders: readonly string[] = ALL_WGSL_SHADERS,
): Promise<GpuCapabilityReport> {
  if (typeof navigator === "undefined" || !("gpu" in navigator)) {
    return {
      webgpuAvailable: false,
      adapterLabel: "Deterministic CPU + Canvas2D Fallback",
      wgslValidatedDecks: 0,
      modeLabel: "CPU Fallback (60 FPS)",
    };
  }

  try {
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (adapter === null) {
      return {
        webgpuAvailable: false,
        adapterLabel: "No WebGPU Adapter (CPU Fallback)",
        wgslValidatedDecks: 0,
        modeLabel: "CPU Fallback (60 FPS)",
      };
    }

    const device = await adapter.requestDevice();
    try {
      let compiled = 0;
      for (const code of wgslShaders) {
        if (code.trim().length > 0) {
          device.pushErrorScope("validation");
          const shaderModule = device.createShaderModule({ code });
          const compilationInfo = await shaderModule.getCompilationInfo();
          const validationError = await device.popErrorScope();
          const hasCompileError = compilationInfo.messages.some((msg) => msg.type === "error");
          if (hasCompileError || validationError !== null) {
            return {
              webgpuAvailable: false,
              adapterLabel: "WGSL Compilation Error (CPU Fallback)",
              wgslValidatedDecks: 0,
              modeLabel: "CPU Fallback (60 FPS)",
            };
          }
          compiled += 1;
        }
      }

      const info = adapter.info;
      const vendor = info.vendor ? info.vendor.toUpperCase() : "WebGPU";
      const arch = info.architecture ? ` (${info.architecture})` : "";

      return {
        webgpuAvailable: true,
        adapterLabel: `${vendor}${arch}`,
        wgslValidatedDecks: compiled,
        modeLabel: `${compiled} WGSL kernels compile · simulation runs on CPU`,
      };
    } finally {
      device.destroy();
    }
  } catch {
    return {
      webgpuAvailable: false,
      adapterLabel: "CPU + Canvas2D Fallback",
      wgslValidatedDecks: 0,
      modeLabel: "CPU Fallback (60 FPS)",
    };
  }
}
