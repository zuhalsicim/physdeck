export interface GpuCapabilityReport {
  readonly webgpuAvailable: boolean;
  readonly adapterLabel: string;
  readonly wgslValidatedDecks: number;
  readonly modeLabel: string;
}

/**
 * Probes WebGPU adapter availability and compiles each deck's WGSL compute shader
 * when an adapter is present, falling back cleanly to deterministic CPU + Canvas2D
 * on browsers or headless environments without WebGPU.
 */
export async function probeWebGpuAndCompileShaders(
  wgslShaders: readonly string[],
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
    let compiled = 0;
    for (const code of wgslShaders) {
      if (code.trim().length > 0) {
        device.createShaderModule({ code });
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
      modeLabel: `WebGPU Active (${compiled} WGSL kernels ready)`,
    };
  } catch {
    return {
      webgpuAvailable: false,
      adapterLabel: "CPU + Canvas2D Fallback",
      wgslValidatedDecks: 0,
      modeLabel: "CPU Fallback (60 FPS)",
    };
  }
}
