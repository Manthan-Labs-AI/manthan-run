/**
 * Sidecar (Qwen) GPU placement - runtime-aware, not shared-.env ngl.
 * Mac llama.cpp leader → GPU. Single-GPU vLLM/SGLang → CPU (VRAM).
 */
import { existsSync } from "node:fs";
import { isGpuServerRuntime } from "./capabilities";
import { parseListDevicesMetalMib } from "../../../shared/mac-hardware";
import { recordMetalBudget } from "./mac-hardware";

export type SidecarPlacement = {
  /** Layers to offload (`-ngl`). */
  ngl: string;
  /** Optional `--device` pin (e.g. MTL1, CUDA1). */
  device?: string;
  reason: string;
};

function parseListDevices(stdout: string): string[] {
  const names: string[] = [];
  for (const line of stdout.split("\n")) {
    // "  MTL0: Apple M2 Max (49152 MiB, …)" or "  CUDA0: …"
    const m = line.match(
      /^\s*((?:MTL|CUDA|Metal|ROCm|Vulkan)\d*)\s*:/i,
    );
    if (m?.[1]) names.push(m[1]);
  }
  return names;
}

/** Best-effort device probe (empty if bin missing / sandbox / fail). */
export function listLlamaDevices(llamaServerBin?: string): string[] {
  const bin =
    llamaServerBin?.trim() ||
    process.env.LLAMA_SERVER_BIN?.trim() ||
    "";
  if (!bin || !existsSync(bin)) return [];
  try {
    const r = Bun.spawnSync([bin, "--list-devices"], {
      stdout: "pipe",
      stderr: "pipe",
      env: process.env,
    });
    const out = `${r.stdout?.toString() || ""}\n${r.stderr?.toString() || ""}`;
    // Keep the MTL0 MiB figure (exact Metal working-set budget) for the Mac
    // recommendation engine. No extra spawn: this probe already ran.
    const metalMib = parseListDevicesMetalMib(out);
    if (metalMib != null) recordMetalBudget(metalMib, "list_devices");
    return parseListDevices(out);
  } catch {
    return [];
  }
}

export type SidecarPlacementOpts = {
  llamaServerBin?: string;
  /** Main coding worker runtime (llamacpp | vllm | sglang). */
  mainRuntimeKind?: string;
  gpuCount?: number;
};

/**
 * Resolve ngl + optional device for the sidecar process.
 * Placement follows machine runtime - not a one-size shared SIDECAR_N_GPU_LAYERS.
 */
export function resolveSidecarPlacement(
  opts?: SidecarPlacementOpts,
): SidecarPlacement {
  if (/^(1|true|yes|on)$/i.test(process.env.SIDECAR_FORCE_CPU || "")) {
    return { ngl: "0", reason: "force_cpu" };
  }

  const isVllm = isGpuServerRuntime(opts?.mainRuntimeKind);
  const gpuCount = Math.max(0, opts?.gpuCount ?? 0);

  // Single-GPU cloud: main model owns VRAM - sidecar on CPU unless opted in.
  if (
    isVllm &&
    gpuCount < 2 &&
    process.env.SIDECAR_ALLOW_SHARED_GPU !== "1"
  ) {
    return { ngl: "0", reason: "vllm_single_gpu_cpu" };
  }

  const explicitDev =
    process.env.SIDECAR_DEVICE?.trim() ||
    process.env.LLAMA_ARG_DEVICE?.trim() ||
    process.env.LLAMA_DEVICE?.trim();

  const explicitNgl = process.env.SIDECAR_N_GPU_LAYERS?.trim();
  // Ignore shared .env ngl=0 on Mac - that was only meant for GPU server vLLM above.
  const ngl =
    explicitNgl && explicitNgl.length > 0 && !(explicitNgl === "0" && !isVllm)
      ? explicitNgl
      : "99";

  if (explicitDev) {
    return { ngl, device: explicitDev, reason: "explicit_device" };
  }

  if (ngl === "0") {
    return { ngl: "0", reason: "explicit_cpu" };
  }

  const devices = listLlamaDevices(opts?.llamaServerBin);
  const metal = devices.filter((d) => /^MTL\d+$/i.test(d));
  const cuda = devices.filter((d) => /^CUDA\d+$/i.test(d));
  const vulkan = devices.filter((d) => /^Vulkan\d+$/i.test(d));

  if (metal.length >= 2) {
    return {
      ngl,
      device: metal[1],
      reason: "secondary_metal",
    };
  }
  if (cuda.length >= 2) {
    return {
      ngl,
      device: cuda[1],
      reason: "secondary_cuda",
    };
  }
  if (vulkan.length >= 2) {
    return {
      ngl,
      device: vulkan[1],
      reason: "secondary_vulkan",
    };
  }
  if (metal[0] || cuda[0] || vulkan[0]) {
    return {
      ngl,
      device: metal[0] || cuda[0] || vulkan[0],
      reason: "primary_gpu",
    };
  }

  // No probe result (common in CI) - still request full offload via -ngl.
  return { ngl, reason: "gpu_default" };
}

/** Env overlay for a spawned sidecar agent process. */
export function sidecarPlacementEnv(
  placement: SidecarPlacement,
): Record<string, string> {
  const env: Record<string, string> = {
    // Full runtime only honors LLAMA_NGL for `-ngl` (not LLAMA_N_GPU_LAYERS).
    LLAMA_NGL: placement.ngl,
    LLAMA_N_GPU_LAYERS: placement.ngl,
    LLAMA_ARG_N_GPU_LAYERS: placement.ngl,
    SIDECAR_N_GPU_LAYERS: placement.ngl,
  };
  if (placement.device) {
    env.LLAMA_DEVICE = placement.device;
    env.LLAMA_ARG_DEVICE = placement.device;
    env.SIDECAR_DEVICE = placement.device;
  }
  return env;
}

/**
 * Sidecar compress/aux work should not burn tokens on thinking.
 * Default off; set SIDECAR_REASONING=on to opt in.
 */
export function sidecarReasoningEnv(): Record<string, string> {
  const raw = (process.env.SIDECAR_REASONING ?? "off").trim().toLowerCase();
  const on = /^(1|true|yes|on)$/.test(raw);
  if (on) {
    return {
      SIDECAR_REASONING: "on",
      LLAMA_REASONING: process.env.LLAMA_REASONING?.trim() || "on",
    };
  }
  return {
    SIDECAR_REASONING: "off",
    LLAMA_REASONING: "off",
    LLAMA_REASONING_BUDGET: "0",
    LLAMA_REASONING_UNSET: "none",
  };
}
