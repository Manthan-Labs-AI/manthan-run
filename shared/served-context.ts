/**
 * The context a GPU worker serves, in one place for the API and the agent
 * (30 Nov 2026).
 *
 * Before this, the deploy options (shared/context-capacity.ts, read when a GPU launch is
 * planned) and the worker's `--max-model-len` clamp (shared/worker-context.ts vramContextCeiling)
 * were two calculations. The worker cut any context above a VRAM rung (32,768 below 48 GiB,
 * 65,536 below 80 GiB) without a word, so an L40S launch of 65,536 offered by the capacity table
 * booted at 32,768 while the deployment, /v1/models and the coding config said 65,536.
 *
 * The rule now, on both sides:
 * - A recorded value for this model on this machine wins, up or down (model-limits).
 * - A launch context that the capacity table accepts for this model on this GPU
 *   (`ownMachineContextFits`, the same check a launch runs before it starts) is served as
 *   asked, even above the generic VRAM rung.
 * - Otherwise the generic VRAM rung applies, and the API refuses anything above it.
 * - A launch context the worker still cannot serve is refused loudly, never shrunk
 *   (`launchContextShortfall`).
 *
 * vLLM and SGLang only. The Mac llama.cpp path does not call this.
 */

import { bestContext, contextFits, MODEL_MEMORY, ownMachineContextFits, type GpuShape } from "./context-capacity";
import { GPU_SKUS, gpuSkuFromName, type GpuSkuId } from "./gpu-hardware";
import { ABS_MAX_WORKER_CONTEXT, isLongLaunchContext, MIN_WORKER_CONTEXT, vramContextCeiling, type WorkerContextResolution, type WorkerEnv } from "./worker-context";

export type ServedContextBasis = "recorded" | "capacity" | "vram";

export type ServedContextCeiling = { ceiling: number; basis: ServedContextBasis };

/**
 * The most context this model is served on this machine.
 *
 * `vramMaxGb`: best single GPU, measured GiB (the generic rung reads it).
 * `shape`: the identified GPU shape (per-GPU GB, count, SKU) the capacity table sizes; null or
 * no SKU keeps the rung.
 * `recorded`: a recorded context for this model on this machine (model-limits), or null.
 * `requested`: the launch context. Given, the ceiling rises to it when the capacity table accepts
 * it; absent, the ceiling is the largest ladder context the table accepts (what the worker would
 * honour if asked).
 */
export function servedContextCeiling(opts: {
  modelId: string;
  vramMaxGb: number;
  shape?: GpuShape | null;
  recorded?: number | null;
  requested?: number | null;
}): ServedContextCeiling {
  // A model's long launch context (worker-context.ts) is its own explicit choice: it is served only
  // when asked for exactly, on an identified GPU whose memory holds it. Without that the recorded row stays.
  if (isLongLaunchContext(opts.modelId, opts.requested) && opts.shape?.sku && opts.shape.vramGb > 0 && opts.shape.gpuCount > 0) {
    const long = Math.floor(opts.requested!);
    const model = String(opts.modelId).trim().toLowerCase().replace(/-sharded$/i, "");
    if (ownMachineContextFits(model, opts.shape, long).ok) return { ceiling: long, basis: "capacity" };
  }
  if (opts.recorded != null && opts.recorded >= MIN_WORKER_CONTEXT) {
    return { ceiling: Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(opts.recorded)), basis: "recorded" };
  }
  const rung = vramContextCeiling(opts.vramMaxGb);
  const id = String(opts.modelId || "").trim().toLowerCase().replace(/-sharded$/i, "");
  const shape = opts.shape;
  if (!MODEL_MEMORY[id] || !shape || !shape.sku || !(shape.vramGb > 0) || !(shape.gpuCount > 0)) {
    return { ceiling: rung, basis: "vram" };
  }
  let cap: number | null;
  if (opts.requested != null && opts.requested >= MIN_WORKER_CONTEXT) {
    const req = Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(opts.requested));
    cap = ownMachineContextFits(id, shape, req).ok ? req : null;
  } else {
    cap = bestContext(contextFits(id, shape)).max;
  }
  return cap != null && cap > rung ? { ceiling: cap, basis: "capacity" } : { ceiling: rung, basis: "vram" };
}

/**
 * The worker's GPU shape from nvidia-smi: the SKU from the GPU name (all GPUs the same model),
 * its nominal memory, and the tensor-parallel count. null when the GPU is not identified, is
 * partitioned (MIG / vGPU slice), or shows clearly less memory than the SKU has.
 */
export function workerGpuShape(opts: {
  gpus: Array<{ name: string; memoryTotalMiB: number }>;
  gpuPartitioned?: boolean;
  tensorParallel?: number | null;
}): GpuShape | null {
  if (!opts.gpus.length || opts.gpuPartitioned) return null;
  const skus = new Set(opts.gpus.map((g) => gpuSkuFromName(g.name)));
  if (skus.size !== 1) return null;
  const sku = [...skus][0] as GpuSkuId | null;
  if (!sku) return null;
  const nominal = GPU_SKUS[sku].memoryGb;
  const minGib = Math.min(...opts.gpus.map((g) => g.memoryTotalMiB / 1024));
  // A 48 GB L40S reports ~44.4-46 GiB, an 80 GB H100 ~79.6 GiB: 85% of nominal is a full card.
  if (!(minGib >= nominal * 0.85)) return null;
  const tp = Math.max(1, Math.floor(Number(opts.tensorParallel) || opts.gpus.length));
  return { vramGb: nominal, gpuCount: Math.min(tp, opts.gpus.length), sku };
}

/**
 * The context the launch asked for (the launcher writes MANTHAN_CONTEXT_LIMIT next to the engine
 * variable), or null. Only a launch value counts: a repo-wide SGLANG_MAX_MODEL_LEN or an
 * operator's own VLLM_MAX_MODEL_LEN is not a promise made to a client, and keeps the old
 * clamp-with-warning behaviour.
 */
export function launchContextFromEnv(env: WorkerEnv, runtime: "vllm" | "sglang"): number | null {
  const marker = Number(env.MANTHAN_CONTEXT_LIMIT?.trim());
  if (!Number.isFinite(marker) || marker < MIN_WORKER_CONTEXT) return null;
  const engine = Number(
    (runtime === "sglang" ? env.SGLANG_MAX_MODEL_LEN || env.SGLANG_CONTEXT_LENGTH : env.VLLM_MAX_MODEL_LEN)?.trim(),
  );
  return Number.isFinite(engine) && Math.floor(engine) === Math.floor(marker) ? Math.floor(marker) : null;
}

/**
 * When the worker would serve less than the launch context, the message to refuse with (and
 * report as an error boot event). null when there is no launch context or it is served in full.
 */
export function launchContextShortfall(
  modelId: string,
  ctxRes: Pick<WorkerContextResolution, "effective" | "clamp_reason">,
  env: WorkerEnv,
  runtime: "vllm" | "sglang",
): string | null {
  const launch = launchContextFromEnv(env, runtime);
  if (launch == null || ctxRes.effective >= launch) return null;
  return (
    `Refusing to start ${modelId}: the launch asked for ${launch.toLocaleString("en-US")} tokens of context ` +
    `but this machine would serve only ${ctxRes.effective.toLocaleString("en-US")}` +
    (ctxRes.clamp_reason ? ` (${ctxRes.clamp_reason})` : "") +
    `. Choose ${ctxRes.effective.toLocaleString("en-US")} or less, or a larger machine.`
  );
}
