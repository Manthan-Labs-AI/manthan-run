/**
 * MLX memory plan for a local `serve` (pure functions, no I/O). It is the llama.cpp unified budget
 * (shared/local-serve-memory.ts) with MLX's own components, so the verdicts ("fits now", "fits after
 * closing apps", "does not fit this Mac"), the refusal wording, the live margin and the hard floor
 * for macOS are the same functions, never a second copy.
 *
 * What differs for MLX, all UNCALIBRATED and therefore conservative (every factor is at least the
 * llama.cpp one; none of them lowers a limit):
 *
 * - weights: the safetensors bytes of the pinned conversion (the sum of the pinned file sizes);
 * - KV: MLX keeps the cache in 16-bit floats (the server starts with `--kv-bits 0`), twice the
 *   q8_0 rate the catalog facts are written at; sliding-window and recurrent state likewise;
 * - engine overhead: the Python interpreter, mlx, mlx-lm, transformers and the tokenizer;
 * - MLX allocator cache: freed Metal buffers MLX keeps for reuse. The server caps it with
 *   `mx.set_cache_limit` (`--cache-limit-bytes`, `mlxAllocatorCacheLimitBytes`), and the cap is
 *   counted in full;
 * - compute: MLX evaluates attention in larger temporaries during prefill than llama.cpp;
 * - load transient: lazy loading plus the first evaluation; unmeasured, so a large share;
 * - prompt cache: the MLX server's in-RAM snapshots (`--prompt-cache-bytes`), sized by the plan;
 * - parallel requests: the MLX server runs one request at a time (one slot, no checkpoints).
 *
 * Calibration (to do on a Mac, per model): compare the plan with the measured peak (Metal
 * allocation plus process footprint) at load, first prefill and a long session, then lower the
 * factors below only where every model stays above its measurement.
 */
import {
  LOCAL_MEMORY_CALIBRATION,
  localMemoryFit,
  planLocalServeMemory,
  type LocalMemoryCalibration,
  type LocalMemoryFit,
  type LocalServeMemoryInput,
  type LocalServeMemoryPlan,
} from "./local-serve-memory";
import type { MacArchFacts } from "./mac-memory-model";

const GIB = 1024 ** 3;

/** MLX allocator cache cap passed to the server, bytes (counted in the plan in full). */
export const MLX_ALLOCATOR_CACHE_LIMIT_GIB = 1.0;

/** The MLX-specific constants. Uncalibrated: each is at least its llama.cpp counterpart. */
export const MLX_MEMORY_FACTORS = {
  /** Python, mlx, mlx-lm, transformers, tokenizer, Metal library, GiB. */
  runtimeOverheadGib: 1.0,
  /** 16-bit KV and state: twice the q8_0 rate of the catalog facts (rounded up from 2/1.0625). */
  kvFactor: 2.0,
  stateFactor: 2.0,
  computeBaseGib: 0.5,
  computePerMTokGib: 2.0,
  loadPeakShareOfWeights: 0.1,
  loadPeakMinGib: 1.0,
} as const;

/** The llama.cpp calibration with the MLX components; margins, floors and cache caps unchanged. */
export const MLX_MEMORY_CALIBRATION: LocalMemoryCalibration = {
  ...LOCAL_MEMORY_CALIBRATION,
  engineOverheadGib: MLX_MEMORY_FACTORS.runtimeOverheadGib + MLX_ALLOCATOR_CACHE_LIMIT_GIB,
  kvFactor: MLX_MEMORY_FACTORS.kvFactor,
  stateFactor: MLX_MEMORY_FACTORS.stateFactor,
  computeBaseGib: MLX_MEMORY_FACTORS.computeBaseGib,
  computePerMTokGib: MLX_MEMORY_FACTORS.computePerMTokGib,
  loadPeakShareOfWeights: MLX_MEMORY_FACTORS.loadPeakShareOfWeights,
  loadPeakMinGib: MLX_MEMORY_FACTORS.loadPeakMinGib,
  // One request at a time, no context checkpoints (the MLX server has neither).
  slotOptions: [1],
  checkpointSteps: [0],
};

export function mlxAllocatorCacheLimitBytes(): number {
  return Math.floor(MLX_ALLOCATOR_CACHE_LIMIT_GIB * GIB);
}

export type MlxMemoryInput = Omit<LocalServeMemoryInput, "weightsBytes" | "slots" | "kvType" | "calibration" | "arch"> & {
  /** Sum of the pinned safetensors sizes, bytes. */
  safetensorsBytes: number;
  /** The catalog facts of the model (q8_0 rates; scaled to 16-bit by the MLX factors). */
  arch: Pick<MacArchFacts, "kvBytesPerToken" | "fixedStateGb">;
};

function toLocal(input: MlxMemoryInput): LocalServeMemoryInput {
  const { safetensorsBytes, ...rest } = input;
  return {
    ...rest,
    weightsBytes: safetensorsBytes,
    slots: 1,
    // The catalog rate is already the q8_0 one; the MLX kvFactor does the 16-bit scaling.
    kvType: "q8_0",
    calibration: MLX_MEMORY_CALIBRATION,
  };
}

/** Same policy as llama.cpp: does the smallest usable MLX configuration fit? */
export function mlxMemoryFit(input: Omit<MlxMemoryInput, "ctx" | "tight"> & { ctx?: number | null }): LocalMemoryFit {
  const { ctx, ...rest } = input;
  return localMemoryFit({ ...toLocal({ ...rest, ctx: ctx ?? 0 }), ctx: ctx ?? null });
}

/** The MLX serve plan: context, prompt cache and the components, judged by the same budget. */
export function planMlxServeMemory(input: MlxMemoryInput): LocalServeMemoryPlan {
  return planLocalServeMemory(toLocal(input));
}

/** The engine settings of an MLX plan (read by the agent's MLX runtime). */
export function mlxServePlanEnv(plan: LocalServeMemoryPlan): Record<string, string> {
  return {
    MANTHAN_LOCAL_MEMORY_PLAN: "1",
    LLAMA_PARALLEL: "1",
    // The server's snapshot budget: 0 turns snapshots off (the server still needs a positive cap).
    MLX_PROMPT_CACHE_BYTES: String(Math.max(1, plan.cacheRamMib) * 1024 * 1024),
    MANTHAN_MLX_CACHE_LIMIT_BYTES: String(mlxAllocatorCacheLimitBytes()),
  };
}
