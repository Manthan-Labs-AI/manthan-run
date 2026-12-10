/**
 * Structured facts a machine's startup events may carry: stage names, measured download progress,
 * engine warmup steps and cache reuse. Types and step names only, no wording and no imports.
 *
 * `shared/deployment-activity.ts` re-exports everything here and adds the stage view and its
 * display text.
 */

export const DEPLOYMENT_STAGES = [
  "allocate",
  "machine_init",
  "secure_connection",
  "gpu_detect",
  "runtime_install",
  "model_download",
  "model_load",
  "kv_alloc",
  "server_start",
  "readiness",
  "ready",
] as const;
export type DeploymentStage = (typeof DEPLOYMENT_STAGES)[number];

/**
 * Measured download progress for one model on one machine. `bytes` is what is on disk for that
 * model now; `cachedBytes` what was already there when the download started (counted in `bytes`,
 * never as download speed). percent is null when the total is not known.
 */
export type DownloadProgress = { bytes: number; totalBytes: number | null; bytesPerSec: number | null; cachedBytes?: number | null };

/** Structured facts an event may carry. Every field is optional and is a measured or parsed value, never raw text. */
export type ActivityDetail = {
  stage?: DeploymentStage;
  progress?: DownloadProgress;
  gpuName?: string;
  gpuCount?: number;
  gpuMemoryGb?: number;
  contextTokens?: number;
  kvCacheTokens?: number;
  maxConcurrency?: number;
  /** GPU memory the runtime reports the loaded weights take (GB), from its own log. */
  modelMemoryGb?: number;
  /** A startup step after the weights load, from the engine's own log. */
  warmup?: WarmupProgress;
  /** Runtime and kernel reuse measured on the machine before the engine starts. */
  cache?: CacheActivity;
  /** Kernel artifact cache step. Measured bytes and seconds only. */
  kernelCache?: KernelCacheProgress;
};

/**
 * Steps of restoring compiled GPU kernels from a shared artifact cache before the engine
 * starts. `hit` is true only when a verified artifact was actually restored; `local` when this
 * machine's own cache from an earlier start was reused. `bytes` and `bytesPerSec` are measured;
 * there is never a percentage.
 */
export const KERNEL_CACHE_STEPS = ["check", "download", "verify", "restore", "none", "result"] as const;
export type KernelCacheStep = (typeof KERNEL_CACHE_STEPS)[number];

/**
 * `notApplicable`: the engine never writes this kind for this model (compilation disabled), so
 * nothing is fetched or compiled for it. `precompiled`: no shared artifact, but the precompiled
 * kernels installed on this machine cover the kind (FlashInfer jit-cache).
 */
export type KernelCacheProgress = { step: KernelCacheStep; kind?: string; hit?: boolean; local?: boolean; notApplicable?: "compilation_disabled"; precompiled?: boolean; bytes?: number; bytesPerSec?: number; seconds?: number };

/**
 * What the machine measured about reuse, never inferred:
 *   venv         the inference runtime was restored from this machine's storage (hit) in `seconds`
 *   kernels      the kernel cache directory held `files` / `bytes` before the engine started (hit),
 *                or was empty (hit false)
 *   precompiled  prebuilt GPU kernels were installed: `bytes` on disk, `seconds` taken
 */
export const CACHE_KINDS = ["venv", "kernels", "precompiled"] as const;
export type CacheActivity = { kind: (typeof CACHE_KINDS)[number]; hit?: boolean; files?: number; bytes?: number; seconds?: number };

/**
 * Kernel compilation and warmup steps the engine logs: model compilation, JIT kernel warmup,
 * DeepGEMM warmup, GPU graph capture, and the engine's own total. `done`/`total` come from the
 * engine's progress bar; `seconds` from a line that states the time; `cached` when it reused
 * kernels compiled on an earlier start. Every field is a parsed number, never raw text.
 */
export const WARMUP_STEPS = ["compile", "profile", "jit", "deepgemm", "graphs", "engine"] as const;
export type WarmupStep = (typeof WARMUP_STEPS)[number];
export type WarmupProgress = {
  step: WarmupStep;
  done?: number;
  total?: number;
  seconds?: number;
  cached?: boolean;
  /** The kernel cache on this machine had content before the engine started, so what it compiles now was missing from it. */
  missing?: boolean;
};
