/**
 * Worker engine context (vLLM `--max-model-len` / llama.cpp per-slot `n_ctx`).
 *
 * Priority: env from the launcher / manthan run, then modelRecommendedContext
 * (official native), then default. A documented VRAM ceiling may clamp the target;
 * callers must surface `clamp_reason` in UI/logs.
 */

export const DEFAULT_WORKER_CONTEXT = 32_768;
export const ABS_MAX_WORKER_CONTEXT = 262_144;
export const MIN_WORKER_CONTEXT = 2_048;

/**
 * Environment variables as read here. `process.env` satisfies it, and it needs no Node
 * types, so the console (browser build) can import this module.
 */
export type WorkerEnv = Readonly<Record<string, string | undefined>>;

/**
 * Safe engine-max ceiling by best-GPU VRAM (GiB).
 *
 * | VRAM (best GPU) | Ceiling |
 * |----------------|---------|
 * | unknown / 0    | 65_536 (non-NVIDIA / Mac Metal uses soft path) |
 * | < 16           | 8_192 |
 * | < 40           | 16_384 (L4 / mid GPUs) |
 * | < 48           | 32_768 |
 * | < 80           | 65_536 |
 * | < 95           | 131_072 |
 * | >= 95          | 262_144 |
 *
 * The input is measured GiB (nvidia-smi MiB / 1024), not marketing GB, and the
 * two disagree by ~4%. An RTX PRO 6000 "96GB" reports 97,887 MiB = 95.6 GiB, so
 * a `< 96` rung silently demoted it to 131_072 and no per-model cap could lift
 * it. The same rounding affects the 48 and 80 rungs (an "80GB" H100 measures
 * 79.6 GiB); those are left alone until they can be tested on real hardware.
 *
 * Heuristic only - KV + weights can still OOM (e.g. 230k on a thin fractional vGPU).
 */
export function vramContextCeiling(vramMaxGb: number): number {
  if (!(vramMaxGb > 0)) return 65_536;
  if (vramMaxGb < 16) return 8_192;
  if (vramMaxGb < 40) return 16_384;
  if (vramMaxGb < 48) return 32_768;
  if (vramMaxGb < 80) return 65_536;
  if (vramMaxGb < 95) return 131_072;
  return ABS_MAX_WORKER_CONTEXT;
}

export type WorkerContextSource =
  | "admin"
  | "env_sglang"
  | "env_vllm"
  | "env_llama"
  | "model_native"
  | "default";

export type WorkerContextResolution = {
  /** What we tried to honor (admin or env or default). */
  requested: number;
  /** Spawn / advertise value after ceiling clamp. */
  effective: number;
  /** Documented VRAM (or soft) ceiling applied. */
  ceiling: number;
  source: WorkerContextSource;
  clamped: boolean;
  /** Human message when effective < requested. */
  clamp_reason?: string;
};

function parseCtx(raw: string | undefined | null): number | null {
  if (raw == null || !String(raw).trim()) return null;
  const n = Number(String(raw).trim());
  if (!Number.isFinite(n) || n < MIN_WORKER_CONTEXT) return null;
  return Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(n));
}

/**
 * Resolve target engine max for spawn + /v1/models advertise.
 *
 * Priority for *requested*: admin desired → VLLM_MAX_MODEL_LEN (vllm) /
 * LLAMA_CTX (llamacpp) → modelRecommendedContext (machine-aware native) →
 * default 32768.
 * Then `effective = min(requested, ceiling)`.
 */
export function resolveWorkerContext(opts: {
  /** Admin DB `context_limit` when set. */
  desired?: number | null;
  /** Engine environment (callers pass `process.env` or a launch env). */
  env: WorkerEnv;
  /** Best single-GPU VRAM GiB (0 = unknown / non-NVIDIA). */
  vramMaxGb?: number;
  runtime?: "vllm" | "sglang" | "llamacpp";
  /**
   * When true (default for vLLM/SGLang on NVIDIA), apply {@link vramContextCeiling}.
   * Mac llama.cpp uses a soft ceiling of ABS_MAX so admin can raise n_ctx.
   */
  applyVramCeiling?: boolean;
  /**
   * Machine-aware recommendation (official native capped by RAM/VRAM).
   * Used when admin + env are unset so we do not fall back to a blind 32k.
   */
  modelRecommendedContext?: number | null;
  /**
   * Recorded context for this model on this GPU (shared/model-limits.ts
   * measuredContextCeilingForVram). When set it replaces the generic VRAM rung, up or
   * down, for that model only. null keeps {@link vramContextCeiling}.
   */
  measuredCeiling?: number | null;
}): WorkerContextResolution {
  const env = opts.env;
  const runtime = opts.runtime ?? "vllm";
  const vram = opts.vramMaxGb ?? 0;
  const isGpuServer = runtime === "vllm" || runtime === "sglang";
  const useVramCeiling =
    opts.applyVramCeiling ??
    (isGpuServer || (vram > 0 && runtime === "llamacpp"));

  const measured =
    opts.measuredCeiling != null && opts.measuredCeiling >= MIN_WORKER_CONTEXT
      ? Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(opts.measuredCeiling))
      : null;
  const ceiling = useVramCeiling
    ? measured ?? vramContextCeiling(vram)
    : ABS_MAX_WORKER_CONTEXT;

  const admin = parseCtx(
    opts.desired != null ? String(opts.desired) : undefined,
  );
  const envSglang = parseCtx(env.SGLANG_MAX_MODEL_LEN || env.SGLANG_CONTEXT_LENGTH);
  const envVllm = parseCtx(env.VLLM_MAX_MODEL_LEN);
  const envLlama = parseCtx(env.LLAMA_CTX || env.MANTHAN_CONTEXT_LIMIT);
  const modelRec = parseCtx(
    opts.modelRecommendedContext != null
      ? String(opts.modelRecommendedContext)
      : undefined,
  );

  let requested: number;
  let source: WorkerContextSource;
  if (admin != null) {
    requested = admin;
    source = "admin";
  } else if (runtime === "sglang" && envSglang != null) {
    requested = envSglang;
    // Was reported as env_vllm, so every SGLang context log named the wrong
    // knob. Only "admin" is branched on, so this is a label fix.
    source = "env_sglang";
  } else if (isGpuServer && envVllm != null) {
    requested = envVllm;
    source = "env_vllm";
  } else if (envLlama != null) {
    requested = envLlama;
    source = "env_llama";
  } else if (envVllm != null) {
    requested = envVllm;
    source = "env_vllm";
  } else if (modelRec != null) {
    requested = modelRec;
    source = "model_native";
  } else {
    requested = DEFAULT_WORKER_CONTEXT;
    source = "default";
  }

  const effective = Math.max(
    MIN_WORKER_CONTEXT,
    Math.min(requested, ceiling, ABS_MAX_WORKER_CONTEXT),
  );
  const clamped = effective < requested;
  const clamp_reason = clamped
    ? `requested ${requested.toLocaleString()}, worker capped at ${effective.toLocaleString()} for VRAM` +
      (useVramCeiling && measured != null
        ? ` (recorded maximum for this model on this GPU ${ceiling.toLocaleString()})`
        : vram > 0
          ? ` (~${vram.toFixed(0)}GB ceiling ${ceiling.toLocaleString()})`
          : "")
    : undefined;

  return {
    requested,
    effective,
    ceiling,
    source,
    clamped,
    clamp_reason,
  };
}
