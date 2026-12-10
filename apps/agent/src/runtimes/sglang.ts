/**
 * SGLang full-node ManagedRuntime adapter (OpenAI-compatible URL).
 * G4 default: gpt-oss-120b → SGLang; Laguna S also SGLang; vLLM via MANTHAN_RUNTIME=vllm.
 */
import { engineStdio, teeEngineOutput } from "../engine-log-activity";
import { ensureFlashinferPrecompiled } from "../flashinfer-precompiled";
import {
  applyGpuCacheEnv,
  collectAndReport,
  gpuCacheDisabled,
  markEngineReady,
  prepareGpuCache,
  probeCacheFacts,
  reportFleetBootEvent,
  reportSglangServerFacts,
  restoreArtifacts,
  startModelDownloadReporter,
  type RestoreSummary,
} from "../extension-ports";
import { revisionFromArgs } from "./engine-args";
import type { EngineCacheFacts } from "../extensions";
import { spawnSync } from "node:child_process";
import { existsSync, readdirSync } from "node:fs";
import { createServer } from "node:net";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { Subprocess } from "bun";
import {
  killProcessTree,
  sweepInferPoolInference,
} from "../../../../shared/process-kill";
import {
  MIN_WORKER_CONTEXT,
  resolveWorkerContext,
  type WorkerContextResolution,
} from "../../../../shared/worker-context";
import {
  getModelNativeLimits,
  maxOutputForContext,
} from "../../../../shared/model-limits";
import {
  detectMachineCapabilities,
  isGptOss120bVllmModel,
  isLagunaS2VllmModel,
  isMinimaxM27Model,
  isPi05Model,
  isMistralSmall4VllmModel,
  isQwen35_122bA10bModel,
  isQwen3CoderNextVllmModel,
  type MachineCapabilities,
} from "../capabilities";
import { keepLlamaEnabled } from "../keep-llama";
import type { ManagedRuntime } from "../runtime";
import { ensureLocalQwen35ThinkingBudgetProcessor } from "./sglang-thinking-budget";
import { launchContextFromEnv, launchContextShortfall } from "../../../../shared/served-context";
import {
  GPT_OSS_120B_REVISION,
  MISTRAL_SMALL_4_NVFP4_REVISION,
  QWEN3_CODER_NEXT_FP8_REVISION,
  workerServedCeiling,
} from "./vllm";

const SGLANG_HOST = process.env.LLAMA_HOST || "127.0.0.1";
const SGLANG_PORT_BASE = Number(process.env.LLAMA_PORT || 8080);

/**
 * 1×96GB ceilings - same as vLLM recipes.
 *
 * Laguna S 2.1 is hybrid attention: `layer_types` is one `full_attention`
 * followed by three `sliding_attention` (window 512), so only 12 of 48 layers
 * grow with context. Per token that is 12 × 8 kv-heads × 128 head-dim × 2 (K+V)
 * × 2 bytes = 48 KiB, i.e. ~12 GiB of KV at 256k, on top of ~67 GiB of NVFP4
 * weights. The old 131_072 assumed all 48 layers were dense (48 GiB at 256k).
 */
export const LAGUNA_S_21_SGLANG_CTX_CAP = 262_144;
/**
 * Last all-INT4 Hub SHA (~72GB / 15 shards, 2026-07-22).
 * `main` from 2026-08-02 is an INT4/BF16 hybrid (layers 40-47 experts BF16, ~93GB).
 */
export const LAGUNA_S_21_INT4_REVISION =
  "67dbeda456e68139f281c40831f9d12049d8fc11";
export const GPT_OSS_120B_SGLANG_CTX_CAP = 65_536;
export const QWEN3_5_122B_SGLANG_CTX_CAP = 131_072;
export const QWEN3_CODER_NEXT_SGLANG_CTX_CAP = 131_072;
/** Same 1×96GB ceiling as the vLLM recipe; full 256k wants multi-GPU. */
export const MISTRAL_SMALL_4_SGLANG_CTX_CAP = 65_536;
/** MiniMax M2.7 NVFP4 on ≥2×96GB - target 256k. */
export const MINIMAX_M27_SGLANG_CTX_CAP = 262_144;
/** nvidia checkpoint max_position_embeddings - hard ceiling for both engines. */
export const MINIMAX_M27_SGLANG_HF_CTX_CAP = 196_608;
export const MINIMAX_M27_MIN_GPUS = 2;

/**
 * π0.5 base policy. Diffusion serve, not chat parsers.
 * HF override: PI05_HF_REPO. Model type override: PI05_MODEL_TYPE.
 */
export const PI05_SGLANG: SglangPresetConfig = {
  hfRepo: "lerobot/pi05_base",
  servedModelName: "pi05",
  kind: "actions",
};

export type SglangPresetConfig = {
  hfRepo: string;
  servedModelName?: string;
  extraArgs?: string[];
  toolParser?: string;
  reasoningParser?: string;
  /** When set, passed as --default-chat-template-kwargs JSON. Omit for gpt-oss harmony. */
  chatTemplateKwargs?: Record<string, unknown>;
  env?: Record<string, string>;
  minSglang?: string;
  /** actions = diffusion VLA. Chat argv is not used. */
  kind?: "chat" | "actions";
};

/**
 * OpenAI gpt-oss-120b MXFP4 - G4 fleet default on SGLang (1×96GB).
 * Cookbook: --reasoning-parser gpt-oss --tool-call-parser gpt-oss.
 */
export const GPT_OSS_120B_SGLANG: SglangPresetConfig = {
  hfRepo: "openai/gpt-oss-120b",
  servedModelName: "gpt-oss-120b",
  toolParser: "gpt-oss",
  reasoningParser: "gpt-oss",
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
  },
  extraArgs: [
    // Same pin as the vLLM recipe (shared/model-artifacts.ts has the evidence).
    "--revision",
    GPT_OSS_120B_REVISION,
    // 1×96GB: 0.90 left ~9GB free after KV pool (too tight). 0.75 worked; try 0.80.
    "--mem-fraction-static",
    "0.80",
  ],
};

/**
 * Poolside Laguna S 2.1 INT4 - G4 fleet on SGLang (1×96GB Blackwell).
 * Official NVFP4 fused-MoE NaNs on Blackwell in SGLang; INT4 is the
 * supported checkpoint. Pin is the July all-INT4 SHA, not Hub main
 * (Aug hybrid leaves layers 40-47 experts in BF16 and OOM-kills 1×96GB).
 * vLLM uses poolside/Laguna-S-2.1-NVFP4. Parsers: poolside_v1.
 * Override: SGLANG_HF_REPO.
 */
export const LAGUNA_S_21_INT4_SGLANG: SglangPresetConfig = {
  hfRepo: "poolside/Laguna-S-2.1-INT4",
  servedModelName: "laguna-s-2.1",
  toolParser: "poolside_v1",
  reasoningParser: "poolside_v1",
  chatTemplateKwargs: { enable_thinking: true },
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
  },
  extraArgs: [
    "--revision",
    LAGUNA_S_21_INT4_REVISION,
    "--mem-fraction-static",
    "0.82",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--disable-cuda-graph",
    "--skip-server-warmup",
  ],
};

/**
 * Qwen3.5-122B-A10B NVFP4 - G4 opt-in on SGLang (1×96GB Blackwell).
 * Checkpoint: NVIDIA ModelOpt NVFP4 (~72GB, TP=1). Requires
 * `--quantization modelopt_fp4` + triton/flashinfer FP4 backends on SM120.
 * 128K on 96GB needs FP8 KV + int8 mamba checkpoint (SGLang 0.5.18 has no
 * --language-model-only for Qwen3.5; full multimodal weights stay loaded).
 * Parsers: qwen3 + qwen3_coder. Override: SGLANG_HF_REPO.
 */
export const QWEN3_5_122B_SGLANG: SglangPresetConfig = {
  hfRepo: "nvidia/Qwen3.5-122B-A10B-NVFP4",
  servedModelName: "qwen3.5-122b-a10b",
  toolParser: "qwen3_coder",
  reasoningParser: "qwen3",
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
  },
  extraArgs: [
    "--quantization",
    "modelopt_fp4",
    "--attention-backend",
    "triton",
    "--moe-runner-backend",
    "flashinfer_cutlass",
    "--fp4-gemm-backend",
    "flashinfer_cudnn",
    "--mem-fraction-static",
    "0.85",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--enable-int8-mamba-checkpoint",
    "--max-running-requests",
    "1",
    "--mamba-radix-cache-strategy",
    "no_buffer",
    "--disable-overlap-schedule",
    // Decode graphs only - prefill breakable capture wedges G4 at 0/58.
    "--cuda-graph-backend-prefill",
    "disabled",
    "--cuda-graph-max-bs-decode",
    "4",
    // Per-request thinking budget via custom_logit_processor (agent-injected).
    "--enable-custom-logit-processor",
  ],
};

/**
 * Qwen3-Coder-Next 80B-A3B FP8 - G4 fleet on SGLang (1×96GB).
 * Official: --tool-call-parser qwen3_coder, no thinking parser.
 * Same HF as the vLLM recipe (MANTHAN_RUNTIME=vllm). ~80GB weights; 128k ctx
 * on 1×96GB via FP8 KV (same window as Qwen3.5-122B). Override: SGLANG_HF_REPO.
 */
export const QWEN3_CODER_NEXT_SGLANG: SglangPresetConfig = {
  hfRepo: "Qwen/Qwen3-Coder-Next-FP8",
  servedModelName: "qwen3-coder-next",
  toolParser: "qwen3_coder",
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
  },
  extraArgs: [
    // Same pin as the vLLM recipe (shared/model-artifacts.ts has the evidence).
    "--revision",
    QWEN3_CODER_NEXT_FP8_REVISION,
    "--mem-fraction-static",
    "0.85",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--max-running-requests",
    "1",
  ],
};

/**
 * Mistral Small 4 119B-A6.5B NVFP4 - G4 SGLang (1×96GB Blackwell, tp=1).
 * Cookbook: --reasoning-parser mistral --tool-call-parser mistral.
 * Needs SGLang with sgl-project/sglang#20708 (main). Same HF as vLLM.
 * Override: SGLANG_HF_REPO.
 */
export const MISTRAL_SMALL_4_SGLANG: SglangPresetConfig = {
  hfRepo: "mistralai/Mistral-Small-4-119B-2603-NVFP4",
  servedModelName: "mistral-small-4",
  toolParser: "mistral",
  reasoningParser: "mistral",
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
  },
  extraArgs: [
    // Same pin as the vLLM recipe (shared/model-artifacts.ts has the evidence).
    "--revision",
    MISTRAL_SMALL_4_NVFP4_REVISION,
    // ~66-72GB weights on 1×96GB; leave KV headroom (same spirit as vLLM util 0.78).
    "--mem-fraction-static",
    "0.78",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--max-running-requests",
    "1",
  ],
};

/**
 * MiniMax M2.7 NVFP4 - G4 multi-GPU SGLang (TP=EP=gpuCount, min 2).
 * Cookbook: --tool-call-parser minimax-m2 --reasoning-parser minimax-append-think.
 * TP/EP injected at launch from visible GPU count (g4-standard-96 → 2).
 * Target context 256k. Override: SGLANG_HF_REPO / SGLANG_TP.
 */
export const MINIMAX_M27_SGLANG: SglangPresetConfig = {
  hfRepo: "nvidia/MiniMax-M2.7-NVFP4",
  servedModelName: "minimax-m2.7",
  toolParser: "minimax-m2",
  reasoningParser: "minimax-append-think",
  minSglang: "0.5.0",
  env: {
    MAX_JOBS: "2",
    NVCC_THREADS: "1",
    CUDA_DEVICE_ORDER: "PCI_BUS_ID",
    NCCL_IB_DISABLE: "1",
    NCCL_P2P_LEVEL: "PHB",
    SGLANG_DISABLE_CUDNN_CHECK: "1",
  },
  extraArgs: [
    "--quantization",
    "modelopt_fp4",
    "--mem-fraction-static",
    "0.90",
    "--kv-cache-dtype",
    "fp8_e5m2",
    "--attention-backend",
    "fa3",
    "--moe-runner-backend",
    "flashinfer_cutlass",
    "--disable-custom-all-reduce",
    "--enable-flashinfer-allreduce-fusion",
    "--chunked-prefill-size",
    "8192",
    "--max-running-requests",
    "16",
  ],
};

/**
 * How many jobs this agent takes at once on SGLang.
 *
 * Deliberately not `LLAMA_PARALLEL`: that knob partitions llama.cpp's fixed `-c`
 * between slots, so the shared `.env` sets it to 1 to keep one conversation's KV
 * warm on a Mac. SGLang has no slots. Requests share a dynamic KV pool and the
 * scheduler queues or retracts when it fills, so the number here is just how many
 * we are willing to have in flight.
 *
 * 2 was too few for Claude Code, which puts three kinds of request on one worker:
 * the parent turn, an async subagent, and the Bash-permission safety classifier.
 * Parent plus subagent filled both, and the classifier then queued until it timed
 * out, which Claude Code treats as a denial - that is how a 2026-09-03 subagent
 * lost Bash and spent its run hallucinating a file. The classifier is a few
 * hundred tokens and costs almost no KV; it just needs to not be behind a wall.
 */
export function resolveSglangParallelSlots(
  env: NodeJS.ProcessEnv = process.env,
): number {
  const raw = (env.SGLANG_PARALLEL_SLOTS || "").trim();
  const n = Number(raw);
  if (raw && Number.isFinite(n) && n >= 1) return Math.min(64, Math.floor(n));
  return 4;
}

export function resolveSglangHfRepo(presetHfRepo: string): string {
  // Prefer SGLANG_HF_REPO only - do not fall back to VLLM_HF_REPO (Laguna NVFP4 trap).
  return process.env.SGLANG_HF_REPO?.trim() || presetHfRepo;
}

export function resolveSglangPreset(modelInput: string): {
  modelId: string;
  sglang: SglangPresetConfig;
} {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  if (isGptOss120bVllmModel(key)) {
    return { modelId: "gpt-oss-120b", sglang: GPT_OSS_120B_SGLANG };
  }
  if (isLagunaS2VllmModel(key)) {
    return { modelId: "laguna-s-2.1", sglang: LAGUNA_S_21_INT4_SGLANG };
  }
  if (isQwen35_122bA10bModel(key)) {
    return { modelId: "qwen3.5-122b-a10b", sglang: QWEN3_5_122B_SGLANG };
  }
  if (isQwen3CoderNextVllmModel(key)) {
    return { modelId: "qwen3-coder-next", sglang: QWEN3_CODER_NEXT_SGLANG };
  }
  if (isMistralSmall4VllmModel(key)) {
    return { modelId: "mistral-small-4", sglang: MISTRAL_SMALL_4_SGLANG };
  }
  if (isMinimaxM27Model(key)) {
    return { modelId: "minimax-m2.7", sglang: MINIMAX_M27_SGLANG };
  }
  if (isPi05Model(key)) {
    return { modelId: "pi05", sglang: PI05_SGLANG };
  }
  throw new Error(
    `No SGLang recipe for model "${modelInput}". Supported: gpt-oss-120b, Laguna S 2.1, ` +
      `qwen3.5-122b-a10b, qwen3-coder-next, mistral-small-4, minimax-m2.7, pi05. ` +
      `Use MANTHAN_RUNTIME=vllm for other G4 models.`,
  );
}

export function applyLagunaS21SglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  _env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isLagunaS2VllmModel(modelId)) return ctxRes;
  // Hard ceiling. Shared SGLANG_MAX_MODEL_LEN=131072 is for Qwen3.5-122B
  // and would OOM Laguna INT4 (~72GB) on 1×96GB.
  if (ctxRes.effective <= LAGUNA_S_21_SGLANG_CTX_CAP) return ctxRes;
  return {
    ...ctxRes,
    effective: LAGUNA_S_21_SGLANG_CTX_CAP,
    clamped: true,
    clamp_reason:
      `Laguna S caps context at ${LAGUNA_S_21_SGLANG_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}).`,
  };
}

export function applyGptOss120bSglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  _env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isGptOss120bVllmModel(modelId)) return ctxRes;
  if (ctxRes.effective <= GPT_OSS_120B_SGLANG_CTX_CAP) return ctxRes;
  return {
    ...ctxRes,
    effective: GPT_OSS_120B_SGLANG_CTX_CAP,
    clamped: true,
    clamp_reason:
      `gpt-oss-120b MXFP4 (~61GB) caps context at ${GPT_OSS_120B_SGLANG_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}).`,
  };
}

export function applyQwen35_122bSglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isQwen35_122bA10bModel(modelId)) return ctxRes;
  const explicit = Number(
    env.SGLANG_MAX_MODEL_LEN?.trim() || env.VLLM_MAX_MODEL_LEN?.trim(),
  );
  if (Number.isFinite(explicit) && explicit >= 2048) return ctxRes;
  if (ctxRes.effective <= QWEN3_5_122B_SGLANG_CTX_CAP) return ctxRes;
  return {
    ...ctxRes,
    effective: QWEN3_5_122B_SGLANG_CTX_CAP,
    clamped: true,
    clamp_reason:
      `Qwen3.5-122B-A10B NVFP4 (~83.5GB) caps context at ${QWEN3_5_122B_SGLANG_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise SGLANG_MAX_MODEL_LEN when KV allows).`,
  };
}

export function applyQwen3CoderNextSglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isQwen3CoderNextVllmModel(modelId)) return ctxRes;
  const explicit = Number(
    env.SGLANG_MAX_MODEL_LEN?.trim() || env.VLLM_MAX_MODEL_LEN?.trim(),
  );
  if (Number.isFinite(explicit) && explicit >= 2048) return ctxRes;
  if (ctxRes.effective <= QWEN3_CODER_NEXT_SGLANG_CTX_CAP) return ctxRes;
  return {
    ...ctxRes,
    effective: QWEN3_CODER_NEXT_SGLANG_CTX_CAP,
    clamped: true,
    clamp_reason:
      `Qwen3-Coder-Next FP8 caps context at ${QWEN3_CODER_NEXT_SGLANG_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise SGLANG_MAX_MODEL_LEN when KV allows).`,
  };
}

export function applyMistralSmall4SglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isMistralSmall4VllmModel(modelId)) return ctxRes;
  const explicit = Number(
    env.SGLANG_MAX_MODEL_LEN?.trim() || env.VLLM_MAX_MODEL_LEN?.trim(),
  );
  if (Number.isFinite(explicit) && explicit >= 2048) return ctxRes;
  if (ctxRes.effective <= MISTRAL_SMALL_4_SGLANG_CTX_CAP) return ctxRes;
  return {
    ...ctxRes,
    effective: MISTRAL_SMALL_4_SGLANG_CTX_CAP,
    clamped: true,
    clamp_reason:
      `Mistral Small 4 NVFP4 (~70GB) caps context at ${MISTRAL_SMALL_4_SGLANG_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise SGLANG_MAX_MODEL_LEN when KV allows).`,
  };
}

export function applyMinimaxM27SglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  _env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isMinimaxM27Model(modelId)) return ctxRes;
  const hardCap = MINIMAX_M27_SGLANG_HF_CTX_CAP;
  const defaultCtx = MINIMAX_M27_SGLANG_CTX_CAP;
  // Default 256k target (clamped to HF 196608). Ignore shared SGLANG/VLLM_MAX_MODEL_LEN.
  if (ctxRes.source !== "admin") {
    const target = Math.min(defaultCtx, hardCap);
    const effective = Math.max(
      MIN_WORKER_CONTEXT,
      Math.min(target, ctxRes.ceiling),
    );
    return {
      ...ctxRes,
      requested: defaultCtx,
      effective,
      clamped: effective < defaultCtx,
      clamp_reason:
        effective < defaultCtx
          ? `MiniMax M2.7 default ${defaultCtx.toLocaleString()}; effective ${effective.toLocaleString()} ` +
            `(HF max_position_embeddings ${hardCap.toLocaleString()} / VRAM ceiling)`
          : undefined,
    };
  }
  if (ctxRes.effective <= hardCap) return ctxRes;
  return {
    ...ctxRes,
    effective: hardCap,
    clamped: true,
    clamp_reason:
      `MiniMax M2.7 NVFP4 caps context at ${hardCap} ` +
      `(HF max_position_embeddings; requested ${ctxRes.requested}).`,
  };
}

export function applySglangContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applyMinimaxM27SglangContextCap(
    modelId,
    applyMistralSmall4SglangContextCap(
      modelId,
      applyQwen3CoderNextSglangContextCap(
        modelId,
        applyQwen35_122bSglangContextCap(
          modelId,
          applyGptOss120bSglangContextCap(
            modelId,
            applyLagunaS21SglangContextCap(modelId, ctxRes, env),
            env,
          ),
          env,
        ),
        env,
      ),
      env,
    ),
    env,
  );
}

/**
 * Tensor / expert parallel for SGLang. MiniMax requires TP=EP≥2 from GPU count.
 * Override: SGLANG_TP / SGLANG_TENSOR_PARALLEL.
 */
export function resolveSglangTensorParallel(
  modelId: string,
  gpuCount: number,
  env: NodeJS.ProcessEnv = process.env,
): { tp: number; ep: number | null } {
  const raw = Number(
    env.SGLANG_TP?.trim() || env.SGLANG_TENSOR_PARALLEL?.trim() || "",
  );
  const fromEnv = Number.isFinite(raw) && raw >= 1 ? Math.floor(raw) : null;
  const fromGpus = Math.max(1, Math.floor(gpuCount) || 1);
  let tp = fromEnv ?? fromGpus;
  if (isMinimaxM27Model(modelId)) {
    tp = Math.max(MINIMAX_M27_MIN_GPUS, tp);
    return { tp, ep: tp };
  }
  return { tp, ep: null };
}

export function defaultSglangVenvRoot(): string {
  return (
    process.env.INFER_POOL_SGLANG_VENV?.trim() ||
    join(homedir(), ".infer-pool", "venv-sglang")
  );
}

export function defaultSglangVenvBin(): string {
  return join(defaultSglangVenvRoot(), "bin");
}

/** SM89/SM86 loads sgl_kernel/sm100, which needs libnvrtc.so.13. */
export function pi05NvrtcLibraryDir(venvRoot: string): string | null {
  const libRoot = join(venvRoot, "lib");
  if (!existsSync(libRoot)) return null;
  let pyDirs: string[] = [];
  try {
    pyDirs = readdirSync(libRoot).filter((name) => name.startsWith("python"));
  } catch {
    return null;
  }
  for (const py of pyDirs) {
    const dir = join(libRoot, py, "site-packages", "nvidia", "cu13", "lib");
    if (existsSync(join(dir, "libnvrtc.so.13"))) return dir;
  }
  return null;
}

export function withPi05NvrtcLibraryPath(
  env: NodeJS.ProcessEnv,
  venvRoot: string,
): NodeJS.ProcessEnv {
  const dir = pi05NvrtcLibraryDir(venvRoot);
  if (!dir) return env;
  const cur = env.LD_LIBRARY_PATH || "";
  if (cur.split(":").includes(dir)) return env;
  return { ...env, LD_LIBRARY_PATH: cur ? `${dir}:${cur}` : dir };
}

function pythonHasSglang(py: string): { ok: boolean; error?: string } {
  const r = spawnSync(py, ["-c", "import sglang"], {
    encoding: "utf8",
    env: process.env,
  });
  if (r.status === 0) return { ok: true };
  const error = `${r.stderr || ""}${r.stdout || ""}`.trim().slice(-500);
  return { ok: false, error: error || `exit ${r.status}` };
}

/** Locate python -m sglang.launch_server (prefer ~/.infer-pool/venv-sglang). */
export function resolveSglangLaunch(): {
  cmd: string[];
  label: string;
} {
  const override = process.env.SGLANG_BIN?.trim();
  if (override) {
    const parts = override.split(/\s+/).filter(Boolean);
    return { cmd: parts, label: override };
  }

  const venvBin = defaultSglangVenvBin();
  const pyCandidates = [
    process.env.SGLANG_PYTHON?.trim(),
    process.env.PYTHON?.trim(),
    join(venvBin, "python"),
    join(venvBin, "python3"),
    "python3.12",
    "python3.11",
    "python3",
  ].filter((p): p is string => Boolean(p));

  let importError = "";
  for (const py of pyCandidates) {
    if (py.includes("/") && !existsSync(py)) continue;
    const probe = pythonHasSglang(py);
    if (!probe.ok) {
      if (probe.error) importError = `${py}: ${probe.error}`;
      continue;
    }
    return {
      cmd: [py, "-m", "sglang.launch_server"],
      label: `${py} -m sglang.launch_server`,
    };
  }

  throw new Error(
    `SGLang not found (venv ${venvBin}). Create a venv (do not reuse venv-vllm):\n` +
      `  python3 -m venv ~/.infer-pool/venv-sglang\n` +
      `  source ~/.infer-pool/venv-sglang/bin/activate\n` +
      `  pip install "sglang[all]"\n` +
      `Or set SGLANG_BIN / SGLANG_PYTHON / INFER_POOL_SGLANG_VENV.` +
      (importError ? `\nLast import error: ${importError}` : ""),
  );
}

/**
 * Build `sglang.launch_server` argv (after the module path).
 * Flag names follow Poolside cookbook (--tool-call-parser / --reasoning-parser).
 */
export function buildSglangServeArgs(opts: {
  hfRepo: string;
  port: number;
  host: string;
  maxModelLen: number;
  servedModelName?: string;
  extraArgs?: string[];
  toolParser?: string;
  reasoningParser?: string;
  chatTemplateKwargs?: Record<string, unknown>;
  /** Canonical model id (for MiniMax TP/EP). */
  modelId?: string;
  gpuCount?: number;
}): string[] {
  const host = opts.host === "0.0.0.0" ? "127.0.0.1" : opts.host;
  const toolParser =
    process.env.SGLANG_TOOL_PARSER?.trim() ||
    opts.toolParser ||
    "gpt-oss";
  const reasoningParser =
    process.env.SGLANG_REASONING_PARSER?.trim() ||
    opts.reasoningParser ||
    "";
  const memFrac =
    process.env.SGLANG_MEM_FRACTION_STATIC?.trim() ||
    process.env.SGLANG_MEM_FRACTION?.trim();

  const args: string[] = [
    "--model-path",
    opts.hfRepo,
    "--host",
    host,
    "--port",
    String(opts.port),
    "--trust-remote-code",
    "--tool-call-parser",
    toolParser,
    "--context-length",
    String(opts.maxModelLen),
    "--served-model-name",
    opts.servedModelName || "gpt-oss-120b",
  ];
  if (reasoningParser) {
    args.push("--reasoning-parser", reasoningParser);
  }
  if (opts.chatTemplateKwargs) {
    args.push(
      "--default-chat-template-kwargs",
      JSON.stringify(opts.chatTemplateKwargs),
    );
  }

  // Prefer explicit env over preset --mem-fraction-static duplicates.
  const userExtra = parseShellArgs(process.env.SGLANG_EXTRA_ARGS);
  let extra = resolveSglangCudaGraphExtraArgs(
    [...(opts.extraArgs || []), ...userExtra],
    process.env,
    opts.extraArgs || [],
  );
  if (memFrac) {
    extra = stripFlagAndValue(extra, "--mem-fraction-static");
    args.push("--mem-fraction-static", memFrac);
  }

  // OpenAI usage.prompt_tokens_details.cached_tokens for Admin Usage cache %.
  // RadixAttention still works without this; Manthan just cannot meter hits.
  // Opt out: SGLANG_ENABLE_CACHE_REPORT=0
  const cacheReportOff = /^(0|false|no|off)$/i.test(
    String(process.env.SGLANG_ENABLE_CACHE_REPORT || "").trim(),
  );
  if (!cacheReportOff && !extra.includes("--enable-cache-report")) {
    args.push("--enable-cache-report");
  }

  const { tp, ep } = resolveSglangTensorParallel(
    opts.modelId || "",
    opts.gpuCount ?? 1,
    process.env,
  );
  const hasTp =
    extra.includes("--tp") ||
    extra.includes("--tp-size") ||
    extra.includes("--tensor-parallel-size");
  if (tp > 1 && !hasTp) {
    extra = stripFlagAndValue(extra, "--tp");
    extra = stripFlagAndValue(extra, "--tp-size");
    extra = stripFlagAndValue(extra, "--tensor-parallel-size");
    args.push("--tp", String(tp));
  }
  if (ep != null && ep > 1 && !extra.includes("--ep")) {
    args.push("--ep", String(ep));
  }

  args.push(...extra);
  return args;
}

/**
 * Boots `sglang serve` when the console script is missing.
 * `python -m sglang.launch_server` is the chat parser and rejects --model-type.
 */
const PI05_CLI_BOOT =
  "import sys; from sglang.cli.main import main; sys.argv=['sglang', *sys.argv[1:]]; main()";

/** Diffusion argv for π0.5 only. Does not add chat tool or reasoning parsers. */
export function buildPi05ServeArgs(opts: {
  hfRepo: string;
  port: number;
  host: string;
}): string[] {
  const host = opts.host === "0.0.0.0" ? "127.0.0.1" : opts.host;
  const repo = process.env.PI05_HF_REPO?.trim() || opts.hfRepo;
  const modelType = process.env.PI05_MODEL_TYPE?.trim() || "diffusion";
  return [
    "--model-path",
    repo,
    "--host",
    host,
    "--port",
    String(opts.port),
    "--trust-remote-code",
    "--model-type",
    modelType,
  ];
}

/** `sglang serve` (diffusion). Chat models stay on sglang.launch_server. */
export function resolvePi05Launch(pythonPath: string): {
  cmd: string[];
  label: string;
} {
  if (pythonPath.includes("/")) {
    const bin = join(dirname(pythonPath), "sglang");
    if (existsSync(bin)) {
      return { cmd: [bin, "serve"], label: `${bin} serve` };
    }
  }
  return {
    cmd: [pythonPath, "-c", PI05_CLI_BOOT, "serve"],
    label: `${pythonPath} -m sglang.cli.main serve`,
  };
}

function parseShellArgs(raw: string | undefined): string[] {
  return (raw || "").trim().split(/\s+/).filter(Boolean);
}

function stripFlagAndValue(args: string[], flag: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    if (args[i] === flag) {
      i += 1;
      continue;
    }
    out.push(args[i]!);
  }
  return out;
}

export type SglangCudaGraphMode = "off" | "decode" | "full";

const CUDA_GRAPH_FLAGS_WITH_VALUE = new Set([
  "--cuda-graph-max-bs",
  "--cuda-graph-max-bs-decode",
  "--cuda-graph-max-bs-prefill",
  "--cuda-graph-backend-decode",
  "--cuda-graph-backend-prefill",
  "--cuda-graph-bs",
  "--cuda-graph-bs-decode",
  "--cuda-graph-bs-prefill",
]);

/** Strip cuda-graph CLI flags (and their values) before re-applying mode. */
export function stripSglangCudaGraphFlags(args: string[]): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const flag = args[i]!;
    if (
      flag === "--disable-cuda-graph" ||
      flag === "--disable-prefill-cuda-graph" ||
      flag === "--disable-decode-cuda-graph" ||
      flag === "--disable-piecewise-cuda-graph" ||
      flag === "--enable-breakable-cuda-graph" ||
      flag === "--enforce-piecewise-cuda-graph" ||
      flag === "--skip-server-warmup"
    ) {
      continue;
    }
    if (CUDA_GRAPH_FLAGS_WITH_VALUE.has(flag)) {
      i += 1;
      continue;
    }
    out.push(flag);
  }
  return out;
}

export function resolveSglangCudaGraphMode(
  env: NodeJS.ProcessEnv = process.env,
  presetArgs: string[] = [],
): SglangCudaGraphMode {
  const raw = env.SGLANG_CUDA_GRAPH_MODE?.trim().toLowerCase();
  if (raw === "off" || raw === "0" || raw === "disabled" || raw === "false") {
    return "off";
  }
  if (raw === "decode" || raw === "decode-only") return "decode";
  if (raw === "full" || raw === "on" || raw === "1") return "full";
  if (/^(1|true|yes|on)$/i.test(String(env.SGLANG_DISABLE_CUDA_GRAPH || "").trim())) {
    return "off";
  }
  if (
    /^(1|true|yes|on)$/i.test(
      String(env.SGLANG_CUDA_GRAPH_DECODE_ONLY || "").trim(),
    )
  ) {
    return "decode";
  }
  if (presetArgs.includes("--disable-cuda-graph")) return "off";
  return "decode";
}

function appendCudaGraphModeArgs(
  extra: string[],
  mode: SglangCudaGraphMode,
  env: NodeJS.ProcessEnv,
): string[] {
  const maxBs =
    env.SGLANG_CUDA_GRAPH_MAX_BS?.trim() ||
    env.SGLANG_CUDA_GRAPH_MAX_BATCH?.trim() ||
    "4";
  if (mode === "off") {
    return [
      ...extra,
      "--cuda-graph-backend-decode",
      "disabled",
      "--cuda-graph-backend-prefill",
      "disabled",
      "--skip-server-warmup",
    ];
  }
  if (mode === "decode") {
    return [
      ...extra,
      "--cuda-graph-backend-prefill",
      "disabled",
      "--cuda-graph-max-bs-decode",
      maxBs,
    ];
  }
  return [...extra, "--cuda-graph-max-bs-decode", maxBs];
}

/** CUDA graphs: decode-only by default on G4. Opt out: SGLANG_DISABLE_CUDA_GRAPH=1 */
export function resolveSglangCudaGraphExtraArgs(
  extraArgs: string[],
  env: NodeJS.ProcessEnv = process.env,
  presetArgs: string[] = [],
): string[] {
  const userExtra = parseShellArgs(env.SGLANG_EXTRA_ARGS);
  const hadDisableInEnv = userExtra.includes("--disable-cuda-graph");
  const mode = resolveSglangCudaGraphMode(env, presetArgs);
  let extra = stripSglangCudaGraphFlags(extraArgs);
  extra = appendCudaGraphModeArgs(extra, mode, env);
  if (hadDisableInEnv && mode !== "off") {
    console.warn(
      "[sglang] Ignoring SGLANG_EXTRA_ARGS=--disable-cuda-graph " +
        `(cuda-graph mode=${mode}). Remove it from .env or set SGLANG_DISABLE_CUDA_GRAPH=1.`,
    );
  }
  return extra;
}

function isTcpPortFree(port: number, host: string): Promise<boolean> {
  return new Promise((resolve) => {
    const server = createServer();
    const done = (ok: boolean) => {
      try {
        server.close();
      } catch {
        // ignore
      }
      resolve(ok);
    };
    server.once("error", () => done(false));
    server.listen(port, host, () => done(true));
  });
}

async function allocatePort(base: number, host = SGLANG_HOST): Promise<number> {
  const bind = host === "0.0.0.0" ? "127.0.0.1" : host;
  for (let port = base; port < base + 50; port++) {
    if (await isTcpPortFree(port, bind)) return port;
  }
  throw new Error(`No free port in range ${base}-${base + 49}`);
}

function attachLifecycle(
  child: Subprocess,
): (opts?: { force?: boolean }) => void {
  const keep = keepLlamaEnabled();
  const killChild = () => {
    const pid = child.pid;
    if (pid) {
      killProcessTree(pid, "SIGTERM");
      killProcessTree(pid, "SIGKILL");
    }
    try {
      child.kill();
    } catch {
      // ignore
    }
  };
  if (keep) {
    console.log(
      `[sglang] MANTHAN_KEEP_LLAMA=1 - will not kill pid ${child.pid ?? "?"} on agent exit`,
    );
    return (opts?: { force?: boolean }) => {
      if (!opts?.force) {
        console.log(
          `[sglang] MANTHAN_KEEP_LLAMA=1 - leave pid ${child.pid ?? "?"} running`,
        );
        return;
      }
      killChild();
    };
  }
  const stop = (_opts?: { force?: boolean }) => killChild();
  const onExit = () => stop();
  const onSig = () => {
    stop();
    sweepInferPoolInference({ signal: "SIGTERM" });
    sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
    process.exit(130);
  };
  process.on("exit", onExit);
  process.on("SIGINT", onSig);
  process.on("SIGTERM", onSig);
  return (opts?: { force?: boolean }) => {
    stop(opts);
    process.off("exit", onExit);
    process.off("SIGINT", onSig);
    process.off("SIGTERM", onSig);
  };
}

function hfCacheHint(): string {
  if (process.env.HF_HOME?.trim()) return process.env.HF_HOME.trim();
  if (process.env.MODELS_DIR?.trim()) {
    return join(process.env.MODELS_DIR.trim(), "hf");
  }
  return join(homedir(), ".cache", "huggingface");
}

export function resolveSglangMaxModelLenDetailed(
  env: NodeJS.ProcessEnv = process.env,
  caps?: MachineCapabilities,
  _desired?: number | null,
  modelId?: string,
): WorkerContextResolution {
  const c = caps ?? detectMachineCapabilities();
  const hasEnv = !!(
    env.SGLANG_MAX_MODEL_LEN?.trim() ||
    env.SGLANG_CONTEXT_LENGTH?.trim() ||
    env.VLLM_MAX_MODEL_LEN?.trim() ||
    env.LLAMA_CTX?.trim()
  );
  const modelRecommendedContext =
    modelId && !hasEnv
      ? getModelNativeLimits(modelId).nativeContext
      : null;
  return resolveWorkerContext({
    desired: null,
    env,
    vramMaxGb: c.vramMaxGb,
    runtime: "sglang",
    applyVramCeiling: true,
    modelRecommendedContext,
    // One ceiling with the API (shared/served-context.ts). Only a Manthan launch context is
    // weighed against the capacity table: the repo-wide SGLANG_MAX_MODEL_LEN is not one.
    measuredCeiling: modelId
      ? workerServedCeiling(modelId, c, env, String(launchContextFromEnv(env, "sglang") ?? ""), env.SGLANG_TP || env.SGLANG_TENSOR_PARALLEL)
      : null,
  });
}

export async function waitForSglangReady(
  url: string,
  child: Subprocess,
  timeoutMs = Number(process.env.SGLANG_READY_TIMEOUT_MS || 3_600_000) ||
    3_600_000,
): Promise<void> {
  const start = Date.now();
  let exited: number | null = child.exitCode;
  void child.exited.then((code) => {
    exited = code;
  });
  let lastLog = 0;
  const timeoutSec = Math.floor(timeoutMs / 1000);
  // Do NOT poll /health - it runs a generate and can freeze detokenizer heartbeats.
  while (Date.now() - start < timeoutMs) {
    if (exited != null) {
      throw new Error(`SGLang exited early (code=${exited}) before ready`);
    }
    try {
      const models = await fetch(`${url}/v1/models`, {
        signal: AbortSignal.timeout(4000),
      });
      if (models.ok) {
        const body = (await models.json().catch(() => null)) as {
          data?: Array<{ id?: string }>;
        } | null;
        const modelId = body?.data?.[0]?.id || "default";
        const chat = await fetch(`${url}/v1/chat/completions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(120_000),
          body: JSON.stringify({
            model: modelId,
            messages: [{ role: "user", content: "ping" }],
            max_tokens: 1,
            temperature: 0,
            stream: false,
          }),
        });
        if (chat.ok) return;
      }
    } catch {
      // keep polling
    }
    const elapsed = Math.floor((Date.now() - start) / 1000);
    if (elapsed - lastLog >= 30) {
      lastLog = elapsed;
      console.log(
        `[sglang] waiting for ready (${elapsed}s / ${timeoutSec}s) at ${url}`,
      );
      void reportFleetBootEvent(
        "sglang",
        `SGLang loading · ${elapsed}s / ${timeoutSec}s (FlashInfer compile + model warm-up)`,
      );
    }
    await Bun.sleep(3000);
  }
  throw new Error(
    `SGLang not ready within ${timeoutSec}s at ${url}. ` +
      `Check HF download / VRAM / SGLANG_EXTRA_ARGS.`,
  );
}

/** π0.5 is ready when the diffusion action API answers. Do not send a chat completion. */
export async function waitForPi05Ready(
  url: string,
  child: Subprocess,
  timeoutMs = Number(process.env.PI05_READY_TIMEOUT_MS || 3_600_000) ||
    3_600_000,
): Promise<void> {
  const start = Date.now();
  let exited: number | null = child.exitCode;
  void child.exited.then((code) => {
    exited = code;
  });
  const timeoutSec = Math.floor(timeoutMs / 1000);
  while (Date.now() - start < timeoutMs) {
    if (exited != null) {
      throw new Error(`π0.5 exited early (code=${exited}) before ready`);
    }
    try {
      const meta = await fetch(`${url}/v1/actions/metadata`, {
        signal: AbortSignal.timeout(4000),
      });
      if (meta.ok) return;
    } catch {
      // keep polling
    }
    await Bun.sleep(3000);
  }
  throw new Error(
    `π0.5 not ready within ${timeoutSec}s at ${url}. Check HF download / VRAM.`,
  );
}

/**
 * Spawn SGLang OpenAI server; return ManagedRuntime (llamaUrl = OpenAI base).
 */
export async function ensureSglangFullRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  const caps = detectMachineCapabilities();
  if (!caps.nvidiaVisible || !caps.cudaAvailable) {
    throw new Error(
      "ensureSglangFullRuntime requires NVIDIA GPU (nvidia-smi). " +
        "Set MANTHAN_RUNTIME=vllm or llamacpp to force another runtime.",
    );
  }

  const { modelId, sglang: preset } = resolveSglangPreset(modelInput);
  if (isMinimaxM27Model(modelId) && caps.gpus.length < MINIMAX_M27_MIN_GPUS) {
    throw new Error(
      `MODEL=minimax-m2.7 needs ≥${MINIMAX_M27_MIN_GPUS} GPUs (tensor parallel); ` +
        `saw ${caps.gpus.length}. Use g4-standard-96 (2×96GB) or set SGLANG_TP.`,
    );
  }
  const hfRepo = resolveSglangHfRepo(preset.hfRepo);
  const sglang = { ...preset, hfRepo };
  const port = await allocatePort(SGLANG_PORT_BASE);
  const host = SGLANG_HOST === "0.0.0.0" ? "127.0.0.1" : SGLANG_HOST;
  const llamaUrl = `http://${host}:${port}`;
  const ctxRes = applySglangContextCap(
    modelId,
    resolveSglangMaxModelLenDetailed(process.env, caps, null, modelId),
  );
  // Never serve less than the launch asked for: refuse loudly instead.
  const shortfall = launchContextShortfall(modelId, ctxRes, process.env, "sglang");
  if (shortfall) {
    console.error(`[sglang] ${shortfall}`);
    await reportFleetBootEvent("model", shortfall, { level: "error", detail: { stage: "kv_alloc" } }).catch(() => {});
    throw new Error(shortfall);
  }
  const maxModelLen = ctxRes.effective;
  const nativeLimits = getModelNativeLimits(modelId);
  if (!process.env.LLAMA_MAX_TOKENS?.trim()) {
    process.env.LLAMA_MAX_TOKENS = String(
      maxOutputForContext(modelId, maxModelLen),
    );
  }
  if (ctxRes.source === "model_native") {
    console.log(
      `[sglang] auto max-model-len=${maxModelLen}` +
        ` · official native=${nativeLimits.nativeContext.toLocaleString()}` +
        ` · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        (ctxRes.clamped ? ` (${ctxRes.clamp_reason})` : ""),
    );
  } else if (ctxRes.clamped) {
    console.warn(`[sglang] ${ctxRes.clamp_reason}`);
  } else {
    console.log(
      `[sglang] max-model-len=${maxModelLen} · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        ` · source=${ctxRes.source}`,
    );
  }

  const tpPlan = resolveSglangTensorParallel(modelId, caps.gpus.length);
  const actions = sglang.kind === "actions";
  const launch = actions
    ? resolvePi05Launch(resolveSglangLaunch().cmd[0] || "python3")
    : resolveSglangLaunch();
  const args = actions
    ? buildPi05ServeArgs({
        hfRepo: sglang.hfRepo,
        port,
        host,
      })
    : buildSglangServeArgs({
    hfRepo: sglang.hfRepo,
    port,
    host,
    maxModelLen,
    servedModelName: sglang.servedModelName || modelId,
    extraArgs: sglang.extraArgs,
    toolParser: sglang.toolParser,
    reasoningParser: sglang.reasoningParser,
    chatTemplateKwargs: sglang.chatTemplateKwargs,
    modelId,
    gpuCount: caps.gpus.length,
  });

  console.log(`[sglang] 1/2 resolve launch`);
  console.log(`  cmd:   ${launch.label}`);
  console.log(
    `  model: ${sglang.hfRepo} (served as ${sglang.servedModelName || modelId})`,
  );
  console.log(`  url:   ${llamaUrl}`);
  console.log(`  context-length: ${maxModelLen}`);
  console.log(
    `  tp: ${tpPlan.tp}` +
      (tpPlan.ep != null ? ` ep: ${tpPlan.ep}` : "") +
      ` (gpus=${caps.gpus.length})`,
  );
  console.log(
    `  cuda-graph: ${resolveSglangCudaGraphMode(process.env, sglang.extraArgs || [])}`,
  );
  console.log(`  HF cache: ${hfCacheHint()}`);
  if (sglang.minSglang) {
    console.log(`  note: requires SGLang ≥${sglang.minSglang}`);
  }

  console.log(`[sglang] 2/2 starting OpenAI API server`);
  void reportFleetBootEvent(
    "sglang",
    `Starting SGLang server for ${sglang.hfRepo}`,
  );
  const venvBin = defaultSglangVenvBin();
  const pathNow = process.env.PATH || "";
  const baseEnv: NodeJS.ProcessEnv = {
    ...process.env,
    PATH: pathNow.split(":").includes(venvBin)
      ? pathNow
      : `${venvBin}:${pathNow}`,
    ...(process.env.MODELS_DIR
      ? {
          HF_HOME:
            process.env.HF_HOME || join(process.env.MODELS_DIR, "hf"),
        }
      : {}),
  };
  let childEnv: NodeJS.ProcessEnv = actions
    ? withPi05NvrtcLibraryPath(baseEnv, defaultSglangVenvRoot())
    : baseEnv;
  if (actions && childEnv.LD_LIBRARY_PATH?.includes("nvidia/cu13")) {
    console.log(`  libnvrtc: ${childEnv.LD_LIBRARY_PATH.split(":")[0]}`);
  } else if (actions) {
    console.warn(
      "[sglang] pi05: libnvrtc.so.13 not under the SGLang venv; sgl_kernel will fail to load",
    );
  }
  for (const [k, v] of Object.entries(sglang.env || {})) {
    if (childEnv[k] === undefined || childEnv[k] === "") childEnv[k] = v;
  }
  // Model-neutral, env only, args untouched (30 Nov 2026): prebuilt FlashInfer
  // kernels into the managed venv (MANTHAN_FLASHINFER_PRECOMPILED=0 disables) and every compile cache
  // under this machine's GPU cache root (MANTHAN_GPU_CACHE=0 disables). pi05 (actions) is unchanged.
  let gpuCache: ReturnType<typeof prepareGpuCache> = null;
  let cacheFacts: EngineCacheFacts | null = null;
  let flashinferPrecompiled = false;
  if (!actions) {
    const venvPython = join(venvBin, "python");
    if (existsSync(venvPython) && (launch.cmd[0] || "").startsWith(venvBin)) {
      const fi = await ensureFlashinferPrecompiled(venvPython, { env: childEnv });
      flashinferPrecompiled = fi.status === "installed" || fi.status === "present";
    }
    // Host and runtime facts first, so caches built for another GPU,
    // driver, CUDA, torch or engine version are discarded before the engine starts.
    if (!gpuCacheDisabled(childEnv)) cacheFacts = probeCacheFacts({ engine: "sglang", modelId, modelRevision: revisionFromArgs(args) || undefined, argv: args, pythonBin: join(venvBin, "python"), env: childEnv });
    gpuCache = prepareGpuCache("sglang", childEnv, { facts: cacheFacts });
    applyGpuCacheEnv(childEnv, gpuCache);
  }
  // Trusted shared kernel artifacts restored into the engine's working
  // cache root before start. No-op unless MANTHAN_ARTIFACT_CACHE=1; kinds already present locally are
  // left alone; any failure is a miss and the engine compiles as usual. Never blocks the boot.
  const artifactCtx = gpuCache
    ? { engine: "sglang" as const, modelId, modelRevision: revisionFromArgs(args) || undefined, argv: args, pythonBin: join(venvBin, "python"), env: childEnv, root: gpuCache.roots.working, facts: cacheFacts ?? undefined, flashinferPrecompiled }
    : null;
  let artifacts: RestoreSummary | null = null;
  if (artifactCtx) artifacts = await restoreArtifacts(artifactCtx).catch(() => null);

  // Deployment activity (29 Nov 2026): stdio is teed so loading / KV / server lines are reported
  // from SGLang's own log (engine-log-activity.ts); MANTHAN_ENGINE_LOG_ACTIVITY=0 restores inherit.
  // pi05 (actions) keeps inherited stdio: it is not a chat deployment and reports no stages.
  const engineIo = actions ? "inherit" : engineStdio(childEnv);
  const child: Subprocess = Bun.spawn([...launch.cmd, ...args], {
    stdout: engineIo,
    stderr: engineIo,
    env: childEnv,
  });
  if (!actions) teeEngineOutput(child, "sglang", undefined, { kernelCacheWarm: (gpuCache?.evidence.files ?? 0) > 0 });

  const detach = attachLifecycle(child);
  // Measured download bytes for the pinned revision while SGLang fetches the weights.
  const stopDownloadReport = actions ? () => {} : startModelDownloadReporter(sglang.hfRepo, { env: childEnv, revision: revisionFromArgs(args) });
  try {
    if (actions) await waitForPi05Ready(llamaUrl, child);
    else await waitForSglangReady(llamaUrl, child);
    stopDownloadReport();
    if (!actions) await reportSglangServerFacts(llamaUrl);
    if (isQwen35_122bA10bModel(modelId)) {
      ensureLocalQwen35ThinkingBudgetProcessor(process.env);
    }
    void reportFleetBootEvent("sglang", `SGLang ready with ${modelId}`);
    if (!actions) {
      markEngineReady(childEnv);
      gpuCache?.afterReady();
      // Only an admin-marked Manthan reference machine uploads (to quarantine); others return at once.
      // Per-kind outcome logged and recorded for operators; never awaited, never blocks readiness.
      if (artifactCtx) void collectAndReport({ ...artifactCtx, facts: artifacts?.facts });
    }
    console.log(
      `SGLang ready with ${modelId} at ${llamaUrl} - connecting to API`,
    );
    return {
      modelId,
      modelFamily: modelId,
      llamaUrl,
      modelPath: sglang.hfRepo,
      port,
      shardRole: "full",
      parallelSlots: resolveSglangParallelSlots(),
      runtimeKind: "sglang",
      contextN: maxModelLen,
      stop: detach,
      alive: () => child.exitCode === null,
    };
  } catch (err) {
    stopDownloadReport();
    detach({ force: true });
    throw err;
  }
}
