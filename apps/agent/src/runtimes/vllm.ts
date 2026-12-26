/**
 * vLLM full-node ManagedRuntime adapter (OpenAI-compatible URL).
 * No GCP / cloud coupling - spawn local process only.
 */
import { launchContextFromEnv, launchContextShortfall, servedContextCeiling, workerGpuShape } from "../../../../shared/served-context";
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
  reportVllmServerFacts,
  restoreArtifacts,
  startModelDownloadReporter,
  type RestoreSummary,
} from "../extension-ports";
import { revisionFromArgs } from "./engine-args";
import type { EngineCacheFacts } from "../extensions";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus, homedir, totalmem } from "node:os";
import { join } from "node:path";
import type { Subprocess } from "bun";
import {
  killProcessTree,
  sweepInferPoolInference,
} from "../../../../shared/process-kill";
import { keepLlamaEnabled } from "../keep-llama";
import type { ManagedRuntime } from "../runtime";
import {
  detectMachineCapabilities,
  isGptOss120bVllmModel,
  isLagunaS2VllmModel,
  isMinimaxM27Model,
  isNemotronUltraSelfhostModel,
  isMistralSmall4VllmModel,
  isPuzzleVllmModel,
  isQwen3CoderNextVllmModel,
  isQwen3NextThinkingVllmModel,
  isQwen3OmniModel,
  type MachineCapabilities,
} from "../capabilities";
import {
  resolveQwen3OmniVllmPreset,
  buildQwen3OmniSingleGpuStageOverrides,
  omniG4DeployConfigPath,
  omniWantsFullPipeline,
} from "./vllm-omni";
import {
  isLongLaunchContext,
  MIN_WORKER_CONTEXT,
  resolveWorkerContext,
  type WorkerContextResolution,
} from "../../../../shared/worker-context";
import {
  getModelNativeLimits,
  maxOutputForContext,
  measuredContextCeilingForVram,
  recordedContextForGpu,
} from "../../../../shared/model-limits";

const VLLM_HOST = process.env.LLAMA_HOST || "127.0.0.1";
const VLLM_PORT_BASE = Number(process.env.LLAMA_PORT || 8080);

export type VllmPresetConfig = {
  hfRepo: string;
  servedModelName?: string;
  extraArgs?: string[];
  toolParser?: string;
  reasoningParser?: string;
  /** Extra env for the vLLM child (only applied when unset in process.env). */
  env?: Record<string, string>;
  /** Pin / hint for docs + version check. */
  minVllm?: string;
  /**
   * "not_applicable": vLLM disables compilation for this model, so it never writes the `vllm`
   * model compile cache kind; the shared artifact cache neither requests nor collects it
   * (see vllmArtifactNotApplicable). Set only where the pinned vLLM source shows it.
   */
  modelCompileCache?: "not_applicable";
};

/**
 * Artifact kinds the engine never writes for this preset. vLLM 0.34.0 auto-enables breakable CUDA
 * graphs for architectures in DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES (vllm/config/vllm.py,
 * `_maybe_enable_breakable_cudagraph`), which sets CompilationMode.NONE, unless
 * VLLM_USE_BREAKABLE_CUDAGRAPH is present in the environment. With that variable set either way
 * the preset flag no longer proves compilation is off, so the kind is requested as usual.
 */
export function vllmArtifactNotApplicable(
  preset: Pick<VllmPresetConfig, "modelCompileCache">,
  env: Record<string, string | undefined>,
): { vllm: "compilation_disabled" } | undefined {
  if (preset.modelCompileCache !== "not_applicable") return undefined;
  if (env.VLLM_USE_BREAKABLE_CUDAGRAPH !== undefined) return undefined;
  return { vllm: "compilation_disabled" };
}

const LAGUNA_VLLM_FP8 = "poolside/Laguna-XS-2.1-FP8";
const LAGUNA_VLLM_NVFP4 = "poolside/Laguna-XS-2.1-NVFP4";

const LAGUNA_VLLM: VllmPresetConfig = {
  // Runtime may swap to NVFP4 on Blackwell; see selectLagunaVllmHfRepo().
  hfRepo: LAGUNA_VLLM_FP8,
  servedModelName: "laguna-xs-2.1",
  minVllm: "0.22.0",
};

/**
 * Official Qwen3-Next-80B-A3B-Thinking FP8 - G4 vLLM default.
 * Card: `--reasoning-parser deepseek_r1`; reduce max-model-len if OOM
 * (prefers ≥131k when VRAM allows - not on 1×96GB with ~80GB weights).
 * vLLM recipe tools: `--tool-call-parser hermes --enable-auto-tool-choice`.
 * Skip MTP here (OOM risk on one GPU); enable via VLLM_EXTRA_ARGS if needed.
 * FlashInfer attn kept. DeepGEMM OFF on SM120 - vendored DeepGEMM asserts
 * "Unknown SF transformation" on block-scale FP8 (vLLM #47436 / #51884).
 * util 0.85 starves KV (~5GiB). Pin ~15GiB KV so Admin can raise to 64k;
 * override: VLLM_KV_CACHE_MEMORY (bytes). Full pack on 96GB was ~18.8GiB.
 * Default --max-model-len is 64k (`VLLM_MAX_MODEL_LEN`); Admin → Context can raise further.
 */
export const QWEN3_NEXT_THINKING_KV_CACHE_MEMORY = 16_106_127_360; // 15 GiB

export const QWEN3_NEXT_THINKING_VLLM: VllmPresetConfig = {
  hfRepo: "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
  servedModelName: "qwen3-next-80b-a3b-thinking",
  minVllm: "0.11.0",
  toolParser: "hermes",
  reasoningParser: "deepseek_r1",
  env: {
    VLLM_USE_DEEP_GEMM: "0",
    VLLM_MOE_USE_DEEP_GEMM: "0",
  },
  extraArgs: [
    "--gpu-memory-utilization",
    "0.85",
    "--kv-cache-memory",
    String(QWEN3_NEXT_THINKING_KV_CACHE_MEMORY),
    "--attention-backend",
    "flashinfer",
    "--max-num-batched-tokens",
    "2048",
  ],
};

/**
 * Hugging Face revisions for the GPU recipes that used to follow Hub `main`
 * (shared/model-artifacts.ts records the evidence for each). The SGLang presets use the same.
 */
export const GPT_OSS_120B_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a";
export const QWEN3_CODER_NEXT_FP8_REVISION = "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c";
export const MISTRAL_SMALL_4_NVFP4_REVISION = "45331841b631f4e281df8e959ea3cc9beb84298a";

/**
 * Official Qwen3-Coder-Next FP8 - G4 vLLM (coding-tuned; no thinking parser).
 * Card: vllm>=0.15, `--enable-auto-tool-choice --tool-call-parser qwen3_coder`.
 * 128k on 1×96GB via FP8 KV. Drop `--max-model-len` only if start fails.
 */
export const QWEN3_CODER_NEXT_VLLM: VllmPresetConfig = {
  hfRepo: "Qwen/Qwen3-Coder-Next-FP8",
  servedModelName: "qwen3-coder-next",
  minVllm: "0.15.0",
  toolParser: "qwen3_coder",
  // Same SM120 DeepGEMM SF-layout crash as Thinking FP8.
  env: {
    VLLM_USE_DEEP_GEMM: "0",
    VLLM_MOE_USE_DEEP_GEMM: "0",
  },
  extraArgs: [
    // Hub main since 3 Feb 2026 (before this recipe existed): the bytes it has always
    // loaded. Not a certification (no run yet). Evidence: shared/model-artifacts.ts.
    "--revision",
    QWEN3_CODER_NEXT_FP8_REVISION,
    "--gpu-memory-utilization",
    "0.90",
    "--kv-cache-dtype",
    "fp8",
    "--attention-backend",
    "flashinfer",
  ],
};

/** NVIDIA Puzzle 75B-A9B NVFP4 - Blackwell G4. Not for Mac llama.cpp. */
export const PUZZLE_VLLM: VllmPresetConfig = {
  hfRepo: "nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
  servedModelName: "puzzle-75b-a9b",
  minVllm: "0.20.0",
  toolParser: "qwen3_coder",
  reasoningParser: "nemotron_v3",
  extraArgs: [
    "--enable-expert-parallel",
    "--async-scheduling",
    "--mamba-backend",
    "flashinfer",
    "--mamba_ssm_cache_dtype",
    "float16",
    "--enable-mamba-cache-stochastic-rounding",
    "--mamba-cache-philox-rounds",
    "5",
    // 1×96GB: weights ~50GiB. Default util 0.9 + 64k ctx + MTP OOM'd FlashInfer
    // fused_moe autotune (~400MB free). Leave headroom; MTP via VLLM_EXTRA_ARGS.
    "--gpu-memory-utilization",
    "0.70",
    "--max-num-batched-tokens",
    "2048",
  ],
};

/**
 * Mistral Small 4 119B-A6.5B NVFP4 (MoE, ~6.5B active) - G4 vLLM / 1×96GB Blackwell.
 * HF: mistralai/Mistral-Small-4-119B-2603-NVFP4 (~66-72GB). Unifies instruct /
 * reasoning / coding; multimodal; Apache 2.0. Needs vLLM ≥0.20 (mistral parsers).
 * Full 256k wants multi-GPU; on one 96GB card keep context capped (see
 * applyMistralSmall4ContextCap). Not for Mac llama.cpp.
 * Set MODEL=mistral-small-4. First boot downloads ~70GB HF weights.
 */
export const MISTRAL_SMALL_4_VLLM: VllmPresetConfig = {
  hfRepo: "mistralai/Mistral-Small-4-119B-2603-NVFP4",
  servedModelName: "mistral-small-4",
  minVllm: "0.20.0",
  toolParser: "mistral",
  reasoningParser: "mistral",
  extraArgs: [
    // Hub main 7 Sep - 24 Nov 2026, the commit before main regenerated chat_template.jinja
    // (dated default system prompt). Evidence: shared/model-artifacts.ts.
    "--revision",
    MISTRAL_SMALL_4_NVFP4_REVISION,
    "--tokenizer-mode",
    "mistral",
    "--config-format",
    "mistral",
    "--load-format",
    "mistral",
    "--gpu-memory-utilization",
    "0.78",
    "--max-num-batched-tokens",
    "2048",
    "--attention-backend",
    "flashinfer",
  ],
};

/**
 * MiniMax M2.7 NVFP4 (~131GB) - G4 multi-GPU (TP≥2, e.g. g4-standard-96).
 * HF: nvidia/MiniMax-M2.7-NVFP4 (not NinjaBoffin: that ckpt ships
 * k_proj.k_scale / v_proj.v_scale which vLLM 0.28 packs into QKVParallelLinear
 * and crashes with AttributeError: no attribute 'data'). Context capped to HF max.
 * Single-GPU Laguna path is unchanged; this recipe refuses <2 visible GPUs.
 * Set MODEL=minimax-m2.7. First boot downloads ~131GB HF weights.
 *
 * Dual RTX PRO 6000 is PCIe-only (no NVLink). vLLM's custom all-reduce + P2P
 * hangs or kills WorkerProc during TP init on Blackwell PCIe; match SGLang and
 * disable both (see vLLM #33041 / discuss.vllm.ai/t/2540).
 *
 * No --compilation-config pin: this recipe follows the shared
 * VLLM_CUDAGRAPH_PROFILE (graphs = FULL_DECODE_ONLY) like Laguna, which measured
 * 96 tok/s with graphs + fp8 KV + FlashInfer. FULL_DECODE_ONLY once stalled
 * after weight load here, but capture runs a forward, so that stall was the
 * broken NVFP4 MoE kernel below, not graphs. Pinning NONE cost ~30-40 tok/s
 * single stream. If capture stalls again, re-pin {"cudagraph_mode":"NONE"} here
 * (not in .env - VLLM_COMPILATION_CONFIG is global).
 *
 * SM120 (RTX PRO 6000) root cause vs Laguna: Laguna is 1-GPU and never hits
 * TP-sharded NVFP4 grouped MoE GEMM the same way. MiniMax boots cleanly then
 * Worker_TP0 dies on the first real forward (exit None / CUDA illegal access)
 * when moe_backend=auto picks FlashInfer TRTLLM / CUTLASS FP4 MoE - broken on
 * desktop Blackwell (vLLM #35566, FlashInfer #2577). Pin Marlin W4A16 MoE
 * (known-good on 2× RTX PRO 6000). Override later with VLLM_MOE_BACKEND if a
 * fixed flashinfer_cutlass / compute_120f stack lands.
 *
 * Kernel warmup is on (no VLLM_WARMUP=0): it was disabled only while a bad MoE
 * backend could kill the engine mid-warmup. With marlin stable it pays for the
 * FlashInfer JIT up front instead of charging the first real request, which was
 * showing as 15-30s TTFT outliers.
 */
export const MINIMAX_M27_VLLM: VllmPresetConfig = {
  hfRepo: "nvidia/MiniMax-M2.7-NVFP4",
  servedModelName: "minimax-m2.7",
  minVllm: "0.20.0",
  toolParser: "minimax_m2",
  // Official vLLM M2.7 recipe uses minimax_m2 (separate reasoning/content).
  // append_think + thinking_token_budget left playground with empty content
  // (1 completion token) after the boot warning about reasoning_start/end_str.
  reasoningParser: "minimax_m2",
  env: {
    // Do not let FI MoE FP4 auto-select TRTLLM (SM90/100) on SM120.
    VLLM_USE_FLASHINFER_MOE_FP4: "0",
    CUDA_DEVICE_ORDER: "PCI_BUS_ID",
    NCCL_IB_DISABLE: "1",
    // Keep P2P off. Enabling NCCL P2P (NCCL_P2P_DISABLE=0) was a no-op for
    // decode tok/s (68 vs 67-70) and later deadlocked a fresh pod at worker
    // init: 985MiB / 100% util / ~101W with Marlin correctly selected and no
    // weight load. Custom all-reduce stays disabled separately.
    NCCL_P2P_DISABLE: "1",
    VLLM_WORKER_MULTIPROC_METHOD: "spawn",
  },
  extraArgs: [
    "--quantization",
    "modelopt_fp4",
    "--gpu-memory-utilization",
    "0.92",
    // vLLM 0.28 rejects fp8_e5m2 for any quantized checkpoint (incl. ModelOpt
    // NVFP4) with "fp8_e5m2 kv-cache is not supported with fp8 checkpoints".
    // Use fp8 (e4m3) like Laguna/Puzzle; Blackwell supports it.
    "--kv-cache-dtype",
    "fp8",
    // marlin is the safe fallback but W4A16: it dequants FP4 weights to 16-bit,
    // so vLLM logs "GPU does not have native support for FP4" and prefill pays
    // for it. Decode is fine (~68 tok/s); TTFT is what this costs.
    //
    // Trying flashinfer_cutlass. An earlier 2026-09-12 attempt looked like a
    // worker-init deadlock (985MiB, GPU 100% at idle power, empty JIT cache)
    // and was killed at 20min - but a later good boot showed ~1050s of exactly
    // that state before the first safetensors shard is even read, so that test
    // proved nothing. Judge this by markers, not the clock: it is progressing
    // once "Loading safetensors checkpoint shards" / "Loading weights took"
    // appear. Roll back with VLLM_MOE_BACKEND=marlin (no rebuild).
    // Upstream context: vLLM #35566, FlashInfer #2577.
    "--moe-backend",
    "flashinfer_cutlass",
    "--attention-backend",
    "flashinfer",
    "--max-num-batched-tokens",
    "8192",
    "--disable-custom-all-reduce",
  ],
};

/**
 * OpenAI gpt-oss-120b (MXFP4 MoE) - G4 fleet default / 1×96GB Blackwell.
 * Official: ~61GB weights, `--tool-call-parser openai --enable-auto-tool-choice`.
 * Reasoning: `--reasoning-parser openai_gptoss` (vLLM ≥0.13; override via
 * VLLM_REASONING_PARSER if your build lists `GptOss` instead).
 * Harmony chat template is built into the checkpoint. Not for Mac llama.cpp.
 * Set MODEL=gpt-oss-120b. First boot downloads ~60GB+ HF weights.
 */
export const GPT_OSS_120B_VLLM: VllmPresetConfig = {
  hfRepo: "openai/gpt-oss-120b",
  servedModelName: "gpt-oss-120b",
  minVllm: "0.13.0",
  toolParser: "openai",
  reasoningParser: "openai_gptoss",
  extraArgs: [
    // Hub main since 26 Aug 2025: every recorded run (21 Aug - 26 Nov 2026) loaded it.
    // Evidence: shared/model-artifacts.ts.
    "--revision",
    GPT_OSS_120B_REVISION,
    "--gpu-memory-utilization",
    "0.90",
    "--attention-backend",
    "flashinfer",
    "--max-num-batched-tokens",
    "2048",
  ],
};

/**
 * Poolside Laguna S 2.1 NVFP4 (~118B-A8B) - G4 opt-in / 1×96GB Blackwell.
 * Pin: July 22 2026 spinquantless export `07614121b3` (~71.9 GB / 15 shards,
 * 256K, looping fixes vs July 21). Hub `main` (Aug fused-MoE ignore) is
 * ~99.7GB / 92.8 GiB and OOM-kills 1× RTX PRO 6000.
 * Parsers: poolside_v1. Card: vLLM ≥0.25. Override: VLLM_HF_REPO.
 * Not for Mac llama.cpp. SGLang stays INT4 (NVFP4 fused-MoE NaNs).
 */
export const LAGUNA_S_21_NVFP4_REVISION =
  "07614121b31898586430f189d27a25a0be310843";


export const LAGUNA_S_21_NVFP4_VLLM: VllmPresetConfig = {
  hfRepo: "poolside/Laguna-S-2.1-NVFP4",
  servedModelName: "laguna-s-2.1",
  minVllm: "0.25.0",
  toolParser: "poolside_v1",
  reasoningParser: "poolside_v1",
  // This pinned TRITON_ATTN after a boot crashed in profile_run on
  // flashinfer_xqa_batch_decode_with_kv_cache, read at the time as the pip wheel
  // shipping without that Blackwell kernel. It ships it: XQA is JIT compiled, and
  // nvcc was missing from PATH, so has_flashinfer() was False and nothing FlashInfer
  // could build. With nvcc found, FLASHINFER boots clean and Triton is the expensive
  // one - it JITs kernel_unified_attention mid-request. Measured 2026-09-04 on
  // 1x96GB Blackwell: TTFT median 6.3s -> 1.5s (70-110s outliers gone), long-generation
  // decode 74.8/77.8 -> 96.1 tok/s.
  // MAX_JOBS / NVCC_THREADS are not pinned here: FlashInfer's JIT parallelism is a
  // property of the host, not the model, and resolveKernelCompileJobs() sizes it.
  env: {
    VLLM_WORKER_MULTIPROC_METHOD: "spawn",
    VLLM_ATTENTION_BACKEND: "FLASHINFER",
  },
  extraArgs: [
    "--revision",
    LAGUNA_S_21_NVFP4_REVISION,
    // Was 0.82, chosen when the worry was that KV profiling needed a few GiB
    // spare. vLLM has profiled CUDA-graph memory itself since v0.21 and proved
    // it on the 2026-09-04 boot (0.34 GiB actual against 0.39 estimated), so
    // that margin just stranded ~16 GiB: KV got the 7.21 GiB left over and vLLM
    // reported `Maximum concurrency for 262,144 tokens per request: 1.01x`.
    // One full-context request could be resident while Claude Code keeps a
    // parent, a subagent and the Bash classifier in flight against four slots.
    //
    // Deliberately a fraction and not a pinned --kv-cache-memory: KV stays the
    // remainder after vLLM measures weights, activation peak and graphs, so a
    // heavier checkpoint or a different card resizes it instead of failing to
    // boot. On the measured 94.97 GiB / 71.0 GiB non-KV box this leaves KV
    // ~17 GiB (past 2.5x concurrency) and ~6.6 GiB of the card untouched as
    // insurance against under-measured spikes. Escape hatch stays
    // VLLM_KV_CACHE_MEMORY (bytes) for a one-off override.
    "--gpu-memory-utilization",
    "0.93",
    // The 256k ceiling below was always costed at FP8 KV (~6 GiB vs ~12 at
    // BF16) but the flag was never passed, so the engine ran BF16 against
    // ~67 GiB of weights inside a 0.82 budget. Passing it reclaims ~6 GiB,
    // which is what pays for FULL_DECODE_ONLY graph capture.
    "--kv-cache-dtype",
    "fp8",
    "--attention-backend",
    "FLASHINFER",
  ],
};

/** One-GPU NVFP4 Puzzle: hybrid Mamba KV + 50GiB weights. Override: VLLM_MAX_MODEL_LEN. */
export const PUZZLE_SINGLE_GPU_CTX_CAP = 32_768;
/** Mistral Small 4 NVFP4 (~70GB) on 1×96GB - keep KV headroom; raise via VLLM_MAX_MODEL_LEN. */
export const MISTRAL_SMALL_4_SINGLE_GPU_CTX_CAP = 65_536;
/** MiniMax M2.7 NVFP4 on ≥2×96GB. Target default 256k; HF max_position_embeddings is 196608. */
export const MINIMAX_M27_DEFAULT_CTX = 262_144;
/** nvidia/MiniMax-M2.7-NVFP4 `max_position_embeddings` - hard engine ceiling. */
export const MINIMAX_M27_HF_CTX_CAP = 196_608;
/** @deprecated use MINIMAX_M27_HF_CTX_CAP - kept for call sites / tests. */
export const MINIMAX_M27_MULTI_GPU_CTX_CAP = MINIMAX_M27_HF_CTX_CAP;
export const MINIMAX_M27_MIN_GPUS = 2;

/** Same 128k window as Qwen3.5-122B on 1×96GB (FP8 KV). */
export const QWEN3_CODER_NEXT_SINGLE_GPU_CTX_CAP = 131_072;

/** Thinking card prefers ≥131k; recipe ceiling / default spawn 64k (15GiB KV). Override via Admin → Context or VLLM_MAX_MODEL_LEN. */
export const QWEN3_NEXT_THINKING_SINGLE_GPU_CTX_CAP = 65_536;

/** gpt-oss-120b MXFP4 (~61GB) on 1×96GB - default 64k; raise VLLM_MAX_MODEL_LEN when KV allows. */
export const GPT_OSS_120B_SINGLE_GPU_CTX_CAP = 65_536;

/**
 * Qwen3-Omni Instruct on 1×96GB: Thinker + Talker + Code2Wav share one card.
 * HF BF16 table is ~79-89GB at short context; 32k KV + 0.90 util OOMs StageEngineCore.
 * Override only via VLLM_OMNI_MAX_MODEL_LEN (shared VLLM_MAX_MODEL_LEN is for other recipes).
 */
export const QWEN3_OMNI_SINGLE_GPU_CTX_CAP = 8_192;

/**
 * Laguna S NVFP4 (~72GB) on 1×96GB - default and hard ceiling 256k (FP8 KV).
 *
 * Hybrid attention: `layer_types` repeats one `full_attention` then three
 * `sliding_attention` (window 512), so only 12 of 48 layers grow with context.
 * At BF16 KV that is 12 × 8 kv-heads × 128 head-dim × 2 (K+V) × 2 bytes =
 * 48 KiB/token, so ~12 GiB at 256k against ~67 GiB of weights. The recipe now
 * passes `--kv-cache-dtype fp8` and halves that to ~6 GiB; the freed headroom
 * is what funds CUDA-graph capture. Override with VLLM_KV_CACHE_DTYPE=auto.
 * The earlier 128k ceiling assumed 48 dense layers, which would be 48 GiB.
 *
 * The OOM on record is the Hub `main` fused-MoE weights (~99.7GB / 92.8 GiB),
 * which do not fit at any context - not a 256k KV failure on the pinned NVFP4
 * revision. 1M (`max_position_embeddings`) is still out of reach: ~48 GiB KV.
 */
export const LAGUNA_S_21_SINGLE_GPU_CTX_CAP = 262_144;

function applySingleGpuCtxCap(
  match: boolean,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv,
  cap: number,
  reason: string,
): WorkerContextResolution {
  if (!match) return ctxRes;
  const explicit = Number(env.VLLM_MAX_MODEL_LEN?.trim());
  if (Number.isFinite(explicit) && explicit >= 2048) return ctxRes;
  if (ctxRes.effective <= cap) return ctxRes;
  return {
    ...ctxRes,
    effective: cap,
    clamped: true,
    clamp_reason: reason,
  };
}

export function applyPuzzleContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applySingleGpuCtxCap(
    isPuzzleVllmModel(modelId),
    ctxRes,
    env,
    PUZZLE_SINGLE_GPU_CTX_CAP,
    `Puzzle NVFP4 (~50GiB) caps --max-model-len at ${PUZZLE_SINGLE_GPU_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; Mamba KV + FlashInfer autotune OOM'd at 64k/0.9 util).`,
  );
}

export function applyMistralSmall4ContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applySingleGpuCtxCap(
    isMistralSmall4VllmModel(modelId),
    ctxRes,
    env,
    MISTRAL_SMALL_4_SINGLE_GPU_CTX_CAP,
    `Mistral Small 4 NVFP4 (~70GB) caps --max-model-len at ${MISTRAL_SMALL_4_SINGLE_GPU_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; full 256k needs multi-GPU / more VRAM).`,
  );
}

export function applyMinimaxM27ContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  _env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isMinimaxM27Model(modelId)) return ctxRes;
  const hardCap = MINIMAX_M27_HF_CTX_CAP;
  const defaultCtx = MINIMAX_M27_DEFAULT_CTX;
  // Default 256k target (clamped to HF 196608). Do not inherit global
  // VLLM_MAX_MODEL_LEN (Laguna / Qwen knobs). Admin → Context still wins, and so does a
  // Manthan launch context (MANTHAN_CONTEXT_LIMIT beside VLLM_MAX_MODEL_LEN).
  if (ctxRes.source !== "admin" && launchContextFromEnv(_env, "vllm") == null) {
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
      `MiniMax M2.7 NVFP4 caps --max-model-len at ${hardCap} ` +
      `(HF max_position_embeddings; requested ${ctxRes.requested}).`,
  };
}

export function applyQwen3CoderNextContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applySingleGpuCtxCap(
    isQwen3CoderNextVllmModel(modelId),
    ctxRes,
    env,
    QWEN3_CODER_NEXT_SINGLE_GPU_CTX_CAP,
    `Qwen3-Coder-Next FP8 caps --max-model-len at ${QWEN3_CODER_NEXT_SINGLE_GPU_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise VLLM_MAX_MODEL_LEN when KV allows).`,
  );
}

export function applyQwen3NextThinkingContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applySingleGpuCtxCap(
    isQwen3NextThinkingVllmModel(modelId),
    ctxRes,
    env,
    QWEN3_NEXT_THINKING_SINGLE_GPU_CTX_CAP,
    `Qwen3-Next-Thinking FP8 (~80GB) caps --max-model-len at ${QWEN3_NEXT_THINKING_SINGLE_GPU_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise VLLM_MAX_MODEL_LEN when VRAM allows - card prefers ≥131k).`,
  );
}

export function applyGptOss120bContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  return applySingleGpuCtxCap(
    isGptOss120bVllmModel(modelId),
    ctxRes,
    env,
    GPT_OSS_120B_SINGLE_GPU_CTX_CAP,
    `gpt-oss-120b MXFP4 (~61GB) caps --max-model-len at ${GPT_OSS_120B_SINGLE_GPU_CTX_CAP} on one GPU ` +
      `(requested ${ctxRes.requested}; raise VLLM_MAX_MODEL_LEN when KV allows).`,
  );
}

export function applyLagunaS21ContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  _env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isLagunaS2VllmModel(modelId)) return ctxRes;
  const cap = LAGUNA_S_21_SINGLE_GPU_CTX_CAP;
  // Default 128k. Do not inherit LLAMA_CTX / global VLLM_MAX_MODEL_LEN
  // (Mac llama and other-model knobs). Admin target still wins, and so does the context a
  // Manthan launch chose (MANTHAN_CONTEXT_LIMIT beside VLLM_MAX_MODEL_LEN): it was offered to
  // the client, so it is served as chosen, not replaced by this default.
  if (ctxRes.source !== "admin" && launchContextFromEnv(_env, "vllm") == null) {
    const effective = Math.max(
      MIN_WORKER_CONTEXT,
      Math.min(cap, ctxRes.ceiling),
    );
    return {
      ...ctxRes,
      requested: cap,
      effective,
      clamped: effective < cap,
      clamp_reason:
        effective < cap
          ? `Laguna S 2.1 default ${cap.toLocaleString()}; worker capped at ${effective.toLocaleString()} for VRAM`
          : undefined,
    };
  }
  if (ctxRes.effective <= cap) return ctxRes;
  return {
    ...ctxRes,
    effective: cap,
    clamped: true,
    clamp_reason:
      `Laguna S 2.1 NVFP4 (~72GB) caps --max-model-len at ${cap} on one GPU ` +
      `(requested ${ctxRes.requested}).`,
  };
}

export function applyQwen3OmniContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  if (!isQwen3OmniModel(modelId)) return ctxRes;
  const omniCap = Number(env.VLLM_OMNI_MAX_MODEL_LEN?.trim());
  const cap =
    Number.isFinite(omniCap) && omniCap >= 2048
      ? omniCap
      : QWEN3_OMNI_SINGLE_GPU_CTX_CAP;
  // Ignore shared VLLM_MAX_MODEL_LEN (fleet .env often pins 64k for Laguna/Qwen3-Next).
  if (ctxRes.effective <= cap) return ctxRes;
  return {
    ...ctxRes,
    effective: cap,
    clamped: true,
    clamp_reason:
      `Qwen3-Omni multi-stage (thinker+talker+code2wav) caps --max-model-len at ${cap} on one GPU ` +
      `(requested ${ctxRes.requested}; raise via VLLM_OMNI_MAX_MODEL_LEN).`,
  };
}

/**
 * Certification recipes (pending; research doc section 3). Each is keyed by its exact
 * Manthan id, pins the Hugging Face revision it was planned against, and carries its
 * own parsers and context cap. None is reachable from another model's id, and none
 * changes the Mac llama.cpp / MLX path of the same id (vLLM only with MANTHAN_RUNTIME=vllm).
 * Nemotron 3.5 Super VL boots in its own vLLM 0.34 venv (shared/vllm-engine-pins.ts);
 * the others run on the fleet default vLLM 0.28, which registers their architectures.
 */
export const CERT_VLLM_PRESETS: Record<string, VllmPresetConfig & { ctxCap: number }> = {
  // L4 24GB (Ada). MXFP4 MoE, ~13GB weights. Harmony template ships in the checkpoint.
  "gpt-oss-20b": {
    hfRepo: "openai/gpt-oss-20b",
    servedModelName: "gpt-oss-20b",
    minVllm: "0.13.0",
    toolParser: "openai",
    reasoningParser: "openai_gptoss",
    ctxCap: 32_768,
    extraArgs: ["--revision", "6cee5e81ee83917806bbde320786a8fb61efebee", "--gpu-memory-utilization", "0.90"],
  },
  // L4 24GB. Official QAT W4A16 compressed-tensors, ~10.3GB.
  "gemma-4-12b": {
    hfRepo: "google/gemma-4-12B-it-qat-w4a16-ct",
    servedModelName: "gemma-4-12b",
    minVllm: "0.28.0",
    toolParser: "gemma4",
    reasoningParser: "gemma4",
    ctxCap: 32_768,
    extraArgs: ["--revision", "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee", "--gpu-memory-utilization", "0.90"],
  },
  // 1x96GB Blackwell. Official FP8, ~30.9GB.
  "qwen3.8-27b": {
    hfRepo: "Qwen/Qwen3.8-27B-FP8",
    servedModelName: "qwen3.8-27b",
    minVllm: "0.28.0",
    toolParser: "qwen3_coder",
    reasoningParser: "qwen3",
    ctxCap: 131_072,
    extraArgs: [
      "--revision", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
      "--gpu-memory-utilization", "0.90",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // 1x96GB Blackwell. Official FP8 MoE, ~37.5GB.
  "qwen3.6-35b-a3b": {
    hfRepo: "Qwen/Qwen3.6-35B-A3B-FP8",
    servedModelName: "qwen3.6-35b-a3b",
    minVllm: "0.28.0",
    toolParser: "qwen3_coder",
    reasoningParser: "qwen3",
    ctxCap: 131_072,
    extraArgs: [
      "--revision", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
      "--gpu-memory-utilization", "0.90",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // 1x96GB Blackwell. BF16 MoE, ~51.6GB.
  "gemma-4-26b-a4b": {
    hfRepo: "google/gemma-4-26B-A4B-it",
    servedModelName: "gemma-4-26b-a4b",
    minVllm: "0.28.0",
    toolParser: "gemma4",
    reasoningParser: "gemma4",
    ctxCap: 65_536,
    extraArgs: [
      "--revision", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
      "--gpu-memory-utilization", "0.90",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // Gemma 4 31B dense, BF16 (~58.3 GiB incl. the vision tower). Sized on 1x 96 GB
  // (RTX PRO 6000): default 131,072; 262,144 (native) is selectable where the capacity table
  // says it fits (shared/context-capacity.ts, estimate). Same parsers and fleet vLLM 0.28 as
  // gemma-4-26b-a4b (the vLLM Gemma 4 recipe needs >= 0.19.1, recipes.vllm.ai/Google/gemma-4-31B-it).
  // BF16 KV: no FP8 KV until a boot shows the 512-wide global heads run with it.
  "gemma-4-31b-bf16": {
    hfRepo: "google/gemma-4-31B-it",
    servedModelName: "gemma-4-31b-bf16",
    minVllm: "0.28.0",
    toolParser: "gemma4",
    reasoningParser: "gemma4",
    ctxCap: 131_072,
    extraArgs: [
      "--revision", "842da3794eaa0b77d5f08bae87a17459d91ff475",
      "--gpu-memory-utilization", "0.92",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // Gemma 4 31B, RedHatAI FP8-dynamic (~31 GiB). Sized on 1x 48 GB FP8 card (L40S, Ada):
  // 32,768 as on the card's own serve line (--max-model-len 32768, util 0.90). Needs FP8
  // tensor cores (Ada / Hopper / Blackwell); not offered on A6000 / A100.
  "gemma-4-31b-fp8": {
    hfRepo: "RedHatAI/gemma-4-31B-it-FP8-dynamic",
    servedModelName: "gemma-4-31b-fp8",
    minVllm: "0.28.0",
    toolParser: "gemma4",
    reasoningParser: "gemma4",
    ctxCap: 32_768,
    extraArgs: [
      "--revision", "d4ab4f579dd3516f97d8a6a4c98d0653480bad15",
      "--gpu-memory-utilization", "0.90",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // 1x96GB Blackwell. NVFP4 hybrid Mamba MoE, ~75GB: fp8 KV and a short context.
  "nemotron-3.5-super-vl": {
    hfRepo: "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
    servedModelName: "nemotron-3.5-super-vl",
    minVllm: "0.34.0",
    toolParser: "qwen3_coder",
    reasoningParser: "nemotron_v3",
    ctxCap: 32_768,
    extraArgs: [
      "--revision", "ae1368329b1fc76b71534c5d04b87b35d9cc6e15",
      "--async-scheduling",
      "--kv-cache-dtype", "fp8",
      "--mamba_ssm_cache_dtype", "float16",
      "--gpu-memory-utilization", "0.92",
      "--max-num-batched-tokens", "2048",
    ],
  },
  // 1x B300 288GB, TP 1. RedHatAI NVFP4 (~198GB), own vLLM 0.34 venv (CUDA 13 host).
  // MTP stays OFF: no --speculative-config (vLLM #69154, MTP + prefix caching degenerates
  // on 0.34.0). `--no-enable-flashinfer-autotune` is the 0.34 spelling (BooleanOptionalAction
  // on KernelConfig.enable_flashinfer_autotune); the card runs it the same way.
  "glm-5.3-flash-selfhost": {
    hfRepo: "RedHatAI/GLM-5.3-Flash-NVFP4",
    servedModelName: "glm-5.3-flash-selfhost",
    minVllm: "0.34.0",
    toolParser: "glm47",
    reasoningParser: "glm47",
    // Not a 32K cap: the launcher always writes VLLM_MAX_MODEL_LEN from the user's choice
    // (clamped to the shape max, shared/model-limits.ts launchShapeMaxContext).
    // This is only the default when nothing set it: the platform cap, which fits 1x B300.
    ctxCap: 262_144,
    // Glm5NextForConditionalGeneration (config.json at the pinned revision) is in vLLM 0.34.0's
    // breakable CUDA graph list, which runs CompilationMode.NONE: no model compile cache.
    modelCompileCache: "not_applicable",
    env: {
      // Load + compile of ~198GB on one GPU outlasts vLLM's 600s engine handshake.
      VLLM_ENGINE_READY_TIMEOUT_S: "3600",
      VLLM_READY_TIMEOUT_MS: "3600000",
    },
    extraArgs: [
      "--revision", "4756632d3fdf88095feaa87974d41354b2afdca4",
      "--tokenizer-mode", "glm5_next",
      "--kv-cache-dtype", "fp8",
      "--no-enable-flashinfer-autotune",
      "--gpu-memory-utilization", "0.92",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // 1x B300 288GB, TP 1. Official FP8 checkpoint with FP4 experts (~167GB incl. the DSpark
  // module), own vLLM 0.34 venv (shared/vllm-engine-pins.ts). Flags follow the vLLM recipe
  // (recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Flash, single-GPU row): deepseek_v4 tokenizer
  // mode and parsers, fp8 KV, block size 256. DSpark/MTP speculative decoding stays OFF
  // (same reason as GLM: not certified with prefix caching). Distinct from the
  // DeepSeek V4.1 Flash id, which has no self-host recipe yet.
  "deepseek-v4-flash-0731-selfhost": {
    hfRepo: "deepseek-ai/DeepSeek-V4-Flash-0731",
    servedModelName: "deepseek-v4-flash-0731-selfhost",
    minVllm: "0.34.0",
    toolParser: "deepseek_v4",
    reasoningParser: "deepseek_v4",
    // Platform cap; the launcher writes VLLM_MAX_MODEL_LEN from the shape-clamped choice.
    ctxCap: 262_144,
    // DeepseekV4ForCausalLM (config.json at the pinned revision) is in vLLM 0.34.0's breakable
    // CUDA graph list, which runs CompilationMode.NONE: no model compile cache.
    modelCompileCache: "not_applicable",
    env: {
      // ~167GB load + compile on one GPU can outlast vLLM's 600s engine handshake.
      VLLM_ENGINE_READY_TIMEOUT_S: "3600",
      VLLM_READY_TIMEOUT_MS: "3600000",
    },
    extraArgs: [
      "--revision", "7872f01b1d1fe23eabc4c98b48bffcef5a386062",
      "--tokenizer-mode", "deepseek_v4",
      "--kv-cache-dtype", "fp8",
      "--block-size", "256",
      "--no-enable-flashinfer-autotune",
      "--gpu-memory-utilization", "0.92",
      "--max-num-batched-tokens", "4096",
    ],
  },
  // 2x B300 288GB, tensor parallel 2. NVIDIA's NVFP4 checkpoint (328 GiB), own vLLM 0.34 venv.
  // Parsers, fp8 KV, expert parallel and 0.90 follow the model card's vLLM command. Changed from
  // it: MTP speculative decoding is off (vLLM #69154, as GLM), and the Mamba state stays fp32 on
  // the default backend because this machine has the memory (fp16 needs stochastic rounding).
  // 1,048,576 is a separate launch choice (shared/worker-context.ts): only the length and
  // vllmLongContextEnv change, everything here stays. NOT YET STARTED on any machine at either size.
  "nemotron-3-ultra-selfhost": {
    hfRepo: "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    servedModelName: "nemotron-3-ultra-selfhost",
    minVllm: "0.34.0",
    toolParser: "qwen3_coder",
    reasoningParser: "nemotron_v3",
    ctxCap: 262_144,
    env: {
      // vLLM downloads 352 GB inside its engine process, so both limits match the 90 minute boot
      // deadline (managed-gpu.ts LARGE_BOOT_DEADLINE_MS) instead of ending the download at 60.
      VLLM_ENGINE_READY_TIMEOUT_S: "5400",
      VLLM_READY_TIMEOUT_MS: "5400000",
    },
    extraArgs: [
      "--revision", "02462641f13d3af838b904f48195b9bb8a1e4ebc",
      // vLLM sizes this hybrid model's cache block to one Mamba state (about 16,600 tokens at TP 2),
      // and without a finer unit a prompt shorter than a block never hits the prefix cache. 16 is
      // vLLM's kernel block, which the block size is always a multiple of; 64 is not a divisor.
      "--prefix-match-unit", "16",
      "--enable-expert-parallel",
      "--kv-cache-dtype", "fp8",
      "--no-enable-flashinfer-autotune",
      "--gpu-memory-utilization", "0.90",
      "--max-num-batched-tokens", "4096",
    ],
  },
};

/** The certification preset for this exact id, or null. */
export function certVllmPreset(modelId: string): (VllmPresetConfig & { ctxCap: number }) | null {
  return CERT_VLLM_PRESETS[modelId.toLowerCase().replace(/-sharded$/i, "")] ?? null;
}

export function applyCertRecipeContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  const p = certVllmPreset(modelId);
  return applySingleGpuCtxCap(
    !!p,
    ctxRes,
    env,
    p?.ctxCap ?? 0,
    `${modelId} caps --max-model-len at ${p?.ctxCap} for its certification recipe ` +
      `(requested ${ctxRes.requested}; raise VLLM_MAX_MODEL_LEN when KV allows).`,
  );
}

export function applyVllmRecipeContextCap(
  modelId: string,
  ctxRes: WorkerContextResolution,
  env: NodeJS.ProcessEnv = process.env,
): WorkerContextResolution {
  ctxRes = applyCertRecipeContextCap(modelId, ctxRes, env);
  return applyLagunaS21ContextCap(
    modelId,
    applyGptOss120bContextCap(
      modelId,
      applyQwen3NextThinkingContextCap(
        modelId,
        applyQwen3CoderNextContextCap(
          modelId,
          applyMistralSmall4ContextCap(
            modelId,
            applyMinimaxM27ContextCap(
              modelId,
              applyQwen3OmniContextCap(
                modelId,
                applyPuzzleContextCap(modelId, ctxRes, env),
                env,
              ),
              env,
            ),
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
 * Pick Laguna HF checkpoint for VRAM.
 * - Blackwell / RTX PRO 6000 → NVFP4 (~26GB) - Spot g4-standard-24
 * - other NVIDIA → FP8 (~40GB)
 * - VLLM_HF_REPO overrides (e.g. BF16 on ≥80GB)
 */
export function selectLagunaVllmHfRepo(
  caps?: MachineCapabilities,
): string {
  const override = process.env.VLLM_HF_REPO?.trim();
  if (override) return override;
  const c = caps ?? detectMachineCapabilities();
  const blob = c.gpus.map((g) => g.name).join(" ").toLowerCase();
  if (/blackwell|rtx pro 6000|rtx.?pro.?6000/.test(blob)) {
    return LAGUNA_VLLM_NVFP4;
  }
  if (c.vramMaxGb > 0 && c.vramMaxGb < 70) {
    return LAGUNA_VLLM_FP8;
  }
  return LAGUNA_VLLM_FP8;
}

/**
 * Final HF repo for a vLLM launch.
 * Laguna XS picks FP8/NVFP4 from GPU; Laguna S keeps its NVFP4 recipe
 * (must not be overwritten by the XS Blackwell picker).
 * VLLM_HF_REPO always wins.
 */
export function resolveVllmHfRepo(
  modelId: string,
  presetHfRepo: string,
  caps?: MachineCapabilities,
): string {
  const override = process.env.VLLM_HF_REPO?.trim();
  if (override) return override;
  if (/^laguna/i.test(modelId) && !isLagunaS2VllmModel(modelId)) {
    return selectLagunaVllmHfRepo(caps);
  }
  return presetHfRepo;
}

export function resolveVllmPreset(
  modelInput: string,
  /** Optional preset.vllm from MODEL_PRESETS (avoids circular import at load). */
  fromPreset?: { id: string; vllm?: VllmPresetConfig },
): { modelId: string; vllm: VllmPresetConfig } {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  if (fromPreset?.vllm?.hfRepo) {
    return { modelId: fromPreset.id, vllm: fromPreset.vllm };
  }
  if (isLagunaS2VllmModel(key)) {
    return { modelId: "laguna-s-2.1", vllm: LAGUNA_S_21_NVFP4_VLLM };
  }
  if (/^laguna/.test(key)) {
    return {
      modelId: fromPreset?.id || "laguna-xs-2.1",
      vllm: LAGUNA_VLLM,
    };
  }
  if (isPuzzleVllmModel(key)) {
    return { modelId: "puzzle-75b-a9b", vllm: PUZZLE_VLLM };
  }
  if (isMistralSmall4VllmModel(key)) {
    return { modelId: "mistral-small-4", vllm: MISTRAL_SMALL_4_VLLM };
  }
  if (isMinimaxM27Model(key)) {
    return { modelId: "minimax-m2.7", vllm: MINIMAX_M27_VLLM };
  }
  if (isQwen3OmniModel(key)) {
    const omni = resolveQwen3OmniVllmPreset(key);
    if (omni) return omni;
  }
  if (isGptOss120bVllmModel(key)) {
    return { modelId: "gpt-oss-120b", vllm: GPT_OSS_120B_VLLM };
  }
  if (isQwen3NextThinkingVllmModel(key)) {
    return {
      modelId: "qwen3-next-80b-a3b-thinking",
      vllm: QWEN3_NEXT_THINKING_VLLM,
    };
  }
  if (isQwen3CoderNextVllmModel(key)) {
    return { modelId: "qwen3-coder-next", vllm: QWEN3_CODER_NEXT_VLLM };
  }
  const cert = certVllmPreset(key);
  if (cert) {
    const { ctxCap: _cap, ...vllm } = cert;
    return { modelId: key, vllm };
  }
  throw new Error(
    `No vLLM recipe for model "${modelInput}". Supported: Laguna XS/S, ` +
      `MODEL=qwen3-next-80b-a3b-thinking, MODEL=qwen3-coder-next, ` +
      `MODEL=gpt-oss-120b, MODEL=puzzle-75b-a9b, MODEL=mistral-small-4, ` +
      `MODEL=minimax-m2.7, or MODEL=qwen3-omni-30b-a3b (vLLM-Omni).`,
  );
}

function pythonHasVllm(py: string): boolean {
  const r = spawnSync(py, ["-c", "import vllm"], {
    encoding: "utf8",
    env: process.env,
  });
  return r.status === 0;
}

/** Default bootstrap path from scripts/bootstrap-linux-nvidia.sh */
export function defaultVllmVenvBin(): string {
  const home =
    process.env.INFER_POOL_VLLM_VENV?.trim() ||
    join(homedir(), ".infer-pool", "venv-vllm");
  return join(home, "bin");
}

/**
 * flashinfer 0.6.16-post3 imports crash on Python <=3.11: fd_exchange.py has
 * `array.array[int]` without postponed annotations. TP>1 always imports
 * flashinfer.comm. post4+ fixes upstream; this only patches when import fails.
 * Never blindly prepend: a second `from __future__` mid-file is a SyntaxError.
 */
export function ensureFlashinferCommPy310Safe(venvPython: string): void {
  const r = spawnSync(
    venvPython,
    [
      "-c",
      [
        "from pathlib import Path",
        "import importlib",
        "try:",
        "  import flashinfer",
        "except Exception as e:",
        "  print('[vllm] flashinfer missing; skip fd_exchange patch:', e)",
        "  raise SystemExit(0)",
        "path = Path(flashinfer.__file__).resolve().parent / 'comm' / 'fd_exchange.py'",
        "if not path.is_file():",
        "  print('[vllm] no fd_exchange.py; skip')",
        "  raise SystemExit(0)",
        "def try_import():",
        "  import sys",
        "  for m in list(sys.modules):",
        "    if m == 'flashinfer' or m.startswith('flashinfer.'):",
        "      del sys.modules[m]",
        "  import flashinfer.comm  # noqa: F401",
        "try:",
        "  try_import()",
        "  print('[vllm] flashinfer.comm import ok')",
        "  raise SystemExit(0)",
        "except Exception as e:",
        "  print('[vllm] flashinfer.comm import failed:', type(e).__name__, e)",
        "text = path.read_text()",
        "lines = text.splitlines(keepends=True)",
        "cleaned = [ln for ln in lines if ln.strip() != 'from __future__ import annotations']",
        "body = ''.join(cleaned)",
        "if 'array.array[int]' in body:",
        "  body = 'from __future__ import annotations\\n' + body",
        "  path.write_text(body)",
        "  print('[vllm] repaired flashinfer fd_exchange for Py<=3.11:', path)",
        "else:",
        "  if body != text:",
        "    path.write_text(body)",
        "    print('[vllm] removed duplicate future import(s) from fd_exchange:', path)",
        "  else:",
        "    print('[vllm] fd_exchange unchanged; import still broken')",
        "    raise SystemExit(0)",
        "try:",
        "  try_import()",
        "  print('[vllm] flashinfer.comm import ok after repair')",
        "except Exception as e:",
        "  print('[vllm] flashinfer.comm still broken after repair:', type(e).__name__, e)",
      ].join("\n"),
    ],
    { encoding: "utf8", env: process.env },
  );
  const out = `${r.stdout || ""}${r.stderr || ""}`.trim();
  if (out) console.log(out);
}

/**
 * In-process Python stacks for hung vLLM workers. Container seccomp (Docker, cloud GPU pods) blocks
 * py-spy/ptrace; sitecustomize runs in the serve process and every WorkerProc.
 * Off by default (noisy Thread dumps every N s on an otherwise healthy serve).
 * Opt in: MANTHAN_FAULTHANDLER_EVERY_S=60.
 */
const FAULTHANDLER_SITECUSTOMIZE = `# auto-generated by infer-pool agent - do not edit
import faulthandler
import os
import sys

faulthandler.enable(all_threads=True)
try:
    _every = int(os.environ.get("MANTHAN_FAULTHANDLER_EVERY_S", "0") or "0")
except ValueError:
    _every = 0
if _every > 0:
    faulthandler.dump_traceback_later(_every, repeat=True, file=sys.stderr)
    print(
        f"[vllm] faulthandler dump every {_every}s -> stderr (MANTHAN_FAULTHANDLER_EVERY_S)",
        file=sys.stderr,
        flush=True,
    )
`;

export function ensureVllmFaulthandlerPythonpath(): string {
  const dir = join(homedir(), ".infer-pool", "pythonpath");
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "sitecustomize.py"), FAULTHANDLER_SITECUSTOMIZE);
  return dir;
}

/**
 * How many `nvcc` processes FlashInfer may run at once when it JIT-builds kernels.
 *
 * First boot on a given GPU arch compiles roughly 84 translation units for Laguna's
 * NVFP4 MoE, and MAX_JOBS caps the parallelism. The recipes pinned 2, which had never
 * actually run: nvcc was off PATH, so FlashInfer was disabled and no compile ever
 * started. At 2 jobs the build takes about an hour and overruns the readiness timeout,
 * on a host with 24 cores sitting idle. Results cache under ~/.cache/flashinfer, so
 * this is once per disk per FlashInfer version.
 *
 * Bounded by RAM as well as cores because nvcc peaks near 3 GiB on the CUTLASS MoE
 * units, and swapping would be slower than the serial build we are replacing.
 */
export function resolveKernelCompileJobs(): number {
  const explicit = Number(process.env.MAX_JOBS?.trim());
  if (Number.isFinite(explicit) && explicit >= 1) return Math.floor(explicit);
  const byCpu = Math.max(1, cpus().length);
  const byRam = Math.max(1, Math.floor(totalmem() / (4 * 1024 ** 3)));
  return Math.max(2, Math.min(byCpu, byRam, 16));
}

/**
 * Directory holding `nvcc`, or null when no CUDA toolkit is installed.
 *
 * vLLM's `has_flashinfer()` returns False when `shutil.which("nvcc")` misses and
 * the optional `flashinfer-cubin` package is absent, since it can no longer JIT
 * the kernels. That one miss disables the entire FlashInfer family at once: NVFP4
 * MoE drops to VLLM_CUTLASS and attention loses the XQA decode kernel, both on the
 * decode hot path. It is silent - vLLM logs the reason at debug and simply reports
 * the backend it settled for. CUDA_HOME does not help because `which` reads PATH,
 * and fleet VMs export a fixed PATH that omits the toolkit.
 */
export function resolveCudaBinDir(): string | null {
  const home = process.env.CUDA_HOME?.trim() || process.env.CUDA_PATH?.trim();
  const candidates = [
    home ? join(home, "bin") : "",
    "/usr/local/cuda/bin",
    "/usr/lib/nvidia-cuda-toolkit/bin",
  ].filter((d): d is string => Boolean(d));
  for (const dir of candidates) {
    if (existsSync(join(dir, "nvcc"))) return dir;
  }
  return null;
}

/**
 * FlashInfer CompilationContext requires FLASHINFER_CUDA_ARCH_LIST tokens like
 * "12.0f". An empty assignment (Omni Fresh wrote FLASHINFER_CUDA_ARCH_LIST=)
 * is still "in os.environ" and crashes on arch.split(".") → expected 2, got 1.
 */
/**
 * FlashInfer JIT arch for an nvidia-smi compute_cap. B300 (10.3) needs its own
 * arch-specific target: `a` kernels built for 10.0 do not run on sm_103. Every
 * other value keeps its previous mapping.
 */
export function flashinferArchForComputeCap(computeCap: string): string | undefined {
  const c = computeCap.trim();
  if (c.startsWith("12.")) return "12.0f";
  if (c === "10.3") return "10.3a";
  if (c.startsWith("10.")) return "10.0a";
  if (c.startsWith("9.")) return "9.0a";
  return undefined;
}

export function ensureFlashinferCudaArchList(
  env: NodeJS.ProcessEnv = process.env,
): string | undefined {
  const raw = (env.FLASHINFER_CUDA_ARCH_LIST ?? "").trim();
  const tokens = raw ? raw.split(/\s+/).filter(Boolean) : [];
  const ok =
    tokens.length > 0 &&
    tokens.every((t) => /^\d+\.\d+[a-zA-Z]?$/.test(t));
  if (ok) return raw;
  if (raw) {
    console.warn(
      `[vllm] ignoring malformed FLASHINFER_CUDA_ARCH_LIST=${JSON.stringify(raw)}`,
    );
  }
  delete env.FLASHINFER_CUDA_ARCH_LIST;
  const cap = spawnSync(
    "nvidia-smi",
    ["--query-gpu=compute_cap", "--format=csv,noheader"],
    { encoding: "utf8" },
  );
  const first = cap.stdout?.trim().split(/\n/)[0]?.trim() || "";
  const arch = flashinferArchForComputeCap(first);
  if (arch) {
    env.FLASHINFER_CUDA_ARCH_LIST = arch;
    console.log(`[vllm] FLASHINFER_CUDA_ARCH_LIST=${arch} (from compute_cap ${first})`);
  }
  return arch;
}

/** Locate `vllm` CLI or python -m vllm (prefer ~/.infer-pool/venv-vllm). */
export function resolveVllmLaunch(): {
  cmd: string[];
  label: string;
} {
  const override = process.env.VLLM_BIN?.trim();
  if (override) {
    return { cmd: [override], label: override };
  }

  const venvBin = defaultVllmVenvBin();
  const venvVllm = join(venvBin, "vllm");
  if (existsSync(venvVllm)) {
    return { cmd: [venvVllm], label: venvVllm };
  }

  const which = spawnSync("which", ["vllm"], { encoding: "utf8" });
  if (which.status === 0 && which.stdout?.trim()) {
    return { cmd: [which.stdout.trim()], label: which.stdout.trim() };
  }

  const pyCandidates = [
    process.env.VLLM_PYTHON?.trim(),
    process.env.PYTHON?.trim(),
    join(venvBin, "python"),
    join(venvBin, "python3"),
    "python3.12",
    "python3.11",
    "python3",
  ].filter((p): p is string => Boolean(p));

  for (const py of pyCandidates) {
    if (py.includes("/") && !existsSync(py)) continue;
    if (!pythonHasVllm(py)) continue;
    return {
      cmd: [py, "-m", "vllm.entrypoints.openai.api_server"],
      label: `${py} -m vllm.entrypoints.openai.api_server`,
    };
  }

  const hint = join(venvBin, "vllm");
  throw new Error(
    `vLLM not found. Activate the bootstrap venv or install:\n` +
      `  source ~/.infer-pool/venv-vllm/bin/activate\n` +
      `  # or: export PATH="${venvBin}:$PATH"\n` +
      `Expected CLI: ${hint}\n` +
      `Or set VLLM_BIN / VLLM_PYTHON.`,
  );
}

/** Batch sizes to CUDA-graph capture for lean profile (≤ maxNumSeqs). */
export function cudagraphCaptureSizes(maxNumSeqs: number): number[] {
  const cap = Math.max(1, Math.min(16, Math.floor(maxNumSeqs) || 1));
  const sizes: number[] = [];
  for (let n = 1; n <= cap; n *= 2) sizes.push(n);
  if (sizes[sizes.length - 1] !== cap) sizes.push(cap);
  return sizes;
}

/** Resolve cudagraph profile; partitioned GPUs default to eager (no compile/graphs). */
export function resolveVllmCudagraphProfile(opts?: {
  gpuPartitioned?: boolean;
}): string {
  if (process.env.VLLM_ENFORCE_EAGER === "1") return "eager";
  const raw = process.env.VLLM_CUDAGRAPH_PROFILE?.trim().toLowerCase();
  const partitioned =
    opts?.gpuPartitioned ?? detectMachineCapabilities().gpuPartitioned;
  if (raw === "eager" || raw === "full" || raw === "graphs" || raw === "lean") {
    if (
      partitioned &&
      (raw === "full" || raw === "graphs" || raw === "lean") &&
      process.env.VLLM_ALLOW_CUDAGRAPH !== "1"
    ) {
      console.warn(
        `[vllm] GPU is MIG/fractional/vGPU - refusing profile=${raw} ` +
          `(compile/CUDA-graph can hard-lock this SKU). Using eager. ` +
          `Set VLLM_ALLOW_CUDAGRAPH=1 to override.`,
      );
      return "eager";
    }
    return raw;
  }
  // Fractional Spot G4: even cudagraph NONE + torch.compile wedged SSH.
  // Full GPUs: lean (compile on, graphs off).
  return partitioned ? "eager" : "lean";
}

/** APC on unless explicitly disabled (VLLM_ENABLE_PREFIX_CACHE=0|false|off). */
export function vllmPrefixCachingEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  const raw = (env.VLLM_ENABLE_PREFIX_CACHE ?? "1").trim().toLowerCase();
  return !/^(0|false|off|no)$/.test(raw);
}

/**
 * Hash algo for APC block keys. vLLM ≥0.11 defaults to sha256; we pin ≥0.22.
 * Override: VLLM_PREFIX_CACHING_HASH_ALGO=sha256|sha256_cbor|…; 0/off skips the flag.
 */
export function vllmPrefixCachingHashAlgo(
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  const raw = env.VLLM_PREFIX_CACHING_HASH_ALGO?.trim();
  if (raw !== undefined) {
    if (!raw || /^(0|false|off|no|none)$/i.test(raw)) return null;
    return raw;
  }
  return "sha256";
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

export function buildVllmServeArgs(opts: {
  hfRepo: string;
  port: number;
  host: string;
  maxModelLen: number;
  maxNumSeqs: number;
  servedModelName?: string;
  extraArgs?: string[];
  toolParser?: string;
  reasoningParser?: string;
  gpuCount?: number;
  gpuPartitioned?: boolean;
  /** Use `vllm serve` style (subcommand) vs api_server flags. */
  serveSubcommand: boolean;
}): string[] {
  let tp = Math.max(
    1,
    Number(process.env.VLLM_TENSOR_PARALLEL || opts.gpuCount || 1) || 1,
  );
  // MiniMax NVFP4 cannot run TP=1; a shared .env with VLLM_TENSOR_PARALLEL=1
  // would otherwise omit --tensor-parallel-size and OOM on a 2-GPU box.
  if (opts.servedModelName && isMinimaxM27Model(opts.servedModelName)) {
    tp = Math.max(MINIMAX_M27_MIN_GPUS, tp);
  }
  const gpuMem = process.env.VLLM_GPU_MEMORY_UTILIZATION?.trim();
  const args: string[] = [];
  if (opts.serveSubcommand) {
    args.push("serve", opts.hfRepo);
  } else {
    args.push("--model", opts.hfRepo);
  }
  args.push(
    "--host",
    opts.host === "0.0.0.0" ? "127.0.0.1" : opts.host,
    "--port",
    String(opts.port),
    "--trust-remote-code",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    process.env.VLLM_TOOL_PARSER?.trim() ||
      opts.toolParser ||
      "poolside_v1",
    "--max-model-len",
    String(opts.maxModelLen),
    "--max-num-seqs",
    String(opts.maxNumSeqs),
  );
  const reasoningParser =
    process.env.VLLM_REASONING_PARSER?.trim() || opts.reasoningParser;
  if (reasoningParser) {
    args.push("--reasoning-parser", reasoningParser);
  } else if (!opts.toolParser) {
    args.push("--reasoning-parser", "poolside_v1");
  }
  // poolside_v1: explicit boundary strings so vLLM 0.27 accepts
  // thinking_token_budget (forces </think> → answer in content). Without a
  // budget, long CoT can fill max_tokens and leave content empty. Official
  // recipe omits this; we need it for Manthan effort caps on G4.
  const effectiveReasoning =
    reasoningParser ||
    (!opts.toolParser ? "poolside_v1" : "") ||
    "";
  if (/poolside/i.test(effectiveReasoning)) {
    args.push(
      "--reasoning-config",
      JSON.stringify({
        reasoning_start_str: "<think>",
        reasoning_end_str: "</think>",
      }),
    );
  }
  if (opts.servedModelName) {
    args.push("--served-model-name", opts.servedModelName);
  }
  if (tp > 1) {
    args.push("--tensor-parallel-size", String(tp));
  }
  let extra = [...(opts.extraArgs || [])];
  const isOmni = extra.includes("--omni");
  // Omni extraArgs must not re-add flags already in args (duplicate warning / argparse quirks).
  if (isOmni) {
    // Boolean flag: do not use stripFlagAndValue (would eat the next argv).
    extra = extra.filter((a) => a !== "--trust-remote-code");
  }
  // Bundled Omni deploy YAML targets 2×H100. On 1×G4:
  // default = thinker-only deploy (text); VLLM_OMNI_FULL=1 = 3-stage shared GPU.
  if (isOmni && (opts.gpuCount ?? 1) < 2) {
    extra = stripFlagAndValue(extra, "--gpu-memory-utilization");
    extra = stripFlagAndValue(extra, "--stage-overrides");
    extra = stripFlagAndValue(extra, "--deploy-config");
    const full = omniWantsFullPipeline();
    const deployPath = omniG4DeployConfigPath(full ? "full" : "thinker");
    if (existsSync(deployPath)) {
      extra.push("--deploy-config", deployPath);
    } else {
      console.warn(
        `[vllm] Omni 1×GPU deploy YAML missing at ${deployPath}; falling back to stage-overrides`,
      );
      extra.push(
        "--stage-overrides",
        buildQwen3OmniSingleGpuStageOverrides(opts.maxModelLen),
      );
    }
    if (full && !extra.includes("--stage-overrides")) {
      // Full YAML already pins devices/util; keep optional env JSON override.
      const envSo = process.env.VLLM_OMNI_STAGE_OVERRIDES?.trim();
      if (envSo) extra.push("--stage-overrides", envSo);
    }
  }
  // Dual RTX PRO 6000 / other PCIe-only Blackwell: custom all-reduce deadlocks
  // or aborts WorkerProc during TP init. Opt out: VLLM_ALLOW_CUSTOM_ALL_REDUCE=1.
  if (
    tp > 1 &&
    process.env.VLLM_ALLOW_CUSTOM_ALL_REDUCE?.trim() !== "1" &&
    !extra.includes("--disable-custom-all-reduce")
  ) {
    extra.push("--disable-custom-all-reduce");
  }
  // Poolside recipe: without serve-time enable_thinking, Laguna often answers
  // with an empty Thinking pane even when the client sends chat_template_kwargs.
  if (
    /poolside/i.test(effectiveReasoning) &&
    !extra.includes("--default-chat-template-kwargs")
  ) {
    extra.push(
      "--default-chat-template-kwargs",
      JSON.stringify({ enable_thinking: true }),
    );
  }
  const extraHasGpuMem = extra.includes("--gpu-memory-utilization");
  // Omni 1×G4 deploy YAML owns per-stage util; fleet VLLM_GPU_MEMORY_UTILIZATION
  // would otherwise inject a global 0.82 that fights the thinker/full recipes.
  const omniOwnsUtil = isOmni && (opts.gpuCount ?? 1) < 2;
  if (gpuMem && !extraHasGpuMem && !omniOwnsUtil) {
    args.push("--gpu-memory-utilization", gpuMem);
  }
  const kvMem = process.env.VLLM_KV_CACHE_MEMORY?.trim();
  if (kvMem) {
    extra = stripFlagAndValue(extra, "--kv-cache-memory");
    extra.push("--kv-cache-memory", kvMem);
  }
  // Recipes choose an attention backend, and the flag beats VLLM_ATTENTION_BACKEND,
  // so the env var alone cannot move one. Let it, because a choice can outlive its
  // reason: Laguna S sat on TRITON_ATTN for months over a FlashInfer crash that was
  // really a missing nvcc, and this is how such a call gets re-tested, or reverted,
  // without editing a recipe and redeploying.
  const attnBackend = process.env.VLLM_ATTENTION_BACKEND?.trim();
  if (attnBackend) {
    extra = stripFlagAndValue(extra, "--attention-backend");
    extra.push("--attention-backend", attnBackend);
  }
  // MiniMax pins marlin on SM120; let shared .env A/B flashinfer_cutlass /
  // cutlass without a recipe edit once CUDA 13 / compute_120f is proven.
  const moeBackend = process.env.VLLM_MOE_BACKEND?.trim();
  if (moeBackend) {
    extra = stripFlagAndValue(extra, "--moe-backend");
    extra.push("--moe-backend", moeBackend);
  }
  // Same escape hatch for KV dtype: not every attention backend implements an
  // FP8 KV path, and a recipe that guesses wrong should be recoverable from the
  // shared .env rather than a code edit and redeploy.
  const kvDtype = process.env.VLLM_KV_CACHE_DTYPE?.trim();
  if (kvDtype) {
    extra = stripFlagAndValue(extra, "--kv-cache-dtype");
    extra.push("--kv-cache-dtype", kvDtype);
  }
  // Automatic prefix caching (APC). Default ON for vLLM/Laguna - Manthan
  // cache-reuse metrics need engine hits. Opt out: VLLM_ENABLE_PREFIX_CACHE=0.
  // Qwen3-Omni multi-stage: APC + CUDA graphs often break StageEngineCore, so off unless
  // VLLM_OMNI_ENABLE_PREFIX_CACHE=1.
  const omniPrefixOk =
    !isOmni ||
    ["1", "true", "yes", "on"].includes(
      (process.env.VLLM_OMNI_ENABLE_PREFIX_CACHE ?? "").trim().toLowerCase(),
    );
  if (vllmPrefixCachingEnabled() && omniPrefixOk) {
    args.push("--enable-prefix-caching", "--enable-prompt-tokens-details");
    const hashAlgo = vllmPrefixCachingHashAlgo();
    if (hashAlgo) {
      args.push("--prefix-caching-hash-algo", hashAlgo);
    }
  }
  // Compilation / CUDA graphs:
  // Fractional G4 / MIG / vGPU: CUDA graph capture can hard-lock the host
  // (NVIDIA + vLLM reports). Default lean = torch.compile on, cudagraph NONE.
  // Override: VLLM_COMPILATION_CONFIG, VLLM_CUDAGRAPH_PROFILE=graphs|full|eager,
  // or VLLM_ALLOW_CUDAGRAPH=1 with graphs/full on partitioned GPUs.
  // Omni multi-stage: force lean (cudagraph NONE) unless VLLM_COMPILATION_CONFIG set.
  const profile = resolveVllmCudagraphProfile({
    gpuPartitioned: opts.gpuPartitioned,
  });
  const compilationOverride = process.env.VLLM_COMPILATION_CONFIG?.trim();
  if (compilationOverride) extra = stripFlagAndValue(extra, "--compilation-config");
  const extraWantsEager = extra.includes("--enforce-eager");
  const extraHasCompilation = extra.includes("--compilation-config");
  if (isOmni && !compilationOverride && !extraWantsEager && !extraHasCompilation) {
    args.push(
      "--compilation-config",
      JSON.stringify({ cudagraph_mode: "NONE" }),
    );
  } else if (profile === "eager" || extraWantsEager) {
    if (!extraWantsEager) args.push("--enforce-eager");
  } else if (extraHasCompilation) {
    // Recipe / VLLM_EXTRA_ARGS already set compilation-config.
  } else {
    if (compilationOverride) {
      args.push("--compilation-config", compilationOverride);
    } else if (profile === "full") {
      // vLLM defaults - do not pass compilation-config
    } else if (profile === "graphs") {
      const sizes = cudagraphCaptureSizes(opts.maxNumSeqs);
      args.push(
        "--compilation-config",
        JSON.stringify({
          cudagraph_mode: "FULL_DECODE_ONLY",
          cudagraph_capture_sizes: sizes,
        }),
      );
    } else {
      // lean (default): compile yes, CUDA graph capture no
      args.push(
        "--compilation-config",
        JSON.stringify({ cudagraph_mode: "NONE" }),
      );
    }
  }
  if (extra.length) args.push(...extra);
  const envExtra = process.env.VLLM_EXTRA_ARGS?.trim();
  if (envExtra) {
    args.push(...envExtra.split(/\s+/).filter(Boolean));
  }
  return args;
}

async function isTcpPortFree(port: number, host = "127.0.0.1"): Promise<boolean> {
  const { createServer } = await import("node:net");
  return await new Promise<boolean>((resolve) => {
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

async function allocatePort(base: number, host = VLLM_HOST): Promise<number> {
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
      `[vllm] MANTHAN_KEEP_LLAMA=1 - will not kill pid ${child.pid ?? "?"} on agent exit`,
    );
    return (opts?: { force?: boolean }) => {
      if (!opts?.force) {
        console.log(
          `[vllm] MANTHAN_KEEP_LLAMA=1 - leave pid ${child.pid ?? "?"} running`,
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

/**
 * Pull StageEngine / CUDA lines from agent.log so Fresh's short tail is not
 * only the orchestrator wrapper ("See root cause above").
 */
export function extractVllmCrashHint(
  logPaths: string[] = [
    join(process.cwd(), "logs", "agent.log"),
    "/opt/manthan/logs/agent.log",
  ],
): string {
  const noise =
    /Orchestrator initialization failed|Engine core initialization failed|See root cause above|wait_for_engine_startup|File "\/|^\s*\^|stage_runtime\.py:|async_omni_engine\.py:/i;
  const hit =
    /WorkerProc.*ERROR|Worker_TP|CUDA out of memory|torch\.OutOfMemoryError|Free memory is less|cu_seqlens|invalid device ordinal|CUDA error|AcceleratorError|ImportError:|libGL|ValueError:|AssertionError:|RuntimeError: (?!Orchestrator|Engine core)|Exception: (?!WorkerProc initialization failed)/i;
  for (const p of logPaths) {
    try {
      if (!existsSync(p)) continue;
      const lines = readFileSync(p, "utf8").split("\n").slice(-2000);
      const interesting = lines.filter((l) => hit.test(l) && !noise.test(l));
      if (interesting.length) return interesting.slice(-16).join("\n");
    } catch {
      /* ignore */
    }
  }
  return "";
}

export async function waitForVllmReady(
  url: string,
  child: Subprocess,
  timeoutMs = Number(process.env.VLLM_READY_TIMEOUT_MS || 600_000) || 600_000,
): Promise<void> {
  const start = Date.now();
  let exited: number | null = child.exitCode;
  void child.exited.then((code) => {
    exited = code;
  });
  let lastLog = 0;
  const timeoutSec = Math.floor(timeoutMs / 1000);
  const profile = resolveVllmCudagraphProfile();
  const waitHint =
    profile === "eager"
      ? `Eager mode: waiting on weight load + KV init (no torch.compile / CUDA graphs).`
      : `After weight load` +
        (profile === "lean" ? ` + torch.compile` : ` + torch.compile`) +
        `, silence is often KV init` +
        (profile === "full" || profile === "graphs"
          ? ` / CUDA-graph capture`
          : ``) +
        `.`;
  console.log(
    `[vllm] probing ${url}/health + /v1/models every 1.5s (timeout ${timeoutSec}s). ${waitHint}`,
  );
  while (Date.now() - start < timeoutMs) {
    if (exited !== null) {
      const hint = extractVllmCrashHint();
      throw new Error(
        `vLLM exited before ready (code=${exited}). Check CUDA / HF weights / vllm>=0.21.` +
          (hint ? `\n--- root cause hint ---\n${hint}\n---` : ""),
      );
    }
    for (const path of ["/health", "/v1/models"]) {
      try {
        const res = await fetch(`${url}${path}`, {
          signal: AbortSignal.timeout(2_000),
        });
        if (res.ok) {
          console.log(`[vllm] ready via ${path} (${Date.now() - start}ms)`);
          return;
        }
      } catch {
        // keep waiting
      }
    }
    if (Date.now() - lastLog > 15_000) {
      lastLog = Date.now();
      const elapsedSec = Math.floor((Date.now() - start) / 1000);
      const leftSec = Math.max(0, timeoutSec - elapsedSec);
      console.log(
        `[vllm] waiting for OpenAI server at ${url}… (${elapsedSec}s, ${leftSec}s left). ${waitHint}`,
      );
    }
    await Bun.sleep(1_500);
  }
  throw new Error(
    `vLLM did not become ready at ${url} within ${timeoutMs}ms. ` +
      `First boot downloads HF weights into HF_HOME (default ~/.cache/huggingface). ` +
      `Raise VLLM_READY_TIMEOUT_MS or check GPU/SSH health.`,
  );
}

/**
 * Nemotron 3 Ultra self-host only: the repo .env sets VLLM_READY_TIMEOUT_MS to 60 minutes, which
 * wins over the preset, so its longer preset limit is applied here. undefined: the usual limit.
 */
export function vllmReadyTimeoutOverrideMs(modelId: string, env: Record<string, string | undefined> = process.env): number | undefined {
  if (!isNemotronUltraSelfhostModel(modelId)) return undefined;
  return Math.max(Number(env.VLLM_READY_TIMEOUT_MS) || 0, Number(certVllmPreset(modelId)?.env?.VLLM_READY_TIMEOUT_MS) || 0);
}

/** Prompt tokens per warmup request, unless VLLM_WARMUP_TOKENS says otherwise. */
const VLLM_WARMUP_TOKENS = 24_000;

/**
 * Force FlashInfer to build its kernels before the pool can send real traffic.
 *
 * `/health` answers as soon as the server is up, but FlashInfer compiles kernels
 * lazily, per shape, and vLLM only warns when it happens mid-request
 * ("Kernel JIT monitor activated... mode=warn"). The first batch of a new shape
 * therefore pays for the build, and it blocks the engine rather than just that
 * request: on 2026-09-04 the first turn with four concurrent long-context
 * sequences froze all four slots for about five minutes, TTFT 214.8s on the
 * triggering request, and even a 63-token titling call behind it waited 31.9s.
 * Everything completed once the kernel was ready, and the next 87k-token turn hit
 * first token in 5.2s.
 *
 * So take that cost at boot, where nobody is waiting, by sending the shape that
 * provoked it: every slot busy at once on a long prompt. Warmup never fails a
 * boot - a warm cache is an optimisation, and a model that serves is better than
 * one held back over it.
 */
export type VllmProbeOpts = {
  /**
   * Qwen3-Omni (`--omni`): `/v1/completions` hits AsyncOmni.generate(session_id=…)
   * and 400s. Chat completions is the supported text path for Omni.
   */
  useChat?: boolean;
};

export async function warmVllmKernels(
  url: string,
  servedModelName: string,
  parallelSlots: number,
  maxModelLen: number,
  opts?: VllmProbeOpts,
): Promise<void> {
  if (process.env.VLLM_WARMUP?.trim() === "0") {
    console.log("[vllm] warmup disabled (VLLM_WARMUP=0)");
    return;
  }
  const want =
    Number(process.env.VLLM_WARMUP_TOKENS?.trim()) || VLLM_WARMUP_TOKENS;
  // Leave room for the reply so a warmup can never trip the context limit.
  const promptTokens = Math.max(256, Math.min(want, maxModelLen - 1024));
  // Roughly one token per short word; exactness does not matter, the shape does.
  const prompt = "def process_item(item):\n    return item\n".repeat(
    Math.ceil(promptTokens / 12),
  );
  const useChat = !!opts?.useChat;
  const path = useChat ? "/v1/chat/completions" : "/v1/completions";
  const started = Date.now();
  console.log(
    `[vllm] warming kernels: ${parallelSlots} concurrent x ~${promptTokens} tok ` +
      `via ${path} ` +
      `(first boot per GPU arch compiles FlashInfer kernels; skipped by VLLM_WARMUP=0)`,
  );
  const once = async (): Promise<boolean> => {
    try {
      const body = useChat
        ? {
            model: servedModelName,
            messages: [{ role: "user", content: prompt }],
            max_tokens: 8,
            temperature: 0,
            stream: false,
            // Omni defaults to text+audio; warmup must stay text-only.
            modalities: ["text"],
          }
        : {
            model: servedModelName,
            prompt,
            max_tokens: 8,
            temperature: 0,
            stream: false,
          };
      const res = await fetch(`${url}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(
          Number(process.env.VLLM_WARMUP_TIMEOUT_MS?.trim()) || 900_000,
        ),
      });
      if (!res.ok) {
        console.warn(`[vllm] warmup request returned ${res.status}`);
        return false;
      }
      await res.json();
      return true;
    } catch (err) {
      console.warn(
        `[vllm] warmup request failed: ${err instanceof Error ? err.message : String(err)}`,
      );
      return false;
    }
  };
  // Concurrent first: batched decode is the shape that stalled. The single
  // request after it covers the batch-size-1 kernels a quiet pool will use.
  const batch = await Promise.all(
    Array.from({ length: Math.max(1, parallelSlots) }, once),
  );
  const solo = await once();
  const ok = batch.filter(Boolean).length + (solo ? 1 : 0);
  const secs = ((Date.now() - started) / 1000).toFixed(1);
  if (ok === 0) {
    console.warn(
      `[vllm] warmup did not complete after ${secs}s - serving anyway; ` +
        `the first real request may pay for kernel compilation`,
    );
    return;
  }
  console.log(
    `[vllm] warmup done in ${secs}s (${ok}/${batch.length + 1} requests)`,
  );
}

/**
 * Warmup must not leave the pool "READY" with a dead EngineCore. On MiniMax
 * TP=2 the concurrent long-prompt warmup killed Worker_TP0; /health had
 * already succeeded, so the agent connected and then marked not ready.
 */
export async function assertVllmStillServing(
  url: string,
  child: { exitCode: number | null },
): Promise<void> {
  if (child.exitCode !== null) {
    throw new Error(
      `vLLM process exited during/after ready (code ${child.exitCode}). ` +
        `Often a WorkerProc crash on the first warmup /v1/completions.`,
    );
  }
  try {
    const health = await fetch(`${url}/health`, {
      signal: AbortSignal.timeout(5_000),
    });
    if (health.ok) return;
    const models = await fetch(`${url}/v1/models`, {
      signal: AbortSignal.timeout(5_000),
    });
    if (models.ok) return;
    throw new Error(`health ${health.status}, models ${models.status}`);
  } catch (err) {
    throw new Error(
      `vLLM became unreachable after ready (warmup or first forward likely ` +
        `killed a WorkerProc): ${err instanceof Error ? err.message : String(err)}`,
    );
  }
}

/**
 * Prove the first forward works before the agent claims READY.
 *
 * `/health` is not enough: MiniMax on SM120 loaded, answered /health, then
 * Worker_TP0 died on the first `/v1/completions` (vLLM #35566). Unlike
 * warmVllmKernels (best-effort kernel JIT), this fails the boot so the agent supervisor
 * restarts instead of advertising a dead engine.
 *
 * Opt out: VLLM_SMOKE=0 (not recommended on TP>1 NVFP4).
 */
export async function smokeVllmInference(
  url: string,
  servedModelName: string,
  opts?: VllmProbeOpts,
): Promise<void> {
  if (/^(0|false|off|no)$/i.test(process.env.VLLM_SMOKE?.trim() || "")) {
    console.log("[vllm] inference smoke skipped (VLLM_SMOKE=0)");
    return;
  }
  const timeoutMs =
    Number(process.env.VLLM_SMOKE_TIMEOUT_MS?.trim()) || 180_000;
  const useChat = !!opts?.useChat;
  const path = useChat ? "/v1/chat/completions" : "/v1/completions";
  console.log(
    `[vllm] inference smoke: 1 x short ${useChat ? "chat " : ""}completion via ${path} ` +
      `(fails boot on WorkerProc crash)`,
  );
  let res: Response;
  try {
    const body = useChat
      ? {
          model: servedModelName,
          messages: [{ role: "user", content: "Say hi in one word." }],
          max_tokens: 8,
          temperature: 0,
          stream: false,
          // Omni defaults to text+audio; smoke must not wait on talker/WAV.
          modalities: ["text"],
        }
      : {
          model: servedModelName,
          prompt: "Say hi in one word.",
          max_tokens: 8,
          temperature: 0,
          stream: false,
        };
    res = await fetch(`${url}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (err) {
    throw new Error(
      `vLLM inference smoke failed (engine likely dead): ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
  }
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(
      `vLLM inference smoke HTTP ${res.status}: ${body.slice(0, 240)}`,
    );
  }
  const json = (await res.json()) as {
    choices?: Array<{ text?: string; message?: { content?: string } }>;
  };
  const text = (
    json.choices?.[0]?.message?.content ||
    json.choices?.[0]?.text ||
    ""
  ).trim();
  console.log(
    `[vllm] inference smoke ok · "${text.slice(0, 40)}${text.length > 40 ? "…" : ""}"`,
  );
}

function hfCacheHint(): string {
  const home =
    process.env.HF_HOME?.trim() ||
    process.env.HUGGINGFACE_HUB_CACHE?.trim() ||
    join(homedir(), ".cache", "huggingface");
  return home;
}

/**
 * Concurrent sequences, which here is `--max-num-seqs`: a real server limit.
 *
 * Deliberately not `LLAMA_PARALLEL`. That knob partitions llama.cpp's fixed `-c`
 * between slots and the shared `.env` sets it to 1 so a Mac keeps one
 * conversation's KV warm; inheriting it here made a 96GB GPU serve one request
 * at a time. vLLM pages KV, so concurrency costs pool pressure, not a reserved
 * slice per sequence.
 *
 * 2 was too few for Claude Code, which puts three kinds of request on one
 * worker: the parent turn, an async subagent, and the Bash-permission safety
 * classifier. Parent plus subagent filled both and the classifier queued until
 * it timed out, which Claude Code treats as a denial - that is how a 2026-09-03
 * subagent lost Bash and spent its run hallucinating a file.
 */
export function resolveVllmParallelSlots(
  caps: MachineCapabilities,
  modelId?: string,
  env: NodeJS.ProcessEnv = process.env,
): number {
  const raw = env.VLLM_MAX_NUM_SEQS?.trim();
  if (raw) {
    const n = Number(raw);
    if (Number.isFinite(n) && n >= 1) return Math.min(64, Math.floor(n));
  }
  // Omni multi-stage on one card: YAML default is 64; keep profile_run tiny.
  if (modelId && isQwen3OmniModel(modelId)) return 1;
  // Small cards cannot page enough KV to keep several long agent turns alive.
  if (caps.vramMaxGb > 0 && caps.vramMaxGb < 40) return 2;
  return 4;
}

/**
 * Effective vLLM `--max-model-len`.
 * Launch / env (`VLLM_MAX_MODEL_LEN`) wins; else model official native;
 * always clamped to the documented VRAM ceiling. Admin Context does not
 * drive spawn.
 */
export function resolveMaxModelLen(
  env: NodeJS.ProcessEnv = process.env,
  caps?: MachineCapabilities,
  _desired?: number | null,
  modelId?: string,
): number {
  return resolveMaxModelLenDetailed(env, caps, null, modelId).effective;
}

/** Full resolution (requested / ceiling / clamp reason) for logs + UI. */
export function resolveMaxModelLenDetailed(
  env: NodeJS.ProcessEnv = process.env,
  caps?: MachineCapabilities,
  _desired?: number | null,
  modelId?: string,
): WorkerContextResolution {
  const c = caps ?? detectMachineCapabilities();
  const hasEnv = !!(
    env.VLLM_MAX_MODEL_LEN?.trim() ||
    env.LLAMA_CTX?.trim() ||
    env.MANTHAN_CONTEXT_LIMIT?.trim()
  );
  const native =
    modelId && !hasEnv
      ? getModelNativeLimits(modelId).nativeContext
      : null;
  return resolveWorkerContext({
    desired: null,
    env,
    vramMaxGb: c.vramMaxGb,
    runtime: "vllm",
    applyVramCeiling: true,
    modelRecommendedContext: native,
    // One ceiling with the API (shared/served-context.ts): a recorded shape row (e.g.
    // gpt-oss-20b on 1x L4) wins; else a launch context the capacity table accepts for this
    // model on this identified GPU is served as asked; else the generic VRAM rung.
    measuredCeiling: modelId ? workerServedCeiling(modelId, c, env, env.VLLM_MAX_MODEL_LEN, env.VLLM_TENSOR_PARALLEL) : null,
    // Only the exact long launch context of this exact model may pass the shared maximum.
    ...(isLongLaunchContext(modelId, launchContextFromEnv(env, "vllm")) ? { maxContext: launchContextFromEnv(env, "vllm") ?? undefined } : {}),
  });
}

/**
 * What vLLM needs in its environment to serve a context above the checkpoint's own maximum
 * (max_position_embeddings 262,144 here): it refuses the length otherwise. NVIDIA's model card gives
 * exactly this variable with --max-model-len 1048576. Empty for every other model and context.
 */
export function vllmLongContextEnv(modelId: string | null | undefined, maxModelLen: number | null | undefined): Record<string, string> {
  return isLongLaunchContext(modelId, maxModelLen) ? { VLLM_ALLOW_LONG_MAX_MODEL_LEN: "1" } : {};
}

/** The served-context ceiling for this worker (vLLM and SGLang; never the llama.cpp path). */
export function workerServedCeiling(
  modelId: string,
  c: MachineCapabilities,
  _env: NodeJS.ProcessEnv,
  requestedRaw: string | undefined,
  tensorParallelRaw: string | undefined,
): number | null {
  const requested = Number(requestedRaw?.trim());
  // No explicit context: the default boot keeps the recorded row or the generic rung
  // (null here), exactly as before.
  if (!(Number.isFinite(requested) && requested >= 2048)) return measuredContextCeilingForVram(modelId, c.vramMaxGb);
  const shape = workerGpuShape({ gpus: c.gpus, gpuPartitioned: c.gpuPartitioned, tensorParallel: Number(tensorParallelRaw) || null });
  return servedContextCeiling({
    modelId,
    vramMaxGb: c.vramMaxGb,
    shape,
    // Identified GPU: only a row recorded on this exact GPU counts (the API's per-machine rows);
    // unidentified: the old VRAM-coverage lookup.
    recorded: shape?.sku ? recordedContextForGpu(modelId, shape.sku, shape.gpuCount) : measuredContextCeilingForVram(modelId, c.vramMaxGb),
    requested,
  }).ceiling;
}

/**
 * Spawn vLLM OpenAI server; return ManagedRuntime (llamaUrl = OpenAI base).
 */
export async function ensureVllmFullRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  const caps = detectMachineCapabilities();
  if (!caps.nvidiaVisible || !caps.cudaAvailable) {
    throw new Error(
      "ensureVllmFullRuntime requires NVIDIA GPU (nvidia-smi). " +
        "Set MANTHAN_RUNTIME=llamacpp to force llama.cpp.",
    );
  }

  // Lazy import breaks circular dependency (runtime ↔ vllm).
  const { MODEL_PRESETS } = await import("../runtime");
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  const preset = MODEL_PRESETS[key];
  const { modelId, vllm: presetVllm } = resolveVllmPreset(
    modelInput,
    preset
      ? { id: preset.id, vllm: preset.vllm }
      : undefined,
  );
  if (isMinimaxM27Model(modelId) && caps.gpus.length < MINIMAX_M27_MIN_GPUS) {
    throw new Error(
      `MODEL=minimax-m2.7 needs ≥${MINIMAX_M27_MIN_GPUS} GPUs (tensor parallel); ` +
        `saw ${caps.gpus.length}. Use g4-standard-96 (2×96GB) or set VLLM_TENSOR_PARALLEL.`,
    );
  }
  if (isNemotronUltraSelfhostModel(modelId) && caps.gpus.length < 2) {
    throw new Error(`MODEL=${modelId} needs 2 GPUs of 288 GB (328 GiB of weights); saw ${caps.gpus.length}.`);
  }
  const hfRepo = resolveVllmHfRepo(modelId, presetVllm.hfRepo, caps);
  const vllm = { ...presetVllm, hfRepo };
  const launch = resolveVllmLaunch();
  const serveSubcommand =
    launch.cmd.length === 1 || /(?:^|\/)vllm$/.test(launch.cmd[0] || "");
  const port = await allocatePort(VLLM_PORT_BASE);
  const host = VLLM_HOST === "0.0.0.0" ? "127.0.0.1" : VLLM_HOST;
  const llamaUrl = `http://${host}:${port}`;
  const ctxRes = applyVllmRecipeContextCap(
    modelId,
    resolveMaxModelLenDetailed(process.env, caps, null, modelId),
  );
  // Never serve less than the launch asked for: refuse loudly instead.
  const shortfall = launchContextShortfall(modelId, ctxRes, process.env, "vllm");
  if (shortfall) {
    console.error(`[vllm] ${shortfall}`);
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
      `[vllm] auto max-model-len=${maxModelLen}` +
        ` · official native=${nativeLimits.nativeContext.toLocaleString()}` +
        ` · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        (ctxRes.clamped ? ` (${ctxRes.clamp_reason})` : ""),
    );
  } else if (ctxRes.clamped) {
    console.warn(`[vllm] ${ctxRes.clamp_reason}`);
  } else {
    console.log(
      `[vllm] max-model-len=${maxModelLen} · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        ` · source=${ctxRes.source}`,
    );
  }
  const parallelSlots = resolveVllmParallelSlots(caps, modelId);
  // Recipe env (NCCL_*, VLLM_*) must land on process.env before buildVllmServeArgs
  // reads it for argv construction.
  for (const [k, v] of Object.entries(vllm.env || {})) {
    if (process.env[k] === undefined || process.env[k] === "") {
      process.env[k] = v;
    }
  }
  const args = buildVllmServeArgs({
    hfRepo: vllm.hfRepo,
    port,
    host,
    maxModelLen,
    maxNumSeqs: parallelSlots,
    servedModelName: vllm.servedModelName || modelId,
    extraArgs: vllm.extraArgs,
    toolParser: vllm.toolParser,
    reasoningParser: vllm.reasoningParser,
    gpuCount: caps.gpus.length,
    gpuPartitioned: caps.gpuPartitioned,
    serveSubcommand,
  });

  console.log(`[vllm] 1/2 resolve launch`);
  console.log(`  cmd:   ${launch.label}`);
  console.log(`  model: ${vllm.hfRepo} (served as ${vllm.servedModelName || modelId})`);
  console.log(`  url:   ${llamaUrl}`);
  console.log(`  max-model-len: ${maxModelLen}`);
  console.log(`  max-num-seqs: ${parallelSlots}`);
  console.log(`  HF cache: ${hfCacheHint()}`);
  {
    const tpIdx = args.indexOf("--tensor-parallel-size");
    const tpVal = tpIdx >= 0 ? args[tpIdx + 1] : "1";
    console.log(
      `  tensor-parallel-size: ${tpVal}` +
        (args.includes("--disable-custom-all-reduce")
          ? " · disable-custom-all-reduce"
          : ""),
    );
  }
  if (caps.gpuPartitioned) {
    console.log(
      `  gpu: partitioned/MIG/vGPU - CUDA graphs disabled by default (host-lock risk)`,
    );
  }
  if (vllm.minVllm) {
    console.log(`  note: requires vLLM ≥${vllm.minVllm}`);
  }

  console.log(`[vllm] 2/2 starting OpenAI API server`);
  const omniServe = args.includes("--omni");
  if (omniServe) {
    const dcIdx = args.indexOf("--deploy-config");
    if (dcIdx >= 0) {
      console.log(`[vllm] Omni 1×GPU deploy-config: ${args[dcIdx + 1]}`);
    }
    const soIdx = args.indexOf("--stage-overrides");
    if (soIdx >= 0) {
      console.log(
        `[vllm] Omni stage-overrides present (devices/util remap or VLLM_OMNI_STAGE_OVERRIDES)`,
      );
    }
    console.log(
      `[vllm] Omni prefix caching OFF (default; set VLLM_OMNI_ENABLE_PREFIX_CACHE=1 to enable)`,
    );
    console.log(
      `[vllm] Omni cudagraph NONE (multi-stage lean; override via VLLM_COMPILATION_CONFIG)`,
    );
  } else if (vllmPrefixCachingEnabled()) {
    const hashAlgo = vllmPrefixCachingHashAlgo();
    console.log(
      `[vllm] prefix caching ON - --enable-prefix-caching + --enable-prompt-tokens-details` +
        (hashAlgo ? ` + --prefix-caching-hash-algo ${hashAlgo}` : "") +
        ` (auto for runtime=vllm; opt out: VLLM_ENABLE_PREFIX_CACHE=0). Restart agent to apply.`,
    );
  } else {
    console.log(
      `[vllm] prefix caching OFF (VLLM_ENABLE_PREFIX_CACHE=0) - Manthan cache reuse will stay N/A/0`,
    );
  }
  if (!omniServe) {
    const profile = resolveVllmCudagraphProfile({
      gpuPartitioned: caps.gpuPartitioned,
    });
    if (profile === "eager") {
      console.log(
        `[vllm] cudagraph profile=eager - --enforce-eager (no torch.compile / CUDA graphs)`,
      );
    } else if (process.env.VLLM_COMPILATION_CONFIG?.trim()) {
      console.log(
        `[vllm] cudagraph profile=custom - VLLM_COMPILATION_CONFIG override`,
      );
    } else if (profile === "full") {
      console.log(
        `[vllm] cudagraph profile=full - vLLM defaults (FULL_AND_PIECEWISE; can wedge Spot SSH)`,
      );
    } else if (profile === "graphs") {
      console.log(
        `[vllm] cudagraph profile=graphs - FULL_DECODE_ONLY sizes=${JSON.stringify(cudagraphCaptureSizes(parallelSlots))}`,
      );
    } else {
      console.log(
        `[vllm] cudagraph profile=lean - torch.compile on, CUDA graphs off (Spot-safe)`,
      );
    }
  }
  const isFp8 = /FP8/i.test(vllm.hfRepo);
  const venvBin = defaultVllmVenvBin();
  const pathNow = process.env.PATH || "";
  const pathDirs = pathNow.split(":").filter(Boolean);
  const cudaBin = resolveCudaBinDir();
  if (cudaBin) {
    if (!pathDirs.includes(cudaBin)) {
      console.log(`[vllm] nvcc found at ${cudaBin} - adding to PATH for FlashInfer`);
    }
  } else {
    console.warn(
      `[vllm] nvcc not found (CUDA_HOME=${process.env.CUDA_HOME || "unset"}). ` +
        `vLLM will disable FlashInfer: NVFP4 MoE falls back to VLLM_CUTLASS and ` +
        `attention loses the XQA decode kernel. Install the CUDA toolkit or the ` +
        `flashinfer-cubin package to keep decode on the fast kernels.`,
    );
  }
  // FlashInfer JIT looks up `ninja` on PATH; venv pip install lands in venv/bin.
  // It also shells out to `nvcc`, which lives outside the fleet VM's fixed PATH.
  const pathPrepend = [venvBin, ...(cudaBin ? [cudaBin] : [])].filter(
    (d) => !pathDirs.includes(d),
  );
  const compileJobs = resolveKernelCompileJobs();
  if (cudaBin) {
    console.log(
      `[vllm] FlashInfer JIT: MAX_JOBS=${compileJobs} (${cpus().length} cores) - ` +
        `first boot per GPU arch compiles kernels into ~/.cache/flashinfer`,
    );
  }
  const childEnv: NodeJS.ProcessEnv = {
    ...process.env,
    PATH: pathPrepend.length
      ? [...pathPrepend, ...pathDirs].join(":")
      : pathNow,
    // Set here rather than per-recipe so one host-shaped answer covers every model.
    MAX_JOBS: String(compileJobs),
    NVCC_THREADS: process.env.NVCC_THREADS?.trim() || "1",
    // Poolside recipe: required for Laguna FP8 GEMM on many GPUs.
    ...(isFp8
      ? {
          VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER:
            process.env.VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER ?? "0",
        }
      : {}),
    // Prefer agent-managed HF cache under MODELS_DIR when set.
    ...(process.env.MODELS_DIR
      ? {
          HF_HOME:
            process.env.HF_HOME ||
            join(process.env.MODELS_DIR, "hf"),
        }
      : {}),
    ...vllmLongContextEnv(modelId, maxModelLen),
  };
  ensureFlashinferCudaArchList(childEnv);
  // Preset env (e.g. DeepGEMM off on SM120 FP8) - do not clobber explicit user env.
  for (const [k, v] of Object.entries(vllm.env || {})) {
    if (childEnv[k] === undefined || childEnv[k] === "") childEnv[k] = v;
  }
  // PCIe multi-GPU: P2P custom kernels hang/fail WorkerProc on Blackwell.
  // Recipe may already set these; only fill blanks. Opt out: NCCL_P2P_DISABLE=0.
  const tpForEnv = Math.max(
    1,
    Number(process.env.VLLM_TENSOR_PARALLEL || caps.gpus.length || 1) || 1,
  );
  if (tpForEnv > 1 || isMinimaxM27Model(modelId)) {
    if (childEnv.NCCL_P2P_DISABLE === undefined || childEnv.NCCL_P2P_DISABLE === "") {
      childEnv.NCCL_P2P_DISABLE = "1";
    }
    if (childEnv.NCCL_IB_DISABLE === undefined || childEnv.NCCL_IB_DISABLE === "") {
      childEnv.NCCL_IB_DISABLE = "1";
    }
    console.log(
      `[vllm] multi-GPU PCIe: NCCL_P2P_DISABLE=${childEnv.NCCL_P2P_DISABLE} ` +
        `NCCL_IB_DISABLE=${childEnv.NCCL_IB_DISABLE} (dual RTX PRO 6000 / no NVLink)`,
    );
  }
  // Seccomp blocks py-spy; optional timed stack dumps (opt in only).
  {
    const every = process.env.MANTHAN_FAULTHANDLER_EVERY_S?.trim() || "0";
    if (every !== "0") {
      const pyPath = ensureVllmFaulthandlerPythonpath();
      const prevPp = childEnv.PYTHONPATH?.trim();
      childEnv.PYTHONPATH = prevPp ? `${pyPath}:${prevPp}` : pyPath;
      childEnv.MANTHAN_FAULTHANDLER_EVERY_S = every;
      childEnv.PYTHONFAULTHANDLER = childEnv.PYTHONFAULTHANDLER || "1";
      console.log(
        `[vllm] faulthandler every ${every}s via PYTHONPATH=${pyPath} ` +
          `(off unless MANTHAN_FAULTHANDLER_EVERY_S>0)`,
      );
    }
  }
  if (vllm.env?.VLLM_USE_DEEP_GEMM === "0") {
    console.log(
      `[vllm] DeepGEMM disabled for ${vllm.hfRepo} (SM120 FP8 SF layout; FlashInfer attn kept)`,
    );
  }
  // TP>1 imports flashinfer.comm before NCCL; broken 0.6.16-post3 wheels crash
  // WorkerProc on Python <=3.11. Patch in place if Fresh upgrade has not run yet.
  const venvPython = join(venvBin, "python");
  if (existsSync(venvPython)) ensureFlashinferCommPy310Safe(venvPython);
  // Model-neutral, env only, args untouched (30 Nov 2026). Prebuilt FlashInfer
  // kernels into the managed venv when the published wheels match it (MANTHAN_FLASHINFER_PRECOMPILED=0
  // disables). 4.2: every compile cache under this machine's GPU cache root (MANTHAN_GPU_CACHE=0
  // disables). Omni keeps its own tree and defaults.
  let gpuCache: ReturnType<typeof prepareGpuCache> = null;
  let cacheFacts: EngineCacheFacts | null = null;
  let flashinferPrecompiled = false;
  if (!omniServe) {
    if (existsSync(venvPython) && (launch.cmd[0] || "").startsWith(venvBin)) {
      const fi = await ensureFlashinferPrecompiled(venvPython, { env: childEnv });
      flashinferPrecompiled = fi.status === "installed" || fi.status === "present";
    }
    // Host and runtime facts first, so caches built for another GPU,
    // driver, CUDA, torch or engine version are discarded before the engine starts.
    if (!gpuCacheDisabled(childEnv)) cacheFacts = probeCacheFacts({ engine: "vllm", modelId, modelRevision: revisionFromArgs(args) || undefined, argv: args, pythonBin: join(venvBin, "python"), env: childEnv });
    gpuCache = prepareGpuCache("vllm", childEnv, { facts: cacheFacts });
    applyGpuCacheEnv(childEnv, gpuCache);
  }
  // Trusted shared kernel artifacts restored into the engine's working
  // cache root before start. No-op unless MANTHAN_ARTIFACT_CACHE=1; kinds already present locally are
  // left alone; any failure is a miss and the engine compiles as usual. Never blocks the boot.
  const artifactCtx = gpuCache
    ? {
        engine: "vllm" as const,
        modelId,
        modelRevision: revisionFromArgs(args) || undefined,
        argv: args,
        pythonBin: join(venvBin, "python"),
        env: childEnv,
        root: gpuCache.roots.working,
        facts: cacheFacts ?? undefined,
        notApplicable: vllmArtifactNotApplicable(vllm, childEnv),
        flashinferPrecompiled,
      }
    : null;
  let artifacts: RestoreSummary | null = null;
  if (artifactCtx) artifacts = await restoreArtifacts(artifactCtx).catch(() => null);
  // Deployment activity (29 Nov 2026): stdio is teed so loading / KV / server lines are reported
  // from vLLM's own log (engine-log-activity.ts); MANTHAN_ENGINE_LOG_ACTIVITY=0 restores inherit.
  const engineIo = engineStdio(childEnv);
  const child: Subprocess = Bun.spawn([...launch.cmd, ...args], {
    stdout: engineIo,
    stderr: engineIo,
    env: childEnv,
  });
  teeEngineOutput(child, "vllm", undefined, { kernelCacheWarm: (gpuCache?.evidence.files ?? 0) > 0 });

  const detach = attachLifecycle(child);
  // Measured download bytes for the pinned revision while vLLM fetches the weights.
  const stopDownloadReport = startModelDownloadReporter(vllm.hfRepo, { env: childEnv, revision: revisionFromArgs(args) });
  try {
    await waitForVllmReady(llamaUrl, child, vllmReadyTimeoutOverrideMs(modelId));
    stopDownloadReport();
    await reportVllmServerFacts(llamaUrl);
    void reportFleetBootEvent("readiness", "Warming GPU kernels with test requests", { detail: { stage: "readiness" } });
    const probe: VllmProbeOpts | undefined = omniServe
      ? { useChat: true }
      : undefined;
    await warmVllmKernels(
      llamaUrl,
      vllm.servedModelName || modelId,
      parallelSlots,
      maxModelLen,
      probe,
    );
    await smokeVllmInference(
      llamaUrl,
      vllm.servedModelName || modelId,
      probe,
    );
    await assertVllmStillServing(llamaUrl, child);
    void reportFleetBootEvent("readiness", "Readiness check passed: test request answered", { detail: { stage: "readiness" } });
    markEngineReady(childEnv);
    gpuCache?.afterReady();
    // Only an admin-marked Manthan reference machine uploads (to quarantine); others return at once.
    // Per-kind outcome logged and recorded for operators; never awaited, never blocks readiness.
    if (artifactCtx) void collectAndReport({ ...artifactCtx, facts: artifacts?.facts });
    console.log(
      `vLLM ready with ${modelId} at ${llamaUrl} - connecting to API`,
    );
    return {
      modelId,
      modelFamily: modelId,
      llamaUrl,
      modelPath: vllm.hfRepo,
      port,
      shardRole: "full",
      parallelSlots,
      runtimeKind: "vllm",
      /** Source of truth for /v1/models + compact% - matches --max-model-len. */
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
