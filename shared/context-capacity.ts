/**
 * Context-aware GPU fit (29 Nov 2026; architecture model rewritten after a review the
 * same day).
 *
 * For a GPU-deployable model on a GPU configuration, which context windows can it serve, and on
 * what evidence. Every answer carries its basis, strongest first:
 *
 *   validated     inference was measured at this context on this shape (a measured Product
 *                 Studio benchmark, passed in by the caller as `validatedMax`).
 *   initialized   the engine booted at this context on this shape and allocated its KV cache
 *                 (a recorded launch boot: `initializedMax`, or `bootedAt` below). A boot is
 *                 not proof of long-context quality or of concurrency.
 *   configured    at or below the context the serving recipe is sized for (agent vllm.ts /
 *                 sglang.ts caps) on the GPU size it was sized on. The recipe runs it by
 *                 default; it is not a measurement on this exact shape. Shown as "default".
 *   estimate      calculated compatibility: weights + per-token KV + per-request fixed state +
 *                 runtime overhead fit, on a shape where this runtime is known to run the model.
 *                 Never shown as validated or initialized.
 *   unknown       the calculation fits but the runtime is not known to run this model on this
 *                 GPU type (e.g. a B300-only recipe on RTX PRO 6000), or the tensor-parallel
 *                 split is not valid. Not offered.
 *   not_supported the calculation says it does not fit, or it is above the model's native
 *                 window or the platform launch maximum. Native limits apply whatever the
 *                 evidence or the KV figure.
 *
 * Memory model, per shape (gpuCount GPUs of usableGiB each, tensor parallel = gpuCount, which is
 * what the agent passes: vllm.ts buildVllmServeArgs, sglang.ts):
 *   vLLM:   budget = gpuCount x (usable x util - overhead) - weights
 *           (--gpu-memory-utilization covers weights, activations and CUDA graphs since v0.21)
 *   SGLang: budget = gpuCount x usable x memFractionStatic - weights
 *           (--mem-fraction-static covers weights and the KV pool; activations sit outside)
 *   A recipe that pins --kv-cache-memory gets exactly that per GPU (if the weights fit).
 *   per-token KV (all GPUs) =
 *     GQA: fullLayers x max(kvHeads, tp) x headDim x (K+V) x bytes   (KV heads replicate when tp > kvHeads)
 *     MLA: layers x latentBytes x tp                                 (the latent is replicated on every rank)
 *   per-request fixed = slidingLayers x window x slidingKvBytes + linear / Mamba recurrent state
 *   memory for N requests of C tokens: N x (C x perToken + fixed) <= budget
 * Weights are the pinned revision's safetensors (Hugging Face file list), rounded up, never down.
 * Overhead 4 GiB per GPU: measured on the Laguna boot (71.0 GiB non-KV against ~67 GiB weights).
 *
 * The concurrency figure is memory capacity only ("memory for about N full-length requests"),
 * capped by the recipe's own request limit. It is not a throughput or latency claim.
 *
 * Why this matters: a launch context is written to the machine as VLLM_MAX_MODEL_LEN
 * (gpu-gcp.ts gpuFreshStartupScript), which bypasses the recipe caps in the agent. So the
 * platform must only accept a context this table supports.
 */

import { GPU_SKUS, type GpuSkuId } from "./gpu-hardware";
import { isLongLaunchContext, longLaunchContextFor } from "./worker-context";

/** Context windows a customer may choose for every model, smallest first. One model may have a longer one ({@link contextLadderFor}). */
export const CONTEXT_LADDER = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144] as const;

/** The largest context a launch can request (gpu-gcp.ts clamps contextLimit here), but for a model's own long context (worker-context.ts). */
export const PLATFORM_MAX_LAUNCH_CONTEXT = 262_144;

/** The context windows to compare for this model: the shared ladder, plus its own long context when it has one. */
export function contextLadderFor(modelId: string): number[] {
  const long = longLaunchContextFor(modelId);
  return long == null ? [...CONTEXT_LADDER] : [...CONTEXT_LADDER, long];
}

/** Driver-reported memory per GPU (GiB), by the nominal size in GB. */
export const USABLE_GIB_PER_GPU: Record<number, number> = { 22.5: 22.5, 24: 22.5, 48: 46.0, 80: 79.0, 94: 93.0, 96: 94.97, 141: 139.0, 180: 178.0, 268: 268, 288: 268 };

/** Activation, CUDA graphs and runtime buffers per GPU, vLLM (measured on the Laguna boot). */
export const OVERHEAD_GIB_PER_GPU = 4;

const GiB = 2 ** 30;

/**
 * GPU families a recipe is known to run on: architecture, and for Blackwell the compute
 * capability, since sm120 (RTX PRO 6000), sm100 (B200) and sm103 (B300) take different kernels.
 */
export type GpuFamily = "ampere" | "ada" | "hopper" | "blackwell_sm120" | "blackwell_sm100" | "blackwell_sm103";

/** The family of an identified GPU (shared/gpu-hardware.ts). */
export function familyOfSku(sku: GpuSkuId): GpuFamily {
  const g = GPU_SKUS[sku];
  if (g.arch !== "blackwell") return g.arch;
  return g.computeCapability >= 12 ? "blackwell_sm120" : g.computeCapability >= 10.3 ? "blackwell_sm103" : "blackwell_sm100";
}

/**
 * The family of a per-GPU memory size when the GPU is not identified, only where the size names
 * one family. 24, 48 and 80 GB each cover an Ampere card without FP8 and an Ada or Hopper card
 * with it, so they are null (unknown), never guessed.
 */
export function gpuFamilyOf(vramGb: number): GpuFamily | null {
  if (vramGb >= 260) return "blackwell_sm103"; // B300 288 GB (268 GiB visible)
  if (vramGb >= 175) return "blackwell_sm100"; // B200 180/192 GB
  if (vramGb >= 95 && vramGb <= 97) return "blackwell_sm120"; // RTX PRO 6000 96 GB
  if (vramGb >= 93 && vramGb < 95) return "hopper"; // H100 NVL 94 GB
  if (vramGb >= 139 && vramGb <= 141) return "hopper"; // H200 141 GB
  return null;
}

/** The family of a shape: its identified GPU, else the memory size where that is unambiguous. */
export function shapeFamily(shape: GpuShape): GpuFamily | null {
  return shape.sku ? familyOfSku(shape.sku) : gpuFamilyOf(shape.vramGb);
}

/** Native tensor-core precision a recipe needs, from its quantization (MXFP4 also runs on older GPUs). */
export function precisionNeeds(m: Pick<ModelMemory, "quant">): { fp8: boolean; fp4: boolean } {
  return { fp8: /\bFP8\b/.test(m.quant), fp4: /\bNVFP4\b|\bFP4 mixed\b/.test(m.quant) };
}

export type ModelMemory = {
  runtime: "vllm" | "sglang";
  /** Weights resident on the GPUs, GiB, rounded up (pinned revision's safetensors). */
  weightsGiB: number;
  weightsNote: string;
  /** Per-token KV, tensor parallel 1, bytes. null: not computable, so no estimate above the recipe size. */
  kvBytesPerToken: number | null;
  /** How the per-token KV replicates under tensor parallel. */
  kvSplit: { kind: "gqa"; kvHeads: number } | { kind: "mla" };
  /** Fixed bytes per request whatever its length: sliding-window KV and linear / Mamba state. */
  fixedBytesPerRequest: number;
  /** How the KV figures are derived (architecture). */
  kvNote: string;
  /** Attention heads: tensor parallel must divide them. */
  attentionHeads: number;
  /** vLLM --gpu-memory-utilization, or SGLang --mem-fraction-static. */
  gpuMemoryUtilization: number;
  /** A recipe that pins --kv-cache-memory (GiB per GPU). */
  kvCacheMemoryGiB?: number;
  /** Runtime overhead per GPU when it differs from OVERHEAD_GIB_PER_GPU (GiB, from the recipe notes). */
  overheadGiBPerGpu?: number;
  /** The recipe's own request limit (--max-num-seqs / --max-running-requests), when it sets one. */
  recipeMaxRequests?: number;
  /** Requests the engine admits at once at the model's long launch context (the agent's --max-num-seqs). */
  longContextMaxRequests?: number;
  /** The context the serving recipe is sized for (agent vllm.ts / sglang.ts). */
  configuredContext: number;
  /** The smallest GPU memory (GB, one GPU) the recipe was sized on. */
  configuredOnVramGb: number;
  /** GPU families this runtime and recipe are known to run the model on. Others: "unknown". */
  families: GpuFamily[];
  /** Recorded engine boots: per-GPU GB x count -> context the boot ran at (evidence, not inference). */
  bootedAt?: Array<{ vramGb: number; gpuCount: number; contextTokens: number; evidence: string }>;
  /** The model's native window as the platform enforces it (shared/model-limits.ts). */
  nativeContext: number;
  /** Quantization the recipe serves (weights / KV). */
  quant: string;
};

const ALL_CUDA: GpuFamily[] = ["ampere", "ada", "hopper", "blackwell_sm120", "blackwell_sm100", "blackwell_sm103"];
const BLACKWELL: GpuFamily[] = ["blackwell_sm120", "blackwell_sm100", "blackwell_sm103"];
/** FP8 weights need Ada / Hopper / Blackwell tensor cores (A100, A6000 and RTX 3090 have no FP8). */
const FP8_CAPABLE: GpuFamily[] = ["ada", "hopper", "blackwell_sm120", "blackwell_sm100", "blackwell_sm103"];

/** Gated DeltaNet state per layer: value heads x key dim x value dim x fp32, plus the short conv. */
const deltanetState = (layers: number, vHeads: number, kHeads: number, kDim = 128, vDim = 128, convK = 4) =>
  layers * (vHeads * kDim * vDim * 4 + (2 * kHeads * kDim + vHeads * vDim) * (convK - 1) * 2);
/** Mamba-2 state per layer: heads x head dim x state x bytes, plus the conv over (heads x dim + 2 x groups x state). */
const mambaState = (layers: number, heads: number, headDim: number, state: number, groups: number, bytes: number, convK = 4) =>
  layers * (heads * headDim * state * bytes + (heads * headDim + 2 * groups * state) * (convK - 1) * 2);

/**
 * GPU-deployable chat models. Architecture from each pinned config.json / params.json (fetched
 * 29 Nov 2026), weights from the Hugging Face file list at the pinned revision, recipe values
 * from apps/agent/src/runtimes/vllm.ts and sglang.ts (a test asserts the caps stay equal).
 */
export const MODEL_MEMORY: Record<string, ModelMemory> = {
  "gpt-oss-20b": {
    runtime: "vllm",
    weightsGiB: 13,
    weightsNote: "12.8 GiB MXFP4 safetensors at rev 6cee5e81",
    // 24 layers alternate 128-token sliding window and full attention.
    kvBytesPerToken: 12 * 8 * 64 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 8 },
    fixedBytesPerRequest: 12 * 128 * 8 * 64 * 2 * 2,
    kvNote: "12 full-attention layers x 8 KV heads x 64 x K+V x BF16; 12 sliding layers hold 128 tokens each",
    attentionHeads: 64,
    gpuMemoryUtilization: 0.9,
    configuredContext: 32_768,
    configuredOnVramGb: 24,
    families: ALL_CUDA,
    bootedAt: [{ vramGb: 24, gpuCount: 1, contextTokens: 32_768, evidence: "LAUNCH_SHAPE_CONTEXT_MEASURED l4-24 (prod 26 Nov 2026)" }],
    nativeContext: 131_072,
    quant: "MXFP4 weights, BF16 KV",
  },
  "gemma-4-12b": {
    runtime: "vllm",
    weightsGiB: 10,
    weightsNote: "9.6 GiB W4A16 QAT safetensors at rev 1d2c2d7f",
    // 48 layers: 40 sliding (window 1024, 8 KV heads x 256) and 8 global (1 KV head x 512).
    // K and V counted separately even though attention_k_eq_v is set (conservative).
    kvBytesPerToken: 8 * 1 * 512 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 1 },
    fixedBytesPerRequest: 40 * 1024 * 8 * 256 * 2 * 2,
    kvNote: "8 global layers x 1 KV head x 512 x K+V x BF16; 40 sliding layers hold 1,024 tokens each (needs vLLM's hybrid KV manager; without it every layer is full length, ~11 GiB at 32K)",
    attentionHeads: 16,
    gpuMemoryUtilization: 0.9,
    configuredContext: 32_768,
    configuredOnVramGb: 24,
    families: ALL_CUDA,
    nativeContext: 262_144,
    quant: "W4A16 (QAT) weights, BF16 KV",
  },
  "qwen3.8-27b": {
    runtime: "vllm",
    weightsGiB: 30,
    weightsNote: "28.7 GiB FP8 safetensors (vision tower included)",
    kvBytesPerToken: 16 * 4 * 256 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 4 },
    fixedBytesPerRequest: deltanetState(48, 48, 16),
    kvNote: "Hybrid: 16 of 64 layers full attention (4 KV heads x 256, BF16 KV); 48 Gated DeltaNet layers keep a fixed fp32 state",
    attentionHeads: 24,
    gpuMemoryUtilization: 0.9,
    configuredContext: 131_072,
    configuredOnVramGb: 96,
    families: FP8_CAPABLE,
    nativeContext: 262_144,
    quant: "FP8 weights, BF16 KV",
  },
  "qwen3.6-35b-a3b": {
    runtime: "vllm",
    weightsGiB: 36,
    weightsNote: "34.9 GiB FP8 safetensors",
    kvBytesPerToken: 10 * 2 * 256 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: deltanetState(30, 32, 16),
    kvNote: "Hybrid: 10 of 40 layers full attention (2 KV heads x 256, BF16 KV); 30 Gated DeltaNet layers keep a fixed fp32 state",
    attentionHeads: 16,
    gpuMemoryUtilization: 0.9,
    configuredContext: 131_072,
    configuredOnVramGb: 96,
    families: FP8_CAPABLE,
    nativeContext: 262_144,
    quant: "FP8 weights, BF16 KV",
  },
  "gemma-4-26b-a4b": {
    runtime: "vllm",
    weightsGiB: 49,
    weightsNote: "48.1 GiB BF16 safetensors",
    kvBytesPerToken: 5 * 2 * 512 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: 25 * 1024 * 8 * 256 * 2 * 2,
    kvNote: "5 global layers x 2 KV heads x 512 x K+V x BF16; 25 sliding layers hold 1,024 tokens each (hybrid KV manager)",
    attentionHeads: 16,
    gpuMemoryUtilization: 0.9,
    configuredContext: 65_536,
    configuredOnVramGb: 96,
    families: ALL_CUDA,
    nativeContext: 262_144,
    quant: "BF16 weights and KV",
  },
  // Gemma 4 31B (google/gemma-4-31B-it@842da379 config.json, text_config): 60 layers, 10 full
  // attention (every 6th; num_global_key_value_heads 4 x global_head_dim 512) and 50 sliding
  // (sliding_window 1024; num_key_value_heads 16 x head_dim 256); 32 attention heads.
  // KV figures are estimates (no boot yet): K and V counted separately although
  // attention_k_eq_v is set (conservative), and the sliding layers are costed at the window
  // only, which needs vLLM's hybrid KV manager (without it every layer is full length).
  //   per token  = 10 x 4 x 512 x 2 x 2 B = 81,920 B (80 KiB); 262,144 tokens = 20 GiB
  //   per request = 50 x 1,024 x 16 x 256 x 2 x 2 B = 800 MiB
  "gemma-4-31b-bf16": {
    runtime: "vllm",
    weightsGiB: 59,
    weightsNote: "58.25 GiB BF16 safetensors at rev 842da379 (vision tower included)",
    kvBytesPerToken: 10 * 4 * 512 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 4 },
    fixedBytesPerRequest: 50 * 1024 * 16 * 256 * 2 * 2,
    kvNote: "Estimate: 10 global layers x 4 KV heads x 512 x K+V x BF16; 50 sliding layers hold 1,024 tokens each (hybrid KV manager). 1x 96 GB: ~24.4 GiB KV budget, memory for ~1.17 requests at 262,144",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.92,
    configuredContext: 131_072,
    configuredOnVramGb: 96,
    families: ALL_CUDA,
    nativeContext: 262_144,
    quant: "BF16 weights and KV",
  },
  "gemma-4-31b-fp8": {
    runtime: "vllm",
    weightsGiB: 31,
    weightsNote: "30.98 GiB FP8 safetensors at rev d4ab4f57 (vision tower, embeddings and lm_head stay BF16)",
    kvBytesPerToken: 10 * 4 * 512 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 4 },
    fixedBytesPerRequest: 50 * 1024 * 16 * 256 * 2 * 2,
    kvNote: "Estimate: 10 global layers x 4 KV heads x 512 x K+V x BF16; 50 sliding layers hold 1,024 tokens each (hybrid KV manager). 1x 48 GB L40S: ~6.4 GiB KV budget, memory for ~1.9 requests at 32,768",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.9,
    configuredContext: 32_768,
    configuredOnVramGb: 48,
    families: FP8_CAPABLE,
    nativeContext: 262_144,
    quant: "FP8 weights, BF16 KV",
  },
  "nemotron-3.5-super-vl": {
    runtime: "vllm",
    weightsGiB: 72,
    weightsNote: "69.9 GiB NVFP4 safetensors (vision included)",
    kvBytesPerToken: 8 * 2 * 128 * 2 * 1,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: mambaState(40, 128, 64, 128, 8, 4),
    kvNote: "Hybrid Mamba: 8 attention layers x 2 KV heads x 128 x K+V x FP8; 40 Mamba-2 layers keep a fixed state (fp32 assumed)",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.92,
    configuredContext: 32_768,
    configuredOnVramGb: 96,
    families: BLACKWELL,
    nativeContext: 1_048_576,
    quant: "NVFP4 weights, FP8 KV",
  },
  "gpt-oss-120b": {
    runtime: "vllm",
    weightsGiB: 61,
    weightsNote: "60.8 GiB MXFP4 safetensors at rev b5c939de",
    kvBytesPerToken: 18 * 8 * 64 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 8 },
    fixedBytesPerRequest: 18 * 128 * 8 * 64 * 2 * 2,
    kvNote: "18 full-attention layers x 8 KV heads x 64 x K+V x BF16; 18 sliding layers hold 128 tokens each",
    attentionHeads: 64,
    gpuMemoryUtilization: 0.9,
    configuredContext: 65_536,
    configuredOnVramGb: 96,
    families: ALL_CUDA,
    nativeContext: 131_072,
    quant: "MXFP4 weights, BF16 KV",
  },
  "qwen3-coder-next": {
    runtime: "vllm",
    weightsGiB: 76,
    weightsNote: "74.9 GiB FP8 safetensors at rev da6e2ed2",
    kvBytesPerToken: 12 * 2 * 256 * 2 * 1,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: deltanetState(36, 32, 16),
    kvNote: "Hybrid: 12 of 48 layers full attention (2 KV heads x 256, FP8 KV); 36 Gated DeltaNet layers keep a fixed fp32 state",
    attentionHeads: 16,
    gpuMemoryUtilization: 0.9,
    configuredContext: 131_072,
    configuredOnVramGb: 96,
    families: FP8_CAPABLE,
    nativeContext: 262_144,
    quant: "FP8 weights and KV",
  },
  "qwen3-next-80b-a3b-thinking": {
    runtime: "vllm",
    weightsGiB: 77,
    weightsNote: "76.4 GiB FP8 safetensors",
    kvBytesPerToken: 12 * 2 * 256 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: deltanetState(36, 32, 16),
    kvNote: "Hybrid: 12 of 48 layers full attention (2 KV heads x 256, BF16 KV); 36 Gated DeltaNet layers keep a fixed fp32 state. The recipe pins --kv-cache-memory 15 GiB",
    attentionHeads: 16,
    gpuMemoryUtilization: 0.85,
    kvCacheMemoryGiB: 15,
    overheadGiBPerGpu: 2,
    configuredContext: 65_536,
    configuredOnVramGb: 96,
    families: FP8_CAPABLE,
    nativeContext: 262_144,
    quant: "FP8 weights, BF16 KV",
  },
  "qwen3.5-122b-a10b": {
    runtime: "sglang",
    weightsGiB: 78,
    weightsNote: "77.8 GiB NVFP4 safetensors (multimodal weights stay loaded)",
    kvBytesPerToken: 12 * 2 * 256 * 2 * 1,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: deltanetState(36, 64, 16),
    kvNote: "Hybrid: 12 of 48 layers full attention (2 KV heads x 256, FP8 KV); 36 Gated DeltaNet layers keep a fixed state",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.85,
    recipeMaxRequests: 1,
    configuredContext: 131_072,
    configuredOnVramGb: 96,
    families: ["blackwell_sm120", "blackwell_sm100"],
    nativeContext: 262_144,
    quant: "NVFP4 weights, FP8 KV",
  },
  "puzzle-75b-a9b": {
    runtime: "vllm",
    weightsGiB: 50,
    weightsNote: "49.8 GiB NVFP4 safetensors",
    kvBytesPerToken: 8 * 2 * 128 * 2 * 2,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    fixedBytesPerRequest: mambaState(40, 128, 64, 96, 8, 2),
    kvNote: "Hybrid Mamba: 8 attention layers x 2 KV heads x 128 x K+V x BF16; 40 Mamba-2 layers keep an fp16 state (--mamba_ssm_cache_dtype float16)",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.7,
    configuredContext: 32_768,
    configuredOnVramGb: 96,
    families: BLACKWELL,
    nativeContext: 131_072,
    quant: "NVFP4 weights, BF16 KV",
  },
  "mistral-small-4": {
    runtime: "vllm",
    weightsGiB: 67,
    weightsNote: "65.9 GiB NVFP4 consolidated weights at rev 45331841",
    // MLA: kv_lora_rank 256 + qk_rope_head_dim 64, BF16, one latent per layer.
    kvBytesPerToken: 36 * (256 + 64) * 2,
    kvSplit: { kind: "mla" },
    fixedBytesPerRequest: 0,
    kvNote: "MLA: 36 layers x (256 latent + 64 rope) x BF16, replicated on every tensor-parallel rank",
    attentionHeads: 32,
    gpuMemoryUtilization: 0.78,
    configuredContext: 65_536,
    configuredOnVramGb: 96,
    families: BLACKWELL,
    nativeContext: 131_072,
    quant: "NVFP4 weights, BF16 KV",
  },
  "laguna-s-2.1": {
    runtime: "vllm",
    weightsGiB: 67,
    weightsNote: "~67 GiB NVFP4 at rev 07614121b (Hub main is 92.8 GiB and does not fit one 96 GB GPU)",
    kvBytesPerToken: 12 * 8 * 128 * 2 * 1,
    kvSplit: { kind: "gqa", kvHeads: 8 },
    fixedBytesPerRequest: 36 * 512 * 8 * 128 * 2 * 1,
    kvNote: "12 full-attention layers x 8 KV heads x 128 x K+V x FP8; 36 sliding layers hold 512 tokens each",
    attentionHeads: 48,
    gpuMemoryUtilization: 0.93,
    configuredContext: 262_144,
    configuredOnVramGb: 96,
    families: BLACKWELL,
    bootedAt: [{ vramGb: 96, gpuCount: 1, contextTokens: 262_144, evidence: "1x RTX PRO 6000 boot at 262,144 (71.0 GiB non-KV, ~17 GiB KV; vllm.ts Laguna recipe notes)" }],
    nativeContext: 262_144,
    quant: "NVFP4 weights, FP8 KV",
  },
  "glm-5.3-flash-selfhost": {
    runtime: "vllm",
    weightsGiB: 185,
    weightsNote: "184.3 GiB NVFP4 safetensors at rev 4756632d",
    // 11 DeepSeek-sparse-attention layers: MLA latent 512 (fp8_ds_mla 656 B) + indexer key 132 B.
    kvBytesPerToken: 11 * 788,
    kvSplit: { kind: "mla" },
    fixedBytesPerRequest: 34 * 64 * 128 * 128 * 4,
    kvNote: "11 sparse-attention layers x 788 B (MLA latent in vLLM's fp8_ds_mla layout + indexer key); 34 KDA linear layers keep a fixed fp32 state (~143 MB per request)",
    attentionHeads: 64,
    gpuMemoryUtilization: 0.92,
    overheadGiBPerGpu: 20,
    configuredContext: 262_144,
    configuredOnVramGb: 288,
    families: ["blackwell_sm103"],
    bootedAt: [{ vramGb: 288, gpuCount: 1, contextTokens: 262_144, evidence: "1x B300 boot READY at 262,144, 27 Nov 2026 (instance e3Bq5KDq..., tool-call run passed)" }],
    nativeContext: 1_048_576,
    quant: "NVFP4 weights, FP8 KV",
  },
  "deepseek-v4-flash-0731-selfhost": {
    runtime: "vllm",
    weightsGiB: 156,
    weightsNote: "166.9 GB download; ~156 GiB resident (MTP shards dropped while speculative decoding is off)",
    kvBytesPerToken: 3_900,
    kvSplit: { kind: "mla" },
    fixedBytesPerRequest: 43 * 128 * 576,
    kvNote: "Estimate: compressed MLA (1 in 4 tokens on 21 layers, 1 in 128 on 20) + indexer key, FP8, ~3.8-3.9 KB per token; 128-token sliding window per layer",
    attentionHeads: 64,
    gpuMemoryUtilization: 0.92,
    overheadGiBPerGpu: 20,
    recipeMaxRequests: 4,
    configuredContext: 262_144,
    configuredOnVramGb: 288,
    families: ["blackwell_sm103"],
    bootedAt: [{ vramGb: 288, gpuCount: 1, contextTokens: 262_144, evidence: "1x B300 acceptance boot, 27 Nov 2026 (pod ghm507...; streaming passed at 1-4 concurrent, stalled at 8)" }],
    nativeContext: 1_048_576,
    quant: "FP8 / FP4 mixed weights, FP8 KV",
  },
  // nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 @02462641 config.json: 108 layers = 48 Mamba-2,
  // 48 MoE, 12 attention (2 KV heads x 128). Calculated, never started. overheadGiBPerGpu is the
  // figure the two other B300 recipes needed.
  "nemotron-3-ultra-selfhost": {
    runtime: "vllm",
    weightsGiB: 329,
    weightsNote: "328.1 GiB NVFP4 safetensors at rev 02462641 (the unused MTP layer is counted)",
    kvBytesPerToken: 12 * 2 * 128 * 2 * 1,
    kvSplit: { kind: "gqa", kvHeads: 2 },
    // Twice: with prefix caching a request holds its running state and one cached checkpoint.
    fixedBytesPerRequest: 2 * mambaState(48, 256, 64, 128, 8, 4),
    kvNote: "Estimate: 12 attention layers x 2 KV heads x 128 x K+V x FP8; 48 Mamba-2 layers keep a fixed fp32 state",
    attentionHeads: 64,
    gpuMemoryUtilization: 0.9,
    overheadGiBPerGpu: 20,
    recipeMaxRequests: 16,
    // At 1,048,576 tokens a request is 6 GiB of KV + 0.76 GiB of state, and the budget is about
    // 113.4 GiB, so memory holds 16. The engine admits 4 (resolveVllmParallelSlots), so 4 is shown.
    longContextMaxRequests: 4,
    configuredContext: 262_144,
    configuredOnVramGb: 288,
    families: ["blackwell_sm103"],
    // The window without an override. 1,048,576 is the separate choice in worker-context.ts.
    nativeContext: 262_144,
    quant: "NVFP4 weights, FP8 KV",
  },
};

export type ContextBasis = "validated" | "initialized" | "configured" | "estimate" | "not_supported" | "unknown";

/**
 * A machine: GPU memory (GB, one GPU), GPU count (= tensor parallel, as the agent passes it), and
 * the identified GPU when known (shared/gpu-hardware.ts). Without `sku` the family
 * comes from memory size only where that is unambiguous.
 */
export type GpuShape = { vramGb: number; gpuCount: number; sku?: GpuSkuId | null };

/**
 * The strict estimate (used when the operator does not own the machine) is stricter than the
 * own-machine rule: the GPU must be
 * identified, a multi-GPU split needs a GPU-to-GPU link, and a calculated fit needs this much
 * memory headroom (memory for at least 1.1 full-length requests).
 */
export const STRICT_ESTIMATE_HEADROOM = 1.1;

export type ContextFit = {
  contextTokens: number;
  basis: ContextBasis;
  /** A customer may choose it (validated, initialized, configured or estimate). */
  selectable: boolean;
  /** Memory for this many full-length requests at once (capped by the recipe's limit). null: not computable. */
  maxConcurrency: number | null;
  /** Plain words for the customer. */
  label: string;
};

export type CapacityEstimate = {
  /** GiB left for the KV cache and per-request state across all GPUs. */
  kvBudgetGiB: number;
  /** KV tokens one request of `contextTokens` could use (null: KV per token not recorded). */
  kvTokens: number | null;
  weightsFit: boolean;
  /** Tensor parallel this shape implies is valid for the model. */
  tpValid: boolean;
  /** This runtime is known to run the model on this GPU family. */
  familyKnown: boolean;
};

/** The runtime is known to run this model on the shape's GPU family (an unidentified family: no). */
function familyKnownFor(m: ModelMemory, shape: GpuShape): boolean {
  const f = shapeFamily(shape);
  return f != null && m.families.includes(f);
}

function usablePerGpu(vramGb: number): number {
  return USABLE_GIB_PER_GPU[vramGb] ?? vramGb * 0.97;
}

/** The recipe was sized on this GPU size or larger (a 24 GB class reports 22.5 GiB). */
function sizedOn(m: ModelMemory, shape: GpuShape): boolean {
  return shape.vramGb >= m.configuredOnVramGb - 2;
}

/** Tensor parallel must divide the attention heads, and the KV heads either way. */
export function tpValidFor(m: ModelMemory, tp: number): boolean {
  if (tp <= 1) return true;
  if (m.attentionHeads % tp !== 0) return false;
  if (m.kvSplit.kind === "gqa") return m.kvSplit.kvHeads % tp === 0 || tp % m.kvSplit.kvHeads === 0;
  return true;
}

/** Per-token KV bytes across all GPUs at this tensor parallel. */
export function kvBytesPerTokenAt(m: ModelMemory, tp: number): number | null {
  if (m.kvBytesPerToken == null) return null;
  if (m.kvSplit.kind === "mla") return m.kvBytesPerToken * Math.max(1, tp);
  const h = m.kvSplit.kvHeads;
  return (m.kvBytesPerToken * Math.max(h, tp)) / h;
}

/** GiB left for KV + per-request state on this shape. Negative: the weights do not fit. */
export function kvBudgetGiB(m: ModelMemory, shape: GpuShape): number {
  const usable = usablePerGpu(shape.vramGb);
  const n = Math.max(1, shape.gpuCount);
  const overhead = m.overheadGiBPerGpu ?? (m.runtime === "sglang" ? 0 : OVERHEAD_GIB_PER_GPU);
  if (m.kvCacheMemoryGiB != null) {
    const fits = n * (usable - overhead) - m.weightsGiB - n * m.kvCacheMemoryGiB >= 0;
    return fits ? n * m.kvCacheMemoryGiB : -1;
  }
  return n * (usable * m.gpuMemoryUtilization - overhead) - m.weightsGiB;
}

/** Memory for how many requests of this length (fractional). null: KV per token not recorded. */
export function memoryConcurrency(m: ModelMemory, shape: GpuShape, contextTokens: number): number | null {
  const per = kvBytesPerTokenAt(m, shape.gpuCount);
  if (per == null) return null;
  const budget = kvBudgetGiB(m, shape);
  if (budget <= 0) return 0;
  return (budget * GiB) / (contextTokens * per + m.fixedBytesPerRequest);
}

/** Memory left for the KV cache on this shape, and what the runtime would be. */
export function capacityFor(modelId: string, shape: GpuShape): CapacityEstimate | null {
  const m = MODEL_MEMORY[modelId];
  if (!m) return null;
  const budget = kvBudgetGiB(m, shape);
  const per = kvBytesPerTokenAt(m, shape.gpuCount);
  return {
    kvBudgetGiB: Math.round(budget * 100) / 100,
    kvTokens: per == null ? null : budget > 0 ? Math.floor((budget * GiB - m.fixedBytesPerRequest) / per) : 0,
    weightsFit: budget > 0,
    tpValid: tpValidFor(m, shape.gpuCount),
    familyKnown: familyKnownFor(m, shape),
  };
}

const LABEL: Record<ContextBasis, string> = {
  validated: "Validated: inference measured at this context on this GPU",
  initialized: "Initialized: the engine started at this context on this GPU; long-context inference not yet validated",
  configured: "Default configuration, not yet validated on this GPU",
  estimate: "Calculated to fit from model memory, not yet started or validated",
  not_supported: "Does not fit or cannot run on this GPU",
  unknown: "Not yet sized or supported for this GPU",
};

/** The largest recorded boot for this model on this exact shape, or null. */
export function bootedMax(m: ModelMemory, shape: GpuShape): number | null {
  // Same GPU count and the same GPU size (24 GB and the 22.5 GiB L4 count as one; 288 GB and 268 GiB B300 too).
  const hits = (m.bootedAt ?? []).filter((b) => b.gpuCount === shape.gpuCount && (Math.abs(b.vramGb - shape.vramGb) <= 2 || usablePerGpu(b.vramGb) === usablePerGpu(shape.vramGb)));
  return hits.length ? Math.max(...hits.map((b) => b.contextTokens)) : null;
}

/**
 * Every ladder context for this model on this shape, with its basis.
 * `validatedMax`: the largest context a measured inference covers for this model and shape.
 * `initializedMax`: the largest context a recorded launch boot ran at on this shape.
 * `shapeCeiling`: a recorded hard ceiling for this model on this shape, above which nothing is
 * offered whatever the estimate says.
 */
export function contextFits(
  modelId: string,
  shape: GpuShape,
  opts: { validatedMax?: number | null; initializedMax?: number | null; shapeCeiling?: number | null; strict?: boolean } = {},
): ContextFit[] {
  const m = MODEL_MEMORY[modelId];
  if (!m) return [];
  const budget = kvBudgetGiB(m, shape);
  const tpOk = tpValidFor(m, shape.gpuCount);
  const familyOk = familyKnownFor(m, shape);
  const strict = opts.strict === true;
  const sku = shape.sku ? GPU_SKUS[shape.sku] : null;
  // Managed: the GPU must be identified, and a split across GPUs needs a GPU-to-GPU link.
  const strictUnknown = strict && (!sku || (shape.gpuCount > 1 && sku.interconnect === "pcie"));
  const sizedFor = sizedOn(m, shape) && shape.gpuCount >= 1;
  const booted = Math.max(opts.initializedMax ?? 0, bootedMax(m, shape) ?? 0) || null;
  return contextLadderFor(modelId).map((c): ContextFit => {
    const long = isLongLaunchContext(modelId, c);
    const memConc = memoryConcurrency(m, shape, c);
    const conc = memConc == null ? null : Math.floor(Math.min(memConc, (long ? m.longContextMaxRequests : undefined) ?? m.recipeMaxRequests ?? Number.POSITIVE_INFINITY) * 10) / 10;
    const fit = (basis: ContextBasis): ContextFit => ({
      contextTokens: c,
      basis,
      selectable: basis === "validated" || basis === "initialized" || basis === "configured" || basis === "estimate",
      // Below one full-length request the figure is left out rather than shown as less than one.
      maxConcurrency: basis === "not_supported" || basis === "unknown" || conc == null || conc < 1 ? null : conc,
      label: LABEL[basis],
    });
    // Native and platform limits apply whatever the evidence or the KV figure. The model's own long
    // context is the documented exception to both, and to the shape row that records them.
    if (!long && (c > m.nativeContext || c > PLATFORM_MAX_LAUNCH_CONTEXT)) return fit("not_supported");
    if (budget <= 0) return fit("not_supported");
    if (opts.shapeCeiling != null && c > opts.shapeCeiling && !(long && opts.shapeCeiling > 0)) return fit("not_supported");
    if (strictUnknown) return fit("unknown");
    // Evidence beats arithmetic: measured inference, then a recorded boot on this shape.
    if (opts.validatedMax != null && c <= opts.validatedMax) return fit("validated");
    if (booted != null && c <= booted) return fit("initialized");
    // Tensor parallel that does not divide the heads cannot start at all.
    if (!tpOk) return fit("not_supported");
    // A computed misfit is refused even at or below the recipe default: the default was sized
    // on one GPU and is not a measurement on this one.
    if (memConc != null && memConc < 1) return fit("not_supported");
    if (!familyOk) return fit("unknown");
    if (sizedFor && c <= m.configuredContext && shape.gpuCount === 1) return fit("configured");
    if (memConc == null) return fit("unknown");
    return fit(memConc >= (strict ? STRICT_ESTIMATE_HEADROOM : 1) ? "estimate" : "not_supported");
  });
}

/**
 * Any context value (not only the ladder) on a customer's own machine. Native limits always
 * apply (review 29 Nov 2026: enforce native limits even when KV is unknown). Above the
 * native check: allowed at or below evidence or the recipe default; refused when the calculation
 * says it does not fit; allowed when the KV figure is unknown (it is the customer's machine and
 * their choice), but the caller must not present that as confirmed (`confirmed: false`).
 */
export function ownMachineContextFits(
  modelId: string,
  shape: GpuShape,
  contextTokens: number,
  opts: { validatedMax?: number | null; nativeContext?: number | null } = {},
): { ok: true; confirmed: boolean } | { ok: false; maxTokens: number; reason: "native" | "memory" | "tensor_parallel" } {
  const m = MODEL_MEMORY[modelId];
  const native = m?.nativeContext ?? opts.nativeContext ?? null;
  if (native != null && contextTokens > native && !(m && isLongLaunchContext(modelId, contextTokens))) return { ok: false, maxTokens: native, reason: "native" };
  if (!m || !(shape.vramGb > 0) || !(shape.gpuCount > 0)) return { ok: true, confirmed: false };
  if (opts.validatedMax != null && contextTokens <= opts.validatedMax) return { ok: true, confirmed: true };
  const booted = bootedMax(m, shape);
  if (booted != null && contextTokens <= booted) return { ok: true, confirmed: true };
  // The engine refuses a tensor-parallel split that does not divide the attention heads.
  if (!tpValidFor(m, shape.gpuCount)) return { ok: false, maxTokens: 0, reason: "tensor_parallel" };
  const conc = memoryConcurrency(m, shape, contextTokens);
  // A computed misfit is refused even at or below the recipe default.
  if (conc != null && conc < 1) {
    const cap = capacityFor(modelId, shape)!;
    return { ok: false, maxTokens: Math.max(0, Math.min(cap.kvTokens ?? 0, m.nativeContext)), reason: "memory" };
  }
  const familyOk = familyKnownFor(m, shape);
  if (familyOk && sizedOn(m, shape) && shape.gpuCount === 1 && contextTokens <= m.configuredContext) return { ok: true, confirmed: true };
  if (conc == null) return { ok: true, confirmed: false };
  return { ok: true, confirmed: familyOk };
}

/** The largest selectable context, preferring evidence. */
export function bestContext(fits: ContextFit[]): { validated: number | null; initialized: number | null; configured: number | null; estimate: number | null; max: number | null } {
  const top = (b: ContextBasis) => fits.filter((f) => f.basis === b).reduce<number | null>((a, f) => Math.max(a ?? 0, f.contextTokens), null);
  const validated = top("validated");
  const initialized = top("initialized");
  const configured = top("configured");
  const estimate = top("estimate");
  return { validated, initialized, configured, estimate, max: Math.max(validated ?? 0, initialized ?? 0, configured ?? 0, estimate ?? 0) || null };
}

/** Is this exact context selectable for this model on this shape? A context off the ladder is refused. */
export function contextSelectable(
  modelId: string,
  shape: GpuShape,
  contextTokens: number,
  opts: { validatedMax?: number | null; initializedMax?: number | null; shapeCeiling?: number | null; strict?: boolean } = {},
): ContextFit | null {
  const f = contextFits(modelId, shape, opts).find((x) => x.contextTokens === contextTokens) ?? null;
  return f && f.selectable ? f : null;
}

/** Machine shapes the context matrix compares (per-GPU GB x count). */
export const REFERENCE_SHAPES: Array<GpuShape & { name: string }> = [
  { name: "1x 24 GB (L4)", vramGb: 24, gpuCount: 1, sku: "l4" },
  { name: "1x 48 GB (L40S)", vramGb: 48, gpuCount: 1, sku: "l40s" },
  { name: "1x 48 GB (RTX A6000)", vramGb: 48, gpuCount: 1, sku: "rtx_a6000" },
  { name: "1x 80 GB (A100)", vramGb: 80, gpuCount: 1, sku: "a100_80" },
  { name: "1x 80 GB (H100)", vramGb: 80, gpuCount: 1, sku: "h100_80" },
  { name: "1x 96 GB (RTX PRO 6000)", vramGb: 96, gpuCount: 1, sku: "rtx_pro_6000" },
  { name: "1x 141 GB (H200)", vramGb: 141, gpuCount: 1, sku: "h200" },
  { name: "2x 96 GB (RTX PRO 6000)", vramGb: 96, gpuCount: 2, sku: "rtx_pro_6000" },
  { name: "1x 288 GB (B300)", vramGb: 288, gpuCount: 1, sku: "b300" },
  { name: "4x 96 GB (RTX PRO 6000)", vramGb: 96, gpuCount: 4, sku: "rtx_pro_6000" },
  { name: "2x 288 GB (B300)", vramGb: 288, gpuCount: 2, sku: "b300" },
];

/** The smallest reference shape (by total memory) that serves this context, with its fit. null: none. */
export function minimumShapeFor(modelId: string, contextTokens: number, shapes: Array<GpuShape & { name: string }> = REFERENCE_SHAPES): { shape: GpuShape & { name: string }; fit: ContextFit } | null {
  const sorted = [...shapes].sort((a, b) => a.vramGb * a.gpuCount - b.vramGb * b.gpuCount);
  for (const s of sorted) {
    const f = contextSelectable(modelId, s, contextTokens);
    if (f) return { shape: s, fit: f };
  }
  return null;
}

/** "262K" / "32K". */
export function contextShort(n: number): string {
  return n >= 1_048_576 ? `${n / 1_048_576}M` : `${Math.round(n / 1024)}K`;
}
