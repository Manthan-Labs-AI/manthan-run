/**
 * Official / native context + output limits per model id, plus spawn
 * recommendations from Mac RAM or cloud GPU machine type.
 *
 * Defaults aim for the model's trained native window when the machine can hold
 * it; otherwise step down so Claude Code / agents still fit.
 */

import {
  ABS_MAX_WORKER_CONTEXT,
  isLongLaunchContext,
  longLaunchContextFor,
  MIN_WORKER_CONTEXT,
  vramContextCeiling,
} from "./worker-context";
import { highestFullMetalContext } from "./metal-memory-plan";
import { getMacCatalogEntry, macBuildForPresetId } from "./mac-catalog";
import type { GpuSkuId } from "./gpu-hardware";

/** KV cache quants the Metal planner may select (quality order when listed). */
export type KvCacheTypeId = "q8_0" | "q4_0" | "f16";

export type ModelNativeLimits = {
  /** Official native max context (tokens). */
  nativeContext: number;
  /** Default max generation tokens when unset. */
  defaultMaxOutput: number;
  /** Approx GGUF / local weight size (GB) for RAM planning. */
  weightGbApprox?: number;
  /** Soft floor for quality (e.g. Qwen thinking). Used when RAM allows. */
  recommendMinContext?: number;
  /**
   * Architecture-aware Q8 KV GB per 8k tokens at the spawn cache mode.
   * MLA / GQA / hybrid SWA each set their own rate. Not a GLM default.
   * Mellum coding presets use `--swa-full`, so the rate is full-window GQA.
   */
  kvPer8kGb?: number;
  /**
   * KV quants this recipe may use with our FA-on Mac spawn.
   * Omit → planner only considers q8_0 (never invents an unsupported step-down).
   * List explicitly (e.g. q8_0, q4_0) to opt into the Metal-first ladder.
   */
  kvCacheTypes?: KvCacheTypeId[];
  /**
   * Hybrid sliding-window size (tokens) when the recipe does not set
   * `--swa-full`. Documentation for planners / audits; spawn reads the
   * GGUF / preset `swaFull` flag separately.
   */
  slidingWindow?: number;
  /**
   * When true, the recipe spawn is expected to pass `--swa-full` (every
   * layer stores n_ctx). Omit / false = hybrid SWA (slide layers capped).
   */
  swaFull?: boolean;
};

/** FA-on Mac recipes that may step down Q8 → Q4. */
const KV_Q8_Q4: KvCacheTypeId[] = ["q8_0", "q4_0"];
/**
 * Gemma 4 26B-A4B only: f16 KV first, falling back to q8_0 then q4_0 when the Metal budget needs it. Measured on an
 * M1 Pro 32 GB (Gemma 4 26B-A4B QAT Q4_0, llama-bench, 12-14 Dec 2026, research/overnight-2026-12-12): decode with
 * f16 vs q8_0 KV is 47.4 vs 38.4 tok/s at depth 0 (+23%), 41.9 vs 27.5 at 4K (+52%), 36.0 vs 20.5 at 16K (+76%);
 * prefill unchanged; v0.1.3 shipping settings with f16 KV: 45.3 vs 34.7 tok/s on 7 coding workloads. Gemma's
 * sliding-window KV is small, so f16 costs about 0.5 GB more at 64K.
 */
const KV_F16_Q8_Q4: KvCacheTypeId[] = ["f16", "q8_0", "q4_0"];

const LIMITS: Record<string, ModelNativeLimits> = {
  "qwen3.5-4b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 2.6,
    recommendMinContext: 131_072,
  },
  "qwen3.5-4b-sidecar": {
    nativeContext: 262_144,
    defaultMaxOutput: 8_192,
    weightGbApprox: 2.6,
    recommendMinContext: 65_536,
  },
  "qwen3.5-27b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18,
    recommendMinContext: 131_072,
  },
  "qwen3.5": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18,
    recommendMinContext: 131_072,
  },
  "qwen3.6-27b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18,
    recommendMinContext: 131_072,
  },
  "qwen3.8-27b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 17.5,
    recommendMinContext: 131_072,
  },
  "qwen3.6-35b-a3b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 22.5,
    recommendMinContext: 65_536,
  },
  "qwen3.6": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 22.5,
    recommendMinContext: 65_536,
  },
  "qwen3.6-35b-a3b-q3": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18,
    recommendMinContext: 65_536,
  },
  "laguna-xs-2.1": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 20,
    recommendMinContext: 65_536,
  },
  "laguna-xs": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 20,
    recommendMinContext: 65_536,
  },
  "north-mini-code-1.0": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 19,
    recommendMinContext: 65_536,
    // RUNTIME MODE: preset must NOT set swaFull. Hybrid SWA only
    // (13 full @ n_ctx + 36 slide @ 4096). Do not reuse Mellum's --swa-full rate.
    kvPer8kGb: 0.128,
    kvCacheTypes: KV_Q8_Q4,
  },
  "north-mini-code": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 19,
    recommendMinContext: 65_536,
    // RUNTIME MODE: no --swa-full (hybrid SWA). See north-mini-code-1.0.
    kvPer8kGb: 0.128,
    kvCacheTypes: KV_Q8_Q4,
  },
  "north-mini-code-1.0-iq3": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 12.8,
    recommendMinContext: 65_536,
    // RUNTIME MODE: no --swa-full. 13 full @ n_ctx, 36 slide @ 4096.
    // Q8 ≈ 2.05GB at 131072 (0.128 GB/8k). 6.99GB would be every layer full.
    kvPer8kGb: 0.128,
    kvCacheTypes: KV_Q8_Q4,
  },
  "north-mini-code-iq3": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 12.8,
    recommendMinContext: 65_536,
    // RUNTIME MODE: no --swa-full (hybrid SWA).
    kvPer8kGb: 0.128,
    kvCacheTypes: KV_Q8_Q4,
  },
  /**
   * Cascade 2 30B-A3B Q4_K_S (bartowski, 22.45GB). Native ctx 262144.
   * Config hybrid_override_pattern has 6 `*` attention layers of 52.
   * GQA: 2 KV heads, head_dim 128. Q8_0 is 1.125 B/elem.
   * bytes/token = 6*2*128*2*1.125 = 3456. Per 8k = 0.028 GB.
   * 262144 is about 0.9GB of Q8 KV, so a 32GB Mac can hold native context.
   */
  "nemotron-cascade-2": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 22.45,
    recommendMinContext: 131_072,
    kvPer8kGb: 0.028,
    kvCacheTypes: KV_Q8_Q4,
  },
  "nemotron-cascade-2-30b-a3b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 22.45,
    recommendMinContext: 131_072,
    kvPer8kGb: 0.028,
    kvCacheTypes: KV_Q8_Q4,
  },
  "cascade-2": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 22.45,
    recommendMinContext: 131_072,
    kvPer8kGb: 0.028,
    kvCacheTypes: KV_Q8_Q4,
  },
  /**
   * Ternary Bonsai 2 27B PTQ1_0 (~5.9GB). Hybrid attention, native 262144.
   * KV rate is conservative until a live spawn measures the full-attention layers.
   */
  "bonsai-2": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 5.93,
    recommendMinContext: 32_768,
    kvPer8kGb: 0.4,
    kvCacheTypes: KV_Q8_Q4,
  },
  "bonsai-2-27b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 5.93,
    recommendMinContext: 32_768,
    kvPer8kGb: 0.4,
    kvCacheTypes: KV_Q8_Q4,
  },
  "ternary-bonsai-2": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 5.93,
    recommendMinContext: 32_768,
    kvPer8kGb: 0.4,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3-coder-30b-a3b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18.6,
    recommendMinContext: 65_536,
    // Q4_K_M q8 KV is 6.85GB at 131072 (32 heads / 4 KV heads). About 0.428GB per 8k.
    // The coarse 1GB/8k estimate capped a 36GB Mac at 65536 even when 131072 fits.
    kvPer8kGb: 0.428,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3-coder-30b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18.6,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.428,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3-coder-30b-a3b-iq3": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 12.8,
    recommendMinContext: 65_536,
    // Same GGUF layout as Q4: 48 layers, 4 KV heads, head dim 128.
    // Q8 is 0.428GB per 8k (6.85GB at 131072). The old 0.8 figure was f16.
    kvPer8kGb: 0.428,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3-coder-30b-iq3": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 12.8,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.428,
    kvCacheTypes: KV_Q8_Q4,
  },
  "deepseek-coder-v2-lite": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 10.4,
    recommendMinContext: 131_072,
    // Current DeepSeek2 GGUF (key_length_mla set, split k_b/v_b): q8 cache is
    // 27 layers x (576 key + 512 value) x 1 head. About 0.26GB per 8k, so
    // 128k is ~4GB of cache plus 10.4GB weights.
    kvPer8kGb: 0.26,
    kvCacheTypes: KV_Q8_Q4,
  },
  "deepseek-coder-v2-lite-instruct": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 10.4,
    recommendMinContext: 131_072,
    kvPer8kGb: 0.26,
    kvCacheTypes: KV_Q8_Q4,
  },
  "glm-4.7-flash": {
    nativeContext: 202_752,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18.3,
    recommendMinContext: 65_536,
    // MLA (deepseek2/glm4moe). Q8 is 7.12GB at 131072 (~0.445GB per 8k).
    kvPer8kGb: 0.445,
    kvCacheTypes: KV_Q8_Q4,
  },
  "glm-4.7": {
    nativeContext: 202_752,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18.3,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.445,
    kvCacheTypes: KV_Q8_Q4,
  },
  "glm4.7-flash": {
    nativeContext: 202_752,
    defaultMaxOutput: 16_384,
    weightGbApprox: 18.3,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.445,
    kvCacheTypes: KV_Q8_Q4,
  },
  "glm-4.7-flash-iq3": {
    nativeContext: 202_752,
    defaultMaxOutput: 16_384,
    weightGbApprox: 12.9,
    recommendMinContext: 65_536,
    // Same MLA layout as Q4. Q8 is 7.12GB at 131072 (~0.445GB per 8k).
    kvPer8kGb: 0.445,
    kvCacheTypes: KV_Q8_Q4,
  },
  "glm-4.7-iq3": {
    nativeContext: 202_752,
    defaultMaxOutput: 16_384,
    weightGbApprox: 12.9,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.445,
    kvCacheTypes: KV_Q8_Q4,
  },
  // Qwen2.5-Coder CLI presets (runtime.ts). Without rows they fell back to the 8 GB
  // default, so the Mac fit check offered the 32B (~19.9 GB Q4_K_M) on small Macs.
  // Native context is 32k; 128k needs YaRN, which the preset does not enable.
  "qwen2.5-coder-14b": {
    nativeContext: 32_768,
    defaultMaxOutput: 8_192,
    weightGbApprox: 9,
    recommendMinContext: 16_384,
  },
  "qwen2.5-coder-32b": {
    nativeContext: 32_768,
    defaultMaxOutput: 8_192,
    weightGbApprox: 19.9,
    recommendMinContext: 16_384,
  },
  "ministral-3-14b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.2,
    recommendMinContext: 65_536,
    // mistral3 GQA: audit 11.41GB q8 at 131072 → 0.713 GB/8k.
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "ministral-3-14b-instruct": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.2,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "ministral-3-14b-instruct-2512": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.2,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "ministral3-14b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.2,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "devstral-small-2": {
    nativeContext: 393_216,
    defaultMaxOutput: 16_384,
    weightGbApprox: 14.3,
    recommendMinContext: 65_536,
    // mistral3 GQA: audit 11.41GB q8 at 131072 → 0.713 GB/8k.
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "devstral-small-2-24b": {
    nativeContext: 393_216,
    defaultMaxOutput: 16_384,
    weightGbApprox: 14.3,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "devstral-small-2-2512": {
    nativeContext: 393_216,
    defaultMaxOutput: 16_384,
    weightGbApprox: 14.3,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "devstral-small-2507": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 14.3,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.713,
    kvCacheTypes: KV_Q8_Q4,
  },
  "iquest-coder-v1-14b-thinking": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 8.8,
    recommendMinContext: 65_536,
    // qwen2 dense GQA: audit 7.99GB q8 at 131072 → 0.499 GB/8k.
    kvPer8kGb: 0.499,
    kvCacheTypes: KV_Q8_Q4,
  },
  "iquest-coder-v1-14b": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 8.8,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.499,
    kvCacheTypes: KV_Q8_Q4,
  },
  "iquest-14b-thinking": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 8.8,
    recommendMinContext: 65_536,
    kvPer8kGb: 0.499,
    kvCacheTypes: KV_Q8_Q4,
  },
  "mellum2-12b-thinking": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.1,
    recommendMinContext: 131_072,
    // RUNTIME MODE: coding preset sets swaFull → llama --swa-full.
    // Rate is full-window GQA (audit 3.99GB q8 @ 131k ≈ 0.249 GB/8k).
    // Do not reuse North's hybrid 0.128 rate if a future chat preset drops swaFull.
    kvPer8kGb: 0.249,
    kvCacheTypes: KV_Q8_Q4,
  },
  "mellum2-12b-a2.5b-thinking": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.1,
    recommendMinContext: 131_072,
    // RUNTIME MODE: --swa-full (same as mellum2-12b-thinking).
    kvPer8kGb: 0.249,
    kvCacheTypes: KV_Q8_Q4,
  },
  "mellum2-thinking": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    weightGbApprox: 8.1,
    recommendMinContext: 131_072,
    // RUNTIME MODE: --swa-full (same as mellum2-12b-thinking).
    kvPer8kGb: 0.249,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3-14b": {
    nativeContext: 40_960,
    defaultMaxOutput: 16_384,
    weightGbApprox: 9,
    recommendMinContext: 32_768,
    // qwen3 dense GQA: audit 3.57GB q8 at 40960 → 0.714 GB/8k.
    kvPer8kGb: 0.714,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen3.14b": {
    nativeContext: 40_960,
    defaultMaxOutput: 16_384,
    weightGbApprox: 9,
    recommendMinContext: 32_768,
    kvPer8kGb: 0.714,
    kvCacheTypes: KV_Q8_Q4,
  },
  "qwen-3-14b": {
    nativeContext: 40_960,
    defaultMaxOutput: 16_384,
    weightGbApprox: 9,
    recommendMinContext: 32_768,
    kvPer8kGb: 0.714,
    kvCacheTypes: KV_Q8_Q4,
  },
  "llama3.1-8b": {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: 5,
    recommendMinContext: 65_536,
    // llama GQA: audit 9.13GB q8 at 131072 → 0.571 GB/8k.
    kvPer8kGb: 0.571,
    kvCacheTypes: KV_Q8_Q4,
  },
  /**
   * Gemma 4 26B-A4B MoE (Google QAT Q4_0 GGUF, arch gemma4).
   * Artifact: gemma-4-26B_q4_0-it.gguf = 14_439_363_584 bytes (14.44 GB).
   *
   * Hybrid attention (no --swa-full): 30 layers = 25 sliding @ 1024 + 5 full
   * @ n_ctx. SWA: 8 KV heads × head_dim 256. Full/global: 2 KV heads ×
   * global_head_dim 512 with attention_k_eq_v (V aliases K → one tensor).
   * Q8_0 ≈ 1.125 B/elem (32+4)/32.
   *
   * Q8 KV (calculated):
   *   SWA fixed: 25×1024×8×256×2×1.125 = 0.118 GB (ctx ≥ 1024)
   *   Full:      5×n_ctx×2×512×1.125   = 5760×n_ctx bytes
   *   8k → 0.165 GB | 32k → 0.307 | 64k → 0.495 | 131k → 0.873
   * Linear planner rate calibrated to 131072: 0.873/16 ≈ 0.055 GB/8k.
   * Do not reuse Qwen/GLM/Devstral/North/Mellum rates.
   */
  /**
   * Inkling 2 Mini UD-Q4_K_M (pinned GGUF, 16.61 GB, arch inkling2_loop; public build only).
   * Native 1,048,576 from `inkling2_loop.context_length`. 48 cache slots after the loop
   * (count 3 from the GGUF): 8 full attention, 40 sliding window 1024, 8 KV heads x 128.
   *   Full: 8 x 2 x 8 x 128 x 1.0625 = 17,408 B/token at q8_0 -> 0.143 GB per 8k
   *   SWA fixed: 40 x 2 x 8 x 128 x 1.0625 x (1024 + 2048) = 0.27 GB
   * Rate rounded up to 0.18 GB/8k for the SWA block and the Metal dense attention-bias
   * fallback (estimate; no Mac run yet). q8_0 only. Quality floor 20,480 tokens: its 16k-token
   * workloads plus the reply fit (a smaller plan is reported as a smaller context).
   */
  "inkling-2-mini": {
    nativeContext: 1_048_576,
    defaultMaxOutput: 16_384,
    weightGbApprox: 16.61,
    recommendMinContext: 20_480,
    slidingWindow: 1024,
    swaFull: false,
    kvPer8kGb: 0.18,
  },
  "gemma-4-26b-a4b": {
    nativeContext: 262_144,
    defaultMaxOutput: 8_192,
    weightGbApprox: 14.44,
    recommendMinContext: 65_536,
    slidingWindow: 1024,
    swaFull: false,
    kvPer8kGb: 0.055,
    kvCacheTypes: KV_F16_Q8_Q4,
  },
  "gemma-4-26b": {
    nativeContext: 262_144,
    defaultMaxOutput: 8_192,
    weightGbApprox: 14.44,
    recommendMinContext: 65_536,
    slidingWindow: 1024,
    swaFull: false,
    kvPer8kGb: 0.055,
    kvCacheTypes: KV_F16_Q8_Q4,
  },
  "gemma4-26b-a4b": {
    nativeContext: 262_144,
    defaultMaxOutput: 8_192,
    weightGbApprox: 14.44,
    recommendMinContext: 65_536,
    slidingWindow: 1024,
    swaFull: false,
    kvPer8kGb: 0.055,
    kvCacheTypes: KV_F16_Q8_Q4,
  },
  "gemma-4": {
    nativeContext: 262_144,
    defaultMaxOutput: 8_192,
    weightGbApprox: 14.44,
    recommendMinContext: 65_536,
    slidingWindow: 1024,
    swaFull: false,
    kvPer8kGb: 0.055,
    kvCacheTypes: KV_F16_Q8_Q4,
  },
  "qwen1.5b": {
    nativeContext: 32_768,
    defaultMaxOutput: 4_096,
    weightGbApprox: 1.2,
    recommendMinContext: 16_384,
  },
  "qwen3.5-2b": {
    nativeContext: 262_144,
    defaultMaxOutput: 4_096,
    weightGbApprox: 1.4,
    recommendMinContext: 16_384,
  },
  // Mac catalog (shared/mac-catalog.ts). Weights = pinned GGUF size; kvPer8kGb = q8_0
  // full-attention KV from the published config (estimate, shared/mac-memory-model.ts).
  "qwen3.5-9b": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 5.68, recommendMinContext: 65_536, kvPer8kGb: 0.143, kvCacheTypes: KV_Q8_Q4 },
  "gemma-4-e4b": { nativeContext: 131_072, defaultMaxOutput: 8_192, weightGbApprox: 5.15, recommendMinContext: 32_768, slidingWindow: 512, swaFull: false, kvPer8kGb: 0.125 },
  "gemma-4-31b": { nativeContext: 262_144, defaultMaxOutput: 8_192, weightGbApprox: 17.65, recommendMinContext: 65_536, slidingWindow: 1024, swaFull: false, kvPer8kGb: 0.357 },
  "mellum2.1-12b-thinking": { nativeContext: 131_072, defaultMaxOutput: 16_384, weightGbApprox: 8.07, recommendMinContext: 131_072, swaFull: true, kvPer8kGb: 0.249, kvCacheTypes: KV_Q8_Q4 },
  "mellum2.1-thinking": { nativeContext: 131_072, defaultMaxOutput: 16_384, weightGbApprox: 8.07, recommendMinContext: 131_072, swaFull: true, kvPer8kGb: 0.249, kvCacheTypes: KV_Q8_Q4 },
  "qwen3.6-35b-a3b-iq3": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 13.21, recommendMinContext: 65_536 },
  "qwen3.6-35b-a3b-iq4": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 17.73, recommendMinContext: 65_536 },
  "qwen3.6-35b-a3b-q5": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 26.46, recommendMinContext: 65_536 },
  "qwen3.6-35b-a3b-q6": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 29.31, recommendMinContext: 65_536 },
  "qwen3.6-35b-a3b-q8": { nativeContext: 262_144, defaultMaxOutput: 16_384, weightGbApprox: 36.9, recommendMinContext: 65_536 },
  // 32768 matches MODEL_CAPABILITIES (the GGUF declares 65536; kept at the configured cap).
  // Q4_K_M GGUF is 18.56 GB (this id used the generic 131072 / 8 GB default before).
  "qwen3-omni-30b-a3b": { nativeContext: 32_768, defaultMaxOutput: 8_192, weightGbApprox: 18.56, recommendMinContext: 16_384 },
  "qwen3-omni": { nativeContext: 32_768, defaultMaxOutput: 8_192, weightGbApprox: 18.56, recommendMinContext: 16_384 },
  // Cloud / fleet recipes (vLLM / SGLang).
  // Certification recipes (pending): native window from the pinned config.json.
  "gpt-oss-20b": { nativeContext: 131_072, defaultMaxOutput: 8_192, recommendMinContext: 32_768 },
  "gemma-4-12b": { nativeContext: 262_144, defaultMaxOutput: 8_192, recommendMinContext: 32_768 },
  // Gemma 4 31B GPU recipes: max_position_embeddings 262,144 at google/gemma-4-31B-it@842da379
  // (the RedHatAI FP8 config carries the same). Output cap as the other Gemma 4 rows.
  "gemma-4-31b-bf16": { nativeContext: 262_144, defaultMaxOutput: 8_192, recommendMinContext: 32_768 },
  "gemma-4-31b-fp8": { nativeContext: 262_144, defaultMaxOutput: 8_192, recommendMinContext: 32_768 },
  "nemotron-3.5-super-vl": { nativeContext: 1_048_576, defaultMaxOutput: 8_192, recommendMinContext: 32_768 },
  // max_position_embeddings 1,048,576 at the pinned revision; the launch shape max is lower
  // (LAUNCH_SHAPE_MAX_CONTEXT below).
  "glm-5.3-flash-selfhost": { nativeContext: 1_048_576, defaultMaxOutput: 16_384, recommendMinContext: 32_768 },
  // max_position_embeddings 1,048,576 (YaRN x16 over 65,536) at revision 7872f01b.
  "deepseek-v4-flash-0731-selfhost": { nativeContext: 1_048_576, defaultMaxOutput: 16_384, recommendMinContext: 32_768 },
  // max_position_embeddings 262,144 at revision 02462641 (the card's 1M mode is a
  // separate launch choice, LONG_LAUNCH_CONTEXT in worker-context.ts; this stays the default).
  "nemotron-3-ultra-selfhost": { nativeContext: 262_144, defaultMaxOutput: 16_384, recommendMinContext: 32_768 },
  "gpt-oss-120b": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "laguna-s-2.1": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "laguna-s": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "qwen3.5-122b-a10b": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "qwen3-coder-next": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "qwen3-next-80b-a3b-thinking": {
    nativeContext: 262_144,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "puzzle-75b-a9b": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "mistral-small-4": {
    nativeContext: 131_072,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "minimax-m2.7": {
    nativeContext: 204_800,
    defaultMaxOutput: 16_384,
    recommendMinContext: 65_536,
  },
  "wan2.2-ti2v-5b": {
    nativeContext: 8_192,
    defaultMaxOutput: 1_024,
    recommendMinContext: 8_192,
    weightGbApprox: 30,
  },
};

function normalizeModelId(modelId: string): string {
  return modelId.trim().toLowerCase().replace(/-sharded$/i, "");
}

/** True when the id has its own row (getModelNativeLimits otherwise returns a generic default). */
export function hasModelNativeLimits(modelId: string): boolean {
  return Object.prototype.hasOwnProperty.call(LIMITS, normalizeModelId(modelId));
}

/** The weight a recipe row states itself (its explicit memory plan), or undefined. */
export function explicitWeightGbApprox(modelId: string): number | undefined {
  return LIMITS[normalizeModelId(modelId)]?.weightGbApprox;
}

/**
 * Weight (decimal GB) of the pinned catalog file behind an id: the build a preset id names, else
 * the first build of the entry with that id (the build `pull` picks without a quant). `sizeBytes`
 * is the total of every shard. Null when the id names no Mac catalog build.
 */
export function catalogFileWeightGb(modelId: string): number | null {
  const key = normalizeModelId(modelId);
  const build = macBuildForPresetId(key)?.build ?? getMacCatalogEntry(key)?.builds[0];
  return build && build.sizeBytes > 0 ? Math.round(build.sizeBytes / 1e7) / 100 : null;
}

/**
 * Limits for an id. A row with an explicit weight is returned as is. Without one, the weight is
 * the pinned catalog file size when the id names a catalog build (so the memory check and the
 * Metal planner use the real footprint, not a guess), else the generic 8 GB.
 */
export function getModelNativeLimits(modelId: string): ModelNativeLimits {
  const key = normalizeModelId(modelId);
  const row = LIMITS[key];
  if (row && row.weightGbApprox != null) return row;
  const fileGb = catalogFileWeightGb(key);
  if (row) return fileGb == null ? row : { ...row, weightGbApprox: fileGb };
  return {
    nativeContext: 131_072,
    defaultMaxOutput: 8_192,
    weightGbApprox: fileGb ?? 8,
    recommendMinContext: 32_768,
  };
}

/**
 * Rough KV footprint (GB) for a given context on a local GGUF model.
 * Small dense models are cheaper per token than large MoE.
 */
export function estimateKvGb(weightGb: number, ctx: number): number {
  // Per 8k tokens, fp16 KV. Large buckets are MoE (few KV heads, ~0.8-1.1GB),
  // not dense 70B. The old 2.2GB rate capped a 36GB Mac at 8k for 30B-A3B.
  const per8k = weightGb < 6 ? 0.45 : weightGb < 15 ? 1.1 : 1.0;
  return (Math.max(512, ctx) / 8_192) * per8k;
}

export type SpawnLimitRecommendation = {
  ctx: number;
  maxOutput: number;
  nativeContext: number;
  rationale: string[];
};

/**
 * Max generation tokens for a resolved n_ctx.
 * Uses model defaultMaxOutput, ≤¼ context, and leaves ≥2k prompt headroom.
 */
export function maxOutputForContext(modelId: string, ctx: number): number {
  const limits = getModelNativeLimits(modelId);
  const c = Math.max(2_048, Math.floor(ctx));
  return Math.max(
    256,
    Math.min(
      limits.defaultMaxOutput,
      Math.floor(c / 4),
      Math.max(256, c - 2_048),
    ),
  );
}

/**
 * Effective free RAM for planning. macOS often reports tiny "free" while most
 * memory is reclaimable cache - so prefer max(reported, ~55% of total).
 */
export function effectiveRamFreeGb(
  ramTotalGb: number,
  ramFreeGb?: number,
): number {
  const total = Math.max(0, ramTotalGb);
  const reported =
    ramFreeGb != null && Number.isFinite(ramFreeGb) && ramFreeGb > 0
      ? ramFreeGb
      : 0;
  const reclaimableFloor = total * 0.55;
  return Math.max(reported, reclaimableFloor);
}

/**
 * Metal compute buffer, graph, and allocator waste on top of the OS reserve.
 * Not a second percentage of RAM. Q8 KV at 131072 is about 6.85GB; without
 * this, a 24GB Mac looks like it fits when the runtime still has nowhere to sit.
 */
export const RUNTIME_HEADROOM_GB = 2;

/**
 * Pick n_ctx + max_output for this machine.
 * Prefers official native / recommendMin when RAM allows; never exceeds native.
 * This is a recommendation. An explicit context the user typed is not replaced
 * by it.
 *
 * Uses the Metal-first ladder (Q8 then Q4 KV) so the default recommendation is
 * the highest context that still keeps full Metal weight offload.
 */
export function recommendSpawnLimits(opts: {
  modelId: string;
  ramTotalGb: number;
  ramFreeGb?: number;
}): SpawnLimitRecommendation {
  const limits = getModelNativeLimits(opts.modelId);
  const weight = Math.max(0.5, limits.weightGbApprox ?? 8);
  const metal = highestFullMetalContext({
    modelId: opts.modelId,
    ramTotalGb: opts.ramTotalGb,
  });
  const pick = metal.ctx;
  const rationale: string[] = [
    `official native context ${limits.nativeContext.toLocaleString()} tokens`,
    `~${weight.toFixed(1)}GB weights · ${RUNTIME_HEADROOM_GB}GB runtime headroom` +
      ` · full-Metal plan ctx=${pick.toLocaleString()} kv=${metal.cacheTypeK}` +
      ` (~${metal.kvGb.toFixed(1)}GB KV)`,
  ];

  const minRec = limits.recommendMinContext ?? pick;
  if (minRec > pick && minRec <= limits.nativeContext) {
    rationale.push(
      `wanted ≥${minRec.toLocaleString()} for quality, but full Metal only fits ${pick.toLocaleString()}`,
    );
  } else if (pick >= minRec) {
    rationale.push(`meets quality floor ${minRec.toLocaleString()}`);
  }

  if (pick < limits.nativeContext) {
    rationale.push(
      `capped below native ${limits.nativeContext.toLocaleString()} for this machine`,
    );
  } else {
    rationale.push("using full official native context");
  }

  const maxOutput = maxOutputForContext(opts.modelId, pick);
  rationale.push(`max output ${maxOutput.toLocaleString()} (≤¼ context, model default)`);

  return {
    ctx: pick,
    maxOutput,
    nativeContext: limits.nativeContext,
    rationale,
  };
}

export type HonoredContext = {
  ctx: number;
  recommended: number;
  explicit: boolean;
  warning: string | null;
};

/**
 * Enter uses `recommended`. A typed value is kept.
 * Above native (or below the llama minimum) is invalid and throws.
 * Above the recommendation is a warning, not a smaller launch context.
 */
export function honorRequestedContext(opts: {
  requested?: number | null;
  recommended: number;
  nativeContext: number;
}): HonoredContext {
  const native = Math.min(
    ABS_MAX_WORKER_CONTEXT,
    Math.max(MIN_WORKER_CONTEXT, Math.floor(opts.nativeContext)),
  );
  const recommended = Math.max(
    MIN_WORKER_CONTEXT,
    Math.min(native, Math.floor(opts.recommended)),
  );
  if (opts.requested == null) {
    return { ctx: recommended, recommended, explicit: false, warning: null };
  }
  const requested = Math.floor(opts.requested);
  if (!Number.isFinite(requested) || requested < MIN_WORKER_CONTEXT) {
    throw new Error(
      `context must be an integer ≥ ${MIN_WORKER_CONTEXT} (got ${opts.requested})`,
    );
  }
  if (requested > native) {
    throw new Error(
      `context ${requested} is above the native maximum ${native}`,
    );
  }
  const warning =
    requested > recommended
      ? `Warning: ${requested} exceeds the recommended safe context for this machine and may cause memory pressure or OOM. Starting with the requested value.`
      : null;
  return { ctx: requested, recommended, explicit: true, warning };
}

/**
 * Safe ceiling for a measured KV rate. Spawn does not apply this over a
 * context the user typed. Models without kvPer8kGb keep `requested`.
 */
export function capExplicitContextToMeasuredKv(opts: {
  modelId: string;
  requested: number;
  ramTotalGb: number;
}): number {
  if (getModelNativeLimits(opts.modelId).kvPer8kGb == null) return opts.requested;
  const rec = recommendSpawnLimits({
    modelId: opts.modelId,
    ramTotalGb: opts.ramTotalGb,
  });
  return Math.min(Math.max(8192, opts.requested), rec.ctx);
}

/**
 * Best-GPU VRAM (GiB) for machine-type ids (g4-standard-* / l4-24 and the other
 * launch aliases). Used before nvidia-smi exists on a cold box.
 */
const MACHINE_TYPE_VRAM_GB: Record<string, number> = {
  "g4-standard-48": 96,
  "g4-standard-96": 96, // ceiling uses best single GPU
  "g4-standard-24": 48,
  "l4-24": 22.5,
  "g2-standard-4": 22.5,
  "g2-standard-8": 22.5,
  "rtx3090-24": 24,
  "rtx4090-24": 24,
  // Further 48 GB machine shapes: driver-visible GiB.
  "a6000-48": 46,
  "l40s-48": 46,
  "a100-80": 79,
  // B300 SXM6 AC: 288 GB HBM3e, ~268 GiB visible.
  "b300-288": 268,
  "b300-576": 268, // ceiling uses best single GPU
};

/**
 * Largest launch context per (model, machine) for recipes that record it. A model with
 * no row keeps the existing path unchanged (native check, VRAM ceiling, gpu-gcp clamp).
 *
 * glm-5.3-flash-selfhost on b300-288 (pinned config.json, fp8 KV, MTP off):
 *   Only the 11 deepseek_sparse_attention layers keep per-token KV; the 34 KDA
 *   linear-attention layers hold a fixed state (64 heads x 128 x 128 fp32 = 4 MiB per
 *   layer, ~143 MB per sequence).
 *   Per token per DSA layer: MLA latent kv_lora_rank 512 (qk_rope_head_dim 0) in vLLM's
 *   fp8_ds_mla layout = 656 B (conservative), plus the indexer key 128 fp8 + 4 B scale =
 *   132 B, so 788 B; x 11 layers = 8,668 B per token.
 *   Budget: 288 GB x 0.92 = 265 GB; minus ~198 GB weights, ~20 GB activations, CUDA
 *   graphs and margin = ~47 GB for KV, i.e. ~5.4M tokens.
 *   262,144 tokens = 2.27 GB; the native 1,048,576 = 9.1 GB. Memory is not the limit:
 *   the platform worker cap ABS_MAX_WORKER_CONTEXT (262,144) is, so no larger shape helps.
 *
 * deepseek-v4-flash-0731-selfhost on b300-288 (pinned config.json, fp8 KV, DSpark off):
 *   43 layers, 1 latent KV head of head_dim 512; compress_ratios keep 1 in 4 tokens on 21
 *   layers and 1 in 128 on 20, plus a 128-token sliding window and the 128-dim indexer key
 *   on the ratio-4 layers. Estimate (not measured): ~(512 + 64 rope) fp8 / 4 + 132 / 4
 *   ~ 177 B per token per ratio-4 layer, x 21 ~ 3.7 KB, plus ~0.1 KB for the ratio-128
 *   layers: ~3.8 KB per token. 262,144 tokens ~ 1 GB; 1,048,576 ~ 4 GB.
 *   Budget: 288 GB x 0.92 = 265 GB; minus ~156 GB resident weights (download 166.9 GB; the
 *   10.9 GB of `mtp.*` shards 46-48 are dropped by vLLM's weight mapper while speculative
 *   decoding is off) and
 *   ~20 GB activations, CUDA graphs and margin = ~89 GB. The platform cap binds, as for GLM.
 *
 * nemotron-3-ultra-selfhost on b300-576 (pinned config.json, fp8 KV, MTP off), calculated only:
 *   12 attention layers x 2 KV heads x 128 x K+V = 6,144 B per token, so 262,144 tokens = 1.5 GiB,
 *   plus ~0.4 GiB fixed Mamba state per request. Budget 2 x (268 x 0.90 - 20) - 329 GiB weights =
 *   ~113 GiB. The native window (262,144) binds, not memory. The row below is that default. The
 *   explicit 1,048,576 choice (worker-context.ts) needs 6 GiB + 0.76 GiB a request on the same
 *   machine, and is accepted only where this row exists.
 */
const LAUNCH_SHAPE_MAX_CONTEXT: Record<string, Record<string, number>> = {
  "glm-5.3-flash-selfhost": { "b300-288": ABS_MAX_WORKER_CONTEXT },
  "deepseek-v4-flash-0731-selfhost": { "b300-288": ABS_MAX_WORKER_CONTEXT },
  "nemotron-3-ultra-selfhost": { "b300-576": ABS_MAX_WORKER_CONTEXT },
};

/**
 * Same record, but not exclusive: the model keeps launching on every other machine
 * through the generic path (VRAM ceiling), and only the listed shapes use the recorded
 * value. A recorded value is a measurement for that model on that machine, so it
 * replaces the generic {@link vramContextCeiling} heuristic there, up or down (the API
 * recommendation, the launch check, and the worker's --max-model-len all read it).
 *
 * gpt-oss-20b on 1x L4 (22.5 GiB visible), vLLM, --gpu-memory-utilization 0.90:
 *   pinned config.json: 24 layers, 8 KV heads, head_dim 64, bf16 KV; half the layers are
 *   128-token sliding window. Worst case (every layer full length) is
 *   24 x 8 x 64 x 2 (K,V) x 2 B = 48 KiB per token, so 32,768 tokens = 1.5 GiB of KV.
 *   Budget 22.5 x 0.90 = 20.25 GiB; minus ~12.8 GiB MXFP4 weights and ~3 GiB activations
 *   and CUDA graphs leaves ~4.4 GiB, about 3x the 32K need. The generic L4 rung (16,384)
 *   cut the operator's 32K launch in half (prod 26 Nov 2026).
 *   The g2-standard-* names are the same 1x L4. An "l4-24" slot can also be an RTX 4090
 *   (24 GiB), which has more room, not less.
 *
 * gemma-4-12b on the same L4 is NOT recorded: with the hybrid (sliding-window) KV manager
 * 32K needs well under 1 GiB, but if vLLM falls back to full-length KV for all 48 layers it
 * needs ~11 GiB (40 x 8 x 256 x 2 x 2 B + 8 x 1 x 512 x 2 x 2 B per token), which does not
 * fit beside ~10.3 GB of weights. Record it after a measured 32K boot.
 */
const LAUNCH_SHAPE_CONTEXT_MEASURED: Record<string, Record<string, number>> = {
  "gpt-oss-20b": { "l4-24": 32_768, "g2-standard-4": 32_768, "g2-standard-8": 32_768 },
};

/**
 * The GPUs each recorded shape key above was measured on: every GPU SKU a machine of that shape
 * can carry, and its GPU count. A hardware fact of the measurement, kept beside it so the worker
 * can match its own identified GPU without a launch-machine table.
 */
export const RECORDED_SHAPE_GPUS: Readonly<Record<string, { skus: readonly GpuSkuId[]; gpuCount: number }>> = {
  "b300-288": { skus: ["b300"], gpuCount: 1 },
  "b300-576": { skus: ["b300"], gpuCount: 2 },
  "l4-24": { skus: ["l4", "rtx_4090"], gpuCount: 1 },
  "g2-standard-4": { skus: ["l4"], gpuCount: 1 },
  "g2-standard-8": { skus: ["l4"], gpuCount: 1 },
};

/** Every shape key that has a recorded context (for the consistency test of the table above). */
export function recordedShapeKeys(): string[] {
  const keys = new Set<string>();
  for (const table of [LAUNCH_SHAPE_MAX_CONTEXT, LAUNCH_SHAPE_CONTEXT_MEASURED]) {
    for (const row of Object.values(table)) for (const k of Object.keys(row)) keys.add(k);
  }
  return [...keys].sort();
}

function shapeRow(table: Record<string, Record<string, number>>, modelId: string): Record<string, number> | null {
  return table[String(modelId || "").trim().toLowerCase().replace(/-sharded$/i, "")] ?? null;
}

/** A measured launch context for this model on this machine (a boot that ran), or null. */
export function measuredLaunchContext(modelId: string, machineType: string): number | null {
  const v = shapeRow(LAUNCH_SHAPE_CONTEXT_MEASURED, modelId)?.[String(machineType || "").trim().toLowerCase()];
  return typeof v === "number" ? v : null;
}

/** Recorded launch context maximum for this model on this machine, or null when none is recorded. */
export function launchShapeMaxContext(modelId: string, machineType: string): number | null {
  const mt = String(machineType || "").trim().toLowerCase();
  for (const table of [LAUNCH_SHAPE_MAX_CONTEXT, LAUNCH_SHAPE_CONTEXT_MEASURED]) {
    const v = shapeRow(table, modelId)?.[mt];
    if (typeof v === "number") return v;
  }
  return null;
}

/**
 * Worker side (the agent knows its measured VRAM, not the launcher's machine id): the recorded
 * context for this model on the largest recorded shape this GPU covers, or null. A GPU
 * covers a shape when its measured VRAM is at least the shape's (0.5 GiB rounding slack).
 * Only models with a measured row ever get a value; every other model returns null.
 */
export function measuredContextCeilingForVram(modelId: string, vramMaxGb: number): number | null {
  if (!(vramMaxGb > 0)) return null;
  let best: number | null = null;
  for (const table of [LAUNCH_SHAPE_MAX_CONTEXT, LAUNCH_SHAPE_CONTEXT_MEASURED]) {
    const row = shapeRow(table, modelId);
    if (!row) continue;
    for (const [shape, ctx] of Object.entries(row)) {
      const shapeVram = MACHINE_TYPE_VRAM_GB[shape];
      if (!(ctx > 0) || shapeVram == null || vramMaxGb < shapeVram - 0.5) continue;
      if (best == null || ctx > best) best = ctx;
    }
  }
  return best;
}

/**
 * Worker side, when the GPU is identified: the recorded context for this model on a machine type
 * with exactly this GPU (SKU) and GPU count, or null. Unlike {@link measuredContextCeilingForVram}
 * a row recorded on a smaller GPU (gpt-oss-20b on 1x L4) does not cap a larger one; there the
 * capacity table decides, as it does for the deploy options.
 */
export function recordedContextForGpu(modelId: string, sku: GpuSkuId, gpuCount: number): number | null {
  let best: number | null = null;
  for (const table of [LAUNCH_SHAPE_MAX_CONTEXT, LAUNCH_SHAPE_CONTEXT_MEASURED]) {
    const row = shapeRow(table, modelId);
    if (!row) continue;
    for (const [mt, ctx] of Object.entries(row)) {
      const gpus = RECORDED_SHAPE_GPUS[mt];
      if (!(ctx > 0) || !gpus || gpus.gpuCount !== gpuCount) continue;
      if (!gpus.skus.includes(sku)) continue;
      if (best == null || ctx > best) best = ctx;
    }
  }
  return best;
}

/**
 * Launch-time context check against the recorded shape maximum. A model with a row
 * on another machine is refused (0 means "not supported on this shape").
 */
export function checkLaunchContextForShape(
  modelId: string,
  machineType: string,
  contextLimit: number,
): { ok: true } | { ok: false; error: string; shapeMax: number } {
  const id = String(modelId || "").trim().toLowerCase();
  if (!LAUNCH_SHAPE_MAX_CONTEXT[id]) {
    // Non-exclusive measured row: check only the recorded shapes.
    const measured = shapeRow(LAUNCH_SHAPE_CONTEXT_MEASURED, id)?.[String(machineType || "").trim().toLowerCase()];
    if (typeof measured === "number" && contextLimit > measured) {
      return {
        ok: false,
        shapeMax: measured,
        error: `contextLimit ${contextLimit} is above the ${measured} tokens ${id} supports on ${machineType} (measured for this machine; native window ${getModelNativeLimits(id).nativeContext}). Choose ${measured} or less.`,
      };
    }
    return { ok: true };
  }
  const max = launchShapeMaxContext(id, machineType) ?? 0;
  if (max <= 0) {
    return { ok: false, shapeMax: 0, error: `${id} has no recorded launch context for machine ${machineType}.` };
  }
  if (isLongLaunchContext(id, contextLimit)) return { ok: true };
  if (contextLimit > max) {
    const long = longLaunchContextFor(id);
    return {
      ok: false,
      shapeMax: max,
      error: `contextLimit ${contextLimit} is above the ${max} tokens ${id} supports on ${machineType} (Manthan worker limit; native window ${getModelNativeLimits(id).nativeContext}). Choose ${max} or less${long != null ? `, or exactly ${long}` : ""}.`,
    };
  }
  return { ok: true };
}

export function machineTypeVramGb(machineType: string): number {
  const key = machineType.trim().toLowerCase();
  if (MACHINE_TYPE_VRAM_GB[key] != null) return MACHINE_TYPE_VRAM_GB[key]!;
  // Marketing names sometimes slip through.
  if (/96|pro 6000|blackwell/.test(key) && /2x|dual|g4-standard-96/.test(key)) {
    return 96;
  }
  if (/pro 6000|blackwell|g4-standard-48|g7e\.8xlarge/.test(key)) return 96;
  if (/l4|g2-standard|g6\.xlarge/.test(key)) return 22.5;
  if (/4090|3090/.test(key)) return 24;
  return 0;
}

export type GpuSpawnLimitRecommendation = SpawnLimitRecommendation & {
  vramCeiling: number;
  vramMaxGb: number;
};

/**
 * Cloud GPU recommend: official native clamped by machine-type VRAM ceiling.
 */
export function recommendGpuSpawnLimits(opts: {
  modelId: string;
  machineType: string;
  /** Override when live nvidia-smi is known. */
  vramMaxGb?: number;
  /**
   * RECO-01: a capability-level certified context for this exact model and destination
   * (`certification_runs`). The recommendation never goes above it; an explicit
   * operator choice is not affected.
   */
  certifiedContextTokens?: number | null;
}): GpuSpawnLimitRecommendation {
  const limits = getModelNativeLimits(opts.modelId);
  const vramMaxGb =
    opts.vramMaxGb != null && opts.vramMaxGb > 0
      ? opts.vramMaxGb
      : machineTypeVramGb(opts.machineType);
  const shapeMax = launchShapeMaxContext(opts.modelId, opts.machineType);
  // A recorded value is measured for this model on this machine: it replaces the generic rung.
  const vramCeiling = shapeMax ?? vramContextCeiling(vramMaxGb);
  const certified =
    opts.certifiedContextTokens != null && opts.certifiedContextTokens > 0
      ? Math.floor(opts.certifiedContextTokens)
      : null;
  const ctx = Math.max(
    2_048,
    Math.min(limits.nativeContext, vramCeiling, certified ?? Number.MAX_SAFE_INTEGER),
  );
  const maxOutput = maxOutputForContext(opts.modelId, ctx);
  const rationale: string[] = [
    `official native context ${limits.nativeContext.toLocaleString()} tokens`,
    shapeMax != null
      ? `recorded maximum for this model on this machine → ceiling ${vramCeiling.toLocaleString()}`
      : vramMaxGb > 0
      ? `machine ~${vramMaxGb.toFixed(0)}GB VRAM → ceiling ${vramCeiling.toLocaleString()}`
      : `unknown machine VRAM → soft ceiling ${vramCeiling.toLocaleString()}`,
  ];
  if (certified != null && certified < Math.min(limits.nativeContext, vramCeiling)) {
    rationale.push(
      `recommend ${ctx.toLocaleString()} (certified context for this destination)`,
    );
  } else if (ctx < limits.nativeContext) {
    rationale.push(
      `recommend ${ctx.toLocaleString()} (below native for this GPU class)`,
    );
  } else {
    rationale.push("using full official native context for this GPU class");
  }
  rationale.push(
    `max output ${maxOutput.toLocaleString()} (≤¼ context, model default)`,
  );
  return {
    ctx,
    maxOutput,
    nativeContext: limits.nativeContext,
    vramCeiling,
    vramMaxGb,
    rationale,
  };
}
