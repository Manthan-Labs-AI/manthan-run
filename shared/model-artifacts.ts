/**
 * The artifact every catalog recipe loads, its pinned revision, its
 * quantization and its license, per (model id, runtime).
 *
 * This is an audit record, not a spawn input. The agent presets stay the source of the
 * bytes a machine downloads (`apps/agent/src/runtime.ts` MODEL_PRESETS for GGUF,
 * `apps/agent/src/runtimes/vllm.ts` / `sglang.ts` for GPU, `shared/mac-mlx.ts` for MLX);
 * `shared/model-artifacts.test.ts` fails when a repo or a `--revision` here drifts from
 * them. Nothing here changes an argv.
 *
 * Pin rule: a certificate covers one revision. A row whose
 * `revision` is null loads a moving branch (`main`), so it is unpinned and the
 * recommendation engine never calls it production. Pins are added only with the exact
 * SHA a recipe was run on, or, for a recipe that has never run, the exact SHA it was
 * written against (read from the Hub history, never guessed). A pin is not a certificate:
 * certification still needs a passing run on that revision.
 *
 * License rule: `license` is recorded only where a recorded review or the upstream model card
 * states it. `licenseScope`:
 *   manthan_licensee   the license also permits running the model as a service for others.
 *   customer_licensee  the user runs it on their own hardware or cloud.
 *   unsafe             non-commercial or no license declared: never in a catalog.
 *   evaluation_only    the license allows evaluation only (no production, no API service to
 *                      third parties). Never offered in a catalog.
 *   unreviewed         not yet reviewed: users may run it themselves.
 */
import type { FleetModelRuntime } from "./model-recipes";

export type LicenseScope = "manthan_licensee" | "customer_licensee" | "unsafe" | "evaluation_only" | "unreviewed";

export type ModelArtifact = {
  modelId: string;
  runtime: FleetModelRuntime;
  /** Hugging Face repo (GGUF repo for llama.cpp). */
  repo: string;
  /** Pinned commit SHA, or null when the recipe follows a moving branch. */
  revision: string | null;
  /** Lowercase quantization label, e.g. "fp8", "nvfp4", "q4_k_m", "4bit". */
  quant: string;
};

/**
 * termsUrl: the developer's licence text, for a model released under its own licence and acceptable use
 * policy that customers must follow (Hosted Inference Terms, "Model terms"). The console model page links it.
 */
export type ModelLicense = {
  license: string | null;
  scope: LicenseScope;
  source: string;
  termsUrl?: string;
  /**
   * Hosted ids only: true when the hosted model is verified to be the checkpoint this record cites. Only then may a
   * customer surface say "open weights" or name this licence for the hosted model. Absent or false: not claimed.
   */
  servedCheckpointVerified?: boolean;
};

const gpu = (modelId: string, runtime: "vllm" | "sglang", repo: string, quant: string, revision: string | null = null): ModelArtifact => ({ modelId, runtime, repo, revision, quant });
// MLX packs download `main` today; Mac catalog GGUF rows carry the pinned revision (shared/mac-catalog.ts) (`resolve/main/...`, `MAC_MLX_BY_ID` REV = "main").
const gguf = (modelId: string, repo: string, quant: string, revision: string | null = null): ModelArtifact => ({ modelId, runtime: "llamacpp", repo, revision, quant });
const mlx = (modelId: string, repo: string, quant: string): ModelArtifact => ({ modelId, runtime: "mlx", repo, revision: null, quant });

export const MODEL_ARTIFACTS: readonly ModelArtifact[] = [
  // GPU servers. Revisions as passed in each preset's `--revision`.
  // Pins added 27 Nov 2026 for the three GPU recipes that followed Hub `main` (evidence
  // read from huggingface.co/api/models/<repo>/commits/main that day):
  // - gpt-oss-120b b5c939de: main since 26 Aug 2025 (no commit after it). Every recorded run,
  //   665 jobs 21 Aug - 25 Nov 2026 and a certification run on 26 Nov, loaded it.
  // - qwen3-coder-next da6e2ed2: main since 3 Feb 2026, before the recipe was written (19 Aug
  //   2026). The recipe has never run, so
  //   this is the SHA it was written against, not a certified one.
  // - mistral-small-4 45331841: main 7 Sep - 24 Nov 2026 (README only after b1a9048, 15 Jul).
  //   Main moved on 24 Nov to 084d6258, which regenerates chat_template.jinja with a dated
  //   default system prompt and changes tokenizer_config.json. The recipe (19 Aug 2026) was
  //   written against the earlier template and has never run, so the pin is the pre-change one.
  gpu("gpt-oss-120b", "vllm", "openai/gpt-oss-120b", "mxfp4", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
  gpu("gpt-oss-120b", "sglang", "openai/gpt-oss-120b", "mxfp4", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
  gpu("laguna-s-2.1", "vllm", "poolside/Laguna-S-2.1-NVFP4", "nvfp4", "07614121b31898586430f189d27a25a0be310843"),
  gpu("laguna-s-2.1", "sglang", "poolside/Laguna-S-2.1-INT4", "int4", "67dbeda456e68139f281c40831f9d12049d8fc11"),
  gpu("qwen3.5-122b-a10b", "sglang", "nvidia/Qwen3.5-122B-A10B-NVFP4", "nvfp4"),
  gpu("qwen3-coder-next", "vllm", "Qwen/Qwen3-Coder-Next-FP8", "fp8", "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c"),
  gpu("qwen3-coder-next", "sglang", "Qwen/Qwen3-Coder-Next-FP8", "fp8", "da6e2ed27304dd39abadd9c82ef50e8de67bdd4c"),
  gpu("qwen3-next-80b-a3b-thinking", "vllm", "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8", "fp8"),
  gpu("puzzle-75b-a9b", "vllm", "nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4", "nvfp4"),
  gpu("mistral-small-4", "vllm", "mistralai/Mistral-Small-4-119B-2603-NVFP4", "nvfp4", "45331841b631f4e281df8e959ea3cc9beb84298a"),
  gpu("mistral-small-4", "sglang", "mistralai/Mistral-Small-4-119B-2603-NVFP4", "nvfp4", "45331841b631f4e281df8e959ea3cc9beb84298a"),
  gpu("minimax-m2.7", "vllm", "nvidia/MiniMax-M2.7-NVFP4", "nvfp4"),
  gpu("minimax-m2.7", "sglang", "nvidia/MiniMax-M2.7-NVFP4", "nvfp4"),
  gpu("gpt-oss-20b", "vllm", "openai/gpt-oss-20b", "mxfp4", "6cee5e81ee83917806bbde320786a8fb61efebee"),
  gpu("gemma-4-12b", "vllm", "google/gemma-4-12B-it-qat-w4a16-ct", "qat-w4a16", "1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee"),
  gpu("nemotron-3.5-super-vl", "vllm", "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4", "nvfp4", "ae1368329b1fc76b71534c5d04b87b35d9cc6e15"),
  gpu("glm-5.3-flash-selfhost", "vllm", "RedHatAI/GLM-5.3-Flash-NVFP4", "nvfp4", "4756632d3fdf88095feaa87974d41354b2afdca4"),
  gpu("deepseek-v4-flash-0731-selfhost", "vllm", "deepseek-ai/DeepSeek-V4-Flash-0731", "fp8", "7872f01b1d1fe23eabc4c98b48bffcef5a386062"),
  gpu("nemotron-3-ultra-selfhost", "vllm", "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4", "nvfp4", "02462641f13d3af838b904f48195b9bb8a1e4ebc"),
  gpu("qwen3.8-27b", "vllm", "Qwen/Qwen3.8-27B-FP8", "fp8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"),
  gpu("qwen3.6-35b-a3b", "vllm", "Qwen/Qwen3.6-35B-A3B-FP8", "fp8", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"),
  gpu("gemma-4-26b-a4b", "vllm", "google/gemma-4-26B-A4B-it", "bf16", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
  // Gemma 4 31B GPU recipes (30 Nov 2026). Pins read that day from
  // huggingface.co/api/models/<repo>/revision/main and /commits/main (Hub main = these SHAs;
  // never run yet, so these are the SHAs the recipes were written against, not certificates):
  // - google/gemma-4-31B-it 842da379 (20 Jul 2026, "Add response_template to
  //   tokenizer_config.json"), 2 BF16 shards, 62,546,338,248 bytes (58.25 GiB).
  // - RedHatAI/gemma-4-31B-it-FP8-dynamic d4ab4f57 (13 Aug 2026, README only), FP8 per-channel
  //   weights + dynamic per-token activations (compressed-tensors; vision tower, embeddings and
  //   lm_head kept BF16), 33,268,122,536 bytes (30.98 GiB). Card validated on vLLM 0.24.0.
  gpu("gemma-4-31b-bf16", "vllm", "google/gemma-4-31B-it", "bf16", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
  gpu("gemma-4-31b-fp8", "vllm", "RedHatAI/gemma-4-31B-it-FP8-dynamic", "fp8", "d4ab4f579dd3516f97d8a6a4c98d0653480bad15"),
  gpu("pi05", "sglang", "lerobot/pi05_base", "bf16"),
  gpu("qwen3-omni-30b-a3b", "vllm", "Qwen/Qwen3-Omni-30B-A3B-Instruct", "bf16"),
  // Mac llama.cpp (GGUF). `deepseek-coder-v2-lite` carries a local cache label
  // (`mla-2026-07-30`), not an upstream SHA, so it is unpinned like the rest.
  gguf("qwen3-omni-30b-a3b", "ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF", "q4_k_m", "6e35a28f4a19b18730f8949b0c579c6429649ab8"),
  gguf("laguna-xs-2.1", "poolside/Laguna-XS-2.1-GGUF", "q4_k_m", "1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6"),
  gguf("qwen3.5-4b", "jc-builds/Qwen3.5-4B-Q4_K_M-GGUF", "q4_k_m", "816bbda2c1aa35e679d6146eccda1302f460473a"),
  gguf("qwen3.5-27b", "bartowski/Qwen_Qwen3.5-27B-GGUF", "q4_k_m", "d7b113c40283f4d99f4eb0ec20d126ad653cc736"),
  gguf("qwen3.6-27b", "bartowski/Qwen_Qwen3.6-27B-GGUF", "q4_k_m", "4612927928b49982f8319dc3e2e6f62b9b73b192"),
  gguf("qwen3.8-27b", "bartowski/Qwen3.8-27B-GGUF", "q4_k_m", "87410e7b9a5c21e6ca70c0c9cc5237de909fe621"),
  gguf("qwen3.6-35b-a3b", "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF", "q4_k_m", "5c2410d71524f4f72b023ce8daf7a80528226d5f"),
  gguf("gemma-4-26b-a4b", "google/gemma-4-26B-A4B-it-qat-q4_0-gguf", "q4_0", "d1c082be9cf3c8a514acf63b8761f4b41935842e"),
  gguf("iquest-coder-v1-14b-thinking", "xhxlb/IQuest-Coder-V1-14B-Thinking-GGUF", "q4_k_m", "5b6442069c2407b00048393fb6f20e13f7a479f1"),
  gguf("devstral-small-2", "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF", "q4_k_m", "6e458b8add42681bfd023de5eab93637694aaf82"),
  gguf("north-mini-code-1.0", "bartowski/North-Mini-Code-1.0-GGUF", "q4_k_m", "6ff6563002170723a6f7a672bf4c99775be6c0dd"),
  gguf("north-mini-code-1.0-iq3", "unsloth/North-Mini-Code-1.0-GGUF", "iq3_s", "e306bb4bf0df610f5471d97a01de2b6e0b24d356"),
  gguf("nemotron-cascade-2", "bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF", "q4_k_s", "931b595fc71b7ca14fb9d935af011f69f7c0434c"),
  gguf("bonsai-2", "prism-ml/Ternary-Bonsai-2-27B-gguf", "ptq1_0", "839bd57023c1558945afea70a74fa83c054f35f9"),
  gguf("qwen3-coder-30b-a3b", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "q4_k_m", "b17cb02dd882d5b6ab62fc777ad2995f19668350"),
  gguf("qwen3-coder-30b-a3b-iq3", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", "iq3_xxs", "b17cb02dd882d5b6ab62fc777ad2995f19668350"),
  gguf("deepseek-coder-v2-lite", "vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF", "q4_k_m"),
  gguf("glm-4.7-flash", "unsloth/GLM-4.7-Flash-GGUF", "q4_k_m", "0d32489ecb9db6d2a4fc93bd27ef01519f95474d"),
  gguf("glm-4.7-flash-iq3", "unsloth/GLM-4.7-Flash-GGUF", "iq3_xxs", "0d32489ecb9db6d2a4fc93bd27ef01519f95474d"),
  gguf("qwen3-14b", "Qwen/Qwen3-14B-GGUF", "q4_k_m", "530227a7d994db8eca5ab5ced2fb692b614357fd"),
  gguf("ministral-3-14b", "mistralai/Ministral-3-14B-Instruct-2512-GGUF", "q4_k_m", "74fac473c43357d7fb2671713608183cc72496d0"),
  gguf("mellum2-12b-thinking", "JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M", "q4_k_m", "71a489e7b95efacf89feaaa6fe3b2995f3542409"),
  gguf("qwen1.5b", "bartowski/Qwen2.5-1.5B-Instruct-GGUF", "q4_k_m", "9eadc66189c7641e1ddd226b8267a9119b2ce2d4"),
  gguf("qwen3.5-2b", "bartowski/Qwen_Qwen3.5-2B-GGUF", "q4_k_m", "7d26695454df6de5fbcce2e58681e62dae06ce43"),
  gguf("llama3.1-8b", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "q4_k_m", "bf5b95e96dac0462e2a09145ec66cae9a3f12067"),
  // Mac catalog builds without an earlier row (pinned).
  gguf("qwen3.6-35b-a3b-iq3", "unsloth/Qwen3.6-35B-A3B-GGUF", "iq3_xxs", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("qwen3.6-35b-a3b-q3", "unsloth/Qwen3.6-35B-A3B-GGUF", "q3_k_m", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("qwen3.6-35b-a3b-iq4", "unsloth/Qwen3.6-35B-A3B-GGUF", "iq4_xs", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("qwen3.6-35b-a3b-q5", "unsloth/Qwen3.6-35B-A3B-GGUF", "q5_k_m", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("qwen3.6-35b-a3b-q6", "unsloth/Qwen3.6-35B-A3B-GGUF", "q6_k", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("qwen3.6-35b-a3b-q8", "unsloth/Qwen3.6-35B-A3B-GGUF", "q8_0", "a483e9e6cbd595906af30beda3187c2663a1118c"),
  gguf("mellum2.1-12b-thinking", "JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF", "q4_k_m", "42f68c5f53975b7b88bd6dca61161ae88dc3c149"),
  gguf("qwen3.5-9b", "unsloth/Qwen3.5-9B-GGUF", "q4_k_m", "3885219b6810b007914f3a7950a8d1b469d598a5"),
  gguf("gpt-oss-20b", "ggml-org/gpt-oss-20b-GGUF", "mxfp4", "41e8a94d15d62070b36cf4553a0250717ecf46b8"),
  gguf("gemma-4-e4b", "google/gemma-4-E4B-it-qat-q4_0-gguf", "q4_0", "4b4a2c1d584be7264f87aac328a1bc739ce81b6c"),
  gguf("inkling-2-mini", "unsloth/Inkling-2-Mini-GGUF", "ud-q4_k_m", "8078d149286eec7193795413b9e0643da6d11fa1"),
  gguf("gemma-4-12b", "google/gemma-4-12B-it-qat-q4_0-gguf", "q4_0", "29d097773436b69ff9feafd636ab4cf873786537"),
  gguf("qwen3-coder-next", "unsloth/Qwen3-Coder-Next-GGUF", "q3_k_xl", "ce09c67b53bc8739eef83fe67b2f5d293c270632"),
  gguf("gemma-4-31b", "google/gemma-4-31B-it-qat-q4_0-gguf", "q4_0", "59dde24573e7e61570dba08b18a2e1fe246955ed"),
  // Mac MLX packs (`shared/mac-mlx.ts`).
  mlx("qwen3.5-4b", "mlx-community/Qwen3.5-4B-MLX-4bit", "4bit"),
  mlx("qwen3.5-27b", "mlx-community/Qwen3.5-27B-4bit", "4bit"),
  mlx("qwen3.6-27b", "mlx-community/Qwen3.6-27B-4bit", "4bit"),
  mlx("qwen3.8-27b", "mlx-community/Qwen3.8-27B-4bit", "4bit"),
  mlx("qwen3.6-35b-a3b", "mlx-community/Qwen3.6-35B-A3B-4bit", "4bit"),
  mlx("devstral-small-2", "mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit", "4bit"),
  mlx("nemotron-cascade-2", "mlx-community/Nemotron-Cascade-2-30B-A3B-4bit", "4bit"),
  mlx("qwen3-coder-30b-a3b", "mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit", "4bit"),
  mlx("deepseek-coder-v2-lite", "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit", "4bit"),
  mlx("glm-4.7-flash", "mlx-community/GLM-4.7-Flash-4bit", "4bit"),
  mlx("qwen3-14b", "mlx-community/Qwen3-14B-4bit", "4bit"),
  mlx("ministral-3-14b", "mlx-community/Ministral-3-14B-Instruct-2512-4bit", "4bit"),
  mlx("qwen1.5b", "mlx-community/Qwen2.5-1.5B-Instruct-4bit", "4bit"),
  mlx("llama3.1-8b", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit", "4bit"),
  mlx("wan2.2-ti2v-5b", "Anes1032/Wan2.2-TI2V-5B-mlx-q8", "q8"),
  // Phone rows (llama.rn) ship inside the phone-node bundle, not from an agent preset.
  gguf("qwen2.5-1.5b", "phone-node bundle", "q4_k_m"),
  gguf("qwen2.5-0.5b", "phone-node bundle", "q4_k_m"),
  gguf("qwen2.5-3b", "phone-node bundle", "q4_k_m"),
  gguf("llama-3.2-1b", "phone-node bundle", "q4_k_m"),
  gguf("llama-3.2-3b", "phone-node bundle", "q4_k_m"),
];

const RESEARCH = "model certification record";
const yes = (license: string): ModelLicense => ({ license, scope: "manthan_licensee", source: `${RESEARCH} section 1 (commercial use and use as a service: yes)` });
const LICENSING = "licence review of 2026-11-26";
const mac = (license: string, card: string): ModelLicense => ({ license, scope: "customer_licensee", source: `huggingface.co/${card} card license tag, read 2026-11-27 (Mac catalog)` });

/** Licenses recorded with a source. Every other id is `unreviewed`. */
const MODEL_LICENSES: Record<string, ModelLicense> = {
  "qwen3.8-27b": yes("Apache-2.0"),
  "qwen3.6-35b-a3b": yes("Apache-2.0"),
  "nemotron-3.5-super-vl": yes("OpenMDW-1.1"),
  "gpt-oss-120b": yes("Apache-2.0"),
  "laguna-s-2.1": yes("OpenMDW-1.1"),
  "laguna-xs-2.1": yes("OpenMDW-1.1"),
  "gemma-4-26b-a4b": yes("Apache-2.0"),
  "gemma-4-12b": yes("Apache-2.0"),
  // Gemma 4 is Apache 2.0 (license: apache-2.0 on both cards at the pinned revisions, license
  // link ai.google.dev/gemma/docs/gemma_4_license; not gated). Apache 2.0 permits commercial
  // use and hosting as a service. The Mac `gemma-4-31b` row below is unchanged.
  "gemma-4-31b-bf16": { license: "Apache-2.0", scope: "manthan_licensee", source: "huggingface.co/google/gemma-4-31B-it card at revision 842da379 (license: apache-2.0, Gemma 4 license page ai.google.dev/gemma/docs/gemma_4_license), read 2026-11-30" },
  "gemma-4-31b-fp8": { license: "Apache-2.0", scope: "manthan_licensee", source: "huggingface.co/RedHatAI/gemma-4-31B-it-FP8-dynamic card at revision d4ab4f57 (license: apache-2.0, base google/gemma-4-31B-it), read 2026-11-30" },
  // HF card at the pinned revision: license mit (LICENSE file in the repo). Recorded as
  // MIT permits use as a service.
  "glm-5.3-flash-selfhost": { license: "MIT", scope: "manthan_licensee", source: "huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4 card, revision 4756632d (license: mit; MIT permits hosting as a service), read 2026-11-30" },
  // HF card and LICENSE at the pinned revision: MIT (weights and code), not gated. Self-host only.
  "deepseek-v4-flash-0731-selfhost": { license: "MIT", scope: "manthan_licensee", source: "huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 card and LICENSE, revision 7872f01b (license: mit; MIT permits hosting as a service), read 2026-11-30" },
  "nemotron-3-ultra-selfhost": { license: "OpenMDW-1.1", scope: "manthan_licensee", source: "huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 card at revision 02462641 (license: other, license_name openmdw-1.1, not gated; permits commercial use and hosting), read 2026-12-26" },
  // License records read 2026-12-07 from the official Hugging Face cards and LICENSE files.
  // DeepSeek V4.1 Flash: deepseek-ai/DeepSeek-V4.1-Flash (revision 314113f8, not gated) and its
  // -1017 build (revision 08c8657f, not gated): license: mit, LICENSE is the
  // standard MIT text (Copyright (c) 2023 DeepSeek). MIT permits commercial use, sale and hosting as
  // a service; the only condition is keeping the copyright and permission notice.
  "deepseek-v4.1-flash": {
    license: "MIT",
    servedCheckpointVerified: true, // the primary lists hugging_face_id deepseek-ai/DeepSeek-V4.1-Flash-1214; the standby serves that repo id
    scope: "manthan_licensee",
    source: "huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash card (revision 314113f8) and huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 card (revision 08c8657f): license mit, LICENSE https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/LICENSE (standard MIT; commercial use and hosting as a service permitted), read 2026-12-07",
  },
  // A faster serving tier of the same weights (DeepSeek-V4.1-Flash-1017): the same license record as
  // deepseek-v4.1-flash.
  "deepseek-v4.1-flash-fast": {
    license: "MIT",
    servedCheckpointVerified: true, // the primary lists hugging_face_id deepseek-ai/DeepSeek-V4.1-Flash-1214
    scope: "manthan_licensee",
    source: "Same weights as deepseek-v4.1-flash: huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 card (revision 08c8657f): license mit, LICENSE https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/LICENSE (standard MIT; commercial use and hosting as a service permitted), read 2026-12-07",
  },
  // DeepSeek V4 Pro: deepseek-ai/DeepSeek-V4-Pro-0813 (revision 72e1d323, not
  // gated; DeepSeek's deepseek-v4-pro is V4-Pro-0813): license mit, standard MIT LICENSE.
  "deepseek-v4-pro": {
    license: "MIT",
    servedCheckpointVerified: true,
    scope: "manthan_licensee",
    source: "huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 card (revision 72e1d323): license mit, LICENSE https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/main/LICENSE (standard MIT; commercial use and hosting as a service permitted), read 2026-12-07",
  },
  // GLM-5.3: zai-org/GLM-5.3 (revision ba32f8c1, not gated): license other, license_name glm-5.3.
  // The GLM-5.3 License is an MIT-style grant (use, copy, modify, distribute, sublicense, sell; run,
  // deploy, fine-tune) with the notice kept. One added condition: a licensee running a Model as a
  // Service business whose aggregate revenue with affiliates exceeds USD 10 billion in any 12
  // consecutive months must pass Z.AI's security review before commercial use. Manthan is far
  // below that threshold, so commercial hosting is permitted. Re-review if that ever changes.
  "glm-5.3": {
    license: "GLM-5.3 License",
    servedCheckpointVerified: true,
    scope: "manthan_licensee",
    source: "huggingface.co/zai-org/GLM-5.3 card (revision ba32f8c1, license: other, license_name glm-5.3) and LICENSE https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE (MIT-style grant incl. sell and deploy; Model as a Service needs Z.AI security review only above USD 10B aggregate revenue in 12 months), read 2026-12-07",
  },
  "glm-5.4": {
    license: "GLM-5.4 License",
    servedCheckpointVerified: false,
    scope: "manthan_licensee",
    termsUrl: "https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE",
    source: "huggingface.co/zai-org/GLM-5.4 card (revision e123c583, license: other) and LICENSE https://huggingface.co/zai-org/GLM-5.4/blob/main/LICENSE (MIT-style grant incl. sell and deploy; Model as a Service needs Z.AI security review only above USD 1B aggregate revenue in 12 months), read 2026-12-25",
  },
  // Kimi K3.1 Pro: moonshotai/Kimi-K3.1-Pro (revision 80aff651, not gated): license other,
  // license_name kimi-k3.1-pro. The Kimi K3.1-Pro License is an MIT-style grant (use, copy, modify,
  // distribute, sublicense, sell; run, deploy) with the notice kept, plus: (2) a Model as a Service
  // business whose aggregate revenue with affiliates exceeds USD 20 million in any 12 consecutive
  // months needs a separate agreement with Moonshot AI before commercial use; (3) a product with
  // more than 100 million monthly active users or more than USD 20 million monthly revenue must
  // display "Kimi K3.1-Pro" prominently. Manthan is below both thresholds today, so commercial
  // hosting is permitted. Operator note: re-review this record before Manthan's aggregate revenue
  // approaches USD 20 million in 12 months.
  "kimi-k3.1-pro": {
    license: "Kimi K3.1-Pro License",
    servedCheckpointVerified: true, // the primary lists hugging_face_id moonshotai/Kimi-K3.1-Pro
    scope: "manthan_licensee",
    termsUrl: "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE",
    source: "huggingface.co/moonshotai/Kimi-K3.1-Pro card (revision 80aff651, license: other, license_name kimi-k3.1-pro) and LICENSE https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/LICENSE (MIT-style grant incl. sell and deploy; Model as a Service needs a Moonshot AI agreement above USD 20M aggregate revenue in 12 months; name display above 100M MAU or USD 20M monthly revenue), read 2026-12-07",
  },
  // Amazon Ergo 1.0 (hosted id ergo-1.0): Amazon-FMR/Ergo
  // (revision 6c3135eb, not gated): license other, license_name amazon-ergo-open-weight-license.
  // The Amazon Ergo Open-Weights License is an MIT-style grant (use, run, deploy, copy, modify,
  // distribute, sublicense, sell) with the licence text kept, plus: (3) a Model as a Service business
  // whose aggregate gross revenue with affiliates exceeds USD 20 million in any 12 consecutive months
  // needs a separate written agreement with Amazon before offering the model; and an acceptable-use
  // exhibit (no use by individuals under 18, disclose risks to end users, human oversight for
  // consequential decisions, EU AI Act prohibited and high-risk uses excluded), which Manthan's hosted
  // terms must cover. Hosted only (never self-hosted here), so it has no MODEL_ARTIFACTS row.
  "ergo-1.0": {
    license: "Amazon Ergo Open-Weights License",
    servedCheckpointVerified: true, // the primary lists hugging_face_id Amazon-FMR/Ergo
    scope: "manthan_licensee",
    termsUrl: "https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md",
    source: "huggingface.co/Amazon-FMR/Ergo card (revision 6c3135eb42c8ef2ae46eb693e1a503f57432ff26, license: other, license_name amazon-ergo-open-weight-license, not gated) and LICENSE.md https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/LICENSE.md (MIT-style grant incl. sublicense, sell and deploy; Model as a Service needs a written Amazon agreement above USD 20M aggregate gross revenue in 12 months; acceptable-use exhibit incl. no users under 18 and end-user risk disclosure), read 2026-12-12",
  },
  // Hosted ids only (no MODEL_ARTIFACTS row), licences read from the Hugging Face cards at the pinned revisions. A hosted
  // id never shares a name with a local one: `gemma-4-31b-it` is hosted, `gemma-4-31b` is the Mac catalogue's.
  "qwen4-35b-a3b": { license: "Apache-2.0", scope: "manthan_licensee", servedCheckpointVerified: true, source: "huggingface.co/Qwen/Qwen4-35B-A3B card at revision c93e56b8 (license: apache-2.0, not gated), read 2026-12-21" },
  "gemma-4-31b-it": { license: "Apache-2.0", scope: "manthan_licensee", servedCheckpointVerified: true, source: "huggingface.co/google/gemma-4-31B-it card at revision 842da379 (license: apache-2.0, not gated; Gemma 4 license page ai.google.dev/gemma/docs/gemma_4_license), read 2026-12-21" },
  // The same weights with the larger window: the same license record as glm-5.3-flash.
  "glm-5.3-flash-1m": { license: "MIT", scope: "manthan_licensee", servedCheckpointVerified: false, source: "Same weights as glm-5.3-flash: huggingface.co/zai-org/GLM-5.3-Flash card at revision 46a050be (license: mit, not gated; MIT permits hosting as a service), read 2026-12-21" },
  "glm-5.3-flash": { license: "MIT", scope: "manthan_licensee", servedCheckpointVerified: false, source: "huggingface.co/zai-org/GLM-5.3-Flash card at revision 46a050be (license: mit, not gated; MIT permits hosting as a service), read 2026-12-21" },
  "gemma-4-26b-a4b-it": { license: "Apache-2.0", scope: "manthan_licensee", servedCheckpointVerified: true, source: "huggingface.co/google/gemma-4-26B-A4B-it card at revision 4d7ae498 (license: apache-2.0, not gated; Gemma 4 license page ai.google.dev/gemma/docs/gemma_4_license), read 2026-12-21" },
  // Tencent Hy Licence 1.0 = Apache-2.0 plus section 10: a separate written licence is needed above the revenue or
  // monthly-user threshold in `source`. No territory exclusion.
  "hy4-flash": {
    license: "Tencent Hy Licence 1.0",
    servedCheckpointVerified: true,
    scope: "manthan_licensee",
    termsUrl: "https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE",
    source: "huggingface.co/tencent/Hy4-flash card at revision 1e3e4005 (license: other, license_name tencent-hy-license, not gated) and LICENSE (Apache-2.0 terms plus section 10: Model as a Service needs a Tencent licence above USD 50M revenue in 12 months or 100M MAU; no territory limit), read 2026-12-21",
  },
  "hy4.1-flash": {
    license: "Tencent Hy Licence 1.0",
    servedCheckpointVerified: true,
    scope: "manthan_licensee",
    termsUrl: "https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE",
    source: "huggingface.co/tencent/Hy4.1-flash card at revision e0835510 (license: other, license_name tencent-hy-license, not gated) and LICENSE (Apache-2.0 terms plus section 10: Model as a Service needs a Tencent licence above USD 50M revenue in 12 months or 100M MAU; no territory limit; the file is byte for byte the Hy4-flash licence), read 2026-12-27",
  },
  "ling-3.3-flash": { license: "MIT", scope: "manthan_licensee", servedCheckpointVerified: false, source: "huggingface.co/inclusionAI/Ling-3.3-flash card at revision dc830a57 (license: mit, not gated; MIT permits hosting as a service), read 2026-12-27" },
  "nvidia-nemotron-3.5-super-vl": { license: "OpenMDW-1.1", scope: "manthan_licensee", servedCheckpointVerified: false, source: "huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 card at revision ae136832 (license: other, license_name openmdw-1.1, not gated), read 2026-12-21" },
  "nemotron-3-ultra-550b-a55b": { license: "OpenMDW-1.1", scope: "manthan_licensee", servedCheckpointVerified: false, source: "huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 card at revision 02462641 (license: other, license_name openmdw-1.1, not gated), read 2026-12-21" },
  "qwen2.5-3b": { license: "qwen-research", scope: "unsafe", source: `${RESEARCH} section 2 finding 6 (non-commercial)` },
  "iquest-coder-v1-14b-thinking": { license: null, scope: "unsafe", source: `${RESEARCH} section 2 finding 6 (GGUF repos declare no license)` },
  // Read 2026-11-26 from the Hugging Face cards (commercial use and hosting as a service: yes).
  "gpt-oss-20b": { license: "Apache-2.0", scope: "manthan_licensee", source: `${LICENSING}; huggingface.co/openai/gpt-oss-20b card at revision 6cee5e81 (Apache 2.0 + USAGE_POLICY), read 2026-11-26` },
  "qwen3-coder-next": { license: "Apache-2.0", scope: "manthan_licensee", source: `${LICENSING}; huggingface.co/Qwen/Qwen3-Coder-Next-FP8 card at main (Apache 2.0), read 2026-11-26` },
  "mistral-small-4": { license: "Apache-2.0", scope: "manthan_licensee", source: `${LICENSING}; huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4 card at main (Apache 2.0), read 2026-11-26` },
  // Mac catalog (shared/mac-catalog.ts): license tag on the Hugging Face card of the pinned GGUF
  // repo, read 2026-11-27. Recorded as customer_licensee (the user runs it on their own Mac);
  // use as a service is not reviewed by these rows.
  "qwen3.5-2b": mac("Apache-2.0", "bartowski/Qwen_Qwen3.5-2B-GGUF@7d266954"),
  "qwen3.5-4b": mac("Apache-2.0", "jc-builds/Qwen3.5-4B-Q4_K_M-GGUF@816bbda2"),
  "qwen3.5-9b": mac("Apache-2.0", "unsloth/Qwen3.5-9B-GGUF@3885219b"),
  "gemma-4-e4b": mac("Apache-2.0", "google/gemma-4-E4B-it-qat-q4_0-gguf@4b4a2c1d"),
  "gemma-4-31b": mac("Apache-2.0", "google/gemma-4-31B-it-qat-q4_0-gguf@59dde245"),
  "mellum2.1-12b-thinking": mac("Apache-2.0", "JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF@42f68c5f"),
  "mellum2-12b-thinking": mac("Apache-2.0", "JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M@71a489e7"),
  "north-mini-code-1.0": mac("Apache-2.0", "bartowski/North-Mini-Code-1.0-GGUF@6ff65630"),
  "qwen3-coder-30b-a3b": mac("Apache-2.0", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF@b17cb02d"),
  "glm-4.7-flash": mac("MIT", "unsloth/GLM-4.7-Flash-GGUF@0d32489e"),
  "ministral-3-14b": mac("Apache-2.0", "mistralai/Ministral-3-14B-Instruct-2512-GGUF@74fac473"),
  "nemotron-cascade-2": mac("NVIDIA Open Model License", "bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF@931b595f (license: other)"),
  // Card read 2026-12-03 (license: apache-2.0, base thinkingmachines/Inkling-2-Mini, not gated).
  "inkling-2-mini": mac("Apache-2.0", "unsloth/Inkling-2-Mini-GGUF@8078d149"),
  // Evaluation only: no production use, no API service to third parties without written
  // authorization. Never offered in a catalog.
  "minimax-m2.7": {
    license: "NVIDIA Software and Model Evaluation License + MiniMax M2.7 Non-Commercial License",
    scope: "evaluation_only",
    source: `${LICENSING}; huggingface.co/nvidia/MiniMax-M2.7-NVFP4 governing terms and github.com/MiniMax-AI/MiniMax-M2.7 LICENSE, read 2026-11-26`,
  },
};

const UNREVIEWED: ModelLicense = { license: null, scope: "unreviewed", source: "Not yet reviewed." };

const norm = (id: string) => String(id || "").trim().toLowerCase();

export function artifactFor(modelId: string, runtime: FleetModelRuntime): ModelArtifact | null {
  const id = norm(modelId);
  return MODEL_ARTIFACTS.find((a) => a.modelId === id && a.runtime === runtime) ?? null;
}

export function isArtifactPinned(a: Pick<ModelArtifact, "revision"> | null | undefined): boolean {
  return !!a && typeof a.revision === "string" && /^[0-9a-f]{40}$/.test(a.revision);
}

export function modelLicense(modelId: string): ModelLicense {
  return MODEL_LICENSES[norm(modelId)] ?? UNREVIEWED;
}

/** Never in a catalog or recommendation. */
export function isLicenseUnsafe(modelId: string): boolean {
  return modelLicense(modelId).scope === "unsafe";
}

/** Evaluation-only license: never offered in a catalog. */
export function isEvaluationOnlyLicense(modelId: string): boolean {
  return modelLicense(modelId).scope === "evaluation_only";
}

/** Rows that load a moving branch (unpinned). */
export function unpinnedArtifacts(): ModelArtifact[] {
  return MODEL_ARTIFACTS.filter((a) => !isArtifactPinned(a));
}
