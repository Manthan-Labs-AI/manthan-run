/**
 * Machine capability probe + inference runtime selection.
 * Capability-based (not OS-only). No cloud/GCP coupling.
 */
import { spawnSync } from "node:child_process";
import { getMachineSpecs } from "./specs";
import { isLocalMode } from "./run-mode";
import { agentMlxAllowed, MLX_NOT_AVAILABLE_NOTICE } from "../../../shared/mac-mlx";
import {
  capabilitiesForModelRef,
  deepseekV4SelfhostReasoningEffort,
  glm53SelfhostTemplateReasoningEffort,
  inkling2TemplateReasoningEffort,
  isNemotronUltraSelfhostModelRef,
  nemotronUltraSelfhostReasoningEffort,
} from "../../../shared/model-capabilities";

export type InferenceRuntimeKind =
  | "llamacpp"
  | "vllm"
  | "vllm-omni"
  | "sglang"
  | "mlx";

/** vLLM / vLLM-Omni / SGLang OpenAI server on G4 (no llama.cpp `/slots`). */
export function isGpuServerRuntime(
  kind: InferenceRuntimeKind | string | undefined | null,
): boolean {
  const k = String(kind || "").toLowerCase();
  return k === "vllm" || k === "vllm-omni" || k === "sglang";
}

export type GpuInfo = {
  index: number;
  name: string;
  /** MiB from nvidia-smi. */
  memoryTotalMiB: number;
};

export type MachineCapabilities = {
  platform: NodeJS.Platform;
  arch: string;
  ramTotalGb: number;
  ramFreeGb: number;
  metalAvailable: boolean;
  nvidiaVisible: boolean;
  cudaAvailable: boolean;
  gpus: GpuInfo[];
  vramTotalGb: number;
  /** Best single-GPU VRAM (GiB). */
  vramMaxGb: number;
  /**
   * True for MIG / fractional vGPU / time-sliced slices (e.g. GCP g4-standard-24
   * "DC-*-*Q"). CUDA graph capture is unsafe / can hard-lock the host on these.
   */
  gpuPartitioned: boolean;
};

export type RuntimeSelection = {
  kind: InferenceRuntimeKind;
  reason: string;
  caps: MachineCapabilities;
  override: InferenceRuntimeKind | "auto";
};

let cachedCaps: MachineCapabilities | null = null;

function envRuntimeOverride(): InferenceRuntimeKind | "auto" {
  const raw = (
    process.env.MANTHAN_RUNTIME ||
    process.env.INFERENCE_RUNTIME ||
    "auto"
  )
    .trim()
    .toLowerCase();
  if (
    raw === "vllm" ||
    raw === "vllm-omni" ||
    raw === "sglang" ||
    raw === "llamacpp" ||
    raw === "llama.cpp" ||
    raw === "mlx"
  ) {
    // Mac is llama.cpp only (decided 2026-11-26). MLX stays in the code
    // behind the undocumented MANTHAN_EXPERIMENTAL_MLX=1; without it a stale
    // MANTHAN_RUNTIME=mlx runs llama.cpp and the hello never advertises mlx. Open-source
    // Manthan Run (8 Dec 2026): `serve --backend mlx` sets the locked-runtime env after its checks.
    if (raw === "mlx" && !agentMlxAllowed()) {
      console.warn(`[capabilities] ${MLX_NOT_AVAILABLE_NOTICE}`);
      return "llamacpp";
    }
    return raw === "llama.cpp" ? "llamacpp" : raw;
  }
  if (raw === "auto" || !raw) return "auto";
  console.warn(
    `[capabilities] unknown MANTHAN_RUNTIME="${raw}" - using auto`,
  );
  return "auto";
}

function mibToGb(mib: number): number {
  return Math.max(0, Math.round((mib / 1024) * 10) / 10);
}

function probeNvidiaGpus(): GpuInfo[] {
  try {
    const r = spawnSync(
      "nvidia-smi",
      [
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
      ],
      { encoding: "utf8", timeout: 4000 },
    );
    if (r.status !== 0 || !r.stdout?.trim()) return [];
    const gpus: GpuInfo[] = [];
    for (const line of r.stdout.trim().split("\n")) {
      const parts = line.split(",").map((p) => p.trim());
      if (parts.length < 3) continue;
      const index = Number(parts[0]);
      const memoryTotalMiB = Number(parts[2]);
      if (!Number.isFinite(index) || !Number.isFinite(memoryTotalMiB)) continue;
      gpus.push({
        index,
        name: parts[1] || `GPU${index}`,
        memoryTotalMiB,
      });
    }
    return gpus;
  } catch {
    return [];
  }
}

function probeCudaAvailable(nvidiaVisible: boolean): boolean {
  if (!nvidiaVisible) return false;
  // Driver present is enough for runtime CUDA; nvcc is optional (toolkit).
  try {
    const r = spawnSync("nvidia-smi", ["-L"], {
      encoding: "utf8",
      timeout: 3000,
    });
    return r.status === 0 && !!r.stdout?.trim();
  } catch {
    return false;
  }
}

/**
 * Detect MIG / fractional vGPU / time-sliced GPUs.
 * GCP g4-standard-24 names look like "… DC-2-48Q"; nvidia-smi shows MIG Enabled.
 */
export function probeGpuPartitioned(gpus: GpuInfo[]): boolean {
  if (gpus.some((g) => /\bDC-\d|vGPU|MIG\b/i.test(g.name))) return true;
  try {
    const r = spawnSync("nvidia-smi", ["-q"], {
      encoding: "utf8",
      timeout: 5000,
    });
    if (r.status !== 0 || !r.stdout) return false;
    if (/MIG\s+Mode\s+[^\n]*\n\s+Current\s+:\s+Enabled/i.test(r.stdout)) {
      return true;
    }
    if (/vGPU Virtualization Mode\s+:\s+(?!None)/i.test(r.stdout)) {
      return true;
    }
    if (/GPU Instance ID/i.test(r.stdout) && /MIG devices:/i.test(r.stdout)) {
      return true;
    }
  } catch {
    // ignore
  }
  return false;
}

function probeMetalAvailable(): boolean {
  if (process.platform !== "darwin") return false;
  try {
    const r = spawnSync(
      "system_profiler",
      ["SPDisplaysDataType", "-detailLevel", "mini"],
      { encoding: "utf8", timeout: 5000 },
    );
    if (r.status !== 0 || !r.stdout) {
      // Apple Silicon Macs almost always have Metal even if profiler fails.
      return process.arch === "arm64";
    }
    return /Metal|Apple M\d|Chipset Model:\s*Apple/i.test(r.stdout);
  } catch {
    return process.arch === "arm64";
  }
}

/** Probe once per process (override with force). */
export function detectMachineCapabilities(opts?: {
  force?: boolean;
}): MachineCapabilities {
  if (cachedCaps && !opts?.force) return cachedCaps;
  const specs = getMachineSpecs();
  const gpus = probeNvidiaGpus();
  const nvidiaVisible = gpus.length > 0;
  const vramTotalGb = mibToGb(
    gpus.reduce((sum, g) => sum + g.memoryTotalMiB, 0),
  );
  const vramMaxGb = mibToGb(
    gpus.reduce((max, g) => Math.max(max, g.memoryTotalMiB), 0),
  );
  cachedCaps = {
    platform: process.platform,
    arch: process.arch,
    ramTotalGb: specs.ramTotalGb,
    ramFreeGb: specs.ramFreeGb,
    metalAvailable: probeMetalAvailable(),
    nvidiaVisible,
    cudaAvailable: probeCudaAvailable(nvidiaVisible),
    gpus,
    vramTotalGb,
    vramMaxGb,
    gpuPartitioned: nvidiaVisible ? probeGpuPartitioned(gpus) : false,
  };
  return cachedCaps;
}

/** Test helper - inject capabilities without probing hardware. */
export function setMachineCapabilitiesForTests(
  caps: MachineCapabilities | null,
): void {
  cachedCaps = caps;
}

export function isPuzzleVllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "puzzle-75b-a9b" ||
    key === "nemotron-puzzle" ||
    key === "nemotron-puzzle-75b" ||
    key === "nemotron-labs-3-puzzle"
  );
}

/** Mistral Small 4 119B-A6.5B NVFP4 (G4 SGLang / vLLM). */
export function isMistralSmall4VllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "mistral-small-4" ||
    key === "mistral-small-4-119b" ||
    key === "mistral-small-4-119b-a6.5b" ||
    key === "mistral-small-4-nvfp4" ||
    key === "mistral-small-4-119b-2603" ||
    key === "mistral-small-4-119b-2603-nvfp4"
  );
}

/** Physical Intelligence π0.5 (SGLang diffusion / actions). Not a chat model. */
export function isPi05Model(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return key === "pi05" || key === "pi0.5" || key === "pi-0.5" || key === "lerobot/pi05_base";
}

/** MiniMax M2.7 NVFP4 (G4 multi-GPU TP≥2 / SGLang + vLLM). */
export function isMinimaxM27Model(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "minimax-m2.7" ||
    key === "minimax-m2.7-nvfp4" ||
    key === "minimax-m27" ||
    key === "minimax-m27-nvfp4" ||
    key === "minimaxai-m2.7"
  );
}

/**
 * Inkling 2 Mini GGUF (arch inkling2_loop, Mac llama.cpp on the llama-latest runtime).
 * Matches the preset id or the pinned GGUF file name (spawn passes the model path).
 * Gates the Inkling reasoning shape: the template reads `reasoning_effort`, ignores
 * `enable_thinking`, and thinks inside <|content_thinking|> ... <|end_message|>.
 */
export function isInkling2Model(modelInput: string | null | undefined): boolean {
  const s = String(modelInput || "").toLowerCase().replace(/-sharded$/i, "");
  const base = s.split("/").pop() ?? s;
  return base === "inkling-2-mini" || base.startsWith("inkling-2-mini-");
}

/**
 * Gemma 4 GGUF on Mac llama.cpp (arch gemma4): the catalog ids (`gemma-4-26b-a4b`, `gemma-4-31b`,
 * ...), their preset aliases (`gemma4-26b-a4b`) and the GGUF file names (`gemma-4-26B_q4_0-it.gguf`).
 * Gates f16 KV on Metal from the local serve memory plan (`localPlannedKvType`, runtime.ts): q8_0
 * KV costs Gemma 4 23-32% decode in the Metal flash-attention kernel (decode measurements,
 * 8 Dec 2026). The MTP drafter file (`mtp-gemma-4-...`) does not match.
 */
export function isGemma4Model(modelInput: string | null | undefined): boolean {
  const s = String(modelInput || "").toLowerCase().replace(/-sharded$/i, "");
  const base = s.split("/").pop() ?? s;
  return base.startsWith("gemma-4-") || base.startsWith("gemma4-");
}

/**
 * Qwen3-Omni 30B-A3B Instruct - G4 via vLLM-Omni, Mac via llama.cpp GGUF.
 * Not in isNvidiaVllmOnlyModel (Mac path exists). Not SGLang.
 */
export function isQwen3OmniModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "qwen3-omni-30b-a3b" ||
    key === "qwen3-omni" ||
    key === "qwen3-omni-30b" ||
    key === "qwen3-omni-instruct" ||
    key === "qwen3-omni-30b-a3b-instruct"
  );
}

export function isQwen3CoderNextVllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "qwen3-coder-next" ||
    key === "qwen3-coder-next-fp8" ||
    key === "qwen3.coder-next"
  );
}

export function isQwen3NextThinkingVllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "qwen3-next-80b-a3b-thinking" ||
    key === "qwen3-next-thinking" ||
    key === "qwen3-next-80b-thinking" ||
    key === "qwen3-next-thinking-fp8" ||
    key === "qwen3-next-80b-a3b-thinking-fp8"
  );
}

/** OpenAI gpt-oss-120b MXFP4 (vLLM / G4 only). */
export function isGptOss120bVllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "gpt-oss-120b" ||
    key === "gpt-oss" ||
    key === "openai-gpt-oss-120b" ||
    key === "gptoss-120b"
  );
}

/**
 * gpt-oss Harmony chat on vLLM (openai_gptoss reasoning parser): gpt-oss-120b and the
 * gpt-oss-20b certification recipe. Harmony takes only reasoning_effort. Sending
 * chat_template_kwargs.enable_thinking + thinking_token_budget (the Laguna shape) made
 * gpt-oss-20b return an empty turn (completion_tokens=1, finish=stop) whenever
 * max_tokens >= 100 (cert run 26 Nov, L4, vLLM 0.28.0). Used only for the request body
 * and the reasoning-channel rule; SGLang and max-token paths stay 120b-only.
 */
export function isGptOssHarmonyVllmModel(modelInput: string): boolean {
  if (isGptOss120bVllmModel(modelInput)) return true;
  return modelInput.toLowerCase().replace(/-sharded$/i, "") === "gpt-oss-20b";
}

/**
 * Does this model's answer channel need the Harmony control-sequence split
 * (`harmony-content.ts`)? gpt-oss only, any runtime: vLLM openai_gptoss can leak
 * `<|start|>assistant<|channel|>...` into delta.content (prod 26 Nov, vLLM 0.28.0,
 * 1 of 3 needle runs). A clean stream is passed through unchanged. Other models'
 * content is never scanned for these markers.
 */
export function splitsHarmonyMarkersFromContent(modelInput: string): boolean {
  return isGptOssHarmonyVllmModel(String(modelInput || ""));
}

/**
 * When a turn ends with no answer text but has reasoning, may the reasoning stand in
 * as the answer? gpt-oss only: never on a tool-call turn (the call is the answer) or a
 * length-cut turn (the reasoning is unfinished). vLLM returns gpt-oss reasoning on its
 * own channel, which the agent already streams as reasoning. Other models unchanged.
 */
export function gptOssKeepsReasoningOutOfContent(input: {
  modelId: string;
  finishReason: string | null | undefined;
  toolCallCount: number;
}): boolean {
  if (!isGptOssHarmonyVllmModel(input.modelId)) return false;
  return input.toolCallCount > 0 || input.finishReason === "length";
}

/** DeepSeek-V4-Flash-0731 self-host recipe (exact id; not the `deepseek-v4.1-flash` id). */
export function isDeepseekV4Flash0731SelfhostModel(modelInput: string): boolean {
  return (
    String(modelInput || "").toLowerCase().replace(/-sharded$/i, "") ===
    "deepseek-v4-flash-0731-selfhost"
  );
}

/**
 * Self-host recipes whose renderer reads `reasoning_effort` alone. The generic
 * `chat_template_kwargs.enable_thinking` and `thinking_token_budget` are not sent:
 * GLM-5.3's template never reads enable_thinking (it would claim "off" while the model
 * thinks), and for DeepSeek-V4-Flash-0731 vLLM derives enable_thinking from
 * reasoning_effort itself, so a second, generic value could contradict it.
 */
export function selfhostSendsReasoningEffortOnly(modelInput: string): boolean {
  return isGlm53FlashSelfhostModel(modelInput) || isDeepseekV4Flash0731SelfhostModel(modelInput);
}

/** Nemotron 3 Ultra self-host recipe (exact id; not the hosted `nemotron-3-ultra-550b-a55b` id). */
export function isNemotronUltraSelfhostModel(modelInput: string): boolean {
  return isNemotronUltraSelfhostModelRef(modelInput);
}

/**
 * Same rule as GLM-5.3 self-host: vLLM's nemotron_v3 parser returns thinking on
 * `delta.reasoning`, so on a tool-call or length-cut turn it is not copied into content.
 */
export function nemotronUltraSelfhostKeepsReasoningOutOfContent(input: {
  modelId: string;
  finishReason: string | null | undefined;
  toolCallCount: number;
}): boolean {
  if (!isNemotronUltraSelfhostModel(input.modelId)) return false;
  return input.toolCallCount > 0 || input.finishReason === "length";
}

/** GLM-5.3-Flash NVFP4 self-host recipe (exact id; not the `glm-5.3-flash` id). */
export function isGlm53FlashSelfhostModel(modelInput: string): boolean {
  return String(modelInput || "").toLowerCase().replace(/-sharded$/i, "") === "glm-5.3-flash-selfhost";
}

/**
 * gpt-oss 20B on llama.cpp in local mode (`serve`): the catalog marks it a reasoning model
 * (supportsReasoning) and Harmony always thinks, but the engine was started with
 * `--reasoning off`, so a client that asked for reasoning (reasoning_effort, Anthropic thinking)
 * never got reasoning_content or a thinking block (release-candidate check, 7 Dec 2026). With this gate the
 * engine starts with reasoning on, the client's effort reaches the template as Harmony's
 * `reasoning_effort` (low, medium, high), and the reasoning comes back on its own channel.
 * Matches the preset id or the GGUF file name. Connected mode and every other model unchanged.
 */
export function isGptOssLocalReasoningModel(modelInput: string | null | undefined, env: NodeJS.ProcessEnv = process.env): boolean {
  if (!isLocalMode(env)) return false;
  const s = String(modelInput || "").toLowerCase().replace(/-sharded$/i, "");
  const base = s.split("/").pop() ?? s;
  return base === "gpt-oss-20b" || base.startsWith("gpt-oss-20b-");
}

/**
 * The Harmony effort for a job on that model: the client's level mapped to one the template
 * renders, else medium (gpt-oss's own default). Harmony cannot switch thinking off, so none,
 * off and minimal are the lowest level, low.
 */
export function gptOssTemplateReasoningEffort(jobEffort: string | null | undefined): "low" | "medium" | "high" {
  const e = String(jobEffort || "").trim().toLowerCase();
  if (/^\d+$/.test(e)) {
    const n = Number(e);
    return n < 1024 ? "low" : n < 8192 ? "medium" : "high";
  }
  if (e === "none" || e === "off" || e === "minimal" || e === "low") return "low";
  if (e === "high" || e === "xhigh" || e === "max") return "high";
  return "medium";
}

/**
 * `reasoning_effort` the agent forwards to the inference server for a job.
 *
 * GLM-5.3-Flash self-host: the client's effort, mapped to a level its chat template
 * actually renders (`glm53SelfhostTemplateReasoningEffort`). Before this, the recipe's
 * reasoning_mode "none" made every turn send "none", which the template renders as
 * "Reasoning Effort: Max". Every other model keeps the previous rule: a "none" recipe
 * sends "none", else the job's effort, else "medium" for "required" recipes.
 */
export function agentReasoningEffortForJob(
  modelId: string,
  jobEffort: string | null | undefined,
): string | undefined {
  if (isGlm53FlashSelfhostModel(modelId)) {
    return glm53SelfhostTemplateReasoningEffort(jobEffort);
  }
  if (isDeepseekV4Flash0731SelfhostModel(modelId)) {
    return deepseekV4SelfhostReasoningEffort(jobEffort);
  }
  if (isNemotronUltraSelfhostModel(modelId)) return nemotronUltraSelfhostReasoningEffort(jobEffort);
  if (isGptOssLocalReasoningModel(modelId)) return gptOssTemplateReasoningEffort(jobEffort);
  // Inkling 2: only a level its template renders; an unknown string makes it raise.
  if (isInkling2Model(modelId)) {
    return inkling2TemplateReasoningEffort(jobEffort);
  }
  const caps = capabilitiesForModelRef(modelId);
  if (caps.reasoning_mode === "none") return "none";
  if (jobEffort) return jobEffort;
  return caps.reasoning_mode === "required" ? "medium" : undefined;
}

/**
 * Same rule as gpt-oss, for the GLM-5.3-Flash self-host recipe: on a tool-call turn
 * (the call is the answer) or a length-cut turn (the reasoning is unfinished) the
 * reasoning is not copied into message.content.
 *
 * Upstream reason: vLLM 0.34.0 `--reasoning-parser glm47` (the same class as `glm45` in
 * 0.34.0) already returns GLM's thinking on `delta.reasoning`. A tool-call turn then has
 * empty content, and the generic "answer_promoted_from_reasoning" fallback copied the
 * reasoning into content (B300 run 2026-11-27, defect D1). The reasoning stays on
 * its own channel; nothing is stripped. Escape hatch: MANTHAN_GLM53_PROMOTE_REASONING=1
 * restores the old fallback. The `glm-5.3-flash` id and every other model are unchanged.
 */
export function glm53SelfhostKeepsReasoningOutOfContent(
  input: {
    modelId: string;
    finishReason: string | null | undefined;
    toolCallCount: number;
  },
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  if (!isGlm53FlashSelfhostModel(input.modelId)) return false;
  if (/^(1|true|on|yes)$/i.test(env.MANTHAN_GLM53_PROMOTE_REASONING?.trim() || "")) return false;
  return input.toolCallCount > 0 || input.finishReason === "length";
}

/**
 * Same rule as GLM-5.3 self-host, for DeepSeek-V4-Flash-0731 self-host: on a tool-call
 * turn (the call is the answer) or a length-cut turn (the reasoning is unfinished) the
 * reasoning stays on its own channel and is not copied into message.content.
 *
 * Upstream reason: vLLM 0.34.0 `--reasoning-parser deepseek_v4` returns thinking on
 * `delta.reasoning` and DSML tool calls on `tool_calls`, so a thinking tool-call turn has
 * empty content; the generic "answer_promoted_from_reasoning" fallback would put the
 * reasoning into content. Nothing is stripped. Escape hatch:
 * MANTHAN_DSV4_PROMOTE_REASONING=1 restores the old fallback. The DeepSeek V4.1 Flash id
 * and every other model are unchanged.
 */
export function deepseekV4SelfhostKeepsReasoningOutOfContent(
  input: {
    modelId: string;
    finishReason: string | null | undefined;
    toolCallCount: number;
  },
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  if (!isDeepseekV4Flash0731SelfhostModel(input.modelId)) return false;
  if (/^(1|true|on|yes)$/i.test(env.MANTHAN_DSV4_PROMOTE_REASONING?.trim() || "")) return false;
  return input.toolCallCount > 0 || input.finishReason === "length";
}

/**
 * G4-only vLLM recipes added for certification (exact ids; no Mac preset):
 * Nemotron 3.5 Super VL NVFP4 (1x96GB, pinned vLLM 0.34 in shared/vllm-engine-pins.ts),
 * GLM-5.3-Flash NVFP4 self-host (1x B300 288GB, pinned vLLM 0.34; not a Mac model).
 * gpt-oss-20b and Gemma 4 12B moved to DUAL_G4_VLLM_IDS when they gained a Mac GGUF
 * preset (Mac catalog, 2026-11-27).
 */
const G4_CERT_VLLM_ONLY_IDS = new Set([
  "nemotron-3.5-super-vl",
  "glm-5.3-flash-selfhost",
  // DeepSeek-V4-Flash-0731 FP8/FP4 self-host (1x B300 288GB, pinned vLLM 0.34; not a Mac model).
  "deepseek-v4-flash-0731-selfhost",
  // Nemotron 3 Ultra NVFP4 self-host (2x B300 288GB, pinned vLLM 0.34; not a Mac model).
  "nemotron-3-ultra-selfhost",
  // Gemma 4 31B BF16 and FP8 (GPU-only ids; the Mac `gemma-4-31b` GGUF id is separate).
  "gemma-4-31b-bf16",
  "gemma-4-31b-fp8",
]);
export function isG4CertVllmOnlyModel(modelInput: string): boolean {
  return G4_CERT_VLLM_ONLY_IDS.has(modelInput.toLowerCase().replace(/-sharded$/i, ""));
}

/**
 * Mac models that also have a G4 vLLM recipe (Qwen3.8 27B FP8, Qwen3.6 35B-A3B FP8,
 * Gemma 4 26B-A4B BF16, gpt-oss-20b MXFP4, Gemma 4 12B QAT W4A16, Qwen3-Coder-Next FP8).
 * vLLM is used for them only when MANTHAN_RUNTIME=vllm (the G4 startup writes it; SGLang
 * stays available for Coder-Next via presetSupportsSglang); auto on a Mac is llama.cpp GGUF.
 */
const DUAL_G4_VLLM_IDS = new Set([
  "qwen3.8-27b",
  "qwen3.6-35b-a3b",
  "gemma-4-26b-a4b",
  "gpt-oss-20b",
  "gemma-4-12b",
  "qwen3-coder-next",
  "qwen3-coder-next-fp8",
  "qwen3.coder-next",
]);
export function hasExplicitG4VllmRecipe(modelInput: string): boolean {
  return DUAL_G4_VLLM_IDS.has(modelInput.toLowerCase().replace(/-sharded$/i, ""));
}

/** Qwen3.5-122B-A10B MoE (SGLang / G4 1×96GB - NVFP4). */
export function isQwen35_122bA10bModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "qwen3.5-122b-a10b" ||
    key === "qwen3.5-122b" ||
    key === "qwen35-122b-a10b" ||
    key === "qwen35-122b" ||
    key === "qwen3.5-122b-a10b-nvfp4"
  );
}

/** Poolside Laguna S 2.1 (vLLM / G4 only - not Mac XS GGUF). */
export function isLagunaS2VllmModel(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  return (
    key === "laguna-s-2.1" ||
    key === "laguna-s" ||
    key === "laguna-s-2" ||
    key === "laguna-s.2" ||
    key === "laguna-s-2.1-nvfp4"
  );
}

/** NVIDIA GPU-server presets (no llama.cpp / Mac path). */
export function isNvidiaVllmOnlyModel(modelInput: string): boolean {
  return (
    isPuzzleVllmModel(modelInput) ||
    isMistralSmall4VllmModel(modelInput) ||
    isMinimaxM27Model(modelInput) ||
    isQwen3NextThinkingVllmModel(modelInput) ||
    isGptOss120bVllmModel(modelInput) ||
    isLagunaS2VllmModel(modelInput) ||
    isQwen35_122bA10bModel(modelInput) ||
    isPi05Model(modelInput) ||
    isG4CertVllmOnlyModel(modelInput)
  );
}

export function presetSupportsVllm(modelInput: string): boolean {
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  if (isQwen3OmniModel(key)) return false; // vLLM-Omni, not stock vLLM
  if (/^laguna/.test(key)) return true;
  if (isQwen35_122bA10bModel(key)) return false;
  if (isPi05Model(key)) return false;
  return isNvidiaVllmOnlyModel(key);
}

/** True when this id uses the parallel vLLM-Omni install on NVIDIA. */
export function presetSupportsVllmOmni(modelInput: string): boolean {
  return isQwen3OmniModel(modelInput);
}

/**
 * SGLang recipes (G4 GPU servers). Default set gpt-oss-120b + Laguna S + Qwen3.5-122B +
 * Coder-Next + Mistral Small 4. pi05 is the actions recipe, not chat.
 */
export function presetSupportsSglang(modelInput: string): boolean {
  return (
    isGptOss120bVllmModel(modelInput) ||
    isLagunaS2VllmModel(modelInput) ||
    isQwen35_122bA10bModel(modelInput) ||
    isQwen3CoderNextVllmModel(modelInput) ||
    isMistralSmall4VllmModel(modelInput) ||
    isMinimaxM27Model(modelInput) ||
    isPi05Model(modelInput)
  );
}

function nvidiaRecipeLabel(modelInput: string): string {
  if (isQwen3OmniModel(modelInput)) return "Qwen3-Omni-30B-A3B";
  if (isQwen35_122bA10bModel(modelInput)) return "Qwen3.5-122B-A10B";
  if (isLagunaS2VllmModel(modelInput)) return "Laguna-S-2.1";
  if (isQwen3NextThinkingVllmModel(modelInput)) return "Qwen3-Next-Thinking";
  if (isQwen3CoderNextVllmModel(modelInput)) return "Qwen3-Coder-Next";
  if (isGptOss120bVllmModel(modelInput)) return "gpt-oss-120b";
  if (isPuzzleVllmModel(modelInput)) return "Puzzle";
  if (isMistralSmall4VllmModel(modelInput)) return "Mistral-Small-4";
  if (isMinimaxM27Model(modelInput)) return "MiniMax-M2.7";
  if (isPi05Model(modelInput)) return "pi05";
  if (isG4CertVllmOnlyModel(modelInput) || hasExplicitG4VllmRecipe(modelInput)) {
    return modelInput.toLowerCase();
  }
  return "Laguna";
}

/**
 * Pick llamacpp vs vllm vs sglang from capabilities + override.
 * Does not spawn processes.
 */
export function selectInferenceRuntime(
  modelInput: string,
  caps?: MachineCapabilities,
): RuntimeSelection {
  const c = caps ?? detectMachineCapabilities();
  const override = envRuntimeOverride();

  if (override === "sglang") {
    if (!c.nvidiaVisible || !c.cudaAvailable) {
      throw new Error(
        `MANTHAN_RUNTIME=sglang requires a visible NVIDIA GPU with working nvidia-smi ` +
          `(platform=${c.platform}, nvidiaVisible=${c.nvidiaVisible}, cudaAvailable=${c.cudaAvailable})`,
      );
    }
    if (!presetSupportsSglang(modelInput)) {
      throw new Error(
        `MANTHAN_RUNTIME=sglang but model "${modelInput}" has no SGLang recipe yet ` +
          `(supported: gpt-oss-120b, Laguna S 2.1, qwen3.5-122b-a10b, qwen3-coder-next, ` +
          `mistral-small-4, minimax-m2.7, pi05). Use MANTHAN_RUNTIME=vllm for other G4 models.`,
      );
    }
    return {
      kind: "sglang",
      reason: "MANTHAN_RUNTIME=sglang",
      caps: c,
      override,
    };
  }

  if (override === "vllm-omni") {
    if (!c.nvidiaVisible || !c.cudaAvailable) {
      throw new Error(
        `MANTHAN_RUNTIME=vllm-omni requires a visible NVIDIA GPU with working nvidia-smi ` +
          `(platform=${c.platform}, nvidiaVisible=${c.nvidiaVisible}, cudaAvailable=${c.cudaAvailable})`,
      );
    }
    if (!presetSupportsVllmOmni(modelInput)) {
      throw new Error(
        `MANTHAN_RUNTIME=vllm-omni but model "${modelInput}" is not a Qwen3-Omni recipe ` +
          `(use MODEL=qwen3-omni-30b-a3b).`,
      );
    }
    return {
      kind: "vllm-omni",
      reason: "MANTHAN_RUNTIME=vllm-omni",
      caps: c,
      override,
    };
  }

  if (override === "vllm") {
    if (!c.nvidiaVisible || !c.cudaAvailable) {
      throw new Error(
        `MANTHAN_RUNTIME=vllm requires a visible NVIDIA GPU with working nvidia-smi ` +
          `(platform=${c.platform}, nvidiaVisible=${c.nvidiaVisible}, cudaAvailable=${c.cudaAvailable})`,
      );
    }
    // Omni has no stock vLLM recipe - map forced vllm → vllm-omni for this id only.
    if (presetSupportsVllmOmni(modelInput)) {
      return {
        kind: "vllm-omni",
        reason: "MANTHAN_RUNTIME=vllm → vllm-omni (Qwen3-Omni)",
        caps: c,
        override,
      };
    }
    if (!presetSupportsVllm(modelInput) && !hasExplicitG4VllmRecipe(modelInput)) {
      throw new Error(
        `MANTHAN_RUNTIME=vllm but model "${modelInput}" has no vLLM recipe yet ` +
          `(supported: Laguna XS/S, MODEL=qwen3-next-80b-a3b-thinking, ` +
          `MODEL=qwen3-coder-next, MODEL=gpt-oss-120b, MODEL=puzzle-75b-a9b, ` +
          `MODEL=mistral-small-4, MODEL=minimax-m2.7, or MODEL=qwen3-omni-30b-a3b).`,
      );
    }
    return {
      kind: "vllm",
      reason: "MANTHAN_RUNTIME=vllm",
      caps: c,
      override,
    };
  }

  if (override === "mlx") {
    if (c.platform !== "darwin" || c.arch !== "arm64") {
      throw new Error(
        `MANTHAN_RUNTIME=mlx requires Apple Silicon (platform=${c.platform}, arch=${c.arch}).`,
      );
    }
    return {
      kind: "mlx",
      reason: "MANTHAN_RUNTIME=mlx",
      caps: c,
      override,
    };
  }

  if (override === "llamacpp") {
    if (isNvidiaVllmOnlyModel(modelInput)) {
      throw new Error(
        `MODEL=${modelInput} is NVIDIA GPU-server only (G4 SGLang/vLLM). Do not set MANTHAN_RUNTIME=llamacpp.`,
      );
    }
    return {
      kind: "llamacpp",
      reason: "MANTHAN_RUNTIME=llamacpp",
      caps: c,
      override,
    };
  }

  // auto
  if (isNvidiaVllmOnlyModel(modelInput) && (!c.nvidiaVisible || !c.cudaAvailable)) {
    throw new Error(
      `MODEL=${modelInput} requires NVIDIA + SGLang/vLLM (G4 snapshot). Mac llama.cpp stays Laguna XS.`,
    );
  }

  // Qwen3-Omni: NVIDIA → vLLM-Omni; Mac / Metal → llama.cpp (GGUF).
  if (presetSupportsVllmOmni(modelInput)) {
    if (c.nvidiaVisible && c.cudaAvailable) {
      return {
        kind: "vllm-omni",
        reason: `auto: NVIDIA GPU ×${c.gpus.length} (max VRAM ~${c.vramMaxGb}GB) + Qwen3-Omni → vLLM-Omni`,
        caps: c,
        override,
      };
    }
    if (c.platform === "darwin" || c.metalAvailable) {
      return {
        kind: "llamacpp",
        reason: c.metalAvailable
          ? "auto: Metal + Qwen3-Omni → llama.cpp GGUF"
          : "auto: darwin + Qwen3-Omni → llama.cpp GGUF",
        caps: c,
        override,
      };
    }
    throw new Error(
      `MODEL=qwen3-omni-30b-a3b needs NVIDIA+vLLM-Omni (G4) or Mac llama.cpp. ` +
        `platform=${c.platform}, nvidiaVisible=${c.nvidiaVisible}.`,
    );
  }

  // SGLang when a recipe exists (gpt-oss-120b, Laguna S). Else vLLM / llamacpp.
  if (c.nvidiaVisible && c.cudaAvailable && presetSupportsSglang(modelInput)) {
    const recipe = nvidiaRecipeLabel(modelInput);
    return {
      kind: "sglang",
      reason: `auto: NVIDIA GPU ×${c.gpus.length} (max VRAM ~${c.vramMaxGb}GB) + ${recipe} → SGLang`,
      caps: c,
      override,
    };
  }

  if (c.nvidiaVisible && c.cudaAvailable && presetSupportsVllm(modelInput)) {
    const recipe = nvidiaRecipeLabel(modelInput);
    return {
      kind: "vllm",
      reason: `auto: NVIDIA GPU ×${c.gpus.length} (max VRAM ~${c.vramMaxGb}GB) + ${recipe} → vLLM`,
      caps: c,
      override,
    };
  }

  // Sidecar / non-Laguna on NVIDIA: llama.cpp (same as Mac; bins auto-download).
  if (c.nvidiaVisible && c.cudaAvailable && !presetSupportsVllm(modelInput)) {
    return {
      kind: "llamacpp",
      reason: `auto: NVIDIA + non-vLLM/SGLang model (${modelInput}) → llama.cpp`,
      caps: c,
      override,
    };
  }

  if (c.platform === "darwin" || c.metalAvailable) {
    return {
      kind: "llamacpp",
      reason: c.metalAvailable
        ? "auto: Metal available → llama.cpp"
        : "auto: darwin → llama.cpp",
      caps: c,
      override,
    };
  }

  // Linux CPU / bin override - llama.cpp if bins present or will auto-download.
  if (process.env.LLAMA_SERVER_BIN?.trim() || c.platform === "linux") {
    return {
      kind: "llamacpp",
      reason: process.env.LLAMA_SERVER_BIN?.trim()
        ? "auto: LLAMA_SERVER_BIN set → llama.cpp"
        : "auto: linux → llama.cpp",
      caps: c,
      override,
    };
  }

  throw new Error(
    `No supported inference runtime (platform=${c.platform}, ` +
      `nvidia=${c.nvidiaVisible}, metal=${c.metalAvailable}). ` +
      `Install NVIDIA drivers for vLLM, or set LLAMA_SERVER_BIN / MANTHAN_RUNTIME.`,
  );
}

/** llama.cpp `/slots` - not on vLLM/SGLang OpenAI API servers. */
export function llamaSlotsApiSupported(
  kind: InferenceRuntimeKind | undefined | null,
): boolean {
  return !isGpuServerRuntime(kind);
}

export function logRuntimeSelection(sel: RuntimeSelection): void {
  const gpuSummary =
    sel.caps.gpus.length === 0
      ? "none"
      : sel.caps.gpus
          .map((g) => `${g.name}(${mibToGb(g.memoryTotalMiB)}GB)`)
          .join(", ");
  console.log(
    `[capabilities] platform=${sel.caps.platform}/${sel.caps.arch} ` +
      `ram=${sel.caps.ramTotalGb}GB metal=${sel.caps.metalAvailable} ` +
      `nvidia=${sel.caps.nvidiaVisible} cuda=${sel.caps.cudaAvailable} ` +
      `gpus=[${gpuSummary}]` +
      (sel.caps.gpuPartitioned ? ` partitioned=true` : ``),
  );
  console.log(
    `[capabilities] runtime=${sel.kind} (${sel.reason}); override=${sel.override}`,
  );
}

/** Prefer full-node path (no RPC helper wait) for vLLM / SGLang. */
export function shouldPreferFullRole(sel: RuntimeSelection): boolean {
  return isGpuServerRuntime(sel.kind);
}
