/**
 * Explicit per-model capabilities for the Claude gateway.
 *
 * Request handling reads this table. It does not infer thinking, tool parser,
 * or context from substrings of the model id. An id that is not listed fails
 * closed: reasoning off, no preserved think trace.
 *
 * Mellum2 Instruct is listed even though it has no spawn recipe yet, so a
 * request for that id cannot inherit Mellum Thinking's channel.
 */

import { FLEET_MODEL_RECIPES } from "./model-recipes";
import type { ModelAdapterId } from "./tool-calling/types";

export type ReasoningMode = "none" | "optional" | "required";
export type ReasoningTransport = "none" | "deepseek" | "qwen3" | "harmony" | "gemma";
export type ToolParserId = ModelAdapterId | "none";
/** Highest tool_choice this model is allowed to receive. */
export type ToolChoiceSupport = "auto" | "required" | "none";

export type ModelCapabilities = {
  reasoning_mode: ReasoningMode;
  reasoning_transport: ReasoningTransport;
  preserve_reasoning_across_turns: boolean;
  tool_parser: ToolParserId;
  tool_choice_support: ToolChoiceSupport;
  native_context: number;
  tested_context: number;
  tested_output: number;
  /** False when the id is not in this table. */
  configured: boolean;
};

const NONE = (
  tool_parser: ToolParserId,
  native_context: number,
  tested_context: number,
  tested_output: number,
): ModelCapabilities => ({
  reasoning_mode: "none",
  reasoning_transport: "none",
  preserve_reasoning_across_turns: false,
  tool_parser,
  tool_choice_support: "auto",
  native_context,
  tested_context,
  tested_output,
  configured: true,
});

const REQUIRED = (
  transport: ReasoningTransport,
  tool_parser: ToolParserId,
  native_context: number,
  tested_context: number,
  tested_output: number,
): ModelCapabilities => ({
  reasoning_mode: "required",
  reasoning_transport: transport,
  preserve_reasoning_across_turns: true,
  tool_parser,
  tool_choice_support: "auto",
  native_context,
  tested_context,
  tested_output,
  configured: true,
});

const OPTIONAL = (
  transport: ReasoningTransport,
  tool_parser: ToolParserId,
  native_context: number,
  tested_context: number,
  tested_output: number,
): ModelCapabilities => ({
  reasoning_mode: "optional",
  reasoning_transport: transport,
  preserve_reasoning_across_turns: transport !== "none",
  tool_parser,
  tool_choice_support: "auto",
  native_context,
  tested_context,
  tested_output,
  configured: true,
});

/**
 * One entry per fleet recipe id, plus ids that can be requested before a
 * spawn recipe exists. Numbers are the native window and the output cap the
 * gateway may apply. They replace MANTHAN_CLAUDE_CODING_MAX_TOKENS.
 */
export const MODEL_CAPABILITIES: Record<string, ModelCapabilities> = {
  "gpt-oss-120b": OPTIONAL("harmony", "generic", 131_072, 65_536, 16_384),
  // Certification recipes (pending): native from the pinned config.json,
  // tested = the recipe's context cap until certified.
  "gpt-oss-20b": OPTIONAL("harmony", "generic", 131_072, 32_768, 8_192),
  "gemma-4-12b": OPTIONAL("gemma", "gemma4", 262_144, 32_768, 8_192),
  // Gemma 4 31B GPU recipes: max_position_embeddings 262,144 (google/gemma-4-31B-it@842da379
  // config.json); gemma4 tool and reasoning parsers on vLLM. tested = the recipe cap.
  "gemma-4-31b-bf16": OPTIONAL("gemma", "gemma4", 262_144, 131_072, 8_192),
  "gemma-4-31b-fp8": OPTIONAL("gemma", "gemma4", 262_144, 32_768, 8_192),
  "nemotron-3.5-super-vl": NONE("generic", 1_048_576, 32_768, 8_192),
  // Self-host GLM-5.3-Flash NVFP4: thinks by default (glm47 reasoning parser splits it
  // server-side, so the gateway sees reasoning_content, not inline tags).
  "glm-5.3-flash-selfhost": NONE("generic", 1_048_576, 262_144, 16_384),
  // Self-host DeepSeek-V4-Flash-0731: thinking is optional. vLLM 0.34's deepseek_v4
  // tokenizer renders "none" as chat mode and low/high/max as thinking levels; the
  // deepseek_v4 reasoning parser splits <think> server-side into `reasoning`. The agent
  // sends the client's effort mapped by deepseekV4SelfhostReasoningEffort.
  "deepseek-v4-flash-0731-selfhost": OPTIONAL("deepseek", "generic", 1_048_576, 262_144, 16_384),
  // Self-host Nemotron 3 Ultra: thinking is optional (template kwarg enable_thinking); the
  // nemotron_v3 parser splits it server-side. Effort mapping: nemotronUltraSelfhostReasoningEffort.
  "nemotron-3-ultra-selfhost": OPTIONAL("deepseek", "generic", 262_144, 262_144, 16_384),
  "laguna-s-2.1": OPTIONAL("deepseek", "laguna", 262_144, 65_536, 16_384),
  "laguna-xs-2.1": OPTIONAL("deepseek", "laguna", 131_072, 65_536, 16_384),
  "qwen3.5-122b-a10b": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3-coder-next": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3-next-80b-a3b-thinking": REQUIRED(
    "deepseek",
    "qwen",
    262_144,
    65_536,
    16_384,
  ),
  "puzzle-75b-a9b": NONE("generic", 131_072, 65_536, 16_384),
  "mistral-small-4": NONE("devstral", 131_072, 65_536, 16_384),
  "minimax-m2.7": NONE("generic", 204_800, 65_536, 16_384),
  pi05: NONE("none", 8_192, 8_192, 1_024),
  "wan2.2-ti2v-5b": NONE("none", 8_192, 8_192, 1_024),
  "qwen3-omni-30b-a3b": NONE("qwen", 32_768, 32_768, 8_192),
  "qwen3.5-4b": NONE("qwen", 262_144, 131_072, 16_384),
  "qwen3.5-2b": NONE("qwen", 262_144, 32_768, 4_096),
  "qwen3.5-27b": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-27b": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.8-27b": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b": NONE("qwen", 262_144, 65_536, 16_384),
  // native = model max (262144). tested_context = Manthan Mac target (131072),
  // not a reduced native ceiling. Explicit LLAMA_CTX=131072 stays valid.
  "gemma-4-26b-a4b": OPTIONAL("gemma", "gemma4", 262_144, 131_072, 8_192),
  "iquest-coder-v1-14b-thinking": REQUIRED(
    "deepseek",
    "qwen",
    131_072,
    32_768,
    8_192,
  ),
  // Native 393216 from the pinned GGUF metadata (matches model-limits).
  "devstral-small-2": NONE("devstral", 393_216, 32_768, 8_192),
  "north-mini-code-1.0": NONE("cohere", 131_072, 65_536, 8_192),
  "north-mini-code-1.0-iq3": NONE("cohere", 131_072, 65_536, 8_192),
  "north-mini-code-iq3": NONE("cohere", 131_072, 65_536, 8_192),
  "nemotron-cascade-2": OPTIONAL("qwen3", "generic", 262_144, 131_072, 16_384),
  // Inkling 2 Mini (Mac llama.cpp, llama-latest runtime, public build only). Native 1,048,576 from the
  // pinned GGUF (inkling2_loop.context_length). llama.cpp's Inkling parser splits
  // <|content_thinking|> into reasoning_content and parses tool calls server-side.
  // tested = the 32 GB tier plan's context until a Mac run is recorded.
  "inkling-2-mini": OPTIONAL("deepseek", "generic", 1_048_576, 65_536, 16_384),
  "bonsai-2": OPTIONAL("qwen3", "generic", 262_144, 65_536, 16_384),
  "qwen3-coder-30b-a3b": NONE("qwen", 262_144, 32_768, 16_384),
  "qwen3-coder-30b-a3b-iq3": NONE("qwen", 262_144, 65_536, 16_384),
  "deepseek-coder-v2-lite": NONE("generic", 131_072, 131_072, 16_384),
  "glm-4.7-flash": NONE("generic", 202_752, 65_536, 16_384),
  "glm-4.7-flash-iq3": NONE("generic", 202_752, 65_536, 16_384),
  "glm-4.7-iq3": NONE("generic", 202_752, 65_536, 16_384),
  "qwen3-14b": NONE("qwen", 40_960, 32_768, 16_384),
  "ministral-3-14b": NONE("devstral", 262_144, 65_536, 16_384),
  // JetBrains: --reasoning-parser qwen3, --tool-call-parser hermes.
  // The GGUF template is unchanged. llama.cpp calls this think-tag extractor "auto".
  "mellum2-12b-thinking": REQUIRED("qwen3", "hermes", 131_072, 131_072, 16_384),
  "mellum2-12b-instruct": NONE("hermes", 131_072, 131_072, 16_384),
  "qwen2.5-1.5b": NONE("qwen", 32_768, 32_768, 4_096),
  "qwen2.5-0.5b": NONE("qwen", 32_768, 32_768, 4_096),
  "qwen2.5-3b": NONE("qwen", 32_768, 32_768, 4_096),
  "llama-3.2-1b": NONE("llama", 131_072, 32_768, 4_096),
  "llama-3.2-3b": NONE("llama", 131_072, 32_768, 4_096),
  // Mac catalog (shared/mac-catalog.ts). tested_* are Manthan targets, not Mac measurements.
  "qwen1.5b": NONE("qwen", 32_768, 32_768, 4_096),
  "llama3.1-8b": NONE("llama", 131_072, 65_536, 8_192),
  "qwen3.5-9b": NONE("qwen", 262_144, 65_536, 16_384),
  "gemma-4-e4b": OPTIONAL("gemma", "gemma4", 131_072, 32_768, 8_192),
  "gemma-4-31b": OPTIONAL("gemma", "gemma4", 262_144, 131_072, 8_192),
  // Same template family as Mellum 2 (think tags + hermes tool calls).
  "mellum2.1-12b-thinking": REQUIRED("qwen3", "hermes", 131_072, 131_072, 16_384),
  "qwen3.6-35b-a3b-q3": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b-iq3": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b-iq4": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b-q5": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b-q6": NONE("qwen", 262_144, 65_536, 16_384),
  "qwen3.6-35b-a3b-q8": NONE("qwen", 262_144, 65_536, 16_384),
};

const UNCONFIGURED: ModelCapabilities = {
  reasoning_mode: "none",
  reasoning_transport: "none",
  preserve_reasoning_across_turns: false,
  tool_parser: "generic",
  tool_choice_support: "auto",
  native_context: 8_192,
  tested_context: 8_192,
  tested_output: 2_048,
  configured: false,
};

export function fleetRecipeIdsMissingCapabilities(): string[] {
  return FLEET_MODEL_RECIPES.map((r) => r.id).filter(
    (id) => !MODEL_CAPABILITIES[id],
  );
}

function normalizedModelRef(modelRef: string | null | undefined): string {
  return String(modelRef || "")
    .trim()
    .toLowerCase()
    .replace(/^anthropic\.manthan\./, "");
}

/** Longest configured recipe id contained in a fleet id or GGUF path. */
export function recipeIdForModelRef(
  modelRef: string | null | undefined,
): string | null {
  const raw = normalizedModelRef(modelRef);
  if (!raw) return null;
  if (MODEL_CAPABILITIES[raw]) return raw;
  let best = "";
  for (const id of Object.keys(MODEL_CAPABILITIES)) {
    if (raw.includes(id) && id.length > best.length) best = id;
  }
  return best || null;
}

/** Strip discovery prefix and match the longest configured id inside a path. */
export function capabilitiesForModelRef(
  modelRef: string | null | undefined,
): ModelCapabilities {
  const id = recipeIdForModelRef(modelRef);
  return (id && MODEL_CAPABILITIES[id]) || UNCONFIGURED;
}

/**
 * Effort actually sent to the backend.
 *
 * `none` ignores Claude's adaptive thinking and output_config.effort.
 * `required` thinks. Claude effort selects the budget; adaptive alone is medium.
 * `optional` honors an explicit effort level. Adaptive alone does not turn
 * thinking on, and this function does not invent an effort.
 */
export function backendReasoningEffort(
  caps: ModelCapabilities,
  clientEffort: string | undefined,
): string {
  if (caps.reasoning_mode === "none") return "none";
  const effort = String(clientEffort || "")
    .trim()
    .toLowerCase();
  if (caps.reasoning_mode === "required") {
    if (!effort || effort === "none" || effort === "off" || effort === "minimal") {
      return "medium";
    }
    return effort;
  }
  if (!effort || effort === "none" || effort === "off" || effort === "minimal") {
    return "none";
  }
  return effort;
}

/**
 * GLM-5.3-Flash NVFP4 self-host recipe (exact id). Not the `glm-5.3-flash` id.
 * Used by the API and the agent so both gate the same request shape.
 */
export function isGlm53FlashSelfhostModelRef(modelRef: string | null | undefined): boolean {
  return normalizedModelRef(modelRef).replace(/-sharded$/, "") === "glm-5.3-flash-selfhost";
}

/** DeepSeek-V4-Flash-0731 self-host recipe (exact id). Not the `deepseek-v4.1-flash` id. */
export function isDeepseekV4Flash0731SelfhostModelRef(modelRef: string | null | undefined): boolean {
  return (
    normalizedModelRef(modelRef).replace(/-sharded$/, "") === "deepseek-v4-flash-0731-selfhost"
  );
}

/**
 * `reasoning_effort` to send for the DeepSeek-V4-Flash-0731 self-host recipe.
 * `undefined` means send nothing.
 *
 * Upstream reason (vLLM 0.34.0): `tokenizers/deepseek_v4.py` apply_chat_template renders
 * "none" as chat mode (no thinking), "minimal"/"low"/"medium" as thinking level low,
 * "max" as max, and any other string as high. With no effort and no
 * `thinking`/`enable_thinking` kwarg it thinks at "high". `build_chat_params`
 * (chat_completion/protocol.py) merges reasoning_effort and enable_thinking into the
 * chat_template_kwargs that both the renderer and the deepseek_v4 reasoning parser
 * (`parser/deepseek_v4.py` DeepSeekV4Parser) read, so sending reasoning_effort alone
 * keeps the prompt and the parser's initial state consistent.
 *
 * Mapping (the levels the model actually has: off, low, high, max):
 * - none / off: "none" (thinking off, a real chat mode).
 * - minimal / low / medium: "low".
 * - high / xhigh: "high" (vLLM itself maps xhigh to high).
 * - max: "max".
 * - unset, "adaptive" (Claude Code), numbers, unknown words: send nothing. The model's
 *   documented default applies: thinking on at "high".
 * Every other model is unchanged.
 */
export function deepseekV4SelfhostReasoningEffort(
  clientEffort: string | null | undefined,
): "none" | "low" | "high" | "max" | undefined {
  const e = String(clientEffort || "").trim().toLowerCase();
  switch (e) {
    case "none":
    case "off":
      return "none";
    case "minimal":
    case "low":
    case "medium":
      return "low";
    case "high":
    case "xhigh":
      return "high";
    case "max":
      return "max";
    default:
      return undefined;
  }
}

/**
 * Inkling 2 Mini: the `reasoning_effort` its GGUF chat template accepts.
 *
 * The template maps none/minimal/low/medium/high/xhigh/max to a "Thinking effort level"
 * system turn and raises on any other string, and it ignores `enable_thinking`. So the
 * agent sends only a level it renders: off -> "none", the named levels as they are, and
 * nothing for anything else (unset, "adaptive", numeric budgets), which leaves the
 * template default (0.9). Deterministic per client effort, so a session that keeps one
 * effort keeps one prompt prefix. Every other model is unchanged.
 */
export function inkling2TemplateReasoningEffort(
  clientEffort: string | null | undefined,
): "none" | "minimal" | "low" | "medium" | "high" | "max" | undefined {
  const e = String(clientEffort || "").trim().toLowerCase();
  switch (e) {
    case "none":
    case "off":
      return "none";
    case "minimal":
    case "low":
    case "medium":
    case "high":
    case "max":
      return e;
    case "xhigh":
      return "max";
    default:
      return undefined;
  }
}

/** Nemotron 3 Ultra self-host recipe (exact id). Not the hosted `nemotron-3-ultra-550b-a55b` id. */
export function isNemotronUltraSelfhostModelRef(modelRef: string | null | undefined): boolean {
  return normalizedModelRef(modelRef).replace(/-sharded$/, "") === "nemotron-3-ultra-selfhost";
}

/**
 * Effort for the Nemotron 3 Ultra self-host recipe. The pinned chat_template.jinja has three
 * states: thinking off (`enable_thinking` false), efficient thinking (`medium_effort` true) and
 * full thinking (its default). It never reads `reasoning_effort`.
 * - none / off: "none". minimal / low / medium: "medium", the least thinking it offers.
 * - high / xhigh / max: "high". Unset, "adaptive", numbers, unknown words: undefined (its default, full).
 */
export function nemotronUltraSelfhostReasoningEffort(
  clientEffort: string | null | undefined,
): "none" | "medium" | "high" | undefined {
  switch (String(clientEffort || "").trim().toLowerCase()) {
    case "none":
    case "off":
      return "none";
    case "minimal":
    case "low":
    case "medium":
      return "medium";
    case "high":
    case "xhigh":
    case "max":
      return "high";
    default:
      return undefined;
  }
}

/** The chat_template_kwargs that render that effort. Always explicit, so prompt and parser agree. */
export function nemotronUltraSelfhostTemplateKwargs(
  clientEffort: string | null | undefined,
): { enable_thinking: boolean; medium_effort?: true } {
  const effort = nemotronUltraSelfhostReasoningEffort(clientEffort);
  if (effort === "none") return { enable_thinking: false };
  return effort === "medium" ? { enable_thinking: true, medium_effort: true } : { enable_thinking: true };
}

/**
 * The reasoning levels a self-host recipe really renders, for transparency in the
 * catalog and the per-response header. `canDisable` is false when no request field
 * turns thinking off (GLM-5.3-Flash: "none" renders Low). `null` for other models.
 */
export function selfhostReasoningLevels(
  modelRef: string | null | undefined,
): { levels: string[]; canDisable: boolean; defaultLevel: string } | null {
  if (isGlm53FlashSelfhostModelRef(modelRef)) {
    return { levels: ["low", "high", "max"], canDisable: false, defaultLevel: "max" };
  }
  if (isDeepseekV4Flash0731SelfhostModelRef(modelRef)) {
    return { levels: ["none", "low", "high", "max"], canDisable: true, defaultLevel: "high" };
  }
  if (isNemotronUltraSelfhostModelRef(modelRef)) {
    return { levels: ["none", "medium", "high"], canDisable: true, defaultLevel: "high" };
  }
  return null;
}

/**
 * The level a self-host recipe will actually render for a client effort, or null for
 * models without a template-specific mapping. Used for the
 * `x-manthan-reasoning-effort-applied` response header so a client that asked for
 * "none" on GLM learns it got "low", not "off".
 */
export function selfhostAppliedReasoningEffort(
  modelRef: string | null | undefined,
  clientEffort: string | null | undefined,
): string | null {
  if (isGlm53FlashSelfhostModelRef(modelRef)) {
    return glm53SelfhostTemplateReasoningEffort(clientEffort) ?? "max";
  }
  if (isDeepseekV4Flash0731SelfhostModelRef(modelRef)) {
    return deepseekV4SelfhostReasoningEffort(clientEffort) ?? "high";
  }
  if (isNemotronUltraSelfhostModelRef(modelRef)) {
    return nemotronUltraSelfhostReasoningEffort(clientEffort) ?? "high";
  }
  return null;
}

/**
 * `reasoning_effort` to send for the GLM-5.3-Flash self-host recipe, so the chat template
 * renders the level the client asked for. `undefined` means send nothing.
 *
 * Upstream reason: the pinned chat template (RedHatAI/GLM-5.3-Flash-NVFP4 @ 4756632d,
 * chat_template.jinja line 2) is
 *   effective = reasoning_effort if reasoning_effort in ['low', 'high'] else 'max'
 * and then always renders `<|system|>Reasoning Effort: <Level>`. vLLM 0.34.0 (HfRenderer,
 * `build_chat_params`) passes the request's `reasoning_effort` into the template as is. So
 * "none", "medium" and an unset value all render "Reasoning Effort: Max". The template has
 * no switch that turns thinking off: the generation prompt always opens `<think>` and the
 * template never reads `enable_thinking`.
 *
 * Mapping (never a silent escalation of a lower request to Max):
 * - unset, "adaptive" (Claude, no cap): send nothing. The template's own default is Max.
 * - none / off / minimal / low: "low", the lowest level this template has. Thinking cannot
 *   be disabled for this model, so "none" gets the least thinking the template offers.
 * - medium / high: "high" (GLM's middle level; the template has no "medium").
 * - xhigh / max: "max".
 * - anything else (numeric budgets, unknown words): send nothing (template default).
 * Every other model is unchanged.
 */
export function glm53SelfhostTemplateReasoningEffort(
  clientEffort: string | null | undefined,
): "low" | "high" | "max" | undefined {
  const e = String(clientEffort || "").trim().toLowerCase();
  switch (e) {
    case "none":
    case "off":
    case "minimal":
    case "low":
      return "low";
    case "medium":
    case "high":
      return "high";
    case "xhigh":
    case "max":
      return "max";
    default:
      return undefined;
  }
}
