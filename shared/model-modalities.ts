/**
 * Input modalities a model accepts (30 Nov 2026).
 *
 * The one declared source for whether a model reads images or files, on every path:
 * `/v1/chat/completions` and `/v1/messages`, `/v1/models` and the generated OpenCode config.
 *
 * A model reads images, files, audio or video only when it is listed under VISION below with that
 * modality, with evidence that the served recipe accepts it. Every other model is text only: media sent to it is refused
 * before any upstream, worker or vendor call (HTTP 400 `unsupported_content`, nothing charged),
 * never converted to prompt text. Mac llama.cpp spawns load no mmproj, so a model that also runs on
 * a Mac is not listed as vision here.
 */
const TEXT_ONLY: RegExp[] = [
  // DeepSeek V4 / V4.1 (all revisions): text in, text out.
  /^deepseek-/i,
  // GLM 5.x text models. Vision variants carry a "v" after the version (glm-4.5v) and are not listed.
  /^glm-\d+(?:\.\d+)?-(?:flash|air|plus)(?:-|$)/i,
  /^glm-\d+(?:\.\d+)?(?:-selfhost)?$/i,
  // gpt-oss: text only.
  /^gpt-oss-/i,
];

export type InputModality = "text" | "image" | "file" | "audio" | "video";

type VisionEntry = { match: RegExp; input: InputModality[]; note: string };

const VISION: VisionEntry[] = [
  // Worker recipes. vLLM only (shared/fleet-model-catalog.ts), served with its vision encoder.
  { match: /^nemotron-3\.5-super-vl$/i, input: ["text", "image"], note: "NVIDIA Nemotron 3.5 Super VL, vLLM recipe (apps/agent/src/runtimes/vllm.ts)" },
  // Gemma 4 31B GPU ids only (not the Mac `gemma-4-31b` GGUF): Gemma4ForConditionalGeneration with
  // vision_config and audio_config null at google/gemma-4-31B-it@842da379 (card: "Text, Image").
  { match: /^gemma-4-31b-(?:bf16|fp8)$/i, input: ["text", "image"], note: "Gemma 4 31B BF16 / FP8 vLLM recipes (apps/agent/src/runtimes/vllm.ts)" },
  // Not listed: qwen3-omni-30b-a3b. Platform-only, and it also runs on Mac llama.cpp, which loads no
  // audio or vision encoder; the gateway has never delivered audio to it. Audio and video to it are
  // refused until a recipe with an encoder is evidenced.
  // GLM vision variants (glm-4.5v, glm-4.6v): image input.
  { match: /^(?:[a-z0-9-]+\/)?glm-\d+(?:\.\d+)?v(?:-|$)/i, input: ["text", "image"], note: "GLM V vision variants" },
  // Frontier models reached with an organization's own key (OpenAI or OpenRouter ids, optional vendor prefix).
  { match: /^(?:openai\/)?(?:gpt-4o|gpt-4\.1|gpt-5|o3|o4)(?:[-.]|$)/i, input: ["text", "image", "file"], note: "OpenAI vision models (image_url and file parts)" },
  { match: /^(?:anthropic\/)?claude-/i, input: ["text", "image", "file"], note: "Anthropic Claude via OpenRouter" },
  { match: /^(?:google\/)?gemini-/i, input: ["text", "image", "file"], note: "Google Gemini via OpenRouter" },
];

function bareId(modelId: string | null | undefined): string {
  return String(modelId || "").trim();
}

/** The model's input modalities: its VISION entry, else ["text"]. Null only for an empty id. */
export function modelInputModalities(modelId: string | null | undefined): InputModality[] | null {
  const id = bareId(modelId);
  if (!id) return null;
  if (TEXT_ONLY.some((re) => re.test(id))) return ["text"];
  const hit = VISION.find((v) => v.match.test(id));
  return hit ? [...hit.input] : ["text"];
}

/** True when the model reads `kind` input. */
export function modelAcceptsInput(modelId: string | null | undefined, kind: InputModality): boolean {
  return (modelInputModalities(modelId) ?? []).includes(kind);
}

/** True when the model reads neither images nor files (every model not listed as vision). */
export function isTextOnlyModel(modelId: string | null | undefined): boolean {
  const m = modelInputModalities(modelId);
  return m != null && !m.includes("image") && !m.includes("file");
}

/** The customer message for media sent to a model that cannot read it (same text on every path). */
export function unsupportedMediaMessage(
  modelId: string,
  counts: { images: number; files: number; audio?: number; video?: number },
): string | null {
  const audio = counts.audio ?? 0;
  const video = counts.video ?? 0;
  if (counts.images + counts.files + audio + video <= 0) return null;
  const id = bareId(modelId) || "This model";
  const reads = modelInputModalities(id) ?? ["text"];
  const missing: string[] = [];
  if (counts.images > 0 && !reads.includes("image")) missing.push("image");
  if (counts.files > 0 && !reads.includes("file")) missing.push("file");
  if (audio > 0 && !reads.includes("audio")) missing.push("audio");
  if (video > 0 && !reads.includes("video")) missing.push("video");
  if (bareId(modelId) && missing.length === 0) return null;
  // Images and files only, to a text-only model: the established wording, unchanged.
  if (!bareId(modelId) || reads.length === 1) {
    if (audio + video === 0) {
      return `${id} reads text only. Remove the image or file from the conversation and try again. Nothing was sent or charged.`;
    }
    return `${id} reads text only. Remove the ${listOf(missing)} from the conversation and try again. Nothing was sent or charged.`;
  }
  if (missing.length === 1 && missing[0] === "file" && reads.includes("image")) {
    return `${id} reads images but not files. Remove the file from the conversation and try again. Nothing was sent or charged.`;
  }
  if (missing.length === 1 && missing[0] === "image") {
    return `${id} does not read images. Remove the image from the conversation and try again. Nothing was sent or charged.`;
  }
  return `${id} does not read ${listOf(missing)}. Remove the ${listOf(missing)} from the conversation and try again. Nothing was sent or charged.`;
}

function listOf(kinds: string[]): string {
  if (kinds.length <= 1) return kinds[0] ?? "media";
  return `${kinds.slice(0, -1).join(", ")} or ${kinds.at(-1)}`;
}

/**
 * The refusal for media this model cannot read: HTTP 400,
 * `unsupported_content`, `x-should-retry: false`. Null when the request may proceed.
 */
export function unsupportedMediaRefusal(
  modelId: string,
  counts: { images: number; files: number; audio?: number; video?: number },
): { status: 400; body: { error: { message: string; code: "unsupported_content"; type: "invalid_request_error" } } } | null {
  const message = unsupportedMediaMessage(modelId, counts);
  if (!message) return null;
  return { status: 400, body: { error: { message, code: "unsupported_content", type: "invalid_request_error" } } };
}
