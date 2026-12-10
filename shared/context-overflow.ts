/**
 * Confirmed context-window overflow from a Manthan worker.
 *
 * The agent reports a failed job as one error string (`job_failed.error`).
 * Engine HTTP errors reach it as `llama-server <status>: <body>` for every
 * runtime (llama.cpp, MLX, vLLM, SGLang share that fetch path), and the agent
 * passes them through its own friendlyError first. So the API sees one of:
 *
 * - the agent's context copy ("This chat is too long for the model context..."),
 *   which the agent emits only for llama.cpp / MLX overflow text and for its
 *   own compaction failure ("prompt still exceeds context after compact");
 * - the raw engine message (vLLM and SGLang are not rewritten by the agent);
 * - an older agent's raw llama.cpp payload, which pool.failJob rewrites to the
 *   API's own context copy ("needed more memory than the model has").
 *
 * Only those texts map to 400 `context_length_exceeded`. Anything else
 * (OOM, batch-size limits, crashes, loading, timeouts) stays 500 `job_failed`.
 */

/** Each pattern is one runtime's real overflow text. Kept narrow on purpose. */
const CONTEXT_OVERFLOW_PATTERNS: RegExp[] = [
  // Agent friendlyError copy for llama.cpp / MLX overflow (apps/agent/src/friendly-error.ts).
  /too long for the model context/i,
  // API friendlyError copy for the same llama.cpp / MLX texts from an older agent
  // (pool.failJob stores friendlyError(raw), apps/api/src/friendly-error.ts).
  /needed more memory than the model has/i,
  // Agent compaction gave up (apps/agent/src/index.ts fitMessagesForContext).
  /prompt still exceeds context after compact/i,
  /cannot safely compact/i,
  // llama.cpp server: type exceed_context_size_error,
  // "the request exceeds the available context size, try increasing it".
  // MLX server (manthan_mlx_contract.context_overflow_body): "exceed_context_size: n_prompt_tokens=..".
  /exceed_context_size/i,
  /exceeds the available context size/i,
  /context size has been exceeded/i,
  // vLLM (serving_engine._validate_input and V1 processor):
  // "This model's maximum context length is 32768 tokens. However, you requested ..."
  // "This model's maximum context length is 32768 tokens. However, your request has N input tokens."
  // "'max_tokens' ... is too large: N. This model's maximum context length is ..."
  /maximum context length is \d+/i,
  // vLLM 0.28 (renderer input check), seen in prod on gpt-oss-20b:
  // "Input length (28202) exceeds model's maximum context length (16384)."
  /input length \(\d+\) exceeds (?:the )?model'?s maximum context length/i,
  // "The decoder prompt (length 40000) is longer than the maximum model length of 32768."
  // "Prompt length of 40000 is longer than the maximum model length of 32768."
  /(?:prompt \(length \d+\)|prompt length of \d+) is longer than the maximum model length/i,
  // SGLang (tokenizer_manager._validate_one_request / serving_chat):
  // "Input length (40000 tokens) exceeds the maximum allowed length (32768 tokens)."
  // "Requested token count exceeds the model's maximum context length of 32768 tokens."
  // "The input (40000 tokens) is longer than the model's context length (32768 tokens)."
  /input length \(\d+ tokens?\) exceeds the maximum allowed length/i,
  /exceeds the model'?s maximum context length/i,
  /is longer than the model'?s context length/i,
  // OpenAI-shaped code passed through by an OpenAI-compatible engine.
  /\bcontext_length_exceeded\b/i,
];

export function isConfirmedContextOverflow(error: unknown): boolean {
  if (typeof error !== "string") return false;
  const text = error.trim();
  if (!text) return false;
  // A loading marker is never an overflow, whatever else the text carries.
  if (/^model_loading:/i.test(text)) return false;
  return CONTEXT_OVERFLOW_PATTERNS.some((re) => re.test(text));
}

function firstNumber(text: string, patterns: RegExp[]): number | null {
  for (const re of patterns) {
    const m = text.match(re);
    if (m && m[1]) {
      const n = Number(m[1]);
      if (Number.isFinite(n) && n > 0) return Math.floor(n);
    }
  }
  return null;
}

/** OpenAI-style message; numbers only when the worker text carried them. */
export function contextLengthExceededMessage(error: string): string {
  const text = error || "";
  const limit = firstNumber(text, [
    /maximum context length is (\d+)/i,
    /maximum context length of (\d+)/i,
    /maximum context length \((\d+)/i,
    /maximum model length of (\d+)/i,
    /maximum allowed length \((\d+)/i,
    /model'?s context length \((\d+)/i,
    /\bn_ctx["\s:=]+(\d+)/i,
    /available context size \((\d+)/i,
  ]);
  const prompt = firstNumber(text, [
    /n_prompt_tokens["\s:=]+(\d+)/i,
    /your request has (\d+) input tokens/i,
    /prompt \(length (\d+)\)/i,
    /prompt length of (\d+)/i,
    /input length \((\d+)/i,
    /the input \((\d+)/i,
    /prompt_tokens\D{0,3}(\d+)/i,
  ]);
  const head =
    limit != null
      ? `This model's maximum context length is ${limit} tokens.`
      : "The request exceeds this model's context window.";
  const mid = prompt != null ? ` Your request has ${prompt} input tokens.` : "";
  return `${head}${mid} Reduce the length of the messages or the requested output, or start a new conversation.`;
}

/** OpenAI error body for a confirmed overflow (HTTP 400 or an in-band SSE error). */
export function contextLengthExceededBody(error: string): {
  error: { message: string; type: string; code: string; param: string };
} {
  return {
    error: {
      message: contextLengthExceededMessage(error),
      type: "invalid_request_error",
      code: "context_length_exceeded",
      param: "messages",
    },
  };
}

/**
 * Anthropic wording for a confirmed overflow on /v1/messages. Claude Code recognises
 * "prompt is too long" (the Messages API text) and compacts on its own; the OpenAI wording
 * leaves the user to run /compact by hand. Numbers only when the OpenAI message carried them.
 */
export function anthropicPromptTooLongMessage(openAiMessage: string): string {
  const limit = /maximum context length is (\d+)/i.exec(openAiMessage || "")?.[1];
  const prompt = /your request has (\d+) input tokens/i.exec(openAiMessage || "")?.[1];
  if (limit && prompt) return `prompt is too long: ${prompt} tokens > ${limit} maximum`;
  return "prompt is too long for this model's context window";
}
