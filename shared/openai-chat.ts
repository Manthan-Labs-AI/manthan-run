/**
 * OpenAI Chat Completions response builders.
 * Always emit choices[0].message|delta - never bare text or XML envelopes.
 * Tool parsing is standards-based via shared/tool-calling (model adapters).
 */
import {
  stripAssistantMessageWrappers,
  type OpenAIToolCall,
  type OpenAIToolCallDelta,
} from "./openai-tools";
import {
  buildToolCallingContext,
  finalizeModelToolOutput,
  type ToolCallObservability,
} from "./tool-calling";

export type ChatCompletionMessage = {
  role: "assistant";
  content: string | null;
  /** Thinking channel (the stream's delta.reasoning_content), never part of content. */
  reasoning_content?: string;
  tool_calls?: OpenAIToolCall[];
};

export type ChatCompletion = {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: ChatCompletionMessage;
    finish_reason: string;
    /** vLLM's name for the matched stop string; Anthropic clients need it. */
    stop_reason?: string;
  }>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
};

export type ChatCompletionUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  prompt_tokens_details?: { cached_tokens?: number };
  completion_tokens_details?: { reasoning_tokens?: number };
};

export type ChatCompletionChunk = {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    delta: {
      role?: "assistant";
      content?: string | null;
      /** DeepSeek / OpenCode thinking channel - not assistant content. */
      reasoning_content?: string;
      tool_calls?: OpenAIToolCallDelta[];
    };
    finish_reason: string | null;
    stop_reason?: string;
  }>;
  /** Present when stream_options.include_usage (OpenCode / AI SDK). */
  usage?: ChatCompletionUsage;
};

export type AssistantFromResultOpts = {
  tools?: unknown;
  modelId?: string | null;
  clientName?: string | null;
  parallelToolCalls?: boolean;
};

/** Normalize job result text into OpenAI message fields. */
export function assistantMessageFromResult(
  raw: string | undefined | null,
  toolCalls?: OpenAIToolCall[] | null,
  opts?: AssistantFromResultOpts,
): ChatCompletionMessage & { observability?: ToolCallObservability; parseError?: string } {
  const ctx = buildToolCallingContext({
    modelId: opts?.modelId,
    tools: opts?.tools,
    parallelToolCalls: opts?.parallelToolCalls,
    clientName: opts?.clientName,
  });
  const finalized = finalizeModelToolOutput({
    rawContent: raw || "",
    nativeToolCalls: toolCalls,
    ctx,
  });

  if (!finalized.ok) {
    return {
      role: "assistant",
      content: finalized.content || null,
      observability: finalized.observability,
      parseError: finalized.message,
    };
  }

  const calls =
    finalized.tool_calls.length > 0 ? finalized.tool_calls : undefined;
  let content = stripAssistantMessageWrappers(finalized.content || "");
  if (calls && calls.length > 0) {
    content = content.trim() ? content : "";
    return {
      role: "assistant",
      content: content.length > 0 ? content : null,
      tool_calls: calls,
      observability: finalized.observability,
    };
  }
  return {
    role: "assistant",
    content: content,
    observability: finalized.observability,
  };
}

export function buildChatCompletion(opts: {
  id: string;
  model: string;
  created?: number;
  result?: string | null;
  toolCalls?: OpenAIToolCall[] | null;
  finishReason?: string | null;
  /** Matched stop string, mirrored on the choice the way vLLM reports it. */
  stopSequence?: string | null;
  tokensIn?: number | null;
  tokensOut?: number | null;
  tools?: unknown;
  clientName?: string | null;
  parallelToolCalls?: boolean;
  /**
   * The job's thinking text (agent job_token reasoning deltas: llama.cpp
   * reasoning_content and vLLM reasoning both arrive there). Returned as
   * message.reasoning_content, the same field the stream path uses.
   */
  reasoning?: string | null;
}): ChatCompletion {
  const message = assistantMessageFromResult(opts.result, opts.toolCalls, {
    tools: opts.tools,
    modelId: opts.model,
    clientName: opts.clientName,
    parallelToolCalls: opts.parallelToolCalls,
  });
  const finish =
    opts.finishReason ||
    (message.tool_calls && message.tool_calls.length > 0
      ? "tool_calls"
      : message.parseError
        ? "stop"
        : "stop");
  const pin = Math.max(0, Number(opts.tokensIn) || 0);
  const pout = Math.max(0, Number(opts.tokensOut) || 0);
  return {
    id: opts.id,
    object: "chat.completion",
    created: opts.created ?? Math.floor(Date.now() / 1000),
    model: opts.model,
    choices: [
      {
        index: 0,
        message: {
          role: message.role,
          content: message.content,
          ...(typeof opts.reasoning === "string" && opts.reasoning.length > 0
            ? { reasoning_content: opts.reasoning }
            : {}),
          ...(message.tool_calls ? { tool_calls: message.tool_calls } : {}),
        },
        finish_reason: finish,
        ...(opts.stopSequence ? { stop_reason: opts.stopSequence } : {}),
      },
    ],
    usage: {
      prompt_tokens: pin,
      completion_tokens: pout,
      total_tokens: pin + pout,
    },
  };
}

export function buildChatCompletionChunk(opts: {
  id: string;
  model: string;
  created: number;
  delta: {
    role?: "assistant";
    content?: string | null;
    reasoning_content?: string;
    tool_calls?: OpenAIToolCallDelta[];
  };
  finishReason?: string | null;
  stopSequence?: string | null;
  usage?: ChatCompletionUsage;
}): ChatCompletionChunk {
  return {
    id: opts.id,
    object: "chat.completion.chunk",
    created: opts.created,
    model: opts.model,
    choices: [
      {
        index: 0,
        delta: opts.delta,
        finish_reason: opts.finishReason ?? null,
        ...(opts.stopSequence ? { stop_reason: opts.stopSequence } : {}),
      },
    ],
    ...(opts.usage ? { usage: opts.usage } : {}),
  };
}

/** OpenAI stream_options.include_usage final chunk (empty choices + usage). */
export function buildStreamUsageChunk(opts: {
  id: string;
  model: string;
  created: number;
  promptTokens: number;
  completionTokens: number;
  cachedTokens?: number;
  timings?: {
    prompt_n?: number | null;
    cache_n?: number | null;
    prompt_ms?: number | null;
    predicted_n?: number | null;
    ttft_ms?: number | null;
  };
}): {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: [];
  timings?: {
    prompt_n?: number | null;
    cache_n?: number | null;
    prompt_ms?: number | null;
    predicted_n?: number | null;
    ttft_ms?: number | null;
  };
  usage: ChatCompletionUsage;
} {
  const pin = Math.max(0, Math.floor(opts.promptTokens));
  const pout = Math.max(0, Math.floor(opts.completionTokens));
  const cached =
    opts.cachedTokens != null && Number.isFinite(opts.cachedTokens)
      ? Math.max(0, Math.floor(opts.cachedTokens))
      : undefined;
  return {
    id: opts.id,
    object: "chat.completion.chunk",
    created: opts.created,
    model: opts.model,
    choices: [],
    ...(opts.timings ? { timings: opts.timings } : {}),
    usage: {
      prompt_tokens: pin,
      completion_tokens: pout,
      total_tokens: pin + pout,
      ...(cached != null
        ? { prompt_tokens_details: { cached_tokens: cached } }
        : {}),
    },
  };
}

/** True when client asked for usage on the stream (OpenCode sets this). */
export function wantsStreamUsage(streamOptions: unknown): boolean {
  if (streamOptions == null) return true; // default on - OpenCode / context bar need it
  if (typeof streamOptions !== "object") return true;
  const inc = (streamOptions as { include_usage?: unknown }).include_usage;
  if (inc === false || inc === "false" || inc === 0) return false;
  return true;
}

/**
 * OpenCode only promotes reasoning into the Thinking *topic* when the text is a
 * markdown heading (`**title**` or `## title`). Plain lines stay as generic
 * "Thinking" while the reasoning body is hidden (default `thinking_mode: hide`).
 */
export function formatOpenCodeProgressReasoning(message: string): string {
  const line = message
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^\*+\s*|\s*\*+$/g, "")
    .replace(/^#{1,6}\s+/, "")
    .trim();
  if (!line) return "";
  return `**${line}**\n\n`;
}

/**
 * Progress as a Zod-safe OpenAI chunk for OpenCode.
 * Uses `reasoning_content` (thinking UI) - never `content` (history/KV).
 */
export function buildProgressReasoningChunk(opts: {
  id: string;
  model: string;
  created: number;
  message: string;
}): ChatCompletionChunk {
  const line = formatOpenCodeProgressReasoning(opts.message);
  return buildChatCompletionChunk({
    id: opts.id,
    model: opts.model,
    created: opts.created,
    delta: { reasoning_content: line },
  });
}

export function formatSseData(payload: unknown): string {
  return `data: ${JSON.stringify(payload)}\n\n`;
}

/** Named SSE event (e.g. `event: progress`) - not an OpenAI chat chunk. */
export function formatSseEvent(event: string, payload: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;
}

/**
 * SSE comment line - ignored by OpenAI / OpenCode / Cline chunk parsers.
 * Use for Manthan progress so Zod never sees `manthan.progress` as a chunk.
 */
export function formatSseComment(label: string, payload: unknown): string {
  // Single-line comment; strip newlines from JSON for safety.
  const body = JSON.stringify(payload).replace(/[\r\n]/g, " ");
  return `: ${label} ${body}\n\n`;
}

export const SSE_DONE = "data: [DONE]\n\n";

/**
 * Turn a final assistant message into stream deltas (role already sent).
 * Used when the agent buffered tokens and only the completed job has content.
 */
export function messageToStreamDeltas(message: ChatCompletionMessage): Array<{
  content?: string | null;
  tool_calls?: OpenAIToolCallDelta[];
}> {
  const out: Array<{
    content?: string | null;
    tool_calls?: OpenAIToolCallDelta[];
  }> = [];
  if (message.content != null && message.content !== "") {
    out.push({ content: message.content });
  }
  if (message.tool_calls && message.tool_calls.length > 0) {
    out.push({
      tool_calls: message.tool_calls.map((tc, index) => ({
        index,
        id: tc.id,
        type: "function" as const,
        function: {
          name: tc.function.name,
          arguments: tc.function.arguments,
        },
      })),
    });
  }
  return out;
}
