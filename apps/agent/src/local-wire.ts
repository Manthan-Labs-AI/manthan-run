/**
 * Wire mapping for the local API server. Pure: no sockets, no engine, no module state.
 *
 * Request side: an OpenAI chat body, or an Anthropic Messages body, becomes the `AgentJob` the
 * agent's job handler already runs. The agent does not normalize messages ("trust API
 * append-only rendering"), so this hands over what the gateway hands over: canonical messages
 * (shared/canonical-chat-messages), the generic chat normalization (./openai-messages),
 * canonical tools (shared/base-prefix), and the session id (shared/session-id).
 *
 * Response side: the agent's `JobEvent`s become OpenAI chat chunks or a completion, built with
 * the shared openai-chat builders. The Anthropic surface feeds those same chunk lines to the
 * shared translator (shared/anthropic-messages), so there is one translator on every path.
 *
 * Not here, because it lives in the connected service's gateway: server-side session freeze and compaction,
 * model routing, plan-mode tool_choice handling, per-recipe reasoning defaults, and the outbound
 * tool policy (the translator runs with whatever policy is installed; locally, the no-op).
 */
import {
  isTerminalJobEvent,
  type AgentJob,
  type ChatTurn,
  type JobEvent,
  type JobResultEvent,
} from "../../../shared/agent-job";
import {
  OpenAiToAnthropicSse,
  anthropicErrorFromOpenAi,
  anthropicReasoningEffort,
  anthropicRequestToOpenAi,
  countAnthropicInputTokens,
  openAiChatToAnthropicMessage,
  pushOpenAiSseBytes,
  sanitizeAnthropicMessagesRequest,
  type AnthropicMessagesRequest,
} from "../../../shared/anthropic-messages";
import { canonicalizeTools } from "../../../shared/base-prefix";
import { isGptOssLocalReasoningModel } from "./capabilities";
import { canonicalChatMessages } from "../../../shared/canonical-chat-messages";
import { isClaudeCodeClient, isKiloClient, isOpenCodeClient, resolveClientName } from "../../../shared/client-identity";
import { contextLengthExceededBody, isConfirmedContextOverflow } from "../../../shared/context-overflow";
import { mediaRoleRefusal } from "../../../shared/media-content";
import {
  SSE_DONE,
  assistantMessageFromResult,
  buildChatCompletion,
  buildChatCompletionChunk,
  buildStreamUsageChunk,
  messageToStreamDeltas,
  wantsStreamUsage,
  type ChatCompletion,
  type ChatCompletionUsage,
} from "../../../shared/openai-chat";
import { createHash } from "node:crypto";
import type { ChatMessage } from "../../../shared/chat-message";
import { conversationSeed, isClaudeSidecarRequest, resolveSessionId, type ResolvedSessionId } from "../../../shared/session-id";
import { accumulateToolCallDeltas, reconcileToolCallDeltas } from "../../../shared/tool-calling/deltas";
import type { OpenAIToolCall, OpenAIToolCallDelta } from "../../../shared/tool-calling/types";
import { isClaudeAuxSession } from "./llama-slot";
import { normalizeChatForInference } from "./openai-messages";

// ---------------------------------------------------------------------------------------------
// Request side
// ---------------------------------------------------------------------------------------------

export type LocalWireRefusal = { status: number; body: Record<string, unknown> };

/** A parsed request: the job for the agent plus what the response side needs. */
export type LocalWireRequest = {
  job: AgentJob;
  /** The client asked for SSE. */
  stream: boolean;
  /** `stream_options.include_usage` (on unless the client switched it off). */
  includeUsage: boolean;
  /** The model id the client sent, if any. The local server always answers with the loaded id. */
  requestedModel: string | null;
  clientName: string | null;
  claudeCode: boolean;
  sessionId: string;
  /** Canonical tools, as sent to the agent (undefined when the request has none). */
  tools: unknown;
  parallelToolCalls: boolean | undefined;
};

/** An Anthropic request also carries what the translator needs on the way back. */
export type LocalAnthropicWireRequest = LocalWireRequest & {
  anthropic: {
    /** The sanitized Anthropic body. */
    body: AnthropicMessagesRequest;
    /** Lowercased names of the tools the request offered, or null when it offered none. */
    allowedToolNames: Set<string> | null;
    /** `max_tokens` as requested, so a reply that spent all of it reads as cut off. */
    maxOutputTokens: number | null;
  };
};

export type LocalWireParse<T> = { ok: true; request: T } | { ok: false; refusal: LocalWireRefusal };

export type LocalRequestInput = {
  /** The parsed JSON body. */
  body: unknown;
  /** Request headers, lowercase names. */
  headers: Record<string, unknown>;
  /** The id this job runs under; also the response id. */
  jobId: string;
  /** The model the engine has loaded. */
  loadedModelId: string;
  /**
   * The headers the session key is resolved from (default: `headers`). The Anthropic route passes
   * the client's own headers: the Claude Code tag it adds for an untagged caller chooses the chat
   * path's client rules, and must not turn a plain client's first turn into a Claude helper.
   */
  sessionHeaders?: Record<string, unknown>;
};

function openAiInvalid(message: string, code: string, param?: string): LocalWireRefusal {
  return {
    status: 400,
    body: { error: { message, type: "invalid_request_error", code, ...(param ? { param } : {}) } },
  };
}

function optionalNumber(v: unknown): number | undefined {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string" && v.trim() && Number.isFinite(Number(v))) return Number(v);
  return undefined;
}

function parseStop(v: unknown): string | string[] | undefined {
  if (typeof v === "string") return v;
  if (Array.isArray(v) && v.every((x) => typeof x === "string")) return v as string[];
  return undefined;
}

/** The effort a client named: body field (snake or camel), `reasoning.effort`, metadata, or header. */
function requestedReasoningEffort(
  body: Record<string, unknown>,
  headers: Record<string, unknown>,
): string | undefined {
  const headerRaw = headers["x-manthan-reasoning-effort"] ?? headers["x-reasoning-effort"];
  const nested =
    body.reasoning && typeof body.reasoning === "object"
      ? (body.reasoning as Record<string, unknown>).effort
      : undefined;
  const meta =
    body.metadata && typeof body.metadata === "object" ? (body.metadata as Record<string, unknown>) : undefined;
  for (const c of [
    body.reasoning_effort,
    body.reasoningEffort,
    nested,
    meta?.reasoning_effort,
    meta?.reasoningEffort,
    headerRaw,
  ]) {
    if (typeof c === "string" && c.trim()) return c.trim().toLowerCase();
  }
  return undefined;
}

function parallelToolCallsOf(v: unknown): boolean | undefined {
  if (v === false || v === "false") return false;
  return v == null ? undefined : true;
}

/**
 * The session a local job is keyed on (system pin, slot affinity).
 *
 * Coding clients send helper prompts under the agent loop's own session header: OpenCode sends its
 * title request with the same `x-opencode-session-id` as the loop, and before the loop's first
 * turn. Keyed on that header alone, the helper became the session's first turn, the agent pinned
 * the helper's system prompt as the session's stable system, and every loop turn after it reached
 * the engine under the title-writer's system prompt with the real one moved onto the latest tool
 * result (relocateChangedSystemTail). The model then never settled and the client never exited.
 *
 * A helper is recognised by shape, the same rule the slot scheduler uses (llama-slot.ts
 * `isClaudeAuxJobShape`): no tools and no assistant or tool turn. It gets its own `/aux<hash>` key,
 * as Claude Code helpers already do in shared/session-id.ts. The loop's key is unchanged.
 *
 * Only for a coding client that sends helpers (`helperClient`: Claude Code, OpenCode, Kilo Code).
 * Any other client's first turn has the same shape and is the conversation itself: split off, it
 * ran on a helper slot under another key, and turn two re-read the whole prompt (a release-candidate run, Qwen3.6
 * 35B-A3B, OpenAI client with `x-session-id`: cached_tokens 0 on turn 2).
 */
export function localSessionId(resolved: ResolvedSessionId, messages: ChatMessage[], tools: unknown, helperClient: boolean): string {
  const sid = resolved.sessionId;
  if (resolved.source !== "header" || isClaudeAuxSession(sid) || !helperClient) return sid;
  if (!isClaudeSidecarRequest(messages, tools)) return sid;
  const system = messages.find((m) => m.role === "system")?.content || "";
  const hash = createHash("sha256").update(`${system}\n${conversationSeed(messages)}`).digest("hex").slice(0, 10);
  return `${sid.slice(0, 128 - 14)}/aux${hash}`;
}

/** A coding client that sends helper prompts (titles, classifiers) under its loop's session header. */
export function localHelperClient(headers: Record<string, unknown>): boolean {
  const { clientName } = resolveClientName(headers);
  return isClaudeCodeClient(clientName, headers) || isOpenCodeClient(clientName, headers) || isKiloClient(clientName, headers);
}

/**
 * An OpenAI `POST /v1/chat/completions` body as an agent job.
 * Refusals are OpenAI-shaped (`{error:{message,type,code}}`).
 */
export function openAiRequestToAgentJob(input: LocalRequestInput): LocalWireParse<LocalWireRequest> {
  const body = (input.body && typeof input.body === "object" && !Array.isArray(input.body)
    ? input.body
    : {}) as Record<string, unknown>;
  const headers = input.headers;

  const roleRefusal = mediaRoleRefusal(body.messages);
  if (roleRefusal) return { ok: false, refusal: { status: roleRefusal.status, body: roleRefusal.body } };

  const messages = canonicalChatMessages(body.messages);
  if (!messages) return { ok: false, refusal: openAiInvalid("messages required", "messages_required", "messages") };

  const { clientName } = resolveClientName(headers);
  const claudeCode = isClaudeCodeClient(clientName, headers);

  const hasTools = Array.isArray(body.tools) && body.tools.length > 0;
  // An empty tools:[] is omitted: some clients send it and some engines refuse it.
  const tools = hasTools ? canonicalizeTools(body.tools) : undefined;
  const mode = body.manthan_mode === "chat" || body.manthan_mode === "agent" ? body.manthan_mode : "auto";
  const normalized: ChatTurn[] = normalizeChatForInference(messages, { tools, mode });

  const sessionHeaders = input.sessionHeaders ?? headers;
  const resolvedSession = resolveSessionId({
    headers: sessionHeaders,
    body,
    messages,
    tools: body.tools,
    modelId: input.loadedModelId,
  });
  const sessionId = localSessionId(resolvedSession, messages, body.tools, localHelperClient(sessionHeaders));

  const parallelToolCalls = parallelToolCallsOf(body.parallel_tool_calls);
  const responseFormat =
    body.response_format && typeof body.response_format === "object" ? body.response_format : undefined;

  const job: AgentJob = {
    id: input.jobId,
    messages: normalized,
    tools,
    tool_choice: tools !== undefined ? body.tool_choice : undefined,
    parallel_tool_calls: tools !== undefined ? parallelToolCalls : undefined,
    temperature: optionalNumber(body.temperature),
    max_tokens: optionalNumber(body.max_tokens) ?? optionalNumber(body.max_completion_tokens),
    // Claude Code's effort is not a per-request dial on this path (the gateway does the same).
    reasoning_effort: claudeCode ? undefined : requestedReasoningEffort(body, headers),
    skip_tool_avoidance: claudeCode ? true : undefined,
    stop: parseStop(body.stop),
    response_format: responseFormat,
    session_id: sessionId,
    session_source: resolvedSession.source,
    assigned_at: Date.now(),
  };

  return {
    ok: true,
    request: {
      job,
      stream: body.stream === true,
      includeUsage: wantsStreamUsage(body.stream_options),
      requestedModel: typeof body.model === "string" && body.model.trim() ? body.model.trim() : null,
      clientName,
      claudeCode,
      sessionId,
      tools,
      parallelToolCalls,
    },
  };
}

function anthropicInvalid(message: string): LocalWireRefusal {
  return { status: 400, body: { type: "error", error: { type: "invalid_request_error", message } } };
}

/** Headers for the chat path behind `/v1/messages`: an untagged caller is Claude Code, as on the gateway. */
function anthropicChatHeaders(headers: Record<string, unknown>): Record<string, unknown> {
  const tagged = headers["x-manthan-client"];
  if (typeof tagged === "string" && tagged.trim()) return headers;
  return { ...headers, "x-manthan-client": "claude-code" };
}

/**
 * An Anthropic `POST /v1/messages` body as an agent job: sanitize, translate to OpenAI chat with
 * the shared translator, then the same path as an OpenAI request.
 * Refusals are Anthropic-shaped (`{type:"error",error:{type,message}}`).
 */
export function anthropicRequestToAgentJob(input: LocalRequestInput): LocalWireParse<LocalAnthropicWireRequest> {
  const raw = (input.body && typeof input.body === "object" && !Array.isArray(input.body)
    ? input.body
    : {}) as Record<string, unknown>;
  const { body } = sanitizeAnthropicMessagesRequest(raw);
  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    return { ok: false, refusal: anthropicInvalid("messages: at least one message is required") };
  }
  const openAi = anthropicRequestToOpenAi(body, { outputConfig: raw.output_config });
  const parsed = openAiRequestToAgentJob({
    ...input,
    headers: anthropicChatHeaders(input.headers),
    sessionHeaders: input.sessionHeaders ?? input.headers,
    body: openAi,
  });
  if (!parsed.ok) {
    const mapped = anthropicErrorFromOpenAi(parsed.refusal.status, parsed.refusal.body);
    return { ok: false, refusal: { status: mapped.status, body: mapped.body } };
  }
  const names = (body.tools || [])
    .map((t) => String(t.name || "").trim().toLowerCase())
    .filter(Boolean);
  const maxTokens = optionalNumber(body.max_tokens);
  // gpt-oss 20B (local mode): the client's thinking request (output_config.effort, else
  // `thinking`) reaches the engine as the effort; other models keep the Claude Code rule.
  const thinkingEffort = isGptOssLocalReasoningModel(input.loadedModelId)
    ? anthropicReasoningEffort(body.thinking, raw.output_config)
    : undefined;
  if (thinkingEffort) parsed.request.job.reasoning_effort = thinkingEffort;
  return {
    ok: true,
    request: {
      ...parsed.request,
      stream: body.stream === true,
      requestedModel: typeof body.model === "string" && body.model.trim() ? body.model.trim() : null,
      anthropic: {
        body,
        allowedToolNames: names.length ? new Set(names) : null,
        maxOutputTokens: maxTokens != null && maxTokens > 0 ? maxTokens : null,
      },
    },
  };
}

/** `POST /v1/messages/count_tokens`: the same estimate the connected service's route returns. */
export function anthropicCountTokensResponse(rawBody: unknown): { type: "message_count_tokens"; input_tokens: number } {
  const { body } = sanitizeAnthropicMessagesRequest(rawBody);
  return { type: "message_count_tokens", input_tokens: countAnthropicInputTokens(body) };
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

const CANCELLED = /Generation stopped|cancelled|canceled|aborted/i;
/** The agent's slot capacity refusal (slot-kv-guard.ts `slotCapacityError`, and the leader form). */
const CAPACITY = /^(?:leader )?at capacity \(\d+ parallel slots?\)/i;

/** What a client sees when the engine had no slot for an admitted request. */
export const LOCAL_BUSY_MESSAGE = "The local model is busy with other requests. Retry shortly.";
/** `retry-after` seconds for a capacity refusal. */
export const LOCAL_BUSY_RETRY_AFTER_SECONDS = 5;

/** True when a `job_failed` error is the engine-side capacity refusal (an overload, not a failure). */
export function isLocalCapacityFailure(error: string): boolean {
  return CAPACITY.test((error || "").trim());
}

export type LocalWireError = {
  status: number;
  body: { error: { message: string; type: string; code: string; param?: string } };
  /** The job was stopped (client gone or cancel), not failed. */
  cancelled: boolean;
};

/** A `job_failed` error string as an OpenAI error response. */
export function jobFailureToOpenAiError(error: string): LocalWireError {
  const text = (error || "").trim() || "inference failed";
  if (/^model_loading:/i.test(text)) {
    return {
      status: 503,
      body: { error: { message: text, type: "server_error", code: "model_loading" } },
      cancelled: false,
    };
  }
  if (isConfirmedContextOverflow(text)) {
    return { status: 400, body: contextLengthExceededBody(text), cancelled: false };
  }
  if (isLocalCapacityFailure(text)) {
    return {
      status: 429,
      body: { error: { message: LOCAL_BUSY_MESSAGE, type: "rate_limit_error", code: "local_capacity" } },
      cancelled: false,
    };
  }
  if (CANCELLED.test(text)) {
    return { status: 499, body: { error: { message: text, type: "server_error", code: "cancelled" } }, cancelled: true };
  }
  return { status: 500, body: { error: { message: text, type: "server_error", code: "inference_failed" } }, cancelled: false };
}

/** A `job_failed` error string as an Anthropic error response (shared error mapper). */
export function jobFailureToAnthropicError(error: string): {
  status: number;
  body: Record<string, unknown>;
  cancelled: boolean;
} {
  const openAi = jobFailureToOpenAiError(error);
  // Anthropic's own status for "busy, retry": 529 overloaded_error.
  const mapped = anthropicErrorFromOpenAi(
    openAi.body.error.code === "local_capacity" ? 529 : openAi.status,
    openAi.body,
  );
  return { status: mapped.status, body: mapped.body, cancelled: openAi.cancelled };
}

/** A queue refusal (HTTP 429) in each surface's error shape. */
export function queueFullOpenAiError(message: string): LocalWireRefusal {
  return { status: 429, body: { error: { message, type: "rate_limit_error", code: "local_queue_full" } } };
}

export function queueFullAnthropicError(message: string): LocalWireRefusal {
  const mapped = anthropicErrorFromOpenAi(429, queueFullOpenAiError(message).body);
  return { status: mapped.status, body: mapped.body };
}

// ---------------------------------------------------------------------------------------------
// Response side: OpenAI
// ---------------------------------------------------------------------------------------------

export type LocalWireContext = {
  /** Response id (the job id). */
  id: string;
  /** The model id echoed in every response: the catalog id the user selected (`publicModelId`). */
  model: string;
  /** The id the engine runs under (a preset id), for model-specific parsing; default `model`. */
  engineModel?: string;
  /** Unix seconds. */
  created: number;
  includeUsage?: boolean;
  /** Canonical tools of the request, for final tool-call validation. */
  tools?: unknown;
  clientName?: string | null;
  parallelToolCalls?: boolean;
};

export function wireContextFor(
  req: LocalWireRequest,
  model: string,
  created = Math.floor(Date.now() / 1000),
  engineModel?: string,
): LocalWireContext {
  return {
    id: req.job.id,
    model,
    ...(engineModel && engineModel !== model ? { engineModel } : {}),
    created,
    includeUsage: req.includeUsage,
    tools: req.tools,
    clientName: req.clientName,
    parallelToolCalls: req.parallelToolCalls,
  };
}

function resultTokens(r: JobResultEvent): { prompt: number; completion: number; cached: number | undefined } {
  const prompt = Math.max(0, Number(r.tokensIn) || Number(r.promptN) || 0);
  const completion = Math.max(0, Number(r.tokensOut) || Number(r.predictedN) || 0);
  const cached = r.cachedTokens != null && Number.isFinite(Number(r.cachedTokens)) ? Number(r.cachedTokens) : undefined;
  return { prompt, completion, cached };
}

type WireDelta = { content?: string | null; reasoning_content?: string; tool_calls?: OpenAIToolCallDelta[] };

/**
 * Job events to OpenAI chat chunks. `push` returns chunk payloads (the text after `data: `), and
 * after the terminal event the last payload is `[DONE]`. `pushSse` wraps them as SSE frames.
 */
export class OpenAiStreamEncoder {
  private streamedContent = false;
  private streamedTools = false;
  private toolAcc: OpenAIToolCall[] = [];
  private roleSent = false;
  private finished = false;
  /** Thinking text seen so far (for callers that need it after the stream). */
  reasoning = "";

  constructor(private readonly ctx: LocalWireContext) {}

  get done(): boolean {
    return this.finished;
  }

  private chunk(delta: WireDelta & { role?: "assistant" }, finish: string | null = null, stop: string | null = null): string {
    return JSON.stringify(
      buildChatCompletionChunk({
        id: this.ctx.id,
        model: this.ctx.model,
        created: this.ctx.created,
        delta,
        finishReason: finish,
        stopSequence: stop,
      }),
    );
  }

  private role(out: string[]): void {
    if (this.roleSent) return;
    this.roleSent = true;
    out.push(this.chunk({ role: "assistant", content: "" }));
  }

  private delta(out: string[], d: { content?: string | null; tool_calls?: OpenAIToolCallDelta[]; reasoning?: string }): void {
    const delta: WireDelta = {};
    if (d.content != null && d.content !== "") {
      delta.content = d.content;
      this.streamedContent = true;
    }
    if (d.reasoning != null && d.reasoning !== "") {
      delta.reasoning_content = d.reasoning;
      this.reasoning += d.reasoning;
    }
    if (d.tool_calls && d.tool_calls.length > 0) {
      this.toolAcc = accumulateToolCallDeltas(this.toolAcc, d.tool_calls);
      delta.tool_calls = d.tool_calls;
      this.streamedTools = true;
    }
    if (Object.keys(delta).length === 0) return;
    this.role(out);
    out.push(this.chunk(delta));
  }

  /** Chunk payloads for one event. Progress events produce none. */
  push(ev: JobEvent): string[] {
    if (this.finished) return [];
    const out: string[] = [];
    if (ev.type === "job_progress") return out;
    if (ev.type === "job_token") {
      if (ev.delta) this.delta(out, ev.delta);
      else if (typeof ev.token === "string") this.delta(out, { content: ev.token });
      return out;
    }
    this.finished = true;
    if (ev.type === "job_failed") {
      out.push(JSON.stringify(jobFailureToOpenAiError(ev.error).body));
      out.push("[DONE]");
      return out;
    }

    const message = assistantMessageFromResult(ev.content, ev.tool_calls, {
      tools: this.ctx.tools,
      modelId: this.ctx.engineModel ?? this.ctx.model,
      clientName: this.ctx.clientName,
      parallelToolCalls: this.ctx.parallelToolCalls,
    });
    if (message.tool_calls && message.tool_calls.length > 0) {
      if (!this.streamedTools) {
        for (const d of messageToStreamDeltas({
          role: "assistant",
          content: this.streamedContent ? "" : message.content || "",
          tool_calls: message.tool_calls,
        })) {
          this.delta(out, d);
        }
      } else {
        const repair = reconcileToolCallDeltas(this.toolAcc, message.tool_calls);
        if (repair.length > 0) this.delta(out, { tool_calls: repair });
      }
    } else if (!this.streamedContent && !this.streamedTools) {
      for (const d of messageToStreamDeltas(message)) this.delta(out, d);
    }
    this.role(out);
    const finish =
      ev.finish_reason || (message.tool_calls && message.tool_calls.length > 0 ? "tool_calls" : "stop");
    out.push(this.chunk({}, finish, ev.stop_sequence ?? null));
    if (this.ctx.includeUsage !== false) {
      const t = resultTokens(ev);
      out.push(
        JSON.stringify(
          buildStreamUsageChunk({
            id: this.ctx.id,
            model: this.ctx.model,
            created: this.ctx.created,
            promptTokens: t.prompt,
            completionTokens: t.completion,
            cachedTokens: t.cached,
            timings: {
              prompt_n: ev.promptN ?? null,
              cache_n: t.cached ?? null,
              prompt_ms: ev.promptMs ?? null,
              predicted_n: ev.predictedN ?? null,
              ttft_ms: ev.ttftMs ?? null,
            },
          }),
        ),
      );
    }
    out.push("[DONE]");
    return out;
  }

  /** The same output as SSE frames (`data: ...\n\n`). */
  pushSse(ev: JobEvent): string[] {
    return this.push(ev).map((p) => (p === "[DONE]" ? SSE_DONE : `data: ${p}\n\n`));
  }
}

export type LocalWireResponse = { status: number; body: Record<string, unknown>; cancelled?: boolean };

/** The non-stream OpenAI completion for a finished job. `reasoning` is the job's thinking text. */
export function jobResultToChatCompletion(
  ctx: LocalWireContext,
  result: JobResultEvent,
  reasoning?: string,
): ChatCompletion & { usage: ChatCompletionUsage } {
  const t = resultTokens(result);
  const completion = buildChatCompletion({
    id: ctx.id,
    model: ctx.model,
    created: ctx.created,
    result: result.content,
    toolCalls: result.tool_calls,
    finishReason: result.finish_reason || null,
    stopSequence: result.stop_sequence,
    tokensIn: t.prompt,
    tokensOut: t.completion,
    tools: ctx.tools,
    clientName: ctx.clientName,
    parallelToolCalls: ctx.parallelToolCalls,
    reasoning: reasoning || null,
  });
  return {
    ...completion,
    usage: {
      ...completion.usage,
      ...(t.cached != null ? { prompt_tokens_details: { cached_tokens: Math.max(0, Math.floor(t.cached)) } } : {}),
    },
  };
}

/** Collects a job's events for a non-stream OpenAI response. `push` returns it at the terminal event. */
export class OpenAiResponseCollector {
  private reasoning = "";

  constructor(private readonly ctx: LocalWireContext) {}

  push(ev: JobEvent): LocalWireResponse | null {
    if (ev.type === "job_token") {
      if (typeof ev.delta?.reasoning === "string") this.reasoning += ev.delta.reasoning;
      return null;
    }
    if (!isTerminalJobEvent(ev)) return null;
    if (ev.type === "job_failed") {
      const err = jobFailureToOpenAiError(ev.error);
      return { status: err.status, body: err.body, cancelled: err.cancelled };
    }
    return { status: 200, body: jobResultToChatCompletion(this.ctx, ev, this.reasoning) };
  }
}

// ---------------------------------------------------------------------------------------------
// Response side: Anthropic (the same chunk lines through the shared translator)
// ---------------------------------------------------------------------------------------------

export type LocalAnthropicContext = LocalWireContext & {
  allowedToolNames?: Set<string> | null;
  sessionId?: string | null;
  maxOutputTokens?: number | null;
};

export function anthropicContextFor(
  req: LocalAnthropicWireRequest,
  model: string,
  created = Math.floor(Date.now() / 1000),
  engineModel?: string,
): LocalAnthropicContext {
  return {
    ...wireContextFor(req, model, created, engineModel),
    // The translator reads usage from the chunk stream, so the usage chunk is always produced.
    includeUsage: true,
    allowedToolNames: req.anthropic.allowedToolNames,
    sessionId: req.sessionId,
    maxOutputTokens: req.anthropic.maxOutputTokens,
  };
}

function anthropicMessageId(jobId: string): string {
  return jobId.startsWith("msg_") ? jobId : `msg_${jobId}`;
}

/**
 * Job events to Anthropic Messages SSE frames. `start()` gives `message_start` and `ping`
 * (send them as soon as the response is open); `push` gives the frames for one event and, at the
 * terminal event, closes the message (`message_delta` with stop_reason and usage, `message_stop`),
 * or emits an `error` frame when the job failed.
 */
export class AnthropicStreamEncoder {
  private readonly openAi: OpenAiStreamEncoder;
  private readonly translator: OpenAiToAnthropicSse;
  private finished = false;

  constructor(ctx: LocalAnthropicContext) {
    this.openAi = new OpenAiStreamEncoder({ ...ctx, includeUsage: true });
    this.translator = new OpenAiToAnthropicSse(
      ctx.model,
      anthropicMessageId(ctx.id),
      ctx.allowedToolNames ?? null,
      ctx.sessionId ?? null,
      true,
      ctx.maxOutputTokens ?? null,
    );
  }

  get done(): boolean {
    return this.finished;
  }

  start(): string[] {
    return this.translator.startFrames();
  }

  /** A keep-alive frame for long prompt evaluation. */
  ping(): string {
    return this.translator.pingFrame();
  }

  push(ev: JobEvent): string[] {
    if (this.finished) return [];
    const sse = this.openAi.pushSse(ev).join("");
    const frames = sse ? pushOpenAiSseBytes(sse, this.translator).frames : [];
    if (!isTerminalJobEvent(ev)) return frames;
    this.finished = true;
    if (ev.type === "job_failed" && isLocalCapacityFailure(ev.error)) {
      return [...frames, this.translator.errorFrame("overloaded_error", LOCAL_BUSY_MESSAGE, { error_class: "local_capacity" })];
    }
    const errorFrame = this.translator.upstreamErrorFrame();
    if (errorFrame) return [...frames, errorFrame];
    return [...frames, ...this.translator.finish()];
  }
}

/** Collects a job's events for a non-stream Anthropic response. */
export class AnthropicResponseCollector {
  private readonly openAi: OpenAiResponseCollector;

  constructor(private readonly ctx: LocalAnthropicContext) {
    this.openAi = new OpenAiResponseCollector(ctx);
  }

  push(ev: JobEvent): LocalWireResponse | null {
    if (ev.type === "job_failed") {
      const err = jobFailureToAnthropicError(ev.error);
      return { status: err.status, body: err.body, cancelled: err.cancelled };
    }
    const res = this.openAi.push(ev);
    if (!res) return null;
    const message = openAiChatToAnthropicMessage(
      res.body,
      this.ctx.model,
      this.ctx.allowedToolNames ?? null,
      this.ctx.sessionId ?? null,
      true,
      { maxOutputTokens: this.ctx.maxOutputTokens ?? null },
    );
    // Same id the stream path announces in message_start.
    return { status: 200, body: { ...message, id: anthropicMessageId(this.ctx.id) } };
  }
}
