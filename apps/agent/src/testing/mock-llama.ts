/**
 * A small fake of llama-server for tests. It listens on 127.0.0.1 with an ephemeral port and
 * answers the endpoints the agent touches, in the shapes the agent parses:
 *
 *   GET  /health                      {status:"ok"}; 503 while "loading"
 *   GET  /v1/models                   OpenAI list plus llama's `models` array
 *   GET  /slots                       per-slot id, is_processing, n_prompt_tokens(_processed|_cache)
 *   POST /slots/:id?action=erase|save|restore|cancel
 *   GET  /props                       chat_template, chat_template_caps, n_ctx, total_slots
 *   POST /apply-template              {prompt}
 *   POST /tokenize                    {tokens}
 *   POST /v1/chat/completions         SSE and non-stream
 *
 * The chat scenario is chosen by a marker in the last user message:
 *
 *   (none)             plain content
 *   [[mock:reasoning]] reasoning_content deltas, then content
 *   [[mock:tool]]      one tool call whose arguments arrive split across deltas
 *   [[mock:slow]]      one token every `slowIntervalMs` until done or the client goes away
 *   [[mock:loading]]   503 "Loading model" for the first `loadingResponses` tries, then content
 *   [[mock:overflow]]  400 exceed_context_size_error, llama-server's own error body
 *
 * A test can instead script the reply from the whole request body (`responder`), for example to
 * play a coding client's loop: a tool call while the last message is the user's, then a final
 * answer once the last message is a tool result.
 *
 * Every request is logged (`calls`), chat bodies separately (`requests`), and a streamed reply the
 * client abandoned is logged in `closed`, so a test can assert `id_slot`, `cache_prompt`,
 * cancellation and that consecutive prompts are a pure append.
 *
 * No model, no GPU, no network beyond loopback.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

export type MockScenario ="content" | "reasoning" | "tool" | "slow" | "loading" | "overflow";

/** A scripted reply (`responder`): streamed as reasoning, then content, then the tool calls. */
export interface MockReply {
  reasoning?: string;
  content?: string;
  toolCalls?: Array<{ id?: string; name: string; arguments: string }>;
}

export interface MockLlamaOptions {
  /** Model id reported by /v1/models and echoed in completions. Default "mock-model". */
  modelId?: string;
  /** Context window reported by /props and /slots, and used by the overflow error. Default 8192. */
  nCtx?: number;
  /** Number of slots. Default 1. */
  slots?: number;
  /** Text of the plain reply. Default "OK". */
  content?: string;
  /** Delay between stream chunks, ms. Default 0. */
  chunkDelayMs?: number;
  /** Delay between tokens of the slow scenario, ms. Default 40. */
  slowIntervalMs?: number;
  /** Tokens the slow scenario emits when nobody cancels. Default 200. */
  slowTokens?: number;
  /** How many 503 answers a [[mock:loading]] request gets before it succeeds. Default 2. */
  loadingResponses?: number;
  /** How many GET /health and /v1/models calls answer 503 before the engine is "loaded". Default 0. */
  healthLoadingResponses?: number;
  /** False makes POST /slots/:id?action=cancel answer 404, like a build without it. Default true. */
  supportsSlotCancel?: boolean;
  /**
   * The engine's slot save directory. When set, `action=save` writes the slot state to
   * `<dir>/<filename>` and `action=restore` reads it back, as the real engine does. Unset: both
   * answer 200 and touch no file.
   */
  slotSavePath?: string;
  /** Loopback port to listen on. Default 0 (an ephemeral port). */
  port?: number;
  /**
   * Script the reply from the request body. Returning null (or leaving this unset) falls back to
   * the marker scenarios. Markers that change the status (loading, overflow) still win.
   */
  responder?: (body: Record<string, unknown>) => MockReply | null;
}

export interface MockChatRequest {
  /** Order of arrival among chat requests, from 0. */
  seq: number;
  at: number;
  body: Record<string, unknown>;
  scenario: MockScenario;
  /** HTTP status the mock answered with. */
  status: number;
  stream: boolean;
}

export interface MockCall {
  at: number;
  method: string;
  path: string;
  query: string;
  /** Request headers, lower-case names. */
  headers: Record<string, string>;
  body?: unknown;
  status: number;
}

export interface MockClosedEvent {
  /** `seq` of the chat request whose stream the client abandoned. */
  seq: number;
  at: number;
  /** Stream chunks written before the client went away. */
  chunksSent: number;
}

export interface MockSlotState {
  id: number;
  is_processing: boolean;
  n_ctx: number;
  n_prompt_tokens: number;
  n_prompt_tokens_processed: number;
  n_prompt_tokens_cache: number;
  /** The serialized messages of the last prompt this slot evaluated ("" after erase). */
  prompt: string;
}

export interface MockLlama {
  url: string;
  port: number;
  /** Chat request log, in arrival order. */
  requests: MockChatRequest[];
  /** Every HTTP call, in arrival order. */
  calls: MockCall[];
  /** Streams the client closed before the mock finished them. */
  closed: MockClosedEvent[];
  /** Live slot state. */
  slots: MockSlotState[];
  /** Resolves when no chat stream is still being written. */
  idle(): Promise<void>;
  stop(): Promise<void>;
}

export const MOCK_TOOL_CALL = {
  id: "call_mock_1",
  name: "Read",
  argumentChunks: ['{"file_', 'path":"/tmp/mock', '.txt"}'],
} as const;

export const MOCK_REASONING = ["Let me think. ", "The answer is short."] as const;

/** llama-server's own body for a prompt past the window (server.cpp, exceed_context_size_error). */
export function mockOverflowBody(nPromptTokens: number, nCtx: number): Record<string, unknown> {
  return {
    error: {
      code: 400,
      message: "the request exceeds the available context size, try increasing it",
      type: "exceed_context_size_error",
      n_prompt_tokens: nPromptTokens,
      n_ctx: nCtx,
    },
  };
}

export function mockLoadingBody(): Record<string, unknown> {
  return { error: { code: 503, message: "Loading model", type: "unavailable_error" } };
}

const MARKER = /\[\[mock:(reasoning|tool|slow|loading|overflow|content)\]\]/;

function textOf(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((p) => {
      const part = (p || {}) as Record<string, unknown>;
      return typeof part.text === "string" ? part.text : "";
    })
    .join("");
}

/** The scenario named by the last user message, "content" when it names none. */
export function scenarioFromMessages(messages: unknown): MockScenario {
  if (!Array.isArray(messages)) return "content";
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = (messages[i] || {}) as Record<string, unknown>;
    if (m.role !== "user") continue;
    const hit = MARKER.exec(textOf(m.content));
    return hit ? (hit[1] as MockScenario) : "content";
  }
  return "content";
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}

function commonPrefixLength(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a.charCodeAt(i) === b.charCodeAt(i)) i++;
  return i;
}

function splitWords(text: string): string[] {
  const parts = text.match(/\S+\s*|\s+/g);
  return parts && parts.length ? parts : [text];
}

function json(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

export async function startMockLlama(opts: MockLlamaOptions = {}): Promise<MockLlama> {
  const modelId = opts.modelId ?? "mock-model";
  const nCtx = opts.nCtx ?? 8192;
  const slotCount = Math.max(1, Math.floor(opts.slots ?? 1));
  const plainContent = opts.content ?? "OK";
  const chunkDelayMs = opts.chunkDelayMs ?? 0;
  const slowIntervalMs = opts.slowIntervalMs ?? 40;
  const slowTokens = opts.slowTokens ?? 200;
  const loadingResponses = opts.loadingResponses ?? 2;
  const supportsSlotCancel = opts.supportsSlotCancel !== false;
  let healthLoadingLeft = opts.healthLoadingResponses ?? 0;
  let loadingAnswered = 0;
  let seq = 0;
  let completionCounter = 0;

  const requests: MockChatRequest[] = [];
  const calls: MockCall[] = [];
  const closed: MockClosedEvent[] = [];
  const slots: MockSlotState[] = Array.from({ length: slotCount }, (_, id) => ({
    id,
    is_processing: false,
    n_ctx: nCtx,
    n_prompt_tokens: 0,
    n_prompt_tokens_processed: 0,
    n_prompt_tokens_cache: 0,
    prompt: "",
  }));
  const activeStreams = new Set<Promise<void>>();

  const pickSlot = (body: Record<string, unknown>): MockSlotState => {
    const asked = Number(body.id_slot);
    if (Number.isInteger(asked) && asked >= 0 && asked < slots.length) return slots[asked]!;
    return slots.find((s) => !s.is_processing) ?? slots[0]!;
  };

  /** Records the prompt on the slot and returns llama-style counts. */
  const evaluatePrompt = (slot: MockSlotState, body: Record<string, unknown>) => {
    const prompt = JSON.stringify(body.messages ?? []);
    const promptTokens = estimateTokens(prompt);
    const reuse = body.cache_prompt !== false && slot.prompt.length > 0;
    const cached = reuse
      ? Math.min(promptTokens, Math.floor(commonPrefixLength(slot.prompt, prompt) / 4))
      : 0;
    slot.prompt = prompt;
    slot.n_prompt_tokens = promptTokens;
    slot.n_prompt_tokens_cache = cached;
    slot.n_prompt_tokens_processed = promptTokens - cached;
    return { promptTokens, cached };
  };

  const usageOf = (promptTokens: number, cached: number, completionTokens: number) => ({
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
    prompt_tokens_details: { cached_tokens: cached },
  });

  const timingsOf = (promptTokens: number, cached: number, completionTokens: number) => ({
    cache_n: cached,
    prompt_n: promptTokens - cached,
    prompt_ms: 1,
    prompt_per_token_ms: 1,
    prompt_per_second: 1000,
    predicted_n: completionTokens,
    predicted_ms: Math.max(1, completionTokens),
    predicted_per_token_ms: 1,
    predicted_per_second: 1000,
  });

  type Step = { delta: Record<string, unknown>; delayMs: number };

  const stepsForReply = (reply: MockReply): { steps: Step[]; finish: string } => {
    const step = (delta: Record<string, unknown>): Step => ({ delta, delayMs: chunkDelayMs });
    const steps: Step[] = [];
    if (reply.reasoning) steps.push(...splitWords(reply.reasoning).map((r) => step({ reasoning_content: r })));
    if (reply.content) steps.push(...splitWords(reply.content).map((w) => step({ content: w })));
    const calls = reply.toolCalls ?? [];
    calls.forEach((call, index) => {
      const id = call.id ?? `call_mock_${completionCounter}_${index}`;
      steps.push(step({ tool_calls: [{ index, id, type: "function", function: { name: call.name, arguments: "" } }] }));
      // Arguments split in two, as an engine streams them.
      const half = Math.ceil(call.arguments.length / 2);
      for (const piece of [call.arguments.slice(0, half), call.arguments.slice(half)]) {
        if (piece) steps.push(step({ tool_calls: [{ index, function: { arguments: piece } }] }));
      }
    });
    return { steps, finish: calls.length ? "tool_calls" : "stop" };
  };

  const stepsFor = (scenario: MockScenario): { steps: Step[]; finish: string } => {
    const step = (delta: Record<string, unknown>, delayMs = chunkDelayMs): Step => ({ delta, delayMs });
    if (scenario === "reasoning") {
      return {
        steps: [
          ...MOCK_REASONING.map((r) => step({ reasoning_content: r })),
          ...splitWords(plainContent).map((w) => step({ content: w })),
        ],
        finish: "stop",
      };
    }
    if (scenario === "tool") {
      return {
        steps: [
          step({
            tool_calls: [
              {
                index: 0,
                id: MOCK_TOOL_CALL.id,
                type: "function",
                function: { name: MOCK_TOOL_CALL.name, arguments: "" },
              },
            ],
          }),
          ...MOCK_TOOL_CALL.argumentChunks.map((a) =>
            step({ tool_calls: [{ index: 0, function: { arguments: a } }] }),
          ),
        ],
        finish: "tool_calls",
      };
    }
    if (scenario === "slow") {
      return {
        steps: Array.from({ length: slowTokens }, (_, i) => step({ content: `t${i} ` }, slowIntervalMs)),
        finish: "stop",
      };
    }
    return { steps: splitWords(plainContent).map((w) => step({ content: w })), finish: "stop" };
  };

  const chatCompletion = async (req: Request, call: MockCall): Promise<Response> => {
    const body = (call.body ?? {}) as Record<string, unknown>;
    const scenario = scenarioFromMessages(body.messages);
    const stream = body.stream === true;
    const entry: MockChatRequest = { seq: seq++, at: Date.now(), body, scenario, status: 200, stream };
    requests.push(entry);

    if (scenario === "loading" && loadingAnswered < loadingResponses) {
      loadingAnswered += 1;
      entry.status = 503;
      return json(503, mockLoadingBody());
    }
    if (scenario === "overflow") {
      entry.status = 400;
      const promptTokens = Math.max(nCtx + 1, estimateTokens(JSON.stringify(body.messages ?? [])));
      return json(400, mockOverflowBody(promptTokens, nCtx));
    }

    const slot = pickSlot(body);
    const { promptTokens, cached } = evaluatePrompt(slot, body);
    const id = `chatcmpl-mock${++completionCounter}`;
    const scripted = opts.responder ? opts.responder(body) : null;
    const { steps, finish } = scripted ? stepsForReply(scripted) : stepsFor(scenario === "loading" ? "content" : scenario);
    const created = Math.floor(Date.now() / 1000);

    if (!stream) {
      let content = "";
      let reasoning = "";
      const toolCalls: Array<{ id: string; type: "function"; function: { name: string; arguments: string } }> = [];
      for (const s of steps) {
        if (typeof s.delta.content === "string") content += s.delta.content;
        if (typeof s.delta.reasoning_content === "string") reasoning += s.delta.reasoning_content;
        const tc = s.delta.tool_calls as
          | Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }>
          | undefined;
        for (const d of tc ?? []) {
          const at = d.index ?? 0;
          const slotCall = (toolCalls[at] ??= { id: d.id ?? "", type: "function", function: { name: "", arguments: "" } });
          if (d.id) slotCall.id = d.id;
          if (d.function?.name) slotCall.function.name = d.function.name;
          slotCall.function.arguments += d.function?.arguments ?? "";
        }
      }
      const completionTokens = steps.length;
      return json(200, {
        id,
        object: "chat.completion",
        created,
        model: modelId,
        system_fingerprint: "b-mock",
        choices: [
          {
            index: 0,
            finish_reason: finish,
            message: {
              role: "assistant",
              content,
              ...(reasoning ? { reasoning_content: reasoning } : {}),
              ...(toolCalls.length ? { tool_calls: toolCalls } : {}),
            },
          },
        ],
        usage: usageOf(promptTokens, cached, completionTokens),
        timings: timingsOf(promptTokens, cached, completionTokens),
      });
    }

    const encoder = new TextEncoder();
    let cancelled = false;
    let chunksSent = 0;
    let finishStream: () => void = () => {};
    const done = new Promise<void>((resolve) => {
      finishStream = resolve;
    });
    activeStreams.add(done);
    void done.then(() => activeStreams.delete(done));
    slot.is_processing = true;

    const noteClosed = () => {
      if (cancelled) return;
      cancelled = true;
      closed.push({ seq: entry.seq, at: Date.now(), chunksSent });
    };
    req.signal.addEventListener("abort", noteClosed, { once: true });

    const frame = (payload: Record<string, unknown>) =>
      encoder.encode(`data: ${JSON.stringify(payload)}\n\n`);
    const base = { id, object: "chat.completion.chunk", created, model: modelId, system_fingerprint: "b-mock" };

    const body$ = new ReadableStream<Uint8Array>({
      async start(controller) {
        const write = (bytes: Uint8Array): boolean => {
          if (cancelled) return false;
          try {
            controller.enqueue(bytes);
            chunksSent += 1;
            return true;
          } catch {
            noteClosed();
            return false;
          }
        };
        try {
          write(
            frame({
              ...base,
              choices: [{ index: 0, finish_reason: null, delta: { role: "assistant", content: null } }],
            }),
          );
          let emitted = 0;
          for (const s of steps) {
            if (cancelled) break;
            if (s.delayMs > 0) await Bun.sleep(s.delayMs);
            if (cancelled) break;
            if (!write(frame({ ...base, choices: [{ index: 0, finish_reason: null, delta: s.delta }] }))) break;
            emitted += 1;
          }
          if (!cancelled) {
            write(frame({ ...base, choices: [{ index: 0, finish_reason: finish, delta: {} }] }));
            // The usage chunk: empty choices, as with stream_options.include_usage.
            write(
              frame({
                ...base,
                choices: [],
                usage: usageOf(promptTokens, cached, emitted),
                timings: timingsOf(promptTokens, cached, emitted),
              }),
            );
            write(encoder.encode("data: [DONE]\n\n"));
          }
        } finally {
          slot.is_processing = false;
          req.signal.removeEventListener("abort", noteClosed);
          if (!cancelled) {
            try {
              controller.close();
            } catch {
              // the client is already gone
            }
          }
          finishStream();
        }
      },
      cancel() {
        noteClosed();
      },
    });

    return new Response(body$, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  };

  const slotAction = (id: number, action: string, body: unknown): Response => {
    const slot = slots[id];
    if (!slot) return json(404, { error: { code: 404, message: "Invalid slot ID", type: "invalid_request_error" } });
    const filename =
      body && typeof body === "object" && typeof (body as Record<string, unknown>).filename === "string"
        ? String((body as Record<string, unknown>).filename)
        : "";
    if (action === "erase") {
      const erased = slot.n_prompt_tokens;
      slot.prompt = "";
      slot.n_prompt_tokens = 0;
      slot.n_prompt_tokens_processed = 0;
      slot.n_prompt_tokens_cache = 0;
      return json(200, { id_slot: id, n_erased: erased });
    }
    if (action === "save") {
      // The real engine writes the slot state under its slot save path; the agent checks the file.
      if (opts.slotSavePath && filename) {
        mkdirSync(opts.slotSavePath, { recursive: true });
        writeFileSync(join(opts.slotSavePath, basename(filename)), JSON.stringify({ prompt: slot.prompt }));
      }
      return json(200, {
        id_slot: id,
        filename,
        n_saved: slot.n_prompt_tokens,
        n_written: slot.n_prompt_tokens * 16,
        timings: { save_ms: 1 },
      });
    }
    if (action === "restore") {
      if (opts.slotSavePath && filename) {
        const saved = join(opts.slotSavePath, basename(filename));
        if (!existsSync(saved)) {
          return json(400, { error: { code: 400, message: "Unable to restore slot, no such file", type: "invalid_request_error" } });
        }
        const state = JSON.parse(readFileSync(saved, "utf8")) as { prompt?: string };
        slot.prompt = typeof state.prompt === "string" ? state.prompt : "";
        slot.n_prompt_tokens = estimateTokens(slot.prompt);
      }
      return json(200, {
        id_slot: id,
        filename,
        n_restored: slot.n_prompt_tokens,
        n_read: slot.n_prompt_tokens * 16,
        timings: { restore_ms: 1 },
      });
    }
    if (action === "cancel" && supportsSlotCancel) return json(200, { id_slot: id, cancelled: true });
    return json(404, { error: { code: 404, message: "Invalid action", type: "invalid_request_error" } });
  };

  const applyTemplate = (body: Record<string, unknown>): Response => {
    const messages = Array.isArray(body.messages) ? body.messages : [];
    const tools = Array.isArray(body.tools) && body.tools.length ? `<tools>${JSON.stringify(body.tools)}</tools>\n` : "";
    const rendered = messages
      .map((raw) => {
        const m = (raw || {}) as Record<string, unknown>;
        return `<|im_start|>${String(m.role ?? "user")}\n${textOf(m.content)}<|im_end|>\n`;
      })
      .join("");
    return json(200, { prompt: `${tools}${rendered}<|im_start|>assistant\n` });
  };

  const route = async (req: Request): Promise<Response> => {
    const url = new URL(req.url);
    const path = url.pathname;
    let body: unknown;
    if (req.method === "POST") {
      const raw = await req.text();
      if (raw) {
        try {
          body = JSON.parse(raw);
        } catch {
          body = raw;
        }
      }
    }
    const headers: Record<string, string> = {};
    req.headers.forEach((value, key) => {
      headers[key.toLowerCase()] = value;
    });
    const call: MockCall = { at: Date.now(), method: req.method, path, query: url.search, headers, body, status: 200 };
    calls.push(call);

    const respond = async (): Promise<Response> => {
      if (req.method === "GET" && (path === "/health" || path === "/v1/models")) {
        if (healthLoadingLeft > 0) {
          healthLoadingLeft -= 1;
          return json(503, mockLoadingBody());
        }
        if (path === "/health") return json(200, { status: "ok" });
        return json(200, {
          object: "list",
          data: [
            {
              id: modelId,
              object: "model",
              created: 0,
              owned_by: "llamacpp",
              meta: { n_ctx_train: nCtx, n_vocab: 32000, n_params: 0, size: 0 },
            },
          ],
          models: [{ name: modelId, model: modelId, capabilities: ["completion"] }],
        });
      }
      if (req.method === "GET" && path === "/slots") {
        return json(
          200,
          slots.map((s) => ({
            id: s.id,
            n_ctx: s.n_ctx,
            is_processing: s.is_processing,
            n_prompt_tokens: s.n_prompt_tokens,
            n_prompt_tokens_processed: s.n_prompt_tokens_processed,
            n_prompt_tokens_cache: s.n_prompt_tokens_cache,
          })),
        );
      }
      const slotMatch = /^\/slots\/(\d+)$/.exec(path);
      if (req.method === "POST" && slotMatch) {
        return slotAction(Number(slotMatch[1]), url.searchParams.get("action") || "", body);
      }
      if (req.method === "GET" && path === "/props") {
        return json(200, {
          default_generation_settings: { n_ctx: nCtx },
          total_slots: slots.length,
          model_path: `/models/${modelId}.gguf`,
          chat_template: "{%- if tools %}<tool_call>{%- endif %}",
          chat_template_caps: { supports_tools: true, supports_tool_calls: true },
        });
      }
      if (req.method === "POST" && path === "/apply-template") {
        return applyTemplate((body && typeof body === "object" ? body : {}) as Record<string, unknown>);
      }
      if (req.method === "POST" && path === "/tokenize") {
        const content = body && typeof body === "object" ? textOf((body as Record<string, unknown>).content) : "";
        return json(200, { tokens: Array.from({ length: content ? estimateTokens(content) : 0 }, (_, i) => i + 1) });
      }
      if (req.method === "POST" && path === "/v1/chat/completions") {
        if (!body || typeof body !== "object") {
          return json(400, { error: { code: 400, message: "invalid JSON body", type: "invalid_request_error" } });
        }
        return chatCompletion(req, call);
      }
      return json(404, { error: { code: 404, message: "File Not Found", type: "not_found_error" } });
    };

    const res = await respond();
    call.status = res.status;
    return res;
  };

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: opts.port ?? 0,
    idleTimeout: 0,
    fetch: route,
  });
  const port = Number(server.port);

  return {
    url: `http://127.0.0.1:${port}`,
    port,
    requests,
    calls,
    closed,
    slots,
    async idle() {
      while (activeStreams.size) await Promise.all([...activeStreams]);
    },
    async stop() {
      await server.stop(true);
    },
  };
}
