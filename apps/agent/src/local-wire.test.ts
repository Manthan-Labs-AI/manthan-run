import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import type { JobEvent } from "../../../shared/agent-job";
import {
  DEFAULT_ANTHROPIC_MODEL_RESOLVER,
  getAnthropicModelResolver,
  setAnthropicModelResolver,
} from "../../../shared/anthropic-messages";
import {
  NOOP_CLAUDE_OUTBOUND_POLICY,
  getClaudeOutboundPolicy,
  setClaudeOutboundPolicy,
} from "../../../shared/anthropic-outbound-policy";
import { RECORDED_ANTHROPIC_REQUEST } from "../../../shared/testing/recorded-openai-stream";
import type { ChatMessage } from "../../../shared/chat-message";
import { resolveSessionId } from "../../../shared/session-id";
import {
  AnthropicResponseCollector,
  AnthropicStreamEncoder,
  OpenAiResponseCollector,
  OpenAiStreamEncoder,
  anthropicContextFor,
  anthropicCountTokensResponse,
  anthropicRequestToAgentJob,
  jobFailureToAnthropicError,
  jobFailureToOpenAiError,
  openAiRequestToAgentJob,
  queueFullAnthropicError,
  queueFullOpenAiError,
  wireContextFor,
  type LocalWireContext,
} from "./local-wire";

// The local server runs the translator with the open-source defaults; state that here in case
// another test file in this process installed a gateway policy.
const priorPolicy = getClaudeOutboundPolicy();
const priorResolver = getAnthropicModelResolver();
beforeAll(() => {
  setClaudeOutboundPolicy(NOOP_CLAUDE_OUTBOUND_POLICY);
  setAnthropicModelResolver(DEFAULT_ANTHROPIC_MODEL_RESOLVER);
});
afterAll(() => {
  setClaudeOutboundPolicy(priorPolicy);
  setAnthropicModelResolver(priorResolver);
});

const JOB = "job-1";
const MODEL = "qwen-local";
const ctx: LocalWireContext = { id: JOB, model: MODEL, created: 1700000000, includeUsage: true };

// Recorded agent event sequences (the frames the agent sends for one job).
const TEXT_EVENTS: JobEvent[] = [
  { type: "job_progress", jobId: JOB, stage: "prompt_eval", prompt_tokens: 120, prompt_tokens_processed: 60, percent: 50 },
  { type: "job_progress", jobId: JOB, stage: "generation" },
  { type: "job_token", jobId: JOB, at: 1, delta: { reasoning: "Thinking it over. " } },
  { type: "job_token", jobId: JOB, at: 2, delta: { reasoning: "Done." } },
  { type: "job_token", jobId: JOB, at: 3, delta: { content: "Hello" } },
  { type: "job_token", jobId: JOB, at: 4, delta: { content: ", world." } },
  {
    type: "job_result",
    jobId: JOB,
    content: "Hello, world.",
    finish_reason: "stop",
    stop_sequence: null,
    tokensIn: 120,
    tokensOut: 9,
    cachedTokens: 100,
    promptN: 20,
    predictedN: 9,
    promptMs: 35,
    ttftMs: 80,
  },
];

const TOOL_EVENTS: JobEvent[] = [
  { type: "job_token", jobId: JOB, at: 1, delta: { content: "Reading it." } },
  {
    type: "job_token",
    jobId: JOB,
    at: 2,
    delta: { tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "Read", arguments: "" } }] },
  },
  { type: "job_token", jobId: JOB, at: 3, delta: { tool_calls: [{ index: 0, function: { arguments: '{"file_path":' } }] } },
  { type: "job_token", jobId: JOB, at: 4, delta: { tool_calls: [{ index: 0, function: { arguments: '"/work/a.txt"}' } }] } },
  {
    type: "job_result",
    jobId: JOB,
    content: "Reading it.",
    tool_calls: [{ id: "call_1", type: "function", function: { name: "Read", arguments: '{"file_path":"/work/a.txt"}' } }],
    finish_reason: "tool_calls",
    stop_sequence: null,
    tokensIn: 300,
    tokensOut: 21,
  },
];

/** The agent parsed the call only at the end: nothing was streamed as a tool delta. */
const LATE_TOOL_EVENTS: JobEvent[] = [
  {
    type: "job_result",
    jobId: JOB,
    content: "",
    tool_calls: [{ id: "call_9", type: "function", function: { name: "Bash", arguments: '{"command":"ls"}' } }],
    finish_reason: "tool_calls",
    stop_sequence: null,
    tokensIn: 50,
    tokensOut: 7,
  },
];

const READ_TOOL = [
  {
    type: "function",
    function: {
      name: "Read",
      description: "Read a file",
      parameters: { type: "object", properties: { file_path: { type: "string" } }, required: ["file_path"] },
    },
  },
  {
    type: "function",
    function: {
      name: "Bash",
      description: "Run a command",
      parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
    },
  },
];

type Chunk = {
  id?: string;
  model?: string;
  object?: string;
  choices?: Array<{ delta?: Record<string, unknown>; finish_reason?: string | null }>;
  usage?: Record<string, unknown>;
  error?: Record<string, unknown>;
};
const parse = (payloads: string[]): Chunk[] => payloads.filter((p) => p !== "[DONE]").map((p) => JSON.parse(p) as Chunk);
const runOpenAi = (events: JobEvent[], c: LocalWireContext = ctx) => {
  const enc = new OpenAiStreamEncoder(c);
  return { payloads: events.flatMap((e) => enc.push(e)), enc };
};

describe("OpenAI stream", () => {
  test("reasoning, content, finish, usage, [DONE]", () => {
    const { payloads, enc } = runOpenAi(TEXT_EVENTS);
    expect(payloads.at(-1)).toBe("[DONE]");
    expect(enc.done).toBe(true);
    const chunks = parse(payloads);
    expect(chunks.every((c) => c.id === JOB && c.model === MODEL && c.object === "chat.completion.chunk")).toBe(true);
    expect(chunks[0]!.choices![0]!.delta).toEqual({ role: "assistant", content: "" });
    // Agent `reasoning` leaves as `reasoning_content`, never as content.
    const reasoning = chunks.map((c) => c.choices?.[0]?.delta?.reasoning_content ?? "").join("");
    expect(reasoning).toBe("Thinking it over. Done.");
    expect(chunks.some((c) => c.choices?.[0]?.delta && "reasoning" in c.choices[0].delta)).toBe(false);
    const content = chunks.map((c) => c.choices?.[0]?.delta?.content ?? "").join("");
    expect(content).toBe("Hello, world.");
    const finish = chunks.filter((c) => c.choices?.[0]?.finish_reason);
    expect(finish.length).toBe(1);
    expect(finish[0]!.choices![0]!.finish_reason).toBe("stop");
    const usage = chunks.at(-1)!;
    expect(usage.choices).toEqual([]);
    expect(usage.usage).toEqual({
      prompt_tokens: 120,
      completion_tokens: 9,
      total_tokens: 129,
      prompt_tokens_details: { cached_tokens: 100 },
    });
    // Nothing after the terminal event.
    expect(enc.push(TEXT_EVENTS[2]!)).toEqual([]);
  });

  test("no usage chunk when the client switched it off", () => {
    const { payloads } = runOpenAi(TEXT_EVENTS, { ...ctx, includeUsage: false });
    const chunks = parse(payloads);
    expect(chunks.some((c) => c.usage)).toBe(false);
    expect(chunks.at(-1)!.choices![0]!.finish_reason).toBe("stop");
    expect(payloads.at(-1)).toBe("[DONE]");
  });

  test("tool call deltas pass through and finish with tool_calls", () => {
    const { payloads } = runOpenAi(TOOL_EVENTS, { ...ctx, tools: READ_TOOL });
    const chunks = parse(payloads);
    type Tc = { index: number; id?: string; function?: { name?: string; arguments?: string } };
    const deltas = chunks.flatMap((c) => (c.choices?.[0]?.delta?.tool_calls as Tc[] | undefined) ?? []);
    expect(deltas.length).toBe(3);
    expect(deltas[0]).toEqual({ index: 0, id: "call_1", type: "function", function: { name: "Read", arguments: "" } } as Tc);
    expect(deltas.map((d) => d.function?.arguments ?? "").join("")).toBe('{"file_path":"/work/a.txt"}');
    expect(chunks.find((c) => c.choices?.[0]?.finish_reason)!.choices![0]!.finish_reason).toBe("tool_calls");
    // The streamed content is not repeated from the result.
    expect(chunks.map((c) => c.choices?.[0]?.delta?.content ?? "").join("")).toBe("Reading it.");
  });

  test("a tool call that only exists in the result is emitted once, complete", () => {
    const { payloads } = runOpenAi(LATE_TOOL_EVENTS, { ...ctx, tools: READ_TOOL });
    const chunks = parse(payloads);
    const withTools = chunks.filter((c) => c.choices?.[0]?.delta?.tool_calls);
    expect(withTools.length).toBe(1);
    expect(withTools[0]!.choices![0]!.delta!.tool_calls).toEqual([
      { index: 0, id: "call_9", type: "function", function: { name: "Bash", arguments: '{"command":"ls"}' } },
    ]);
    expect(chunks.find((c) => c.choices?.[0]?.finish_reason)!.choices![0]!.finish_reason).toBe("tool_calls");
  });

  test("the legacy token form is content", () => {
    const { payloads } = runOpenAi([
      { type: "job_token", jobId: JOB, at: 1, token: "plain " },
      { type: "job_token", jobId: JOB, at: 2, token: "text" },
      { type: "job_result", jobId: JOB, content: "plain text", finish_reason: "stop", stop_sequence: null },
    ]);
    expect(parse(payloads).map((c) => c.choices?.[0]?.delta?.content ?? "").join("")).toBe("plain text");
  });

  test("content that was never streamed is taken from the result", () => {
    const { payloads } = runOpenAi([
      { type: "job_result", jobId: JOB, content: "only at the end", finish_reason: "stop", stop_sequence: null },
    ]);
    expect(parse(payloads).map((c) => c.choices?.[0]?.delta?.content ?? "").join("")).toBe("only at the end");
  });

  test("a failed job is an error payload, then [DONE]", () => {
    const { payloads } = runOpenAi([
      { type: "job_token", jobId: JOB, at: 1, delta: { content: "par" } },
      { type: "job_failed", jobId: JOB, error: "llama-server 500: boom" },
    ]);
    expect(payloads.at(-1)).toBe("[DONE]");
    const err = parse(payloads).find((c) => c.error)!;
    expect(err.error).toEqual({ message: "llama-server 500: boom", type: "server_error", code: "inference_failed" });
  });

  test("pushSse frames each payload", () => {
    const enc = new OpenAiStreamEncoder(ctx);
    const frames = TEXT_EVENTS.flatMap((e) => enc.pushSse(e));
    expect(frames.every((f) => f.startsWith("data: ") && f.endsWith("\n\n"))).toBe(true);
    expect(frames.at(-1)).toBe("data: [DONE]\n\n");
  });
});

describe("OpenAI non-stream", () => {
  test("completion with reasoning_content and cached tokens", () => {
    const col = new OpenAiResponseCollector(ctx);
    const outs = TEXT_EVENTS.map((e) => col.push(e));
    expect(outs.slice(0, -1).every((o) => o === null)).toBe(true);
    const res = outs.at(-1)!;
    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      id: JOB,
      object: "chat.completion",
      created: 1700000000,
      model: MODEL,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content: "Hello, world.", reasoning_content: "Thinking it over. Done." },
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 120, completion_tokens: 9, total_tokens: 129, prompt_tokens_details: { cached_tokens: 100 } },
    });
  });

  test("completion with a tool call", () => {
    const col = new OpenAiResponseCollector({ ...ctx, tools: READ_TOOL });
    const res = TOOL_EVENTS.map((e) => col.push(e)).at(-1)!;
    const choice = (res.body.choices as Array<{ finish_reason: string; message: { tool_calls: unknown } }>)[0]!;
    expect(choice.finish_reason).toBe("tool_calls");
    expect(choice.message.tool_calls).toEqual([
      { id: "call_1", type: "function", function: { name: "Read", arguments: '{"file_path":"/work/a.txt"}' } },
    ]);
  });
});

type Frame = { event: string; data: Record<string, unknown> };
const frames = (raw: string[]): Frame[] =>
  raw.map((f) => ({
    event: /^event: (.+)$/m.exec(f)?.[1] ?? "",
    data: JSON.parse(/^data: (.+)$/m.exec(f)?.[1] ?? "{}") as Record<string, unknown>,
  }));

describe("Anthropic stream", () => {
  const actx = { ...ctx, tools: READ_TOOL, allowedToolNames: new Set(["read", "bash"]), sessionId: "s1", maxOutputTokens: 4096 };

  test("text with thinking: frame order, stop_reason and usage", () => {
    const enc = new AnthropicStreamEncoder(actx);
    const out = frames([...enc.start(), ...TEXT_EVENTS.flatMap((e) => enc.push(e))]);
    expect(out.map((f) => f.event)).toEqual([
      "message_start",
      "ping",
      "content_block_start",
      "content_block_delta",
      "content_block_delta",
      "content_block_stop",
      "content_block_start",
      "content_block_delta",
      "content_block_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ]);
    const start = out[0]!.data.message as Record<string, unknown>;
    expect(start.id).toBe(`msg_${JOB}`);
    expect(start.model).toBe(MODEL);
    expect((out[2]!.data.content_block as { type: string }).type).toBe("thinking");
    expect((out[6]!.data.content_block as { type: string }).type).toBe("text");
    const md = out.find((f) => f.event === "message_delta")!;
    expect(md.data.delta).toEqual({ stop_reason: "end_turn", stop_sequence: null });
    expect(md.data.usage).toEqual({ output_tokens: 9, input_tokens: 20, cache_read_input_tokens: 100 });
    expect(enc.done).toBe(true);
    expect(enc.push(TEXT_EVENTS[2]!)).toEqual([]);
  });

  test("tool call: tool_use block with input_json_delta and stop_reason tool_use", () => {
    const enc = new AnthropicStreamEncoder(actx);
    const out = frames([...enc.start(), ...TOOL_EVENTS.flatMap((e) => enc.push(e))]);
    const kinds = out.map((f) =>
      f.event === "content_block_start"
        ? `start:${(f.data.content_block as { type: string }).type}`
        : f.event === "content_block_delta"
          ? `delta:${(f.data.delta as { type: string }).type}`
          : f.event,
    );
    expect(kinds).toEqual([
      "message_start",
      "ping",
      "start:text",
      "delta:text_delta",
      "content_block_stop",
      "start:tool_use",
      "delta:input_json_delta",
      "delta:input_json_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ]);
    const tool = out.find((f) => f.event === "content_block_start" && (f.data.content_block as { type: string }).type === "tool_use")!;
    expect(tool.data.content_block).toEqual({ type: "tool_use", id: "call_1", name: "Read", input: {} });
    const json = out
      .filter((f) => (f.data.delta as { type?: string } | undefined)?.type === "input_json_delta")
      .map((f) => (f.data.delta as { partial_json: string }).partial_json)
      .join("");
    expect(JSON.parse(json)).toEqual({ file_path: "/work/a.txt" });
    expect((out.find((f) => f.event === "message_delta")!.data.delta as { stop_reason: string }).stop_reason).toBe("tool_use");
  });

  test("a late tool call still yields a tool_use block", () => {
    const enc = new AnthropicStreamEncoder(actx);
    const out = frames([...enc.start(), ...LATE_TOOL_EVENTS.flatMap((e) => enc.push(e))]);
    const tool = out.find((f) => f.event === "content_block_start")!;
    expect(tool.data.content_block).toEqual({ type: "tool_use", id: "call_9", name: "Bash", input: {} });
    expect((out.find((f) => f.event === "message_delta")!.data.delta as { stop_reason: string }).stop_reason).toBe("tool_use");
  });

  test("a failed job ends with an error frame, not a normal stop", () => {
    const enc = new AnthropicStreamEncoder(actx);
    const out = frames([
      ...enc.start(),
      ...enc.push({ type: "job_token", jobId: JOB, at: 1, delta: { content: "par" } }),
      ...enc.push({ type: "job_failed", jobId: JOB, error: "llama-server 500: boom" }),
    ]);
    const last = out.at(-1)!;
    expect(last.event).toBe("error");
    expect((last.data.error as { type: string; message: string }).message).toBe("llama-server 500: boom");
    expect(out.some((f) => f.event === "message_stop")).toBe(false);
  });

  test("ping is an Anthropic ping frame", () => {
    expect(new AnthropicStreamEncoder(actx).ping()).toBe('event: ping\ndata: {"type":"ping"}\n\n');
  });
});

describe("Anthropic non-stream", () => {
  const actx = { ...ctx, tools: READ_TOOL, allowedToolNames: new Set(["read", "bash"]), sessionId: "s1", maxOutputTokens: 4096 };

  test("message with text and a tool_use block", () => {
    const col = new AnthropicResponseCollector(actx);
    const res = TOOL_EVENTS.map((e) => col.push(e)).at(-1)!;
    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      id: `msg_${JOB}`,
      type: "message",
      role: "assistant",
      model: MODEL,
      content: [
        { type: "text", text: "Reading it." },
        { type: "tool_use", id: "call_1", name: "Read", input: { file_path: "/work/a.txt" } },
      ],
      stop_reason: "tool_use",
      stop_sequence: null,
      usage: { input_tokens: 300, output_tokens: 21 },
    });
  });

  test("message with thinking and text", () => {
    const col = new AnthropicResponseCollector(actx);
    const res = TEXT_EVENTS.map((e) => col.push(e)).at(-1)!;
    expect(res.body.content).toEqual([
      { type: "thinking", thinking: "Thinking it over. Done." },
      { type: "text", text: "Hello, world." },
    ]);
    expect(res.body.stop_reason).toBe("end_turn");
    expect(res.body.usage).toEqual({ input_tokens: 20, output_tokens: 9, cache_read_input_tokens: 100 });
  });

  test("a failed job is an Anthropic error body", () => {
    const col = new AnthropicResponseCollector(actx);
    const res = col.push({ type: "job_failed", jobId: JOB, error: "llama-server 500: boom" })!;
    expect(res.status).toBe(500);
    expect(res.body).toEqual({ type: "error", error: { type: "api_error", message: "llama-server 500: boom" } });
  });
});

describe("error mapping", () => {
  const overflow =
    'llama-server 400: {"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}';

  test("context overflow is a 400 context_length_exceeded", () => {
    const e = jobFailureToOpenAiError(overflow);
    expect(e.status).toBe(400);
    expect(e.cancelled).toBe(false);
    expect(e.body.error.code).toBe("context_length_exceeded");
    expect(e.body.error.type).toBe("invalid_request_error");
    expect(e.body.error.param).toBe("messages");
    const a = jobFailureToAnthropicError(overflow);
    expect(a.status).toBe(400);
    expect((a.body.error as { type: string; message: string }).type).toBe("invalid_request_error");
    expect((a.body.error as { message: string }).message).toMatch(/^prompt is too long/);
  });

  test("model loading is a 503 the client can retry", () => {
    const e = jobFailureToOpenAiError("model_loading: the model is still loading (waited 30s) - retry in a few minutes");
    expect(e.status).toBe(503);
    expect(e.body.error.code).toBe("model_loading");
    expect((jobFailureToAnthropicError("model_loading: still loading").body.error as { type: string }).type).toBe("overloaded_error");
  });

  test("a stopped job is 499 cancelled", () => {
    const e = jobFailureToOpenAiError("Generation stopped.");
    expect(e).toEqual({
      status: 499,
      body: { error: { message: "Generation stopped.", type: "server_error", code: "cancelled" } },
      cancelled: true,
    });
  });

  test("anything else is a 500", () => {
    expect(jobFailureToOpenAiError("").body.error.message).toBe("inference failed");
    expect(jobFailureToOpenAiError("weird").status).toBe(500);
    expect((jobFailureToAnthropicError("weird").body.error as { type: string }).type).toBe("api_error");
  });

  test("the engine's capacity refusal is busy, not a failure: OpenAI 429, Anthropic 529 overloaded", () => {
    for (const raw of ["at capacity (2 parallel slots)", "leader at capacity (1 parallel slots)"]) {
      const e = jobFailureToOpenAiError(raw);
      expect(e.status).toBe(429);
      expect(e.cancelled).toBe(false);
      expect(e.body.error).toMatchObject({ type: "rate_limit_error", code: "local_capacity" });
      expect(e.body.error.message).not.toContain("parallel slots");
      const a = jobFailureToAnthropicError(raw);
      expect(a.status).toBe(529);
      expect((a.body.error as { type: string }).type).toBe("overloaded_error");
    }
    // A stream that already started ends with an overloaded_error frame, not api_error.
    const enc = new AnthropicStreamEncoder({ ...ctx, sessionId: "s1", maxOutputTokens: 4096 });
    const out = frames([...enc.start(), ...enc.push({ type: "job_failed", jobId: JOB, error: "at capacity (2 parallel slots)" })]);
    const err = out.find((f) => f.event === "error");
    expect((err?.data.error as { type: string } | undefined)?.type).toBe("overloaded_error");
  });

  test("queue overflow in both shapes", () => {
    expect(queueFullOpenAiError("busy")).toEqual({
      status: 429,
      body: { error: { message: "busy", type: "rate_limit_error", code: "local_queue_full" } },
    });
    expect(queueFullAnthropicError("busy")).toEqual({
      status: 429,
      body: { type: "error", error: { type: "rate_limit_error", message: "busy" } },
    });
  });
});

describe("OpenAI request to agent job", () => {
  const base = { jobId: JOB, loadedModelId: MODEL };

  test("messages are canonical, tools canonical and sorted, params carried", () => {
    const parsed = openAiRequestToAgentJob({
      ...base,
      headers: { authorization: "Bearer local", "x-manthan-client": "opencode", "x-opencode-session-id": "ses_abc" },
      body: {
        model: "whatever",
        stream: true,
        stream_options: { include_usage: true },
        temperature: 0.2,
        max_completion_tokens: 512,
        stop: ["END"],
        reasoning_effort: "HIGH",
        tool_choice: "auto",
        parallel_tool_calls: false,
        tools: READ_TOOL,
        messages: [
          { role: "system", content: "You are helpful." },
          { role: "user", content: [{ type: "text", text: "Read the file." }] },
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "call_1", type: "function", function: { name: "Read", arguments: '{"file_path":"/a"}' } }],
          },
          { role: "tool", tool_call_id: "call_1", content: "file body" },
        ],
      },
    });
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    const { job } = parsed.request;
    expect(job.id).toBe(JOB);
    expect(job.messages).toEqual([
      { role: "system", content: "You are helpful." },
      { role: "user", content: "Read the file." },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "call_1", type: "function", function: { name: "Read", arguments: '{"file_path":"/a"}' } }],
      },
      { role: "tool", content: "file body", tool_call_id: "call_1" },
    ]);
    const names = (job.tools as Array<{ function: { name: string } }>).map((t) => t.function.name);
    expect(names).toEqual(["Bash", "Read"]);
    expect(job.tool_choice).toBe("auto");
    expect(job.parallel_tool_calls).toBe(false);
    expect(job.temperature).toBe(0.2);
    expect(job.max_tokens).toBe(512);
    expect(job.stop).toEqual(["END"]);
    expect(job.reasoning_effort).toBe("high");
    expect(job.skip_tool_avoidance).toBeUndefined();
    expect(job.session_id).toBe("ses_abc");
    expect(parsed.request.stream).toBe(true);
    expect(parsed.request.includeUsage).toBe(true);
    expect(parsed.request.requestedModel).toBe("whatever");
    expect(parsed.request.clientName).toBe("opencode");
    expect(parsed.request.claudeCode).toBe(false);
    const c = wireContextFor(parsed.request, MODEL, 5);
    expect(c).toMatchObject({ id: JOB, model: MODEL, created: 5, includeUsage: true, clientName: "opencode", parallelToolCalls: false });
  });

  test("an empty tools array is omitted, with its tool_choice", () => {
    const parsed = openAiRequestToAgentJob({
      ...base,
      headers: {},
      body: { messages: [{ role: "user", content: "hi" }], tools: [], tool_choice: "auto" },
    });
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.request.job.tools).toBeUndefined();
    expect(parsed.request.job.tool_choice).toBeUndefined();
    expect(parsed.request.stream).toBe(false);
    // A session id is always derived, so slot affinity works without client headers.
    expect(typeof parsed.request.job.session_id).toBe("string");
    expect(parsed.request.job.session_id!.length).toBeGreaterThan(0);
  });

  test("the same conversation derives the same session id on the next turn", () => {
    const turn1 = [{ role: "user", content: "first question about parsing" }];
    const turn2 = [...turn1, { role: "assistant", content: "answer" }, { role: "user", content: "follow up" }];
    const a = openAiRequestToAgentJob({ ...base, headers: {}, body: { messages: turn1 } });
    const b = openAiRequestToAgentJob({ ...base, headers: {}, body: { messages: turn2 } });
    expect(a.ok && b.ok).toBe(true);
    if (!a.ok || !b.ok) return;
    expect(b.request.sessionId).toBe(a.request.sessionId);
    // Pure append: turn 2's messages start with turn 1's, unchanged.
    expect(b.request.job.messages.slice(0, 1)).toEqual(a.request.job.messages);
  });

  test("missing messages is a 400 in OpenAI shape", () => {
    for (const body of [{}, { messages: [] }, { messages: "hi" }, null]) {
      const parsed = openAiRequestToAgentJob({ ...base, headers: {}, body });
      expect(parsed.ok).toBe(false);
      if (parsed.ok) continue;
      expect(parsed.refusal.status).toBe(400);
      expect(parsed.refusal.body).toEqual({
        error: { message: "messages required", type: "invalid_request_error", code: "messages_required", param: "messages" },
      });
    }
  });

  test("a helper prompt under the loop's session header gets its own /aux key; the loop keeps the header id", () => {
    const headers = { "user-agent": "opencode/latest/2.4.3/cli", "x-opencode-session-id": "ses_loop", "x-session-id": "ses_loop" };
    const user = { role: "user", content: "Create calc.py." };
    const title = openAiRequestToAgentJob({
      ...base,
      headers,
      body: { stream: true, messages: [{ role: "system", content: "You name conversations." }, user] },
    });
    const loop = openAiRequestToAgentJob({
      ...base,
      headers,
      body: { stream: true, tools: READ_TOOL, messages: [{ role: "system", content: "You are a coding agent." }, user] },
    });
    const next = openAiRequestToAgentJob({
      ...base,
      headers,
      body: {
        stream: true,
        tools: READ_TOOL,
        messages: [
          { role: "system", content: "You are a coding agent." },
          user,
          { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "Read", arguments: "{}" } }] },
          { role: "tool", tool_call_id: "c1", content: "body" },
        ],
      },
    });
    expect(title.ok && loop.ok && next.ok).toBe(true);
    if (!title.ok || !loop.ok || !next.ok) return;
    expect(loop.request.job.session_id).toBe("ses_loop");
    expect(next.request.job.session_id).toBe("ses_loop");
    expect(title.request.job.session_id).toMatch(/^ses_loop\/aux[0-9a-f]{10}$/);
    // Stable for the same helper prompt.
    const again = openAiRequestToAgentJob({
      ...base,
      headers,
      body: { messages: [{ role: "system", content: "You name conversations." }, user] },
    });
    expect(again.ok && again.request.job.session_id).toBe(title.request.job.session_id);
  });

  test("OpenCode title + loop pair: the local key equals the gateway key (shared resolveSessionId, openCodeAuxSuffix)", () => {
    // Headers recorded from OpenCode 2.4.3 against the local server (local-opencode-pattern.e2e.test.ts).
    const session = "ses_e2e_opencode_pattern";
    const headers = {
      "user-agent": "opencode/latest/2.4.3/cli",
      "x-opencode-client": "cli",
      "x-opencode-session": session,
      "x-opencode-session-id": session,
      "x-session-affinity": session,
      "x-session-id": session,
      authorization: "Bearer local",
    };
    const user = { role: "user" as const, content: "Create calc.py with add(a, b) and print add(2, 3). Run it." };
    const titleMessages: ChatMessage[] = [
      { role: "system", content: "You name conversations so the user can find them later. Reply with a short title only." },
      user,
    ];
    const loopMessages: ChatMessage[] = [{ role: "system", content: "You are an AI agent running in a coding agent harness." }, user];
    const pair = [
      { stream: false, messages: titleMessages, tools: undefined },
      { stream: true, messages: loopMessages, tools: READ_TOOL },
    ];
    const keys: string[] = [];
    for (const body of pair) {
      const local = openAiRequestToAgentJob({ ...base, headers, body });
      expect(local.ok).toBe(true);
      if (!local.ok) return;
      // What the gateway computes (apps/api/src/session-id.ts is a re-export shim of shared/session-id.ts).
      const gateway = resolveSessionId({
        headers,
        body: { model: MODEL },
        messages: body.messages,
        tools: body.tools,
        userId: "u1",
        apiKeyId: "k1",
        modelId: MODEL,
      });
      expect(local.request.job.session_id).toBe(gateway.sessionId);
      keys.push(gateway.sessionId);
    }
    expect(keys[0]).toMatch(/^ses_e2e_opencode_pattern\/aux[0-9a-f]{10}$/);
    expect(keys[1]).toBe(session);
  });

  test("without a session header the derived id is unchanged by the helper rule", () => {
    const body = { messages: [{ role: "system", content: "You name conversations." }, { role: "user", content: "hi there" }] };
    const parsed = openAiRequestToAgentJob({ ...base, headers: {}, body });
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    expect(parsed.request.job.session_id).not.toContain("/aux");
  });

  test("tool_choice is passed through untouched", () => {
    const choice = { type: "function", function: { name: "Read" } };
    const parsed = openAiRequestToAgentJob({
      ...base,
      headers: {},
      body: { messages: [{ role: "user", content: "x" }], tools: READ_TOOL, tool_choice: choice },
    });
    expect(parsed.ok && parsed.request.job.tool_choice).toEqual(choice);
  });
});

describe("Anthropic request to agent job", () => {
  const base = { jobId: JOB, loadedModelId: MODEL };

  test("system, tools, tool_choice and a tool_result turn reach the agent as chat messages", () => {
    const parsed = anthropicRequestToAgentJob({
      ...base,
      headers: { "x-api-key": "local", "anthropic-version": "2023-06-01", "x-claude-code-session-id": "cc-session-1" },
      body: RECORDED_ANTHROPIC_REQUEST,
    });
    expect(parsed.ok).toBe(true);
    if (!parsed.ok) return;
    const { job } = parsed.request;
    expect(job.messages).toEqual([
      { role: "system", content: "You are a coding assistant." },
      { role: "user", content: "Show me the config." },
      {
        role: "assistant",
        content: "Reading it.",
        tool_calls: [
          { id: "toolu_rec_1", type: "function", function: { name: "Read", arguments: '{"file_path":"/work/proj/config.json"}' } },
        ],
      },
      { role: "tool", content: '{"port":11500}', tool_call_id: "toolu_rec_1", name: "Read" },
      { role: "user", content: "Now explain it." },
    ]);
    expect((job.tools as Array<{ function: { name: string } }>).map((t) => t.function.name)).toEqual(["Bash", "Read"]);
    expect(job.tool_choice).toBe("auto");
    expect(job.max_tokens).toBe(4096);
    // Claude Code: no tool-avoidance retry in the agent, and no per-request effort.
    expect(job.skip_tool_avoidance).toBe(true);
    expect(job.reasoning_effort).toBeUndefined();
    // The client's session id, plus the conversation-branch suffix shared/session-id adds.
    expect(job.session_id!.startsWith("cc-session-1")).toBe(true);
    expect(parsed.request.sessionId).toBe(job.session_id!);
    expect(parsed.request.claudeCode).toBe(true);
    expect(parsed.request.stream).toBe(true);
    expect(parsed.request.requestedModel).toBe("claude-sonnet-4-5");
    expect(parsed.request.anthropic.allowedToolNames).toEqual(new Set(["read", "bash"]));
    expect(parsed.request.anthropic.maxOutputTokens).toBe(4096);
    const c = anthropicContextFor(parsed.request, MODEL, 7);
    expect(c).toMatchObject({ id: JOB, model: MODEL, created: 7, includeUsage: true, sessionId: parsed.request.sessionId, maxOutputTokens: 4096 });
  });

  test("a sidechain request gets its own session id", () => {
    const root = anthropicRequestToAgentJob({
      ...base,
      headers: { "x-claude-code-session-id": "cc-session-1" },
      body: RECORDED_ANTHROPIC_REQUEST,
    });
    const side = anthropicRequestToAgentJob({
      ...base,
      headers: { "x-claude-code-session-id": "cc-session-1", "x-claude-code-agent-id": "agent-7" },
      body: RECORDED_ANTHROPIC_REQUEST,
    });
    expect(root.ok && side.ok).toBe(true);
    if (!root.ok || !side.ok) return;
    expect(side.request.sessionId).not.toBe(root.request.sessionId);
    expect(side.request.sessionId.startsWith("cc-session-1")).toBe(true);
  });

  test("missing messages is a 400 in Anthropic shape", () => {
    const parsed = anthropicRequestToAgentJob({ ...base, headers: {}, body: { model: "x", max_tokens: 10 } });
    expect(parsed.ok).toBe(false);
    if (parsed.ok) return;
    expect(parsed.refusal.status).toBe(400);
    expect(parsed.refusal.body.type).toBe("error");
    expect((parsed.refusal.body.error as { type: string }).type).toBe("invalid_request_error");
  });

  test("count_tokens returns an estimate in the hosted shape", () => {
    const res = anthropicCountTokensResponse(RECORDED_ANTHROPIC_REQUEST);
    expect(res.type).toBe("message_count_tokens");
    expect(res.input_tokens).toBeGreaterThan(10);
  });
});
