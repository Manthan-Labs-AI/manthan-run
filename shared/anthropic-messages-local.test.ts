/**
 * The shared Anthropic translator with the open-source default (no-op outbound policy, default
 * model resolver): frame order for a recorded OpenAI stream, and the non-stream round trips.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import {
  DEFAULT_ANTHROPIC_MODEL_RESOLVER,
  OpenAiToAnthropicSse,
  anthropicRequestToOpenAi,
  getAnthropicModelResolver,
  openAiChatToAnthropicMessage,
  pushOpenAiSseBytes,
  setAnthropicModelResolver,
  type AnthropicMessagesRequest,
} from "./anthropic-messages";
import {
  NOOP_CLAUDE_OUTBOUND_POLICY,
  getClaudeOutboundPolicy,
  setClaudeOutboundPolicy,
} from "./anthropic-outbound-policy";
import {
  RECORDED_ALLOWED_TOOLS,
  RECORDED_ANTHROPIC_REQUEST,
  RECORDED_COMPLETION,
  RECORDED_MODEL,
  RECORDED_TEXT_STREAM,
  RECORDED_TOOL_STREAM,
  RECORDED_TRUNCATED_WRITE_STREAM,
  RECORDED_UNKNOWN_TOOL_STREAM,
  runRecordedStream,
} from "./testing/recorded-openai-stream";

type Frame = { event: string; data: Record<string, unknown> };

function parseFrames(frames: string[]): Frame[] {
  return frames.map((f) => {
    const event = /^event: (.+)$/m.exec(f)?.[1] ?? "";
    const data = JSON.parse(/^data: (.+)$/m.exec(f)?.[1] ?? "{}") as Record<string, unknown>;
    return { event, data };
  });
}

const allowed = new Set(RECORDED_ALLOWED_TOOLS);
const translator = () =>
  new OpenAiToAnthropicSse(RECORDED_MODEL, "msg_fixed", allowed, "sess-1", true, 4096);

// Another test file in the same process may have installed a gateway policy; this file states
// its own precondition and puts back whatever was there.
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

describe("no-op outbound policy", () => {
  test("blocks, defers and rewrites nothing", () => {
    const p = NOOP_CLAUDE_OUTBOUND_POLICY;
    expect(p.isBrokenTool("Write", '{"file_path":"/x","content":"cut', allowed)).toBeNull();
    expect(p.bashIsStatusEcho('{"command":"echo done"}')).toBe(false);
    expect(p.toolNameHasRepeatedFailure("Read", new Set(["read::x"]))).toBe(false);
    expect(p.shouldDeferTool("Grep", allowed)).toBe(false);
    expect(p.shadowedWebTools([{ name: "WebSearch" }, { name: "web_search" }]).size).toBe(0);
    const args = '{"pattern":"x","max_results":3}';
    expect(p.dropUnknownToolArgs("Grep", args, new Map([["grep", new Set(["pattern"])]]))).toBe(args);
    expect(p.blockedNotice("Bash", "mixed_chain")).toBe("Blocked Bash: mixed_chain");
  });
});

describe("OpenAiToAnthropicSse with the no-op policy", () => {
  test("thinking, text and a split tool call come out in Anthropic frame order", () => {
    const frames = parseFrames(runRecordedStream(translator(), RECORDED_TOOL_STREAM));
    const shape = frames.map((f) => {
      if (f.event === "content_block_start") {
        return `start:${(f.data.content_block as { type: string }).type}:${f.data.index}`;
      }
      if (f.event === "content_block_delta") {
        return `delta:${(f.data.delta as { type: string }).type}:${f.data.index}`;
      }
      if (f.event === "content_block_stop") return `stop:${f.data.index}`;
      return f.event;
    });
    expect(shape).toEqual([
      "message_start",
      "ping",
      "start:thinking:0",
      "delta:thinking_delta:0",
      "delta:thinking_delta:0",
      "stop:0",
      "start:text:1",
      "delta:text_delta:1",
      "delta:text_delta:1",
      "stop:1",
      "start:tool_use:2",
      "delta:input_json_delta:2",
      "delta:input_json_delta:2",
      "delta:input_json_delta:2",
      "stop:2",
      "message_delta",
      "message_stop",
    ]);

    const start = frames[0]!.data.message as Record<string, unknown>;
    expect(start.id).toBe("msg_fixed");
    expect(start.role).toBe("assistant");
    expect(start.model).toBe(RECORDED_MODEL);

    const thinking = frames
      .filter((f) => (f.data.delta as { type?: string } | undefined)?.type === "thinking_delta")
      .map((f) => (f.data.delta as { thinking: string }).thinking)
      .join("");
    expect(thinking).toBe("The user wants the file. I will read it.");
    const text = frames
      .filter((f) => (f.data.delta as { type?: string } | undefined)?.type === "text_delta")
      .map((f) => (f.data.delta as { text: string }).text)
      .join("");
    expect(text).toBe("Reading the config file now.");

    const toolStart = frames.find((f) => f.event === "content_block_start" && f.data.index === 2)!;
    expect(toolStart.data.content_block).toEqual({
      type: "tool_use",
      id: "call_rec_1",
      name: "Read",
      input: {},
    });
    const json = frames
      .filter((f) => (f.data.delta as { type?: string } | undefined)?.type === "input_json_delta")
      .map((f) => (f.data.delta as { partial_json: string }).partial_json)
      .join("");
    expect(JSON.parse(json)).toEqual({ file_path: "/work/proj/config.json" });

    const md = frames.find((f) => f.event === "message_delta")!;
    expect(md.data.delta).toEqual({ stop_reason: "tool_use", stop_sequence: null });
    expect(md.data.usage).toEqual({
      output_tokens: 48,
      input_tokens: 200,
      cache_read_input_tokens: 1000,
    });
  });

  test("a text-only stream ends with end_turn", () => {
    const frames = parseFrames(runRecordedStream(translator(), RECORDED_TEXT_STREAM));
    expect(frames.map((f) => f.event)).toEqual([
      "message_start",
      "ping",
      "content_block_start",
      "content_block_delta",
      "content_block_delta",
      "content_block_stop",
      "message_delta",
      "message_stop",
    ]);
    const md = frames.find((f) => f.event === "message_delta")!;
    expect((md.data.delta as { stop_reason: string }).stop_reason).toBe("end_turn");
  });

  test("stop_reason is tool_use whenever a tool_use block was emitted", () => {
    for (const lines of [RECORDED_UNKNOWN_TOOL_STREAM, RECORDED_TRUNCATED_WRITE_STREAM]) {
      const frames = parseFrames(runRecordedStream(translator(), lines));
      const toolBlocks = frames.filter(
        (f) =>
          f.event === "content_block_start" &&
          (f.data.content_block as { type: string }).type === "tool_use",
      );
      // The client judges the call: an unlisted tool and a cut body are both forwarded as sent.
      expect(toolBlocks.length).toBe(1);
      const md = frames.find((f) => f.event === "message_delta")!;
      expect((md.data.delta as { stop_reason: string }).stop_reason).toBe("tool_use");
    }
  });

  test("pushOpenAiSseBytes handles lines split across network chunks", () => {
    const wire = RECORDED_TOOL_STREAM.map((l) => `data: ${l}\n\n`).join("");
    const t = translator();
    const frames: string[] = [];
    let rest = "";
    for (let i = 0; i < wire.length; i += 37) {
      const r = pushOpenAiSseBytes(rest + wire.slice(i, i + 37), t);
      frames.push(...r.frames);
      rest = r.rest;
    }
    frames.push(...t.finish());
    expect(frames).toEqual(runRecordedStream(translator(), RECORDED_TOOL_STREAM));
  });
});

describe("non-stream translation with the no-op policy", () => {
  test("a tool turn that used the whole output budget reports max_tokens, as the stream does", () => {
    // RECORDED_COMPLETION spent 48 output tokens; a 48-token budget means it ran out.
    const msg = openAiChatToAnthropicMessage(RECORDED_COMPLETION, RECORDED_MODEL, allowed, "sess-1", true, {
      maxOutputTokens: 48,
    });
    expect(msg).toMatchObject({ content: expect.arrayContaining([expect.objectContaining({ type: "tool_use" })]) });
    expect(msg.stop_reason).toBe("max_tokens");
  });

  test("openAiChatToAnthropicMessage keeps thinking, text and the tool call", () => {
    const msg = openAiChatToAnthropicMessage(RECORDED_COMPLETION, RECORDED_MODEL, allowed, "sess-1", true, {
      maxOutputTokens: 4096,
    });
    expect(msg).toEqual({
      id: "msg_rec0001",
      type: "message",
      role: "assistant",
      model: RECORDED_MODEL,
      content: [
        { type: "thinking", thinking: "The user wants the file. I will read it." },
        { type: "text", text: "Reading the config file now." },
        {
          type: "tool_use",
          id: "call_rec_1",
          name: "Read",
          input: { file_path: "/work/proj/config.json" },
        },
      ],
      stop_reason: "tool_use",
      stop_sequence: null,
      usage: { input_tokens: 200, output_tokens: 48, cache_read_input_tokens: 1000 },
    });
  });

  test("anthropicRequestToOpenAi maps system, tools, tool_choice and a tool_result turn", () => {
    const out = anthropicRequestToOpenAi(RECORDED_ANTHROPIC_REQUEST as AnthropicMessagesRequest);
    // Default resolver: the id is kept as sent; the local server substitutes the loaded model.
    expect(out.model).toBe("claude-sonnet-4-5");
    expect("manthan_requested_model" in out).toBe(false);
    expect(out.messages).toEqual([
      { role: "system", content: "You are a coding assistant." },
      { role: "user", content: "Show me the config." },
      {
        role: "assistant",
        content: "Reading it.",
        tool_calls: [
          {
            id: "toolu_rec_1",
            type: "function",
            function: { name: "Read", arguments: '{"file_path":"/work/proj/config.json"}' },
          },
        ],
      },
      { role: "tool", tool_call_id: "toolu_rec_1", name: "Read", content: '{"port":11500}' },
      { role: "user", content: "Now explain it." },
    ]);
    expect(out.tools?.map((t) => t.function.name)).toEqual(["Read", "Bash"]);
    expect(out.tools?.[0]?.function.parameters).toEqual({
      type: "object",
      properties: { file_path: { type: "string" } },
      required: ["file_path"],
    });
    expect(out.tool_choice).toBe("auto");
    expect(out.max_tokens).toBe(4096);
    expect(out.stream).toBe(true);
  });

  test("a UI suffix on the model id is dropped by the default resolver", () => {
    const out = anthropicRequestToOpenAi({
      ...(RECORDED_ANTHROPIC_REQUEST as AnthropicMessagesRequest),
      model: "claude-opus-5[1m]",
    });
    expect(out.model).toBe("claude-opus-5");
  });
});
