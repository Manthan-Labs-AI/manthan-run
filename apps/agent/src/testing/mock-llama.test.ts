import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import {
  MOCK_REASONING,
  MOCK_TOOL_CALL,
  scenarioFromMessages,
  startMockLlama,
  type MockLlama,
} from "./mock-llama";

type Chunk = {
  choices?: Array<{ delta?: Record<string, unknown>; finish_reason?: string | null }>;
  usage?: Record<string, unknown>;
  timings?: Record<string, unknown>;
};

async function readSse(res: Response): Promise<{ chunks: Chunk[]; done: boolean }> {
  const text = await res.text();
  const chunks: Chunk[] = [];
  let done = false;
  for (const line of text.split("\n")) {
    if (!line.startsWith("data:")) continue;
    const payload = line.slice(5).trim();
    if (payload === "[DONE]") {
      done = true;
      continue;
    }
    chunks.push(JSON.parse(payload) as Chunk);
  }
  return { chunks, done };
}

function chat(mock: MockLlama, body: Record<string, unknown>, signal?: AbortSignal): Promise<Response> {
  return fetch(`${mock.url}/v1/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

const user = (content: string) => [{ role: "user", content }];

let mock: MockLlama;
beforeAll(async () => {
  mock = await startMockLlama({ modelId: "mock-a", nCtx: 4096, slots: 2, slowIntervalMs: 20, loadingResponses: 2 });
});
afterAll(async () => {
  await mock.stop();
});

describe("mock llama probes", () => {
  test("binds loopback on an ephemeral port", () => {
    expect(mock.url).toBe(`http://127.0.0.1:${mock.port}`);
    expect(mock.port).toBeGreaterThan(0);
  });

  test("health, models, props, slots", async () => {
    expect(await (await fetch(`${mock.url}/health`)).json()).toEqual({ status: "ok" });
    const models = (await (await fetch(`${mock.url}/v1/models`)).json()) as {
      data: Array<{ id: string }>;
      models: Array<{ name: string }>;
    };
    expect(models.data[0]!.id).toBe("mock-a");
    expect(models.models[0]!.name).toBe("mock-a");
    const props = (await (await fetch(`${mock.url}/props`)).json()) as {
      total_slots: number;
      default_generation_settings: { n_ctx: number };
      chat_template_caps: { supports_tools: boolean; supports_tool_calls: boolean };
    };
    expect(props.total_slots).toBe(2);
    expect(props.default_generation_settings.n_ctx).toBe(4096);
    expect(props.chat_template_caps).toEqual({ supports_tools: true, supports_tool_calls: true });
    const slots = (await (await fetch(`${mock.url}/slots`)).json()) as Array<{ id: number; is_processing: boolean }>;
    expect(slots.map((s) => s.id)).toEqual([0, 1]);
    expect(slots.every((s) => s.is_processing === false)).toBe(true);
  });

  test("apply-template renders messages and the tools branch; tokenize counts", async () => {
    const post = (path: string, body: unknown) =>
      fetch(`${mock.url}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    const plain = (await (await post("/apply-template", { messages: user("ping") })).json()) as { prompt: string };
    expect(plain.prompt).toContain("<|im_start|>user\nping<|im_end|>");
    expect(plain.prompt).not.toContain("<tools>");
    const withTools = (await (
      await post("/apply-template", {
        messages: user("x"),
        tools: [{ type: "function", function: { name: "list_files" } }],
      })
    ).json()) as { prompt: string };
    expect(withTools.prompt).toContain("list_files");
    const tok = (await (await post("/tokenize", { content: "12345678" })).json()) as { tokens: number[] };
    expect(tok.tokens.length).toBe(2);
  });

  test("slot actions answer in llama's shapes and unknown paths are 404", async () => {
    const act = async (id: number, action: string, body?: unknown) => {
      const res = await fetch(`${mock.url}/slots/${id}?action=${action}`, {
        method: "POST",
        headers: body ? { "Content-Type": "application/json" } : { "Content-Length": "0" },
        body: body ? JSON.stringify(body) : undefined,
      });
      return { status: res.status, body: (await res.json()) as Record<string, unknown> };
    };
    const save = await act(0, "save", { filename: "a.bin" });
    expect(save.status).toBe(200);
    expect(save.body.filename).toBe("a.bin");
    expect(typeof save.body.n_saved).toBe("number");
    const restore = await act(0, "restore", { filename: "a.bin" });
    expect(typeof restore.body.n_restored).toBe("number");
    const erase = await act(1, "erase");
    expect(erase.body).toEqual({ id_slot: 1, n_erased: 0 });
    expect((await act(0, "cancel")).status).toBe(200);
    expect((await act(9, "erase")).status).toBe(404);
    expect((await act(0, "bogus")).status).toBe(404);
    expect((await fetch(`${mock.url}/nope`)).status).toBe(404);
  });
});

describe("mock llama chat scenarios", () => {
  test("scenario marker is read from the last user message only", () => {
    expect(scenarioFromMessages(user("hello"))).toBe("content");
    expect(scenarioFromMessages(user("go [[mock:tool]]"))).toBe("tool");
    expect(
      scenarioFromMessages([
        { role: "user", content: "[[mock:slow]]" },
        { role: "assistant", content: "x" },
        { role: "user", content: [{ type: "text", text: "now [[mock:reasoning]]" }] },
      ]),
    ).toBe("reasoning");
    expect(
      scenarioFromMessages([
        { role: "user", content: "[[mock:overflow]]" },
        { role: "assistant", content: "x" },
        { role: "user", content: "plain" },
      ]),
    ).toBe("content");
  });

  test("plain content: non-stream smoke shape", async () => {
    const res = await chat(mock, {
      messages: user("Reply with exactly: OK"),
      stream: false,
      max_tokens: 8,
      temperature: 0,
      id_slot: 0,
      cache_prompt: false,
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      choices: Array<{ message: { content: string }; finish_reason: string }>;
      usage: { prompt_tokens: number; completion_tokens: number };
    };
    expect(body.choices[0]!.message.content).toBe("OK");
    expect(body.choices[0]!.finish_reason).toBe("stop");
    expect(body.usage.prompt_tokens).toBeGreaterThan(0);
    const logged = mock.requests.at(-1)!;
    expect(logged.body.id_slot).toBe(0);
    expect(logged.body.cache_prompt).toBe(false);
    expect(logged.stream).toBe(false);
  });

  test("plain content: stream ends with finish, usage chunk and [DONE]", async () => {
    const { chunks, done } = await readSse(await chat(mock, { messages: user("hi"), stream: true }));
    expect(done).toBe(true);
    const text = chunks.map((c) => c.choices?.[0]?.delta?.content ?? "").join("");
    expect(text).toBe("OK");
    const finish = chunks.find((c) => c.choices?.[0]?.finish_reason);
    expect(finish?.choices?.[0]?.finish_reason).toBe("stop");
    const last = chunks.at(-1)!;
    expect(last.choices).toEqual([]);
    expect(last.usage?.prompt_tokens).toBeGreaterThan(0);
    expect(last.timings?.predicted_n).toBe(1);
  });

  test("reasoning then content", async () => {
    const { chunks } = await readSse(await chat(mock, { messages: user("[[mock:reasoning]]"), stream: true }));
    const kinds = chunks
      .map((c) => c.choices?.[0]?.delta)
      .filter((d): d is Record<string, unknown> => !!d)
      .map((d) => (typeof d.reasoning_content === "string" ? "r" : typeof d.content === "string" ? "c" : "-"))
      .filter((k) => k !== "-");
    expect(kinds).toEqual(["r", "r", "c"]);
    const reasoning = chunks.map((c) => c.choices?.[0]?.delta?.reasoning_content ?? "").join("");
    expect(reasoning).toBe(MOCK_REASONING.join(""));
  });

  test("tool call arguments arrive split across deltas", async () => {
    const { chunks, done } = await readSse(await chat(mock, { messages: user("[[mock:tool]]"), stream: true }));
    expect(done).toBe(true);
    type TcDelta = { index: number; id?: string; function?: { name?: string; arguments?: string } };
    const deltas = chunks.flatMap((c) => (c.choices?.[0]?.delta?.tool_calls as TcDelta[] | undefined) ?? []);
    expect(deltas.length).toBe(1 + MOCK_TOOL_CALL.argumentChunks.length);
    expect(deltas[0]!.id).toBe(MOCK_TOOL_CALL.id);
    expect(deltas[0]!.function?.name).toBe(MOCK_TOOL_CALL.name);
    expect(deltas.slice(1).every((d) => d.id === undefined)).toBe(true);
    const args = deltas.map((d) => d.function?.arguments ?? "").join("");
    expect(JSON.parse(args)).toEqual({ file_path: "/tmp/mock.txt" });
    expect(chunks.find((c) => c.choices?.[0]?.finish_reason)?.choices?.[0]?.finish_reason).toBe("tool_calls");

    const nonStream = (await (await chat(mock, { messages: user("[[mock:tool]]"), stream: false })).json()) as {
      choices: Array<{ finish_reason: string; message: { tool_calls: Array<{ function: { arguments: string } }> } }>;
    };
    expect(nonStream.choices[0]!.finish_reason).toBe("tool_calls");
    expect(nonStream.choices[0]!.message.tool_calls[0]!.function.arguments).toBe('{"file_path":"/tmp/mock.txt"}');
  });

  test("loading: 503 with llama's body, then success", async () => {
    const body = { messages: user("[[mock:loading]]"), stream: true };
    const first = await chat(mock, body);
    expect(first.status).toBe(503);
    expect(/loading model|unavailable/i.test(await first.text())).toBe(true);
    expect((await chat(mock, body)).status).toBe(503);
    const third = await chat(mock, body);
    expect(third.status).toBe(200);
    expect((await readSse(third)).done).toBe(true);
  });

  test("overflow: 400 in llama-server's error shape", async () => {
    const res = await chat(mock, { messages: user("[[mock:overflow]]"), stream: true });
    expect(res.status).toBe(400);
    const text = await res.text();
    const body = JSON.parse(text) as { error: { type: string; n_ctx: number; n_prompt_tokens: number } };
    expect(body.error.type).toBe("exceed_context_size_error");
    expect(body.error.n_ctx).toBe(4096);
    expect(body.error.n_prompt_tokens).toBeGreaterThan(4096);
    // The agent's overflow test (apps/agent/src/index.ts isContextOverflow) keys on these words.
    expect(/exceed_context_size|exceeds the available context|n_prompt_tokens|n_ctx/.test(text)).toBe(true);
  });

  test("slow stream: an aborted client is logged and the slot is released", async () => {
    const ac = new AbortController();
    const res = await chat(mock, { messages: user("[[mock:slow]]"), stream: true, id_slot: 1 }, ac.signal);
    const reader = res.body!.getReader();
    await reader.read();
    const during = (await (await fetch(`${mock.url}/slots`)).json()) as Array<{ id: number; is_processing: boolean }>;
    expect(during.find((s) => s.id === 1)?.is_processing).toBe(true);
    const seq = mock.requests.at(-1)!.seq;
    ac.abort();
    await reader.cancel().catch(() => undefined);
    await mock.idle();
    const ev = mock.closed.find((c) => c.seq === seq);
    expect(ev).toBeDefined();
    expect(ev!.chunksSent).toBeLessThan(200);
    expect(mock.slots[1]!.is_processing).toBe(false);
  });

  test("an appended turn reuses the previous prompt as a cached prefix", async () => {
    const fresh = await startMockLlama();
    try {
      const turn1 = [
        { role: "system", content: "You are helpful. ".repeat(20) },
        { role: "user", content: "first question" },
      ];
      const r1 = (await (await chat(fresh, { messages: turn1, stream: false, id_slot: 0, cache_prompt: true })).json()) as {
        usage: { prompt_tokens: number; prompt_tokens_details: { cached_tokens: number } };
      };
      expect(r1.usage.prompt_tokens_details.cached_tokens).toBe(0);
      const turn2 = [...turn1, { role: "assistant", content: "OK" }, { role: "user", content: "second question" }];
      const r2 = (await (await chat(fresh, { messages: turn2, stream: false, id_slot: 0, cache_prompt: true })).json()) as {
        usage: { prompt_tokens: number; prompt_tokens_details: { cached_tokens: number } };
      };
      expect(r2.usage.prompt_tokens_details.cached_tokens).toBeGreaterThan(0);
      expect(r2.usage.prompt_tokens_details.cached_tokens).toBeGreaterThanOrEqual(r1.usage.prompt_tokens - 1);
      // The log lets a test assert a pure append on the bytes the engine received.
      const [a, b] = fresh.requests.map((r) => JSON.stringify(r.body.messages).slice(0, -1));
      expect(b!.startsWith(a!)).toBe(true);
      // cache_prompt:false reuses nothing.
      const r3 = (await (await chat(fresh, { messages: turn2, stream: false, id_slot: 0, cache_prompt: false })).json()) as {
        usage: { prompt_tokens_details: { cached_tokens: number } };
      };
      expect(r3.usage.prompt_tokens_details.cached_tokens).toBe(0);
      expect(fresh.calls.filter((c) => c.path === "/v1/chat/completions").length).toBe(3);
    } finally {
      await fresh.stop();
    }
  });

  test("health can report loading before it reports ready", async () => {
    const cold = await startMockLlama({ healthLoadingResponses: 1 });
    try {
      expect((await fetch(`${cold.url}/v1/models`)).status).toBe(503);
      expect((await fetch(`${cold.url}/health`)).status).toBe(200);
    } finally {
      await cold.stop();
    }
  });
});
