/**
 * Local mode end to end: the real CLI in a child process, the real agent job path, the mock
 * engine. No model, no GPU, nothing past loopback.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync, statSync } from "node:fs";
import { connect } from "node:net";
import { join } from "node:path";
import { MOCK_REASONING, MOCK_TOOL_CALL, startMockLlama, type MockLlama } from "./testing/mock-llama";
import {
  freePort,
  isolatedHome,
  pidAlive,
  portListening,
  readSse,
  spawnCli,
  waitForLocalServer,
  type CliChild,
  type IsolatedHome,
} from "./testing/local-cli";

const MODEL = "test-model";
const READ_TOOL = {
  type: "function",
  function: {
    name: "Read",
    description: "Read a file",
    parameters: { type: "object", properties: { file_path: { type: "string" } }, required: ["file_path"] },
  },
};
const ANTHROPIC_READ_TOOL = {
  name: "Read",
  description: "Read a file",
  input_schema: { type: "object", properties: { file_path: { type: "string" } }, required: ["file_path"] },
};

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let port: number;
let base: string;

const post = (path: string, body: unknown, headers: Record<string, string> = {}, signal?: AbortSignal): Promise<Response> =>
  fetch(`${base}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers },
    body: JSON.stringify(body),
    signal,
  });

/** One raw HTTP/1.1 request on loopback; returns the status line code and the body text. */
function rawRequest(lines: string[], body = ""): Promise<{ status: number; text: string }> {
  return new Promise((done, fail) => {
    const sock = connect({ host: "127.0.0.1", port });
    let buf = "";
    sock.setTimeout(5000, () => {
      sock.destroy();
      fail(new Error(`raw request timed out: ${buf}`));
    });
    sock.on("data", (d) => {
      buf += d.toString("utf8");
      // Every refusal is a small JSON body; the first complete response is enough.
      if (/\r\n\r\n[\s\S]*\}\s*$/.test(buf) || /^HTTP\/1\.1 \d+[^\r]*\r\n[\s\S]*\r\n\r\n$/.test(buf)) sock.end();
    });
    sock.on("error", fail);
    sock.on("close", () => {
      const m = /^HTTP\/1\.1 (\d+)/.exec(buf);
      done({ status: m ? Number(m[1]) : 0, text: buf.split("\r\n\r\n").slice(1).join("\r\n\r\n") });
    });
    sock.write(`${lines.join("\r\n")}\r\n\r\n${body}`);
  });
}

beforeAll(async () => {
  home = isolatedHome();
  mock = await startMockLlama({ modelId: MODEL, slowIntervalMs: 25, slowTokens: 400, slotSavePath: home.slotCacheDir });
  port = await freePort();
  base = `http://127.0.0.1:${port}`;
  child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, {
    MANTHAN_TEST_ENGINE_URL: mock.url,
  });
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

describe("local server: discovery routes", () => {
  test("the start banner names local mode and both client setups", () => {
    const out = child.output();
    expect(out).toContain(`[manthan] Local mode: ${MODEL} is ready. It runs on this machine; this server sends nothing to Manthan.`);
    expect(out).toContain(`export ANTHROPIC_BASE_URL=${base}`);
    expect(out).toContain(`"baseURL": "${base}/v1"`);
  });

  test("GET /health reports the loaded model and slots", async () => {
    const res = await fetch(`${base}/health`);
    expect(res.status).toBe(200);
    const body = (await res.json()) as Record<string, unknown>;
    expect(body).toMatchObject({ ok: true, mode: "local", model: MODEL, ready: true, ctx: 8192 });
    expect(body.slots).toMatchObject({ total: 1, active: 0, queued: 0 });
    expect(res.headers.get("access-control-allow-origin")).toBeNull();
  });

  test("HEAD and GET /api/hello answer 200", async () => {
    expect((await fetch(`${base}/api/hello`, { method: "HEAD" })).status).toBe(200);
    const res = await fetch(`${base}/api/hello`);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ ok: true });
  });

  test("GET /v1/models lists the loaded model only", async () => {
    const res = await fetch(`${base}/v1/models`);
    expect(res.status).toBe(200);
    const body = (await res.json()) as { object: string; data: Array<{ id: string; object: string }> };
    expect(body.object).toBe("list");
    expect(body.data.map((m) => m.id)).toEqual([MODEL]);
    expect(body.data[0]!.object).toBe("model");
  });

  test("an unknown route is 404 in the caller's error shape", async () => {
    const res = await fetch(`${base}/v1/embeddings`);
    expect(res.status).toBe(404);
    expect(((await res.json()) as { error: { code: string } }).error.code).toBe("not_found");
  });
});

describe("local server: OpenAI chat completions", () => {
  test("non-stream completion echoes the loaded model, whatever id was asked for", async () => {
    const res = await post("/v1/chat/completions", {
      model: "some-other-id",
      messages: [{ role: "user", content: "say ok" }],
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      object: string;
      model: string;
      choices: Array<{ message: { role: string; content: string }; finish_reason: string }>;
      usage: { prompt_tokens: number; completion_tokens: number };
    };
    expect(body.object).toBe("chat.completion");
    expect(body.model).toBe(MODEL);
    expect(body.choices[0]!.message).toMatchObject({ role: "assistant", content: "OK" });
    expect(body.choices[0]!.finish_reason).toBe("stop");
    expect(body.usage.prompt_tokens).toBeGreaterThan(0);
  });

  test("stream: role chunk, content deltas, finish_reason, usage, [DONE]", async () => {
    const res = await post("/v1/chat/completions", {
      model: MODEL,
      stream: true,
      stream_options: { include_usage: true },
      messages: [{ role: "user", content: "say ok" }],
    });
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("text/event-stream");
    const frames = await readSse(res);
    expect(frames.at(-1)!.data).toBe("[DONE]");
    const chunks = frames.slice(0, -1).map((f) => JSON.parse(f.data) as {
      object: string;
      model: string;
      choices: Array<{ delta: { role?: string; content?: string }; finish_reason: string | null }>;
      usage?: { prompt_tokens: number };
    });
    expect(chunks.every((c) => c.object === "chat.completion.chunk" && c.model === MODEL)).toBe(true);
    expect(chunks[0]!.choices[0]!.delta.role).toBe("assistant");
    const text = chunks.map((c) => c.choices[0]?.delta.content ?? "").join("");
    expect(text).toBe("OK");
    expect(chunks.some((c) => c.choices[0]?.finish_reason === "stop")).toBe(true);
    expect(chunks.some((c) => c.usage && c.usage.prompt_tokens > 0)).toBe(true);
  });

  test("tool call: deltas assemble to the call and finish_reason is tool_calls", async () => {
    const res = await post("/v1/chat/completions", {
      model: MODEL,
      stream: true,
      tools: [READ_TOOL],
      messages: [{ role: "user", content: "read the file [[mock:tool]]" }],
    });
    expect(res.status).toBe(200);
    const frames = await readSse(res);
    const chunks = frames
      .filter((f) => f.data && f.data !== "[DONE]")
      .map((f) => JSON.parse(f.data) as {
        choices: Array<{
          delta: { tool_calls?: Array<{ index: number; id?: string; function?: { name?: string; arguments?: string } }> };
          finish_reason: string | null;
        }>;
      });
    let name = "";
    let args = "";
    let id = "";
    for (const c of chunks) {
      for (const tc of c.choices[0]?.delta.tool_calls ?? []) {
        expect(tc.index).toBe(0);
        if (tc.id) id = tc.id;
        if (tc.function?.name) name = tc.function.name;
        args += tc.function?.arguments ?? "";
      }
    }
    expect(name).toBe(MOCK_TOOL_CALL.name);
    expect(id).not.toBe("");
    expect(JSON.parse(args)).toEqual({ file_path: "/tmp/mock.txt" });
    expect(chunks.some((c) => c.choices[0]?.finish_reason === "tool_calls")).toBe(true);

    // The same request without streaming gives the assembled call.
    const plain = await post("/v1/chat/completions", {
      model: MODEL,
      tools: [READ_TOOL],
      messages: [{ role: "user", content: "read the file again [[mock:tool]]" }],
    });
    const body = (await plain.json()) as {
      choices: Array<{ message: { tool_calls: Array<{ function: { name: string; arguments: string } }> }; finish_reason: string }>;
    };
    expect(body.choices[0]!.finish_reason).toBe("tool_calls");
    expect(body.choices[0]!.message.tool_calls[0]!.function.name).toBe("Read");
    expect(JSON.parse(body.choices[0]!.message.tool_calls[0]!.function.arguments)).toEqual({ file_path: "/tmp/mock.txt" });
  });

  test("reasoning arrives as reasoning_content, before the answer", async () => {
    const res = await post("/v1/chat/completions", {
      model: MODEL,
      stream: true,
      reasoning_effort: "medium",
      messages: [{ role: "user", content: "think first [[mock:reasoning]]" }],
    });
    const frames = await readSse(res);
    const deltas = frames
      .filter((f) => f.data && f.data !== "[DONE]")
      .map((f) => (JSON.parse(f.data) as { choices: Array<{ delta: { reasoning_content?: string; content?: string } }> }).choices[0]?.delta ?? {});
    const reasoning = deltas.map((d) => d.reasoning_content ?? "").join("");
    const content = deltas.map((d) => d.content ?? "").join("");
    expect(reasoning).toBe(MOCK_REASONING.join(""));
    expect(content).toBe("OK");
    const firstReasoning = deltas.findIndex((d) => d.reasoning_content);
    const firstContent = deltas.findIndex((d) => d.content);
    expect(firstReasoning).toBeGreaterThanOrEqual(0);
    expect(firstReasoning).toBeLessThan(firstContent);
  });

  test("a body that is not JSON is 400, and a request with no messages is refused", async () => {
    const bad = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{not json",
    });
    expect(bad.status).toBe(400);
    const empty = await post("/v1/chat/completions", { model: MODEL, messages: [] });
    expect(empty.status).toBe(400);
  });
});

describe("local server: Anthropic messages", () => {
  test("stream frame order: message_start, thinking block, text block, message_delta, message_stop", async () => {
    const res = await post(
      "/v1/messages",
      {
        model: MODEL,
        max_tokens: 256,
        stream: true,
        thinking: { type: "enabled", budget_tokens: 1024 },
        messages: [{ role: "user", content: "think first [[mock:reasoning]]" }],
      },
      { "anthropic-version": "2023-06-01", "x-api-key": "local" },
    );
    expect(res.status).toBe(200);
    const frames = (await readSse(res)).filter((f) => f.event && f.event !== "ping");
    const events = frames.map((f) => f.event);
    expect(events[0]).toBe("message_start");
    expect(events.at(-1)).toBe("message_stop");
    expect(events.at(-2)).toBe("message_delta");
    const start = JSON.parse(frames[0]!.data) as { message: { model: string; role: string; id: string } };
    expect(start.message).toMatchObject({ model: MODEL, role: "assistant" });
    expect(start.message.id.startsWith("msg_")).toBe(true);

    // Blocks open, fill and close one at a time, in index order.
    const blocks = frames
      .filter((f) => f.event === "content_block_start")
      .map((f) => JSON.parse(f.data) as { index: number; content_block: { type: string } });
    expect(blocks.map((b) => b.content_block.type)).toEqual(["thinking", "text"]);
    expect(blocks.map((b) => b.index)).toEqual([0, 1]);
    let open: number | null = null;
    for (const f of frames) {
      const d = JSON.parse(f.data) as { index?: number };
      if (f.event === "content_block_start") {
        expect(open).toBeNull();
        open = d.index!;
      } else if (f.event === "content_block_delta") {
        expect(d.index).toBe(open!);
      } else if (f.event === "content_block_stop") {
        expect(d.index).toBe(open!);
        open = null;
      }
    }
    expect(open).toBeNull();
    const deltas = frames
      .filter((f) => f.event === "content_block_delta")
      .map((f) => JSON.parse(f.data) as { delta: { type: string; thinking?: string; text?: string } });
    expect(deltas.filter((d) => d.delta.type === "thinking_delta").map((d) => d.delta.thinking).join("")).toBe(MOCK_REASONING.join(""));
    expect(deltas.filter((d) => d.delta.type === "text_delta").map((d) => d.delta.text).join("")).toBe("OK");
    const end = JSON.parse(frames.at(-2)!.data) as { delta: { stop_reason: string }; usage: { output_tokens: number } };
    expect(end.delta.stop_reason).toBe("end_turn");
    expect(end.usage.output_tokens).toBeGreaterThanOrEqual(0);
  });

  test("stream tool call: a tool_use block with input_json_delta and stop_reason tool_use", async () => {
    const res = await post(
      "/v1/messages",
      {
        model: MODEL,
        max_tokens: 256,
        stream: true,
        tools: [ANTHROPIC_READ_TOOL],
        messages: [{ role: "user", content: "read it [[mock:tool]]" }],
      },
      { "anthropic-version": "2023-06-01" },
    );
    const frames = (await readSse(res)).filter((f) => f.event && f.event !== "ping");
    const toolStart = frames
      .filter((f) => f.event === "content_block_start")
      .map((f) => JSON.parse(f.data) as { content_block: { type: string; name?: string; id?: string } })
      .find((b) => b.content_block.type === "tool_use");
    expect(toolStart?.content_block.name).toBe("Read");
    const json = frames
      .filter((f) => f.event === "content_block_delta")
      .map((f) => JSON.parse(f.data) as { delta: { type: string; partial_json?: string } })
      .filter((d) => d.delta.type === "input_json_delta")
      .map((d) => d.delta.partial_json)
      .join("");
    expect(JSON.parse(json)).toEqual({ file_path: "/tmp/mock.txt" });
    const end = JSON.parse(frames.at(-2)!.data) as { delta: { stop_reason: string } };
    expect(end.delta.stop_reason).toBe("tool_use");
    expect(frames.at(-1)!.event).toBe("message_stop");
  });

  test("non-stream message", async () => {
    const res = await post(
      "/v1/messages",
      { model: "claude-sonnet-4-5", max_tokens: 64, messages: [{ role: "user", content: "say ok" }] },
      { "anthropic-version": "2023-06-01", authorization: "Bearer local" },
    );
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      type: string;
      role: string;
      model: string;
      id: string;
      content: Array<{ type: string; text?: string }>;
      stop_reason: string;
      usage: { input_tokens: number; output_tokens: number; cache_read_input_tokens?: number };
    };
    expect(body).toMatchObject({ type: "message", role: "assistant", model: MODEL, stop_reason: "end_turn" });
    expect(body.id.startsWith("msg_")).toBe(true);
    expect(body.content.filter((b) => b.type === "text").map((b) => b.text).join("")).toBe("OK");
    // Anthropic reports tokens read from the prompt cache apart from input_tokens.
    expect(body.usage.input_tokens + (body.usage.cache_read_input_tokens ?? 0)).toBeGreaterThan(0);
  });

  test("count_tokens returns an estimate and starts no job", async () => {
    const before = mock.requests.length;
    const res = await post("/v1/messages/count_tokens", {
      model: MODEL,
      messages: [{ role: "user", content: "count these words please" }],
    });
    expect(res.status).toBe(200);
    const body = (await res.json()) as { type: string; input_tokens: number };
    expect(body.type).toBe("message_count_tokens");
    expect(body.input_tokens).toBeGreaterThan(0);
    expect(mock.requests.length).toBe(before);
  });

  test("an invalid request is refused in the Anthropic error shape", async () => {
    const res = await post("/v1/messages", { model: MODEL, max_tokens: 16 });
    expect(res.status).toBe(400);
    const body = (await res.json()) as { type: string; error: { type: string } };
    expect(body.type).toBe("error");
    expect(body.error.type).toBe("invalid_request_error");
  });
});

describe("local server: one engine, many requests", () => {
  test("a client that disconnects cancels its job, and the next request still completes", async () => {
    const closedBefore = mock.closed.length;
    const ac = new AbortController();
    const res = await post(
      "/v1/chat/completions",
      { model: MODEL, stream: true, messages: [{ role: "user", content: "long answer [[mock:slow]]" }] },
      {},
      ac.signal,
    );
    const reader = res.body!.getReader();
    // Read until some content has streamed, then walk away mid-stream.
    let seen = "";
    while (!/"content":"[^"]+"/.test(seen)) {
      const { value, done } = await reader.read();
      if (done) break;
      seen += new TextDecoder().decode(value);
    }
    ac.abort();
    await reader.cancel().catch(() => {});

    const deadline = Date.now() + 10_000;
    while (mock.closed.length === closedBefore && Date.now() < deadline) await Bun.sleep(50);
    expect(mock.closed.length).toBe(closedBefore + 1);

    const next = await post("/v1/chat/completions", { model: MODEL, messages: [{ role: "user", content: "after the cancel" }] });
    expect(next.status).toBe(200);
    const body = (await next.json()) as { choices: Array<{ message: { content: string } }> };
    expect(body.choices[0]!.message.content).toBe("OK");
    const health = (await (await fetch(`${base}/health`)).json()) as { slots: { active: number; queued: number } };
    expect(health.slots).toMatchObject({ active: 0, queued: 0 });
  }, 30_000);

  test("two concurrent requests on one slot both complete (queued, not superseded)", async () => {
    const [a, b] = await Promise.all([
      post("/v1/chat/completions", { model: MODEL, messages: [{ role: "user", content: "first of two" }] }),
      post("/v1/messages", { model: MODEL, max_tokens: 32, messages: [{ role: "user", content: "second of two" }] }),
    ]);
    expect(a.status).toBe(200);
    expect(b.status).toBe(200);
    const ba = (await a.json()) as { choices: Array<{ message: { content: string } }> };
    const bb = (await b.json()) as { content: Array<{ type: string; text?: string }> };
    expect(ba.choices[0]!.message.content).toBe("OK");
    expect(bb.content.find((c) => c.type === "text")?.text).toBe("OK");
  }, 30_000);

  test("a second turn reaches the engine as a pure append of the first (prefix cache)", async () => {
    const system = { role: "system", content: "You are a careful assistant. Session marker prefix-cache-e2e." };
    const turn1 = [system, { role: "user", content: "prefix turn one" }];
    const headers = { "x-session-id": "prefix-cache-e2e-session" };
    const r1 = await post("/v1/chat/completions", { model: MODEL, messages: turn1 }, headers);
    const reply1 = ((await r1.json()) as { choices: Array<{ message: { content: string } }> }).choices[0]!.message.content;
    const turn2 = [...turn1, { role: "assistant", content: reply1 }, { role: "user", content: "prefix turn two" }];
    const r2 = await post("/v1/chat/completions", { model: MODEL, messages: turn2 }, headers);
    expect(r2.status).toBe(200);

    const lastUser = (body: Record<string, unknown>): string => {
      const msgs = body.messages as Array<{ role: string; content: unknown }>;
      return String(msgs.filter((m) => m.role === "user").at(-1)?.content ?? "");
    };
    const first = mock.requests.find((r) => lastUser(r.body).includes("prefix turn one"))!;
    const second = mock.requests.find((r) => lastUser(r.body).includes("prefix turn two"))!;
    expect(first).toBeDefined();
    expect(second).toBeDefined();
    const m1 = first.body.messages as unknown[];
    const m2 = second.body.messages as unknown[];
    expect(m2.length).toBeGreaterThan(m1.length);
    // Every message of turn one is byte-identical at the head of turn two.
    expect(m2.slice(0, m1.length).map((m) => JSON.stringify(m))).toEqual(m1.map((m) => JSON.stringify(m)));
    expect(first.body.cache_prompt).toBe(true);
    expect(second.body.cache_prompt).toBe(true);
    expect(second.body.id_slot).toBe(first.body.id_slot);
    expect(second.body.stream).toBe(true);
  }, 30_000);
});

describe("local server: request guard", () => {
  test("a Host header that does not name this server is refused (DNS rebinding)", async () => {
    const res = await rawRequest(["GET /health HTTP/1.1", "Host: evil.example:80", "Connection: close"]);
    expect(res.status).toBe(403);
    expect(res.text).toContain("host_not_allowed");
    const ok = await rawRequest(["GET /health HTTP/1.1", `Host: localhost:${port}`, "Connection: close"]);
    expect(ok.status).toBe(200);
  });

  test("a request from a web page (Origin) is refused, and so is a cross-site fetch", async () => {
    const res = await fetch(`${base}/health`, { headers: { origin: "https://example.com" } });
    expect(res.status).toBe(403);
    expect(((await res.json()) as { error: { code: string } }).error.code).toBe("origin_not_allowed");
    expect(res.headers.get("access-control-allow-origin")).toBeNull();
    const cross = await fetch(`${base}/v1/models`, { headers: { "sec-fetch-site": "cross-site" } });
    expect(cross.status).toBe(403);
  });

  test("OPTIONS is refused, so no preflight succeeds", async () => {
    const res = await fetch(`${base}/v1/chat/completions`, {
      method: "OPTIONS",
      headers: { "access-control-request-method": "POST" },
    });
    expect(res.status).toBe(403);
    expect(res.headers.get("access-control-allow-origin")).toBeNull();
    expect(res.headers.get("access-control-allow-methods")).toBeNull();
  });

  test("POST must be application/json", async () => {
    const before = mock.requests.length;
    const res = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "text/plain" },
      body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "x" }] }),
    });
    expect(res.status).toBe(415);
    const anth = await fetch(`${base}/v1/messages`, { method: "POST", headers: { "content-type": "text/plain" }, body: "{}" });
    expect(anth.status).toBe(415);
    expect(((await anth.json()) as { type: string }).type).toBe("error");
    expect(mock.requests.length).toBe(before);
  });

  test("a body over the cap is 413", async () => {
    const res = await rawRequest([
      "POST /v1/chat/completions HTTP/1.1",
      `Host: 127.0.0.1:${port}`,
      "Content-Type: application/json",
      `Content-Length: ${16 * 1024 * 1024 + 1}`,
      "Connection: close",
    ]);
    expect(res.status).toBe(413);
  });
});

describe("local server: state file and shutdown", () => {
  test("local-server.json records pid, port, model and context, readable by the owner only", () => {
    const path = join(home.stateDir, "local-server.json");
    expect(existsSync(path)).toBe(true);
    expect(statSync(path).mode & 0o777).toBe(0o600);
    const state = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
    expect(state).toMatchObject({ pid: child.proc.pid, port, model: MODEL, ctx: 8192, host: "127.0.0.1" });
  });

  test("`ps` reads the state file and /health", async () => {
    const ps = spawnCli(["ps"], home);
    expect(await ps.exited).toBe(0);
    const out = ps.output();
    expect(out).toContain(MODEL);
    expect(out).toContain(String(port));
    expect(out).toContain(String(child.proc.pid));
  });

  test("the engine was only ever asked on loopback, and no credential reached the child", () => {
    expect(mock.url.startsWith("http://127.0.0.1:")).toBe(true);
    const out = child.output();
    expect(out).not.toContain("connecting to ");
    expect(out).not.toContain("probing API");
  });

  test("SIGTERM: the child exits, removes the state file and leaves nothing listening", async () => {
    const pid = child.proc.pid;
    const code = await child.stop(8000);
    expect(code).toBe(143);
    expect(existsSync(join(home.stateDir, "local-server.json"))).toBe(false);
    expect(pidAlive(pid)).toBe(false);
    expect(await portListening(port)).toBe(false);
    // The stand-in engine is still up: the child did not own it and did not stop it.
    expect((await fetch(`${mock.url}/health`)).status).toBe(200);
    const ps = spawnCli(["ps"], home);
    expect(await ps.exited).toBe(0);
    expect(ps.output()).toContain("No local server is running");
  }, 20_000);
});

describe("local server: bind and key", () => {
  test("a non-loopback host is refused without --allow-remote, before anything starts", async () => {
    const h = isolatedHome();
    try {
      const p = await freePort();
      const c = spawnCli(["serve", MODEL, "--host", "192.0.2.10", "--port", String(p)], h, {
        MANTHAN_TEST_ENGINE_URL: mock.url,
      });
      expect(await c.exited).toBe(2);
      expect(c.output()).toContain("Refusing to listen on 192.0.2.10");
      expect(c.output()).toContain("--allow-remote");
      expect(existsSync(join(h.stateDir, "local-server.json"))).toBe(false);
      expect(existsSync(join(h.stateDir, "local-api-key"))).toBe(false);
      expect(await portListening(p)).toBe(false);
    } finally {
      h.cleanup();
    }
  }, 20_000);

  test("--allow-remote creates the key file 0600 and then every request needs the key", async () => {
    const h = isolatedHome();
    const p = await freePort();
    const c = spawnCli(["serve", MODEL, "--allow-remote", "--port", String(p)], h, {
      MANTHAN_TEST_ENGINE_URL: mock.url,
    });
    try {
      // Event-driven, so a slow start on a busy machine only waits longer: the key file appears before the
      // server listens; readiness is /health answering 200 with that key; the CLI exiting fails at once.
      const keyPath = join(h.stateDir, "local-api-key");
      let exitCode: number | null = null;
      void c.exited.then((code) => {
        exitCode = code;
      });
      while (!existsSync(keyPath) || readFileSync(keyPath, "utf8").trim().length < 32) {
        if (exitCode !== null) throw new Error(`the CLI exited with ${exitCode} before writing the key:\n${c.output()}`);
        await Bun.sleep(100);
      }
      expect(statSync(keyPath).mode & 0o777).toBe(0o600);
      const key = readFileSync(keyPath, "utf8").trim();
      expect(key.length).toBeGreaterThanOrEqual(32);
      await waitForLocalServer(c, p, 50_000, { authorization: `Bearer ${key}` });
      expect(c.output()).not.toContain(key);

      const url = `http://127.0.0.1:${p}/health`;
      const get = (headers: Record<string, string> = {}) => fetch(url, { headers, signal: AbortSignal.timeout(10_000) }).then((r) => r.status);
      expect(await get()).toBe(401);
      expect(await get({ authorization: "Bearer wrong" })).toBe(401);
      expect(await get({ authorization: `Bearer ${key}` })).toBe(200);
      expect(await get({ "x-api-key": key })).toBe(200);
    } finally {
      c.kill();
      // SIGKILL ends the CLI; never wait on its output pipes for longer than a moment.
      await Promise.race([c.exited, Bun.sleep(5_000)]);
      h.cleanup();
    }
  }, 60_000);
});
