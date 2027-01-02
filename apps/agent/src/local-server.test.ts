/**
 * The local server in process, with a scripted job handler in place of the agent: admission and
 * 429, keep-alive, a stalled client, the mode guard, the state file. No engine, loopback only.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { AgentJob } from "../../../shared/agent-job";
import { getAgentTransport, sendAgentFrame, setAgentTransport, type AgentTransport } from "./job-transport";
import {
  formatLocalBanner,
  LocalBindError,
  localBaseUrl,
  readLocalServerState,
  removeLocalServerState,
  resolveLocalServerOptions,
  SseChannel,
  startLocalServer,
  writeLocalServerState,
  type LocalServerHandle,
} from "./local-server";

const MODEL = "unit-model";

function freePort(): Promise<number> {
  return new Promise((done, fail) => {
    const srv = createServer();
    srv.once("error", fail);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => done(port));
    });
  });
}

type Script = (job: AgentJob, ctl: { cancelled: () => boolean }) => Promise<void>;

/** A job handler that reports through the installed transport, as the agent's does. */
function scripted(script: Script) {
  const cancelled = new Set<string>();
  const started: string[] = [];
  return {
    started,
    cancelled,
    handleJob: async (job: AgentJob): Promise<void> => {
      started.push(job.id);
      await script(job, { cancelled: () => cancelled.has(job.id) });
    },
    cancelJob: (jobId: string): void => {
      cancelled.add(jobId);
    },
  };
}

const result = (jobId: string, content = "done") =>
  sendAgentFrame({
    type: "job_result",
    jobId,
    content,
    finish_reason: "stop",
    stop_sequence: null,
    tokensIn: 3,
    tokensOut: 1,
  });

let handle: LocalServerHandle | null = null;
let dir = "";
const savedMode = process.env.MANTHAN_MODE;
const savedTransport: AgentTransport | undefined = getAgentTransport();

async function start(
  script: Script,
  extra: Partial<Parameters<typeof startLocalServer>[0]> = {},
): Promise<{ base: string; port: number; agent: ReturnType<typeof scripted>; statePath: string }> {
  process.env.MANTHAN_MODE = "local";
  dir = mkdtempSync(join(tmpdir(), "manthan-local-unit-"));
  const port = await freePort();
  const agent = scripted(script);
  const statePath = join(dir, "local-server.json");
  handle = startLocalServer({
    hostname: "127.0.0.1",
    port,
    remote: false,
    apiKey: null,
    corsOrigins: [],
    handleJob: agent.handleJob,
    cancelJob: agent.cancelJob,
    parallelSlots: () => 1,
    modelId: () => MODEL,
    isReady: () => true,
    contextTokens: () => 4096,
    statePath,
    banner: false,
    ...extra,
  });
  return { base: `http://127.0.0.1:${port}`, port, agent, statePath };
}

afterEach(() => {
  handle?.stop();
  handle = null;
  if (dir) rmSync(dir, { recursive: true, force: true });
  dir = "";
  if (savedMode === undefined) delete process.env.MANTHAN_MODE;
  else process.env.MANTHAN_MODE = savedMode;
  if (savedTransport) setAgentTransport(savedTransport);
});

const chat = (base: string, body: Record<string, unknown>, signal?: AbortSignal): Promise<Response> =>
  fetch(`${base}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "hi" }], ...body }),
    signal,
  });

describe("startLocalServer: mode guard", () => {
  test("throws unless MANTHAN_MODE is local, and listens on nothing", async () => {
    const port = await freePort();
    for (const mode of [undefined, "connected", "LOCALHOST", ""]) {
      if (mode === undefined) delete process.env.MANTHAN_MODE;
      else process.env.MANTHAN_MODE = mode;
      expect(() =>
        startLocalServer({
          hostname: "127.0.0.1",
          port,
          remote: false,
          apiKey: null,
          corsOrigins: [],
          handleJob: async () => {},
          cancelJob: () => {},
          parallelSlots: () => 1,
          modelId: () => MODEL,
          isReady: () => true,
          contextTokens: () => null,
          banner: false,
        }),
      ).toThrow(/only runs in local mode/);
    }
    await expect(fetch(`http://127.0.0.1:${port}/health`)).rejects.toBeDefined();
  });

  test("a non-loopback bind is refused even when called directly", () => {
    process.env.MANTHAN_MODE = "local";
    expect(() =>
      startLocalServer({
        hostname: "192.0.2.7",
        port: 11500,
        remote: false,
        apiKey: null,
        corsOrigins: [],
        handleJob: async () => {},
        cancelJob: () => {},
        parallelSlots: () => 1,
        modelId: () => MODEL,
        isReady: () => true,
        contextTokens: () => null,
        banner: false,
      }),
    ).toThrow(LocalBindError);
  });
});

describe("startLocalServer: jobs", () => {
  test("installs the local broker as the transport and answers a completion", async () => {
    const { base } = await start(async (job) => {
      sendAgentFrame({ type: "job_token", jobId: job.id, at: Date.now(), delta: { content: "done" } });
      result(job.id);
    });
    expect(getAgentTransport()?.kind).toBe("local");
    const res = await chat(base, {});
    expect(res.status).toBe(200);
    const body = (await res.json()) as { model: string; choices: Array<{ message: { content: string } }> };
    expect(body.model).toBe(MODEL);
    expect(body.choices[0]!.message.content).toBe("done");
  });

  test("an internal preset id stays inside: clients see the catalog id the user selected, and either id is accepted", async () => {
    // RC8 Qwen3.6 35B-A3B UD-IQ3_XXS: health, /v1/models, the banner and the snippets said
    // `qwen3.6-35b-a3b-iq3` while the user typed `qwen3.6-35b-a3b`.
    const { base, statePath } = await start(
      async (job) => {
        result(job.id);
      },
      { modelId: () => "qwen3.6-35b-a3b-iq3", publicModelId: () => "qwen3.6-35b-a3b" },
    );
    const health = (await (await fetch(`${base}/health`)).json()) as { model: string };
    expect(health.model).toBe("qwen3.6-35b-a3b");
    const models = (await (await fetch(`${base}/v1/models`)).json()) as { data: Array<{ id: string }> };
    expect(models.data.map((m) => m.id)).toEqual(["qwen3.6-35b-a3b"]);
    expect(readLocalServerState(statePath)?.model).toBe("qwen3.6-35b-a3b");
    for (const asked of ["qwen3.6-35b-a3b", "qwen3.6-35b-a3b-iq3"]) {
      const res = await chat(base, { model: asked });
      expect(res.status).toBe(200);
      expect(((await res.json()) as { model: string }).model).toBe("qwen3.6-35b-a3b");
      const msg = await fetch(`${base}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json", "anthropic-version": "2023-06-01" },
        body: JSON.stringify({ model: asked, max_tokens: 16, messages: [{ role: "user", content: "hi" }] }),
      });
      expect(msg.status).toBe(200);
      expect(((await msg.json()) as { model: string }).model).toBe("qwen3.6-35b-a3b");
    }
  });

  test("the job carries the client's messages, tools and session to the handler", async () => {
    const seen: AgentJob[] = [];
    const { base } = await start(async (job) => {
      seen.push(job);
      result(job.id);
    });
    await chat(base, {
      messages: [
        { role: "system", content: "sys" },
        { role: "user", content: "hello" },
      ],
      tools: [{ type: "function", function: { name: "Read", parameters: { type: "object", properties: {} } } }],
      temperature: 0.2,
      max_tokens: 99,
    });
    expect(seen).toHaveLength(1);
    expect(seen[0]!.messages.map((m) => m.role)).toEqual(["system", "user"]);
    expect(seen[0]!.temperature).toBe(0.2);
    expect(seen[0]!.max_tokens).toBe(99);
    expect(Array.isArray(seen[0]!.tools)).toBe(true);
    expect(typeof seen[0]!.session_id).toBe("string");
  });

  test("queue overflow is 429 with retry-after, in each surface's error shape", async () => {
    const release: Array<() => void> = [];
    const { base, agent } = await start(
      (job) =>
        new Promise<void>((resolve) => {
          release.push(() => {
            result(job.id);
            resolve();
          });
        }),
      { maxQueued: 1 },
    );
    const running = chat(base, {});
    while (agent.started.length < 1) await Bun.sleep(5);
    const queued = chat(base, {});
    while (handle!.broker.stats().queued < 1) await Bun.sleep(5);

    const full = await chat(base, {});
    expect(full.status).toBe(429);
    expect(full.headers.get("retry-after")).toBe("5");
    expect(((await full.json()) as { error: { code: string } }).error.code).toBe("local_queue_full");

    const fullStream = await chat(base, { stream: true });
    expect(fullStream.status).toBe(429);
    expect(fullStream.headers.get("content-type")).toContain("application/json");

    const anth = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: MODEL, max_tokens: 8, messages: [{ role: "user", content: "hi" }] }),
    });
    expect(anth.status).toBe(429);
    expect(anth.headers.get("retry-after")).toBe("5");
    const anthBody = (await anth.json()) as { type: string; error: { type: string } };
    expect(anthBody.type).toBe("error");
    expect(anthBody.error.type).toBe("rate_limit_error");

    // Only the first job started; the queued one runs after it, in order.
    expect(agent.started).toHaveLength(1);
    release.shift()!();
    expect((await running).status).toBe(200);
    while (release.length < 1) await Bun.sleep(5);
    release.shift()!();
    expect((await queued).status).toBe(200);
    expect(agent.started).toHaveLength(2);
  });

  test("an engine capacity refusal is 429 (OpenAI) or 529 overloaded (Anthropic) with retry-after, never 500", async () => {
    const { base } = await start(async (job) => {
      sendAgentFrame({ type: "job_failed", jobId: job.id, error: "at capacity (2 parallel slots)" });
    });
    const oai = await chat(base, {});
    expect(oai.status).toBe(429);
    expect(oai.headers.get("retry-after")).toBe("5");
    expect(((await oai.json()) as { error: { type: string; code: string } }).error).toMatchObject({
      type: "rate_limit_error",
      code: "local_capacity",
    });
    const anth = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: MODEL, max_tokens: 8, messages: [{ role: "user", content: "hi" }] }),
    });
    expect(anth.status).toBe(529);
    expect(anth.headers.get("retry-after")).toBe("5");
    expect(((await anth.json()) as { type: string; error: { type: string } }).error.type).toBe("overloaded_error");
  });

  test("keep-alive: an SSE comment for OpenAI and a ping for Anthropic while the job is silent", async () => {
    const { base } = await start(
      async (job) => {
        await Bun.sleep(700);
        sendAgentFrame({ type: "job_token", jobId: job.id, at: Date.now(), delta: { content: "late" } });
        result(job.id, "late");
      },
      { keepAliveMs: 250 },
    );
    const openai = await (await chat(base, { stream: true })).text();
    expect(openai).toContain(": keep-alive\n\n");
    expect(openai.trimEnd().endsWith("data: [DONE]")).toBe(true);
    expect(openai.indexOf(": keep-alive")).toBeLessThan(openai.indexOf('"content":"late"'));

    const anth = await (
      await fetch(`${base}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: MODEL, max_tokens: 8, stream: true, messages: [{ role: "user", content: "hi" }] }),
      })
    ).text();
    // One ping comes with message_start; the keep-alive adds at least one more.
    expect(anth.split("event: ping").length - 1).toBeGreaterThanOrEqual(2);
    expect(anth).toContain("event: message_stop");
  });

  test("a request while the model is not ready is 503 and starts no job", async () => {
    let ready = false;
    const { base, agent } = await start(async (job) => result(job.id), { isReady: () => ready });
    const res = await chat(base, {});
    expect(res.status).toBe(503);
    expect(res.headers.get("retry-after")).toBe("5");
    expect(agent.started).toHaveLength(0);
    expect(((await (await fetch(`${base}/health`)).json()) as { ready: boolean }).ready).toBe(false);
    ready = true;
    expect((await chat(base, {})).status).toBe(200);
  });

  test("an allowed origin gets its header back; any other origin gets none", async () => {
    const { base } = await start(async (job) => result(job.id), { corsOrigins: ["http://localhost:5173"] });
    const ok = await fetch(`${base}/health`, { headers: { origin: "http://localhost:5173" } });
    expect(ok.status).toBe(200);
    expect(ok.headers.get("access-control-allow-origin")).toBe("http://localhost:5173");
    const no = await fetch(`${base}/health`, { headers: { origin: "http://localhost:9999" } });
    expect(no.status).toBe(403);
    expect(no.headers.get("access-control-allow-origin")).toBeNull();
  });
});

describe("local server state file", () => {
  test("written 0600 on start, removed on stop, and only by the process that wrote it", async () => {
    const { statePath, port } = await start(async (job) => result(job.id));
    expect(statSync(statePath).mode & 0o777).toBe(0o600);
    expect(readLocalServerState(statePath)).toMatchObject({ pid: process.pid, port, model: MODEL, ctx: 4096 });
    handle!.stop();
    expect(existsSync(statePath)).toBe(false);

    writeLocalServerState(statePath, { pid: 1, port: 1, host: "127.0.0.1", model: "other", ctx: null, startedAt: "" });
    removeLocalServerState(statePath);
    expect(existsSync(statePath)).toBe(true);
    removeLocalServerState(statePath, 1);
    expect(existsSync(statePath)).toBe(false);
  });

  test("a damaged state file reads as no server", () => {
    const d = mkdtempSync(join(tmpdir(), "manthan-local-unit-"));
    try {
      const p = join(d, "local-server.json");
      writeFileSync(p, "{not json");
      expect(readLocalServerState(p)).toBeNull();
      writeFileSync(p, JSON.stringify({ pid: "x" }));
      expect(readLocalServerState(p)).toBeNull();
    } finally {
      rmSync(d, { recursive: true, force: true });
    }
  });
});

describe("resolveLocalServerOptions", () => {
  test("defaults to loopback 11500 with no key and creates no key file", () => {
    const d = mkdtempSync(join(tmpdir(), "manthan-local-unit-"));
    try {
      const o = resolveLocalServerOptions({ MANTHAN_STATE_DIR: d });
      expect(o).toEqual({ hostname: "127.0.0.1", port: 11500, remote: false, apiKey: null, corsOrigins: [] });
      expect(existsSync(join(d, "local-api-key"))).toBe(false);
    } finally {
      rmSync(d, { recursive: true, force: true });
    }
  });

  test("a non-loopback host needs the flag; with it, a key is generated 0600", () => {
    const d = mkdtempSync(join(tmpdir(), "manthan-local-unit-"));
    try {
      expect(() => resolveLocalServerOptions({ MANTHAN_STATE_DIR: d, MANTHAN_SERVE_HOST: "192.0.2.7" })).toThrow(LocalBindError);
      expect(existsSync(join(d, "local-api-key"))).toBe(false);
      const o = resolveLocalServerOptions({
        MANTHAN_STATE_DIR: d,
        MANTHAN_SERVE_HOST: "192.0.2.7",
        MANTHAN_SERVE_ALLOW_REMOTE: "1",
        MANTHAN_SERVE_PORT: "8123",
        MANTHAN_SERVE_CORS_ORIGINS: "http://a.test, http://b.test",
      });
      expect(o.remote).toBe(true);
      expect(o.port).toBe(8123);
      expect(o.corsOrigins).toEqual(["http://a.test", "http://b.test"]);
      expect(statSync(join(d, "local-api-key")).mode & 0o777).toBe(0o600);
      expect(o.apiKey).toBe(readFileSync(join(d, "local-api-key"), "utf8").trim());
    } finally {
      rmSync(d, { recursive: true, force: true });
    }
  });

  test("an invalid port is refused", () => {
    expect(() => resolveLocalServerOptions({ MANTHAN_SERVE_PORT: "99999" })).toThrow(LocalBindError);
    expect(() => resolveLocalServerOptions({ MANTHAN_SERVE_PORT: "abc" })).toThrow(LocalBindError);
  });
});

describe("SseChannel", () => {
  test("frames are read in order and the stream ends after close", async () => {
    const ch = new SseChannel({ onStall: () => {}, onCancel: () => {} });
    ch.write("a");
    ch.write("b");
    ch.close();
    ch.write("ignored");
    expect(await new Response(ch.stream).text()).toBe("ab");
  });

  test("onStall fires once when unread bytes pass the cap", () => {
    let stalls = 0;
    const ch = new SseChannel({ onStall: () => stalls++, onCancel: () => {}, maxBufferedBytes: 10 });
    ch.write("12345");
    expect(stalls).toBe(0);
    ch.write("1234567");
    ch.write("more");
    expect(stalls).toBe(1);
    expect(ch.bufferedBytes).toBe(16);
  });

  test("a reader that cancels reports it and drops the queue", async () => {
    let cancels = 0;
    const ch = new SseChannel({ onStall: () => {}, onCancel: () => cancels++ });
    ch.write("queued");
    await ch.stream.cancel();
    expect(cancels).toBe(1);
    expect(ch.closed).toBe(true);
    expect(ch.bufferedBytes).toBe(0);
  });
});

describe("banner", () => {
  test("the Claude Code block does not make Claude Code change a saved opus model, with or without a known context", () => {
    for (const ctx of [65_536, null]) {
      const text = formatLocalBanner({ baseUrl: "http://127.0.0.1:11500", model: "m1", ctx, keyRequired: false });
      expect(text).toContain("ANTHROPIC_DEFAULT_OPUS_MODEL=m1");
      expect(text).toContain(`export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_1M_CONTEXT=1${ctx ? " CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536" : ""}\n`);
    }
  });

  test("the Claude Code block turns off every cloud-provider switch, from the shell and from settings files", () => {
    const text = formatLocalBanner({ baseUrl: "http://127.0.0.1:11500", model: "m1", ctx: null, keyRequired: false });
    expect(text).toContain("  unset CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY CLAUDE_CODE_USE_MANTLE CLAUDE_CODE_USE_ANTHROPIC_AWS CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD\n  export CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST=1\n");
  });

  test("the public Claude Code guide shows the same block serve prints", () => {
    // The guide is docs/ in the public repository and oss/public/docs/ here.
    const guide = [join(import.meta.dir, "../../../docs/guides/clients/claude-code.md"), join(import.meta.dir, "../../../oss/public/docs/guides/clients/claude-code.md")].find((f) => existsSync(f))!;
    const squash = (x: string) => x.replace(/\s+/g, " ").trim();
    const banner = formatLocalBanner({ baseUrl: "http://127.0.0.1:11500", model: "qwen3.5-4b", ctx: 65_536, keyRequired: false });
    const block = banner.slice(banner.indexOf("Claude Code:") + "Claude Code:".length, banner.indexOf("OpenCode ("));
    expect(squash(readFileSync(guide, "utf8"))).toContain(squash(block));
  });

  test("names the endpoints, the Claude Code variables and the OpenCode provider", () => {
    const text = formatLocalBanner({ baseUrl: "http://127.0.0.1:11500", model: "m1", ctx: 32768, keyRequired: false });
    expect(text).toContain("http://127.0.0.1:11500/v1/chat/completions");
    expect(text).toContain("http://127.0.0.1:11500/v1/messages");
    expect(text).toContain("export ANTHROPIC_BASE_URL=http://127.0.0.1:11500");
    expect(text).toContain('export ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_API_KEY=""');
    expect(text).toContain("ANTHROPIC_SMALL_FAST_MODEL=m1");
    expect(text).toContain("CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768");
    expect(text).toContain('"npm": "@ai-sdk/openai-compatible"');
    expect(text).toContain('"baseURL": "http://127.0.0.1:11500/v1"');
    expect(text).not.toMatch(new RegExp(`[${String.fromCharCode(0x2013, 0x2014)}]`));
  });

  test("a wildcard bind is shown as loopback", () => {
    expect(localBaseUrl("0.0.0.0", 9000)).toBe("http://127.0.0.1:9000");
    expect(localBaseUrl("::1", 9000)).toBe("http://[::1]:9000");
  });
});

test("/v1/messages: a whole number past 2^53 keeps its digits to the model and back to the client", async () => {
  const seen: AgentJob[] = [];
  const { base } = await start(async (job) => {
    seen.push(job);
    sendAgentFrame({
      type: "job_result",
      jobId: job.id,
      content: "",
      finish_reason: "tool_calls",
      stop_sequence: null,
      tool_calls: [{ id: "call_2", type: "function", function: { name: "get_order", arguments: '{"id":9007199254740995}' } }],
      tokensIn: 3,
      tokensOut: 1,
    });
  });
  const res = await fetch(`${base}/v1/messages`, {
    method: "POST",
    headers: { "content-type": "application/json", "anthropic-version": "2023-06-01" },
    body: `{"model":"${MODEL}","max_tokens":64,"tools":[{"name":"get_order","input_schema":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}],"messages":[
      {"role":"user","content":"look it up"},
      {"role":"assistant","content":[{"type":"tool_use","id":"call_1","name":"get_order","input":{"id":9007199254740993}}]},
      {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":{"id":9007199254740993,"content":9007199254740993}}]}]}`,
  });
  expect(res.status).toBe(200);
  expect(JSON.stringify(seen[0]!.messages)).toContain('{\\"id\\":9007199254740993}');
  expect(JSON.stringify(seen[0]!.messages)).toContain('{\\"id\\":9007199254740993,\\"content\\":9007199254740993}');
  expect(seen[0]!.max_tokens).toBe(64);
  expect(await res.text()).toContain('"input":{"id":9007199254740995}');
});

test("/v1/messages: a body that is not JSON is still a 400", async () => {
  const { base } = await start(async (job) => result(job.id));
  for (const body of ["", '{"model":']) {
    const res = await fetch(`${base}/v1/messages`, { method: "POST", headers: { "content-type": "application/json" }, body });
    expect(res.status).toBe(400);
  }
});
