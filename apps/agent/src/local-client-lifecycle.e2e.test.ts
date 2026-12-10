/**
 * Local mode, client lifecycle, end to end: the real CLI in a child, the real agent job path, the
 * mock engine. No model, no GPU, nothing past loopback.
 *
 *   1. A client that goes away mid-stream (either surface) cancels its job: the engine sees the
 *      connection close, the agent reports "Generation stopped.", the slot is free and the next
 *      request is served.
 *   2. Every stream ends with its terminal frames and the server closes the response.
 *   3. SIGTERM during an active stream (and one queued behind it): each client's stream ends at
 *      once with an error frame in its surface's shape, the server exits 143, the engine child it
 *      owns is gone, both ports are free.
 *   4. 20 sequential requests leave the server's open descriptors where they were.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { chmodSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { LOCAL_SHUTDOWN_MESSAGE } from "./local-server";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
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
const MOCK_ENGINE = join(import.meta.dir, "testing", "mock-engine-bin.ts");

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let base: string;

const post = (path: string, body: unknown, headers: Record<string, string> = {}, signal?: AbortSignal): Promise<Response> =>
  fetch(`${base}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers },
    body: JSON.stringify(body),
    signal,
  });

/** Read a streamed response until `until` matches what arrived so far. */
async function readUntil(res: Response, until: RegExp): Promise<{ reader: ReadableStreamDefaultReader<Uint8Array>; seen: string }> {
  const reader = res.body!.getReader();
  let seen = "";
  while (!until.test(seen)) {
    const { value, done } = await reader.read();
    if (done) break;
    seen += new TextDecoder().decode(value);
  }
  return { reader, seen };
}

async function health(): Promise<{ slots: { active: number; queued: number } }> {
  return (await (await fetch(`${base}/health`)).json()) as { slots: { active: number; queued: number } };
}

async function waitFor(cond: () => boolean | Promise<boolean>, ms: number): Promise<boolean> {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline) {
    if (await cond()) return true;
    await Bun.sleep(50);
  }
  return cond();
}

/** Open descriptors of `pid`, counted with lsof (macOS and Linux). */
function openFds(pid: number): number {
  const out = Bun.spawnSync(["lsof", "-n", "-P", "-p", String(pid)], { stdout: "pipe", stderr: "ignore" });
  return new TextDecoder().decode(out.stdout).trim().split("\n").length - 1;
}

beforeAll(async () => {
  home = isolatedHome("manthan-client-life-");
  mock = await startMockLlama({ modelId: MODEL, slowIntervalMs: 25, slowTokens: 400, slotSavePath: home.slotCacheDir });
  const port = await freePort();
  base = `http://127.0.0.1:${port}`;
  child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

describe("client goes away mid-stream", () => {
  test("OpenAI: the job is cancelled (engine connection closed, Generation stopped), the slot is freed, the next request is served", async () => {
    const closedBefore = mock.closed.length;
    const ac = new AbortController();
    const res = await post(
      "/v1/chat/completions",
      { model: MODEL, stream: true, messages: [{ role: "user", content: "long [[mock:slow]]" }] },
      {},
      ac.signal,
    );
    const { reader, seen } = await readUntil(res, /"content":"t\d+ "/);
    const jobId = /"id":"(chatcmpl-[0-9a-f]+)"/.exec(seen)![1]!;
    ac.abort();
    await reader.cancel().catch(() => {});

    expect(await waitFor(() => mock.closed.length > closedBefore, 10_000)).toBe(true);
    // Local mode logs a stopped request as a normal cancellation, not as a failure.
    expect(await waitFor(() => child.output().includes(`[job ${jobId}] cancelled: Generation stopped.`), 10_000)).toBe(true);
    expect(child.output()).not.toContain(`[job ${jobId}] inference failed`);
    expect(await waitFor(async () => (await health()).slots.active === 0, 10_000)).toBe(true);
    expect(mock.slots.every((s) => !s.is_processing)).toBe(true);

    const next = await post("/v1/chat/completions", { model: MODEL, messages: [{ role: "user", content: "after the cancel" }] });
    expect(next.status).toBe(200);
    expect(((await next.json()) as { choices: Array<{ message: { content: string } }> }).choices[0]!.message.content).toBe("OK");
  }, 30_000);

  test("Anthropic: the same, keyed on the message id", async () => {
    const closedBefore = mock.closed.length;
    const ac = new AbortController();
    const res = await post(
      "/v1/messages",
      { model: MODEL, max_tokens: 4096, stream: true, messages: [{ role: "user", content: "long [[mock:slow]]" }] },
      { "anthropic-version": "2023-06-01", "x-api-key": "local" },
      ac.signal,
    );
    const { reader, seen } = await readUntil(res, /"text":"t\d+ "/);
    const msgId = /"id":"(msg_[0-9a-f]+)"/.exec(seen)![1]!;
    ac.abort();
    await reader.cancel().catch(() => {});

    expect(await waitFor(() => mock.closed.length > closedBefore, 10_000)).toBe(true);
    // Local mode logs a stopped request as a normal cancellation, not as a failure.
    expect(await waitFor(() => child.output().includes(`[job ${msgId}] cancelled: Generation stopped.`), 10_000)).toBe(true);
    expect(child.output()).not.toContain(`[job ${msgId}] inference failed`);
    expect(await waitFor(async () => (await health()).slots.active === 0, 10_000)).toBe(true);

    const next = await post(
      "/v1/messages",
      { model: MODEL, max_tokens: 32, messages: [{ role: "user", content: "after the cancel" }] },
      { "anthropic-version": "2023-06-01", "x-api-key": "local" },
    );
    expect(next.status).toBe(200);
  }, 30_000);
});

describe("stream termination", () => {
  test("OpenAI: one finish_reason chunk, the usage chunk after it, [DONE] last, then the connection closes", async () => {
    for (const marker of ["", "[[mock:tool]]", "[[mock:reasoning]]"]) {
      const res = await post("/v1/chat/completions", {
        model: MODEL,
        stream: true,
        stream_options: { include_usage: true },
        tools: [{ type: "function", function: { name: "Read", parameters: { type: "object", properties: {} } } }],
        messages: [{ role: "user", content: `terminate ${marker}` }],
      });
      // readSse resolves only when the server ended the response.
      const frames = (await readSse(res)).filter((f) => f.data);
      expect(frames.at(-1)!.data).toBe("[DONE]");
      const chunks = frames.slice(0, -1).map((f) => JSON.parse(f.data) as { choices: Array<{ finish_reason: string | null }>; usage?: unknown });
      const finishes = chunks.map((c, i) => (c.choices[0]?.finish_reason ? i : -1)).filter((i) => i >= 0);
      expect(finishes.length).toBe(1);
      const usageAt = chunks.findIndex((c) => c.usage && c.choices.length === 0);
      expect(usageAt).toBe(chunks.length - 1);
      expect(usageAt).toBeGreaterThan(finishes[0]!);
    }
  }, 30_000);

  test("OpenAI: without include_usage there is no usage chunk, still [DONE] last", async () => {
    const res = await post("/v1/chat/completions", {
      model: MODEL,
      stream: true,
      stream_options: { include_usage: false },
      messages: [{ role: "user", content: "no usage please" }],
    });
    const frames = (await readSse(res)).filter((f) => f.data);
    expect(frames.at(-1)!.data).toBe("[DONE]");
    const chunks = frames.slice(0, -1).map((f) => JSON.parse(f.data) as { usage?: unknown });
    expect(chunks.some((c) => c.usage)).toBe(false);
  });

  test("Anthropic: message_delta then message_stop last, then the connection closes", async () => {
    for (const marker of ["", "[[mock:tool]]"]) {
      const res = await post(
        "/v1/messages",
        {
          model: MODEL,
          max_tokens: 256,
          stream: true,
          tools: [{ name: "Read", input_schema: { type: "object", properties: {} } }],
          messages: [{ role: "user", content: `terminate ${marker}` }],
        },
        { "anthropic-version": "2023-06-01", "x-api-key": "local" },
      );
      const events = (await readSse(res)).filter((f) => f.event && f.event !== "ping").map((f) => f.event);
      expect(events.at(-1)).toBe("message_stop");
      expect(events.at(-2)).toBe("message_delta");
      expect(events.filter((e) => e === "message_stop").length).toBe(1);
    }
  }, 30_000);
});

describe("no leaks across sequential requests", () => {
  test("20 requests (stream and not, both surfaces): open descriptors and slots back where they were", async () => {
    const statePid = (JSON.parse(readFileSync(join(home.stateDir, "local-server.json"), "utf8")) as { pid: number }).pid;
    const one = async (i: number): Promise<void> => {
      const stream = i % 2 === 0;
      if (i % 4 < 2) {
        const res = await post("/v1/chat/completions", { model: MODEL, stream, messages: [{ role: "user", content: `seq ${i}` }] });
        expect(res.status).toBe(200);
        await res.text();
      } else {
        const res = await post(
          "/v1/messages",
          { model: MODEL, max_tokens: 32, stream, messages: [{ role: "user", content: `seq ${i}` }] },
          { "anthropic-version": "2023-06-01", "x-api-key": "local" },
        );
        expect(res.status).toBe(200);
        await res.text();
      }
    };
    // Warm up so lazily opened files (logs, slot cache) are already open.
    for (let i = 0; i < 4; i++) await one(i);
    await Bun.sleep(300);
    const before = openFds(statePid);
    expect(before).toBeGreaterThan(0);
    for (let i = 0; i < 20; i++) await one(i);
    await Bun.sleep(300);
    const after = openFds(statePid);
    // Keep-alive sockets the client pool still holds may differ by a few; a leak grows by 20+.
    expect(after - before).toBeLessThanOrEqual(4);
    expect((await health()).slots).toMatchObject({ active: 0, queued: 0 });
  }, 60_000);
});

describe("server shutdown during an active stream (engine owned by the agent)", () => {
  test("SIGTERM: open streams end at once with an error frame, the server exits, the engine is gone, ports free", async () => {
    const h = isolatedHome("manthan-client-life-term-");
    try {
      const port = await freePort();
      const enginePort = await freePort();
      const pidFile = join(h.home, "engine.pid");
      const launcher = join(h.home, "mock-engine");
      writeFileSync(launcher, `#!/bin/sh\nexec "${process.execPath}" "${MOCK_ENGINE}" "$@"\n`);
      chmodSync(launcher, 0o755);
      const c = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], h, {
        MANTHAN_TEST_ENGINE_URL: `http://127.0.0.1:${enginePort}`,
        MANTHAN_TEST_ENGINE_BIN: launcher,
        MOCK_ENGINE_PID_FILE: pidFile,
      });
      try {
        await waitForLocalServer(c, port);
        const enginePid = Number(readFileSync(pidFile, "utf8").trim());
        expect(pidAlive(enginePid)).toBe(true);

        const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model: MODEL, stream: true, messages: [{ role: "user", content: "long [[mock:slow]]" }] }),
        });
        const { reader, seen } = await readUntil(res, /"content":"t\d+ "/);
        // A second request, queued behind the first on the one slot.
        const queued = await fetch(`http://127.0.0.1:${port}/v1/messages`, {
          method: "POST",
          headers: { "content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": "local" },
          body: JSON.stringify({ model: MODEL, max_tokens: 64, stream: true, messages: [{ role: "user", content: "queued [[mock:slow]]" }] }),
        });
        expect(queued.status).toBe(200);
        const t0 = Date.now();
        c.proc.kill("SIGTERM");

        // Each stream ends promptly and cleanly: the error frame, then the response ends.
        const drain = async (r: ReadableStreamDefaultReader<Uint8Array>, start: string): Promise<{ text: string; clean: boolean }> => {
          let text = start;
          try {
            for (;;) {
              const { value, done } = await r.read();
              if (done) return { text, clean: true };
              text += new TextDecoder().decode(value);
            }
          } catch {
            return { text, clean: false };
          }
        };
        const [a, b] = await Promise.all([drain(reader, seen), drain(queued.body!.getReader(), "")]);
        expect(Date.now() - t0).toBeLessThan(5_000);
        expect(a.clean).toBe(true);
        expect(a.text).toContain(LOCAL_SHUTDOWN_MESSAGE);
        expect(a.text).not.toContain('"finish_reason":"stop"');
        expect(b.clean).toBe(true);
        expect(b.text).toContain("event: error");
        expect(b.text).toContain(LOCAL_SHUTDOWN_MESSAGE);
        expect(b.text).not.toContain("event: message_stop");

        const code = await Promise.race([c.exited, Bun.sleep(10_000).then(() => -1)]);
        expect(code).toBe(143);
        expect(await waitFor(() => !pidAlive(enginePid), 8_000)).toBe(true);
        expect(await portListening(port)).toBe(false);
        expect(await portListening(enginePort)).toBe(false);
      } finally {
        c.kill();
        await c.exited;
        try {
          const pid = Number(readFileSync(pidFile, "utf8").trim());
          if (pid > 1 && pidAlive(pid)) process.kill(pid, "SIGKILL");
        } catch {
          // no engine was started
        }
      }
    } finally {
      h.cleanup();
    }
  }, 60_000);
});
