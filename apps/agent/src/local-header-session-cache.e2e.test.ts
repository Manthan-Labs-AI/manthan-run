/**
 * Local mode, end to end: a client that sends a session header (`x-session-id`) but no helper
 * prompts keeps its prompt cache across turns, on both surfaces. The real CLI in a child, the real
 * agent job path, the mock engine with two slots and a per-slot prompt cache. No model, no GPU,
 * nothing past loopback. Each surface gets its own fresh server, so one cannot warm the other.
 *
 * Regression (RC10, Qwen3.6 35B-A3B, 7 Dec 2026): the OpenAI multi-turn check with `x-session-id`
 * reported cached_tokens 0 on turn 2: turn 1 (no tools, no assistant turn) was keyed and run as a
 * helper on one slot, turn 2 as main on the other. The Anthropic surface split turn 1 off the same
 * way (every untagged caller counted as Claude Code); it reused the cache only by accident of the
 * slot left behind by an earlier check.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import { freePort, isolatedHome, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";
const SYSTEM = `You are a concise assistant.${" Answer in plain words.".repeat(150)}`;

type Server = { mock: MockLlama; home: IsolatedHome; child: CliChild; base: string };
let server: Server | null = null;

async function startServer(): Promise<Server> {
  const home = isolatedHome("manthan-header-cache-");
  const mock = await startMockLlama({ modelId: MODEL, slots: 2, slotSavePath: home.slotCacheDir, responder: () => ({ content: "The sum is 4719." }) });
  const port = await freePort();
  const child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, {
    MANTHAN_TEST_ENGINE_URL: mock.url,
    LLAMA_PARALLEL: "2",
  });
  await waitForLocalServer(child, port);
  return { mock, home, child, base: `http://127.0.0.1:${port}` };
}

afterEach(async () => {
  if (!server) return;
  server.child.kill();
  await server.child.exited;
  await server.mock.stop();
  server.home.cleanup();
  server = null;
});

const slotsSince = (s: Server, first: number) => s.mock.requests.slice(first).map((r) => (r.body as { id_slot?: number }).id_slot);

describe("local mode: header session prompt cache", () => {
  test("OpenAI with x-session-id: turn 2 runs on turn 1's slot and reports cached tokens", async () => {
    server = await startServer();
    const s = server;
    const send = async (messages: Array<{ role: string; content: string }>) => {
      const res = await fetch(`${s.base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json", "x-session-id": "multi-oa-1" },
        body: JSON.stringify({ model: MODEL, messages, max_tokens: 16, temperature: 0 }),
      });
      expect(res.status).toBe(200);
      return (await res.json()) as { choices: Array<{ message: { content: string } }>; usage: { prompt_tokens: number; prompt_tokens_details?: { cached_tokens?: number } } };
    };
    const first = s.mock.requests.length;
    const t1 = [
      { role: "system", content: SYSTEM },
      { role: "user", content: "What is 4700 + 19?" },
    ];
    const r1 = await send(t1);
    const r2 = await send([...t1, { role: "assistant", content: r1.choices[0]!.message.content }, { role: "user", content: "Say it again." }]);
    expect(r2.usage.prompt_tokens_details?.cached_tokens ?? 0).toBeGreaterThan(r2.usage.prompt_tokens / 2);
    const slots = slotsSince(s, first);
    expect(slots.length).toBe(2);
    expect(slots[1]).toBe(slots[0]);
  }, 60_000);

  test("Anthropic with x-session-id: turn 2 runs on turn 1's slot and reports cache-read tokens", async () => {
    server = await startServer();
    const s = server;
    const send = async (messages: Array<{ role: string; content: string }>) => {
      const res = await fetch(`${s.base}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json", "anthropic-version": "2023-06-01", "x-session-id": "multi-an-1" },
        body: JSON.stringify({ model: MODEL, system: SYSTEM, max_tokens: 16, temperature: 0, messages }),
      });
      expect(res.status).toBe(200);
      return (await res.json()) as { content: Array<{ type: string; text?: string }>; usage: { cache_read_input_tokens?: number; input_tokens: number } };
    };
    const first = s.mock.requests.length;
    const t1 = [{ role: "user", content: "What is 4700 + 19?" }];
    const a1 = await send(t1);
    const text = a1.content.find((b) => b.type === "text")?.text ?? "";
    const a2 = await send([...t1, { role: "assistant", content: text }, { role: "user", content: "Say it again." }]);
    expect(a2.usage.cache_read_input_tokens ?? 0).toBeGreaterThan(0);
    const slots = slotsSince(s, first);
    expect(slots.length).toBe(2);
    expect(slots[1]).toBe(slots[0]);
  }, 60_000);
});
