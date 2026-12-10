/**
 * Local mode, end to end: a client that sends no session header (a plain OpenAI or Anthropic SDK
 * call) keeps its prompt cache across turns. The real CLI in a child, the real agent job path, the
 * mock engine with two slots and a per-slot prompt cache. No model, no GPU, nothing past loopback.
 *
 * Regression (RC8, Qwen3.5 9B, 7 Dec 2026): turn 1 of a header-less conversation (no tools, no
 * assistant turn) had the helper shape, so it ran as aux on one slot; turn 2 ran as main on the
 * other slot, and the engine re-read the whole 2.7k-token prompt (cached_tokens 0).
 * OpenCode's title request (same session header, no tools) still runs apart from its loop.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import { freePort, isolatedHome, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";
const SYSTEM = `You are a careful assistant.${" Answer in plain words.".repeat(150)}`;

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let base: string;

beforeAll(async () => {
  home = isolatedHome("manthan-headerless-cache-");
  mock = await startMockLlama({ modelId: MODEL, slots: 2, slotSavePath: home.slotCacheDir, responder: () => ({ content: "The locker code is 4417." }) });
  const port = await freePort();
  base = `http://127.0.0.1:${port}`;
  child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, {
    MANTHAN_TEST_ENGINE_URL: mock.url,
    LLAMA_PARALLEL: "2",
  });
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

type Usage = { prompt_tokens: number; prompt_tokens_details?: { cached_tokens?: number } };

const openAi = async (messages: Array<{ role: string; content: string }>, headers: Record<string, string> = {}) => {
  const res = await fetch(`${base}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", ...headers },
    body: JSON.stringify({ model: MODEL, messages, max_tokens: 64 }),
  });
  expect(res.status).toBe(200);
  return (await res.json()) as { choices: Array<{ message: { content: string } }>; usage: Usage };
};

describe("local mode: header-less prompt cache", () => {
  test("OpenAI, no session header: turn 2 runs on turn 1's slot and reports cached tokens", async () => {
    const first = mock.requests.length;
    const turn1 = [
      { role: "system", content: SYSTEM },
      { role: "user", content: "Remember the locker code 4417. What is it?" },
    ];
    const r1 = await openAi(turn1);
    const turn2 = [...turn1, { role: "assistant", content: r1.choices[0]!.message.content }, { role: "user", content: "And the code again?" }];
    const r2 = await openAi(turn2);
    expect(r2.usage.prompt_tokens_details?.cached_tokens ?? 0).toBeGreaterThan(r2.usage.prompt_tokens / 2);
    const slots = mock.requests.slice(first).map((r) => (r.body as { id_slot?: number }).id_slot);
    expect(slots.length).toBe(2);
    expect(slots[1]).toBe(slots[0]);
  }, 60_000);

  test("Anthropic, no session header: turn 2 reports cache-read tokens", async () => {
    const send = async (messages: Array<{ role: string; content: string }>) => {
      const res = await fetch(`${base}/v1/messages`, {
        method: "POST",
        headers: { "content-type": "application/json", "anthropic-version": "2023-06-01", "x-manthan-client": "sdk" },
        body: JSON.stringify({ model: MODEL, system: SYSTEM, max_tokens: 64, messages }),
      });
      expect(res.status).toBe(200);
      return (await res.json()) as { content: Array<{ type: string; text?: string }>; usage: { cache_read_input_tokens?: number; input_tokens: number } };
    };
    const t1 = [{ role: "user", content: "Remember the colour teal. Which colour?" }];
    const a1 = await send(t1);
    const text = a1.content.find((b) => b.type === "text")?.text ?? "";
    const a2 = await send([...t1, { role: "assistant", content: text }, { role: "user", content: "Again?" }]);
    expect(a2.usage.cache_read_input_tokens ?? 0).toBeGreaterThan(0);
  }, 60_000);
});
