/**
 * Local mode capacity, end to end: the real CLI in a child, the real agent job path and slot
 * scheduler, the mock engine with two slots. No model, no GPU, loopback only.
 *
 * What Claude Code does: main turns from two sessions (both slots end up owned by a main
 * session), a client killed mid-stream, then a main turn and a helper request (no tools, one user
 * message: the agent's "aux" shape) at the same time. Both must complete. Before the fix the aux
 * request found no slot it was allowed to use and failed after 15 s with HTTP 500
 * "at capacity (2 parallel slots)".
 *
 * More requests than the local queue holds are refused with 429 and retry-after, never 500.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import { freePort, isolatedHome, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";
const READ_TOOL = {
  name: "Read",
  description: "Read a file",
  input_schema: { type: "object", properties: { file_path: { type: "string" } }, required: ["file_path"] },
};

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

/** A main coding turn: tools present, session from the header. */
const mainTurn = (session: string, text: string, extra: Record<string, unknown> = {}, signal?: AbortSignal) =>
  post(
    "/v1/messages",
    { model: MODEL, max_tokens: 64, tools: [READ_TOOL], messages: [{ role: "user", content: text }], ...extra },
    { "x-session-id": session },
    signal,
  );

/** A helper request (title, classifier): no tools, one user message. */
const auxRequest = (session: string, text: string) =>
  post("/v1/messages", { model: MODEL, max_tokens: 16, messages: [{ role: "user", content: text }] }, { "x-session-id": session });

const health = async (): Promise<{ active: number; queued: number; total: number }> =>
  ((await (await fetch(`${base}/health`)).json()) as { slots: { active: number; queued: number; total: number } }).slots;

beforeAll(async () => {
  home = isolatedHome("manthan-capacity-test-");
  mock = await startMockLlama({ modelId: MODEL, slots: 2, slowIntervalMs: 25, slowTokens: 400, slotSavePath: home.slotCacheDir });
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

describe("local mode capacity (two slots)", () => {
  test("after a client is killed mid-stream, a main turn and an aux request at once both complete", async () => {
    // Two main sessions: each slot is now owned by a main session, idle.
    expect((await mainTurn("cap-session-a", "turn one of a")).status).toBe(200);
    expect((await mainTurn("cap-session-b", "turn one of b")).status).toBe(200);

    // Session b streams a long answer; the client is killed mid-stream.
    const closedBefore = mock.closed.length;
    const ac = new AbortController();
    const res = await mainTurn("cap-session-b", "long answer [[mock:slow]]", { stream: true }, ac.signal);
    const reader = res.body!.getReader();
    let seen = "";
    while (!/text_delta/.test(seen)) {
      const { value, done } = await reader.read();
      if (done) break;
      seen += new TextDecoder().decode(value);
    }
    ac.abort();
    await reader.cancel().catch(() => {});
    const deadline = Date.now() + 10_000;
    while (mock.closed.length === closedBefore && Date.now() < deadline) await Bun.sleep(50);
    expect(mock.closed.length).toBe(closedBefore + 1);

    // The retry of the main turn and a helper request, together.
    const t0 = Date.now();
    const [main, aux] = await Promise.all([
      mainTurn("cap-session-b", "turn two of b"),
      auxRequest("cap-session-b", "Write a short title for this conversation"),
    ]);
    const mainBody = await main.text();
    const auxBody = await aux.text();
    expect({ status: main.status, body: main.status === 200 ? "" : mainBody }).toEqual({ status: 200, body: "" });
    expect({ status: aux.status, body: aux.status === 200 ? "" : auxBody }).toEqual({ status: 200, body: "" });
    // Neither waited out a scheduler timeout.
    expect(Date.now() - t0).toBeLessThan(10_000);
    // The cancelled job released its slot: nothing is left running or queued.
    expect(await health()).toMatchObject({ active: 0, queued: 0, total: 2 });

    // The main sessions still own their slots: the aux request borrowed one and gave it back.
    const again = await mainTurn("cap-session-a", "turn two of a");
    expect(again.status).toBe(200);
  }, 60_000);

  test("more requests than the queue holds: the overflow is 429 with retry-after, never 500", async () => {
    const controllers: AbortController[] = [];
    const pending: Promise<Response | null>[] = [];
    try {
      // 2 running + 16 queued fills the local broker.
      for (let i = 0; i < 18; i++) {
        const ac = new AbortController();
        controllers.push(ac);
        pending.push(
          mainTurn(`cap-fill-${i}`, `fill ${i} [[mock:slow]]`, { stream: true }, ac.signal).catch(() => null),
        );
      }
      const deadline = Date.now() + 15_000;
      let h = await health();
      while ((h.active < 2 || h.queued < 16) && Date.now() < deadline) {
        await Bun.sleep(50);
        h = await health();
      }
      expect(h).toMatchObject({ active: 2, queued: 16 });

      const anth = await mainTurn("cap-overflow", "one too many");
      expect(anth.status).toBe(429);
      expect(anth.headers.get("retry-after")).toBeTruthy();
      expect(((await anth.json()) as { type: string; error: { type: string } }).error.type).toBe("rate_limit_error");

      const oai = await post("/v1/chat/completions", { model: MODEL, messages: [{ role: "user", content: "one too many" }] });
      expect(oai.status).toBe(429);
      expect(oai.headers.get("retry-after")).toBeTruthy();
    } finally {
      for (const ac of controllers) ac.abort();
      await Promise.all(pending);
    }
    const deadline = Date.now() + 20_000;
    let h = await health();
    while ((h.active > 0 || h.queued > 0) && Date.now() < deadline) {
      await Bun.sleep(100);
      h = await health();
    }
    expect(h).toMatchObject({ active: 0, queued: 0 });
  }, 60_000);
});
