/**
 * Local mode, end to end, with OpenCode's request pattern (recorded from OpenCode 2.4.3 against
 * the local server): the real CLI in a child, the real agent job path, the mock engine scripted to
 * play the model. No model, no GPU, nothing past loopback.
 *
 * OpenCode starts a run with two streamed requests under one session header
 * (`x-opencode-session-id`, mirrored on `x-session-id`): a title request (its own system prompt,
 * no tools) and, a few milliseconds later, the agent loop's first turn (the agent system prompt,
 * tools). The loop then sends one request per tool round until a turn ends without tool calls.
 *
 * Regression (real run 2026-12-06): the title request was keyed as the session's first turn, so
 * the agent pinned the title writer's system prompt for the session and moved the real agent
 * prompt onto the latest tool result of every loop turn. The model answered under the wrong
 * instructions, re-sent a ~13k-character block every turn, and OpenCode never exited.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { INFERENCE_CONTINUATION_QUERY } from "../../../shared/ensure-inference-user-query";
import { startMockLlama, type MockChatRequest, type MockLlama, type MockReply } from "./testing/mock-llama";
import { freePort, isolatedHome, readSse, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";
const SESSION = "ses_e2e_opencode_pattern";
const TITLE_SYSTEM = "You name conversations so the user can find them later. Reply with a short title only.";
const AGENT_SYSTEM = `You are an AI agent running in a coding agent harness.${" Follow the project rules.".repeat(200)}`;
const TASK = "Create calc.py with add(a, b) and print add(2, 3). Run it.";
const TOOLS = ["write", "shell", "read"].map((name) => ({
  type: "function",
  function: {
    name,
    description: `${name} tool`,
    parameters: { type: "object", properties: { path: { type: "string" }, command: { type: "string" } } },
  },
}));
const HEADERS = {
  "user-agent": "opencode/latest/2.4.3/cli",
  "x-opencode-client": "cli",
  "x-opencode-session": SESSION,
  "x-opencode-session-id": SESSION,
  "x-session-affinity": SESSION,
  "x-session-id": SESSION,
  authorization: "Bearer local",
};

type Msg = { role: string; content?: unknown; tool_calls?: Array<{ id: string; type: string; function: { name: string; arguments: string } }>; tool_call_id?: string };

/** The model: write, then run, then a final answer; a title when there are no tools. */
function respond(body: Record<string, unknown>): MockReply | null {
  const msgs = (body.messages as Msg[]) || [];
  const tools = ((body.tools as Array<{ function: { name: string } }>) || []).map((t) => t.function.name);
  if (!tools.length) return { content: "Calc helper" };
  let last = msgs.at(-1);
  if (last?.role === "user" && last.content === INFERENCE_CONTINUATION_QUERY) last = msgs.at(-2);
  if (last?.role !== "tool") {
    return { content: "Creating calc.py.", toolCalls: [{ name: "write", arguments: JSON.stringify({ path: "calc.py" }) }] };
  }
  const prev = [...msgs].reverse().find((m) => m.role === "assistant" && m.tool_calls?.length);
  if (prev?.tool_calls?.[0]?.function.name === "write") {
    return { toolCalls: [{ name: "shell", arguments: JSON.stringify({ command: "python3 calc.py" }) }] };
  }
  return { content: "Done. calc.py prints 5." };
}

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let base: string;

beforeAll(async () => {
  home = isolatedHome("manthan-opencode-pattern-");
  mock = await startMockLlama({ modelId: MODEL, slotSavePath: home.slotCacheDir, responder: respond });
  const port = await freePort();
  base = `http://127.0.0.1:${port}`;
  child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "65536"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

type Turn = { text: string; toolCalls: Array<{ id: string; name: string; arguments: string }>; finish: string | null; frames: string[] };

/** One streamed request as OpenCode sends it; the reply assembled from the stream. */
async function stream(messages: Msg[], withTools: boolean): Promise<Turn> {
  const res = await fetch(`${base}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", ...HEADERS },
    body: JSON.stringify({
      model: MODEL,
      messages,
      ...(withTools ? { tools: TOOLS, max_completion_tokens: 32000 } : {}),
      stream: true,
      stream_options: { include_usage: true },
    }),
  });
  expect(res.status).toBe(200);
  // readSse reads to the end: it returns only once the server closed the response.
  const frames = await readSse(res);
  const data = frames.map((f) => f.data).filter(Boolean);
  const turn: Turn = { text: "", toolCalls: [], finish: null, frames: data };
  for (const d of data) {
    if (d === "[DONE]") continue;
    const c = JSON.parse(d) as {
      choices: Array<{ delta: { content?: string; tool_calls?: Array<{ index: number; id?: string; function?: { name?: string; arguments?: string } }> }; finish_reason: string | null }>;
    };
    const ch = c.choices[0];
    if (!ch) continue;
    turn.text += ch.delta.content ?? "";
    for (const tc of ch.delta.tool_calls ?? []) {
      const call = (turn.toolCalls[tc.index] ??= { id: "", name: "", arguments: "" });
      if (tc.id) call.id = tc.id;
      if (tc.function?.name) call.name = tc.function.name;
      call.arguments += tc.function?.arguments ?? "";
    }
    if (ch.finish_reason) turn.finish = ch.finish_reason;
  }
  return turn;
}

/** Terminal frames of an OpenAI stream: finish_reason chunk, usage chunk, then [DONE] last. */
function expectTerminated(turn: Turn): void {
  expect(turn.frames.at(-1)).toBe("[DONE]");
  const chunks = turn.frames.slice(0, -1).map((d) => JSON.parse(d) as { choices: Array<{ finish_reason: string | null }>; usage?: { prompt_tokens: number } });
  const finishAt = chunks.findIndex((c) => c.choices[0]?.finish_reason);
  const usageAt = chunks.findIndex((c) => c.usage && c.choices.length === 0);
  expect(finishAt).toBeGreaterThanOrEqual(0);
  expect(usageAt).toBeGreaterThan(finishAt);
  expect(chunks.filter((c) => c.choices[0]?.finish_reason).length).toBe(1);
}

const engineMessages = (r: MockChatRequest): Msg[] => r.body.messages as Msg[];
const isLoopRequest = (r: MockChatRequest): boolean => Array.isArray(r.body.tools) && (r.body.tools as unknown[]).length > 0;

describe("local server: OpenCode's request pattern", () => {
  test("title + agent loop under one session header: the loop keeps its own system prompt, the run ends", async () => {
    const before = mock.requests.length;
    const user: Msg = { role: "user", content: TASK };

    // Title first, the loop's first turn a few milliseconds later, both in flight together.
    const titleP = stream([{ role: "system", content: TITLE_SYSTEM }, user], false);
    await Bun.sleep(5);
    const loop: Msg[] = [{ role: "system", content: AGENT_SYSTEM }, user];
    const [title, t1] = await Promise.all([titleP, stream(loop, true)]);
    expect(title.text).toBe("Calc helper");
    expectTerminated(title);
    expectTerminated(t1);
    expect(t1.finish).toBe("tool_calls");
    expect(t1.toolCalls.map((c) => c.name)).toEqual(["write"]);

    // The client's loop: run each tool, append its result, send again until no tool call.
    const toolOutput: Record<string, string> = { write: "Created file successfully: calc.py", shell: "5" };
    let turn = t1;
    let rounds = 0;
    while (turn.toolCalls.length) {
      rounds += 1;
      expect(rounds).toBeLessThanOrEqual(3);
      loop.push({
        role: "assistant",
        content: turn.text,
        tool_calls: turn.toolCalls.map((c) => ({ id: c.id, type: "function", function: { name: c.name, arguments: c.arguments } })),
      });
      for (const c of turn.toolCalls) loop.push({ role: "tool", tool_call_id: c.id, content: toolOutput[c.name] ?? "" });
      turn = await stream(loop, true);
      expectTerminated(turn);
    }
    expect(turn.finish).toBe("stop");
    expect(turn.text).toBe("Done. calc.py prints 5.");
    expect(rounds).toBe(2);

    const seen = mock.requests.slice(before);
    const titleReq = seen.filter((r) => !isLoopRequest(r));
    const loopReqs = seen.filter(isLoopRequest);
    expect(titleReq.length).toBe(1);
    expect(loopReqs.length).toBe(3);
    expect(engineMessages(titleReq[0]!)[0]).toMatchObject({ role: "system", content: TITLE_SYSTEM });

    for (const r of loopReqs) {
      const msgs = engineMessages(r);
      // The engine sees the agent's own system prompt, never the title writer's.
      expect(msgs[0]).toMatchObject({ role: "system", content: AGENT_SYSTEM });
      expect(msgs.filter((m) => m.role === "system").length).toBe(1);
      // Tool results reach the engine as the client sent them (no system text attached).
      for (const m of msgs.filter((x) => x.role === "tool")) {
        expect(Object.values(toolOutput)).toContain(String(m.content));
      }
    }
    // Each loop turn extends the previous one: everything but the trailing continuation turn
    // (shared/ensure-inference-user-query) is a byte-identical head of the next request.
    for (let i = 1; i < loopReqs.length; i++) {
      const prev = engineMessages(loopReqs[i - 1]!);
      const head = prev.at(-1)?.content === INFERENCE_CONTINUATION_QUERY ? prev.slice(0, -1) : prev;
      const next = engineMessages(loopReqs[i]!);
      expect(next.slice(0, head.length).map((m) => JSON.stringify(m))).toEqual(head.map((m) => JSON.stringify(m)));
    }

    const health = (await (await fetch(`${base}/health`)).json()) as { slots: { active: number; queued: number } };
    expect(health.slots).toMatchObject({ active: 0, queued: 0 });
  }, 60_000);

  test("a second run with --continue (same session, title already set) keeps the same system pin", async () => {
    const before = mock.requests.length;
    const loop: Msg[] = [{ role: "system", content: AGENT_SYSTEM }, { role: "user", content: "Now add mul(a, b)." }];
    const t1 = await stream(loop, true);
    expectTerminated(t1);
    const r = mock.requests.slice(before).find(isLoopRequest)!;
    expect(engineMessages(r)[0]).toMatchObject({ role: "system", content: AGENT_SYSTEM });
  }, 30_000);
});
