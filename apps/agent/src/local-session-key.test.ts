/**
 * Local mode: the session key and request kind of a client that sends a session header but no
 * helper prompts (an OpenAI or Anthropic SDK call with `x-session-id`).
 *
 * Regression (RC10, Qwen3.6 35B-A3B, 7 Dec 2026): an OpenAI client with `x-session-id` got turn 1
 * keyed `<id>/aux<hash>` (the helper shape: no tools, no assistant turn) and run as aux; turn 2 ran
 * as main under `<id>` on another slot, and reported cached_tokens 0. The Anthropic surface marked
 * every untagged caller as Claude Code, so its first turn was split off the same way.
 * Coding clients that do send helpers keep their `/aux` keys (OpenCode title, Claude Code helpers).
 */
import { describe, expect, test } from "bun:test";
import { anthropicRequestToAgentJob, localHelperClient, openAiRequestToAgentJob } from "./local-wire";
import { localRequestKindFromJob } from "./slot-kv-guard";

const MODEL = "qwen3.6-35b-a3b";
const base = { jobId: "chatcmpl-session-key", loadedModelId: MODEL };
const SYSTEM = { role: "system", content: "You are a concise assistant." };
const Q1 = { role: "user", content: "What is 4700 + 19?" };
const READ_TOOL = [{ type: "function", function: { name: "Read", parameters: { type: "object", properties: {} } } }];

const kindOf = (job: { session_id?: string; session_source?: "header" | "body" | "derived" | "missing"; messages: Array<{ role?: string }>; tools?: unknown }) =>
  localRequestKindFromJob({ sessionId: job.session_id, sessionSource: job.session_source, messages: job.messages, tools: job.tools });

describe("local session key: a header session without helpers", () => {
  test("OpenAI with x-session-id: turn 1 and turn 2 share the header key and both run as main", () => {
    const headers = { "x-session-id": "multi-abc" };
    const t1 = openAiRequestToAgentJob({ ...base, headers, body: { messages: [SYSTEM, Q1] } });
    const t2 = openAiRequestToAgentJob({
      ...base,
      headers,
      body: { messages: [SYSTEM, Q1, { role: "assistant", content: "4719" }, { role: "user", content: "And minus 19?" }] },
    });
    expect(t1.ok && t2.ok).toBe(true);
    if (!t1.ok || !t2.ok) return;
    expect(t1.request.job.session_id).toBe("multi-abc");
    expect(t2.request.job.session_id).toBe("multi-abc");
    expect(kindOf(t1.request.job)).toBe("main");
    expect(kindOf(t2.request.job)).toBe("main");
  });

  test("Anthropic with x-session-id and no Claude Code header: one key, main on both turns", () => {
    const headers = { "anthropic-version": "2023-06-01", "x-session-id": "multi-an" };
    const t1 = anthropicRequestToAgentJob({ ...base, headers, body: { model: MODEL, max_tokens: 16, system: SYSTEM.content, messages: [Q1] } });
    const t2 = anthropicRequestToAgentJob({
      ...base,
      headers,
      body: {
        model: MODEL,
        max_tokens: 16,
        system: SYSTEM.content,
        messages: [Q1, { role: "assistant", content: "4719" }, { role: "user", content: "And minus 19?" }],
      },
    });
    expect(t1.ok && t2.ok).toBe(true);
    if (!t1.ok || !t2.ok) return;
    expect(t1.request.job.session_id).toBe(t2.request.job.session_id);
    expect(t1.request.job.session_id).not.toContain("/aux");
    expect(kindOf(t1.request.job)).toBe("main");
    // The chat path still treats the untagged caller as Claude Code (gateway parity).
    expect(t1.request.claudeCode).toBe(true);
  });
});

describe("local session key: coding clients keep their helper keys", () => {
  test("OpenCode title request under the loop header: /aux key, aux kind; the loop keeps the header key", () => {
    const headers = { "user-agent": "opencode/latest/2.4.3/cli", "x-opencode-session-id": "ses_loop", "x-session-id": "ses_loop" };
    const title = openAiRequestToAgentJob({ ...base, headers, body: { messages: [{ role: "system", content: "You name conversations." }, Q1] } });
    const loop = openAiRequestToAgentJob({ ...base, headers, body: { tools: READ_TOOL, messages: [SYSTEM, Q1] } });
    expect(title.ok && loop.ok).toBe(true);
    if (!title.ok || !loop.ok) return;
    expect(title.request.job.session_id).toMatch(/^ses_loop\/aux[0-9a-f]{10}$/);
    expect(kindOf(title.request.job)).toBe("aux");
    expect(loop.request.job.session_id).toBe("ses_loop");
    expect(kindOf(loop.request.job)).toBe("main");
  });

  test("Claude Code helper (its own session header, no tools): /aux key, aux kind", () => {
    const headers = { "anthropic-version": "2023-06-01", "x-claude-code-session-id": "cc-1" };
    const helper = anthropicRequestToAgentJob({ ...base, headers, body: { model: MODEL, max_tokens: 16, messages: [Q1] } });
    expect(helper.ok).toBe(true);
    if (!helper.ok) return;
    expect(helper.request.job.session_id).toMatch(/^cc-1\/aux[0-9a-f]+$/);
    expect(kindOf(helper.request.job)).toBe("aux");
  });

  test("localHelperClient: Claude Code, OpenCode and Kilo Code only", () => {
    expect(localHelperClient({ "x-session-id": "s" })).toBe(false);
    expect(localHelperClient({ "x-manthan-client": "sdk", "x-session-id": "s" })).toBe(false);
    expect(localHelperClient({ "x-claude-code-session-id": "s" })).toBe(true);
    expect(localHelperClient({ "x-manthan-client": "claude-code" })).toBe(true);
    expect(localHelperClient({ "x-opencode-session-id": "s" })).toBe(true);
    expect(localHelperClient({ "user-agent": "opencode/latest/2.4.3/cli" })).toBe(true);
  });
});
