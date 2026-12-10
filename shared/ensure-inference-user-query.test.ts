import { describe, expect, test } from "bun:test";
import {
  endsOnToolResult,
  ensureInferenceUserQuery,
  hasRenderableUserQuery,
  INFERENCE_CONTINUATION_QUERY,
  type InferMsg,
} from "./ensure-inference-user-query";

describe("ensureInferenceUserQuery", () => {
  test("empty → minimal user", () => {
    const out = ensureInferenceUserQuery<InferMsg>([]);
    expect(out).toEqual([
      { role: "user", content: INFERENCE_CONTINUATION_QUERY },
    ]);
  });

  test("tool-response-only user is not renderable", () => {
    const msgs = [
      { role: "system", content: "rules" },
      { role: "user", content: "<tool_response>\nok\n</tool_response>" },
    ];
    expect(hasRenderableUserQuery(msgs)).toBe(false);
    expect(ensureInferenceUserQuery(msgs)).toHaveLength(3);
  });

  test("ends on tool → append trailing user", () => {
    const msgs = [
      { role: "system", content: "rules" },
      { role: "user", content: "fix DiscoverEventCard performance" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1" }] },
      { role: "tool", content: "file contents…", tool_call_id: "c1" },
    ];
    expect(endsOnToolResult(msgs)).toBe(true);
    const out = ensureInferenceUserQuery(msgs);
    expect(out).toHaveLength(5);
    expect(out[4]).toEqual({
      role: "user",
      content: INFERENCE_CONTINUATION_QUERY,
    });
  });

  /**
   * The turn is for the template, but the model reads it, and a user who
   * speaks and says nothing is what made one session restate the same
   * analysis four times.
   */
  test("the appended turn is never blank", () => {
    const msgs = [
      { role: "user", content: "analyse the scraping feature" },
      { role: "assistant", content: "", tool_calls: [{ id: "c1" }] },
      { role: "tool", content: "129 lines", tool_call_id: "c1" },
    ];
    const appended = ensureInferenceUserQuery(msgs).at(-1)!;
    expect(appended.role).toBe("user");
    expect(String(appended.content).trim().length).toBeGreaterThan(0);
  });

  /**
   * The turn is dispatched once per tool result, so whatever it says is what
   * the model hears on every step of an agent loop. "Continue the task" on its
   * own left a session verifying finished work for eight turns.
   */
  test("the appended turn leaves a way to be finished", () => {
    const q = INFERENCE_CONTINUATION_QUERY;
    expect(q).toMatch(/already done/i);
    expect(q).toMatch(/stop/i);
    expect(q).toMatch(/do not restate this instruction/i);
  });

  test("Claude path keeps a tool result as the last message", () => {
    const msgs = [
      { role: "user", content: "Run pwd and tell me only the exact output." },
      {
        role: "assistant",
        content: "",
        tool_calls: [{ id: "call_pwd", function: { name: "Bash", arguments: "{\"command\":\"pwd\"}" } }],
      },
      {
        role: "tool",
        tool_call_id: "call_pwd",
        name: "Bash",
        content: "/workspace/manthan-test",
      },
    ];
    const out = ensureInferenceUserQuery(msgs, { claudeCode: true });
    expect(out).toBe(msgs);
    expect(out.map((m) => m.role)).toEqual(["user", "assistant", "tool"]);
    expect(out[2]?.content).toBe("/workspace/manthan-test");
    expect(JSON.stringify(out)).not.toContain("Take the next step");
    expect(JSON.stringify(out)).not.toContain(INFERENCE_CONTINUATION_QUERY);
  });

  test("OpenAI path still appends a user turn after a tool result", () => {
    const msgs = [
      { role: "user", content: "Run pwd and tell me only the exact output." },
      { role: "assistant", content: "", tool_calls: [{ id: "call_pwd" }] },
      { role: "tool", tool_call_id: "call_pwd", content: "/tmp/x" },
    ];
    const out = ensureInferenceUserQuery(msgs);
    expect(out).toHaveLength(4);
    expect(out[3]).toEqual({ role: "user", content: INFERENCE_CONTINUATION_QUERY });
  });

  test("unchanged when user exists and does not end on tool", () => {
    const msgs = [
      { role: "user", content: "hello" },
      { role: "assistant", content: "hi" },
    ];
    const out = ensureInferenceUserQuery(msgs);
    expect(out).toBe(msgs);
  });
});
