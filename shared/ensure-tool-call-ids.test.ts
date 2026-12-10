import { describe, expect, test } from "bun:test";
import { ensureToolCallIds, type ToolIdChatMessage } from "./ensure-tool-call-ids";

describe("ensureToolCallIds", () => {
  test("fills missing tool_call_id from prior assistant tool_calls", () => {
    const out = ensureToolCallIds<ToolIdChatMessage>([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: "call_a",
            type: "function",
            function: { name: "read_file", arguments: "{}" },
          },
        ],
      },
      { role: "tool", content: "file contents" },
    ]);
    expect(out[1]!.tool_call_id).toBe("call_a");
  });

  test("synthesizes id when no pending tool_calls", () => {
    const out = ensureToolCallIds<ToolIdChatMessage>([
      { role: "tool", content: "orphan result" },
    ]);
    expect(out[0]!.tool_call_id).toMatch(/^missing_tool_/);
  });

  test("assigns ids to assistant tool_calls that lack them", () => {
    const out = ensureToolCallIds<ToolIdChatMessage>([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: "",
            type: "function",
            function: { name: "bash", arguments: "{}" },
          },
        ],
      },
      { role: "tool", content: "ok" },
    ]);
    expect(out[0]!.tool_calls![0]!.id.length).toBeGreaterThan(0);
    expect(out[1]!.tool_call_id).toBe(out[0]!.tool_calls![0]!.id);
  });

  test("preserves existing tool_call_id", () => {
    const out = ensureToolCallIds<ToolIdChatMessage>([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: "call_keep",
            type: "function",
            function: { name: "x", arguments: "{}" },
          },
        ],
      },
      { role: "tool", content: "ok", tool_call_id: "call_keep" },
    ]);
    expect(out[1]!.tool_call_id).toBe("call_keep");
  });
});
