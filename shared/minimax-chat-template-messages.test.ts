import { describe, expect, test } from "bun:test";
import {
  normalizeToolCallForMinimaxTemplate,
  repairOrphanMinimaxToolTurns,
  reshapeMessagesForMinimaxChatTemplate,
  type MinimaxChatMessage,
} from "./minimax-chat-template-messages";

describe("normalizeToolCallForMinimaxTemplate", () => {
  test("keeps arguments a string - vLLM validates it as one", () => {
    const out = normalizeToolCallForMinimaxTemplate({
      id: "call_1",
      type: "function",
      function: { name: "Bash", arguments: { command: "ls" } },
    });
    expect(out.function.name).toBe("Bash");
    expect(typeof out.function.arguments).toBe("string");
    expect(JSON.parse(out.function.arguments)).toEqual({ command: "ls" });
  });

  test("recovers a flat name and fills a missing id", () => {
    const out = normalizeToolCallForMinimaxTemplate({
      name: "Read",
      arguments: '{"path":"a.ts"}',
    });
    expect(out.function.name).toBe("Read");
    expect(out.id).toBeTruthy();
  });
});

describe("reshapeMessagesForMinimaxChatTemplate", () => {
  test("well-formed tool turns pass through unchanged in shape", () => {
    const out = reshapeMessagesForMinimaxChatTemplate([
      {
        role: "assistant",
        content: "",
        tool_calls: [
          {
            id: "call_a",
            type: "function",
            function: { name: "Bash", arguments: '{"command":"ls"}' },
          },
        ],
      },
      { role: "tool", tool_call_id: "call_a", content: "ok" },
    ]);
    expect(out[0]!.tool_calls![0]!.function.name).toBe("Bash");
    expect(typeof out[0]!.tool_calls![0]!.function.arguments).toBe("string");
    expect(out[1]!.role).toBe("tool");
  });

  test("content-only assistant gets tool_calls so the template anchors", () => {
    const out = reshapeMessagesForMinimaxChatTemplate<MinimaxChatMessage>([
      { role: "assistant", content: "I will read the file." },
      {
        role: "tool",
        name: "Read",
        tool_call_id: "call_x",
        content: "file body",
      },
    ]);
    expect(out[0]!.tool_calls?.length).toBe(1);
    expect(out[0]!.tool_calls![0]!.function.name).toBe("Read");
    expect(out[0]!.tool_calls![0]!.id).toBe("call_x");
    expect(out[1]!.role).toBe("tool");
  });

  test("tool row with no assistant turn becomes a user note", () => {
    const out = repairOrphanMinimaxToolTurns([
      { role: "user", content: "hi" },
      { role: "tool", name: "Bash", content: "out" },
    ]);
    expect(out[1]!.role).toBe("user");
    expect(String(out[1]!.content)).toContain("tool result");
  });
});
