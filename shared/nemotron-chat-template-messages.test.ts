import { describe, expect, test } from "bun:test";
import {
  isNemotronCascadeTemplateModel,
  nemotronCallInsideThink,
  reshapeMessagesForNemotronCascadeTemplate,
} from "./nemotron-chat-template-messages";

describe("reshapeMessagesForNemotronCascadeTemplate", () => {
  test("parses a JSON arguments string into an object and leaves the original", () => {
    const original = {
      role: "assistant",
      content: "",
      tool_calls: [
        {
          id: "call_1",
          type: "function",
          function: { name: "Bash", arguments: '{"command":"ls"}' },
        },
      ],
    };
    const out = reshapeMessagesForNemotronCascadeTemplate([original]);
    expect(out[0]?.tool_calls?.[0]?.function).toEqual({
      name: "Bash",
      arguments: { command: "ls" },
    });
    expect(original.tool_calls[0]?.function.arguments).toBe('{"command":"ls"}');
  });

  test("leaves an object, and a non-object string, alone", () => {
    const out = reshapeMessagesForNemotronCascadeTemplate([
      {
        role: "assistant",
        tool_calls: [
          { function: { name: "Read", arguments: { path: "a.ts" } } },
          { function: { name: "Bash", arguments: "not-json" } },
        ],
      },
    ]);
    expect(out[0]?.tool_calls?.[0]).toEqual({ function: { name: "Read", arguments: { path: "a.ts" } } });
    expect(out[0]?.tool_calls?.[1]).toEqual({ function: { name: "Bash", arguments: "not-json" } });
  });

  test("a call inside the thought is the reply", () => {
    const lifted = nemotronCallInsideThink(
      "plan the page\n<tool_call>\n<function=Write>\n</tool_call>",
    );
    expect(lifted?.reasoning).toBe("plan the page");
    expect(lifted?.call.startsWith("<tool_call>")).toBe(true);
    expect(nemotronCallInsideThink("just a plan")).toBeNull();
  });

  test("only Cascade 2 ids use this template", () => {
    expect(isNemotronCascadeTemplateModel("nemotron-cascade-2")).toBe(true);
    expect(isNemotronCascadeTemplateModel("cascade-2")).toBe(true);
    expect(isNemotronCascadeTemplateModel("qwen3.6-27b")).toBe(false);
  });
});

test("a whole number past 2^53 in replayed arguments keeps its digits", () => {
  const out = reshapeMessagesForNemotronCascadeTemplate([
    { role: "assistant", tool_calls: [{ function: { name: "get_order", arguments: '{"id":9007199254740993,"n":7}' } }] },
  ]);
  expect(JSON.stringify(out)).toContain('"arguments":{"id":9007199254740993,"n":7}');
});

test("arguments that are not an object stay the text they were", () => {
  const tc = { function: { name: "get_order", arguments: "9007199254740993" } };
  const out = reshapeMessagesForNemotronCascadeTemplate([{ role: "assistant", tool_calls: [tc] }]);
  expect(JSON.stringify(out)).toContain('"arguments":"9007199254740993"');
});
