import { describe, expect, test } from "bun:test";
import {
  createMarkupSentinelStreamParser,
  earliestMarkerIndex,
  partialMarkerSuffixLength,
} from "./markup-stream";
import { selectModelToolAdapter } from "../select";
import type { AllowedTool } from "../types";

const TOOLS: AllowedTool[] = [
  {
    name: "Edit",
    parameters: {
      type: "object",
      properties: {
        file_path: { type: "string" },
        replace_all: { type: "boolean" },
      },
    },
  },
];

function run(chunks: string[], tools: AllowedTool[] = TOOLS) {
  const parser = createMarkupSentinelStreamParser({
    tools,
    modelId: "gpt-oss-120b",
  });
  const emits = chunks.flatMap((c) => parser.feed(c));
  const done = parser.finish();
  const streamed = emits.map((e) => e.content ?? "").join("");
  return { emits, done, streamed };
}

describe("marker detection", () => {
  test("finds the earliest marker", () => {
    expect(earliestMarkerIndex("hi <tool_call>x")).toBe(3);
    expect(earliestMarkerIndex("a [TOOL_CALLS]b")).toBe(2);
    expect(earliestMarkerIndex("nothing here")).toBe(-1);
  });

  test("holds back a suffix that could still become a marker", () => {
    expect(partialMarkerSuffixLength("hello <tool_")).toBe(6);
    expect(partialMarkerSuffixLength("hello [TOOL")).toBe(5);
    expect(partialMarkerSuffixLength("hello world")).toBe(0);
    // A complete marker is not a partial one.
    expect(partialMarkerSuffixLength("<tool_call>")).toBe(0);
  });
});

describe("adapters without native markup now have a stream parser", () => {
  test("generic, qwen and llama all expose one", () => {
    for (const id of ["gpt-oss-120b", "qwen3-coder-30b-a3b", "llama-3.2-1b"]) {
      const adapter = selectModelToolAdapter(id);
      expect(typeof adapter.createStreamParser).toBe("function");
    }
  });
});

describe("markup sentinel", () => {
  test("markup never streams to the client as content", () => {
    const { streamed, done } = run([
      "Let me fix that.",
      "<tool_call>Edit<arg_key>file_path</arg_key>",
      "<arg_value>/tmp/a.html</arg_value></tool_call>",
    ]);
    expect(streamed).not.toContain("<tool_call>");
    expect(streamed).not.toContain("<arg_key>");
    expect(done.content).toBe("");
    expect(done.attempts).toHaveLength(1);
    expect(done.attempts[0]?.name).toBe("Edit");
  });

  test("a marker split across chunks is still caught", () => {
    const { streamed, done } = run([
      "text <tool",
      "_call>Edit<arg_key>file_path</arg_key><arg_value>/a</arg_value>",
      "</tool_call>",
    ]);
    expect(streamed).not.toContain("<tool");
    expect(done.attempts).toHaveLength(1);
  });

  test("plain prose is unaffected when no tools are offered", () => {
    const { streamed, done } = run(["hello ", "world"], []);
    expect(streamed + done.content).toBe("hello world");
    expect(done.attempts).toHaveLength(0);
  });

  test("a lone angle bracket is not withheld forever", () => {
    const { streamed, done } = run(["a < b and 3 < 4"], []);
    expect(streamed + done.content).toBe("a < b and 3 < 4");
  });

  test("withheld text is released when it turns out not to be a call", () => {
    // Marker-shaped but unparseable: the user must still see the output.
    const { streamed, done } = run(["before <tool_call>not really"], []);
    expect(streamed + done.content).toContain("before");
    expect(done.attempts).toHaveLength(0);
  });

  test("[TOOL_CALLS] markup is withheld too", () => {
    const { streamed, done } = run([
      'x [TOOL_CALLS]Edit[ARGS]{"file_path":"/a"}',
    ]);
    expect(streamed).not.toContain("[TOOL_CALLS]");
    expect(done.attempts).toHaveLength(1);
  });
});
