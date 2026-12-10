import { describe, expect, test } from "bun:test";
import { lagunaAdapter } from "./laguna";
import {
  coerceArgKeyValue,
  extractArgKeyToolCalls,
  parseArgKeyToolCall,
} from "./common";
import { selectModelToolAdapter } from "../select";
import type { AllowedTool } from "../types";

const EDIT_TOOL: AllowedTool = {
  name: "Edit",
  parameters: {
    type: "object",
    properties: {
      file_path: { type: "string" },
      old_string: { type: "string" },
      new_string: { type: "string" },
      replace_all: { type: "boolean" },
    },
  },
};

const TOOLS = [EDIT_TOOL];

describe("laguna adapter selection", () => {
  test("laguna model ids get the laguna adapter, not generic", () => {
    expect(selectModelToolAdapter("laguna-s-2.1").id).toBe("laguna");
    expect(selectModelToolAdapter("models/laguna-s-2.1.gguf").id).toBe("laguna");
    expect(selectModelToolAdapter("poolside/laguna").id).toBe("generic");
    expect(selectModelToolAdapter("qwen3.5-122b-a10b").id).toBe("qwen");
  });

  test("the laguna adapter exposes a stream parser", () => {
    // The generic adapter has none, which is why markup reached the client.
    expect(typeof lagunaAdapter.createStreamParser).toBe("function");
  });
});

describe("arg_key markup is model-agnostic", () => {
  test("an unmapped model on the generic adapter parses it too", () => {
    // The shape is identified by its markup, not the model id: serving Laguna
    // under a different name must not bring the leak back.
    const text =
      "<tool_call>Edit<arg_key>file_path</arg_key>" +
      "<arg_value>/tmp/a.html</arg_value></tool_call>";
    for (const modelId of ["gpt-oss-120b", "unknown-model", "qwen2.5-coder-14b"]) {
      const adapter = selectModelToolAdapter(modelId);
      const got = adapter.extractFromText(text, { tools: TOOLS, modelId });
      expect(got.attempts).toHaveLength(1);
      expect(got.attempts[0]?.name).toBe("Edit");
      expect(got.content).not.toContain("<arg_key>");
    }
  });

  test("Hermes-style JSON inside <tool_call> is left to the JSON extractor", () => {
    const text = '<tool_call>{"name":"Edit","arguments":{"file_path":"/a"}}</tool_call>';
    const got = extractArgKeyToolCalls(text, TOOLS);
    expect(got.attempts).toHaveLength(0);
  });
});

describe("parseArgKeyToolCall", () => {
  test("parses the Edit call shape seen in the hr-screening-summary run", () => {
    const block =
      "<tool_call>Edit" +
      "<arg_key>replace_all</arg_key><arg_value>false</arg_value>" +
      "<arg_key>file_path</arg_key><arg_value>/tmp/a.html</arg_value>" +
      "<arg_key>old_string</arg_key><arg_value>  .code-block {\n    color: red;\n  }</arg_value>" +
      "<arg_key>new_string</arg_key><arg_value>  .code-block {\n    color: blue;\n  }</arg_value>" +
      "</tool_call>";
    expect(parseArgKeyToolCall(block, TOOLS)).toEqual({
      name: "Edit",
      source: "arg_key_tool_call",
      arguments: {
        replace_all: false,
        file_path: "/tmp/a.html",
        old_string: "  .code-block {\n    color: red;\n  }",
        new_string: "  .code-block {\n    color: blue;\n  }",
      },
    });
  });

  test("string values are kept verbatim so Edit.old_string still matches", () => {
    const block =
      "<tool_call>Edit<arg_key>old_string</arg_key>" +
      "<arg_value>\n  padding: 0;\n</arg_value></tool_call>";
    const parsed = parseArgKeyToolCall(block, TOOLS);
    // Trimming here would silently break every whitespace-sensitive edit.
    expect(parsed?.arguments).toEqual({ old_string: "\n  padding: 0;\n" });
  });

  test("a string parameter holding \"false\" stays a string", () => {
    const block =
      "<tool_call>Edit<arg_key>new_string</arg_key>" +
      "<arg_value>false</arg_value></tool_call>";
    expect(parseArgKeyToolCall(block, TOOLS)?.arguments).toEqual({
      new_string: "false",
    });
  });

  test("a value containing the literal close tag is not cut short", () => {
    const block =
      "<tool_call>Edit" +
      "<arg_key>new_string</arg_key><arg_value>a </arg_value> b</arg_value>" +
      "<arg_key>replace_all</arg_key><arg_value>true</arg_value>" +
      "</tool_call>";
    expect(parseArgKeyToolCall(block, TOOLS)?.arguments).toEqual({
      new_string: "a </arg_value> b",
      replace_all: true,
    });
  });
});

describe("coerceArgKeyValue", () => {
  test("coerces scalars only when the schema asks for them", () => {
    expect(coerceArgKeyValue("false", "boolean")).toBe(false);
    expect(coerceArgKeyValue("12", "number")).toBe(12);
    expect(coerceArgKeyValue("12", "string")).toBe("12");
    expect(coerceArgKeyValue('{"a":1}', "object")).toEqual({ a: 1 });
  });

  test("undeclared values fall back to a conservative guess", () => {
    expect(coerceArgKeyValue("true", undefined)).toBe(true);
    expect(coerceArgKeyValue("3.5", undefined)).toBe(3.5);
    expect(coerceArgKeyValue("hello", undefined)).toBe("hello");
  });

  test("unparseable bodies degrade to the raw text", () => {
    expect(coerceArgKeyValue("{not json", "object")).toBe("{not json");
    expect(coerceArgKeyValue("maybe", "boolean")).toBe("maybe");
  });
});

describe("extractArgKeyToolCalls", () => {
  test("markup is removed from content instead of leaking to the client", () => {
    const text =
      "Let me fix that.\n<tool_call>Edit<arg_key>file_path</arg_key>" +
      "<arg_value>/tmp/a.html</arg_value></tool_call>";
    const { content, attempts } = extractArgKeyToolCalls(text, TOOLS);
    expect(attempts).toHaveLength(1);
    expect(content).toBe("Let me fix that.");
    expect(content).not.toContain("<tool_call>");
  });

  test("a call truncated by max_tokens is not turned into a half edit", () => {
    // Exactly the shape from the run: output cut mid-value, no close tag.
    const text =
      "<tool_call>Edit<arg_key>old_s\ntring</arg_key><arg_value>  .code-block";
    const { attempts } = extractArgKeyToolCalls(text, TOOLS);
    expect(attempts).toHaveLength(0);
  });

  test("two calls in one message both parse", () => {
    const text =
      "<tool_call>Edit<arg_key>file_path</arg_key><arg_value>/a</arg_value></tool_call>" +
      "<tool_call>Edit<arg_key>file_path</arg_key><arg_value>/b</arg_value></tool_call>";
    const { attempts } = extractArgKeyToolCalls(text, TOOLS);
    expect(attempts.map((a) => (a.arguments as { file_path: string }).file_path))
      .toEqual(["/a", "/b"]);
  });
});

describe("laguna stream parser", () => {
  function run(chunks: string[]) {
    const parser = lagunaAdapter.createStreamParser!({
      tools: TOOLS,
      modelId: "laguna-s-2.1",
    });
    const emits = chunks.flatMap((c) => parser.feed(c));
    const done = parser.finish();
    return { emits, done };
  }

  test("emits a tool_call delta even when the markup is split across chunks", () => {
    const { emits, done } = run([
      "<tool_",
      "call>Edit<arg_key>file_path</arg_key><arg_v",
      "alue>/tmp/a.html</arg_value>",
      "<arg_key>replace_all</arg_key><arg_value>true</arg_value></tool_call>",
    ]);
    const calls = emits.flatMap((e) => e.tool_calls ?? []);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.function?.name).toBe("Edit");
    expect(JSON.parse(calls[0]?.function?.arguments ?? "{}")).toEqual({
      file_path: "/tmp/a.html",
      replace_all: true,
    });
    expect(done.attempts).toHaveLength(1);
  });

  test("no markup ever reaches content once a call is parsed", () => {
    const { emits, done } = run([
      "<tool_call>Edit<arg_key>file_path</arg_key><arg_value>/a</arg_value></tool_call>",
    ]);
    const text = emits.map((e) => e.content ?? "").join("") + done.content;
    expect(text).not.toContain("<tool_call>");
    expect(text).not.toContain("<arg_key>");
  });

  test("plain prose still streams when no tools are offered", () => {
    const parser = lagunaAdapter.createStreamParser!({
      tools: [],
      modelId: "laguna-s-2.1",
    });
    const emits = [...parser.feed("hello "), ...parser.feed("world")];
    const done = parser.finish();
    expect(emits.map((e) => e.content ?? "").join("") + done.content).toBe(
      "hello world",
    );
  });

  test("a stream cut mid-call does not fabricate a tool call", () => {
    const { emits, done } = run([
      "<tool_call>Edit<arg_key>old_string</arg_key><arg_value>half",
    ]);
    expect(emits.flatMap((e) => e.tool_calls ?? [])).toHaveLength(0);
    expect(done.attempts).toHaveLength(0);
  });
});
