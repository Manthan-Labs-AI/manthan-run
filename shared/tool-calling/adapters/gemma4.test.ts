import { describe, expect, test } from "bun:test";
import {
  buildToolCallingContext,
  finalizeModelToolOutput,
  selectModelToolAdapter,
  createToolStreamAdapter,
} from "../index";
import {
  extractGemma4ToolCalls,
  parseGemma4ArgBody,
  stripGemma4Thought,
} from "./gemma4";

const BASH_TOOLS = [
  {
    type: "function" as const,
    function: {
      name: "bash",
      description: "run shell",
      parameters: {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      },
    },
  },
  {
    type: "function" as const,
    function: {
      name: "read_file",
      parameters: {
        type: "object",
        properties: { path: { type: "string" } },
        required: ["path"],
      },
    },
  },
];

describe("gemma4 tool adapter", () => {
  test("routes gemma-4 model ids", () => {
    expect(selectModelToolAdapter("gemma-4-26b-a4b-sharded").id).toBe("gemma4");
    expect(selectModelToolAdapter("gemma-4-26b-a4b").id).toBe("gemma4");
    expect(selectModelToolAdapter("google-gemma4-it").id).toBe("generic");
  });

  test("parseGemma4ArgBody handles <|\"|> strings and scalars", () => {
    expect(
      parseGemma4ArgBody(
        `command:<|"|>ls -la<|"|>,n:3,ok:true,path:<|"|>src/a.ts<|"|>`,
      ),
    ).toEqual({
      command: "ls -la",
      n: 3,
      ok: true,
      path: "src/a.ts",
    });
  });

  test("extracts native tool_call from content", () => {
    const raw =
      `<|channel>thought\nI should list files.\n<channel|>` +
      `<|tool_call>call:bash{command:<|"|>ls -F<|"|>}<tool_call|>`;
    const { content, attempts } = extractGemma4ToolCalls(raw);
    expect(attempts).toHaveLength(1);
    expect(attempts[0]!.name).toBe("bash");
    expect(attempts[0]!.arguments).toEqual({ command: "ls -F" });
    expect(content).not.toMatch(/tool_call|channel|thought/i);
  });

  test("a JSON object glued to the tool name is still that call", () => {
    const ctx = buildToolCallingContext({
      modelId: "gemma-4-26b-a4b",
      tools: BASH_TOOLS,
      clientName: "claude-code",
    });
    const raw =
      `<|tool_call>call:Bash{{"command":"ls -F /workspace/manthan-test"}}<tool_call|>`;
    const result = finalizeModelToolOutput({ rawContent: raw, ctx });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.tool_calls).toHaveLength(1);
    expect(result.tool_calls[0]!.function.name).toBe("bash");
    expect(JSON.parse(result.tool_calls[0]!.function.arguments)).toEqual({
      command: "ls -F /workspace/manthan-test",
    });
  });

  test("a name document with no tools stays the answer", () => {
    const ctx = buildToolCallingContext({
      modelId: "gemma-4-26b-a4b",
      tools: [],
      clientName: "claude-code",
    });
    const raw =
      '```json\n{\n  "name": "flowboard-implementation-plan"\n}\n```';
    const result = finalizeModelToolOutput({ rawContent: raw, ctx });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.tool_calls).toHaveLength(0);
    expect(result.finish_reason).toBe("stop");
    expect(result.content).toContain("flowboard-implementation-plan");
  });

  test("finalizeModelToolOutput recovers leaked Gemma4 markup", () => {
    const ctx = buildToolCallingContext({
      modelId: "gemma-4-26b-a4b-sharded",
      tools: BASH_TOOLS,
      clientName: "kilo",
    });
    const raw =
      `<|tool_call>call:read_file{path:<|"|>HomeV2Screen.tsx<|"|>}<tool_call|>`;
    const result = finalizeModelToolOutput({ rawContent: raw, ctx });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.finish_reason).toBe("tool_calls");
    expect(result.tool_calls).toHaveLength(1);
    expect(result.tool_calls[0]!.function.name).toBe("read_file");
    expect(JSON.parse(result.tool_calls[0]!.function.arguments)).toEqual({
      path: "HomeV2Screen.tsx",
    });
    expect(result.content.trim()).toBe("");
  });

  test("stream parser streams free prose live when tools are offered", () => {
    const ctx = buildToolCallingContext({
      modelId: "gemma-4-26b-a4b-sharded",
      tools: BASH_TOOLS,
    });
    const adapter = createToolStreamAdapter(ctx);
    const live: string[] = [];
    for (const em of adapter.onContentToken(
      "I will start by modifying the homepage layout.",
    )) {
      if (em.content) live.push(em.content);
    }
    expect(live.join("")).toContain("homepage");
    const flushed = adapter.finish();
    expect(flushed.ok && flushed.tool_calls).toHaveLength(0);
  });

  test("stream parser emits tool_calls and withholds markup", () => {
    const ctx = buildToolCallingContext({
      modelId: "gemma-4-26b-a4b",
      tools: BASH_TOOLS,
      clientName: "kilo",
    });
    const adapter = createToolStreamAdapter(ctx);
    expect(adapter).toBeTruthy();
    const chunks = [
      "<|channel>thought\nplan\n<channel|>",
      "<|tool_call>call:bash{",
      `command:<|"|>pwd<|"|>`,
      "}<tool_call|>",
    ];
    const live: string[] = [];
    let sawTool = false;
    for (const c of chunks) {
      for (const em of adapter!.onContentToken(c)) {
        if (em.content) live.push(em.content);
        if (em.tool_calls?.length) sawTool = true;
      }
    }
    const fin = adapter!.finish();
    expect(fin.ok).toBe(true);
    if (!fin.ok) return;
    expect(sawTool || fin.tool_calls.length > 0).toBe(true);
    expect(live.join("")).not.toMatch(/tool_call/i);
    expect(fin.tool_calls[0]?.function.name || "").toBe("bash");
  });

  test("stripGemma4Thought removes channel blocks", () => {
    expect(
      stripGemma4Thought("<|channel>thought\nx\n<channel|>hello"),
    ).toBe("hello");
  });
});
