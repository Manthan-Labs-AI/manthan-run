import { describe, expect, test } from "bun:test";
import { cohereAdapter } from "./cohere";
import { extractCohereActions } from "./common";
import { selectModelToolAdapter } from "../select";
import { finalizeModelToolOutput, buildToolCallingContext } from "../pipeline";

describe("cohere / North Mini Code tool adapter", () => {
  test("selectModelToolAdapter routes North to cohere", () => {
    expect(selectModelToolAdapter("north-mini-code-1.0").id).toBe("cohere");
    expect(selectModelToolAdapter("north-mini-code-1.0-sharded").id).toBe(
      "cohere",
    );
    expect(selectModelToolAdapter("cohere2moe-test").id).toBe("generic");
  });

  test("extractCohereActions parses START_ACTION JSON array", () => {
    const raw = [
      "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>",
      "<|START_THINKING|>I should list files.<|END_THINKING|>",
      "<|START_ACTION|>[",
      '{"tool_call_id":"0","tool_name":"bash","parameters":{"command":"ls -la"}}',
      "]<|END_ACTION|><|END_OF_TURN_TOKEN|>",
    ].join("");
    const out = extractCohereActions(raw);
    expect(out.attempts).toHaveLength(1);
    expect(out.attempts[0]!.name).toBe("bash");
    expect(out.attempts[0]!.id).toBe("0");
    expect(out.attempts[0]!.arguments).toEqual({ command: "ls -la" });
    expect(out.content).toBe("");
  });

  test("extractCohereActions keeps START_TEXT as content", () => {
    const raw =
      "<|START_THINKING|>plan<|END_THINKING|><|START_TEXT|>Hello world<|END_TEXT|>";
    const out = extractCohereActions(raw);
    expect(out.attempts).toHaveLength(0);
    expect(out.content).toBe("Hello world");
  });

  test("START_TEXT + START_ACTION keeps narration and the tool call", () => {
    const raw = [
      "<|START_THINKING|>I will write the file next.<|END_THINKING|>",
      "<|START_TEXT|>Creating the calculator component.<|END_TEXT|>",
      '<|START_ACTION|>[{"tool_call_id":"1","tool_name":"Write","parameters":{"file_path":"a.jsx","content":"x"}}]<|END_ACTION|>',
    ].join("");
    expect(extractCohereActions(raw).content).toBe(
      "Creating the calculator component.",
    );
    expect(extractCohereActions(raw).attempts).toHaveLength(1);
    const out = cohereAdapter.extractFromText(raw, {
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "Write",
          parameters: {
            type: "object",
            properties: {
              file_path: { type: "string" },
              content: { type: "string" },
            },
          },
        },
      ],
    });
    expect(out.attempts).toHaveLength(1);
    expect(out.attempts[0]!.name).toBe("Write");
    expect(out.content).toBe("Creating the calculator component.");
    expect(out.content).not.toContain("I will write");
    const result = finalizeModelToolOutput({
      rawContent: raw,
      ctx: buildToolCallingContext({
        modelId: "north-mini-code-1.0",
        tools: [
          {
            type: "function",
            function: {
              name: "Write",
              parameters: {
                type: "object",
                properties: {
                  file_path: { type: "string" },
                  content: { type: "string" },
                },
              },
            },
          },
        ],
      }),
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.tool_calls).toHaveLength(1);
    expect(result.content).toBe("Creating the calculator component.");
  });

  test("thinking before END_THINKING is not assistant content with a tool call", () => {
    const raw = [
      "I apologize for the interruptions.<|END_THINKING|>",
      '<|START_ACTION|>[{"tool_call_id":"1","tool_name":"Write","parameters":{"file_path":"server.js","content":"x"}}]<|END_ACTION|>',
    ].join("");
    const out = cohereAdapter.extractFromText(raw, {
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "Write",
          parameters: {
            type: "object",
            properties: {
              file_path: { type: "string" },
              content: { type: "string" },
            },
          },
        },
      ],
    });
    expect(out.attempts).toHaveLength(1);
    expect(out.content).toBe("");
  });

  test("finalizeModelToolOutput materializes OpenAI tool_calls", () => {
    const raw = `<|START_ACTION|>[{"tool_call_id":"call_1","tool_name":"read_file","parameters":{"path":"a.ts"}}]<|END_ACTION|>`;
    const result = finalizeModelToolOutput({
      rawContent: raw,
      ctx: buildToolCallingContext({
        modelId: "north-mini-code-1.0",
        tools: [
          {
            type: "function",
            function: {
              name: "read_file",
              parameters: {
                type: "object",
                properties: { path: { type: "string" } },
              },
            },
          },
        ],
      }),
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.observability.model_adapter).toBe("cohere");
    expect(result.tool_calls).toHaveLength(1);
    expect(result.tool_calls[0]!.function.name).toBe("read_file");
    expect(result.tool_calls[0]!.id).toBe("call_1");
    expect(JSON.parse(result.tool_calls[0]!.function.arguments)).toEqual({
      path: "a.ts",
    });
  });

  test("stream parser emits tool_calls when END_ACTION arrives", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" } },
          },
        },
      ],
    });
    const mid = parser.feed(
      '<|START_ACTION|>[{"tool_call_id":"9","tool_name":"bash","parameters":{"command":"pwd"}}',
    );
    expect(mid.every((e) => !e.tool_calls?.length)).toBe(true);
    const done = parser.feed("]<|END_ACTION|>");
    expect(done.some((e) => e.tool_calls?.length)).toBe(true);
    const finished = parser.finish();
    expect(finished.attempts[0]!.name).toBe("bash");
    expect(finished.attempts[0]!.id).toBe("9");
  });

  test("stream parser preserves leading spaces inside START_TEXT", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" } },
          },
        },
      ],
    });
    const chunks = [
      "<|START_TEXT|>",
      "I'm",
      " doing",
      " well",
      ", thanks",
      "!",
      "<|END_TEXT|>",
    ];
    const live: string[] = [];
    for (const c of chunks) {
      for (const em of parser.feed(c)) {
        if (typeof em.content === "string") live.push(em.content);
      }
    }
    expect(live.join("")).toBe("I'm doing well, thanks!");
  });

  test("stream parser preserves Markdown lists inside START_TEXT", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" } },
          },
        },
      ],
    });
    const markdown = [
      "Here is a list:\n",
      "\n",
      "- first\n",
      "- second\n",
      "\n",
      "A paragraph.\n",
      "\n",
      "```ts\n",
      "  const x = 1;\n",
      "    nested();\n",
      "```\n",
    ];
    const live: string[] = [];
    for (const em of parser.feed("<|START_TEXT|>")) {
      if (typeof em.content === "string") live.push(em.content);
    }
    for (const c of markdown) {
      for (const em of parser.feed(c)) {
        if (typeof em.content === "string") live.push(em.content);
      }
    }
    for (const em of parser.feed("<|END_TEXT|>")) {
      if (typeof em.content === "string") live.push(em.content);
    }
    const text = live.join("");
    expect(text).toBe(markdown.join(""));
    expect(text).toContain("- first\n- second\n");
    expect(text).toContain("A paragraph.\n\n");
    expect(text).toContain("  const x = 1;\n    nested();\n");
  });

  test("single-object START_ACTION (no array) parses read", () => {
    const raw = [
      "<|START_THINKING|>plan<|END_THINKING|>",
      "Let me explore the src directory\n",
      "<|START_ACTION|>",
      '{"tool_call_id":"call_read_1","tool_name":"read","parameters":{"path":"src"}}',
      "<|END_ACTION|>",
    ].join("");
    const out = extractCohereActions(raw);
    expect(out.attempts).toHaveLength(1);
    expect(out.attempts[0]!.name).toBe("read");
    expect(out.attempts[0]!.arguments).toEqual({ path: "src" });
    expect(out.content).toBe("");
  });

  test("extractCohereActions preserves START_TEXT internal whitespace", () => {
    const raw =
      "<|START_TEXT|>I'm doing well\n\n- item\n  indented<|END_TEXT|>";
    const out = extractCohereActions(raw);
    expect(out.content).toBe("I'm doing well\n\n- item\n  indented");
  });

  test("thinking + Hermes tool_call becomes OpenAI tool_calls without markers", () => {
    const raw = [
      "<|START_THINKING|>",
      "\nI should inspect src.\n",
      "<|END_THINKING|>",
      "\n",
      '<tool_call>{"name":"read","arguments":{"path":"src"}}</tool_call>',
    ].join("");
    const result = finalizeModelToolOutput({
      rawContent: raw,
      ctx: buildToolCallingContext({
        modelId: "north-mini-code-1.0-sharded",
        tools: [
          {
            type: "function",
            function: {
              name: "read",
              parameters: {
                type: "object",
                properties: { path: { type: "string" } },
              },
            },
          },
        ],
        clientName: "opencode",
      }),
    });
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.finish_reason).toBe("tool_calls");
    expect(result.tool_calls).toHaveLength(1);
    expect(result.tool_calls[0]!.function.name).toBe("read");
    expect(JSON.parse(result.tool_calls[0]!.function.arguments)).toEqual({
      path: "src",
    });
    expect(result.content).toBe("");
    expect(result.content).not.toContain("END_THINKING");
    expect(result.content).not.toContain("START_THINKING");
  });

  test("stream emits thinking live on the reasoning channel", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "read",
          parameters: {
            type: "object",
            properties: { path: { type: "string" } },
          },
        },
      ],
    });
    const reasoning: string[] = [];
    const content: string[] = [];
    let sawToolCall = false;
    const chunks = [
      "<|START_THINKING|>",
      "The user wants",
      " me to read src.",
      // Partial END marker split across chunks must not leak.
      "<|END_TH",
      "INKING|>",
      '<|START_ACTION|>[{"tool_call_id":"1","tool_name":"read","parameters":{"path":"src"}}]<|END_ACTION|>',
    ];
    for (const c of chunks) {
      for (const em of parser.feed(c)) {
        if (em.reasoning) reasoning.push(em.reasoning);
        if (em.content) content.push(em.content);
        if (em.tool_calls?.length) sawToolCall = true;
      }
    }
    expect(reasoning.join("")).toBe("The user wants me to read src.");
    // Thinking streams incrementally - not one blob at END_THINKING.
    expect(reasoning.length).toBeGreaterThan(1);
    expect(reasoning.join("")).not.toContain("<|");
    expect(content.join("")).toBe("");
    expect(sawToolCall).toBe(true);
  });

  test("orphan END_THINKING (no START) emits prefix as reasoning", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" } },
          },
        },
      ],
    });
    const reasoning: string[] = [];
    const content: string[] = [];
    for (const c of [
      "I should check the tests first.",
      "<|END_THINKING|>",
      "<|START_TEXT|>Done.<|END_TEXT|>",
    ]) {
      for (const em of parser.feed(c)) {
        if (em.reasoning) reasoning.push(em.reasoning);
        if (em.content) content.push(em.content);
      }
    }
    expect(reasoning.join("")).toBe("I should check the tests first.");
    expect(content.join("")).toBe("Done.");
  });

  test("finish flushes unclosed thinking as reasoning, not content", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "bash",
          parameters: {
            type: "object",
            properties: { command: { type: "string" } },
          },
        },
      ],
    });
    // Stream cut mid-thinking (partial marker held in the parser).
    const liveEmits = parser.feed("<|START_THINKING|>half a thought <|END");
    const finished = parser.finish();
    expect(finished.content).toBe("");
    expect(finished.attempts).toHaveLength(0);
    const reasoning = [...liveEmits, ...finished.emits]
      .map((e) => e.reasoning || "")
      .join("");
    expect(reasoning).toContain("half a thought");
  });

  test("stream drops thinking and emits tool_call deltas", () => {
    const parser = cohereAdapter.createStreamParser!({
      modelId: "north-mini-code-1.0",
      tools: [
        {
          name: "read",
          parameters: {
            type: "object",
            properties: { path: { type: "string" } },
          },
        },
      ],
    });
    const live: string[] = [];
    let toolName: string | undefined;
    for (const c of [
      "<|START_THINKING|>\n",
      "plan\n",
      "<|END_THINKING|>\n",
      '<tool_call>{"name":"read","arguments":{"path":"src"}}</tool_call>',
    ]) {
      for (const em of parser.feed(c)) {
        if (em.content) live.push(em.content);
        if (em.tool_calls?.[0]?.function?.name) {
          toolName = em.tool_calls[0].function.name;
        }
      }
    }
    const finished = parser.finish();
    expect(live.join("")).not.toMatch(/THINKING|tool_call/);
    expect(toolName || finished.attempts[0]?.name).toBe("read");
    expect(finished.content).toBe("");
  });
});
