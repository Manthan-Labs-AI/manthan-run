import { describe, expect, test } from "bun:test";
import { splitBasePrefix } from "../base-prefix";
import {
  attachToolsToUpstreamBody,
  sanitizePatternForLlama,
  sanitizeToolsForLlama,
  scrubEmptyToolsFromUpstreamBody,
  simplifySchemaForLlama,
  toolChoiceForUpstream,
  toolsForUpstreamRequest,
} from "./llama-schema";

describe("sanitizePatternForLlama", () => {
  test("drops patterns by default (llama-safe)", () => {
    expect(sanitizePatternForLlama("\\S+")).toBeNull();
    expect(sanitizePatternForLlama("^[a-z]+$")).toBeNull();
  });

  test("opt-in rewrite when LLAMA_KEEP_SCHEMA_PATTERNS=1", () => {
    const prev = process.env.LLAMA_KEEP_SCHEMA_PATTERNS;
    process.env.LLAMA_KEEP_SCHEMA_PATTERNS = "1";
    try {
      expect(sanitizePatternForLlama("\\S+")).toBe("^[^ \\t\\n\\r]+$");
      expect(sanitizePatternForLlama("^[a-z]+$")).toBe("^[a-z]+$");
      expect(sanitizePatternForLlama("^\\d{3}$")).toBe("^[0-9]{3}$");
      expect(sanitizePatternForLlama("^(?!x).+$")).toBeNull();
    } finally {
      if (prev === undefined) delete process.env.LLAMA_KEEP_SCHEMA_PATTERNS;
      else process.env.LLAMA_KEEP_SCHEMA_PATTERNS = prev;
    }
  });
});

describe("simplifySchemaForLlama", () => {
  test("collapses oneOf and drops maxLength", () => {
    const out = simplifySchemaForLlama({
      oneOf: [
        {
          type: "object",
          properties: {
            content: { type: "string", maxLength: 65536, pattern: "\\S+" },
            filePath: { type: "string" },
          },
          required: ["content", "filePath"],
          additionalProperties: false,
        },
      ],
    });
    expect(out.type).toBe("object");
    expect(out.additionalProperties).toBeUndefined();
    const props = out.properties as Record<string, { type?: string; maxLength?: number; pattern?: string }>;
    expect(props.content?.type).toBe("string");
    expect(props.content?.maxLength).toBeUndefined();
    expect(props.content?.pattern).toBeUndefined();
    expect(props.filePath?.type).toBe("string");
  });

  test("keeps a string const as a one-value enum", () => {
    const out = simplifySchemaForLlama({
      type: "object",
      properties: {
        status: { type: "string", const: "proactive" },
      },
    });
    const props = out.properties as Record<string, { enum?: string[] }>;
    expect(props.status?.enum).toEqual(["proactive"]);
  });
});

describe("sanitizeToolsForLlama", () => {
  test("simplifies Kilo write tool schema", () => {
    const tools = [
      {
        type: "function",
        function: {
          name: "write",
          parameters: {
            type: "object",
            properties: {
              content: {
                type: "string",
                description: "File contents",
                maxLength: 65536,
                pattern: ".*",
              },
              filePath: { type: "string" },
              nested: {
                type: "object",
                properties: {
                  "bad-key": { type: "string" },
                  ok: { type: "number" },
                },
              },
            },
            required: ["content", "filePath"],
            additionalProperties: false,
          },
        },
      },
    ];
    const out = sanitizeToolsForLlama(tools) as Array<{
      function: {
        name: string;
        parameters: {
          properties: Record<string, Record<string, unknown>>;
          required?: string[];
          additionalProperties?: boolean;
        };
      };
    }>;
    expect(out[0]!.function.name).toBe("write");
    expect(out[0]!.function.parameters.additionalProperties).toBeUndefined();
    expect(out[0]!.function.parameters.properties.content.pattern).toBeUndefined();
    expect(out[0]!.function.parameters.properties.content.maxLength).toBeUndefined();
    const nested = out[0]!.function.parameters.properties.nested
      .properties as Record<string, unknown>;
    expect(nested["bad-key"]).toBeUndefined();
    expect(nested.ok).toEqual({ type: "number" });
  });
});

describe("toolsForUpstreamRequest / attachToolsToUpstreamBody", () => {
  test("omits empty or missing tools (vLLM rejects tools:[])", () => {
    expect(toolsForUpstreamRequest(undefined)).toBeUndefined();
    expect(toolsForUpstreamRequest([])).toBeUndefined();
    const body: Record<string, unknown> = { model: "x" };
    expect(
      attachToolsToUpstreamBody(body, {
        tools: [],
        tool_choice: "auto",
        parallel_tool_calls: true,
      }),
    ).toBe(false);
    expect(body.tools).toBeUndefined();
    expect(body.tool_choice).toBeUndefined();
    expect(body.parallel_tool_calls).toBeUndefined();
    // Hard fail if anyone reintroduces empty-array serialization.
    expect(JSON.stringify(body)).not.toContain('"tools":[]');
    expect(JSON.stringify(body)).not.toMatch(/"tools"\s*:\s*\[\s*\]/);
  });

  test("web-chat path: splitBasePrefix([]) must not serialize tools:[]", () => {
    // Agent historically did splitBasePrefix(..., job.tools ?? []) then
    // forwarded split.tools (always []) into the llama/vLLM body.
    const split = splitBasePrefix(
      [{ role: "user", content: "hi" }],
      [],
    );
    expect(Array.isArray(split.tools) && split.tools.length === 0).toBe(true);
    const body: Record<string, unknown> = {
      model: "x",
      messages: [{ role: "user", content: "hi" }],
    };
    const tools =
      Array.isArray(split.tools) && split.tools.length > 0
        ? split.tools
        : undefined;
    attachToolsToUpstreamBody(body, {
      tools,
      tool_choice: "auto",
    });
    scrubEmptyToolsFromUpstreamBody(body);
    const json = JSON.stringify(body);
    expect(json).not.toContain('"tools":[]');
    expect(json).not.toMatch(/"tools"\s*:\s*\[\s*\]/);
    expect(json).not.toContain('"tool_choice"');
  });

  test("scrubEmptyToolsFromUpstreamBody strips pre-set tools:[]", () => {
    const body: Record<string, unknown> = {
      tools: [],
      tool_choice: "auto",
      parallel_tool_calls: true,
    };
    scrubEmptyToolsFromUpstreamBody(body);
    expect(JSON.stringify(body)).not.toContain('"tools":[]');
    expect(body.tools).toBeUndefined();
    expect(body.tool_choice).toBeUndefined();
  });

  test("attaches non-empty tools + tool_choice", () => {
    const tools = [
      {
        type: "function",
        function: { name: "read", parameters: { type: "object" } },
      },
    ];
    expect(toolsForUpstreamRequest(tools)).toEqual(sanitizeToolsForLlama(tools));
    const body: Record<string, unknown> = {};
    expect(
      attachToolsToUpstreamBody(body, {
        tools,
        tool_choice: "auto",
        parallel_tool_calls: false,
      }),
    ).toBe(true);
    expect(Array.isArray(body.tools) && body.tools.length).toBe(1);
    expect(body.tool_choice).toBe("auto");
    expect(body.parallel_tool_calls).toBe(false);
    expect(JSON.stringify(body)).toContain('"tools":[');
  });
});

describe("toolChoiceForUpstream", () => {
  test("Laguna+vLLM omits auto so reasoning stream stays alive", () => {
    expect(
      toolChoiceForUpstream({
        toolChoice: "auto",
        modelId: "laguna-s-2.1",
        runtimeKind: "vllm",
      }),
    ).toBeUndefined();
    expect(
      toolChoiceForUpstream({
        toolChoice: "AUTO",
        modelId: "laguna-xs-2.1",
        runtimeKind: "vllm",
      }),
    ).toBeUndefined();
  });

  test("Laguna+SGLang also omits tool_choice auto", () => {
    expect(
      toolChoiceForUpstream({
        toolChoice: "auto",
        modelId: "laguna-s-2.1",
        runtimeKind: "sglang",
      }),
    ).toBeUndefined();
  });

  test("Laguna+vLLM keeps none / required", () => {
    expect(
      toolChoiceForUpstream({
        toolChoice: "none",
        modelId: "laguna-s-2.1",
        runtimeKind: "vllm",
      }),
    ).toBe("none");
    expect(
      toolChoiceForUpstream({
        toolChoice: "required",
        modelId: "laguna-s-2.1",
        runtimeKind: "vllm",
      }),
    ).toBe("required");
  });

  test("non-Laguna or llama.cpp keeps auto", () => {
    expect(
      toolChoiceForUpstream({
        toolChoice: "auto",
        modelId: "qwen3-next",
        runtimeKind: "vllm",
      }),
    ).toBe("auto");
    expect(
      toolChoiceForUpstream({
        toolChoice: "auto",
        modelId: "laguna-s-2.1",
        runtimeKind: "llamacpp",
      }),
    ).toBe("auto");
  });

  test("Mellum omitted tool_choice is auto", () => {
    expect(
      toolChoiceForUpstream({
        modelId: "mellum2-12b-thinking",
        runtimeKind: "llamacpp",
      }),
    ).toBe("auto");
    expect(
      toolChoiceForUpstream({
        toolChoice: "none",
        modelId: "mellum2-12b-thinking",
        runtimeKind: "llamacpp",
      }),
    ).toBe("none");
  });

  test("SGLang gpt-oss coerces required / named choice to auto", () => {
    expect(
      toolChoiceForUpstream({
        toolChoice: "required",
        modelId: "gpt-oss-120b",
        runtimeKind: "sglang",
      }),
    ).toBe("auto");
    expect(
      toolChoiceForUpstream({
        toolChoice: { type: "function", function: { name: "write" } },
        modelId: "gpt-oss-120b",
        runtimeKind: "sglang",
      }),
    ).toBe("auto");
    expect(
      toolChoiceForUpstream({
        toolChoice: "required",
        modelId: "gpt-oss-120b",
        runtimeKind: "vllm",
      }),
    ).toBe("required");
  });
});
