import { describe, expect, test } from "bun:test";
import {
  looksLikeToolAvoidanceProse,
  requestHasMutationTools,
  toolOutputLooksFailed,
  lastToolMessageFailed,
  planToolAvoidanceRetry,
  maxToolAvoidanceRetries,
} from "./utils";

describe("looksLikeToolAvoidanceProse", () => {
  test("detects plan essays and clarification asks", () => {
    expect(
      looksLikeToolAvoidanceProse(
        "I've analyzed the homepage.\n\n**Plan for overhaul:**\n1. **Visual Identity:** I'll introduce a premium theme.",
      ),
    ).toBe(true);
    expect(
      looksLikeToolAvoidanceProse(
        "I need to know what changes you would like to make to the README.md file. Please provide the new content.",
      ),
    ).toBe(true);
  });

  test("detects markdown file dumps instead of write tools", () => {
    expect(
      looksLikeToolAvoidanceProse(
        "Now, let's write the content for Cargo.toml and main.rs.\n\n```toml\n[package]\nname = \"redis-benchmark\"\n```\n\n```rust\nfn main() {}\n```",
      ),
    ).toBe(true);
    expect(
      looksLikeToolAvoidanceProse(
        "Here is the full contents for the project:\n\n```toml\n[package]\nname = \"x\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ntokio = \"1\"\n```",
      ),
    ).toBe(true);
  });

  test("does not treat hermes tool XML as avoidance", () => {
    expect(
      looksLikeToolAvoidanceProse(
        '<tool_call>{"name":"write","arguments":{"filePath":"a.rs","content":"fn main(){}"}}</tool_call>',
      ),
    ).toBe(false);
  });

  test("detects gpt-oss / OpenCode proceed-to-write plans", () => {
    expect(
      looksLikeToolAvoidanceProse(
        "Create src/db.ts for the pool.\nCreate src/redis.ts.\nCreate src/worker.ts with SETNX.\nProceed with file creation.",
      ),
    ).toBe(true);
    expect(
      looksLikeToolAvoidanceProse(
        "Implement that. Then tests. Let's start writing files.",
      ),
    ).toBe(true);
    expect(
      looksLikeToolAvoidanceProse(
        "We'll use Vitest and Docker Compose.\n\nLet's start writing tsconfig.json.",
      ),
    ).toBe(true);
    expect(
      looksLikeToolAvoidanceProse(
        "I can see the FilterProvenance type now. It includes fromJob and expanded. The EditableFilters type is what defines the filter objects - let me check that type to understand what fields are available in the filters.",
      ),
    ).toBe(true);
  });

  test("allows short / non-plan replies", () => {
    expect(looksLikeToolAvoidanceProse("Done.")).toBe(false);
    expect(
      looksLikeToolAvoidanceProse("Updated HomeV2Screen spacing and card depth."),
    ).toBe(false);
  });
});

describe("requestHasMutationTools", () => {
  test("detects edit/write", () => {
    expect(
      requestHasMutationTools([
        { type: "function", function: { name: "read" } },
        { type: "function", function: { name: "edit" } },
      ]),
    ).toBe(true);
    expect(
      requestHasMutationTools([
        { type: "function", function: { name: "read" } },
        { type: "function", function: { name: "glob" } },
      ]),
    ).toBe(false);
  });
});

describe("tool avoidance retry", () => {
  const mutationTools = [
    { type: "function", function: { name: "read" } },
    { type: "function", function: { name: "edit" } },
    { type: "function", function: { name: "bash" } },
  ];

  test("detects failed bash output", () => {
    expect(
      toolOutputLooksFailed(
        "bash",
        "$ tsc -b\nsrc/App.tsx(1,1): error TS6133: 'x' is declared but never used.",
      ),
    ).toBe(true);
    expect(toolOutputLooksFailed("bash", "✓ built in 102ms")).toBe(false);
  });

  test("lastToolMessageFailed finds bash error before user turn", () => {
    const failed = lastToolMessageFailed([
      { role: "user", content: "fix build" },
      { role: "assistant", content: "", tool_calls: [{}] },
      {
        role: "tool",
        name: "bash",
        content: "error TS6133: unused import",
      },
      { role: "user", content: "continue" },
    ]);
    expect(failed?.name).toBe("bash");
  });

  test("a greeting after a system-reminder is not retried into a tool call", () => {
    const plan = planToolAvoidanceRetry({
      messages: [
        {
          role: "user",
          content:
            "<system-reminder>\nA  ../manthan-website/README.md\n</system-reminder>\nHello",
        },
      ],
      content: "Let me look at the project.",
      finishReason: "stop",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: false,
      sglangGptOss: false,
      attempt: 0,
    });
    expect(plan).toBeNull();
  });

  test("a greeting is not retried into a tool call", () => {
    const plan = planToolAvoidanceRetry({
      messages: [{ role: "user", content: "Hello" }],
      content: "Let me look at the project.",
      finishReason: "stop",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: false,
      sglangGptOss: false,
      attempt: 0,
    });
    expect(plan).toBeNull();
  });

  test("retries on gpt-oss empty stop", () => {
    const plan = planToolAvoidanceRetry({
      messages: [{ role: "user", content: "fix build" }],
      content: "",
      finishReason: "stop",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: true,
      sglangGptOss: true,
      attempt: 0,
    });
    expect(plan?.trigger).toBe("gpt_oss_stop_without_tools");
    expect(plan?.toolChoice).toBe("auto");
  });

  test("retries after failed bash without tools", () => {
    const plan = planToolAvoidanceRetry({
      messages: [
        { role: "user", content: "fix" },
        { role: "assistant", content: "", tool_calls: [{}] },
        {
          role: "tool",
          name: "bash",
          content: "Build failed with 1 error",
        },
        { role: "user", content: "continue" },
      ],
      content: "I'll look into that.",
      finishReason: "stop",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: true,
      sglangGptOss: true,
      attempt: 0,
    });
    expect(plan?.trigger).toBe("failed_tool_pending");
    expect(plan?.nudge).toContain("bash");
  });

  test("retries on finish=length", () => {
    const plan = planToolAvoidanceRetry({
      messages: [{ role: "user", content: "fix" }],
      content: '{"name":"edit"',
      finishReason: "length",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: true,
      sglangGptOss: true,
      attempt: 0,
    });
    expect(plan?.trigger).toBe("output_length");
  });

  test("stops after max attempts on gpt-oss", () => {
    expect(maxToolAvoidanceRetries(true)).toBe(3);
    const plan = planToolAvoidanceRetry({
      messages: [{ role: "user", content: "fix" }],
      content: "",
      finishReason: "stop",
      hasToolCalls: false,
      hasTools: true,
      tools: mutationTools,
      isGptOss: true,
      sglangGptOss: true,
      attempt: 3,
    });
    expect(plan).toBeNull();
  });
});
