/**
 * gpt-oss 20B in local mode: the catalog marks it a reasoning model, so the engine starts with
 * reasoning on, the client's effort (reasoning_effort, Anthropic thinking) reaches the template as
 * Harmony's reasoning_effort, and reasoning comes back on its own channel. RC8 started it with
 * `--reasoning off`, so a client never got reasoning_content or a thinking block.
 * Gated: connected mode and every other model keep their shapes.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { agentReasoningEffortForJob, gptOssTemplateReasoningEffort, isGptOssLocalReasoningModel } from "./capabilities";
import { anthropicRequestToAgentJob, openAiRequestToAgentJob } from "./local-wire";
import { llamaChatExtraArgs, llamaReasoningBudgetFields } from "./runtime";

const saved = { mode: process.env.MANTHAN_MODE, reasoning: process.env.LLAMA_REASONING };

function reasoningFlag(args: string[]): string | undefined {
  const i = args.indexOf("--reasoning");
  return i >= 0 ? args[i + 1] : undefined;
}

beforeEach(() => {
  delete process.env.LLAMA_REASONING;
});

afterEach(() => {
  if (saved.mode === undefined) delete process.env.MANTHAN_MODE;
  else process.env.MANTHAN_MODE = saved.mode;
  if (saved.reasoning === undefined) delete process.env.LLAMA_REASONING;
  else process.env.LLAMA_REASONING = saved.reasoning;
});

describe("gpt-oss 20B local reasoning (gated)", () => {
  test("the gate: local mode and gpt-oss 20B (preset id or file) only", () => {
    process.env.MANTHAN_MODE = "local";
    expect(isGptOssLocalReasoningModel("gpt-oss-20b")).toBe(true);
    expect(isGptOssLocalReasoningModel("/m/gpt-oss-20b-MXFP4.gguf")).toBe(true);
    expect(isGptOssLocalReasoningModel("gpt-oss-120b")).toBe(false);
    expect(isGptOssLocalReasoningModel("qwen3.5-9b")).toBe(false);
    process.env.MANTHAN_MODE = "connected";
    expect(isGptOssLocalReasoningModel("gpt-oss-20b")).toBe(false);
  });

  test("the engine starts with reasoning on for gpt-oss 20B; other models and connected mode keep off", () => {
    process.env.MANTHAN_MODE = "local";
    expect(reasoningFlag(llamaChatExtraArgs("gpt-oss-20b"))).toBe("on");
    expect(reasoningFlag(llamaChatExtraArgs("qwen3.5-9b"))).toBe("off");
    expect(reasoningFlag(llamaChatExtraArgs("gemma-4-26b-a4b"))).toBe("off");
    process.env.MANTHAN_MODE = "connected";
    expect(reasoningFlag(llamaChatExtraArgs("gpt-oss-20b"))).toBe("off");
  });

  test("the client's effort reaches Harmony's reasoning_effort; medium by default", () => {
    process.env.MANTHAN_MODE = "local";
    expect(gptOssTemplateReasoningEffort("high")).toBe("high");
    expect(gptOssTemplateReasoningEffort("none")).toBe("low");
    expect(gptOssTemplateReasoningEffort(undefined)).toBe("medium");
    expect(gptOssTemplateReasoningEffort("adaptive")).toBe("medium");
    expect(agentReasoningEffortForJob("gpt-oss-20b", "high")).toBe("high");
    expect(agentReasoningEffortForJob("gpt-oss-20b", undefined)).toBe("medium");
    expect(llamaReasoningBudgetFields({ modelId: "gpt-oss-20b", reasoningEffort: "high" })).toEqual({
      chat_template_kwargs: { reasoning_effort: "high" },
      reasoning_budget_tokens: -1,
      reasoning_budget_message: "",
    });
  });

  test("a non-reasoning model is unchanged: same effort and the same request fields as connected mode", () => {
    process.env.MANTHAN_MODE = "connected";
    const before = llamaReasoningBudgetFields({ modelId: "qwen3.5-9b", reasoningEffort: "high" });
    const effortBefore = agentReasoningEffortForJob("qwen3.5-9b", "high");
    process.env.MANTHAN_MODE = "local";
    expect(llamaReasoningBudgetFields({ modelId: "qwen3.5-9b", reasoningEffort: "high" })).toEqual(before);
    expect(agentReasoningEffortForJob("qwen3.5-9b", "high")).toBe(effortBefore);
    expect(before?.chat_template_kwargs).toEqual({ enable_thinking: false });
  });

  test("Anthropic thinking reaches the job for gpt-oss 20B only; OpenAI reasoning_effort passes through", () => {
    process.env.MANTHAN_MODE = "local";
    const body = {
      model: "gpt-oss-20b",
      max_tokens: 256,
      thinking: { type: "enabled", budget_tokens: 20000 },
      messages: [{ role: "user", content: "Why is the sky blue?" }],
    };
    const gpt = anthropicRequestToAgentJob({ body, headers: {}, jobId: "msg_1", loadedModelId: "gpt-oss-20b" });
    expect(gpt.ok && gpt.request.job.reasoning_effort).toBe("high");
    const other = anthropicRequestToAgentJob({ body, headers: {}, jobId: "msg_2", loadedModelId: "qwen3.5-9b" });
    expect(other.ok && other.request.job.reasoning_effort).toBeUndefined();
    const oai = openAiRequestToAgentJob({
      body: { model: "gpt-oss-20b", reasoning_effort: "low", messages: [{ role: "user", content: "hi" }] },
      headers: {},
      jobId: "chatcmpl-1",
      loadedModelId: "gpt-oss-20b",
    });
    expect(oai.ok && oai.request.job.reasoning_effort).toBe("low");
  });
});
