import { describe, expect, test, beforeEach } from "bun:test";
import {
  attachSglangQwen35ThinkingBudgetFields,
  resetLocalQwen35ThinkingBudgetCacheForTests,
  resolveQwen35ThinkingBudgetProcessorJson,
  shouldSendSglangThinkingBudget,
} from "./sglang-thinking-budget";

const noLocalPy = {
  INFER_POOL_SGLANG_VENV: "/nonexistent-venv-for-test",
  SGLANG_PYTHON: "/nonexistent-python-for-test",
} as const;

describe("shouldSendSglangThinkingBudget", () => {
  beforeEach(() => {
    resetLocalQwen35ThinkingBudgetCacheForTests();
  });

  test("disabled for other models", () => {
    expect(shouldSendSglangThinkingBudget("laguna-s-2.1", {})).toBe(false);
    expect(shouldSendSglangThinkingBudget("gpt-oss-120b", {})).toBe(false);
  });

  test("ENABLE alone does not send committed Mac hex (needs local dill)", () => {
    expect(
      shouldSendSglangThinkingBudget("qwen3.5-122b-a10b", {
        SGLANG_ENABLE_THINKING_BUDGET: "1",
        ...noLocalPy,
      }),
    ).toBe(false);
  });

  test("env override enables send without local dill", () => {
    expect(
      shouldSendSglangThinkingBudget("qwen3.5-122b-a10b", {
        SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR:
          '{"callable":"' + "a".repeat(40) + '"}',
        ...noLocalPy,
      }),
    ).toBe(true);
  });

  test("opt-out via SGLANG_SKIP_THINKING_BUDGET", () => {
    expect(
      shouldSendSglangThinkingBudget("qwen3.5-122b-a10b", {
        SGLANG_SKIP_THINKING_BUDGET: "1",
        SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR:
          '{"callable":"' + "a".repeat(40) + '"}',
      }),
    ).toBe(false);
    expect(
      shouldSendSglangThinkingBudget("qwen3.5-122b-a10b", {
        VLLM_SKIP_THINKING_TOKEN_BUDGET: "1",
        SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR:
          '{"callable":"' + "a".repeat(40) + '"}',
      }),
    ).toBe(false);
  });

  test("default without local dill stays off", () => {
    expect(
      shouldSendSglangThinkingBudget("qwen3.5-122b-a10b", { ...noLocalPy }),
    ).toBe(false);
  });
});

describe("attachSglangQwen35ThinkingBudgetFields", () => {
  beforeEach(() => {
    resetLocalQwen35ThinkingBudgetCacheForTests();
  });

  test("ENABLE without local dill attaches nothing", () => {
    const body: Record<string, unknown> = {};
    attachSglangQwen35ThinkingBudgetFields(body, 512, {
      SGLANG_ENABLE_THINKING_BUDGET: "1",
      ...noLocalPy,
    });
    expect(body.custom_logit_processor).toBeUndefined();
    expect(body.custom_params).toBeUndefined();
  });

  test("env override for processor hex", () => {
    const body: Record<string, unknown> = {};
    const override = '{"callable":"' + "b".repeat(40) + '"}';
    attachSglangQwen35ThinkingBudgetFields(body, 2048, {
      SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR: override,
      ...noLocalPy,
    });
    expect(body.custom_logit_processor).toBe(override);
    expect(body.custom_params).toEqual({ thinking_budget: 2048 });
  });

  test("resolve returns null when nothing available", () => {
    expect(resolveQwen35ThinkingBudgetProcessorJson({ ...noLocalPy })).toBeNull();
  });
});
