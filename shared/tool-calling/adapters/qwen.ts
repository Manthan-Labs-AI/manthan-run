import type { ModelToolAdapter } from "../types";
import { extractAllForTools } from "./common";
import { createMarkupSentinelStreamParser } from "./markup-stream";

/** Qwen / ChatML `<tool_call>` markup. */
export const qwenAdapter: ModelToolAdapter = {
  id: "qwen",
  extractFromText(text, ctx) {
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser: createMarkupSentinelStreamParser,
};

/**
 * Hermes tool calls: `<tool_call>{"name","arguments"}</tool_call>`.
 * Same extractor as Qwen ChatML. Separate id so Mellum is not labeled Qwen3-Coder.
 */
export const hermesAdapter: ModelToolAdapter = {
  id: "hermes",
  extractFromText(text, ctx) {
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser: createMarkupSentinelStreamParser,
};
