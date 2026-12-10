import type { ModelToolAdapter } from "../types";
import { extractAllForTools } from "./common";
import { createMarkupSentinelStreamParser } from "./markup-stream";

/** Llama 3.x / Meta tool formats. */
export const llamaAdapter: ModelToolAdapter = {
  id: "llama",
  extractFromText(text, ctx) {
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser: createMarkupSentinelStreamParser,
};
