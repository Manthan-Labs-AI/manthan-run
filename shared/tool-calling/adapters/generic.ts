import type { ModelToolAdapter } from "../types";
import { extractAllForTools } from "./common";
import { createMarkupSentinelStreamParser } from "./markup-stream";

/** Generic fallback across known markup styles. */
export const genericAdapter: ModelToolAdapter = {
  id: "generic",
  extractFromText(text, ctx) {
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser: createMarkupSentinelStreamParser,
};
