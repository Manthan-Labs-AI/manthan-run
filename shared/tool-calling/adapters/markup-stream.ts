/**
 * Shared streaming guard for adapters without a native stream parser.
 *
 * `createToolStreamAdapter` emits content tokens straight to the client when an
 * adapter has no stream parser:
 *
 *   if (sawNative || !xmlParser) return [{ content: token }];
 *
 * The final result is still correct, because `finalizeModelToolOutput` re-runs
 * the extractors over the whole buffer. But the tokens already went out, so the
 * client renders raw tool markup as assistant text and the call never runs.
 *
 * This parser is a sentinel, not a grammar. It streams prose untouched until a
 * known tool-open marker appears, then withholds everything from that point and
 * lets the shared extractors parse the complete text at finish. Models that
 * never emit markup stream exactly as before.
 *
 * Markers are literals only. Request-scoped extractors also salvage `<toolname>`
 * tags, but a tool named `write` or `read` collides with ordinary prose and
 * generated markup, and a false positive here withholds real output.
 */

import type {
  ModelToolAdapter,
  ParsedToolAttempt,
  ToolStreamEmit,
  ToolCallingContext,
} from "../types";
import { extractAllForTools } from "./common";

/** Literal openers recognized by the shared extractors in ./common. */
export const TOOL_MARKUP_MARKERS = [
  "<tool_call>",
  "<tool_call ",
  "<|tool_call>",
  "[TOOL_CALLS]",
  "<|START_ACTION|>",
  "<function_call",
  "<function-call",
  "<function=",
  "<function ",
  "<function_calls>",
] as const;

/** Index of the earliest marker in `s`, or -1. */
export function earliestMarkerIndex(s: string): number {
  let best = -1;
  for (const m of TOOL_MARKUP_MARKERS) {
    const i = s.indexOf(m);
    if (i >= 0 && (best < 0 || i < best)) best = i;
  }
  return best;
}

/**
 * Length of the trailing run of `s` that could still grow into a marker.
 * Held back so a marker split across chunks is not emitted piecemeal.
 */
export function partialMarkerSuffixLength(s: string): number {
  const max = Math.max(...TOOL_MARKUP_MARKERS.map((m) => m.length)) - 1;
  const start = Math.max(0, s.length - max);
  for (let i = start; i < s.length; i++) {
    const suffix = s.slice(i);
    for (const m of TOOL_MARKUP_MARKERS) {
      if (m.length > suffix.length && m.startsWith(suffix)) {
        return s.length - i;
      }
    }
  }
  return 0;
}

export function createMarkupSentinelStreamParser(
  ctx: ToolCallingContext,
): NonNullable<ReturnType<NonNullable<ModelToolAdapter["createStreamParser"]>>> {
  let hold = "";
  let buffered = "";
  let armed = false;

  /**
   * Narration outside tool markup streams straight through. It used to be
   * withheld and then dropped whenever a call parsed, on the theory that the
   * prose described an intention rather than a result. For a coding client that
   * text *is* the turn: Claude Code renders it and injects a "no visible output"
   * nudge when a turn has none, which derails the run. Emitted prose is never
   * re-parsed for calls (finish only scans from the marker onward), so showing
   * it cannot duplicate a tool call.
   */
  function emitProse(prose: string, out: ToolStreamEmit[]) {
    if (!prose) return;
    out.push({ content: prose });
  }

  return {
    feed(chunk: string): ToolStreamEmit[] {
      if (!chunk) return [];
      if (armed) {
        buffered += chunk;
        return [];
      }

      hold += chunk;
      const out: ToolStreamEmit[] = [];

      const idx = earliestMarkerIndex(hold);
      if (idx >= 0) {
        emitProse(hold.slice(0, idx), out);
        buffered = hold.slice(idx);
        hold = "";
        armed = true;
        return out;
      }

      const keep = partialMarkerSuffixLength(hold);
      const cut = hold.length - keep;
      if (cut > 0) {
        emitProse(hold.slice(0, cut), out);
        hold = hold.slice(cut);
      }
      return out;
    },

    finish() {
      const emits: ToolStreamEmit[] = [];
      const text = armed ? buffered : hold;
      hold = "";
      buffered = "";

      const extracted = extractAllForTools(text, ctx.tools);
      const attempts: ParsedToolAttempt[] = extracted.attempts;
      if (attempts.length > 0) {
        return { content: "", attempts, emits };
      }

      // Nothing parsed, so nothing was really markup. Release what was withheld.
      const content = extracted.content || "";
      if (content) emits.push({ content });
      return { content, attempts: [], emits };
    },
  };
}
