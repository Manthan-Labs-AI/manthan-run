/**
 * Poolside Laguna streaming support for native tool markup:
 *
 *   <tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value>…</tool_call>
 *
 * The parsing itself lives in ./common (extractArgKeyToolCalls) so every model
 * gets it from the shared extractors regardless of model id. What is specific
 * here is the *stream* parser: the pipeline emits content tokens straight to
 * the client when an adapter has none, so without this the markup reaches the
 * client as assistant text, the edit never runs, and the model re-reads and
 * retries the same file.
 */

import type { ModelToolAdapter, ParsedToolAttempt, ToolStreamEmit } from "../types";
import {
  extractAllForTools,
  extractArgKeyToolCalls,
  parseArgKeyToolCall,
} from "./common";
import { newToolCallId } from "../schema";

const TOOL_OPEN = "<tool_call>";
const TOOL_CLOSE = "</tool_call>";

export const lagunaAdapter: ModelToolAdapter = {
  id: "laguna",
  extractFromText(text, ctx) {
    const native = extractArgKeyToolCalls(text, ctx.tools);
    if (native.attempts.length > 0) return native;
    // Fall through to shared extractors (Hermes JSON, XML, mangled names).
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser(ctx) {
    let hold = "";
    const completed: ParsedToolAttempt[] = [];

    function isPartialOpen(suffix: string): boolean {
      return TOOL_OPEN.startsWith(suffix) && suffix.length < TOOL_OPEN.length;
    }

    /**
     * Narration outside tool markup streams straight through. It used to be
     * withheld and then dropped whenever a call parsed, on the theory that
     * "I'll run bash" is an intention rather than a result. For a coding client
     * that text *is* the turn: Claude Code renders it and injects a "no visible
     * output" nudge when a turn has none, which derails the run. Emitted prose
     * is never re-parsed for calls (finish only scans the unemitted tail), so
     * showing it cannot duplicate a tool call.
     */
    function emitProse(prose: string, out: ToolStreamEmit[]) {
      if (!prose) return;
      out.push({ content: prose });
    }

    return {
      feed(chunk: string): ToolStreamEmit[] {
        if (!chunk) return [];
        hold += chunk;
        const out: ToolStreamEmit[] = [];

        while (hold.length > 0) {
          const start = hold.indexOf(TOOL_OPEN);
          if (start < 0) {
            let cut = hold.length;
            const lt = hold.lastIndexOf("<");
            if (lt >= 0 && isPartialOpen(hold.slice(lt))) cut = lt;
            if (cut > 0) {
              const prose = hold.slice(0, cut);
              hold = hold.slice(cut);
              emitProse(prose, out);
            }
            break;
          }

          if (start > 0) {
            emitProse(hold.slice(0, start), out);
            hold = hold.slice(start);
          }

          const close = hold.indexOf(TOOL_CLOSE);
          if (close < 0) return out; // wait for the whole call
          const end = close + TOOL_CLOSE.length;
          const parsed = parseArgKeyToolCall(hold.slice(0, end), ctx.tools);
          if (!parsed) {
            emitProse(hold.slice(0, end), out);
            hold = hold.slice(end);
            continue;
          }

          const id = newToolCallId();
          completed.push({ ...parsed, id });
          out.push({
            tool_calls: [
              {
                index: completed.length - 1,
                id,
                type: "function",
                function: {
                  name: parsed.name,
                  arguments: JSON.stringify(parsed.arguments),
                },
              },
            ],
          });
          hold = hold.slice(end);
        }
        return out;
      },
      finish() {
        const emits: ToolStreamEmit[] = [];
        const extracted = lagunaAdapter.extractFromText(hold, ctx);
        hold = "";
        for (const a of extracted.attempts) {
          const dup = completed.some(
            (c) =>
              c.name === a.name &&
              JSON.stringify(c.arguments) === JSON.stringify(a.arguments),
          );
          if (!dup) completed.push(a);
        }
        if (completed.length > 0) {
          return { content: "", attempts: completed, emits };
        }
        const content = extracted.content || "";
        if (content) emits.push({ content });
        return { content, attempts: [], emits };
      },
    };
  },
};
