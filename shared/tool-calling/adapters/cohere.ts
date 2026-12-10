import type {
  ModelToolAdapter,
  ParsedToolAttempt,
  ToolCallingContext,
  ToolStreamEmit,
} from "../types";
import {
  extractAllForTools,
  extractCohereActions,
  extractStructuredMarkup,
} from "./common";
import { newToolCallId, argsToString } from "../schema";
import {
  isPartialNorthSpecialToken,
  stripNorthReasoningMarkers,
} from "../utils";

/**
 * Cohere2MoE / North Mini Code:
 *   <|START_THINKING|>…<|END_THINKING|>
 *   <|START_ACTION|>[{"tool_call_id","tool_name","parameters"}]<|END_ACTION|>
 *   or <|START_TEXT|>…<|END_TEXT|>
 *   or Hermes/Qwen fallback: <tool_call>{"name","arguments"}</tool_call>
 *
 * With tools offered:
 * - Reasoning is never streamed as assistant content; thinking bodies stream
 *   live on the `reasoning` emit channel (display-only, DeepSeek-style).
 * - Free prose ("Let me explore…") is held - not a completed action.
 * - START_TEXT bodies stream as content and stay with ACTION / <tool_call>.
 * - Thinking before END_THINKING is never assistant content.
 */
export const cohereAdapter: ModelToolAdapter = {
  id: "cohere",
  extractFromText(text, ctx) {
    const native = extractCohereActions(text);
    if (native.attempts.length > 0) {
      return {
        // START_TEXT only. extractCohereActions already drops thinking and
        // free prose before START_ACTION; keep the visible channel.
        content: native.content || "",
        attempts: native.attempts,
      };
    }
    const cleaned = stripNorthReasoningMarkers(native.content || text);
    const fallback = extractAllForTools(cleaned, ctx.tools);
    if (fallback.attempts.length > 0) {
      return { content: "", attempts: fallback.attempts };
    }
    return {
      content: stripNorthReasoningMarkers(fallback.content),
      attempts: [],
    };
  },
  createStreamParser(ctx: ToolCallingContext) {
    let hold = "";
    const completed: ParsedToolAttempt[] = [];
    const ACTION_OPEN = "<|START_ACTION|>";
    const ACTION_CLOSE = "<|END_ACTION|>";
    const TOOL_OPEN = "<tool_call>";
    const TOOL_CLOSE = "</tool_call>";
    const TEXT_OPEN = "<|START_TEXT|>";
    const TEXT_CLOSE = "<|END_TEXT|>";
    const THINK_OPEN = "<|START_THINKING|>";
    const THINK_CLOSE = "<|END_THINKING|>";
    /**
     * Hold free prose when tools are offered so intention is not read as a
     * completed action.
     *
     * Unlike laguna / gemma4 / the generic sentinel, which now stream narration
     * live so a tool turn is never text-free, this model emits its user-facing
     * text inside explicit START_TEXT markers. Anything outside them is
     * reasoning, and it sometimes omits START_THINKING entirely, so the prefix
     * can only be classified once the closing marker arrives. Streaming it
     * early ships raw reasoning as assistant text.
     */
    const holdFreeProse = ctx.tools.length > 0;
    /** Inside an open thinking block - stream body as `reasoning` (display-only). */
    let inThinking = false;
    const debug = () => process.env.STREAM_CHUNK_DEBUG === "1";

    function emitAttempts(
      attempts: ParsedToolAttempt[],
      out: ToolStreamEmit[],
    ) {
      for (const a of attempts) {
        const id = a.id || newToolCallId();
        const argsJson = argsToString(a.arguments);
        completed.push({ ...a, id });
        out.push({
          tool_calls: [
            {
              index: completed.length - 1,
              id,
              type: "function",
              function: { name: a.name, arguments: argsJson },
            },
          ],
        });
      }
    }

    function emitRawProse(prose: string, out: ToolStreamEmit[]) {
      const cleaned = stripNorthReasoningMarkers(prose);
      if (cleaned.length === 0) return;
      if (debug()) {
        console.log(
          JSON.stringify({
            event: "cohere_stream_emit_content",
            content: cleaned,
          }),
        );
      }
      out.push({ content: cleaned });
    }

    function emitReasoning(text: string, out: ToolStreamEmit[]) {
      if (text.length === 0) return;
      if (debug()) {
        console.log(
          JSON.stringify({
            event: "cohere_stream_emit_reasoning",
            reasoning: text,
          }),
        );
      }
      out.push({ reasoning: text });
    }

    /** Safe emit cut inside an open thinking block (keep partial `<|END_TH…`). */
    function reasoningCutForPartial(): number {
      const i = hold.lastIndexOf("<|");
      if (i >= 0 && isPartialNorthSpecialToken(hold.slice(i))) return i;
      return hold.length;
    }

    function holdCutForPartial(): number {
      const i = hold.lastIndexOf("<|");
      if (i >= 0 && isPartialNorthSpecialToken(hold.slice(i))) return i;
      const toolPartial = hold.lastIndexOf("<");
      if (toolPartial >= 0) {
        const suf = hold.slice(toolPartial);
        const opens = ["<tool_call>", "</tool_call>", "<tool_call"];
        for (const o of opens) {
          if (o.startsWith(suf) && suf.length < o.length) return toolPartial;
        }
        if (
          /^<\/?t(?:o(?:o(?:l(?:_(?:c(?:a(?:l(?:l)?)?)?)?)?)?)?)?$/i.test(suf)
        ) {
          return toolPartial;
        }
      }
      return hold.length;
    }

    return {
      feed(chunk: string): ToolStreamEmit[] {
        if (chunk.length === 0) return [];
        if (debug()) {
          console.log(
            JSON.stringify({ event: "cohere_stream_feed", chunk }),
          );
        }
        hold += chunk;
        const out: ToolStreamEmit[] = [];

        while (hold.length > 0) {
          if (inThinking) {
            const endAt = hold.indexOf(THINK_CLOSE);
            if (endAt >= 0) {
              emitReasoning(hold.slice(0, endAt), out);
              hold = hold.slice(endAt + THINK_CLOSE.length);
              inThinking = false;
              continue;
            }
            // Stream the open thinking body live; keep only a partial-marker tail.
            const cut = reasoningCutForPartial();
            if (cut > 0) {
              emitReasoning(hold.slice(0, cut), out);
              hold = hold.slice(cut);
            }
            break;
          }

          const thinkOpen = hold.indexOf(THINK_OPEN);
          // Orphan END before any START: llama sometimes omits START_THINKING -
          // everything before the END is reasoning.
          const orphanEnd = hold.indexOf(THINK_CLOSE);
          if (orphanEnd >= 0 && (thinkOpen < 0 || orphanEnd < thinkOpen)) {
            emitReasoning(hold.slice(0, orphanEnd), out);
            hold = hold.slice(orphanEnd + THINK_CLOSE.length);
            continue;
          }

          if (thinkOpen >= 0) {
            if (thinkOpen > 0) {
              if (!holdFreeProse) {
                emitRawProse(hold.slice(0, thinkOpen), out);
              }
            }
            hold = hold.slice(thinkOpen + THINK_OPEN.length);
            inThinking = true;
            continue;
          }

          const actionAt = hold.indexOf(ACTION_OPEN);
          const toolAt = hold.toLowerCase().indexOf(TOOL_OPEN);
          const textAt = hold.indexOf(TEXT_OPEN);

          type Hit = { kind: "action" | "tool" | "text"; at: number };
          const hits: Hit[] = [];
          if (actionAt >= 0) hits.push({ kind: "action", at: actionAt });
          if (toolAt >= 0) hits.push({ kind: "tool", at: toolAt });
          if (textAt >= 0) hits.push({ kind: "text", at: textAt });
          hits.sort((a, b) => a.at - b.at);

          if (hits.length === 0) {
            if (holdFreeProse) {
              // Keep free prose buffered; only wait on partial special tokens.
              break;
            }
            const cut = holdCutForPartial();
            if (cut > 0) {
              emitRawProse(hold.slice(0, cut), out);
              hold = hold.slice(cut);
            }
            break;
          }

          const hit = hits[0]!;
          if (hit.at > 0) {
            // Intention / reasoning residue before a structured marker - drop.
            if (!holdFreeProse) {
              emitRawProse(hold.slice(0, hit.at), out);
            }
            hold = hold.slice(hit.at);
          }

          if (hit.kind === "action") {
            const closeAt = hold.indexOf(ACTION_CLOSE);
            if (closeAt < 0) break;
            const block = hold.slice(0, closeAt + ACTION_CLOSE.length);
            hold = hold.slice(closeAt + ACTION_CLOSE.length);
            const extracted = extractCohereActions(block);
            emitAttempts(extracted.attempts, out);
            continue;
          }

          if (hit.kind === "tool") {
            const closeAt = hold.toLowerCase().indexOf(TOOL_CLOSE);
            if (closeAt < 0) break;
            const block = hold.slice(0, closeAt + TOOL_CLOSE.length);
            hold = hold.slice(closeAt + TOOL_CLOSE.length);
            const extracted = extractStructuredMarkup(block);
            emitAttempts(extracted.attempts, out);
            continue;
          }

          // START_TEXT - the only client-visible assistant prose channel.
          const closeAt = hold.indexOf(TEXT_CLOSE);
          if (closeAt < 0) break;
          const body = hold.slice(TEXT_OPEN.length, closeAt);
          hold = hold.slice(closeAt + TEXT_CLOSE.length);
          emitRawProse(body, out);
        }

        return out;
      },
      finish() {
        const emits: ToolStreamEmit[] = [];
        if (inThinking) {
          // Stream cut mid-thinking - flush remainder as reasoning, not content.
          emitReasoning(hold, emits);
          hold = "";
          inThinking = false;
        }
        const rest = stripNorthReasoningMarkers(hold);
        hold = "";
        const extracted = cohereAdapter.extractFromText(rest, ctx);
        emitAttempts(
          extracted.attempts.filter(
            (a) =>
              !completed.some(
                (c) =>
                  c.name === a.name &&
                  JSON.stringify(c.arguments) === JSON.stringify(a.arguments),
              ),
          ),
          emits,
        );
        const attempts = completed.length ? completed : extracted.attempts;
        if (attempts.length > 0) {
          // START_TEXT already streamed live when present; finish may still
          // hold text extracted with the trailing ACTION from one buffer.
          return {
            content: extracted.content || "",
            attempts,
            emits,
          };
        }
        // No tool call - flush held prose as a final answer (not a fake tool).
        const content = stripNorthReasoningMarkers(
          extracted.content || rest,
        );
        if (content.length > 0) {
          emits.push({ content });
        }
        return { content, attempts: [], emits };
      },
    };
  },
};
