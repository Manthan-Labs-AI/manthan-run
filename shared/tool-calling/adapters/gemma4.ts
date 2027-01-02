/**
 * Google Gemma 4 native tool markup (GGUF / peg-gemma4).
 *
 * Format (decoded specials):
 *   <|tool_call>call:fn{key:<|"|>str<|"|>,n:1}<tool_call|>
 * Optional thinking:
 *   <|channel>thought … <channel|>
 *
 * Used when llama leaks native tokens into `content` instead of
 * structured `tool_calls` (known Gemma4 interop class).
 */

import type {
  ModelToolAdapter,
  ParsedToolAttempt,
  ToolStreamEmit,
} from "../types";
import { numberFromText, parseJsonExact } from "../../exact-json-numbers";
import { extractAllForTools } from "./common";
import { newToolCallId } from "../schema";

const TOOL_OPEN = "<|tool_call>call:";
const TOOL_CLOSE = "<tool_call|>";
const TOOL_CLOSE_ALT = "<turn|>";
const STR_DELIM = "<|\"|>";
const THOUGHT_OPEN = "<|channel>thought";
const THOUGHT_CLOSE = "<channel|>";

export function stripGemma4Thought(text: string): string {
  if (!text) return text;
  let out = text;
  out = out.replace(/<\|channel>thought[\s\S]*?<channel\|>/gi, "");
  // Unclosed trailing thought - drop remainder (stream cut).
  out = out.replace(/<\|channel>thought[\s\S]*$/gi, "");
  out = out.replace(/<channel\|>/gi, "");
  return out;
}

/** Balanced `{…}` starting at `start`, honoring Gemma `<|"|>` string tokens. */
export function balancedGemmaBrace(s: string, start: number): string | null {
  if (start < 0 || start >= s.length || s[start] !== "{") return null;
  let depth = 0;
  let i = start;
  while (i < s.length) {
    if (s.startsWith(STR_DELIM, i)) {
      i += STR_DELIM.length;
      const end = s.indexOf(STR_DELIM, i);
      if (end < 0) return null;
      i = end + STR_DELIM.length;
      continue;
    }
    const ch = s[i]!;
    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) return s.slice(start, i + 1);
    }
    i++;
  }
  return null;
}

function skipWs(s: string, i: number): number {
  while (i < s.length && /\s/.test(s[i]!)) i++;
  return i;
}

/**
 * A JSON object inside the call braces, `call:Bash{{"command":"ls"}}`, or
 * JSON pairs in place of Gemma pairs, `call:Bash{"command":"ls"}`. Gemma keys
 * are bare, so a body opening with `{` or `"` is not Gemma syntax.
 */
function jsonArgBody(body: string): Record<string, unknown> | null {
  const t = body.trim();
  if (!t.startsWith("{") && !t.startsWith('"')) return null;
  try {
    const parsed = parseJsonExact(t.startsWith("{") ? t : `{${t}}`) as unknown;
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** Parse Gemma4 arg body (inside outer braces). */
export function parseGemma4ArgBody(body: string): Record<string, unknown> {
  const json = jsonArgBody(body);
  if (json) return json;
  const out: Record<string, unknown> = {};
  let i = 0;
  const s = body;
  while (i < s.length) {
    i = skipWs(s, i);
    if (i >= s.length || s[i] === "}") break;
    if (s[i] === ",") {
      i++;
      continue;
    }
    const keyStart = i;
    while (i < s.length && /[A-Za-z0-9_.-]/.test(s[i]!)) i++;
    const key = s.slice(keyStart, i);
    i = skipWs(s, i);
    if (!key || s[i] !== ":") break;
    i++; // :
    i = skipWs(s, i);
    const parsed = parseGemma4Value(s, i);
    if (!parsed) break;
    out[key] = parsed.value;
    i = parsed.next;
  }
  return out;
}

function parseGemma4Value(
  s: string,
  i: number,
): { value: unknown; next: number } | null {
  i = skipWs(s, i);
  if (i >= s.length) return null;

  if (s.startsWith(STR_DELIM, i)) {
    i += STR_DELIM.length;
    const end = s.indexOf(STR_DELIM, i);
    if (end < 0) return null;
    return { value: s.slice(i, end), next: end + STR_DELIM.length };
  }

  if (s[i] === "{") {
    const raw = balancedGemmaBrace(s, i);
    if (!raw) return null;
    return {
      value: parseGemma4ArgBody(raw.slice(1, -1)),
      next: i + raw.length,
    };
  }

  if (s[i] === "[") {
    const arr: unknown[] = [];
    let j = i + 1;
    while (j < s.length) {
      j = skipWs(s, j);
      if (s[j] === "]") {
        j++;
        break;
      }
      if (s[j] === ",") {
        j++;
        continue;
      }
      const el = parseGemma4Value(s, j);
      if (!el) return null;
      arr.push(el.value);
      j = el.next;
    }
    return { value: arr, next: j };
  }

  if (s.startsWith("true", i) && !/[A-Za-z0-9_]/.test(s[i + 4] || "")) {
    return { value: true, next: i + 4 };
  }
  if (s.startsWith("false", i) && !/[A-Za-z0-9_]/.test(s[i + 5] || "")) {
    return { value: false, next: i + 5 };
  }
  if (s.startsWith("null", i) && !/[A-Za-z0-9_]/.test(s[i + 4] || "")) {
    return { value: null, next: i + 4 };
  }

  // number
  const num = s.slice(i).match(/^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/);
  if (num) {
    return { value: numberFromText(num[0]) ?? num[0], next: i + num[0].length };
  }

  // bare identifier / fallback until comma or end
  const bareStart = i;
  while (i < s.length && s[i] !== "," && s[i] !== "}" && s[i] !== "]") i++;
  const bare = s.slice(bareStart, i).trim();
  if (!bare) return null;
  return { value: bare, next: i };
}

export function extractGemma4ToolCalls(text: string): {
  content: string;
  attempts: ParsedToolAttempt[];
} {
  const attempts: ParsedToolAttempt[] = [];
  if (!text || !text.includes("<|tool_call>")) {
    return { content: stripGemma4Thought(text || ""), attempts };
  }

  let out = "";
  let i = 0;
  while (i < text.length) {
    const start = text.indexOf(TOOL_OPEN, i);
    if (start < 0) {
      out += text.slice(i);
      break;
    }
    out += text.slice(i, start);
    let p = start + TOOL_OPEN.length;
    const nameMatch = text.slice(p).match(/^([A-Za-z0-9_.-]+)/);
    if (!nameMatch) {
      out += text[start]!;
      i = start + 1;
      continue;
    }
    const name = nameMatch[1]!;
    p += name.length;
    if (text[p] !== "{") {
      out += text.slice(start, p);
      i = p;
      continue;
    }
    const brace = balancedGemmaBrace(text, p);
    if (!brace) {
      // Incomplete - leave remainder as content for stream finish retry.
      out += text.slice(start);
      i = text.length;
      break;
    }
    p += brace.length;
    if (text.startsWith(TOOL_CLOSE, p)) p += TOOL_CLOSE.length;
    else if (text.startsWith(TOOL_CLOSE_ALT, p)) p += TOOL_CLOSE_ALT.length;

    const args = parseGemma4ArgBody(brace.slice(1, -1));
    attempts.push({
      name,
      arguments: args,
      source: "gemma4_tool_call",
    });
    i = p;
  }

  return {
    content: stripGemma4Thought(out).trim(),
    attempts,
  };
}

export const gemma4Adapter: ModelToolAdapter = {
  id: "gemma4",
  extractFromText(text, ctx) {
    const gemma = extractGemma4ToolCalls(text);
    if (gemma.attempts.length > 0) return gemma;
    // Fall through to shared multi-format extractors (Hermes/XML/etc).
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser(ctx) {
    let hold = "";
    const completed: ParsedToolAttempt[] = [];

    function isPartialOpen(suffix: string): boolean {
      if (!suffix.startsWith("<")) return false;
      const tokens = [
        TOOL_OPEN,
        TOOL_CLOSE,
        TOOL_CLOSE_ALT,
        THOUGHT_OPEN,
        THOUGHT_CLOSE,
        STR_DELIM,
        "<|tool_call>",
        "<|channel>",
      ];
      for (const tok of tokens) {
        if (tok.startsWith(suffix) && suffix.length < tok.length) return true;
      }
      return false;
    }

    /**
     * Narration outside tool markup streams straight through. It used to be
     * withheld and then dropped whenever a call parsed, on the theory that a
     * plan is an intention rather than a result. For a coding client that text
     * *is* the turn: Claude Code renders it and injects a "no visible output"
     * nudge when a turn has none, which derails the run. Emitted prose is never
     * re-parsed for calls (finish only scans the unemitted tail), so showing it
     * cannot duplicate a tool call.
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

        // Drop complete thought blocks immediately.
        hold = hold.replace(/<\|channel>thought[\s\S]*?<channel\|>/gi, "");

        while (hold.length > 0) {
          // Hold unfinished thought.
          const thoughtIdx = hold.search(/<\|channel>thought/i);
          if (thoughtIdx === 0) {
            if (!/<channel\|>/i.test(hold)) return out; // wait
            hold = hold.replace(/<\|channel>thought[\s\S]*?<channel\|>/i, "");
            continue;
          }

          const start = hold.indexOf(TOOL_OPEN);
          if (start < 0) {
            // Hold possible partial special token at end.
            let cut = hold.length;
            const lt = hold.lastIndexOf("<");
            if (lt >= 0 && isPartialOpen(hold.slice(lt))) cut = lt;
            // Also hold if thought opener may be forming after prose.
            if (thoughtIdx > 0) cut = Math.min(cut, thoughtIdx);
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

          // Need full call:name{…}close
          const afterOpen = TOOL_OPEN.length;
          const nameMatch = hold.slice(afterOpen).match(/^([A-Za-z0-9_.-]+)/);
          if (!nameMatch) {
            if (hold.length < TOOL_OPEN.length + 32) return out;
            // Not a valid call - emit as content and advance.
            emitProse(hold.slice(0, 1), out);
            hold = hold.slice(1);
            continue;
          }
          const name = nameMatch[1]!;
          let p = afterOpen + name.length;
          if (hold[p] !== "{") {
            if (p >= hold.length) return out;
            emitProse(hold.slice(0, 1), out);
            hold = hold.slice(1);
            continue;
          }
          const brace = balancedGemmaBrace(hold, p);
          if (!brace) return out; // wait for more
          p += brace.length;
          let closed = false;
          if (hold.startsWith(TOOL_CLOSE, p)) {
            p += TOOL_CLOSE.length;
            closed = true;
          } else if (hold.startsWith(TOOL_CLOSE_ALT, p)) {
            p += TOOL_CLOSE_ALT.length;
            closed = true;
          }
          if (!closed && p >= hold.length) return out;

          const args = parseGemma4ArgBody(brace.slice(1, -1));
          const id = newToolCallId();
          completed.push({
            name,
            arguments: args,
            id,
            source: "gemma4_stream",
          });
          out.push({
            tool_calls: [
              {
                index: completed.length - 1,
                id,
                type: "function",
                function: {
                  name,
                  arguments: JSON.stringify(args),
                },
              },
            ],
          });
          hold = hold.slice(p);
        }
        return out;
      },
      finish() {
        const emits: ToolStreamEmit[] = [];
        const extracted = gemma4Adapter.extractFromText(hold, ctx);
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
          return {
            content: "",
            attempts: completed,
            emits,
          };
        }
        const content = stripGemma4Thought(extracted.content || "");
        if (content) emits.push({ content });
        return {
          content,
          attempts: [],
          emits,
        };
      },
    };
  },
};
