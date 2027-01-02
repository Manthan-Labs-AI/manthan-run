/** Shared text utilities for model tool adapters. */
import { numberFromText, parseJsonExact } from "../exact-json-numbers";

export function stripAssistantMessageWrappers(text: string): string {
  if (!text) return text;
  let out = text;
  out = out.replace(/<\/?assistant_message\b[^>]*>/gi, "");
  out = out.replace(/<\/?final_answer\b[^>]*>/gi, "");
  const sole = out.match(/^\s*<assistant>\s*([\s\S]*?)\s*<\/assistant>\s*$/i);
  if (sole) out = sole[1] || "";
  // Cohere / North Mini Code turn chrome (keep START_TEXT / START_ACTION bodies
  // for extractors; strip role wrappers that otherwise leak into OpenAI content).
  out = out.replace(/<\|START_OF_TURN_TOKEN\|>/g, "");
  out = out.replace(/<\|END_OF_TURN_TOKEN\|>/g, "");
  out = out.replace(/<\|CHATBOT_TOKEN\|>/g, "");
  out = out.replace(/<\|USER_TOKEN\|>/g, "");
  out = out.replace(/<\|SYSTEM_TOKEN\|>/g, "");
  // Do NOT trim - streamed BPE tokens often carry a leading space (" doing").
  return out;
}

/**
 * Assistant replied with a plan / clarification / file dump instead of
 * calling edit/write. Used to trigger a one-shot forced tool retry.
 */
export function looksLikeToolAvoidanceProse(content: string): boolean {
  const t = (content || "").trim();
  if (t.length < 48) return false;
  // Structured tool markup in content is recovered elsewhere - not avoidance.
  if (/<tool_call\b|<\/tool_call>|<function\s*=/i.test(t)) return false;
  if (
    /\b(please (provide|describe|specify|confirm|share)|i need to know what|tell me what (changes|updates)|what (would you like|do you want) to (change|make|update))\b/i.test(
      t,
    )
  ) {
    return true;
  }
  if (
    /\b(plan for|here'?s (my |the )?plan|##\s*plan|i('ll| will) (start|begin|overhaul|introduce|restructure)|multi-step|phase\s*\d)\b/i.test(
      t,
    )
  ) {
    return true;
  }
  // gpt-oss / OpenCode: long outline then "let's write …" without a tool call.
  if (
    /\b(let'?s start writing(\s+\S+)?|proceed with file creation|add test files|create (the )?(following )?files?)\b/i.test(
      t,
    )
  ) {
    return true;
  }
  // Laguna / Claude Code: "let me check that type" then end_turn (manual mode).
  if (
    t.length > 80 &&
    /\b(let me (look|check|read|examine|inspect|open|see)|i('ll| will) (look|check|read|examine|inspect)|need to (look|check|read|examine))\b/i.test(
      t,
    )
  ) {
    return true;
  }
  if (
    /\bsrc\/[\w./-]+\.(ts|tsx|js|py)\b/i.test(t) &&
    /\b(create|implement|write|add)\b/i.test(t) &&
    t.length > 200
  ) {
    return true;
  }
  // Numbered implementation outline without a tool call.
  if (
    /(?:^|\n)\s*\d+\.\s+\*\*[^*]+\*\*/.test(t) &&
    /\b(implement|component|layout|theme|refactor|overhaul)\b/i.test(t)
  ) {
    return true;
  }
  // Thinking models often paste Cargo.toml / main.rs as markdown fences
  // instead of calling write/edit (OpenCode Build).
  const fenceCount = (t.match(/```/g) || []).length;
  if (
    fenceCount >= 2 &&
    /\b(write (the )?content for|here('s| is) (the )?(full )?(contents?|code) for|create (the )?files?|let'?s write)\b/i.test(
      t,
    )
  ) {
    return true;
  }
  if (
    fenceCount >= 2 &&
    t.length > 200 &&
    /\b(fn main|\[package\]|package\.json|cargo\.toml|export (default|function)|#include )\b/i.test(
      t,
    )
  ) {
    return true;
  }
  return false;
}

/** True when the request tool list includes file mutation tools. */
export function requestHasMutationTools(tools: unknown): boolean {
  if (!Array.isArray(tools)) return false;
  for (const t of tools) {
    if (!t || typeof t !== "object") continue;
    const fn = (t as { function?: { name?: string }; name?: string }).function;
    const name =
      (typeof fn?.name === "string" && fn.name) ||
      (typeof (t as { name?: string }).name === "string"
        ? (t as { name: string }).name
        : "");
    const n = name.toLowerCase();
    if (
      n === "edit" ||
      n === "write" ||
      n === "str_replace" ||
      n === "search_replace" ||
      n === "apply_patch" ||
      n.endsWith("_edit") ||
      n.endsWith("_write")
    ) {
      return true;
    }
  }
  return false;
}

export type ToolAvoidanceChatTurn = {
  role: string;
  content?: string;
  tool_calls?: unknown[];
  tool_call_id?: string;
  name?: string;
};

export type ToolAvoidanceRetryTrigger =
  | "plan_prose"
  | "gpt_oss_stop_without_tools"
  | "output_length"
  | "failed_tool_pending";

/** Max silent retries per inference job (gpt-oss/SGLang needs more - no tool_choice=required). */
export function maxToolAvoidanceRetries(sglangGptOss: boolean): number {
  return sglangGptOss ? 3 : 2;
}

/** Tool result body looks like a failed command / build / mutation. */
export function toolOutputLooksFailed(
  name: string | undefined,
  content: string,
): boolean {
  const c = content || "";
  if (!c.trim()) return false;
  if (/\[ERROR\]/i.test(c)) return true;
  if (
    /\b(command failed|exit code\s*[1-9]\d*|ECONNREFUSED|ENOENT|permission denied|timed out)\b/i.test(
      c,
    )
  ) {
    return true;
  }
  const n = (name || "").toLowerCase();
  const shellish =
    n === "bash" ||
    n === "shell" ||
    n === "run_terminal_cmd" ||
    /\b(bun run build|npm run build|pnpm build|yarn build|tsc -b)\b/i.test(c);
  if (shellish) {
    if (/\berror TS\d+\b/i.test(c)) return true;
    if (/\bBuild failed\b/i.test(c)) return true;
    if (/\berror during build\b/i.test(c)) return true;
    if (/\[UNRESOLVED_IMPORT\]/i.test(c)) return true;
    if (/✗/.test(c) && /\bfailed\b/i.test(c)) return true;
  }
  if (/failed/i.test(c) && (shellish || /tool|command|exec/i.test(c))) {
    return true;
  }
  return false;
}

/** Last tool message in history (before trailing user turns) failed. */
export function lastToolMessageFailed(
  messages: ToolAvoidanceChatTurn[],
): { name: string; snippet: string } | null {
  let i = messages.length - 1;
  while (i >= 0 && messages[i]?.role === "user") i--;
  const m = messages[i];
  if (!m || m.role !== "tool") return null;
  const content = m.content || "";
  if (!toolOutputLooksFailed(m.name, content)) return null;
  return {
    name: m.name || "tool",
    snippet: content.slice(0, 240).trim(),
  };
}

export function toolAvoidanceNudge(input: {
  sglangGptOss: boolean;
  /** 0-based retry index (0 = first retry after initial stop). */
  attempt: number;
  failedTool?: { name: string; snippet: string } | null;
}): string {
  const bashFailed =
    input.failedTool != null && /bash|shell|terminal/i.test(input.failedTool.name);

  if (input.sglangGptOss) {
    if (input.attempt >= 2) {
      if (bashFailed) {
        return (
          "[MANTHAN] Build is still failing. Immediately call bash (e.g. bun run build), " +
          "then edit or write to fix errors. No prose - emit the tool call only."
        );
      }
      return (
        "[MANTHAN] You must call a tool now (glob, read, bash, edit, or write). " +
        "Third attempt - emit the tool call immediately with zero explanation."
      );
    }
    if (input.attempt >= 1) {
      if (bashFailed) {
        return (
          "[MANTHAN] Last bash failed. Read the error, edit or write files to fix it, " +
          "then run bash again. Call a tool now - do not reply in prose."
        );
      }
      return (
        "[MANTHAN] Your turn ended without tools again. Call exactly one tool now " +
        "(read, bash, edit, or write). No plan, no questions."
      );
    }
    if (bashFailed) {
      return (
        "[MANTHAN] The last bash command failed. Fix the errors with edit/write, " +
        "then rerun bash. Invoke a tool now - do not stop."
      );
    }
    return (
      "[MANTHAN] Your previous turn finished without a tool call. Immediately " +
      "invoke one tool now (glob, read, bash, edit, or write). Do not explain " +
      "the instruction, do not plan in prose - emit the tool call only."
    );
  }

  if (input.attempt >= 1) {
    if (bashFailed) {
      return (
        "[MANTHAN] Last bash failed. Call edit or write to fix the errors, then bash. " +
        "Use the edit or write tool now with concrete filePath/oldString/newString."
      );
    }
    return (
      "[MANTHAN] Do not write a plan or ask clarifying questions. " +
      "Call the edit or write tool now with concrete filePath/oldString/newString."
    );
  }
  return (
    "[MANTHAN] Do not write a plan, ask clarifying questions, or paste file " +
    "contents as markdown in chat. Call the edit or write tool now with " +
    "concrete filePath/oldString/newString (or write contents)."
  );
}

export function planToolAvoidanceRetry(input: {
  messages: ToolAvoidanceChatTurn[];
  content: string;
  finishReason: string;
  hasToolCalls: boolean;
  hasTools: boolean;
  tools: unknown;
  isGptOss: boolean;
  sglangGptOss: boolean;
  attempt: number;
}): {
  trigger: ToolAvoidanceRetryTrigger;
  nudge: string;
  toolChoice: "auto" | "required";
} | null {
  const max = maxToolAvoidanceRetries(input.sglangGptOss);
  if (input.attempt >= max) return null;
  const lastUser = [...input.messages].reverse().find((m) => m.role === "user");
  const asked = String(lastUser?.content || "")
    .replace(/<system-reminder>[\s\S]*?<\/system-reminder>/gi, "")
    .trim();
  if (
    !asked ||
    /^(?:hi|hello|hey|yo|hiya|howdy|sup|good\s+(?:morning|afternoon|evening)|thanks|thank you|stop|never mind|that'?s all|ok|okay|got it)\b[.!?\s]*$/i.test(
      asked,
    )
  ) {
    return null;
  }
  if (!input.hasTools || !requestHasMutationTools(input.tools)) return null;
  if (input.hasToolCalls) return null;

  const stopLike =
    input.finishReason === "stop" || input.finishReason === "length";
  if (!stopLike) return null;

  const planProse = looksLikeToolAvoidanceProse(input.content);
  const failedTool = lastToolMessageFailed(input.messages);
  const gptOssCodingStop =
    input.isGptOss &&
    stopLike &&
    (input.content || "").trim().length < 80;
  const outputLength = input.finishReason === "length";
  const failedToolPending = failedTool != null;

  let trigger: ToolAvoidanceRetryTrigger | null = null;
  if (outputLength) trigger = "output_length";
  else if (failedToolPending) trigger = "failed_tool_pending";
  else if (planProse) trigger = "plan_prose";
  else if (gptOssCodingStop) trigger = "gpt_oss_stop_without_tools";
  if (!trigger) return null;

  return {
    trigger,
    nudge: toolAvoidanceNudge({
      sglangGptOss: input.sglangGptOss,
      attempt: input.attempt,
      failedTool,
    }),
    toolChoice: input.sglangGptOss ? "auto" : "required",
  };
}

export function appendNudgeToLastUserMessage<T extends ToolAvoidanceChatTurn>(
  messages: T[],
  nudge: string,
): T[] {
  const nudged = messages.map((m) => ({ ...m }));
  for (let i = nudged.length - 1; i >= 0; i--) {
    if (nudged[i]!.role === "user") {
      nudged[i] = {
        ...nudged[i]!,
        content: `${(nudged[i]!.content || "").trim()}\n\n${nudge}`.trim(),
      };
      break;
    }
  }
  return nudged;
}

/**
 * Remove North/Cohere reasoning blocks and orphan thinking markers.
 * Never treat reasoning prose as assistant content or as an executed tool.
 */
export function stripNorthReasoningMarkers(text: string): string {
  if (!text) return text;
  let out = text;
  // Closed blocks first (greedy across newlines).
  out = out.replace(
    /<\|START_THINKING\|>[\s\S]*?<\|END_THINKING\|>/g,
    "",
  );
  // Unclosed trailing thinking (stream cut) - drop the whole remainder.
  out = out.replace(/<\|START_THINKING\|>[\s\S]*$/g, "");
  // Orphan close/open tags that North sometimes dumps alone.
  out = out.replace(/<\|END_THINKING\|>/g, "");
  out = out.replace(/<\|START_THINKING\|>/g, "");
  return out;
}

/** True if `suffix` (must start at `<|`) is a proper prefix of a North special token. */
export function isPartialNorthSpecialToken(suffix: string): boolean {
  if (!suffix.startsWith("<|")) return false;
  const tokens = [
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_TOOL_RESULT|>",
    "<|END_TOOL_RESULT|>",
    "<|START_OF_TURN_TOKEN|>",
    "<|END_OF_TURN_TOKEN|>",
    "<|CHATBOT_TOKEN|>",
    "<|USER_TOKEN|>",
    "<|SYSTEM_TOKEN|>",
  ];
  for (const tok of tokens) {
    if (tok.startsWith(suffix) && suffix.length < tok.length) return true;
  }
  return false;
}

export function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function balancedJsonArrayAt(s: string, start: number): string | null {
  if (start < 0 || start >= s.length || s[start] !== "[") return null;
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i]!;
    if (inStr) {
      if (esc) {
        esc = false;
        continue;
      }
      if (ch === "\\") {
        esc = true;
        continue;
      }
      if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') {
      inStr = true;
      continue;
    }
    if (ch === "[") depth++;
    else if (ch === "]") {
      depth--;
      if (depth === 0) return s.slice(start, i + 1);
    }
  }
  return null;
}

export function balancedJsonObjectAt(s: string, start: number): string | null {
  if (start < 0 || start >= s.length || s[start] !== "{") return null;
  let depth = 0;
  let inStr = false;
  let esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i]!;
    if (inStr) {
      if (esc) {
        esc = false;
        continue;
      }
      if (ch === "\\") {
        esc = true;
        continue;
      }
      if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') {
      inStr = true;
      continue;
    }
    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) return s.slice(start, i + 1);
    }
  }
  return null;
}

export function coerceXmlArgValue(raw: string): unknown {
  const t = raw.trim();
  if (!t) return "";
  if (t === "true") return true;
  if (t === "false") return false;
  if (t === "null") return null;
  if (/^-?\d+(\.\d+)?$/.test(t)) return numberFromText(t) ?? t;
  if (
    (t.startsWith("{") && t.endsWith("}")) ||
    (t.startsWith("[") && t.endsWith("]"))
  ) {
    try {
      return parseJsonExact(t);
    } catch {
      // keep string
    }
  }
  return t;
}

export function parseXmlChildTags(inner: string): Record<string, unknown> {
  const args: Record<string, unknown> = {};
  const tagRe = /<([a-zA-Z_][\w.-]*)\b[^>]*>([\s\S]*?)<\/\1>/gi;
  let m: RegExpExecArray | null;
  while ((m = tagRe.exec(inner))) {
    const key = m[1]!;
    const body = m[2]!;
    if (/<[a-zA-Z_]/.test(body)) {
      const nested = parseXmlChildTags(body);
      if (Object.keys(nested).length > 0) {
        args[key] = nested;
        continue;
      }
    }
    args[key] = coerceXmlArgValue(body);
  }
  return args;
}

/** Names sorted longest-first so `read_file` wins over `read`. */
export function sortedToolNames(names: string[]): string[] {
  return [...new Set(names.filter(Boolean))].sort((a, b) => b.length - a.length);
}
