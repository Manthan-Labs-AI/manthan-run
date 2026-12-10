/**
 * Deterministic prompt rendering + longest-common-prefix diagnostics
 * for llama.cpp KV cache (byte + message level).
 */
import { createHash } from "node:crypto";

export type PromptMsg = {
  role: string;
  content?: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: unknown;
  /** North/Laguna thinking - must match llama chat template for KV LCP. */
  reasoning_content?: string | null;
};

/** Deep key-sorted JSON - stable across process restarts. */
export function stableStringify(value: unknown): string {
  return JSON.stringify(sortKeysDeep(value));
}

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(obj).sort()) {
      out[k] = sortKeysDeep(obj[k]);
    }
    return out;
  }
  return value;
}

export function sha256Hex(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

export function shortHash(text: string, n = 16): string {
  return sha256Hex(text).slice(0, n);
}

/** Identity hash of one message (role + ids + content + tool_calls). */
export function messageIdentityHash(m: PromptMsg): string {
  return shortHash(
    stableStringify({
      role: m.role,
      content: m.content ?? "",
      name: m.name ?? null,
      tool_call_id: m.tool_call_id ?? null,
      tool_calls: m.tool_calls ?? null,
      reasoning_content: m.reasoning_content ?? null,
    }),
    24,
  );
}

/** Canonical bytes we treat as the "rendered prompt" for LCP. */
export function renderPromptBytes(
  messages: PromptMsg[],
  tools?: unknown,
  toolChoice?: unknown,
): string {
  return stableStringify({
    messages: messages.map((m) => ({
      role: m.role,
      content: m.content ?? "",
      ...(m.name != null ? { name: m.name } : {}),
      ...(m.tool_call_id != null ? { tool_call_id: m.tool_call_id } : {}),
      ...(m.tool_calls != null ? { tool_calls: m.tool_calls } : {}),
      // Include when present so freeze/LCP matches tokens llama actually sees
      // (reasoning reattach / interleaved thinking on tool follow-ups).
      ...(typeof m.reasoning_content === "string" && m.reasoning_content
        ? { reasoning_content: m.reasoning_content }
        : {}),
    })),
    ...(tools !== undefined ? { tools: sortKeysDeep(tools) } : {}),
    ...(toolChoice !== undefined ? { tool_choice: toolChoice } : {}),
  });
}

export function promptHash(bytes: string): string {
  return sha256Hex(bytes);
}

/** Longest common prefix length in UTF-16 code units (JS string index). */
export function longestCommonPrefixBytes(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a.charCodeAt(i) === b.charCodeAt(i)) i++;
  return i;
}

export type MessageLcpResult = {
  /** Number of leading messages that are byte-identical. */
  lcpMessages: number;
  /** Index of first divergent message, or -1 if identical prefix of min length. */
  firstDivergenceMessageIndex: number;
  firstDivergenceReason: string | null;
  /** Role of divergent message (current). */
  divergenceRole?: string;
  prevSnippet?: string;
  currSnippet?: string;
};

function snippet(s: string, around = 0, radius = 80): string {
  if (!s) return "";
  const start = Math.max(0, around - radius);
  const end = Math.min(s.length, around + radius);
  const piece = s.slice(start, end).replace(/\s+/g, " ");
  return (start > 0 ? "…" : "") + piece + (end < s.length ? "…" : "");
}

export function longestCommonPrefixMessages(
  prev: PromptMsg[],
  curr: PromptMsg[],
): MessageLcpResult {
  const n = Math.min(prev.length, curr.length);
  for (let i = 0; i < n; i++) {
    const a = prev[i]!;
    const b = curr[i]!;
    if (a.role !== b.role) {
      return {
        lcpMessages: i,
        firstDivergenceMessageIndex: i,
        firstDivergenceReason: `role_mismatch:${a.role}->${b.role}`,
        divergenceRole: b.role,
        prevSnippet: snippet(a.content || ""),
        currSnippet: snippet(b.content || ""),
      };
    }
    if ((a.tool_call_id || "") !== (b.tool_call_id || "")) {
      return {
        lcpMessages: i,
        firstDivergenceMessageIndex: i,
        firstDivergenceReason: "tool_call_id_mismatch",
        divergenceRole: b.role,
        prevSnippet: a.tool_call_id || "",
        currSnippet: b.tool_call_id || "",
      };
    }
    const ta = stableStringify(a.tool_calls ?? null);
    const tb = stableStringify(b.tool_calls ?? null);
    if (ta !== tb) {
      return {
        lcpMessages: i,
        firstDivergenceMessageIndex: i,
        firstDivergenceReason: "tool_calls_mismatch",
        divergenceRole: b.role,
        prevSnippet: snippet(ta),
        currSnippet: snippet(tb),
      };
    }
    const ra = a.reasoning_content ?? "";
    const rb = b.reasoning_content ?? "";
    if (ra !== rb) {
      const byteLcp = longestCommonPrefixBytes(ra, rb);
      return {
        lcpMessages: i,
        firstDivergenceMessageIndex: i,
        firstDivergenceReason: "reasoning_content_mismatch",
        divergenceRole: b.role,
        prevSnippet: snippet(ra, byteLcp),
        currSnippet: snippet(rb, byteLcp),
      };
    }
    const ca = a.content ?? "";
    const cb = b.content ?? "";
    if (ca !== cb) {
      const byteLcp = longestCommonPrefixBytes(ca, cb);
      return {
        lcpMessages: i,
        firstDivergenceMessageIndex: i,
        firstDivergenceReason: "content_mismatch",
        divergenceRole: b.role,
        prevSnippet: snippet(ca, byteLcp),
        currSnippet: snippet(cb, byteLcp),
      };
    }
  }
  if (prev.length !== curr.length) {
    return {
      lcpMessages: n,
      firstDivergenceMessageIndex: n,
      firstDivergenceReason:
        curr.length > prev.length ? "appended_messages" : "truncated_messages",
      divergenceRole: curr[n]?.role ?? prev[n]?.role,
    };
  }
  return {
    lcpMessages: n,
    firstDivergenceMessageIndex: -1,
    firstDivergenceReason: null,
  };
}

/**
 * Estimate token count when llama token ids unavailable.
 * ~4 chars/token. Tools MUST be counted separately via estimateToolsTokens -
 * the old under-count vs llama 400 was from omitting tools[], not /4 being
 * too sparse. /3 over-shot Kilo first turns (~17.8k est vs ~12.3k real).
 */
export function estimateTokensFromChars(chars: number): number {
  return Math.max(0, Math.ceil(chars / 4));
}

/** OpenAI tools[] expand into the chat template - must count toward context. */
export function estimateToolsTokens(tools: unknown): number {
  if (tools == null) return 0;
  if (Array.isArray(tools) && tools.length === 0) return 0;
  try {
    const s =
      typeof tools === "string" ? tools : stableStringify(tools);
    // Small overhead for template wrappers around the schemas.
    return estimateTokensFromChars(s.length) + 64;
  } catch {
    return 0;
  }
}

export function estimateMessageTokens(
  messages: PromptMsg[],
  tools?: unknown,
): number {
  let chars = 0;
  for (const m of messages) {
    chars += (m.content || "").length;
    if (m.tool_calls) chars += stableStringify(m.tool_calls).length;
  }
  return estimateTokensFromChars(chars) + estimateToolsTokens(tools);
}

export type PromptLcpDiagnostics = {
  previousPromptTokens: number;
  currentPromptTokens: number;
  /** Estimated tokens shared by rendered byte LCP (not llama cache_n). */
  lcpTokens: number;
  lcpBytes: number;
  previousPromptBytes: number;
  currentPromptBytes: number;
  promptHash: string;
  previousPromptHash: string | null;
  firstDivergenceMessageIndex: number;
  firstDivergenceReason: string | null;
  divergenceRole?: string;
  prevSnippet?: string;
  currSnippet?: string;
  /** Messages shared before first content/role divergence. */
  lcpMessages: number;
};

export function diagnosePromptLcp(opts: {
  previousBytes: string | null | undefined;
  currentBytes: string;
  previousMessages?: PromptMsg[] | null;
  currentMessages: PromptMsg[];
  /** Prefer llama-reported prior prompt_n when known. */
  previousPromptTokens?: number | null;
  currentPromptTokens?: number | null;
}): PromptLcpDiagnostics {
  const prevBytes = opts.previousBytes || "";
  const currBytes = opts.currentBytes;
  const lcpBytes = prevBytes
    ? longestCommonPrefixBytes(prevBytes, currBytes)
    : 0;
  const msgLcp =
    opts.previousMessages && opts.previousMessages.length
      ? longestCommonPrefixMessages(opts.previousMessages, opts.currentMessages)
      : {
          lcpMessages: 0,
          firstDivergenceMessageIndex: opts.previousMessages ? 0 : -1,
          firstDivergenceReason: opts.previousMessages
            ? "no_overlap"
            : "first_turn",
        };

  const previousPromptTokens =
    opts.previousPromptTokens ??
    (opts.previousMessages
      ? estimateMessageTokens(opts.previousMessages)
      : estimateTokensFromChars(prevBytes.length));
  const currentPromptTokens =
    opts.currentPromptTokens ??
    estimateMessageTokens(opts.currentMessages);

  // Token LCP ≈ fraction of shared bytes of previous prompt.
  // Always cap by current size - LCP cannot exceed either side (mixed
  // llama prompt_n vs message-estimate bases used to overshoot current).
  const lcpTokens =
    prevBytes.length > 0
      ? Math.min(
          previousPromptTokens,
          currentPromptTokens,
          Math.round((lcpBytes / prevBytes.length) * previousPromptTokens),
        )
      : 0;

  return {
    previousPromptTokens,
    currentPromptTokens,
    lcpTokens,
    lcpBytes,
    previousPromptBytes: prevBytes.length,
    currentPromptBytes: currBytes.length,
    promptHash: promptHash(currBytes),
    previousPromptHash: prevBytes ? promptHash(prevBytes) : null,
    firstDivergenceMessageIndex: msgLcp.firstDivergenceMessageIndex,
    firstDivergenceReason: msgLcp.firstDivergenceReason,
    divergenceRole: msgLcp.divergenceRole,
    prevSnippet: msgLcp.prevSnippet,
    currSnippet: msgLcp.currSnippet,
    lcpMessages: msgLcp.lcpMessages,
  };
}

/** Safe log fields (snippets truncated). */
export function promptLcpLogFields(
  d: PromptLcpDiagnostics,
  extra?: Record<string, unknown>,
): Record<string, unknown> {
  return {
    event: "prompt_lcp_diagnostics",
    previous_prompt_tokens: d.previousPromptTokens,
    current_prompt_tokens: d.currentPromptTokens,
    lcp_tokens: d.lcpTokens,
    lcp_bytes: d.lcpBytes,
    lcp_messages: d.lcpMessages,
    prompt_hash: d.promptHash.slice(0, 16),
    previous_prompt_hash: d.previousPromptHash?.slice(0, 16) ?? null,
    first_divergence_message_index: d.firstDivergenceMessageIndex,
    first_divergence_reason: d.firstDivergenceReason,
    divergence_role: d.divergenceRole ?? null,
    prev_snippet: (d.prevSnippet || "").slice(0, 160),
    curr_snippet: (d.currSnippet || "").slice(0, 160),
    ...extra,
  };
}
