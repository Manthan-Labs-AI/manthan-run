/**
 * Anthropic Messages API ↔ OpenAI chat.completions (Claude Code / ANTHROPIC_BASE_URL).
 * Manthan serves POST /v1/messages on the same host:port as OpenAI (/v1/chat/completions).
 */

import { estimateMessageTokens } from "./prompt-lcp";
import { mediaKindOf, toOpenAIMediaPart, type ChatContentPart } from "./media-content";
import { anthropicPromptTooLongMessage } from "./context-overflow";
import { exactCopyOf, isExactNumber, parseJsonExact, rememberExact, stringifyExact } from "./exact-json-numbers";
import { adjustBashBackgroundArgs } from "./tool-calling/bash-background";
import { CLAUDE_FILE_BODY_MAX, claudeOutboundPolicy as policy } from "./anthropic-outbound-policy";

export type AnthropicContentBlock =
  | { type: "text"; text: string }
  | { type: "tool_use"; id: string; name: string; input?: unknown }
  | { type: "tool_result"; tool_use_id: string; content?: unknown; is_error?: boolean }
  | { type: "image"; source?: unknown }
  | { type: string; [k: string]: unknown };

/**
 * The union ends in a catch-all `{ type: string }` so unknown block types
 * survive a round trip, but that member overlaps every known one, so a plain
 * `b.type === "tool_use"` filter narrows to nothing and `b.id` is an error.
 * These guards are the only supported way to reach a block's own fields.
 */
export type AnthropicBlockOfType<T extends string> = Extract<
  AnthropicContentBlock,
  { type: T }
>;

function blockGuard<T extends "text" | "tool_use" | "tool_result" | "image">(
  type: T,
) {
  return (b: AnthropicContentBlock): b is AnthropicBlockOfType<T> =>
    b.type === type;
}

export const isTextBlock = blockGuard("text");
export const isToolUseBlock = blockGuard("tool_use");
export const isToolResultBlock = blockGuard("tool_result");

export type AnthropicMessage = {
  role: "user" | "assistant" | "system";
  content: string | AnthropicContentBlock[];
};

export type AnthropicTool = {
  name: string;
  description?: string;
  input_schema?: Record<string, unknown>;
};

export type AnthropicMessagesRequest = {
  model?: string;
  messages?: AnthropicMessage[];
  system?: string | AnthropicContentBlock[];
  max_tokens?: number;
  temperature?: number;
  stream?: boolean;
  stop_sequences?: string[];
  tools?: AnthropicTool[];
  tool_choice?: unknown;
  metadata?: { user_id?: string };
  /** Claude-only. Stripped at this boundary. Not forwarded. */
  thinking?: { type?: string; budget_tokens?: number };
};

/**
 * Claude Code gateway discovery only keeps model ids that contain
 * "claude" or "anthropic" (case-insensitive). Served model ids like qwen… are
 * rewritten so `/model` can list them; resolve strips the prefix.
 * @see https://code.claude.com/docs/en/llm-gateway-protocol.md
 */
export const MANTHAN_ANTHROPIC_FLEET_PREFIX = "anthropic.manthan.";

export function toClaudeDiscoverableModelId(fleetId: string): string {
  const id = normalizeAnthropicRequestedModel(fleetId);
  if (!id) return id;
  if (/claude|anthropic/i.test(id)) return id;
  return `${MANTHAN_ANTHROPIC_FLEET_PREFIX}${id}`;
}

/** Strip discoverable prefix → bare fleet id, or null if not prefixed. */
export function fromClaudeDiscoverableModelId(requested: string): string | null {
  const raw = normalizeAnthropicRequestedModel(requested);
  const prefix = MANTHAN_ANTHROPIC_FLEET_PREFIX;
  if (raw.toLowerCase().startsWith(prefix.toLowerCase())) {
    return raw.slice(prefix.length);
  }
  return null;
}

/** Map Anthropic thinking → OpenAI/Manthan reasoning_effort. */
export function thinkingToReasoningEffort(
  thinking: AnthropicMessagesRequest["thinking"] | undefined,
): string | undefined {
  if (!thinking || typeof thinking !== "object") return undefined;
  const type = String(thinking.type || "").toLowerCase();
  if (!type || type === "disabled" || type === "none") return "none";
  if (type === "adaptive") return "medium";
  if (type === "enabled") {
    const budget = Number(thinking.budget_tokens);
    if (Number.isFinite(budget) && budget > 0) {
      if (budget >= 16000) return "high";
      if (budget >= 8000) return "medium";
      return "low";
    }
    return "medium";
  }
  return "medium";
}

const OUTPUT_EFFORT_LEVELS = new Set([
  "none",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
]);

/**
 * Claude Code 2.1 sends the user's effort on `output_config.effort`
 * (`high` in a normal session) beside `thinking: { type: "adaptive" }`.
 * Adaptive alone is medium. The effort field is the one the user set.
 */
export function outputConfigToReasoningEffort(
  outputConfig: unknown,
): string | undefined {
  if (!outputConfig || typeof outputConfig !== "object") return undefined;
  const raw = (outputConfig as { effort?: unknown }).effort;
  if (typeof raw !== "string") return undefined;
  const effort = raw.trim().toLowerCase();
  if (effort === "minimal") return "low";
  if (!OUTPUT_EFFORT_LEVELS.has(effort)) return undefined;
  return effort;
}

/** Effort wins when the client set one. Thinking still applies when they did not. */
export function anthropicReasoningEffort(
  thinking: AnthropicMessagesRequest["thinking"] | undefined,
  outputConfig: unknown,
): string | undefined {
  return outputConfigToReasoningEffort(outputConfig) ?? thinkingToReasoningEffort(thinking);
}

/**
 * Claude Code sends adaptive thinking. That is not a token budget.
 * "adaptive" tells the worker not to force-close the think block.
 * A model whose recipe is `none` still does not think.
 */
export function claudeReasoningEffortForModel(
  _modelId: string | null | undefined,
  _thinking: AnthropicMessagesRequest["thinking"] | undefined,
  _outputConfig: unknown,
): "adaptive" {
  return "adaptive";
}

/** Gateway sentences Claude stored from an older build. Not model text. */
export function stripSyntheticGatewayText(text: string): string {
  const kept = text.split("\n").filter((line) => {
    const t = line.trim();
    if (!t) return false;
    if (/^Using [A-Za-z][\w]*\.$/.test(t)) return false;
    if (/^Continue inside this folder\.?$/.test(t)) return false;
    if (t.startsWith("[Manthan]")) return false;
    return true;
  });
  return kept.join("\n").trim();
}

export function claudeStructuredToolError(blocked: {
  name: string;
  argsRaw: string;
  reason: string;
}): {
  type: "invalid_request_error";
  error_class: string;
  message: string;
  tool: string;
  reason: string;
  path?: string;
  allowed_root?: string;
} {
  let path: string | undefined;
  try {
    const parsed = JSON.parse(blocked.argsRaw) as Record<string, unknown>;
    for (const key of ["file_path", "path", "notebook_path", "command"]) {
      const value = parsed[key];
      if (typeof value === "string" && value.trim()) {
        path = value;
        break;
      }
    }
  } catch {
    path = undefined;
  }
  const outsideLines = blocked.reason.startsWith("outside_cwd:")
    ? blocked.reason
        .slice("outside_cwd:".length)
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean)
    : [];
  const allowed = outsideLines[0];
  const hintPaths = outsideLines.slice(1);
  const reason = blocked.reason.split(":")[0] || blocked.reason;
  const message = hintPaths.length
    ? policy.blockedNotice(blocked.name, blocked.reason)
    : `Blocked ${blocked.name}: ${reason}${path ? ` (${path})` : ""}`;
  return {
    type: "invalid_request_error",
    error_class: reason,
    message,
    tool: blocked.name,
    reason,
    ...(path ? { path } : {}),
    ...(allowed ? { allowed_root: allowed } : {}),
  };
}

export function mapAnthropicToolChoice(tc: unknown): unknown {
  if (tc == null) return undefined;
  if (tc === "auto" || tc === "any" || tc === "none") {
    return tc === "any" ? "required" : tc;
  }
  if (typeof tc !== "object") return undefined;
  const type = String((tc as { type?: string }).type || "").toLowerCase();
  if (type === "auto" || type === "none") return type;
  if (type === "any") return "required";
  if (type === "tool") {
    const name = (tc as { name?: string }).name;
    if (name) return { type: "function", function: { name } };
  }
  return undefined;
}

const ANTHROPIC_BODY_KEEP = new Set([
  "model",
  "messages",
  "system",
  "max_tokens",
  "temperature",
  "stream",
  "stop_sequences",
  "tools",
  "tool_choice",
  "metadata",
  "thinking",
  "top_p",
  "top_k",
]);

const STRIP_TOOL_KEYS = new Set([
  "strict",
  "defer_loading",
  "eager_input_streaming",
  "input_examples",
  "cache_control",
]);

function stripCacheControlFromBlock(block: unknown): unknown {
  if (!block || typeof block !== "object" || isExactNumber(block)) return block;
  if (Array.isArray(block)) return block.map(stripCacheControlFromBlock);
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(block as Record<string, unknown>)) {
    if (k === "cache_control") continue;
    out[k] = k === "content" ? stripCacheControlFromBlock(v) : v;
  }
  // The copy prints the same digits as the block it was made from.
  const exact = exactCopyOf(block);
  if (exact) rememberExact(out, stripCacheControlFromBlock(exact));
  return out;
}

/**
 * Drop Claude Code / Anthropic extras Fastify would otherwise ignore, but that
 * some clients treat as 400 if echoed or forwarded (`context_management`,
 * `output_config`, tool `strict` / `defer_loading`, `cache_control` markers).
 */
export function sanitizeAnthropicMessagesRequest(raw: unknown): {
  body: AnthropicMessagesRequest;
  stripped: string[];
} {
  const src =
    raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const stripped: string[] = [];
  const body: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(src)) {
    if (!ANTHROPIC_BODY_KEEP.has(k)) {
      stripped.push(k);
      continue;
    }
    body[k] = v;
  }
  if (Array.isArray(body.messages)) {
    body.messages = (body.messages as unknown[]).map((msg) => {
      if (!msg || typeof msg !== "object") return msg;
      const next = { ...(msg as Record<string, unknown>) };
      if (Array.isArray(next.content)) {
        next.content = next.content.map(stripCacheControlFromBlock);
      } else if (next.content && typeof next.content === "object") {
        next.content = stripCacheControlFromBlock(next.content);
      }
      return next;
    });
  }
  if (Array.isArray(body.system)) {
    body.system = (body.system as unknown[]).map(stripCacheControlFromBlock);
  } else if (body.system && typeof body.system === "object") {
    body.system = stripCacheControlFromBlock(body.system);
  }
  if (Array.isArray(body.tools)) {
    body.tools = (body.tools as unknown[]).map((t) => {
      if (!t || typeof t !== "object") return t;
      const tool = t as Record<string, unknown>;
      for (const k of Object.keys(tool)) {
        if (STRIP_TOOL_KEYS.has(k)) stripped.push(`tools.${k}`);
      }
      return {
        name: tool.name,
        ...(tool.description != null ? { description: tool.description } : {}),
        ...(tool.input_schema != null ? { input_schema: tool.input_schema } : {}),
      };
    });
  }
  return {
    body: body as AnthropicMessagesRequest,
    stripped: [...new Set(stripped)],
  };
}

export function cacheReadInputTokensFromOpenAiUsage(
  usage: Record<string, unknown> | undefined,
): number | undefined {
  if (!usage) return undefined;
  const details = usage.prompt_tokens_details as
    | { cached_tokens?: unknown }
    | undefined;
  const raw = details?.cached_tokens ?? usage.cached_tokens;
  if (raw == null || !Number.isFinite(Number(raw))) return undefined;
  return Math.max(0, Math.floor(Number(raw)));
}

/**
 * OpenAI `prompt_tokens` counts the whole prompt including the prefix-cache
 * hit; Anthropic `input_tokens` counts only the uncached remainder, because
 * clients add the cache fields back on. Reporting both raw double-counts the
 * cached prefix, and Claude Code sizes its context bar and its auto-compact
 * trigger off that sum - a 59k prompt with a 42k cache hit read as 101k and
 * compacted at roughly half the real window.
 */
export function splitAnthropicInputTokens(
  promptTokens: number,
  cacheReadTokens: number | undefined,
): number {
  if (!Number.isFinite(promptTokens) || promptTokens <= 0) return 0;
  if (cacheReadTokens == null) return promptTokens;
  // Not every engine build follows the OpenAI convention. Across real sessions
  // 949 turns reported prompt_tokens inclusive of the cache hit and 150 already
  // reported the uncached remainder; cached > prompt is the tell for the second
  // shape, and subtracting there would report 0 input on a real prompt.
  if (cacheReadTokens > promptTokens) return promptTokens;
  return promptTokens - cacheReadTokens;
}

export function anthropicUsageFromOpenAi(
  usage: Record<string, unknown> | undefined,
): {
  input_tokens: number;
  output_tokens: number;
  cache_read_input_tokens?: number;
} {
  const input = Number(usage?.prompt_tokens || 0);
  const output = Number(usage?.completion_tokens || 0);
  const cacheRead = cacheReadInputTokensFromOpenAiUsage(usage);
  return {
    input_tokens: splitAnthropicInputTokens(input, cacheRead),
    output_tokens: Number.isFinite(output) ? output : 0,
    ...(cacheRead != null ? { cache_read_input_tokens: cacheRead } : {}),
  };
}

/** Local estimate for POST /v1/messages/count_tokens (no GPU). */
export function countAnthropicInputTokens(
  body: AnthropicMessagesRequest,
  availableModelIds?: string[],
  liveModelIds?: string[],
): number {
  const openAi = anthropicRequestToOpenAi(body, {
    availableModelIds,
    liveModelIds,
  });
  // Text only: an image part is not prompt text (shared/media-content.ts).
  return estimateMessageTokens(openAiMessagesAsText(openAi.messages) as never, openAi.tools);
}

export type OpenAiChatMessage = {
  role: string;
  /** Parts only when the turn carries an image or file (OpenAI image_url / file parts). */
  content?: string | ChatContentPart[] | null;
  /** Qwen / DeepSeek-style thinking (Claude thinking blocks map here). */
  reasoning_content?: string;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
  name?: string;
};

/**
 * The converted messages with each content as its text (parts joined like the request boundary
 * joins them), for the gateway's own analysis of a turn (paths, repeats, sidecar shape). The body
 * sent on keeps its image parts.
 */
export function openAiMessagesAsText<T extends { content?: unknown }>(messages: T[]): Array<T & { content: string }> {
  return messages.map((m) => {
    if (!Array.isArray(m.content)) return m as T & { content: string };
    const text = (m.content as Array<Record<string, unknown>>)
      .map((p) => (p && p.type === "text" && typeof p.text === "string" ? p.text : ""))
      .filter(Boolean)
      .join("\n");
    return { ...m, content: text };
  });
}

function textFromBlocks(blocks: AnthropicContentBlock[]): string {
  const parts: string[] = [];
  for (const b of blocks) {
    if (b.type === "text" && typeof b.text === "string") {
      parts.push(b.text);
      continue;
    }
    if (b.type === "tool_result") {
      const c = b.content;
      if (typeof c === "string") parts.push(c);
      else if (Array.isArray(c)) {
        for (const x of c) {
          if (!x || typeof x !== "object") continue;
          const rec = x as Record<string, unknown>;
          if (typeof rec.text === "string") {
            parts.push(rec.text);
            continue;
          }
          // An image or file is never text (brief item 6): it is sent as an image part
          // (anthropicRequestToOpenAi) to a model that reads it, refused otherwise.
          if (mediaKindOf(x)) continue;
          // Nested non-text objects: JSON.stringify (never String(obj)).
          parts.push(JSON.stringify(x));
        }
      } else if (c != null && typeof c === "object") {
        parts.push(JSON.stringify(c));
      } else if (c != null) {
        parts.push(String(c));
      }
      continue;
    }
    if (
      mediaKindOf(b) ||
      b.type === "thinking" ||
      b.type === "redacted_thinking"
    ) {
      continue;
    }
    // Unknown top-level blocks: keep a text field if present; otherwise drop
    // (do not dump internal metadata into the chat channel).
    const loose = b as { text?: unknown };
    if (b && typeof b === "object" && typeof loose.text === "string") {
      parts.push(loose.text);
    }
  }
  return parts.join("\n");
}

/** Image and document blocks of a user turn, tool results included, in order, as OpenAI parts. */
function anthropicTurnMedia(blocks: AnthropicContentBlock[]): ChatContentPart[] {
  const out: ChatContentPart[] = [];
  const take = (b: unknown) => {
    const part = toOpenAIMediaPart(b);
    if (part) out.push(part);
  };
  for (const b of blocks) {
    if (isToolResultBlock(b)) {
      if (Array.isArray(b.content)) for (const x of b.content) take(x);
      continue;
    }
    take(b);
  }
  return out;
}

function systemToString(
  system: string | AnthropicContentBlock[] | undefined,
): string | null {
  if (system == null) return null;
  if (typeof system === "string") return system;
  return textFromBlocks(system) || null;
}

/** Strip Claude Code UI suffixes like `[1m]`. */
export function normalizeAnthropicRequestedModel(raw: string): string {
  return raw
    .trim()
    .replace(/\[[^\]]*]/g, "")
    .replace(/\/+$/, "")
    .trim();
}

/**
 * Maps the model id a client sent to the id the request runs on. A gateway installs its own
 * resolver (for example its own model list). The default serves one loaded model: the
 * id is kept as sent, minus UI suffixes, and the local server answers with the loaded model.
 */
export type AnthropicModelResolver = (
  requested: string | undefined,
  availableIds?: string[],
  liveIds?: string[],
) => string;

export const DEFAULT_ANTHROPIC_MODEL_RESOLVER: AnthropicModelResolver = (requested) =>
  normalizeAnthropicRequestedModel(requested || "");

let anthropicModelResolver: AnthropicModelResolver = DEFAULT_ANTHROPIC_MODEL_RESOLVER;

export function setAnthropicModelResolver(fn: AnthropicModelResolver): void {
  anthropicModelResolver = fn;
}

export function getAnthropicModelResolver(): AnthropicModelResolver {
  return anthropicModelResolver;
}

/** Ids Claude Code may send; listed on Anthropic-shaped GET /v1/models. */
export const CLAUDE_CODE_MODEL_ALIASES = [
  "claude-opus-5",
  "claude-opus-5[1m]",
  "claude-opus-5-1m",
  "claude-opus-4-5",
  "claude-opus-4-1",
  "claude-opus-4",
  "claude-sonnet-4-5",
  "claude-sonnet-4",
  "claude-haiku-4-5",
  "claude-3-5-sonnet-latest",
  "claude-3-opus-latest",
] as const;

/** A Claude Code environment line naming the working directory. */
function workingDirectoryLine(text: string): boolean {
  return /(?:^|\n)\s*(?:-\s+)?(?:primary\s+|current\s+)?(?:working directory|cwd)\s*:/i.test(
    text || "",
  );
}

/**
 * Neutral backend request. The same Claude body produces the same fields
 * for every model. The model id is the only field that names a model.
 *
 * Forwarded: system and messages, tools, tool_choice, max_tokens,
 * temperature, stop, stream, user. A thinking block beside a tool_use is
 * forwarded as that assistant message's `reasoning_content`; the chat
 * template decides whether to render it.
 * reasoning_effort is "adaptive": no thinking-token cap. output_config.effort
 * is not a cap. Whether a `none` recipe thinks is still decided by the recipe.
 * Tool results stay as the client sent them, including empty stdout.
 * This function does not choose a tool parser or a chat template.
 */
export function anthropicRequestToOpenAi(
  body: AnthropicMessagesRequest,
  opts?: {
    availableModelIds?: string[];
    liveModelIds?: string[];
    /** Raw `output_config` from the client. Sanitize strips it before this runs. */
    outputConfig?: unknown;
  },
): {
  model: string;
  messages: OpenAiChatMessage[];
  max_tokens?: number;
  temperature?: number;
  stream?: boolean;
  stop?: string[];
  tools?: Array<{
    type: "function";
    function: {
      name: string;
      description?: string;
      parameters?: Record<string, unknown>;
    };
  }>;
  tool_choice?: unknown;
  user?: string;
  reasoning_effort?: string;
  /**
   * The client's own `output_config.effort`, as sent (normalized like
   * `outputConfigToReasoningEffort`), or "default" when it named none. Only a remote
   * inference service that opts in reads it; workers keep `reasoning_effort`.
   */
  manthan_client_effort?: string;
  session_id?: string;
} {
  const messages: OpenAiChatMessage[] = [];
  const sys = systemToString(body.system);
  if (sys) messages.push({ role: "system", content: sys });
  // Media on a system or assistant turn is never dropped: it is kept as parts on that turn, and the
  // chat completions boundary refuses it (shared/media-content.ts mediaRoleRefusal).
  const systemMedia = Array.isArray(body.system) ? anthropicTurnMedia(body.system) : [];
  if (systemMedia.length) messages.push({ role: "system", content: systemMedia });
  // Claude Code sends a fresh system turn when the shell changes directory.
  // The chat template prints the system message and then the tool schemas, so
  // appending that turn to the system message shifts every tool token. It
  // stays a system turn at its place in the conversation instead: Claude Code
  // keeps it there on every later request, so the prompt stays append-only.
  // (Attaching it to the latest turn moved it each time and cost the whole
  // prefix, Archive 62.)

  for (const msg of body.messages || []) {
    if (!msg) continue;
    // Claude Code 2.1.288 sends the launch folder as a messages[] entry with
    // role "system" ("Primary working directory:"), not in the top-level system
    // blocks. Dropping it leaves the folder check with nothing to check.
    if (msg.role === "system") {
      const sysMedia = Array.isArray(msg.content) ? anthropicTurnMedia(msg.content) : [];
      if (sysMedia.length) messages.push({ role: "system", content: sysMedia });
      const text =
        typeof msg.content === "string"
          ? msg.content
          : Array.isArray(msg.content)
            ? textFromBlocks(msg.content.filter(isTextBlock))
            : "";
      if (!text.trim()) continue;
      // A second system turn is dropped by prompt trim, which keeps the first
      // system only. Claude Code 2.1.288 puts the launch folder in that second
      // turn, so fold it into the leading system instead of leaving it behind.
      const lead = messages.find((m) => m.role === "system");
      if (
        lead &&
        workingDirectoryLine(typeof lead.content === "string" ? lead.content : "") &&
        workingDirectoryLine(text)
      ) {
        messages.push({ role: "system", content: text });
        continue;
      }
      if (lead) lead.content = `${lead.content}\n\n${text}`;
      else messages.unshift({ role: "system", content: text });
      continue;
    }
    if (msg.role !== "user" && msg.role !== "assistant") continue;
    if (typeof msg.content === "string") {
      // An empty user turn asks the model to speak with nothing new to speak
      // about, and the likeliest continuation of a transcript that ends in its
      // own answer is that answer again. Four verbatim copies of one analysis
      // in a single session were each triggered by one of these. Dropping it
      // leaves the prompt ending on the tool results, which is the shape the
      // model is trained on.
      if (msg.role === "user" && !msg.content.trim()) continue;
      messages.push({ role: msg.role, content: msg.content });
      continue;
    }
    if (!Array.isArray(msg.content)) continue;

    if (msg.role === "assistant") {
      const text = stripSyntheticGatewayText(
        textFromBlocks(msg.content.filter(isTextBlock)),
      );
      const toolUses = msg.content.filter(isToolUseBlock);
      const out: OpenAiChatMessage = {
        role: "assistant",
        content: text || null,
      };
      if (toolUses.length) {
        out.tool_calls = toolUses.map((b) => ({
          id: String(b.id || ""),
          type: "function" as const,
          function: {
            name: String(b.name || ""),
            arguments: stringifyExact(b.input ?? {}),
          },
        }));
        // Claude Code replays the thinking block beside each tool_use. The
        // chat template decides what to do with it: Gemma 4 renders it as the
        // thought channel on tool-call turns after the last user message and
        // drops it everywhere else; templates without a thought channel ignore
        // it. Without it the model re-enters every tool result with no record
        // of why it called the tool (Archive 73: the same Agent launch three
        // times in a row, each after an empty thought).
        const thought = msg.content
          .filter((b) => b.type === "thinking")
          .map((b) => String((b as { thinking?: string }).thinking || ""))
          .join("\n")
          .trim();
        if (thought) out.reasoning_content = thought;
      }
      const assistantMedia = anthropicTurnMedia(msg.content);
      if (assistantMedia.length) out.content = text ? [{ type: "text", text }, ...assistantMedia] : assistantMedia;
      if (!text && !out.tool_calls?.length && !out.reasoning_content && !assistantMedia.length) continue;
      messages.push(out);
      continue;
    }

    // user: may mix text + tool_result
    const toolResults = msg.content.filter(isToolResultBlock);
    const textParts = msg.content.filter(isTextBlock);
    if (toolResults.length) {
      for (const tr of toolResults) {
        let content = "";
        const c = tr.content;
        if (typeof c === "string") content = c;
        else if (Array.isArray(c)) content = textFromBlocks(c as AnthropicContentBlock[]);
        else if (c != null) content = stringifyExact(c);
        if (tr.is_error) {
          content = content ? `Tool error:\n${content}` : "Tool error";
        }
        // Resolve tool name from prior assistant tool_use (coach enrich keys on name).
        let toolName = "";
        for (let j = messages.length - 1; j >= 0; j--) {
          const prev = messages[j]!;
          if (prev.role !== "assistant" || !prev.tool_calls?.length) continue;
          const hit = prev.tool_calls.find(
            (tc) => tc.id === String(tr.tool_use_id || ""),
          );
          if (hit?.function?.name) {
            toolName = hit.function.name;
            break;
          }
        }
        messages.push({
          role: "tool",
          tool_call_id: String(tr.tool_use_id || ""),
          ...(toolName ? { name: toolName } : {}),
          content,
        });
      }
    }
    // Same rule for the block form: a text block carrying nothing, which the
    // client does send alongside tool results, must not become a bare user turn.
    const userText = textParts.length
      ? textFromBlocks(textParts)
      : toolResults.length
        ? ""
        : textFromBlocks(msg.content);
    // Images and documents (in the turn or inside a tool result) go as OpenAI image_url / file
    // parts on the user turn, after its tool messages: an OpenAI tool message carries text only.
    // Never as text (brief item 6). The text is the same text the string form carries.
    const media = anthropicTurnMedia(msg.content);
    if (media.length) {
      const content: ChatContentPart[] = userText.trim() ? [{ type: "text", text: userText }, ...media] : media;
      messages.push({ role: "user", content });
      continue;
    }
    if (userText.trim()) messages.push({ role: "user", content: userText });
  }

  // Withheld rather than forwarded: a tool the model cannot see is one it
  // cannot call, which is a cheaper correction than refusing the call after.
  const shadowed = policy.shadowedWebTools(body.tools);
  const tools = (body.tools || [])
    .filter((t) => !shadowed.has(String(t.name || "").toLowerCase()))
    .map((t) => ({
    type: "function" as const,
    function: {
      name: t.name,
      ...(t.description ? { description: t.description } : {}),
      parameters: t.input_schema || { type: "object", properties: {} },
    },
  }));

  const toolChoice = mapAnthropicToolChoice(body.tool_choice);

  const resolvedModel = anthropicModelResolver(
    body.model,
    opts?.availableModelIds,
    opts?.liveModelIds,
  );
  const askedModel = normalizeAnthropicRequestedModel(body.model || "");
  const clientEffort = outputConfigToReasoningEffort(opts?.outputConfig);

  return {
    model: resolvedModel,
    // When the id the client sent was replaced by the org's default model (a Claude id,
    // or an id nobody serves), the id it sent travels with the request. A Manthan
    // model id is not a replacement and adds nothing: the request is the same for
    // every model. A remote inference service uses it to tell a coding client's background
    // alias from a model somebody asked for by name. Workers never see this field.
    ...(askedModel && askedModel !== resolvedModel && !fromClaudeDiscoverableModelId(askedModel) ? { manthan_requested_model: askedModel } : {}),
    messages,
    ...(body.max_tokens != null ? { max_tokens: body.max_tokens } : {}),
    ...(body.temperature != null ? { temperature: body.temperature } : {}),
    ...(body.stream != null ? { stream: body.stream } : {}),
    ...(body.stop_sequences?.length ? { stop: body.stop_sequences } : {}),
    ...(tools.length ? { tools } : {}),
    ...(toolChoice !== undefined ? { tool_choice: toolChoice } : {}),
    ...(body.metadata?.user_id ? { user: body.metadata.user_id } : {}),
    reasoning_effort: claudeReasoningEffortForModel(
      body.model,
      body.thinking,
      opts?.outputConfig,
    ),
    // Beside "adaptive", never instead of it. Same for every model; a request
    // field, not prompt text, so the prompt prefix is untouched. "default" marks a
    // /v1/messages request that named no effort, so a remote inference service can tell it
    // from a direct chat request, which never carries this field.
    manthan_client_effort: clientEffort ?? "default",
  };
}

/**
 * Buffer for a deferred tool's arguments before its block is opened.
 *
 * This used to double as a kill switch: at 1800 characters of Write/Edit args
 * the route cancelled the upstream stream, the half-written JSON was judged
 * "truncated", and the repair path put a 57-byte placeholder on disk in place of
 * the document. Runs on 2026-09-03 show the result, ten consecutive Writes to
 * one path each exactly 57 bytes, because every real attempt was cut at 1800 and
 * replaced. A file body is the deliverable; the only budget that may end it is
 * the model's own output-token limit, which arrives honestly as finish_reason
 * "length". Sized to CLAUDE_FILE_BODY_MAX so a whole body survives the deferral.
 */
const WRITE_ARG_KEEP_CHARS = CLAUDE_FILE_BODY_MAX;

/**
 * How much reasoning to keep so a thinking-only turn can be given a visible
 * body. Long enough to carry the model's intent, short enough that a turn which
 * reasons at length does not paste an essay in place of an answer.
 */
const THINKING_FALLBACK_CHARS = 600;

/** Markup that must never reach Claude Code as assistant text. */
const LEAKED_TOOL_MARKERS = [
  "</tool_call>",
  "<tool_call>",
  "<tool_call ",
  "<|tool_call>",
  "<arg_key>",
  "<arg_value>",
];

function leakedToolMarkupCut(text: string): number {
  let best = -1;
  for (const marker of LEAKED_TOOL_MARKERS) {
    const at = text.indexOf(marker);
    if (at >= 0 && (best < 0 || at < best)) best = at;
  }
  return best;
}

function leakedToolMarkupHold(text: string): number {
  const max = Math.max(...LEAKED_TOOL_MARKERS.map((m) => m.length)) - 1;
  const start = Math.max(0, text.length - max);
  for (let i = start; i < text.length; i++) {
    const suffix = text.slice(i);
    for (const marker of LEAKED_TOOL_MARKERS) {
      if (marker.length > suffix.length && marker.startsWith(suffix)) {
        return text.length - i;
      }
    }
  }
  return 0;
}

/**
 * Repetition guard sizing. The probe is deliberately long: the duplicated block
 * in the transcript this comes from runs to hundreds of characters, while
 * genuine prose repeating 240 characters exactly is close to impossible. The
 * minimum keeps short replies, where a repeated code fence or a table header is
 * plausible, out of scope entirely.
 */
const REPEAT_PROBE_CHARS = 240;
const REPEAT_MIN_TEXT = 1_200;
/** Scan cost is linear in emitted text, so amortise it rather than run per delta. */
const REPEAT_CHECK_EVERY = 200;
/** How much prior assistant prose to keep for the cross-turn check. */
const PRIOR_TEXT_MAX = 200_000;
/**
 * How far a reply must keep tracking an earlier turn, after the probe matched,
 * before we call it a replay. A second report of the same work shares its
 * preamble and headings and then turns to what is new; a loop does not turn.
 */
const REPEAT_CONFIRM_CHARS = 400;

/**
 * Early cut for a reply that restates one short announcement instead of acting.
 *
 * The guard above is sized for duplicated *blocks* and cannot see this: a
 * 2026-09-11 capture ran "Let me look at the project." thirty times for 1226
 * characters total, so it never reached REPEAT_MIN_TEXT and the whole loop
 * streamed to the user before the turn ended. Counting one repeated sentence
 * trips at roughly 500 characters instead, which is what makes the forced-tool
 * retry look like a fix rather than an epilogue.
 *
 * Four is past coincidence. Prose repeats a short line twice for emphasis; a
 * list of identical steps is not something a reply says four times in a row.
 */
const NARRATION_MIN_REPEATS = 4;
/**
 * How many recent sentences the repeats must crowd out. Interleaved boilerplate
 * can only ever fill half a window, since every other sentence is new material.
 */
const NARRATION_WINDOW = 6;
/** Long enough not to match "ok" or a stray token, short enough to be a caption. */
const NARRATION_SEGMENT_MIN = 8;
const NARRATION_SEGMENT_MAX = 120;

function finishReasonToStop(
  finish: string | null | undefined,
): "end_turn" | "tool_use" | "max_tokens" | "stop_sequence" {
  if (finish === "tool_calls") return "tool_use";
  if (finish === "length") return "max_tokens";
  if (finish === "stop") return "end_turn";
  return "end_turn";
}

/**
 * The stop string the runtime actually hit, when it hit one.
 *
 * A caller that passes `stop_sequences` is asking a question whose answer is
 * partly which sequence ended the reply - Claude Code's permission classifier
 * stops on a closing tag, and because Anthropic strips the sequence from the
 * text, `stop_sequence` on the response is the only place that tag survives.
 * Reporting a plain "end_turn" leaves the classifier holding a reply it cannot
 * parse, which it reports as being unable to evaluate the action.
 *
 * vLLM puts the matched string on the choice as `stop_reason`; SGLang calls it
 * `matched_stop`. Either can also be a token id, which is not a stop sequence
 * and is ignored.
 */
function matchedStopSequence(choice: Record<string, unknown>): string | null {
  for (const key of ["stop_reason", "matched_stop"]) {
    const v = choice[key];
    if (typeof v === "string" && v) return v;
  }
  return null;
}

export function openAiChatToAnthropicMessage(
  openAi: Record<string, unknown>,
  requestedModel: string,
  allowedToolNames?: Set<string> | null,
  sessionId?: string | null,
  allowNestedAgent?: boolean,
  opts?: {
    sessionCwd?: string | null;
    repeatedFailures?: Set<string> | null;
    requiredFields?: Map<string, string[]> | null;
    allowedFields?: Map<string, Set<string>> | null;
    singletonValues?: Map<string, Map<string, string>> | null;
    failureHints?: Map<string, string> | null;
    redundantReads?: Set<string> | null;
    fruitlessProbes?: Set<string> | null;
    stuckCall?: { fingerprint: string; detail: string } | null;
    knownPaths?: string[] | null;
    shadowedTools?: Map<string, string> | null;
    userText?: string | null;
    infrastructurePaths?: Set<string> | null;
    promptIssuedPaths?: Set<string> | null;
    rejectStatusEcho?: boolean;
    /** Served by a remote inference service: see `isBrokenClaudeOutboundTool` `hosted`. */
    hosted?: boolean;
    /** max_tokens sent upstream. A reply that used all of it with no visible output is a length stop. */
    maxOutputTokens?: number | null;
  },
): Record<string, unknown> {
  const choices = (openAi.choices as Array<Record<string, unknown>>) || [];
  const choice = choices[0] || {};
  const message = (choice.message as Record<string, unknown>) || {};
  const contentBlocks: AnthropicContentBlock[] = [];
  const reasoning =
    (typeof message.reasoning_content === "string" && message.reasoning_content) ||
    (typeof message.reasoning === "string" && message.reasoning) ||
    "";
  if (reasoning) {
    contentBlocks.push({ type: "thinking", thinking: reasoning });
  }
  const text = message.content;
  if (typeof text === "string" && text.length) {
    contentBlocks.push({ type: "text", text });
  }
  const toolCalls = (message.tool_calls as Array<Record<string, unknown>>) || [];
  const blockedNotices: string[] = [];
  const blockedTools: Array<{
    name: string;
    argsRaw: string;
    reason: string;
    id: string;
  }> = [];
  for (const [i, tc] of toolCalls.entries()) {
    const fn = (tc.function as Record<string, unknown>) || {};
    const name = String(fn.name || "");
    let argsRaw = policy.dropUnknownToolArgs(
      name,
      String(fn.arguments || ""),
      opts?.allowedFields,
    );
    const toolId = String(tc.id || "") || `toolu_${i}`;
    if (/^bash$/i.test(name)) {
      if (opts?.rejectStatusEcho && policy.bashIsStatusEcho(argsRaw)) continue;
      const adj = adjustBashBackgroundArgs(argsRaw);
      if (adj.blockReason) {
        blockedNotices.push(
          policy.blockedNotice(name, adj.blockReason),
        );
        blockedTools.push({
          name,
          argsRaw,
          reason: adj.blockReason,
          id: toolId,
        });
        continue;
      }
      argsRaw = adj.argsRaw;
    }
    // Claude Code echoes this id back as tool_result.tool_use_id. An empty id
    // cannot be correlated, so the tool result is orphaned on the next turn.
    // The streaming path already falls back; this one did not.
    const broken = policy.isBrokenTool(name, argsRaw, allowedToolNames, {
      allowNestedAgent,
      repeatedFailures: opts?.repeatedFailures,
      requiredFields: opts?.requiredFields,
      failureHints: opts?.failureHints,
      redundantReads: opts?.redundantReads,
      fruitlessProbes: opts?.fruitlessProbes,
      stuckCall: opts?.stuckCall,
      shadowedTools: opts?.shadowedTools,
      sessionCwd: opts?.sessionCwd,
      userText: opts?.userText,
      infrastructurePaths: opts?.infrastructurePaths,
      promptIssuedPaths: opts?.promptIssuedPaths,
      hosted: opts?.hosted === true,
    });
    if (broken) {
      blockedNotices.push(
        policy.blockedNotice(name, broken.reason),
      );
      blockedTools.push({
        name,
        argsRaw,
        reason: broken.reason,
        id: toolId,
      });
      continue;
    }
    let input: unknown = {};
    try {
      input = parseJsonExact(argsRaw || "{}");
    } catch {
      input = { raw: fn.arguments };
    }
    contentBlocks.push({
      type: "tool_use",
      id: toolId,
      name,
      input,
    });
  }
  const attemptedTools = toolCalls.length > 0;
  const withoutEmptyText = contentBlocks.filter((b) => {
    if (b.type !== "text") return true;
    return typeof b.text === "string" && b.text.length > 0;
  });
  const visibleText = withoutEmptyText.some(
    (b) => b.type === "text" && typeof b.text === "string" && b.text.length > 0,
  );
  const hasThinking = withoutEmptyText.some((b) => b.type === "thinking");
  const hasToolUse = withoutEmptyText.some((b) => b.type === "tool_use");
  const usage = (openAi.usage as Record<string, unknown>) || {};
  // Token count, not finish_reason, says the budget ran out (see spentOutputBudget).
  const budget = opts?.maxOutputTokens;
  const completionTokens = Number(usage.completion_tokens);
  const spentBudget =
    typeof budget === "number" &&
    budget > 0 &&
    Number.isFinite(completionTokens) &&
    completionTokens >= budget;
  const nothingVisible = !(blockedTools.length || visibleText || hasToolUse || hasThinking || attemptedTools);
  // Used the whole budget before any visible output: an honest length stop, not an error.
  const manthanError = nothingVisible && !spentBudget ? "empty_content" : null;

  const id = String(openAi.id || `msg_${Date.now()}`).replace(/^chatcmpl-/, "msg_");

  const finishStop = finishReasonToStop(
    choice.finish_reason as string | null | undefined,
  );
  // Anthropic invariant: tool_use blocks mean stop_reason "tool_use". Upstream
  // finish_reason is advisory here - "stop" alongside tool calls made Claude
  // Code render the tool and end the run instead of continuing the loop.
  const truncatedBlock =
    finishStop === "max_tokens" ||
    blockedTools.some((b) => /truncated/i.test(b.reason));
  // Same rule as the stream path (buildStopFrames): a reply that used the whole output budget
  // reports "max_tokens" whatever else it carries. The agent and the MLX server report a parsed
  // call as tool_calls even when the budget ran out, so finish_reason alone cannot say it.
  const stopReason = spentBudget
    ? "max_tokens"
    : hasToolUse
    ? finishStop === "max_tokens"
      ? "max_tokens"
      : "tool_use"
    : blockedNotices.length
      ? // A call rejected because its JSON was cut off is a reply that ran out
        // of output budget, not a finished turn. "max_tokens" is the only
        // stop_reason that tells the client which of the two happened.
        truncatedBlock
        ? "max_tokens"
        : "end_turn"
      : // And the mirror: upstream reporting tool_calls while no tool_use block
        // survived (malformed markup stripped by the adapter) would announce a
        // tool that is not in the message, which Claude Code reads as an empty
        // turn and answers with a "no visible output" prod.
        finishStop === "tool_use"
        ? "end_turn"
        : nothingVisible && spentBudget
          ? "max_tokens"
          : finishStop;
  // Only a turn that genuinely ended on the stop string can report one: a
  // truncated or tool-carrying turn has a stop_reason the invariants above own.
  const matchedStop =
    stopReason === "end_turn" ? matchedStopSequence(choice) : null;
  return {
    id,
    type: "message",
    role: "assistant",
    model: requestedModel || String(openAi.model || ""),
    content: withoutEmptyText,
    ...(manthanError ? { manthan_error: manthanError } : {}),
    stop_reason: matchedStop ? "stop_sequence" : stopReason,
    stop_sequence: matchedStop,
    usage: anthropicUsageFromOpenAi(usage),
  };
}

export function anthropicErrorFromOpenAi(
  status: number,
  body: unknown,
): { status: number; body: Record<string, unknown> } {
  const err =
    body && typeof body === "object" && "error" in body
      ? (body as { error?: { message?: string; type?: string; code?: string } }).error
      : null;
  const raw =
    err?.message ||
    (typeof body === "string" ? body : "Request failed");
  const message = err?.code === "context_length_exceeded" ? anthropicPromptTooLongMessage(raw) : raw;
  return {
    status,
    body: {
      type: "error",
      error: { type: anthropicErrorTypeForStatus(status), message },
    },
  };
}

/**
 * The Anthropic error type for an HTTP status, as Anthropic's API names them
 * (C13, 3 Dec 2026). 402 stays invalid_request_error: a spending refusal must
 * not read as a retryable type (V1 T6).
 */
export function anthropicErrorTypeForStatus(status: number): string {
  if (status === 401) return "authentication_error";
  if (status === 403) return "permission_error";
  if (status === 404) return "not_found_error";
  if (status === 413) return "request_too_large";
  if (status === 429) return "rate_limit_error";
  if (status === 503 || status === 529) return "overloaded_error";
  if (status === 504) return "timeout_error";
  if (status >= 500) return "api_error";
  return "invalid_request_error";
}

/**
 * Public codes for a refusal that clears within seconds: capacity was busy, or the
 * request waited its turn in the fair queue and the wait ran out. Window, allowance,
 * balance and abuse limits are not here: retrying them in a loop does not help.
 */
const TRANSIENT_CAPACITY_CODES = new Set([
  "model_busy",
  "org_concurrency_limit",
  "plan_concurrency",
  "org_rate_limited",
  "hosted_getting_ready",
  "model_temporarily_unavailable",
]);

/**
 * The error a refusal becomes once the stream's 200 is already on the wire, so
 * no status or Retry-After can be sent (C13 M0, 3 Dec 2026, Claude Code 2.1.333
 * against a local mock):
 *   in-stream overloaded_error: Claude Code retries the same streaming request
 *     with exponential backoff (about 0.8 s, then 1.4 s, ...).
 *   in-stream rate_limit_error or api_error: Claude Code falls back once to a
 *     NON-streaming copy of the request, which has no keep-alive, so a long turn
 *     then risks the Cloudflare 100 s cut.
 * A transient capacity refusal is therefore sent as overloaded_error. Every other
 * refusal keeps the type its HTTP status maps to.
 */
export function anthropicInStreamRefusal(
  status: number,
  body: unknown,
): { type: string; message: string } {
  const mapped = anthropicErrorFromOpenAi(status, body).body.error as { type: string; message: string };
  const code =
    body && typeof body === "object" && "error" in body
      ? String((body as { error?: { code?: unknown } }).error?.code ?? "")
      : "";
  const transient = TRANSIENT_CAPACITY_CODES.has(code) || status === 503 || status === 529;
  return { type: transient ? "overloaded_error" : mapped.type, message: mapped.message };
}

type ToolStreamState = {
  blockIndex: number;
  id: string;
  name: string;
  args: string;
  pendingArgs: string;
  started: boolean;
  stopped: boolean;
};

/**
 * Incremental OpenAI chat SSE → Anthropic Messages SSE frames.
 * Allocates contiguous content_block indices so Claude Code never sees
 * deltas/stops for an unopened block (API Error: Content block not found).
 */
export class OpenAiToAnthropicSse {
  private started = false;
  private finished = false;
  /** Next Anthropic content[] index to allocate. */
  private nextBlockIndex = 0;
  /** Open thinking block index, or null when none is open. */
  private activeThinkingIndex: number | null = null;
  /** Open text block index, or null when none is open. */
  private activeTextIndex: number | null = null;
  /** Any real model text emitted on this message (not the synthesized line). */
  private sawModelText = false;
  /** The synthesized "Using X." line is emitted at most once per message. */
  private narrated = false;
  /** Reasoning seen so far, kept so a thinking-only turn can still say something. */
  private thinkingText = "";
  private visibleChars = 0;
  private reasoningChars = 0;
  private promptN: number | null = null;
  private cacheN: number | null = null;
  private promptMs: number | null = null;
  private predictedN: number | null = null;
  private ttftMs: number | null = null;
  /** Upstream sent a finish_reason or a usage chunk, i.e. it really ended. */
  private sawUpstreamEnd = false;
  /**
   * Upstream SSE `error` object. [DONE] after this is not a zero-token finish.
   */
  private upstreamError: {
    message: string;
    errorClass: string;
    anthropicType: "api_error" | "overloaded_error" | "invalid_request_error";
  } | null = null;
  /** OpenAI tool_calls[].index → Anthropic block. */
  private tools = new Map<number, ToolStreamState>();
  private msgId: string;
  private model: string;
  private inputTokens = 0;
  private sessionCwd: string | null = null;
  private sessionUserText = "";
  /** Latest result is unfinished, so an echo is not a tool call. */
  private rejectStatusEcho = false;
  /** Assistant prose from earlier turns, for the cross-turn repeat check. */
  private priorText = "";
  private repeatedFailures: Set<string> | null = null;
  private stopSequence: string | null = null;
  private requiredFields: Map<string, string[]> | null = null;
  private allowedFields: Map<string, Set<string>> | null = null;
  private singletonValues: Map<string, Map<string, string>> | null = null;
  private failureHints: Map<string, string> | null = null;
  private redundantReads: Set<string> | null = null;
  private fruitlessProbes: Set<string> | null = null;
  private stuckCall: { fingerprint: string; detail: string } | null = null;
  private knownPaths: string[] | null = null;
  private infrastructurePaths: Set<string> | null = null;
  private promptIssuedPaths: Set<string> | null = null;
  private shadowedTools: Map<string, string> | null = null;
  /** Served by a remote inference service (see noteHostedDestination). */
  private hosted = false;
  /** Assistant prose sent so far this turn, for the repetition guard. */
  private emittedText = "";
  /** Offset in priorText the reply is currently tracking, if it is. */
  private repeatWatch: number | null = null;
  private repeatConfirmed = 0;
  private sinceRepeatCheck = 0;
  private repeating = false;
  private outputTokens = 0;
  private cacheReadTokens: number | undefined;
  private stopReason: string | null = null;
  private allowedToolNames: Set<string> | null;
  private sessionId: string | undefined;
  /** First Claude Code turn: rewrite Agent/Task so the parent does not idle. */
  private allowNestedAgent: boolean;
  /** Requested output budget, so a reply that spent all of it reads as cut off. */
  private maxOutputTokens: number | undefined;

  constructor(
    model: string,
    msgId?: string,
    allowedToolNames?: Set<string> | null,
    sessionId?: string | null,
    allowNestedAgent?: boolean,
    maxOutputTokens?: number | null,
  ) {
    this.model = model;
    this.msgId = msgId || `msg_${Date.now()}`;
    this.allowedToolNames = allowedToolNames ?? null;
    this.sessionId = sessionId?.trim() || undefined;
    this.allowNestedAgent = allowNestedAgent !== false;
    this.maxOutputTokens =
      typeof maxOutputTokens === "number" && maxOutputTokens > 0
        ? maxOutputTokens
        : undefined;
  }

  /**
   * The working directory this session is actually in, as the client reported
   * it. Used to correct absolute paths the model retyped a character wrong.
   */
  noteSessionCwd(cwd: string | null | undefined): void {
    this.sessionCwd = cwd?.trim() || null;
  }

  noteSessionUserText(text: string | null | undefined): void {
    this.sessionUserText = text || "";
  }

  /**
   * Reasoning that arrives while an answer text block is open is held instead of
   * splitting the text. GLM-5.3 Flash sent the tail of its reasoning after the
   * answer had started (recorded 2026-11-24: text "...10:02:0", thinking
   * " behind. Good.", text "0 (both trains...)"), and Claude Code's headless result
   * is only the last block when it is text, so the answer came back as "0 (both
   * trains...)". Held reasoning goes out as a thinking block right before a tool_use
   * that follows (the order Anthropic documents for thinking that introduces a tool
   * call). A turn that ends in text keeps one complete text block; the held tail is
   * not sent and is counted in `turnTelemetry().lateReasoningChars`. Thinking after
   * the final text would leave Claude Code an empty result (local stub, 2.1.330).
   */
  holdReasoningDuringText(): void {
    this.holdLateReasoning = true;
  }

  private holdLateReasoning = false;
  /** Reasoning held while answer text was open; see holdReasoningDuringText. */
  private lateReasoning = "";

  private flushLateReasoning(out: string[]): void {
    if (!this.lateReasoning) return;
    const held = this.lateReasoning;
    this.lateReasoning = "";
    const index = this.ensureThinkingBlock(out);
    out.push(
      this.frame("content_block_delta", {
        type: "content_block_delta",
        index,
        delta: { type: "thinking_delta", thinking: held },
      }),
    );
  }

  noteUnfinishedResult(unfinished: boolean): void {
    this.rejectStatusEcho = unfinished;
  }

  /**
   * The reply spent its entire output budget, so it stopped because it ran out
   * of room rather than because it was done.
   *
   * The upstream finish_reason cannot be trusted for this. The tool pipeline
   * reports "tool_calls" whenever it materializes a call, overwriting the
   * "length" the engine sent, so a Write cut off mid-file arrived as a finished
   * tool turn: the 2026-09-04 session shows stop_reason "tool_use" beside
   * output_tokens of exactly 4096. Token count is the one signal that survives
   * that rewrite.
   */
  private spentOutputBudget(): boolean {
    return (
      this.maxOutputTokens != null && this.outputTokens >= this.maxOutputTokens
    );
  }

  private outboundBroken(
    name: string,
    argsRaw: string,
    allowedToolNames?: Set<string> | null,
  ) {
    return policy.isBrokenTool(
      name,
      argsRaw,
      allowedToolNames !== undefined
        ? allowedToolNames
        : this.allowedToolNames,
      {
        allowNestedAgent: this.allowNestedAgent,
        repeatedFailures: this.repeatedFailures,
        requiredFields: this.requiredFields,
        failureHints: this.failureHints,
        redundantReads: this.redundantReads,
        fruitlessProbes: this.fruitlessProbes,
        stuckCall: this.stuckCall,
        shadowedTools: this.shadowedTools,
        sessionCwd: this.sessionCwd,
        userText: this.sessionUserText,
        infrastructurePaths: this.infrastructurePaths,
        promptIssuedPaths: this.promptIssuedPaths,
        hosted: this.hosted,
      },
    );
  }

  private frame(event: string, data: unknown): string {
    return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
  }

  /** Claude Code aborts silent ANTHROPIC_BASE_URL streams after ~300s. */
  pingFrame(): string {
    return this.frame("ping", { type: "ping" });
  }

  /**
   * Stop forwarding a reply that has started saying the same thing again.
   *
   * A customer transcript from 2026-09-05 shows a single assistant message that
   * ends its summary, then begins the identical summary again with no separator
   * at all - "...fintech%20dashboard)The professional Bun + Vite dashboard
   * application is complete." The same forty-line block appears four times in
   * one snippet, roughly 2,500 output tokens of duplication, and every copy is
   * paid for in GPU time and in the client's context window.
   *
   * This is a decoding failure rather than an agent one, so the durable fix is a
   * repetition penalty at the sampler (see the agent's completion body). This is
   * the backstop for when the sampler does not catch it: once the tail of the
   * reply is text we have already sent, nothing after that point can be new.
   *
   * Two properties keep this safe. It watches only assistant prose - file bodies
   * travel as tool_use arguments and never reach this path - and the probe is
   * long enough that ordinary writing does not reproduce it verbatim. The
   * threshold is characters, not tokens, because that is what we have here.
   */
  /**
   * The reply has said the same short sentence NARRATION_MIN_REPEATS times in a
   * row. Only completed segments count: the tail of a stream is a partial
   * sentence that matches nothing, and waiting for it to close costs one check.
   *
 * The repeats are counted inside a short window, not across the whole reply.
 * Counting every occurrence cut a legitimate checklist whose items each ended
 * "See above for details." after four items, because ordinary writing reuses
 * short lines freely. What marks a stall is not that a sentence recurs but
 * that little else is being said around it: interleaved sentences reach half
 * the window at most, while a stall fills it.
 *
 * A fragment shorter than a sentence does not take a slot. The minimum above
 * is what a sentence is, and it applies to every line in the window, not only
 * the last one.
 */
private narrationLooping(): boolean {
  const text = this.emittedText;
  const segments = text
    .split(/[\n.!?]+/)
    .map((s) => s.trim())
    .filter((s) => s.length >= NARRATION_SEGMENT_MIN);
    const complete = /[\n.!?]\s*$/.test(text)
      ? segments
      : segments.slice(0, -1);
    const last = complete.at(-1);
    if (
      !last ||
      last.length < NARRATION_SEGMENT_MIN ||
      last.length > NARRATION_SEGMENT_MAX
    ) {
      return false;
    }
    let seen = 0;
    for (const s of complete.slice(-NARRATION_WINDOW)) {
      if (s === last) seen += 1;
    }
    return seen >= NARRATION_MIN_REPEATS;
  }

  private noteEmittedText(chunk: string): void {
    if (this.repeating) return;
    this.emittedText += chunk;
    if (this.repeatWatch != null) {
      const expected = this.priorText.slice(
        this.repeatWatch,
        this.repeatWatch + chunk.length,
      );
      if (expected && chunk === expected) {
        this.repeatWatch += chunk.length;
        this.repeatConfirmed += chunk.length;
        if (this.repeatConfirmed >= REPEAT_CONFIRM_CHARS) this.repeating = true;
      } else {
        // Diverged, or the earlier copy simply ended. Either way this reply is
        // saying something the session has not been told, so let it through.
        this.repeatWatch = null;
        this.repeatConfirmed = 0;
      }
      return;
    }
    this.sinceRepeatCheck += chunk.length;
    if (this.sinceRepeatCheck < REPEAT_CHECK_EVERY) return;
    this.sinceRepeatCheck = 0;
    if (this.narrationLooping()) {
      this.repeating = true;
      return;
    }
    if (this.emittedText.length < REPEAT_PROBE_CHARS) return;
    const probe = this.emittedText.slice(-REPEAT_PROBE_CHARS);
    // A match against an earlier turn is a suspicion, not a verdict. A session
    // on 2026-09-06 reported the same set of fixes twice, correctly - the
    // second report covered further work - and the shared preamble, heading and
    // first numbered item ran past the probe, so the guard cut the reply at 409
    // characters, mid-word. What separates that from a replay is what comes
    // next: a genuine loop keeps tracking the earlier copy, while a recap
    // diverges as soon as it reaches its new material. So mark the alignment
    // and wait to see which one this is.
    if (this.priorText) {
      const at = this.priorText.indexOf(probe);
      if (at >= 0) {
        this.repeatWatch = at + probe.length;
        this.repeatConfirmed = 0;
        return;
      }
    }
    if (this.emittedText.length < REPEAT_MIN_TEXT) return;
    const first = this.emittedText.indexOf(probe);
    // indexOf finds the tail itself when there is no earlier copy.
    if (first >= 0 && first < this.emittedText.length - REPEAT_PROBE_CHARS) {
      this.repeating = true;
    }
  }

  /**
   * Seed the guard with what this session has already been told.
   *
   * The in-reply check only sees one turn, and a customer session on
   * 2026-09-05 looped across turns instead: the model wrote a full project
   * analysis, called a tool that failed validation, and answered the error by
   * writing the identical analysis again - four times, ASCII architecture
   * diagram and all, until the user interrupted. Every copy was a well-formed
   * new turn, so neither the guard nor Claude Code had any reason to object.
   *
   * Only assistant prose is seeded. Tool results are not: a session that reads
   * the same file twice, or greps twice for the same pattern, is doing ordinary
   * work, and the model quoting a file back is not a loop.
   */
  /** Reads already answered twice with no write to the file in between. */
  noteRedundantReads(sigs: Set<string> | null): void {
    this.redundantReads = sigs?.size ? sigs : null;
  }

  /** Absolute paths this session has already addressed successfully. */
  noteKnownPaths(paths: string[] | null): void {
    this.knownPaths = paths?.length ? paths : null;
  }

  /** Paths a prior tool result issued, so a later Read of that exact path is in-session. */
  noteInfrastructurePaths(paths: Set<string> | null): void {
    this.infrastructurePaths = paths?.size ? paths : null;
  }

  /** Absolute paths the client named in the system prompt. */
  notePromptIssuedPaths(paths: Set<string> | null): void {
    this.promptIssuedPaths = paths?.size ? paths : null;
  }

  /**
   * The upstream turn was served by a remote inference service. Pass only what the gateway's
   * own loopback response said, never a client header. Switches off the self-hosted
   * model-hygiene checks in `isBrokenClaudeOutboundTool`.
   */
  noteHostedDestination(hosted: boolean): void {
    this.hosted = hosted === true;
  }

  /** Hosted web tools withheld from the model, and what replaces each. */
  noteShadowedTools(map: Map<string, string> | null): void {
    this.shadowedTools = map?.size ? map : null;
  }

  /** The call this run keeps repeating, once warning it has not worked. */
  noteStuckCall(call: { fingerprint: string; detail: string } | null): void {
    this.stuckCall = call;
  }

  /** Endpoints this session has already probed twice for nothing. */
  noteFruitlessProbes(sigs: Set<string> | null): void {
    this.fruitlessProbes = sigs?.size ? sigs : null;
  }

  /** What the client said when it refused each already-failed call. */
  noteToolFailureHints(hints: Map<string, string> | null): void {
    this.failureHints = hints?.size ? hints : null;
  }

  /** Required argument names per tool, taken from this request's schemas. */
  noteToolRequiredFields(fields: Map<string, string[]> | null): void {
    this.requiredFields = fields?.size ? fields : null;
  }

  /** Argument names each tool declares, for dropping invented extras. */
  noteToolAllowedFields(fields: Map<string, Set<string>> | null): void {
    this.allowedFields = fields?.size ? fields : null;
  }

  /** Fields that accept exactly one string, so a wrong value can be corrected. */
  noteToolSingletonValues(values: Map<string, Map<string, string>> | null): void {
    this.singletonValues = values?.size ? values : null;
  }

  /** Schema allows one string for a field, so the call waits for a full argument object. */
  private toolHasSingletonField(name: string): boolean {
    const fields = this.singletonValues?.get((name || "").trim().toLowerCase());
    return !!fields?.size;
  }

  /** Calls this session has already had rejected twice with these arguments. */
  noteRepeatedToolFailures(sigs: Set<string> | null): void {
    this.repeatedFailures = sigs?.size ? sigs : null;
  }

  notePriorAssistantText(messages: Array<{ role?: string; content?: unknown }>): void {
    const parts: string[] = [];
    let chars = 0;
    for (let i = messages.length - 1; i >= 0 && chars < PRIOR_TEXT_MAX; i--) {
      const m = messages[i];
      if (m?.role !== "assistant") continue;
      const c = typeof m.content === "string" ? m.content : "";
      if (c.length < REPEAT_PROBE_CHARS) continue;
      parts.push(c);
      chars += c.length;
    }
    this.priorText = parts.join("\n");
  }

  /**
   * True once the model began repeating itself verbatim. The route uses this to
   * cancel the upstream read: there is no value in decoding the second copy.
   */
  repetitionTripped(): boolean {
    return this.repeating;
  }

  /**
   * The repetition was in the reasoning and the turn has no answer: no visible
   * text and no tool call started. Closing such a turn as a normal finish hands
   * the client a thinking-only message, which Claude Code re-sends unchanged
   * (local stub, 2026-11-24). A repetition after real text or a tool call is a
   * complete answer and is not this case.
   */
  repetitionWithoutAnswer(): boolean {
    if (!this.repeating || this.sawModelText) return false;
    return ![...this.tools.values()].some((s) => s.started);
  }

  /**
   * Anthropic streams surface mid-stream failures as `event: error` and end.
   * Without it a GPU crash or upstream reset is indistinguishable from the
   * model choosing to stop, so Claude Code accepts a truncated turn as success
   * instead of retrying.
   */
  errorFrame(
    type: "api_error" | "overloaded_error" | "invalid_request_error",
    message: string,
    extra?: Record<string, unknown>,
  ): string {
    return this.frame("error", {
      type: "error",
      error: {
        type,
        message: message.slice(0, 500),
        ...(extra || {}),
      },
    });
  }

  /**
   * Empty or reasoning-only output on a model that does not keep a think
   * channel. Call after finish. A real tool_use or real text is not an error.
   */
  turnErrorClass(): "empty_content" | "repetition_cut" | null {
    if (this.upstreamError) return null;
    if (this.repeating) return "repetition_cut";
    const toolStarted = [...this.tools.values()].some((s) => s.started);
    if (this.sawModelText || toolStarted || this.thinkingText.trim()) return null;
    if (!this.sawUpstreamEnd) return null;
    // The model used the whole output budget before any visible output (hidden
    // reasoning on GLM 5.3 Flash with max_tokens 1, 2026-11-29). That is an
    // honest length stop, reported as stop_reason "max_tokens", not a failed turn.
    if (this.spentOutputBudget()) return null;
    return "empty_content";
  }

  /** Real upstream failure, if the SSE body carried an `error` object. */
  upstreamFailure(): {
    message: string;
    errorClass: string;
  } | null {
    if (!this.upstreamError) return null;
    return {
      message: this.upstreamError.message,
      errorClass: this.upstreamError.errorClass,
    };
  }

  /** Anthropic error frame for an upstream `error` chunk. Null when there was none. */
  upstreamErrorFrame(): string | null {
    if (!this.upstreamError) return null;
    return this.errorFrame(this.upstreamError.anthropicType, this.upstreamError.message, {
      error_class: this.upstreamError.errorClass,
    });
  }

  private noteUpstreamError(chunk: Record<string, unknown>): boolean {
    const err = chunk.error;
    if (err == null || err === false) return false;
    let message = "upstream error";
    let errorClass = "api_error";
    let upstreamType = "";
    if (typeof err === "string") {
      const text = err.trim();
      if (!text) return false;
      message = text;
    } else if (typeof err === "object") {
      const e = err as Record<string, unknown>;
      const text = typeof e.message === "string" ? e.message.trim() : "";
      if (text) message = text;
      const code = typeof e.code === "string" ? e.code.trim() : "";
      if (code === "context_length_exceeded") message = anthropicPromptTooLongMessage(message);
      upstreamType = typeof e.type === "string" ? e.type.trim() : "";
      errorClass = code || upstreamType || "api_error";
    } else {
      return false;
    }
    const anthropicType =
      upstreamType === "invalid_request_error" || upstreamType === "overloaded_error"
        ? upstreamType
        : "api_error";
    this.upstreamError = { message, errorClass, anthropicType };
    return true;
  }

  /** tool_use names actually written to the client (for per-turn tracing). */
  emittedToolNames(): string[] {
    return [...this.tools.values()].filter((s) => s.started).map((s) => s.name);
  }

  /** stop_reason as it stands now (for per-turn tracing). */
  currentStopReason(): string | null {
    return this.stopReason;
  }

  /**
   * Upstream ended on finish_reason "tool_calls" and no tool_use survived, so
   * the turn promised a call it cannot deliver. buildStopFrames rewrites the
   * reason to end_turn to keep the client consistent, which also erases the
   * evidence - read this before the stop frames are built.
   */
  droppedToolCall(): boolean {
    if (this.emittedToolNames().length > 0) return false;
    return this.stopReason === "tool_use" || this.leakedToolMarkup;
  }

  /** Assistant prose sent this turn. */
  emittedTextSoFar(): string {
    return this.emittedText;
  }

  /** Text held back in case a tool tag is split across chunks. */
  private textHold = "";
  /** The model wrote tool markup into the answer instead of a tool call. */
  private leakedToolMarkup = false;

  turnTelemetry(): {
    visibleChars: number;
    reasoningChars: number;
    /** Reasoning held during the answer text and never sent (turn ended in text). */
    lateReasoningChars: number;
    promptN: number | null;
    cacheN: number | null;
    promptMs: number | null;
    predictedN: number | null;
    ttftMs: number | null;
  } {
    return {
      visibleChars: this.visibleChars,
      reasoningChars: this.reasoningChars,
      lateReasoningChars: this.lateReasoning.length,
      promptN: this.promptN,
      cacheN: this.cacheN,
      promptMs: this.promptMs,
      predictedN: this.predictedN,
      ttftMs: this.ttftMs,
    };
  }

  private emitHeldText(out: string[], text: string): void {
    if (!text) return;
    this.visibleChars += text.length;
    const textIndex = this.ensureTextBlock(out);
    out.push(
      this.frame("content_block_delta", {
        type: "content_block_delta",
        index: textIndex,
        delta: { type: "text_delta", text },
      }),
    );
    this.noteEmittedText(text);
  }

  /** Stream prose. From the first tool tag on, keep the rest off the wire. */
  private takeModelText(out: string[], chunk: string): void {
    if (this.leakedToolMarkup) return;
    this.textHold += chunk;
    const cut = leakedToolMarkupCut(this.textHold);
    if (cut >= 0) {
      this.leakedToolMarkup = true;
      const visible = this.textHold.slice(0, cut);
      this.textHold = "";
      this.emitHeldText(out, visible);
      return;
    }
    const hold = leakedToolMarkupHold(this.textHold);
    const visible = this.textHold.slice(0, this.textHold.length - hold);
    this.textHold = this.textHold.slice(this.textHold.length - hold);
    this.emitHeldText(out, visible);
  }

  private flushTextHold(out: string[]): void {
    if (this.leakedToolMarkup) {
      this.textHold = "";
      return;
    }
    const rest = this.textHold;
    this.textHold = "";
    this.emitHeldText(out, rest);
  }

  /** Emit a user-visible text block (e.g. Chat context summarised) before model output. */
  emitVisibleNotice(text: string): string[] {
    const out: string[] = [];
    out.push(...this.startFrames());
    this.closeActiveThinking(out);
    this.closeActiveText(out);
    const index = this.nextBlockIndex++;
    this.activeTextIndex = index;
    out.push(
      this.frame("content_block_start", {
        type: "content_block_start",
        index,
        content_block: { type: "text", text: "" },
      }),
    );
    out.push(
      this.frame("content_block_delta", {
        type: "content_block_delta",
        index,
        delta: { type: "text_delta", text },
      }),
    );
    this.closeActiveText(out);
    return out;
  }

  /**
   * Tell the stream how big the prompt was, before the first frame goes out.
   *
   * Anthropic puts the real input count in `message_start`, and Claude Code reads
   * its context meter from there - it is how the client decides when to compact.
   * We used to send a flat 0 and let the true figure arrive in `message_delta` at
   * the end, which leaves the client believing the window is empty for the whole
   * turn. The worker has not counted the prompt yet at this point, so this is the
   * gateway's own estimate; being within a few percent is worth far more to the
   * client than an exact zero. The final `message_delta` still carries the
   * authoritative number.
   */
  notePromptTokens(tokens: number): void {
    if (this.started) return;
    if (!Number.isFinite(tokens) || tokens <= 0) return;
    this.inputTokens = Math.floor(tokens);
  }

  startFrames(): string[] {
    if (this.started) return [];
    this.started = true;
    return [
      this.frame("message_start", {
        type: "message_start",
        message: {
          id: this.msgId,
          type: "message",
          role: "assistant",
          model: this.model,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: this.inputTokens, output_tokens: 0 },
        },
      }),
      this.frame("ping", { type: "ping" }),
    ];
  }

  private closeActiveThinking(out: string[]): void {
    if (this.activeThinkingIndex == null) return;
    out.push(
      this.frame("content_block_stop", {
        type: "content_block_stop",
        index: this.activeThinkingIndex,
      }),
    );
    this.activeThinkingIndex = null;
  }

  private closeActiveText(out: string[]): void {
    if (this.activeTextIndex == null) return;
    out.push(
      this.frame("content_block_stop", {
        type: "content_block_stop",
        index: this.activeTextIndex,
      }),
    );
    this.activeTextIndex = null;
  }

  /** OpenAI/Manthan reasoning → Anthropic thinking content block. */
  private ensureThinkingBlock(out: string[]): number {
    if (this.activeThinkingIndex != null) return this.activeThinkingIndex;
    // Text/tools after thinking: close text if somehow open before thinking mid-stream.
    this.closeActiveText(out);
    const index = this.nextBlockIndex++;
    this.activeThinkingIndex = index;
    out.push(
      this.frame("content_block_start", {
        type: "content_block_start",
        index,
        content_block: { type: "thinking", thinking: "" },
      }),
    );
    return index;
  }

  /** Open a text block (new index if the previous text block was closed). */
  private ensureTextBlock(out: string[]): number {
    this.sawModelText = true;
    if (this.activeTextIndex != null) return this.activeTextIndex;
    this.closeActiveThinking(out);
    const index = this.nextBlockIndex++;
    this.activeTextIndex = index;
    out.push(
      this.frame("content_block_start", {
        type: "content_block_start",
        index,
        content_block: { type: "text", text: "" },
      }),
    );
    return index;
  }

  /**
   * Emit only the new suffix when Manthan re-sends a full arguments blob.
   * Returns null when there is nothing new to stream.
   */
  private appendToolArgs(state: ToolStreamState, chunk: string): string | null {
    if (!chunk) return null;
    if (state.args === chunk) return null;
    if (chunk.startsWith(state.args) && state.args.length > 0) {
      const suffix = chunk.slice(state.args.length);
      if (!suffix) return null;
      state.args = chunk;
      return suffix;
    }
    state.args += chunk;
    return chunk;
  }

  /**
   * Laguna emits no text at all on a turn where it calls a tool. Probed
   * directly against the live fleet, including with an explicit "you MUST write
   * one sentence before calling any tool" instruction: content came back empty
   * every time, while the same model answers normally when it is not calling a
   * tool. So this is a property of the tool-calling template, not something a
   * prompt can reach, and the standing narration hint that used to sit in every
   * request was asking for something the model cannot do.
   *
   * A reply that is only tool_use makes Claude Code interrupt with "your
   * previous response had no visible output", which costs a turn and injects a
   * synthetic user message the run then has to be defended against. Naming the
   * tool is not narration the model didn't do - it is the one fact the turn
   * already carries, stated where the protocol requires text to exist.
   */
  private narrateIfSilent(_out: string[], _toolName: string): void {
    // A missing sentence is an empty turn, not a sentence we invent.
  }

  private startToolBlock(out: string[], state: ToolStreamState, idx: number): void {
    if (state.started) return;
    if (!state.name) state.name = `tool_${idx}`;
    this.narrateIfSilent(out, state.name);
    this.flushLateReasoning(out);
    this.closeActiveThinking(out);
    this.closeActiveText(out);
    if (!state.id) state.id = `toolu_${idx}`;
    state.blockIndex = this.nextBlockIndex++;
    state.started = true;
    out.push(
      this.frame("content_block_start", {
        type: "content_block_start",
        index: state.blockIndex,
        content_block: {
          type: "tool_use",
          id: state.id,
          name: state.name,
          input: {},
        },
      }),
    );
    if (state.pendingArgs) {
      const partial = this.appendToolArgs(state, state.pendingArgs);
      state.pendingArgs = "";
      if (partial) {
        out.push(
          this.frame("content_block_delta", {
            type: "content_block_delta",
            index: state.blockIndex,
            delta: { type: "input_json_delta", partial_json: partial },
          }),
        );
      }
    }
  }

  processDataLine(jsonStr: string): string[] {
    if (this.finished) return [];
    // [DONE] only means the upstream generation finished. Closing the Anthropic
    // message here writes a blocked tool as notice text and end_turn, and sets
    // finished, so the route's later repair never sees the block. The route
    // closes the message after it has had a chance to answer with a tool.
    if (jsonStr === "[DONE]") {
      if (!this.upstreamError) this.sawUpstreamEnd = true;
      return [];
    }
    let chunk: Record<string, unknown>;
    try {
      chunk = JSON.parse(jsonStr) as Record<string, unknown>;
    } catch {
      return [];
    }
    const out: string[] = [...this.startFrames()];
    if (this.noteUpstreamError(chunk)) return out;
    if (chunk.id && typeof chunk.id === "string") {
      this.msgId = chunk.id.replace(/^chatcmpl-/, "msg_");
    }
    const usage = chunk.usage as Record<string, unknown> | undefined;
    if (usage) {
      if (usage.prompt_tokens != null) {
        this.sawUpstreamEnd = true;
        this.inputTokens = Number(usage.prompt_tokens);
      }
      if (usage.completion_tokens != null) {
        this.outputTokens = Number(usage.completion_tokens);
      }
      const cacheRead = cacheReadInputTokensFromOpenAiUsage(usage);
      if (cacheRead != null) this.cacheReadTokens = cacheRead;
    }
    const timings = chunk.timings as Record<string, unknown> | undefined;
    if (timings) {
      const num = (key: string): number | null => {
        const n = Number(timings[key]);
        return Number.isFinite(n) ? n : null;
      };
      this.promptN = num("prompt_n") ?? this.promptN;
      this.cacheN = num("cache_n") ?? this.cacheN;
      this.promptMs = num("prompt_ms") ?? this.promptMs;
      this.predictedN = num("predicted_n") ?? this.predictedN;
      this.ttftMs = num("ttft_ms") ?? this.ttftMs;
    }
    if (chunk.choices != null && !Array.isArray(chunk.choices)) return out;
    const choices = Array.isArray(chunk.choices)
      ? (chunk.choices as Array<Record<string, unknown>>)
      : [];
    const choice = choices[0];
    if (!choice || typeof choice !== "object" || Array.isArray(choice)) return out;
    if (choice.finish_reason) {
      this.sawUpstreamEnd = true;
      this.stopReason = finishReasonToStop(String(choice.finish_reason));
      this.stopSequence = matchedStopSequence(choice);
    }
    const delta = (choice.delta as Record<string, unknown>) || {};
    const reasoningChunk =
      (typeof delta.reasoning_content === "string" && delta.reasoning_content) ||
      (typeof delta.reasoning === "string" && delta.reasoning) ||
      "";
    if (reasoningChunk) {
      this.reasoningChars += reasoningChunk.length;
      this.noteEmittedText(reasoningChunk);
      if (this.thinkingText.length < THINKING_FALLBACK_CHARS) {
        this.thinkingText += reasoningChunk;
      }
      if (this.holdLateReasoning && this.activeTextIndex != null) {
        this.lateReasoning += reasoningChunk;
      } else {
        this.flushLateReasoning(out);
        const thinkingIndex = this.ensureThinkingBlock(out);
        out.push(
          this.frame("content_block_delta", {
            type: "content_block_delta",
            index: thinkingIndex,
            delta: { type: "thinking_delta", thinking: reasoningChunk },
          }),
        );
      }
    }
    if (
      typeof delta.content === "string" &&
      delta.content.length &&
      !this.repeating
    ) {
      this.takeModelText(out, delta.content);
    }
    const toolDeltas = (delta.tool_calls as Array<Record<string, unknown>>) || [];
    for (const td of toolDeltas) {
      const idx = Number(td.index ?? 0);
      let state = this.tools.get(idx);
      const fn = (td.function as Record<string, unknown>) || {};
      if (!state) {
        state = {
          blockIndex: -1,
          id: String(td.id || ""),
          name: String(fn.name || ""),
          args: "",
          pendingArgs: "",
          started: false,
          stopped: false,
        };
        this.tools.set(idx, state);
      }
      if (fn.name) state.name = String(fn.name);
      if (td.id) state.id = String(td.id);

      const argChunk =
        typeof fn.arguments === "string" && fn.arguments.length
          ? fn.arguments
          : "";

      if (!state.started) {
        if (argChunk) {
          if (state.pendingArgs.length < WRITE_ARG_KEEP_CHARS) {
            const room = WRITE_ARG_KEEP_CHARS - state.pendingArgs.length;
            state.pendingArgs += argChunk.slice(0, Math.max(0, room));
          }
        }
        if (!state.name) continue;
        // Defer Bash/Write/Agent, tools not in the session allowlist, any
        // tool this session has already had refused, and any tool whose schema
        // allows exactly one string for a field. That last case cannot be
        // rewritten once a partial argument is on the wire: PushNotification
        // starts on the name alone, so status "completed" reached Claude Code
        // and the singleton rewrite in finish never saw the call.
        if (
          policy.shouldDeferTool(state.name, this.allowedToolNames) ||
          policy.toolNameHasRepeatedFailure(state.name, this.repeatedFailures) ||
          this.toolHasSingletonField(state.name)
        ) {
          continue;
        }
        this.startToolBlock(out, state, idx);
        continue;
      }

      if (argChunk) {
        const partial = this.appendToolArgs(state, argChunk);
        if (partial) {
          out.push(
            this.frame("content_block_delta", {
              type: "content_block_delta",
              index: state.blockIndex,
              delta: { type: "input_json_delta", partial_json: partial },
            }),
          );
        }
      }
    }
    return out;
  }

  finish(): string[] {
    const parts = this.finishParts();
    return [...parts.contentFrames, ...parts.stopFrames];
  }

  /**
   * Split finish so the Anthropic route can run a one-shot tool repair before
   * message_stop when outbound blocked all tool_uses.
   */
  finishParts(opts?: { omitBlockedNotices?: boolean }): {
    contentFrames: string[];
    stopFrames: string[];
    blockedOnly: boolean;
    blockedNotices: string[];
    blockedTools: Array<{
      name: string;
      argsRaw: string;
      reason: string;
      id: string;
    }>;
  } {
    if (this.finished) {
      return {
        contentFrames: [],
        stopFrames: [],
        blockedOnly: false,
        blockedNotices: [],
        blockedTools: [],
      };
    }
    this.finished = true;
    const contentFrames: string[] = [...this.startFrames()];
    this.flushTextHold(contentFrames);
    const blockedNotices: string[] = [];
    const blockedTools: Array<{
      name: string;
      argsRaw: string;
      reason: string;
      id: string;
    }> = [];
    for (const [idx, state] of this.tools) {
      if (state.started) continue;
      if (!(state.name || state.pendingArgs || state.id)) continue;
      let argsRaw = policy.dropUnknownToolArgs(
        state.name,
        `${state.pendingArgs || ""}${state.args || ""}`,
        this.allowedFields,
      );
      if (argsRaw !== `${state.pendingArgs || ""}${state.args || ""}`) {
        state.pendingArgs = argsRaw;
        state.args = "";
      }
      if (/^bash$/i.test(state.name)) {
        if (this.rejectStatusEcho && policy.bashIsStatusEcho(argsRaw)) {
          state.stopped = true;
          continue;
        }
        const adj = adjustBashBackgroundArgs(argsRaw);
        if (adj.blockReason) {
          blockedNotices.push(
            policy.blockedNotice(state.name, adj.blockReason),
          );
          blockedTools.push({
            name: state.name,
            argsRaw,
            reason: adj.blockReason,
            id: state.id,
          });
          state.stopped = true;
          continue;
        }
        if (adj.argsRaw !== argsRaw) {
          argsRaw = adj.argsRaw;
          state.pendingArgs = argsRaw;
          state.args = "";
        }
      }
      const broken = this.outboundBroken(state.name, argsRaw);
      if (broken) {
        blockedNotices.push(
          policy.blockedNotice(state.name, broken.reason),
        );
        blockedTools.push({
          name: state.name,
          argsRaw,
          reason: broken.reason,
          id: state.id,
        });
        state.stopped = true;
        continue;
      }
      this.startToolBlock(contentFrames, state, idx);
    }
    const anyToolStarted = [...this.tools.values()].some((s) => s.started);
    const blockedOnly = blockedNotices.length > 0 && !anyToolStarted;

    // A file body cut mid-JSON means the reply hit the output-token limit. Say
    // so: "max_tokens" is the one stop_reason a client can act on, whereas the
    // old "end_turn" made a cut-off turn indistinguishable from a finished one.
    if (
      blockedOnly &&
      blockedTools.some((b) => /truncated/i.test(b.reason))
    ) {
      this.stopReason = "max_tokens";
    }

    this.closeActiveThinking(contentFrames);
    this.closeActiveText(contentFrames);
    for (const state of this.tools.values()) {
      if (!state.started || state.stopped) continue;
      state.stopped = true;
      contentFrames.push(
        this.frame("content_block_stop", {
          type: "content_block_stop",
          index: state.blockIndex,
        }),
      );
    }

    const stopFrames = this.buildStopFrames(this.stopReason || "end_turn");

    return {
      contentFrames,
      stopFrames,
      blockedOnly,
      blockedNotices,
      blockedTools,
    };
  }

  /** Append a corrected answer after a refused call was replayed internally. */
  emitFollowupAnswer(text: string): string[] {
    const out: string[] = [];
    const wasFinished = this.finished;
    this.finished = false;
    const textIndex = this.ensureTextBlock(out);
    out.push(
      this.frame("content_block_delta", {
        type: "content_block_delta",
        index: textIndex,
        delta: { type: "text_delta", text },
      }),
    );
    this.closeActiveText(out);
    this.stopReason = "end_turn";
    this.finished = wasFinished;
    return out;
  }

  /** Append blocked-notice text after a failed repair (content still open path). */
  emitBlockedNotices(notices: string[]): string[] {
    if (!notices.length) return [];
    const out: string[] = [];
    const wasFinished = this.finished;
    this.finished = false;
    const textIndex = this.ensureTextBlock(out);
    const text = `\n${notices.join("\n\n")}\n`;
    out.push(
      this.frame("content_block_delta", {
        type: "content_block_delta",
        index: textIndex,
        delta: { type: "text_delta", text },
      }),
    );
    this.closeActiveText(out);
    this.stopReason = "end_turn";
    this.finished = wasFinished;
    return out;
  }

  /**
   * After a block-only finishParts, emit tool_use blocks from a repair completion
   * before stop frames are written.
   */
  emitRepairToolCalls(
    toolCalls: Array<Record<string, unknown>>,
    allowedToolNames?: Set<string> | null,
  ): { frames: string[]; emitted: boolean; notices: string[] } {
    const frames: string[] = [];
    const notices: string[] = [];
    let emitted = false;
    const wasFinished = this.finished;
    this.finished = false;

    for (let i = 0; i < toolCalls.length; i++) {
      const tc = toolCalls[i]!;
      const fn = (tc.function as Record<string, unknown>) || {};
      const name = String(fn.name || "");
      let argsRaw = policy.dropUnknownToolArgs(
        name,
        String(fn.arguments || ""),
        this.allowedFields,
      );
      if (/^bash$/i.test(name)) {
        if (this.rejectStatusEcho && policy.bashIsStatusEcho(argsRaw)) continue;
        const adj = adjustBashBackgroundArgs(argsRaw);
        if (adj.blockReason) {
          notices.push(policy.blockedNotice(name, adj.blockReason));
          continue;
        }
        argsRaw = adj.argsRaw;
      }
      const broken = this.outboundBroken(name, argsRaw, allowedToolNames);
      if (broken) {
        notices.push(policy.blockedNotice(name, broken.reason));
        continue;
      }
      const state: ToolStreamState = {
        blockIndex: -1,
        id: String(tc.id || `toolu_repair_${i}`),
        name,
        args: "",
        pendingArgs: argsRaw || "{}",
        started: false,
        stopped: false,
      };
      this.tools.set(1000 + i, state);
      this.startToolBlock(frames, state, 1000 + i);
      state.stopped = true;
      frames.push(
        this.frame("content_block_stop", {
          type: "content_block_stop",
          index: state.blockIndex,
        }),
      );
      emitted = true;
    }

    if (emitted) this.stopReason = "tool_use";
    this.finished = wasFinished;
    return { frames, emitted, notices };
  }

  /**
   * False when the upstream stream stopped without ever sending a finish_reason
   * or a usage chunk - a cancel or a dropped connection, not a finished reply.
   * The caller must not close such a turn with a normal stop: `end_turn` is
   * indistinguishable from the model finishing, so the client banks a
   * mid-sentence answer as complete.
   */
  upstreamCompleted(): boolean {
    return this.sawUpstreamEnd || this.upstreamError != null;
  }

  buildStopFrames(stopReason?: string): string[] {
    let reason = stopReason || this.stopReason || "end_turn";
    if (this.spentOutputBudget()) reason = "max_tokens";
    // Anthropic invariant: a message carrying tool_use blocks ends with
    // stop_reason "tool_use". Only real truncation outranks it. Deriving this
    // from the upstream finish_reason alone is not safe: a client drop or a GPU
    // crash never delivers one, so the turn used to ship a tool_use block beside
    // "end_turn" and Claude Code rendered the tool and ended the run.
    if (reason !== "max_tokens" && this.emittedToolNames().length > 0) {
      reason = "tool_use";
    } else if (reason === "tool_use") {
      // The mirror of the invariant above, and just as load-bearing. When the
      // model's tool markup is malformed the adapter strips it and no tool_use
      // block survives, but the upstream finish_reason still said tool_calls.
      // Claude Code then receives a message announcing a tool call that is not
      // there, treats the turn as empty, and spends a round trip prodding with
      // "your previous response had no visible output" - three times in a
      // single observed run.
      reason = "end_turn";
    }
    const usage: Record<string, number> = {
      output_tokens: this.outputTokens,
    };
    const uncachedInput = splitAnthropicInputTokens(
      this.inputTokens,
      this.cacheReadTokens,
    );
    if (this.inputTokens > 0) usage.input_tokens = uncachedInput;
    if (this.cacheReadTokens != null) {
      usage.cache_read_input_tokens = this.cacheReadTokens;
    }
    // As in the non-streaming builder: the stop string is only reportable when
    // nothing with a stronger claim on stop_reason happened in this turn.
    const matchedStop = reason === "end_turn" ? this.stopSequence : null;
    return [
      this.frame("message_delta", {
        type: "message_delta",
        delta: {
          stop_reason: matchedStop ? "stop_sequence" : reason,
          stop_sequence: matchedStop,
        },
        usage,
      }),
      this.frame("message_stop", { type: "message_stop" }),
    ];
  }
}

/** Parse OpenAI SSE buffer and emit Anthropic SSE strings. */
export function pushOpenAiSseBytes(
  buf: string,
  translator: OpenAiToAnthropicSse,
): {
  frames: string[];
  rest: string;
  compactSummaries: Array<Record<string, unknown>>;
} {
  const parts = buf.split("\n");
  const rest = parts.pop() ?? "";
  const frames: string[] = [];
  const compactSummaries: Array<Record<string, unknown>> = [];
  for (const line of parts) {
    const trimmed = line.trim();
    if (trimmed.startsWith(": manthan-compact-summary ")) {
      const raw = trimmed.slice(": manthan-compact-summary ".length).trim();
      try {
        const obj = JSON.parse(raw) as Record<string, unknown>;
        compactSummaries.push(obj);
        const text = String(obj.text || "").trim();
        if (text) {
          frames.push(
            ...translator.emitVisibleNotice(
              `Chat context summarised:\n\n${text}\n`,
            ),
          );
        }
      } catch {
        /* ignore bad comment JSON */
      }
      continue;
    }
    if (!trimmed.startsWith("data:")) continue;
    const payload = trimmed.slice(5).trim();
    frames.push(...translator.processDataLine(payload));
  }
  return { frames, rest, compactSummaries };
}
