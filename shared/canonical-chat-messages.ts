/**
 * Client chat messages reduced to the canonical field set every Manthan layer sends to an engine:
 * text flattened into `content`, images and files kept in `content_parts`, tool calls normalized.
 * The gateway's request boundary (apps/api/src/chat-v1/request-boundary.ts) and the local server
 * both use this one function, so a message reaches the agent in the same shape either way.
 */
import { ensureToolCallIds } from "./ensure-tool-call-ids";
import { normalizeToolCalls } from "./openai-tools";
import { contentPartsWithMedia, mediaKindOf } from "./media-content";
import type { ChatMessage } from "./chat-message";

/** Kept on a tool message. A user or system name is dropped and not stored. */
const TOOL_NAME = "name";

function textOf(value: unknown): string | undefined {
  if (typeof value === "string") return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return undefined;
}

export function normalizeMessageContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (typeof content === "number" && Number.isFinite(content)) return String(content);
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const item of content) {
      if (typeof item === "string") {
        if (item) parts.push(item);
        continue;
      }
      if (typeof item === "number" && Number.isFinite(item)) {
        parts.push(String(item));
        continue;
      }
      if (!item || typeof item !== "object") continue;
      // An image or file is never prompt text (brief item 6): it travels in `content_parts`
      // to a model that reads it, and is refused before dispatch for one that does not.
      if (mediaKindOf(item)) continue;
      const rec = item as Record<string, unknown>;
      if (typeof rec.text === "string" && rec.text) {
        parts.push(rec.text);
        continue;
      }
      if (typeof rec.text === "number" && Number.isFinite(rec.text)) {
        parts.push(String(rec.text));
        continue;
      }
      const maybe = JSON.stringify(rec);
      if (maybe && maybe !== "{}") parts.push(maybe);
    }
    return parts.join("\n").trim();
  }
  if (content == null) return "";
  if (typeof content === "object") {
    const rec = content as Record<string, unknown>;
    if (typeof rec.text === "string") return rec.text;
    if (typeof rec.text === "number" && Number.isFinite(rec.text)) return String(rec.text);
    if (mediaKindOf(rec)) return "";
    try {
      return JSON.stringify(rec);
    } catch {
      return String(content);
    }
  }
  return String(content);
}

/** Client messages reduced to the canonical field set. Unknown keys are omitted. */
export function canonicalChatMessages(raw: unknown): ChatMessage[] | null {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  const out: ChatMessage[] = [];
  for (const m of raw) {
    if (!m || typeof m !== "object") continue;
    const rec = m as Record<string, unknown>;
    const roleRaw = typeof rec.role === "string" ? rec.role : "user";
    const content = normalizeMessageContent(rec.content);
    // Images and files, in order with the text, for a destination that reads them.
    const parts = contentPartsWithMedia(rec.content);
    const media = parts ? { content_parts: parts } : {};

    if (roleRaw === "tool") {
      const name = textOf(rec[TOOL_NAME]);
      const tool_call_id = textOf(rec.tool_call_id);
      out.push({
        role: "tool",
        content,
        ...(tool_call_id ? { tool_call_id } : {}),
        ...(name ? { name } : {}),
        ...media,
      });
      continue;
    }

    if (roleRaw === "system") {
      out.push({ role: "system", content });
      continue;
    }

    if (roleRaw === "assistant") {
      const tool_calls = normalizeToolCalls(rec.tool_calls);
      const reasoning =
        textOf(rec.reasoning_content)?.trim() || textOf(rec.reasoning)?.trim() || "";
      out.push({
        role: "assistant",
        content,
        ...(tool_calls ? { tool_calls } : {}),
        ...(reasoning ? { reasoning_content: reasoning } : {}),
      });
      continue;
    }

    out.push({ role: "user", content, ...media });
  }
  return out.length > 0 ? ensureToolCallIds(out) : null;
}
