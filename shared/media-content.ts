/**
 * Images and files in chat messages (30 Nov 2026).
 *
 * One place that recognizes a media part, counts media, and builds the OpenAI-compatible part a
 * destination receives. A media part is never turned into prompt text: base64 sent as text made one
 * screenshot hundreds of thousands of tokens (prod 29 Nov, OpenCode compaction loop).
 *
 * Images, files, audio and video (follow-up 30 Nov 2026). Recognition reads the part `type` only,
 * never the content: no prompt inspection is added for Privacy OFF.
 */

export type MediaKind = "image" | "file" | "audio" | "video";

/** OpenAI-compatible content parts a destination receives. */
export type TextContentPart = { type: "text"; text: string };
export type ImageContentPart = { type: "image_url"; image_url: { url: string; detail?: string } };
export type FileContentPart = { type: "file"; file: { file_data?: string; file_id?: string; filename?: string } };
export type AudioContentPart = { type: "input_audio"; input_audio: { data?: string; format?: string; url?: string } };
export type VideoContentPart = { type: "video_url"; video_url: { url: string } };
export type MediaContentPart = ImageContentPart | FileContentPart | AudioContentPart | VideoContentPart;
export type ChatContentPart = TextContentPart | MediaContentPart;

export type MediaCounts = { images: number; files: number; audio?: number; video?: number };

const IMAGE_TYPES = new Set(["image_url", "image", "input_image"]);
const FILE_TYPES = new Set(["file", "input_file", "document"]);
const AUDIO_TYPES = new Set(["input_audio", "audio", "audio_url"]);
const VIDEO_TYPES = new Set(["video", "video_url", "input_video"]);

/** The media kind of one content part (same types a gateway counts), or null. */
export function mediaKindOf(part: unknown): MediaKind | null {
  if (!part || typeof part !== "object") return null;
  const type = String((part as Record<string, unknown>).type ?? "").toLowerCase();
  if (IMAGE_TYPES.has(type)) return "image";
  if (FILE_TYPES.has(type)) return "file";
  if (AUDIO_TYPES.has(type)) return "audio";
  if (VIDEO_TYPES.has(type)) return "video";
  return null;
}

function str(v: unknown): string | undefined {
  return typeof v === "string" && v.trim() ? v : undefined;
}

/** An Anthropic `source` (base64 or url) as a URL a vision server accepts (data URI or https). */
function urlFromAnthropicSource(source: unknown, fallbackMime: string): string | undefined {
  if (!source || typeof source !== "object") return undefined;
  const s = source as Record<string, unknown>;
  if (s.type === "base64" && typeof s.data === "string" && s.data) {
    return `data:${str(s.media_type) ?? fallbackMime};base64,${s.data}`;
  }
  if (s.type === "url") return str(s.url);
  return undefined;
}

/**
 * One media part in the OpenAI chat format (`image_url` / `file`), from the OpenAI, Responses or
 * Anthropic shape. Null when the part is not media or carries nothing usable.
 */
export function toOpenAIMediaPart(part: unknown): MediaContentPart | null {
  const kind = mediaKindOf(part);
  if (!kind) return null;
  const p = part as Record<string, unknown>;
  if (kind === "audio") {
    const a = p.input_audio && typeof p.input_audio === "object" ? (p.input_audio as Record<string, unknown>) : {};
    const au = p.audio_url && typeof p.audio_url === "object" ? (p.audio_url as Record<string, unknown>) : {};
    const data = str(a.data) ?? (p.source ? undefined : str(p.data));
    const url = str(a.url) ?? str(au.url) ?? (typeof p.audio_url === "string" ? str(p.audio_url) : undefined) ?? urlFromAnthropicSource(p.source, "audio/wav");
    const format = str(a.format) ?? str(p.format);
    if (!data && !url) return null;
    return { type: "input_audio", input_audio: { ...(data ? { data } : {}), ...(url ? { url } : {}), ...(format ? { format } : {}) } };
  }
  if (kind === "video") {
    const vu = p.video_url;
    const url =
      (typeof vu === "string" ? str(vu) : vu && typeof vu === "object" ? str((vu as Record<string, unknown>).url) : undefined) ??
      str(p.url) ??
      urlFromAnthropicSource(p.source, "video/mp4");
    if (!url) return null;
    return { type: "video_url", video_url: { url } };
  }
  if (kind === "image") {
    let url: string | undefined;
    let detail: string | undefined;
    const iu = p.image_url;
    if (typeof iu === "string") url = str(iu);
    else if (iu && typeof iu === "object") {
      url = str((iu as Record<string, unknown>).url);
      detail = str((iu as Record<string, unknown>).detail);
    }
    url ??= urlFromAnthropicSource(p.source, "image/png");
    if (!detail) detail = str(p.detail);
    if (!url) return null;
    return { type: "image_url", image_url: detail ? { url, detail } : { url } };
  }
  const f = p.file && typeof p.file === "object" ? (p.file as Record<string, unknown>) : p;
  const file_data = str(f.file_data) ?? urlFromAnthropicSource(p.source, "application/pdf");
  const file_id = str(f.file_id);
  const filename = str(f.filename) ?? str(p.title);
  if (!file_data && !file_id) return null;
  return {
    type: "file",
    file: { ...(file_data ? { file_data } : {}), ...(file_id ? { file_id } : {}), ...(filename ? { filename } : {}) },
  };
}

/** Images and files in a list of messages (string contents count nothing). */
export function countMessageMedia(messages: unknown): MediaCounts {
  const out = { images: 0, files: 0, audio: 0, video: 0 };
  if (!Array.isArray(messages)) return out;
  for (const m of messages) {
    if (!m || typeof m !== "object") continue;
    const rec = m as Record<string, unknown>;
    const parts = Array.isArray(rec.content_parts) ? rec.content_parts : Array.isArray(rec.content) ? rec.content : [];
    for (const part of parts) {
      const kind = mediaKindOf(part);
      if (kind === "image") out.images += 1;
      else if (kind === "file") out.files += 1;
      else if (kind === "audio") out.audio += 1;
      else if (kind === "video") out.video += 1;
    }
  }
  return out;
}

export function hasMedia(c: MediaCounts): boolean {
  return c.images + c.files + (c.audio ?? 0) + (c.video ?? 0) > 0;
}

/** True when `after` holds fewer parts of any media kind than `before` (a part was lost). */
export function mediaLost(before: MediaCounts, after: MediaCounts): boolean {
  return (
    after.images < before.images ||
    after.files < before.files ||
    (after.audio ?? 0) < (before.audio ?? 0) ||
    (after.video ?? 0) < (before.video ?? 0)
  );
}

/**
 * Media on a system or assistant message (OpenAI shape, part types only). Those roles carry text
 * to every destination, so such a part could only be dropped: the request is refused instead.
 * Developer messages are user turns at the request boundary and carry their media.
 */
export function mediaOnTextOnlyRole(messages: unknown): "system" | "assistant" | null {
  if (!Array.isArray(messages)) return null;
  for (const m of messages) {
    if (!m || typeof m !== "object") continue;
    const rec = m as Record<string, unknown>;
    const role = rec.role === "system" || rec.role === "assistant" ? rec.role : null;
    if (!role) continue;
    const parts = Array.isArray(rec.content) ? rec.content : rec.content && typeof rec.content === "object" ? [rec.content] : [];
    if (parts.some((p) => mediaKindOf(p) != null)) return role;
  }
  return null;
}

/** The refusal for media on a system or assistant message (400 unsupported_content). */
export function mediaRoleRefusal(messages: unknown): { status: 400; body: { error: { message: string; code: "unsupported_content"; type: "invalid_request_error" } } } | null {
  const role = mediaOnTextOnlyRole(messages);
  if (!role) return null;
  return {
    status: 400,
    body: {
      error: {
        message: `An image, file, audio or video part is in a ${role} message. Media is read only in user messages and tool results. Move it to a user message or remove it and try again. Nothing was sent or charged.`,
        code: "unsupported_content",
        type: "invalid_request_error",
      },
    },
  };
}

/**
 * The parts of one message's content when it carries media: text parts and media parts in the
 * client's order, media in the OpenAI format. Null when there is no media (the message stays a string).
 */
export function contentPartsWithMedia(content: unknown): ChatContentPart[] | null {
  if (!Array.isArray(content)) return null;
  if (!content.some((p) => mediaKindOf(p) != null)) return null;
  const out: ChatContentPart[] = [];
  for (const item of content) {
    if (typeof item === "string") {
      if (item) out.push({ type: "text", text: item });
      continue;
    }
    const media = toOpenAIMediaPart(item);
    if (media) {
      out.push(media);
      continue;
    }
    if (item && typeof item === "object" && typeof (item as Record<string, unknown>).text === "string") {
      const text = (item as Record<string, unknown>).text as string;
      if (text) out.push({ type: "text", text });
    }
  }
  return out;
}

/**
 * The content a destination that reads media receives for one message. `content` is the text the
 * gateway processed (privacy, envelopes); when it no longer equals the text of the stored parts, the
 * processed text is sent as one text part followed by the media, so unprocessed text never leaves.
 */
export function wireContent(message: { content?: unknown; content_parts?: unknown }): string | ChatContentPart[] {
  const text = typeof message.content === "string" ? message.content : "";
  const parts = Array.isArray(message.content_parts) ? (message.content_parts as ChatContentPart[]) : null;
  if (!parts || !parts.some((p) => mediaKindOf(p) != null)) return text;
  const partsText = parts
    .filter((p): p is TextContentPart => p.type === "text")
    .map((p) => p.text)
    .join("\n")
    .trim();
  if (partsText === text.trim()) return parts;
  const media = parts.filter((p) => mediaKindOf(p) != null);
  return text ? [{ type: "text", text }, ...media] : media;
}

/**
 * Messages as an OpenAI-compatible destination receives them: `content_parts` is never sent as a
 * field. With `readsMedia`, a message that carried media gets its parts as content; otherwise the
 * text alone (callers refuse media for a text-only model before this runs).
 */
export function toWireMessages<T extends { content?: unknown; content_parts?: unknown }>(
  messages: T[],
  readsMedia: boolean,
): Array<Omit<T, "content_parts"> & { content: unknown }> {
  return messages.map((m) => {
    if (!("content_parts" in m)) return m as Omit<T, "content_parts"> & { content: unknown };
    const { content_parts: _parts, ...rest } = m;
    return { ...rest, content: readsMedia ? wireContent(m) : (m.content ?? "") } as Omit<T, "content_parts"> & { content: unknown };
  });
}

/**
 * Keep each message's media across a step that rebuilt the message objects (privacy processing).
 * Parts are carried only when the step kept the message list's shape (same count, same roles);
 * `wireContent` then sends the step's text with the media. Otherwise `after` is returned as is and
 * the dispatch check finds the media missing and refuses (never a silent drop).
 */
export function carryContentParts<T extends { role?: unknown; content_parts?: unknown }>(before: T[], after: T[]): T[] {
  if (after === before) return after;
  if (!before.some((m) => Array.isArray(m.content_parts))) return after;
  if (after.some((m) => Array.isArray(m.content_parts))) return after;
  if (before.length !== after.length || before.some((m, i) => m.role !== after[i]!.role)) return after;
  return after.map((m, i) => (Array.isArray(before[i]!.content_parts) ? { ...m, content_parts: before[i]!.content_parts } : m));
}
