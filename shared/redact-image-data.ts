/**
 * Image data never reaches a stored record (21 Dec 2026).
 *
 * Every path that keeps a copy of a request or transcript for later (failed-request job records, privacy prompt and
 * outbound captures, debug dumps) replaces inline image data with IMAGE_OMITTED first, whether or not images are
 * enabled for any model. Both shapes are covered: OpenAI parts (`image_url` / `image` / `input_image` with a URL or a
 * data URI) and Anthropic blocks (`source: { type: "base64", data }`), at any depth (a `tool_result`'s content
 * included), plus any `data:<type>;base64,...` URI inside free text. Only the data is replaced: the part, its type and
 * its media type stay, so a record still shows that an image was there.
 *
 * Not applied to the payload a queued or running job needs to execute (a vision model reads it): that copy is purged
 * when the job finishes (db.ts storedMessagesJson keeps "[]" for every finished status).
 */
export const IMAGE_OMITTED = "<image omitted>";

const IMAGE_PART_TYPES = new Set(["image_url", "image", "input_image"]);
/** A data URI with base64 data, anywhere in text. */
const DATA_URI_RE = /data:[a-z0-9.+-]+\/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=_-]+/gi;
/** In serialized JSON (possibly escaped once): an Anthropic base64 source's data value, in either key order. */
const B64_SOURCE_DATA_AFTER_TYPE_RE = /(\\?"type\\?"\s*:\s*\\?"base64\\?"[^{}]*?\\?"data\\?"\s*:\s*\\?")[A-Za-z0-9+/=_-]+/g;
const B64_SOURCE_DATA_BEFORE_TYPE_RE = /(\\?"data\\?"\s*:\s*\\?")[A-Za-z0-9+/=_-]{16,}(\\?"[^{}]*?\\?"type\\?"\s*:\s*\\?"base64\\?")/g;

/** Free text (a debug frame, a captured prompt, a log line) with every inline image's data replaced. */
export function redactImageDataInText(text: string): string {
  if (!text || (text.indexOf("base64") < 0)) return text;
  return text
    .replace(DATA_URI_RE, IMAGE_OMITTED)
    .replace(B64_SOURCE_DATA_AFTER_TYPE_RE, `$1${IMAGE_OMITTED}`)
    .replace(B64_SOURCE_DATA_BEFORE_TYPE_RE, `$1${IMAGE_OMITTED}$2`);
}

function redactPart(part: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = { ...part };
  const iu = out.image_url;
  if (typeof iu === "string") out.image_url = IMAGE_OMITTED;
  else if (iu && typeof iu === "object") out.image_url = { ...(iu as Record<string, unknown>), url: IMAGE_OMITTED };
  if (typeof out.url === "string") out.url = IMAGE_OMITTED;
  if (typeof out.data === "string") out.data = IMAGE_OMITTED;
  const src = out.source;
  if (src && typeof src === "object") {
    const s = { ...(src as Record<string, unknown>) };
    if (typeof s.data === "string") s.data = IMAGE_OMITTED;
    if (typeof s.url === "string") s.url = IMAGE_OMITTED;
    out.source = s;
  }
  return out;
}

/**
 * A copy of any JSON-like value (messages, a request body, a record) with image data replaced. Strings that hold a data
 * URI are redacted as text. The input is never changed. Non-plain values are returned as they are.
 */
export function redactImageData<T>(value: T): T {
  return walk(value, 0) as T;
}

function walk(v: unknown, depth: number): unknown {
  if (depth > 64) return v;
  if (typeof v === "string") return redactImageDataInText(v);
  if (Array.isArray(v)) return v.map((x) => walk(x, depth + 1));
  if (!v || typeof v !== "object") return v;
  const proto = Object.getPrototypeOf(v);
  if (proto !== Object.prototype && proto !== null) return v;
  const rec = v as Record<string, unknown>;
  const type = typeof rec.type === "string" ? rec.type.toLowerCase() : "";
  const base = IMAGE_PART_TYPES.has(type) ? redactPart(rec) : rec;
  const out: Record<string, unknown> = {};
  for (const [k, x] of Object.entries(base)) out[k] = walk(x, depth + 1);
  return out;
}
