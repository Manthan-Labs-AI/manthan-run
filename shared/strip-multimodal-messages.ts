/**
 * Strip multimodal parts for non-Omni models so Laguna/MiniMax never see
 * audio/video/image payloads (gated by isQwen3OmniModel at call site).
 */
export function stripMultimodalContentParts(
  messages: unknown,
): unknown {
  if (!Array.isArray(messages)) return messages;
  return messages.map((m) => {
    if (!m || typeof m !== "object") return m;
    const msg = { ...(m as Record<string, unknown>) };
    const c = msg.content;
    if (!Array.isArray(c)) return msg;
    const kept: unknown[] = [];
    const textBits: string[] = [];
    for (const part of c) {
      if (typeof part === "string") {
        kept.push(part);
        continue;
      }
      if (!part || typeof part !== "object") continue;
      const p = part as Record<string, unknown>;
      const t = String(p.type || "").toLowerCase();
      if (t === "text" || t === "input_text") {
        kept.push(part);
        if (typeof p.text === "string") textBits.push(p.text);
        continue;
      }
      if (
        t === "image_url" ||
        t === "input_image" ||
        t === "image" ||
        t === "input_audio" ||
        t === "audio" ||
        t === "audio_url" ||
        t === "video_url" ||
        t === "input_video" ||
        t === "video"
      ) {
        continue;
      }
      kept.push(part);
    }
    if (kept.length === 0 && textBits.length === 0) {
      msg.content = "[multimodal content omitted - model is text-only]";
    } else if (kept.length === 1 && typeof kept[0] === "string") {
      msg.content = kept[0];
    } else if (
      kept.length === 1 &&
      kept[0] &&
      typeof kept[0] === "object" &&
      String((kept[0] as Record<string, unknown>).type || "") === "text"
    ) {
      msg.content = (kept[0] as Record<string, unknown>).text ?? kept;
    } else {
      msg.content = kept.length ? kept : textBits.join("\n");
    }
    return msg;
  });
}

/**
 * vLLM-Omni chat completions default to text+audio. Text chat / OpenAI clients
 * must pin text-only or WAV base64 lands in `delta.content`.
 */
export const OMNI_TEXT_ONLY_MODALITIES = ["text"] as const;

/** True when a stream chunk is Omni speech (not assistant prose). */
export function isOmniAudioContentDelta(
  content: string | null | undefined,
  modality?: string | null,
): boolean {
  if (String(modality || "").toLowerCase() === "audio") return true;
  const s = String(content || "").trim();
  if (!s) return false;
  // WAV / RIFF in base64 ("RIFF" → UklGR…)
  if (/^UklGR/i.test(s)) return true;
  // MP3 / ID3
  if (/^SUQz/i.test(s)) return true;
  // Mid-chunk or choice payload that embeds WAVE/fmt markers.
  if (
    s.length > 80 &&
    /^[A-Za-z0-9+/=\s]+$/.test(s) &&
    /QVZFZm10|WAVE|RIFF/i.test(s)
  ) {
    return true;
  }
  return false;
}

/** Drop trailing Omni audio base64 that leaked into a text reply. */
export function stripLeakedOmniAudioFromText(text: string): string {
  if (!text) return text;
  const cut = text.search(/UklGR[A-Za-z0-9+/=]{16,}/);
  if (cut >= 0) return text.slice(0, cut).trimEnd();
  return text;
}
