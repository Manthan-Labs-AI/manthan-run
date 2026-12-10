/** Map technical / internal errors to calm user-facing copy. */

export function friendlyError(raw: unknown, fallback?: string): string {
  const text = normalize(raw);
  if (!text) {
    return fallback || "Something went wrong. Please try again.";
  }

  // Unwrap before status-code shortcuts (400 was masking exceed_context).
  const unwrapped = unwrapLlamaServerPayload(text);
  if (unwrapped && unwrapped !== text) {
    return friendlyError(unwrapped, fallback);
  }

  if (
    /exceed_context_size|exceeds the available context|n_prompt_tokens|context size|prompt still exceeds context after compact|cannot safely compact|wiping slot KV/i.test(
      text,
    )
  ) {
    return "This chat is too long for the model context. Start a new chat or clear old tool results, then try again.";
  }

  // Machine-tagged loading error - keep verbatim (already user-friendly, and
  // the API maps the model_loading: prefix to a clean 503 + retry hint).
  if (/^model_loading:/i.test(text)) {
    return text;
  }

  if (/loading model|unavailable_error|model is loading/i.test(text)) {
    return "The local model is still loading. Wait a minute and try again.";
  }

  if (/llama-server.*empty body|returned empty body/i.test(text)) {
    return "The local model didn’t return an answer. Restart the worker and try again.";
  }

  if (/llama-server\s*503/i.test(text)) {
    return "The local model is still loading. Wait a minute and try again.";
  }

  if (/llama-server\s*5\d\d|internal server error/i.test(text)) {
    return "The local model hit an internal error. Restart the worker and try again.";
  }

  if (
    /JSON schema conversion failed|Pattern must start with|failed to parse grammar|Failed to initialize samplers/i.test(
      text,
    )
  ) {
    return "A tool schema from the client isn’t compatible with the local model. Retry after updating Manthan, or disable the offending tool.";
  }

  if (/llama-server\s*4\d\d|bad request/i.test(text)) {
    return "The model couldn’t process that request. Try rephrasing, or start a new chat.";
  }

  if (/model mismatch|different weights/i.test(text)) {
    return "The worker loaded the wrong model. Restart the agent so it can bind a free port.";
  }

  if (/econnrefused|fetch failed|network|enotfound/i.test(text)) {
    return "Can’t reach the local model server. Restart the Manthan worker.";
  }

  if (/timeout|timed out/i.test(text)) {
    return "That took too long and timed out. Please try again.";
  }

  const cleaned = stripTechnicalNoise(text);
  if (cleaned.length > 280) return `${cleaned.slice(0, 277)}…`;
  if (/^\s*\{/.test(cleaned)) {
    return fallback || "Something went wrong while generating a reply. Please try again.";
  }
  return cleaned;
}

function normalize(raw: unknown): string {
  if (raw == null) return "";
  if (typeof raw === "string") return raw.trim();
  if (raw instanceof Error) return raw.message.trim();
  try {
    return JSON.stringify(raw);
  } catch {
    return String(raw);
  }
}

function unwrapLlamaServerPayload(text: string): string | null {
  const llama = text.match(/llama-server\s+\d+:\s*(\{[\s\S]*\})\s*$/i);
  if (!llama) return null;
  try {
    const parsed = JSON.parse(llama[1]) as {
      error?: { message?: string } | string;
      message?: string;
    };
    const msg =
      typeof parsed.error === "string"
        ? parsed.error
        : parsed.error?.message || parsed.message;
    return msg?.trim() || null;
  } catch {
    return null;
  }
}

function stripTechnicalNoise(text: string): string {
  const unwrapped = unwrapLlamaServerPayload(text);
  if (unwrapped) return friendlyError(unwrapped);
  return text.replace(/\s+/g, " ").trim();
}
