/**
 * Resolve coding-agent client identity for logging, tool-stream policy,
 * and base-prefix fingerprinting.
 *
 * Additive only - never invents OpenCode/Cline signals.
 */

export type ClientIdentitySource =
  | "header"
  | "user-agent"
  | "continue-session"
  | "kilo-signal"
  | "opencode-session"
  | "none";

export type ResolvedClientIdentity = {
  /** Free-form name (cline | opencode | continue | kilo | …), max 64. */
  clientName: string | null;
  source: ClientIdentitySource;
};

function headerString(
  headers: Record<string, unknown>,
  ...keys: string[]
): string | undefined {
  for (const k of keys) {
    const v = headers[k] ?? headers[k.toLowerCase()];
    if (typeof v === "string" && v.trim()) return v.trim();
    if (Array.isArray(v) && typeof v[0] === "string" && v[0].trim()) {
      return v[0].trim();
    }
  }
  return undefined;
}

const CONTINUE_UA =
  /\bContinue(?:\.dev)?\/|\bContinue\b|continuedev|vscode-continue/i;

/** Kilo VS Code / JetBrains / CLI User-Agent (DEFAULT_HEADERS). */
const KILO_UA = /\bKilo-Code\/|\bkilo-code\//i;

/** OpenCode CLI / desktop User-Agent fragments. */
const OPENCODE_UA = /\bopencode\b|\bOpenCode\//i;

/**
 * Coding-worker completions (manthan_delegate and the worker bench).
 * Exact agent, so a browser UA that merely mentions the product does not match.
 */
export function isWorkerDelegationRequest(
  headers?: Record<string, unknown>,
): boolean {
  if (!headers) return false;
  const tagged = headerString(headers, "x-manthan-client", "x-client-name");
  if (tagged === "manthan-workers") return true;
  const ua = headerString(headers, "user-agent", "User-Agent") || "";
  return ua === "manthan-workers" || ua.startsWith("manthan-workers/");
}

function hasContinueSession(headers: Record<string, unknown>): boolean {
  return !!headerString(
    headers,
    "x-continue-session-id",
    "x-continue-conversation-id",
  );
}

function hasOpenCodeSession(headers: Record<string, unknown>): boolean {
  return !!headerString(
    headers,
    "x-opencode-session-id",
    "x-opencode-session",
    "x-opencode-request-id",
  );
}

function hasKiloSignal(headers: Record<string, unknown>): boolean {
  if (
    headerString(
      headers,
      "x-kilo-session",
      "x-kilocode-version",
      "X-Kilocode-Version",
      "x-kilocode-mode",
      "X-KiloCode-Mode",
      "x-kilo-client",
      "x-kilo-request",
      "x-kilo-project",
    )
  ) {
    return true;
  }
  const originator = headerString(headers, "originator");
  if (originator && /kilo/i.test(originator)) return true;
  const title = headerString(headers, "x-title", "X-Title");
  if (title && /kilo\s*code/i.test(title)) return true;
  const referer = headerString(
    headers,
    "http-referer",
    "HTTP-Referer",
    "referer",
  );
  if (referer && /kilocode\.ai/i.test(referer)) return true;
  return false;
}

/** True when the request is identified as Continue.dev. */
export function isContinueClient(
  clientName?: string | null,
  headers?: Record<string, unknown>,
): boolean {
  if (/continue/i.test(clientName || "")) return true;
  if (!headers) return false;
  if (hasContinueSession(headers)) return true;
  const ua = headerString(headers, "user-agent", "User-Agent") || "";
  return CONTINUE_UA.test(ua);
}

/** True when the request is identified as Kilo Code. */
export function isKiloClient(
  clientName?: string | null,
  headers?: Record<string, unknown>,
): boolean {
  if (/kilo/i.test(clientName || "")) return true;
  if (!headers) return false;
  if (hasKiloSignal(headers)) return true;
  const ua = headerString(headers, "user-agent", "User-Agent") || "";
  return KILO_UA.test(ua);
}

/** True when the request is identified as OpenCode. */
export function isOpenCodeClient(
  clientName?: string | null,
  headers?: Record<string, unknown>,
): boolean {
  if (/opencode/i.test(clientName || "")) return true;
  if (!headers) return false;
  if (hasOpenCodeSession(headers)) return true;
  const ua = headerString(headers, "user-agent", "User-Agent") || "";
  return OPENCODE_UA.test(ua);
}

/**
 * True when the request is Claude Code (Anthropic Messages gateway or tagged
 * OpenAI loopback). Used to gate Claude-only coding quality coach / defaults.
 * Never true for explicit cline / continue / opencode / kilo.
 */
export function isClaudeCodeClient(
  clientName?: string | null,
  headers?: Record<string, unknown>,
): boolean {
  const name = (clientName || "").trim();
  if (/^(cline|continue|opencode|kilo)$/i.test(name)) return false;
  if (/claude[-_]?code/i.test(name)) return true;
  if (!headers) return false;
  if (headerString(headers, "x-claude-code-session-id")) return true;
  const tagged = headerString(headers, "x-manthan-client", "x-client-name");
  if (tagged && /claude[-_]?code/i.test(tagged)) return true;
  return false;
}

/**
 * Kilo / OpenCode / Claude Code share interleaved reasoning + tool-loop stash.
 * Explicit cline/continue names are never treated as these clients.
 */
export function wantsReasoningToolLoop(
  clientName?: string | null,
  headers?: Record<string, unknown>,
): boolean {
  if (/^(cline|continue)$/i.test((clientName || "").trim())) return false;
  if (isClaudeCodeClient(clientName, headers)) return true;
  return (
    isKiloClient(clientName, headers) || isOpenCodeClient(clientName, headers)
  );
}

/**
 * Prefer explicit Manthan/client headers, then Continue / Kilo / OpenCode
 * signals / User-Agent. Does not override an explicit opencode/cline name.
 */
export function resolveClientName(
  headers: Record<string, unknown>,
): ResolvedClientIdentity {
  const explicit = headerString(
    headers,
    "x-manthan-client",
    "x-client-name",
  );
  if (explicit) {
    return {
      clientName: explicit.slice(0, 64),
      source: "header",
    };
  }

  if (hasContinueSession(headers)) {
    return { clientName: "continue", source: "continue-session" };
  }

  if (hasKiloSignal(headers)) {
    return { clientName: "kilo", source: "kilo-signal" };
  }

  if (hasOpenCodeSession(headers)) {
    return { clientName: "opencode", source: "opencode-session" };
  }

  const ua = headerString(headers, "user-agent", "User-Agent");
  if (ua && CONTINUE_UA.test(ua)) {
    return { clientName: "continue", source: "user-agent" };
  }
  if (ua && KILO_UA.test(ua)) {
    return { clientName: "kilo", source: "user-agent" };
  }
  if (ua && OPENCODE_UA.test(ua)) {
    return { clientName: "opencode", source: "user-agent" };
  }

  return { clientName: null, source: "none" };
}

/**
 * Version string for base-prefix fingerprinting.
 * Feeds the existing `clineVersion` job field (name is historical).
 */
export function resolveClientVersion(
  headers: Record<string, unknown>,
  clientName?: string | null,
): string | undefined {
  if (isContinueClient(clientName, headers)) {
    const cont = headerString(
      headers,
      "x-continue-version",
      "x-continue-client-version",
      "x-client-version",
    );
    if (cont) return cont.slice(0, 64);
  }

  if (isKiloClient(clientName, headers)) {
    const kilo = headerString(
      headers,
      "x-kilocode-version",
      "X-Kilocode-Version",
      "x-kilo-version",
      "x-client-version",
    );
    if (kilo) return kilo.slice(0, 64);
  }

  const generic = headerString(
    headers,
    "x-cline-version",
    "x-cline-client-version",
    "x-client-version",
    "x-continue-version",
    "x-kilocode-version",
    "X-Kilocode-Version",
  );
  return generic ? generic.slice(0, 64) : undefined;
}
