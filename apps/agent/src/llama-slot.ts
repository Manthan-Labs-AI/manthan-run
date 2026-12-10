/**
 * Claude helper sessions use an /aux suffix. Slot selection itself is
 * scheduleSlot in slot-kv-guard.ts. Do not put a picker in this file.
 * The removed pin (main on slot 0, aux on the last slot) must not come back.
 */

export function isClaudeAuxSession(sessionId?: string | null): boolean {
  return /\/aux[0-9a-f]+/i.test(sessionId || "");
}

/**
 * True when the job body is a Claude sidecar even if session_id lost `/aux`
 * (title, severity classifier, bash permission). Must borrow/preserve main KV.
 */
export function isClaudeAuxJobShape(opts: {
  sessionId?: string | null;
  messages?: Array<{ role?: string }>;
  tools?: unknown;
}): boolean {
  if (isClaudeAuxSession(opts.sessionId)) return true;
  if (Array.isArray(opts.tools) && opts.tools.length > 0) return false;
  const msgs = opts.messages || [];
  if (msgs.length === 0) return false;
  return !msgs.some((m) => m.role === "assistant" || m.role === "tool");
}
