/**
 * Pin the leading system message bytes across turns.
 *
 * Chat templates emit system, then tool schemas, then the transcript. Growing
 * or editing the system message mid-session shifts every tool token and drops
 * llama.cpp prefix cache to ~0 even when the system head is byte-identical.
 *
 * Keep the first-seen system prefix; move newly appended (or mid-edited) text
 * onto the latest user/tool message so the model still sees it.
 */

type SystemMsg = { role: string; content?: string };

/**
 * Text that is new in `current` compared with `previous`.
 * An append returns only the added suffix. An edit in the middle returns
 * from the first changed line, not the unchanged head.
 */
export function changedSystemTail(previous: string, current: string): string {
  if (current.startsWith(previous)) {
    return current.slice(previous.length).replace(/^\n+/, "");
  }
  let i = 0;
  const n = Math.min(previous.length, current.length);
  while (i < n && previous.charCodeAt(i) === current.charCodeAt(i)) i++;
  const lineAt = i === 0 ? -1 : current.lastIndexOf("\n", i - 1);
  const start = lineAt >= 0 ? lineAt + 1 : 0;
  return current.slice(start).replace(/^\n+/, "");
}

/**
 * Keep `previousSystem` as the system message; attach the delta to the latest
 * user or tool turn.
 */
export function relocateChangedSystemTail<T extends SystemMsg>(
  messages: T[],
  previousSystem: string | null,
): { messages: T[]; system: string } {
  const idx = messages.findIndex((m) => m.role === "system");
  if (idx < 0) return { messages, system: previousSystem || "" };
  const current = messages[idx]!.content || "";
  if (!previousSystem) return { messages, system: current };
  if (current === previousSystem) return { messages, system: previousSystem };
  const extra = changedSystemTail(previousSystem, current);
  const next = messages.map((m, i) =>
    i === idx ? { ...m, content: previousSystem } : { ...m },
  );
  if (!extra.trim()) return { messages: next, system: previousSystem };
  for (let i = next.length - 1; i >= 0; i--) {
    const role = next[i]!.role;
    if (role !== "user" && role !== "tool") continue;
    const prev = next[i]!.content || "";
    next[i] = {
      ...next[i]!,
      content: prev.trim() ? `${prev}\n\n${extra}` : extra,
    };
    return { messages: next, system: previousSystem };
  }
  next.push({ role: "user", content: extra } as T);
  return { messages: next, system: previousSystem };
}
