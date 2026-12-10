/**
 * Qwen3.x chat templates (SGLang / vLLM) raise
 * "No user query found in messages" in multi-step tool mode when the payload
 * has no substantive user turn, or ends on tool results without a trailing user.
 *
 * OpenCode / Manthan often send [system, user, assistant+tools, tool, …] with
 * no final user - valid OpenAI shape, invalid for Qwen jinja.
 */

export type InferMsg = {
  role: string;
  content?: string | null;
  /**
   * Pass-through only; nothing here reads it. Narrower than `unknown` it
   * excluded callers that carry tool_calls as `unknown` (BasePrefixMessage),
   * which is the shape the base-prefix split uses.
   */
  tool_calls?: unknown;
};

function isToolResponseUserContent(content: string): boolean {
  const c = content.trim();
  return (
    (c.startsWith("<tool_response>") && c.endsWith("</tool_response>")) ||
    (c.startsWith("<function_results>") && c.endsWith("</function_results>"))
  );
}

/** At least one user turn the chat template can treat as a real query. */
export function hasRenderableUserQuery(messages: InferMsg[]): boolean {
  return messages.some((m) => {
    if (m.role !== "user") return false;
    const c = String(m.content ?? "").trim();
    if (!c) return false;
    if (isToolResponseUserContent(c)) return false;
    return true;
  });
}

/** OpenAI tool loop awaiting the next model turn (ends on tool output). */
export function endsOnToolResult(messages: InferMsg[]): boolean {
  const last = messages[messages.length - 1];
  return last?.role === "tool";
}

/**
 * What the appended turn says, and why it cannot be empty.
 *
 * This turn exists for the template, but the model reads it, and for a long
 * time it read as a user who spoke and said nothing. That is a strong pull
 * toward repetition: the likeliest continuation of a transcript that ends in
 * the assistant's own answer, followed by a blank prompt, is that answer again.
 * A Claude Code session on 2026-09-05 restated one project analysis four times
 * over, and 19 of its 23 tool turns were dispatched with a blank turn in this
 * position - one per tool result, which is every turn an agent loop takes.
 *
 * A single instruction satisfies the template and tells the model the one thing
 * that is actually true at this point in the loop: the tool output is in, keep
 * going. It is constant, so it does not disturb the cached prefix.
 *
 * The first version said "Continue the task", and the model read it as a user
 * speaking. A session on 2026-09-06 opened all eight of its last turns with
 * "I need to continue implementing the remaining fixes. Based on the tool
 * results..." and then re-read files it had already fixed, because a turn that
 * only ever says continue offers no way to be finished. So the wording has to
 * do two things the template does not care about: leave the door to done open,
 * and ask not to be answered out loud.
 */
export const INFERENCE_CONTINUATION_QUERY =
  "The tool results are above. Take the next step in the task. " +
  "If everything that was asked for is already done, say so briefly and stop " +
  "instead of checking it again. " +
  "Do not restate this instruction, and do not repeat analysis you have " +
  "already given.";

/**
 * Ensure Qwen/Laguna jinja can render. Returns the same array when unchanged.
 */
export function ensureInferenceUserQuery<T extends InferMsg>(
  messages: T[],
  opts?: { claudeCode?: boolean },
): T[] {
  // Claude Code's tool loop ends on the tool result. A trailing user turn
  // here is an instruction the client did not send.
  if (opts?.claudeCode) return messages;
  if (!messages.length) {
    return [{ role: "user", content: INFERENCE_CONTINUATION_QUERY } as T];
  }
  if (!hasRenderableUserQuery(messages) || endsOnToolResult(messages)) {
    return [...messages, { role: "user", content: INFERENCE_CONTINUATION_QUERY } as T];
  }
  return messages;
}
