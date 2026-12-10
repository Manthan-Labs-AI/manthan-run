/**
 * MiniMax M2.7 chat_template.jinja (nvidia/MiniMax-M2.7-NVFP4) raises
 * "Message has tool role, but there was no previous assistant message with a
 * tool call!" whenever a `tool` message follows an assistant turn that carries
 * no `tool_calls` - the template only sets `last_tool_call.name` inside the
 * `message.tool_calls` branch.
 *
 * That happens in real sessions when the assistant turn's tool_calls were lost
 * (XML markup left in content, reasoning leak, history replay), so repair the
 * history instead of letting every follow-up turn 400.
 *
 * Shape must stay OpenAI-valid: vLLM validates `function.arguments` as a
 * string, so never send a parsed object.
 */
import { argsToString, newToolCallId, type OpenAIToolCall } from "./openai-tools";

export type MinimaxChatMessage = {
  role: string;
  content?: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: OpenAIToolCall[];
};

/** OpenAI-shaped tool_call: nested function, `arguments` as a JSON string. */
export function normalizeToolCallForMinimaxTemplate(
  tc: OpenAIToolCall | Record<string, unknown>,
): OpenAIToolCall {
  const anyTc = tc as Record<string, unknown>;
  const fn =
    anyTc.function && typeof anyTc.function === "object"
      ? (anyTc.function as Record<string, unknown>)
      : null;
  const name =
    (typeof fn?.name === "string" && fn.name.trim() ? fn.name.trim() : "") ||
    (typeof anyTc.name === "string" && anyTc.name.trim()
      ? anyTc.name.trim()
      : "") ||
    "tool";
  const args = argsToString(fn?.arguments ?? anyTc.arguments ?? {});
  return {
    id:
      typeof anyTc.id === "string" && anyTc.id.trim()
        ? anyTc.id.trim()
        : newToolCallId(),
    type: "function",
    function: { name, arguments: args || "{}" },
  } as OpenAIToolCall;
}

/**
 * Give every `tool` message an assistant partner that carries `tool_calls`.
 * Tool rows with no assistant turn at all become user notes, so the template
 * never sees an unanchored `role: "tool"`.
 */
export function repairOrphanMinimaxToolTurns<T extends MinimaxChatMessage>(
  messages: T[],
): T[] {
  const out: T[] = [];
  for (const m of messages) {
    if (m.role !== "tool") {
      out.push(m);
      continue;
    }
    let ai = out.length - 1;
    while (ai >= 0 && out[ai]!.role === "tool") ai--;
    const prev = ai >= 0 ? out[ai] : undefined;
    if (prev?.role === "assistant") {
      if (prev.tool_calls?.length) {
        out.push(m);
        continue;
      }
      const id =
        (typeof m.tool_call_id === "string" && m.tool_call_id.trim()) ||
        newToolCallId();
      const name = (typeof m.name === "string" && m.name.trim()) || "tool";
      out[ai] = {
        ...prev,
        tool_calls: [
          normalizeToolCallForMinimaxTemplate({
            id,
            type: "function",
            function: { name, arguments: "{}" },
          }),
        ],
      };
      out.push({ ...m, tool_call_id: id, name });
      continue;
    }
    const label = m.name ? `tool result (${m.name})` : "tool result";
    out.push({
      role: "user",
      content: `[${label}]\n${m.content ?? ""}`,
    } as T);
  }
  return out;
}

export function reshapeMessagesForMinimaxChatTemplate<
  T extends MinimaxChatMessage,
>(messages: T[]): T[] {
  return repairOrphanMinimaxToolTurns(messages).map((m) => {
    if (m.role !== "assistant" || !m.tool_calls?.length) return m;
    return {
      ...m,
      tool_calls: m.tool_calls.map(normalizeToolCallForMinimaxTemplate),
    };
  });
}
