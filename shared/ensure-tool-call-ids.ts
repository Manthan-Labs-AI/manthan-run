/**
 * Cohere2MoE / North Mini Code Jinja does `tool_call_id not in tool_ids_seen`
 * and crashes when tool_call_id is undefined. Pair missing ids to the prior
 * assistant tool_calls, or synthesize a stable placeholder.
 */
import { newToolCallId, type OpenAIToolCall } from "./openai-tools";

export type ToolIdChatMessage = {
  role: string;
  content?: string | null;
  name?: string;
  tool_call_id?: string;
  tool_calls?: OpenAIToolCall[];
};

export function ensureToolCallIds<T extends ToolIdChatMessage>(
  messages: T[],
): T[] {
  const pending: string[] = [];
  let synth = 0;

  return messages.map((m) => {
    if (m.role === "assistant" && Array.isArray(m.tool_calls) && m.tool_calls.length) {
      const tool_calls = m.tool_calls.map((tc) => {
        const id =
          typeof tc.id === "string" && tc.id.trim()
            ? tc.id.trim()
            : newToolCallId();
        pending.push(id);
        return { ...tc, id };
      });
      return { ...m, tool_calls };
    }

    if (m.role === "tool") {
      let id =
        typeof m.tool_call_id === "string" ? m.tool_call_id.trim() : "";
      if (!id) {
        id = pending.shift() || `missing_tool_${++synth}`;
      } else {
        const idx = pending.indexOf(id);
        if (idx >= 0) pending.splice(idx, 1);
      }
      return { ...m, tool_call_id: id };
    }

    return m;
  });
}
