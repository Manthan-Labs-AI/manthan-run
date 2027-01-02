/**
 * Nemotron Cascade 2 chat_template.jinja replays a tool call with
 * `tool_call.arguments|items`. OpenAI sends `arguments` as a JSON string, so
 * the replay throws and the next Claude turn never renders. Qwen's template
 * accepts that string. This parses it into an object for Cascade 2 only.
 *
 * The stored history stays a string. Only the body sent to llama.cpp or MLX
 * is rewritten.
 */

import { isExactNumber, parseJsonExact } from "./exact-json-numbers";

const NEMOTRON_CASCADE_IDS = new Set([
  "nemotron-cascade-2",
  "nemotron-cascade-2-30b-a3b",
  "cascade-2",
]);

export function isNemotronCascadeTemplateModel(modelId: string): boolean {
  return NEMOTRON_CASCADE_IDS.has(modelId.trim().toLowerCase());
}

function argumentsObject(raw: unknown): Record<string, unknown> | null {
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    return raw as Record<string, unknown>;
  }
  if (typeof raw !== "string") return null;
  try {
    const parsed = parseJsonExact(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed) && !isExactNumber(parsed)) {
      return parsed as Record<string, unknown>;
    }
  } catch {
    return null;
  }
  return null;
}

function objectArguments(tc: Record<string, unknown>): Record<string, unknown> {
  const fn =
    tc.function && typeof tc.function === "object"
      ? (tc.function as Record<string, unknown>)
      : null;
  const raw = fn ? fn.arguments : tc.arguments;
  const parsed = argumentsObject(raw);
  if (!parsed || parsed === raw) return tc;
  if (fn) {
    return { ...tc, function: { ...fn, arguments: parsed } };
  }
  return { ...tc, arguments: parsed };
}

/**
 * NVIDIA's nemotron_v3 boundary. A `<tool_call>` or `<function=` inside the
 * thought is the reply, not more thinking. The call text is what the model
 * wrote. Nothing is invented when the thought has no call.
 */
export function nemotronCallInsideThink(reasoning: string): {
  reasoning: string;
  call: string;
} | null {
  const toolAt = reasoning.indexOf("<tool_call>");
  const fnAt = reasoning.search(/<function=/);
  const at =
    toolAt < 0 ? fnAt : fnAt < 0 ? toolAt : Math.min(toolAt, fnAt);
  if (at < 0) return null;
  return {
    reasoning: reasoning.slice(0, at).trim(),
    call: reasoning.slice(at),
  };
}

/** A message after the reshape: tool call arguments may now be objects, not the JSON strings `T` declared. */
export type NemotronReshapedMessage<T> = Omit<T, "tool_calls"> & {
  tool_calls?: Array<Record<string, unknown>>;
};

export function reshapeMessagesForNemotronCascadeTemplate<
  T extends { tool_calls?: Array<Record<string, unknown>> },
>(messages: T[]): Array<NemotronReshapedMessage<T>> {
  return messages.map((message) => {
    if (!message.tool_calls?.length) return message;
    let changed = false;
    const tool_calls = message.tool_calls.map((tc) => {
      const next = objectArguments(tc);
      if (next !== tc) changed = true;
      return next;
    });
    return changed ? { ...message, tool_calls } : message;
  });
}
