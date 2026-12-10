/**
 * Back-compat incremental Devstral XML stream parser.
 * New code should use createToolStreamAdapter from tool-calling.
 */

import type { OpenAIToolCall, OpenAIToolCallDelta, ToolStreamEmit } from "./types";
import { buildToolCallingContext } from "./pipeline";
import { getModelToolAdapter } from "./select";
import { argsToString, newToolCallId } from "./schema";
import { toolCallsToDeltas } from "./deltas";

export function createIncrementalToolCallParser(opts?: {
  toolNames?: string[];
}) {
  const tools = (opts?.toolNames || []).map((name) => ({
    type: "function" as const,
    function: {
      name,
      parameters: { type: "object", properties: {} },
    },
  }));
  const ctx = buildToolCallingContext({
    modelId: "devstral-small-2507",
    tools: tools.length ? tools : undefined,
  });
  // Always use Devstral stream parser for this legacy API. By adapter id: the
  // bare "devstral" is not a recipe, so selecting by model id gives generic.
  const adapter = getModelToolAdapter("devstral");
  const parser = adapter.createStreamParser?.(ctx);
  if (!parser) {
    return {
      feed: (_chunk: string): ToolStreamEmit[] => [],
      finish: () => ({
        content: "",
        tool_calls: [] as OpenAIToolCall[],
        emits: [] as ToolStreamEmit[],
      }),
      getToolCalls: () => [] as OpenAIToolCall[],
      hasEmittedTools: () => false,
    };
  }

  let completed: OpenAIToolCall[] = [];
  let emitted = false;

  return {
    feed(chunk: string): ToolStreamEmit[] {
      const emits = parser.feed(chunk);
      for (const em of emits) {
        if (em.tool_calls?.length) emitted = true;
      }
      return emits;
    },
    finish(): {
      content: string;
      tool_calls: OpenAIToolCall[];
      emits: ToolStreamEmit[];
    } {
      const fin = parser.finish();
      completed = fin.attempts.map((a) => ({
        id: a.id || newToolCallId(),
        type: "function" as const,
        function: {
          name: a.name,
          arguments: argsToString(a.arguments),
        },
      }));
      const emits = [...fin.emits];
      if (completed.length && !emits.some((e) => e.tool_calls?.length)) {
        emits.push({ tool_calls: toolCallsToDeltas(completed) });
      }
      return {
        content: fin.content,
        tool_calls: completed,
        emits,
      };
    },
    getToolCalls: () => completed.filter((t) => t.function.name),
    hasEmittedTools: () => emitted || completed.length > 0,
  };
}

export type { OpenAIToolCallDelta };
