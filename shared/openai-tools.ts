/**
 * OpenAI-compatible tool_calls helpers.
 * Implementation lives in shared/tool-calling (model adapters + schema validation).
 * This module re-exports the stable surface used by API/agent.
 */

export type {
  OpenAIToolCall,
  OpenAIToolCallDelta,
  ToolStreamEmit,
} from "./tool-calling/types";

export {
  stripAssistantMessageWrappers,
  normalizeToolCalls,
  toolCallsToDeltas,
  accumulateToolCallDeltas,
  reconcileToolCallDeltas,
  shouldBufferToolCallStream,
  newToolCallId,
  argsToString,
} from "./tool-calling";

import type { OpenAIToolCall } from "./tool-calling/types";
import {
  buildToolCallingContext,
  finalizeModelToolOutput,
  parseRequestTools,
  selectModelToolAdapter,
  argsToString,
  newToolCallId,
} from "./tool-calling";
import { createIncrementalToolCallParser as createDevstralStreamParser } from "./tool-calling/legacy-incremental";

/**
 * Pull structured tool_calls out of model text.
 * Prefer passing `tools` (full request schemas) or at least `toolNames`.
 */
export function extractToolCallsFromText(
  text: string,
  opts?: {
    toolNames?: string[];
    tools?: unknown;
    modelId?: string | null;
  },
): {
  content: string;
  tool_calls: OpenAIToolCall[];
} {
  const fromRequest = parseRequestTools(opts?.tools);
  const tools =
    fromRequest.length > 0
      ? fromRequest
      : (opts?.toolNames || []).map((name) => ({
          name,
          parameters: { type: "object", properties: {} },
        }));

  if (tools.length > 0) {
    const result = finalizeModelToolOutput({
      rawContent: text,
      ctx: buildToolCallingContext({
        modelId: opts?.modelId,
        tools: tools.map((t) => ({
          type: "function",
          function: { name: t.name, parameters: t.parameters },
        })),
      }),
    });
    if (!result.ok) return { content: result.content, tool_calls: [] };
    return { content: result.content, tool_calls: result.tool_calls };
  }

  // No allowlist (tests / cleanup): extract markup without schema gate.
  const adapter = selectModelToolAdapter(opts?.modelId);
  const extracted = adapter.extractFromText(text, {
    tools: [],
    modelId: opts?.modelId ?? null,
  });
  return {
    content: extracted.content,
    tool_calls: extracted.attempts.map((a) => ({
      id: a.id || newToolCallId(),
      type: "function" as const,
      function: {
        name: a.name,
        arguments: argsToString(a.arguments),
      },
    })),
  };
}

/** @deprecated Prefer createToolStreamAdapter from tool-calling. */
export function createIncrementalToolCallParser(opts?: {
  toolNames?: string[];
}) {
  return createDevstralStreamParser(opts);
}
