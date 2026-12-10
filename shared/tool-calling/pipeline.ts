/**
 * Standards pipeline:
 *   raw model output → model adapter → validate against request tools → OpenAI tool_calls
 */

import type {
  OpenAIToolCall,
  OpenAIToolCallDelta,
  ParsedToolAttempt,
  ToolCallObservability,
  ToolCallingContext,
  ToolParseResult,
  ToolStreamEmit,
} from "./types";
import {
  argsToString,
  canonicalToolName,
  findAllowedTool,
  newToolCallId,
  parseRequestTools,
  toolNamesOf,
  validateToolArguments,
} from "./schema";
import { selectModelToolAdapter } from "./select";
import { createMarkupSentinelStreamParser } from "./adapters/markup-stream";
import {
  stripAssistantMessageWrappers,
  stripNorthReasoningMarkers,
} from "./utils";
import {
  DOCUMENT_ELEMENT,
  extractAllForTools,
  sanitizeQwenParameterBleed,
} from "./adapters/common";
import {
  accumulateToolCallDeltas,
  toolCallsToDeltas,
} from "./deltas";

function argumentsAreEmpty(raw: unknown): boolean {
  if (raw == null) return true;
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed || trimmed === "{}") return true;
    try {
      const parsed = JSON.parse(trimmed) as unknown;
      return (
        !parsed ||
        typeof parsed !== "object" ||
        Array.isArray(parsed) ||
        Object.keys(parsed as Record<string, unknown>).length === 0
      );
    } catch {
      return false;
    }
  }
  if (typeof raw === "object" && !Array.isArray(raw)) {
    return Object.keys(raw as Record<string, unknown>).length === 0;
  }
  return false;
}

function dropEmptyToolEmits(emits: ToolStreamEmit[]): ToolStreamEmit[] {
  const out: ToolStreamEmit[] = [];
  for (const emit of emits) {
    if (!emit.tool_calls?.length) {
      out.push(emit);
      continue;
    }
    // A delta naming the call opens it: the stream parser sends the name with
    // arguments "" and the fragments after. Dropping it leaves clients
    // fragments for a call that never started.
    const kept = emit.tool_calls.filter(
      (call) => !!call.function?.name || !argumentsAreEmpty(call.function?.arguments),
    );
    if (kept.length === 0) {
      if (emit.content || emit.reasoning) {
        out.push({ content: emit.content, reasoning: emit.reasoning });
      }
      continue;
    }
    out.push({ ...emit, tool_calls: kept });
  }
  return out;
}

function cleanAssistantContent(text: string): string {
  return stripNorthReasoningMarkers(stripAssistantMessageWrappers(text || ""));
}

/**
 * A bare XML-looking tag used to count as a tool attempt. A prose answer
 * holding `<br>` in a table, or an HTML page inside a code fence, was then
 * logged as model_tool_parse_error (Cascade 2, 2026-10-21). Only a tag that
 * is not a document element counts.
 */
function hasNonDocumentTag(text: string): boolean {
  const re = /<\/?([a-zA-Z_][\w.-]*)>/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text))) {
    if (!DOCUMENT_ELEMENT.test(m[1]!)) return true;
  }
  return false;
}

function looksLikeToolAttempt(text: string): boolean {
  if (!text) return false;
  return (
    /<\|tool_call>|call:[A-Za-z0-9_.-]+\{/i.test(text) ||
    /<tool_call\b|<function[_-]call\b|<function\s*=|\[TOOL_CALLS\]/i.test(text) ||
    hasNonDocumentTag(text) ||
    /\{\s*"name"\s*:/.test(text)
  );
}

function jsonObjectArgs(raw: string): boolean {
  try {
    const parsed = JSON.parse(raw) as unknown;
    return !!parsed && typeof parsed === "object" && !Array.isArray(parsed);
  } catch {
    return false;
  }
}

function truncateRaw(raw: string, limit: number): string {
  if (raw.length <= limit) return raw;
  return `${raw.slice(0, limit)}…`;
}

function emptyObs(ctx: ToolCallingContext, adapterId: string): ToolCallObservability {
  return {
    client_name: ctx.clientName ?? null,
    model_adapter: adapterId as ToolCallObservability["model_adapter"],
    model_id: ctx.modelId ?? null,
    tools_received: toolNamesOf(ctx.tools),
    raw_model_output: null,
    parsed_tool_name: [],
    parsed_arguments: [],
    schema_validation_result: [],
    finish_reason: null,
    parallel_tool_calls: ctx.parallelToolCalls !== false,
  };
}

/**
 * Convert adapter attempts into validated OpenAI tool_calls.
 * Unknown names are forwarded so the client can reject them. A known tool
 * whose arguments fail the schema is forwarded the same way: dropping it
 * leaves an empty stop, and the model never sees why (Cascade 2 called Write
 * on a directory with no content, 2026-10-21). Invalid JSON is still dropped.
 */
export function materializeToolCalls(
  attempts: ParsedToolAttempt[],
  ctx: ToolCallingContext,
  obs: ToolCallObservability,
): { tool_calls: OpenAIToolCall[]; fatal?: string } {
  const out: OpenAIToolCall[] = [];
  const parallel = ctx.parallelToolCalls !== false;
  const strict = ctx.tools.length > 0;

  for (const attempt of attempts) {
    let exact = attempt.name;
    const cleanedArgs = sanitizeQwenParameterBleed(attempt.arguments);
    if (strict) {
      const canon = canonicalToolName(ctx.tools, attempt.name);
      if (!canon) {
        obs.schema_validation_result.push({
          name: attempt.name,
          result: {
            ok: false,
            repaired: false,
            error: `tool "${attempt.name}" was not offered in this request`,
            code: "unknown_tool",
          },
        });
        // The client rejects a name it did not offer and returns that error
        // to the model. Dropping the call leaves an empty stop, which Claude
        // Code reports as "no visible output" and the model never learns the
        // name was wrong (Cascade 2 called manthan_search, 2026-10-21).
        const name = attempt.name.trim();
        if (!name) continue;
        const argumentsJson = argsToString(cleanedArgs);
        out.push({
          id:
            typeof attempt.id === "string" && attempt.id
              ? attempt.id
              : newToolCallId(),
          type: "function",
          function: { name, arguments: argumentsJson },
        });
        obs.parsed_tool_name.push(name);
        obs.parsed_arguments.push(argumentsJson);
        continue;
      }
      exact = canon;
      const tool = findAllowedTool(ctx.tools, exact)!;
      const { result, argumentsJson } = validateToolArguments(
        tool,
        cleanedArgs,
      );
      obs.schema_validation_result.push({ name: exact, result });
      if (!result.ok) {
        // The client runs the call and returns the schema error. An empty
        // stop hides that, and Claude Code reports "no visible output".
        if (result.code === "schema_mismatch" && jsonObjectArgs(argumentsJson)) {
          out.push({
            id:
              typeof attempt.id === "string" && attempt.id
                ? attempt.id
                : newToolCallId(),
            type: "function",
            function: { name: exact, arguments: argumentsJson },
          });
          obs.parsed_tool_name.push(exact);
          obs.parsed_arguments.push(argumentsJson);
        }
      } else {
        out.push({
          id:
            typeof attempt.id === "string" && attempt.id
              ? attempt.id
              : newToolCallId(),
          type: "function",
          function: {
            name: exact,
            arguments: argumentsJson,
          },
        });
        obs.parsed_tool_name.push(exact);
        obs.parsed_arguments.push(argumentsJson);
      }
    } else {
      // No request schema (agent already validated / legacy): pass through.
      const argumentsJson = argsToString(cleanedArgs);
      obs.schema_validation_result.push({
        name: exact,
        result: { ok: true, repaired: false },
      });
      out.push({
        id:
          typeof attempt.id === "string" && attempt.id
            ? attempt.id
            : newToolCallId(),
        type: "function",
        function: { name: exact, arguments: argumentsJson },
      });
      obs.parsed_tool_name.push(exact);
      obs.parsed_arguments.push(argumentsJson);
    }

    if (!parallel && out.length >= 1) break;
  }

  return { tool_calls: out };
}

/** Finalize assistant text + optional native tool_calls into OpenAI shape. */
export function finalizeModelToolOutput(opts: {
  rawContent: string;
  nativeToolCalls?: OpenAIToolCall[] | null;
  ctx: ToolCallingContext;
}): ToolParseResult {
  const adapter = selectModelToolAdapter(opts.ctx.modelId);
  const limit = opts.ctx.rawOutputLimit ?? 4000;
  const obs = emptyObs(opts.ctx, adapter.id);
  obs.raw_model_output = truncateRaw(opts.rawContent || "", limit);

  // Prefer structured native tool_calls from llama when present.
  if (opts.nativeToolCalls && opts.nativeToolCalls.length > 0) {
    const attempts: ParsedToolAttempt[] = opts.nativeToolCalls.map((tc) => ({
      name: tc.function.name,
      arguments: tc.function.arguments,
      id: tc.id,
      source: "native_delta",
    }));
    const { tool_calls } = materializeToolCalls(attempts, opts.ctx, obs);
    const cleaned = adapter.extractFromText(opts.rawContent || "", opts.ctx);
    const content = cleanAssistantContent(cleaned.content || "");
    if (tool_calls.length > 0) {
      obs.finish_reason = "tool_calls";
      return {
        ok: true,
        content: content.trim() ? content : "",
        tool_calls,
        finish_reason: "tool_calls",
        observability: obs,
      };
    }
  }

  // No request tools: still strip markup into tool_calls for OpenAI clients
  // (legacy / agent-prevalidated paths).
  if (!opts.ctx.tools.length) {
    const extracted = adapter.extractFromText(opts.rawContent || "", opts.ctx);
    const { tool_calls } = materializeToolCalls(extracted.attempts, opts.ctx, obs);
    const content = cleanAssistantContent(extracted.content || "");
    if (tool_calls.length > 0) {
      obs.finish_reason = "tool_calls";
      return {
        ok: true,
        content: content.trim() ? content : "",
        tool_calls,
        finish_reason: "tool_calls",
        observability: obs,
      };
    }
    obs.finish_reason = "stop";
    return {
      ok: true,
      content: content,
      tool_calls: [],
      finish_reason: "stop",
      observability: obs,
    };
  }

  const extracted = adapter.extractFromText(opts.rawContent || "", opts.ctx);
  const { tool_calls } = materializeToolCalls(extracted.attempts, opts.ctx, obs);
  const content = cleanAssistantContent(extracted.content || "");

  if (tool_calls.length > 0) {
    obs.finish_reason = "tool_calls";
    return {
      ok: true,
      // Reasoning markers already stripped; keep real preamble if any.
      content: content.trim() ? content : "",
      tool_calls,
      finish_reason: "tool_calls",
      observability: obs,
    };
  }

  if (extracted.attempts.length > 0 && opts.ctx.tools.length > 0) {
    const shared = extractAllForTools(opts.rawContent || "", opts.ctx.tools);
    const sharedCalls = materializeToolCalls(shared.attempts, opts.ctx, obs);
    if (sharedCalls.tool_calls.length > 0) {
      const sharedContent = cleanAssistantContent(shared.content || "");
      obs.finish_reason = "tool_calls";
      return {
        ok: true,
        content: sharedContent.trim() ? sharedContent : "",
        tool_calls: sharedCalls.tool_calls,
        finish_reason: "tool_calls",
        observability: obs,
      };
    }
  }

  if (looksLikeToolAttempt(opts.rawContent || "") && opts.ctx.tools.length > 0) {
    const detail =
      obs.schema_validation_result
        .filter((r) => !r.result.ok)
        .map((r) => ("error" in r.result ? r.result.error : r.name))
        .join("; ") || "could not parse model tool request";
    obs.finish_reason = "model_tool_parse_error";
    return {
      ok: false,
      code: "model_tool_parse_error",
      message: detail,
      content,
      observability: obs,
    };
  }

  obs.finish_reason = "stop";
  return {
    ok: true,
    content,
    tool_calls: [],
    finish_reason: "stop",
    observability: obs,
  };
}

export function createToolStreamAdapter(ctx: ToolCallingContext) {
  const adapter = selectModelToolAdapter(ctx.modelId);
  const xmlParser = adapter.createStreamParser?.(ctx) ?? null;
  // Once the upstream reports a native tool call the adapter parser is no longer
  // authoritative, but the model can still emit markup for a *later* call in the
  // same turn (vLLM/SGLang parse the first one and miss the rest). Streaming
  // those tokens raw renders `<tool_call>...` as assistant text. This guard is
  // built with no tools so it never holds prose and never parses a call: it only
  // withholds text from a marker onward, leaving narration untouched.
  const nativeGuard = createMarkupSentinelStreamParser({ ...ctx, tools: [] });
  let accumulated: OpenAIToolCall[] = [];
  let sawNative = false;
  let contentBuf = "";

  return {
    adapterId: adapter.id,
    onNativeToolCallDeltas(deltas: OpenAIToolCallDelta[]) {
      sawNative = true;
      accumulated = accumulateToolCallDeltas(accumulated, deltas);
    },
    onContentToken(token: string): ToolStreamEmit[] {
      contentBuf += token;
      if (sawNative || !xmlParser) {
        return nativeGuard.feed(token);
      }
      return dropEmptyToolEmits(xmlParser.feed(token));
    },
    finish(): ToolParseResult {
      if (xmlParser && !sawNative) {
        const flushed = xmlParser.finish();
        if (flushed.attempts.length > 0) {
          const obs = emptyObs(ctx, adapter.id);
          obs.raw_model_output = truncateRaw(
            contentBuf,
            ctx.rawOutputLimit ?? 4000,
          );
          const { tool_calls } = materializeToolCalls(
            flushed.attempts,
            ctx,
            obs,
          );
          if (tool_calls.length > 0) {
            obs.finish_reason = "tool_calls";
            return {
              ok: true,
              content: cleanAssistantContent(flushed.content),
              tool_calls,
              finish_reason: "tool_calls",
              observability: obs,
            };
          }
        }
        // Keep raw buffer for finalize so live-emitted prose is not dropped
        // when finish() only returns leftover hold (markers / empty).
        if (flushed.content && !contentBuf.includes(flushed.content)) {
          contentBuf += flushed.content;
        }
      }

      const native =
        sawNative && accumulated.length > 0
          ? accumulated.filter((t) => t.function.name)
          : null;

      return finalizeModelToolOutput({
        rawContent: contentBuf,
        nativeToolCalls: native,
        ctx,
      });
    },
  };
}

export function buildToolCallingContext(opts: {
  modelId?: string | null;
  tools?: unknown;
  toolChoice?: unknown;
  parallelToolCalls?: unknown;
  clientName?: string | null;
}): ToolCallingContext {
  const parallel =
    opts.parallelToolCalls === false || opts.parallelToolCalls === "false"
      ? false
      : true;
  return {
    modelId: opts.modelId ?? null,
    tools: parseRequestTools(opts.tools),
    toolChoice: opts.toolChoice,
    parallelToolCalls: parallel,
    clientName: opts.clientName ?? null,
  };
}

export { accumulateToolCallDeltas, toolCallsToDeltas, argsToString, newToolCallId };
