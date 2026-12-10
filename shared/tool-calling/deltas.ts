import type { OpenAIToolCall, OpenAIToolCallDelta } from "./types";
import { newToolCallId } from "./schema";

export function toolCallsToDeltas(
  tool_calls: OpenAIToolCall[],
): OpenAIToolCallDelta[] {
  return tool_calls.map((tc, index) => ({
    index,
    id: tc.id,
    type: "function" as const,
    function: {
      name: tc.function.name,
      arguments: tc.function.arguments,
    },
  }));
}

/** Merge streamed tool_call deltas into a complete tool_calls array. */
export function accumulateToolCallDeltas(
  prev: OpenAIToolCall[],
  deltas: OpenAIToolCallDelta[],
): OpenAIToolCall[] {
  const out = prev.map((t) => ({
    ...t,
    function: { ...t.function },
  }));
  for (const d of deltas) {
    const i = d.index ?? 0;
    while (out.length <= i) {
      out.push({
        id: newToolCallId(),
        type: "function",
        function: { name: "", arguments: "" },
      });
    }
    const cur = out[i]!;
    if (d.id) cur.id = d.id;
    if (d.function?.name) {
      cur.function.name = (cur.function.name || "") + d.function.name;
    }
    if (d.function?.arguments) {
      cur.function.arguments =
        (cur.function.arguments || "") + d.function.arguments;
    }
  }
  return out;
}

/**
 * OpenCode parses tool JSON as soon as fragments arrive; a truncated `edit`
 * payload becomes tool name `invalid`. Hold tool_call SSE until the job has
 * complete arguments, then emit once via API `emitCompleteToolCalls` on
 * succeed (flushDelta only accumulates while buffering).
 *
 * Default: buffer for OpenCode clients only.
 * Continue, Kilo VS Code, and Cline accumulate streamed tool deltas - do NOT
 * buffer them. Kilo CLI (OpenCode fork) still uses `ses_*` and keeps buffering.
 *
 * Override with MANTHAN_BUFFER_TOOL_STREAM = on|all (always) or off|0 (never for
 * Cline/Continue; OpenCode/ses_* always buffer regardless).
 */
export function shouldBufferToolCallStream(opts: {
  clientName?: string | null;
  sessionId?: string | null;
  headers?: Record<string, unknown>;
  env?: Record<string, string | undefined>;
}): boolean {
  const env = opts.env ?? process.env;
  const h = opts.headers || {};
  // Continue accumulates OpenAI-style tool deltas (like Cline). Keep live SSE
  // even if a Continue session id somehow looks like OpenCode `ses_*`.
  if (/continue/i.test(opts.clientName || "")) return false;
  const contHdr =
    h["x-continue-session-id"] ??
    h["X-Continue-Session-Id"] ??
    h["x-continue-conversation-id"] ??
    h["X-Continue-Conversation-Id"];
  if (typeof contHdr === "string" && contHdr.trim()) return false;

  // OpenCode / Kilo CLI (ses_*) must buffer complete tool JSON - even when
  // MANTHAN_BUFFER_TOOL_STREAM=off (partial SSE crashes OpenCode's client).
  if (/opencode/i.test(opts.clientName || "")) return true;
  const ocHdr = h["x-opencode-session-id"] ?? h["X-Opencode-Session-Id"];
  if (typeof ocHdr === "string" && ocHdr.trim()) return true;
  if (/^ses_/i.test(opts.sessionId || "")) return true;

  const raw = (env.MANTHAN_BUFFER_TOOL_STREAM || "").trim().toLowerCase();
  if (raw === "0" || raw === "false" || raw === "off" || raw === "no") {
    return false;
  }
  if (raw === "1" || raw === "true" || raw === "on" || raw === "all") {
    return true;
  }

  // Kilo VS Code OpenAI-compatible handler yields tool_call_partial live.
  if (/kilo/i.test(opts.clientName || "")) return false;
  const kiloHdr =
    h["x-kilo-session"] ??
    h["X-Kilo-Session"] ??
    h["x-kilocode-version"] ??
    h["X-Kilocode-Version"];
  if (typeof kiloHdr === "string" && kiloHdr.trim()) return false;

  return false;
}

/**
 * Emit append-only suffix deltas so a client that already accumulated `streamed`
 * matches `finalCalls`. Used when job_result lands before the last job_token
 * was flushed to SSE (OpenCode then parses truncated tool JSON as `invalid`).
 */
export function reconcileToolCallDeltas(
  streamed: OpenAIToolCall[],
  finalCalls: OpenAIToolCall[],
): OpenAIToolCallDelta[] {
  const out: OpenAIToolCallDelta[] = [];
  for (let i = 0; i < finalCalls.length; i++) {
    const want = finalCalls[i]!;
    const have = streamed[i];
    const haveName = have?.function.name || "";
    const wantName = want.function.name || "";
    const haveArgs = have?.function.arguments || "";
    const wantArgs = want.function.arguments || "";

    const fn: { name?: string; arguments?: string } = {};
    let needed = false;
    const delta: OpenAIToolCallDelta = {
      index: i,
      type: "function",
      function: fn,
    };

    if (want.id && (!have?.id || have.id !== want.id) && !haveName && !haveArgs) {
      delta.id = want.id;
      needed = true;
    }

    if (wantName.startsWith(haveName) && wantName.length > haveName.length) {
      fn.name = wantName.slice(haveName.length);
      needed = true;
    } else if (!haveName && wantName) {
      fn.name = wantName;
      needed = true;
    }

    if (wantArgs.startsWith(haveArgs) && wantArgs.length > haveArgs.length) {
      fn.arguments = wantArgs.slice(haveArgs.length);
      needed = true;
    } else if (!haveArgs && wantArgs) {
      fn.arguments = wantArgs;
      needed = true;
    }

    if (needed) out.push(delta);
  }
  return out;
}
