/**
 * The job an agent runs and the events it reports, independent of how they travel (the cloud
 * WebSocket or the local in-process broker). Field lists follow the agent's job handler and its
 * outbound frames; both transports carry exactly these shapes.
 */
import type { OpenAIToolCall, OpenAIToolCallDelta } from "./tool-calling/types";

/** One chat message as the agent receives it: already flattened and canonical. */
export type ChatTurn = {
  role: string;
  content: string;
  tool_calls?: OpenAIToolCall[];
  tool_call_id?: string;
  name?: string;
  /** Prior thinking, forwarded to the engine for tool follow-up turns. */
  reasoning_content?: string;
  /** Images and files with this message (shared/media-content.ts); sent only to a model that reads them. */
  content_parts?: unknown[];
};

export type AgentJob = {
  id: string;
  messages: ChatTurn[];
  tools?: unknown;
  tool_choice?: unknown;
  parallel_tool_calls?: boolean;
  temperature?: number;
  max_tokens?: number;
  reasoning_effort?: string;
  /** Claude Code path: the agent must not retry a plan that has no tool call. */
  skip_tool_avoidance?: boolean;
  stop?: string | string[];
  response_format?: unknown;
  grammar?: string;
  classifier_constraint_kind?: string;
  session_id?: string;
  /**
   * Local mode: where `session_id` came from (a client header, the body, or derived from the first
   * user message when the client sent neither). Connected jobs leave it unset.
   */
  session_source?: "header" | "body" | "derived" | "missing";
  assigned_at?: number;
  /** Audit P2: false = a colleague's request on this owner's shared machine; --debug records metadata only. */
  requester_is_machine_owner?: boolean;
  preferred_slot_id?: number;
  restore_base_prefix?: boolean;
  session_affinity_hit?: boolean;
  cache_generation?: number;
  cache_branch_reset?: boolean;
  cache_branch_reset_reason?: string;
  cache_prompt?: boolean;
  cline_version?: string;
  privacy_stage?: boolean;
  privacy_model_id?: string;
  privacy_task?: "record" | "prompt_b";
};

export type JobDelta = {
  content?: string | null;
  tool_calls?: OpenAIToolCallDelta[];
  reasoning?: string;
};

export type JobProgressStage = "routing" | "queue" | "model_loading" | "prompt_eval" | "generation";

export type JobProgressEvent = {
  type: "job_progress";
  jobId: string;
  stage: JobProgressStage;
  at?: number;
  message?: string;
  prompt_tokens?: number;
  prompt_tokens_processed?: number;
  prompt_tokens_cached?: number;
  percent?: number;
};

/** `delta` is the current form; `token` is the legacy plain-text form (mock inference path). */
export type JobTokenEvent = {
  type: "job_token";
  jobId: string;
  at: number;
  delta?: JobDelta;
  token?: string;
};

export type JobResultEvent = {
  type: "job_result";
  jobId: string;
  content: string;
  tool_calls?: OpenAIToolCall[];
  finish_reason: string;
  stop_sequence: string | null;
  tokensIn?: number;
  tokensOut?: number;
  cachedTokens?: number;
  promptN?: number;
  predictedN?: number;
  promptMs?: number;
  predictedMs?: number;
  ttftMs?: number;
  contextN?: number;
  slotId?: number;
  /** Timing, cache and slot telemetry the agent also reports (coldStart, modelLoadMs, ...). */
  [k: string]: unknown;
};

export type JobFailedEvent = { type: "job_failed"; jobId: string; error: string };

export type JobEvent = JobProgressEvent | JobTokenEvent | JobResultEvent | JobFailedEvent;

export type JobTerminalEvent = JobResultEvent | JobFailedEvent;

const JOB_EVENT_TYPES = new Set(["job_progress", "job_token", "job_result", "job_failed"]);

/** True for a frame that belongs to one job (as opposed to heartbeat, hello and control frames). */
export function isJobEvent(msg: unknown): msg is JobEvent {
  if (!msg || typeof msg !== "object") return false;
  const rec = msg as Record<string, unknown>;
  return (
    typeof rec.type === "string" && JOB_EVENT_TYPES.has(rec.type) && typeof rec.jobId === "string"
  );
}

/** True for the event that ends a job. */
export function isTerminalJobEvent(ev: JobEvent): ev is JobTerminalEvent {
  return ev.type === "job_result" || ev.type === "job_failed";
}
