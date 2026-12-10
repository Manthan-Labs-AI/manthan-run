/**
 * Standards-based OpenAI tool-calling types for Manthan.
 * Client-agnostic: adapters are model-family specific, not client-specific.
 */

export type OpenAIToolCall = {
  id: string;
  type: "function";
  function: {
    name: string;
    arguments: string;
  };
};

export type OpenAIToolCallDelta = {
  index: number;
  id?: string;
  type?: "function";
  function?: {
    name?: string;
    arguments?: string;
  };
};

export type OpenAIToolDefinition = {
  type: "function";
  function: {
    name: string;
    description?: string;
    parameters?: Record<string, unknown>;
  };
};

export type AllowedTool = {
  name: string;
  description?: string;
  /** JSON Schema object for arguments (may be empty). */
  parameters: Record<string, unknown>;
};

export type ModelAdapterId =
  | "devstral"
  | "qwen"
  | "hermes"
  | "llama"
  | "cohere"
  | "gemma4"
  | "laguna"
  | "generic";

export type ToolStreamEmit = {
  content?: string;
  tool_calls?: OpenAIToolCallDelta[];
  /** Model thinking (e.g. North <|START_THINKING|>) - display-only, never assistant content. */
  reasoning?: string;
};

export type SchemaValidationResult =
  | { ok: true; repaired: boolean }
  | {
      ok: false;
      repaired: boolean;
      error: string;
      code: "unknown_tool" | "invalid_json" | "schema_mismatch";
    };

export type ParsedToolAttempt = {
  name: string;
  /** Raw arguments (object or JSON string). */
  arguments: unknown;
  /** Optional id from model / prior turn. */
  id?: string;
  source: string;
};

export type ToolParseSuccess = {
  ok: true;
  content: string;
  tool_calls: OpenAIToolCall[];
  finish_reason: "tool_calls" | "stop";
  observability: ToolCallObservability;
};

export type ToolParseFailure = {
  ok: false;
  code: "model_tool_parse_error";
  message: string;
  content: string;
  observability: ToolCallObservability;
};

export type ToolParseResult = ToolParseSuccess | ToolParseFailure;

export type ToolCallObservability = {
  client_name: string | null;
  model_adapter: ModelAdapterId;
  model_id: string | null;
  tools_received: string[];
  raw_model_output: string | null;
  parsed_tool_name: string[];
  parsed_arguments: Array<string | null>;
  schema_validation_result: Array<{
    name: string;
    result: SchemaValidationResult;
  }>;
  finish_reason: string | null;
  parallel_tool_calls: boolean;
};

export type ToolCallingContext = {
  modelId?: string | null;
  tools: AllowedTool[];
  toolChoice?: unknown;
  parallelToolCalls?: boolean;
  clientName?: string | null;
  /** Truncate raw output in logs (default 4k). */
  rawOutputLimit?: number;
};

export type ModelToolAdapter = {
  id: ModelAdapterId;
  /** Extract complete tool attempts from final assistant text. */
  extractFromText(
    text: string,
    ctx: ToolCallingContext,
  ): { content: string; attempts: ParsedToolAttempt[] };
  /** Optional streaming parser for native markup. */
  createStreamParser?(ctx: ToolCallingContext): {
    feed(chunk: string): ToolStreamEmit[];
    finish(): {
      content: string;
      attempts: ParsedToolAttempt[];
      emits: ToolStreamEmit[];
    };
  };
};
