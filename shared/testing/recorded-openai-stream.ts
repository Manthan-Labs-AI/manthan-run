/**
 * A recorded OpenAI chat.completions SSE sequence (payloads after `data: `), in the shape the
 * agent path produces: reasoning, visible text, one tool call whose arguments arrive split across
 * deltas, a finish chunk, a usage chunk and [DONE]. Shared by the local translator test and the
 * gateway golden test, so both feed the translator the same bytes.
 */

const ID = "chatcmpl-rec0001";
const MODEL = "recorded-model";

function chunk(delta: Record<string, unknown>, finish: string | null = null): string {
  return JSON.stringify({
    id: ID,
    object: "chat.completion.chunk",
    created: 1700000000,
    model: MODEL,
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
}

export const RECORDED_USAGE = {
  prompt_tokens: 1200,
  completion_tokens: 48,
  total_tokens: 1248,
  prompt_tokens_details: { cached_tokens: 1000 },
};

function usageChunk(): string {
  return JSON.stringify({
    id: ID,
    object: "chat.completion.chunk",
    created: 1700000000,
    model: MODEL,
    choices: [],
    usage: RECORDED_USAGE,
  });
}

/** Thinking, text, then a Read call split over three argument deltas. */
export const RECORDED_TOOL_STREAM: string[] = [
  chunk({ role: "assistant", content: "" }),
  chunk({ reasoning_content: "The user wants the file. " }),
  chunk({ reasoning_content: "I will read it." }),
  chunk({ content: "Reading the " }),
  chunk({ content: "config file now." }),
  chunk({
    tool_calls: [
      { index: 0, id: "call_rec_1", type: "function", function: { name: "Read", arguments: "" } },
    ],
  }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: '{"file_' } }] }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: 'path":"/work/proj/' } }] }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: 'config.json"}' } }] }),
  chunk({}, "tool_calls"),
  usageChunk(),
  "[DONE]",
];

/** Text only, ending with a normal stop. */
export const RECORDED_TEXT_STREAM: string[] = [
  chunk({ role: "assistant", content: "" }),
  chunk({ content: "Hello" }),
  chunk({ content: ", world." }),
  chunk({}, "stop"),
  usageChunk(),
  "[DONE]",
];

/** A call to a tool the request never offered (the gateway policy has an opinion; the no-op does not). */
export const RECORDED_UNKNOWN_TOOL_STREAM: string[] = [
  chunk({ role: "assistant", content: "" }),
  chunk({ content: "Searching." }),
  chunk({
    tool_calls: [
      { index: 0, id: "call_rec_2", type: "function", function: { name: "Grep", arguments: "" } },
    ],
  }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: '{"pattern":"TODO"}' } }] }),
  chunk({}, "tool_calls"),
  usageChunk(),
  "[DONE]",
];

/** A Write whose JSON arguments stop mid-body (the gateway policy reports it; the no-op forwards it). */
export const RECORDED_TRUNCATED_WRITE_STREAM: string[] = [
  chunk({ role: "assistant", content: "" }),
  chunk({ content: "Writing the file." }),
  chunk({
    tool_calls: [
      { index: 0, id: "call_rec_3", type: "function", function: { name: "Write", arguments: "" } },
    ],
  }),
  chunk({ tool_calls: [{ index: 0, function: { arguments: '{"file_path":"/work/proj/a.txt","content":"line one' } }] }),
  chunk({}, "tool_calls"),
  usageChunk(),
  "[DONE]",
];

export const RECORDED_ALLOWED_TOOLS = ["read", "bash", "write"];
export const RECORDED_MODEL = MODEL;

/** The non-stream completion matching RECORDED_TOOL_STREAM. */
export const RECORDED_COMPLETION: Record<string, unknown> = {
  id: ID,
  object: "chat.completion",
  created: 1700000000,
  model: MODEL,
  choices: [
    {
      index: 0,
      finish_reason: "tool_calls",
      message: {
        role: "assistant",
        content: "Reading the config file now.",
        reasoning_content: "The user wants the file. I will read it.",
        tool_calls: [
          {
            id: "call_rec_1",
            type: "function",
            function: { name: "Read", arguments: '{"file_path":"/work/proj/config.json"}' },
          },
        ],
      },
    },
  ],
  usage: RECORDED_USAGE,
};

/** An Anthropic request with system, tools, tool_choice and a tool_result turn. */
export const RECORDED_ANTHROPIC_REQUEST = {
  model: "claude-sonnet-4-5",
  max_tokens: 4096,
  stream: true,
  system: [{ type: "text", text: "You are a coding assistant." }],
  tools: [
    {
      name: "Read",
      description: "Read a file",
      input_schema: {
        type: "object",
        properties: { file_path: { type: "string" } },
        required: ["file_path"],
      },
    },
    {
      name: "Bash",
      description: "Run a command",
      input_schema: {
        type: "object",
        properties: { command: { type: "string" } },
        required: ["command"],
      },
    },
  ],
  tool_choice: { type: "auto" },
  messages: [
    { role: "user", content: "Show me the config." },
    {
      role: "assistant",
      content: [
        { type: "text", text: "Reading it." },
        { type: "tool_use", id: "toolu_rec_1", name: "Read", input: { file_path: "/work/proj/config.json" } },
      ],
    },
    {
      role: "user",
      content: [
        { type: "tool_result", tool_use_id: "toolu_rec_1", content: '{"port":11500}' },
        { type: "text", text: "Now explain it." },
      ],
    },
  ],
};

/** The minimal translator surface the recorded runs need (both the shared class and the gateway shim fit). */
export interface RecordedTranslator {
  processDataLine(jsonStr: string): string[];
  finish(): string[];
}

/** Feed recorded payload lines, then close the message the way a route does after [DONE]. */
export function runRecordedStream(translator: RecordedTranslator, lines: string[]): string[] {
  const frames: string[] = [];
  for (const line of lines) frames.push(...translator.processDataLine(line));
  frames.push(...translator.finish());
  return frames;
}
