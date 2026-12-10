/**
 * Reply room left when an engine refuses a request for its output budget.
 *
 * The agent sends the client's messages as they are and lets the engine decide
 * whether they fit (no estimate-based trimming). vLLM and SGLang refuse a request
 * whose prompt fits the window but whose prompt plus max_tokens does not, and
 * they say so with the real prompt token count:
 *
 *   vLLM:   "'max_tokens' or 'max_completion_tokens' is too large: 8192. This model's
 *            maximum context length is 32768 tokens and your request has 30000 input
 *            tokens (8192 > 32768 - 30000)."
 *   vLLM:   "This model's maximum context length is 32768 tokens. However, you requested
 *            36000 tokens (32000 in the messages, 4000 in the completion)."
 *   SGLang: "Requested token count exceeds the model's maximum context length of 32768
 *            tokens. You requested a total of 36000 tokens: 32000 tokens from the input
 *            messages and 4000 tokens for the completion."
 *
 * That is not an input overflow: nothing the client sent has to go. The request is
 * resent once with max_tokens set to the room the engine reported. A prompt at or past
 * the window (llama.cpp exceed_context_size, vLLM "your request has N input tokens"
 * with N >= the window) returns null, and the engine's overflow stands so the API can
 * answer 400 context_length_exceeded.
 */

/** Below this a reply cannot carry a tool call or a sentence; the overflow stands. */
export const MIN_OUTPUT_ROOM_TOKENS = 256;

function firstInt(text: string, patterns: RegExp[]): number | null {
  for (const re of patterns) {
    const m = text.match(re);
    if (m?.[1]) {
      const n = Number(m[1]);
      if (Number.isFinite(n) && n > 0) return Math.floor(n);
    }
  }
  return null;
}

export function outputRoomAfterOverflow(errText: string): number | null {
  const text = errText || "";
  const ctx = firstInt(text, [
    /maximum context length (?:is|of) (\d+)/i,
    /maximum model length of (\d+)/i,
    /\bn_ctx["\s:=]+(\d+)/i,
  ]);
  const prompt = firstInt(text, [
    /(\d+) in the messages/i,
    /(\d+) tokens from the input messages/i,
    /your request has (\d+) input tokens/i,
    /\bn_prompt_tokens["\s:=]+(\d+)/i,
  ]);
  if (ctx == null || prompt == null) return null;
  if (prompt >= ctx) return null;
  const room = ctx - prompt;
  if (room < MIN_OUTPUT_ROOM_TOKENS) return null;
  const completion = firstInt(text, [
    /(\d+) in the completion/i,
    /(\d+) tokens for the completion/i,
    /is too large: (\d+)/i,
  ]);
  // The engine must have refused the output budget, not something else.
  if (completion == null || room >= completion) return null;
  return room;
}
