/**
 * The OpenAI-shaped chat message every Manthan layer passes around: the gateway's job row, the
 * agent's job frame and the session-id helpers. One definition, so the shared translators do not
 * reach into a gateway file for a type.
 */
import type { ChatContentPart } from "./media-content";
import type { OpenAIToolCall } from "./tool-calling/types";

export type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls?: OpenAIToolCall[];
  tool_call_id?: string;
  name?: string;
  /** Prior thinking, forwarded to the engine for tool follow-up turns. Never put in content. */
  reasoning_content?: string;
  /** Images and files the client sent with this message, in order with its text. */
  content_parts?: ChatContentPart[];
};
