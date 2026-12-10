/**
 * Resolve a stable Cline/session id for sticky routing.
 * Prefer explicit headers/body; otherwise derive from stable conversation
 * attributes (not the full growing prompt).
 */
import { createHash } from "node:crypto";
import type { ChatMessage } from "./chat-message";

export type SessionIdSource =
  | "header"
  | "body"
  | "derived"
  | "missing";

export type ResolvedSessionId = {
  sessionId: string;
  source: SessionIdSource;
  /** Header / body key that supplied it, or "fingerprint". */
  via: string;
};

function headerPick(
  headers: Record<string, unknown>,
  ...keys: string[]
): { value: string; key: string } | undefined {
  for (const k of keys) {
    const v = headers[k] ?? headers[k.toLowerCase()];
    if (typeof v === "string" && v.trim()) {
      return { value: v.trim(), key: k };
    }
    if (Array.isArray(v) && typeof v[0] === "string" && v[0].trim()) {
      return { value: v[0].trim(), key: k };
    }
  }
  return undefined;
}

function shortHash(text: string, n = 16): string {
  return createHash("sha256").update(text).digest("hex").slice(0, n);
}

/**
 * Claude Code sends one `x-claude-code-session-id` for the root session and
 * every sidechain it spawns, distinguishing them only by
 * `x-claude-code-agent-id`. Keying on the session id alone put the parent and
 * its subagents on one conversation, so they shared the append-only freeze and
 * the prefix cache and each switch between them looked like the client had
 * rewritten history: a 2026-09-04 run alternated 51 and 29 client messages and
 * burned through 14 cache generations, re-prefilling most of a 49k prompt each
 * time. The agent id is present on the root too, so this splits cleanly.
 */
function claudeAgentSuffix(
  headers: Record<string, unknown>,
  chosenValue: string,
  messages: ChatMessage[],
  tools: unknown,
): string {
  // The Anthropic route mirrors the Claude session id onto `x-session-id`, which
  // outranks `x-claude-code-session-id` in the header race above, so the winning
  // key name is never the Claude one and gating on it disabled this entirely.
  // What identifies the client is the value's origin (or x-manthan-client), not
  // which alias won. Requiring only the Claude-named header missed sidecars that
  // arrived with x-session-id + x-manthan-client=claude-code and no Claude alias,
  // so they never got /aux, borrowed as "main", and wiped the warm coding KV.
  const claude = headerPick(headers, "x-claude-code-session-id");
  const manthanClient = headerPick(headers, "x-manthan-client");
  const fromClaude =
    (claude != null && claude.value === chosenValue) ||
    /^claude-code$/i.test(manthanClient?.value || "");
  if (!fromClaude) return "";
  if (isClaudeSidecarRequest(messages, tools)) {
    return `/aux${shortHash(conversationSeed(messages), 10)}`;
  }
  const agent = headerPick(headers, "x-claude-code-agent-id");
  if (agent) return `/${agent.value.slice(0, 48)}`;
  return claudeBranchSuffix(messages);
}

/**
 * Claude Code runs small helper prompts - conversation titling, and the
 * permission classifier that vets each Bash command - under the *session's* id,
 * even though they are not part of the agent loop. Sharing the key let a few
 * hundred tokens evict an 80k prefix: in a 2026-09-04 run a 716-token classifier
 * call tripped a branch reset and the next real turn re-evaluated 62,890 tokens.
 * That happened three times in three minutes, for 63-68k tokens each.
 *
 * They are recognisable without guessing at their wording: the agent loop always
 * ships its tool set and has assistant turns behind it, while these carry neither.
 */
export function isClaudeSidecarRequest(
  messages: ChatMessage[],
  tools: unknown,
): boolean {
  if (Array.isArray(tools) && tools.length > 0) return false;
  return !messages.some((m) => m.role === "assistant" || m.role === "tool");
}

/**
 * OpenCode runs a helper prompt under the session's id too. It streams a
 * conversation-title request (no tools, its own short system prompt) under
 * `x-opencode-session-id` about 5 ms before the first agent-loop request. On one
 * key the title request pinned its system prompt as the session's stable system
 * (the worker's `stableSystemBySession` is keyed on the job's session id), and
 * every agent turn after it had the real ~13k-character system prompt moved into
 * its latest user or tool message: wrong instructions and no prefix append.
 *
 * Same rule as Claude Code: the client is known by where the id came from, the
 * helper by its shape (no tools, no assistant or tool turn), never its wording.
 * The system prompt is in the hash, so two helpers that quote the same user text
 * do not share a key. An OpenCode conversation that starts without tools still
 * works: its first turn runs alone, and from its second turn on (an assistant
 * turn exists) it is on the session key. Other clients' ids are left alone: a
 * plain chat's next turn must still supersede its first.
 */
function openCodeAuxSuffix(
  headers: Record<string, unknown>,
  chosenValue: string,
  messages: ChatMessage[],
  tools: unknown,
): string {
  const openCode = headerPick(headers, "x-opencode-session-id", "x-opencode-session");
  const manthanClient = headerPick(headers, "x-manthan-client");
  const fromOpenCode =
    (openCode != null && openCode.value === chosenValue) ||
    /^opencode$/i.test(manthanClient?.value || "");
  if (!fromOpenCode || !isClaudeSidecarRequest(messages, tools)) return "";
  const system = messages.find((m) => m.role === "system")?.content || "";
  return `/aux${shortHash(`${system}\n${conversationSeed(messages)}`, 10)}`;
}

/**
 * The permission classifier is a sidecar that has to think before it answers.
 *
 * It ships a ~126k-character rulebook and the session transcript, and its own
 * instructions say to reason inside <thinking> and to "think longer on
 * ambiguous or borderline actions" before emitting <block>. The verdict is the
 * last thing it writes, so a reply cut short is a reply with no verdict in it,
 * which Claude Code surfaces as "Auto mode could not evaluate this action" and
 * refuses the command. On 2026-09-06 three consecutive classifier calls were
 * cut at exactly 512 tokens mid-sentence, and every Bash command in that
 * session was blocked as a result.
 */
export function isClaudePermissionClassifierRequest(
  messages: ChatMessage[],
): boolean {
  return messages.some(
    (m) =>
      (m.role === "system" || m.role === "user") &&
      typeof m.content === "string" &&
      m.content.includes("<block>"),
  );
}

/**
 * The spinner caption is a helper prompt that the test above cannot see.
 *
 * Claude Code asks for it - "Describe your most recent action in 3-5 words" -
 * by appending one user turn to the *whole* agent loop, tool results and all,
 * so it arrives carrying both the tool set and a transcript and is classified
 * as real work. It therefore inherits the session's output budget, and on
 * 2026-09-05 one of these answered "Reading frontend components." and then kept
 * going for the model's entire 9k-token project analysis.
 *
 * That reply does not stay in its own lane. The client stores it verbatim and
 * quotes it back as `Previous:` on the next caption, so one runaway becomes a
 * 37k-character blob riding on every subsequent request, and the model is shown
 * its own analysis once more each time - which is precisely the text it was
 * already prone to repeating.
 */
export function isClaudeNarrationRequest(messages: ChatMessage[]): boolean {
  const last = messages.at(-1);
  if (!last || last.role !== "user") return false;
  const text = typeof last.content === "string" ? last.content : "";
  return /describe your (?:most recent|last|current) action in \d+\s*-\s*\d+ words/i.test(
    text,
  );
}

/**
 * Fall back to the conversation's own shape when no agent id arrives.
 *
 * Claude Code 2.1.260.313 sends no `x-claude-code-agent-id`, so the header path
 * yields nothing and every branch lands on one key again. A 2026-09-04 run showed
 * the cost: parent and subagent alternated on one session, each turn tripped
 * `cacheBranchReset`, 14-23k tokens were re-prefilled per turn, and the model
 * repeated work it had already finished - it wrote the same 19,753-byte file twice
 * and re-read it seven times, because its cache kept disappearing.
 *
 * Branches share the system prompt and the first user turn (Claude Code hands
 * subagents the same preamble) and diverge from index 2 on. That message is fixed
 * for the life of a branch, since history only grows, which makes it a usable
 * identity. Client-side compaction can rewrite it and cost one reset - far cheaper
 * than a reset on every turn, which is what happens today.
 */
function claudeBranchSuffix(messages: ChatMessage[]): string {
  const pivot = messages[CLAUDE_BRANCH_PIVOT];
  if (!pivot) return "";
  // A Claude Code turn often carries no text at all, just tool calls, so text
  // alone would hash two unrelated branches to the same value.
  const calls = (pivot.tool_calls || [])
    .map((c) => `${c.function?.name || ""}(${c.function?.arguments || ""})`)
    .join(" ");
  const body = stripVolatileConversationChrome(
    `${pivot.role}:${pivot.content || ""} ${calls}`,
  ).slice(0, 600);
  if (!body || body === `${pivot.role}:`) return "";
  return `/b${shortHash(body, 12)}`;
}

/**
 * System prompt and opening user turn are shared by a Claude Code parent and its
 * subagents, so identity starts at the message after them.
 */
const CLAUDE_BRANCH_PIVOT = 2;

/** Strip Cline env chrome that changes every turn. */
export function stripVolatileConversationChrome(text: string): string {
  let out = text || "";
  out = out.replace(
    /<environment_details>[\s\S]*?<\/environment_details>/gi,
    "",
  );
  out = out.replace(
    /#\s*Current Working Directory[\s\S]*?(?=\n#\s|\n<|\n\[|$)/gi,
    "",
  );
  out = out.replace(
    /(?:^|\n)(?:open_and_recently_viewed_files|currently_open|workspace_files|visible_files)[\s\S]*?(?=\n#\s|\n<|\n\[|$)/gi,
    "\n",
  );
  out = out.replace(
    /^(?:timestamp|ts|request[_-]?id|trace[_-]?id|date|time)\s*[:=].*$/gim,
    "",
  );
  return out.replace(/\s+/g, " ").trim();
}

/**
 * Stable seed for a Cline conversation: task block or first user turn
 * (without env details). Does not include later tool results.
 */
export function conversationSeed(messages: ChatMessage[]): string {
  for (const m of messages) {
    if (m.role !== "user" && m.role !== "system") continue;
    const task = (m.content || "").match(/<task>([\s\S]*?)<\/task>/i);
    if (task?.[1]?.trim()) {
      return stripVolatileConversationChrome(task[1]).slice(0, 600);
    }
  }
  const firstUser = messages.find((m) => m.role === "user" && m.content?.trim());
  if (firstUser?.content) {
    return stripVolatileConversationChrome(firstUser.content).slice(0, 600);
  }
  const sys = messages.find((m) => m.role === "system" && m.content?.trim());
  if (sys?.content) {
    return stripVolatileConversationChrome(sys.content).slice(0, 400);
  }
  return "";
}

function toolFingerprint(tools: unknown): string {
  if (!Array.isArray(tools)) return "";
  const names = tools
    .map((t) => {
      if (!t || typeof t !== "object") return "";
      const fn = (t as { function?: { name?: string } }).function;
      return typeof fn?.name === "string" ? fn.name : "";
    })
    .filter(Boolean)
    .sort();
  return names.join(",");
}

export type ResolveSessionIdOpts = {
  headers: Record<string, unknown>;
  body?: {
    user?: unknown;
    metadata?: unknown;
    model?: unknown;
    session_id?: unknown;
    conversation_id?: unknown;
  };
  messages: ChatMessage[];
  tools?: unknown;
  userId?: string;
  apiKeyId?: string;
  modelId?: string;
};

/**
 * Detect or derive session id. Always returns an id when messages exist so
 * sticky routing can work without Cline custom headers.
 */
export function resolveSessionId(opts: ResolveSessionIdOpts): ResolvedSessionId {
  const fromHeader = headerPick(
    opts.headers,
    // Cline first - never let another client steal sticky id when both set.
    "x-cline-session-id",
    "x-cline-conversation-id",
    "x-conversation-id",
    "x-task-id",
    "x-session-id",
    "session_id",
    "x-litellm-session-id",
    "litellm-session-id",
    // Claude Code (ANTHROPIC_BASE_URL gateway)
    "x-claude-code-session-id",
    // OpenCode
    "x-opencode-session-id",
    "x-openai-session-id",
    // Continue.dev (after Cline/OpenCode so those keep priority)
    "x-continue-session-id",
    "x-continue-conversation-id",
    // Kilo Code (VS Code / CLI affinity headers)
    "x-kilo-session",
    "x-session-affinity",
  );
  if (fromHeader) {
    const agent =
      claudeAgentSuffix(
        opts.headers,
        fromHeader.value,
        opts.messages,
        opts.tools,
      ) ||
      openCodeAuxSuffix(
        opts.headers,
        fromHeader.value,
        opts.messages,
        opts.tools,
      );
    return {
      sessionId: `${fromHeader.value}${agent}`.slice(0, 128),
      source: "header",
      via: agent
        ? `${fromHeader.key}+${agent.startsWith("/aux") ? "aux" : "agent"}`
        : fromHeader.key,
    };
  }

  const body = opts.body || {};
  if (typeof body.session_id === "string" && body.session_id.trim()) {
    return {
      sessionId: body.session_id.trim().slice(0, 128),
      source: "body",
      via: "session_id",
    };
  }
  if (typeof body.conversation_id === "string" && body.conversation_id.trim()) {
    return {
      sessionId: body.conversation_id.trim().slice(0, 128),
      source: "body",
      via: "conversation_id",
    };
  }
  if (typeof body.user === "string" && body.user.trim()) {
    // OpenAI `user` is often a stable end-user / session tag.
    return {
      sessionId: `user:${body.user.trim().slice(0, 96)}`,
      source: "body",
      via: "user",
    };
  }
  const meta = body.metadata;
  if (meta && typeof meta === "object") {
    const m = meta as Record<string, unknown>;
    for (const k of [
      "session_id",
      "sessionId",
      "conversation_id",
      "conversationId",
      "task_id",
      "taskId",
    ]) {
      const v = m[k];
      if (typeof v === "string" && v.trim()) {
        return {
          sessionId: v.trim().slice(0, 128),
          source: "body",
          via: `metadata.${k}`,
        };
      }
    }
  }

  const seed = conversationSeed(opts.messages);
  const toolsFp = toolFingerprint(opts.tools);
  const material = [
    opts.userId || "",
    opts.apiKeyId || "",
    opts.modelId ||
      (typeof body.model === "string" ? body.model.trim() : "") ||
      "",
    toolsFp,
    seed,
  ].join("|");

  if (!seed && !toolsFp && !opts.userId) {
    // Last resort: still sticky within a short window via api key alone is bad
    // for multi-chat; require at least some seed.
    const fallback = shortHash(material + String(Date.now()), 12);
    return {
      sessionId: `ephemeral:${fallback}`,
      source: "derived",
      via: "ephemeral",
    };
  }

  return {
    sessionId: `c:${shortHash(material, 20)}`,
    source: "derived",
    via: "fingerprint",
  };
}

/**
 * Whether a new request on this session may hold its job beside the session's in-flight
 * jobs instead of superseding (cancelling) them.
 *
 * A derived id (`c:<hash>`) is a fingerprint of caller, model, tools and the first user
 * turn. Two distinct requests carrying the same prompt get the same id, so superseding on
 * it cancelled the first of two concurrent identical requests and that caller got a 499.
 * Only a client-asserted id (header or body) proves a request is the next turn of the
 * same conversation; an abandoned derived-session job is reclaimed by disconnect detection.
 * Claude Code fans out within one asserted session id, so it always runs concurrently.
 */
export function allowConcurrentJobsForSession(
  resolved: Pick<ResolvedSessionId, "source">,
  opts: { claudeCode: boolean },
): boolean {
  if (opts.claudeCode) return true;
  return resolved.source === "derived" || resolved.source === "missing";
}
