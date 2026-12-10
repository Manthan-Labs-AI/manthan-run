type ChatTurn = { role: string; content: string };

const INLINE_TOOL_TAG =
  /<\/?(?:read_file|write_to_file|replace_in_file|execute_command|list_files|search_files|browser_action|use_mcp_tool|ask_followup_question|attempt_completion|run_tool|tool_call|function_call)\b/i;

const USER_ENVELOPE =
  /<(?:task|user_query|user_request|query|message)>\s*([\s\S]*?)\s*<\/(?:task|user_query|user_request|query|message)>/i;

export type NormalizeChatOpts = {
  tools?: unknown;
  mode?: "chat" | "agent" | "auto";
};

function hasTools(tools: unknown): boolean {
  return Array.isArray(tools) && tools.length > 0;
}

function isToolManualSystem(content: string): boolean {
  if (!content || content.length < 400) return false;
  return (
    (/TOOL USE/i.test(content) &&
      (/<\/?[a-z_]+>/i.test(content) ||
        /attempt_completion|available tools|function.?calls/i.test(content))) ||
    (/you (?:can|must|should) use tools/i.test(content) &&
      content.length > 800) ||
    (/tool_calls|function.?calls|available tools/i.test(content) &&
      content.length > 800)
  );
}

function hasInlineToolProtocol(messages: ChatTurn[]): boolean {
  for (const m of messages) {
    if (m.role === "assistant" && INLINE_TOOL_TAG.test(m.content)) return true;
    if (
      m.role === "user" &&
      (INLINE_TOOL_TAG.test(m.content) ||
        /<\/?environment_details>/i.test(m.content) ||
        /Tool \[/.test(m.content) ||
        /\[ERROR\].*tool/i.test(m.content))
    ) {
      return true;
    }
  }
  return false;
}

function hasAgentScaffolding(messages: ChatTurn[]): boolean {
  return messages.some((m) => {
    const c = m.content || "";
    if (USER_ENVELOPE.test(c)) return true;
    if (/<\/?task_progress>/i.test(c) || /task_progress parameter/i.test(c)) {
      return true;
    }
    if (/<\/?environment_details>/i.test(c)) return true;
    if (m.role === "system" && isToolManualSystem(c)) return true;
    if (INLINE_TOOL_TAG.test(c)) return true;
    return false;
  });
}

export function isAgentTurn(
  messages: ChatTurn[],
  opts: NormalizeChatOpts = {},
): boolean {
  if (opts.mode === "agent") return true;
  if (opts.mode === "chat") return false;
  if (hasTools(opts.tools)) return true;
  return hasInlineToolProtocol(messages);
}

export function unwrapUserEnvelope(content: string): string {
  if (!content) return "";
  const match = content.match(USER_ENVELOPE);
  if (match?.[1]?.trim()) return stripAgentChrome(match[1].trim());
  return stripAgentChrome(content);
}

export function stripAgentChrome(content: string): string {
  let out = content;
  out = out.replace(/<task_progress>[\s\S]*?<\/task_progress>/gi, "");
  out = out.replace(/<environment_details>[\s\S]*?<\/environment_details>/gi, "");
  out = out.replace(
    /(?:UPDATING TASK PROGRESS|TASK PROGRESS)\s*\n[\s\S]*?(?=\n(?:TOOL USE|EXECUTING|CAPABILITIES|RULES|SYSTEM INFORMATION|ACT MODE|====|$))/gi,
    "",
  );
  out = out.replace(
    /You can track and communicate your progress on the overall task using the task_progress parameter[\s\S]*?(?=\n(?:TOOL USE|EXECUTING|CAPABILITIES|RULES|====|$))/gi,
    "",
  );
  out = out.replace(
    /<\/?(?:task|user_query|user_request|query|message)>/gi,
    "",
  );
  return out.replace(/\n{3,}/g, "\n\n").trim();
}

export function normalizeChatForInference(
  messages: ChatTurn[],
  opts: NormalizeChatOpts = {},
): ChatTurn[] {
  if (!messages.length) return messages;
  if (!hasAgentScaffolding(messages) && !hasTools(opts.tools)) {
    return messages;
  }

  const agent = isAgentTurn(messages, opts);

  if (!agent) {
    const out: ChatTurn[] = [];
    for (const m of messages) {
      if (m.role === "system") {
        if (isToolManualSystem(m.content)) continue;
        const cleaned = stripAgentChrome(m.content);
        if (cleaned) out.push({ role: "system", content: cleaned });
        continue;
      }
      if (m.role === "user") {
        const text = unwrapUserEnvelope(m.content);
        if (text) out.push({ role: "user", content: text });
        continue;
      }
      if (INLINE_TOOL_TAG.test(m.content)) continue;
      const cleaned = stripAgentChrome(m.content);
      if (cleaned) out.push({ role: "assistant", content: cleaned });
    }
    if (!out.some((m) => m.role === "user")) {
      const lastUser = [...messages].reverse().find((m) => m.role === "user");
      if (lastUser) {
        out.push({
          role: "user",
          content: unwrapUserEnvelope(lastUser.content) || lastUser.content,
        });
      }
    }
    return out.length ? out : messages;
  }

  return messages.map((m) => {
    if (m.role === "system") {
      return { ...m, content: stripAgentChrome(m.content) };
    }
    if (m.role === "user") {
      if (USER_ENVELOPE.test(m.content) && !INLINE_TOOL_TAG.test(m.content)) {
        const task = unwrapUserEnvelope(m.content);
        const rest = stripAgentChrome(
          m.content.replace(USER_ENVELOPE, "").trim(),
        );
        const content = [task, rest].filter(Boolean).join("\n\n");
        return { ...m, content: content || task || m.content };
      }
      return { ...m, content: stripAgentChrome(m.content) };
    }
    return { ...m, content: stripAgentChrome(m.content) };
  });
}
