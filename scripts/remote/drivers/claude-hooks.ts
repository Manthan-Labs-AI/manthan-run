/**
 * Claude Code terminal session observed through documented `http` hooks (EXPERIMENTAL, with the
 * Claude Code driver). `manthan launch claude --remote` starts the person's interactive Claude Code
 * with `--permission-mode manual` and `--settings <json>` whose hooks post to the bridge:
 *   SessionStart, UserPromptSubmit, PermissionRequest, PostToolUse, Stop, SessionEnd.
 * The page sees the live feed and can answer permission requests. Prompts cannot be sent into a
 * running terminal session (no supported way exists for a gateway user, M0 section 6.2), so
 * canPrompt is false; the person keeps typing in the terminal.
 *
 * When no one answers on the page within the wait time, the hook returns no decision and Claude Code
 * shows its own dialog in the terminal (the terminal is always the fallback).
 */

import { randomToken } from "../proc";
import { DEFAULT_OPTIONS, str, type BridgeEvent, type Driver, type Wire } from "../types";
import { toolKind } from "./claude";

type HookAnswer = { behavior: "allow" | "deny"; message?: string } | null;

export class ClaudeHookSession implements Driver {
  readonly agent = "claude" as const;
  readonly canPrompt = false;
  agentSessionId?: string;
  cwd?: string;
  private cbs: ((e: BridgeEvent) => void)[] = [];
  private pending = new Map<string, (a: HookAnswer) => void>();
  private turnActive = false;
  private toolSeq = 0;

  constructor(private waitMs: number) {}

  onEvent(cb: (e: BridgeEvent) => void) {
    this.cbs.push(cb);
  }
  private emit(e: BridgeEvent) {
    for (const cb of this.cbs) cb(e);
  }
  pids() {
    return [];
  }
  async start() {}
  async prompt(): Promise<void> {
    throw new Error("terminal_session_prompt_unsupported");
  }
  async cancel(): Promise<void> {
    throw new Error("terminal_session_cancel_unsupported");
  }

  /** One hook call from Claude Code. Resolves with the HTTP JSON body to return (empty object: no decision). */
  async onHook(body: Wire): Promise<Wire> {
    const event = str(body.hook_event_name);
    if (typeof body.session_id === "string") this.agentSessionId = body.session_id;
    if (typeof body.cwd === "string") this.cwd = body.cwd;
    switch (event) {
      case "SessionStart":
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId, detail: "terminal" });
        return {};
      case "UserPromptSubmit":
        this.turnActive = true;
        this.emit({ kind: "user_message", text: str(body.prompt) ?? "" });
        this.emit({ kind: "status", state: "running", agentSessionId: this.agentSessionId });
        return {};
      case "PostToolUse": {
        const name = str(body.tool_name) ?? "tool";
        const id = str(body.tool_use_id) ?? `hook_tool_${++this.toolSeq}`;
        this.emit({ kind: "tool_call", toolCallId: id, title: name, toolKind: toolKind(name), input: body.tool_input, status: "completed" });
        this.emit({ kind: "tool_call_update", toolCallId: id, status: "completed" });
        return {};
      }
      case "Stop":
        if (this.turnActive) this.emit({ kind: "turn_end", stopReason: "end_turn" });
        this.turnActive = false;
        this.answerAll(null);
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId });
        return {};
      case "SessionEnd":
        this.answerAll(null);
        this.emit({ kind: "status", state: "ended", agentSessionId: this.agentSessionId, detail: "terminal session ended" });
        return {};
      case "PermissionRequest": {
        const answer = await this.waitForAnswer(str(body.tool_name) ?? "tool", body.tool_input);
        if (!answer) return {}; // no decision: Claude Code asks in the terminal
        return {
          hookSpecificOutput: {
            hookEventName: "PermissionRequest",
            decision: answer.behavior === "allow" ? { behavior: "allow" } : { behavior: "deny", message: answer.message || "Denied from Manthan Remote" },
          },
        };
      }
      default:
        return {};
    }
  }

  private waitForAnswer(toolName: string, input: unknown): Promise<HookAnswer> {
    const requestId = `perm_${randomToken(9)}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        if (!this.pending.delete(requestId)) return;
        this.emit({ kind: "permission_resolved", requestId, outcome: "terminal" });
        resolve(null);
      }, this.waitMs);
      this.pending.set(requestId, (a) => {
        clearTimeout(timer);
        resolve(a);
      });
      this.emit({ kind: "permission_request", requestId, toolName, input, options: DEFAULT_OPTIONS });
    });
  }

  private answerAll(a: HookAnswer) {
    for (const [id, r] of this.pending) {
      this.emit({ kind: "permission_resolved", requestId: id, outcome: "terminal" });
      r(a);
    }
    this.pending.clear();
  }

  replyPermission(requestId: string, optionId: string | null): boolean {
    const r = this.pending.get(requestId);
    if (!r) return false;
    this.pending.delete(requestId);
    this.emit({ kind: "permission_resolved", requestId, outcome: optionId ?? "terminal" });
    r(optionId === "allow_once" ? { behavior: "allow" } : optionId ? { behavior: "deny", message: "Denied from Manthan Remote" } : null);
    return true;
  }

  async close() {
    this.answerAll(null);
  }
}
