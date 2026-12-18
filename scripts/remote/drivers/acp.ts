/**
 * ACP driver (Agent Client Protocol, JSON-RPC over stdio; the bridge is the ACP client). Alternative
 * OpenCode driver: `opencode acp`, one process per session (`manthan remote --opencode-driver acp`).
 *
 * Client capabilities declared: no fs, no terminal. Agents use their own tools, and every tool call
 * still arrives as session/request_permission. Any other client method the agent calls is refused.
 */

import { spawnRpc, RpcError, type RpcPeer } from "../jsonrpc-stdio";
import { randomToken, type ProcessSet } from "../proc";
import { arr, obj, str, type AgentKind, type BridgeEvent, type Driver, type PermissionOption, type PermissionOptionKind, type WrapArgv } from "../types";

export const ACP_PROTOCOL_VERSION = 1;

export type AcpDriverOpts = {
  agent: AgentKind;
  argv: string[];
  cwd: string;
  env: Record<string, string | undefined>;
  procs: ProcessSet;
  wrap: WrapArgv;
  transcript?: string;
};

const OPTION_KINDS = new Set<PermissionOptionKind>(["allow_once", "allow_always", "reject_once", "reject_always"]);

export class AcpDriver implements Driver {
  readonly canPrompt = true;
  agentSessionId?: string;
  private rpc?: RpcPeer;
  private cbs: ((e: BridgeEvent) => void)[] = [];
  private pending = new Map<string, (r: unknown) => void>();
  private replaying = false;
  private turnActive = false;
  private closed = false;

  constructor(private opts: AcpDriverOpts) {}

  get agent(): AgentKind {
    return this.opts.agent;
  }

  onEvent(cb: (e: BridgeEvent) => void) {
    this.cbs.push(cb);
  }
  private emit(e: BridgeEvent) {
    for (const cb of this.cbs) cb(e);
  }
  pids() {
    return this.rpc && this.rpc.proc.exitCode === null ? [this.rpc.proc.pid] : [];
  }

  async start({ resumeId }: { resumeId?: string } = {}) {
    this.emit({ kind: "status", state: "starting" });
    const rpc = spawnRpc(this.opts.wrap(this.opts.argv), { cwd: this.opts.cwd, env: this.opts.env, procs: this.opts.procs, transcript: this.opts.transcript });
    this.rpc = rpc;
    rpc.onNotification((method, params) => this.onNotification(method, params));
    rpc.onRequest((method, params) => this.onRequest(method, params));
    void rpc.proc.exited.then((code) => {
      this.answerAllPending();
      if (this.turnActive) {
        this.turnActive = false;
        this.emit({ kind: "turn_end", stopReason: "process_exit", isError: !this.closed });
      }
      this.emit({ kind: "status", state: "ended", agentSessionId: this.agentSessionId, detail: `exit ${code}` });
    });
    const init = obj(
      await rpc.request("initialize", {
        protocolVersion: ACP_PROTOCOL_VERSION,
        clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false },
        clientInfo: { name: "manthan-remote", version: "1" },
      }),
    );
    if (init.protocolVersion !== ACP_PROTOCOL_VERSION) throw new Error(`unsupported ACP protocol version ${String(init.protocolVersion)}`);
    const caps = obj(init.agentCapabilities);
    if (resumeId) {
      if (obj(caps.sessionCapabilities).resume) {
        await rpc.request("session/resume", { sessionId: resumeId, cwd: this.opts.cwd, mcpServers: [] });
      } else if (caps.loadSession) {
        this.replaying = true;
        await rpc.request("session/load", { sessionId: resumeId, cwd: this.opts.cwd, mcpServers: [] });
        this.replaying = false;
      } else throw new Error("the agent supports neither session/resume nor session/load");
      this.agentSessionId = resumeId;
    } else {
      const r = obj(await rpc.request("session/new", { cwd: this.opts.cwd, mcpServers: [] }));
      this.agentSessionId = str(r.sessionId);
    }
    this.emit({ kind: "status", state: "ready", agentSessionId: this.agentSessionId });
  }

  private onNotification(method: string, params: unknown) {
    if (method !== "session/update") return;
    const u = obj(obj(params).update);
    const replay = this.replaying || undefined;
    const content = obj(u.content);
    switch (u.sessionUpdate) {
      case "agent_message_chunk":
        if (content.type === "text") this.emit({ kind: "message_chunk", text: str(content.text) ?? "", replay });
        break;
      case "user_message_chunk":
        if (content.type === "text") this.emit({ kind: "user_message", text: str(content.text) ?? "", replay });
        break;
      case "tool_call":
        this.emit({ kind: "tool_call", toolCallId: str(u.toolCallId) ?? "", title: str(u.title) ?? "tool", toolKind: str(u.kind), input: u.rawInput, status: str(u.status), replay });
        break;
      case "tool_call_update":
        if (typeof u.status === "string") this.emit({ kind: "tool_call_update", toolCallId: str(u.toolCallId) ?? "", status: u.status, output: textOf(u.content ?? u.rawOutput), replay });
        break;
    }
  }

  private onRequest(method: string, params: unknown): Promise<unknown> {
    if (method !== "session/request_permission") {
      // No fs / terminal capability was declared: anything else is refused.
      throw new RpcError(`client method not allowed: ${method}`, -32601);
    }
    const p = obj(params);
    const tc = obj(p.toolCall);
    const options: PermissionOption[] = arr(p.options)
      .map((raw) => obj(raw))
      .filter((o) => typeof o.optionId === "string" && OPTION_KINDS.has(o.kind as PermissionOptionKind))
      .map((o) => ({ optionId: String(o.optionId), name: str(o.name) ?? String(o.optionId), kind: o.kind as PermissionOptionKind }));
    const requestId = `perm_${randomToken(9)}`;
    return new Promise((resolve) => {
      this.pending.set(requestId, resolve);
      this.emit({ kind: "permission_request", requestId, toolName: str(tc.title) ?? str(tc.kind) ?? "tool", input: tc.rawInput ?? tc, options });
    });
  }

  private answerAllPending() {
    for (const [id, r] of this.pending) {
      this.emit({ kind: "permission_resolved", requestId: id, outcome: "cancelled" });
      r({ outcome: { outcome: "cancelled" } });
    }
    this.pending.clear();
  }

  replyPermission(requestId: string, optionId: string | null): boolean {
    const r = this.pending.get(requestId);
    if (!r) return false;
    this.pending.delete(requestId);
    this.emit({ kind: "permission_resolved", requestId, outcome: optionId ?? "cancelled" });
    r(optionId ? { outcome: { outcome: "selected", optionId } } : { outcome: { outcome: "cancelled" } });
    return true;
  }

  async prompt(text: string) {
    if (this.turnActive) throw new Error("turn_in_progress");
    this.turnActive = true;
    this.emit({ kind: "status", state: "running", agentSessionId: this.agentSessionId });
    this.rpc!
      .request("session/prompt", { sessionId: this.agentSessionId, prompt: [{ type: "text", text }] }, 0)
      .then((r) => {
        this.turnActive = false;
        this.emit({ kind: "turn_end", stopReason: str(obj(r).stopReason) ?? "unknown" });
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId });
      })
      .catch((e: unknown) => {
        if (!this.turnActive) return;
        this.turnActive = false;
        this.emit({ kind: "turn_end", stopReason: "error", isError: true });
        this.emit({ kind: "error", message: e instanceof Error ? e.message : String(e) });
      });
  }

  async cancel() {
    // ACP: the client answers pending permission requests with `cancelled`, then sends session/cancel.
    this.answerAllPending();
    this.rpc?.notify("session/cancel", { sessionId: this.agentSessionId });
  }

  async close() {
    this.closed = true;
    this.answerAllPending();
    this.rpc?.close();
    await this.rpc?.proc.exited;
  }
}

function textOf(c: unknown): string | undefined {
  if (c === undefined || c === null) return undefined;
  if (typeof c === "string") return c.slice(0, 500);
  if (Array.isArray(c)) return c.map((x) => str(obj(obj(x).content).text) ?? str(obj(x).text) ?? "").join("").slice(0, 500);
  return JSON.stringify(c).slice(0, 500);
}
