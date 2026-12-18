/**
 * Claude Code driver (EXPERIMENTAL: on only with MANTHAN_REMOTE_CLAUDE=1 or --experimental-claude).
 *
 * Documented interfaces only (the Claude Code CLI reference, headless mode):
 * - `claude -p --input-format stream-json --output-format stream-json --verbose --include-partial-messages`;
 *   one process per session; prompts are user lines on stdin, passed verbatim.
 * - Permissions: `--permission-mode manual` (pinned; never a bypass mode) and
 *   `--permission-prompt-tool mcp__manthan_remote__approve`, the local MCP server in ../perm-mcp.ts.
 * - Cancel: SIGINT (documented to stop the turn). If the process exits on it, the next prompt resumes
 *   the same conversation with `--resume <session_id>` in a new process.
 * - Resume: a new process with `--resume <session_id>`.
 * The Agent SDK's private stdio control protocol is not used.
 */

import { appendFileSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { PERM_SERVER_NAME, PERM_TOOL } from "../perm-mcp";
import { readLines, sleep, writeLine, endStdin, randomToken, type ProcessSet } from "../proc";
import { arr, DEFAULT_OPTIONS, obj, parseJson, str, type BridgeEvent, type Driver, type WrapArgv } from "../types";

export type PermissionAsk = (toolName: string, input: unknown) => Promise<{ allow: boolean; message?: string }>;

/** The bridge's loopback permission endpoint, which the MCP permission server calls. */
export type PermHub = {
  url: string;
  token: string;
  register(tag: string, ask: PermissionAsk): void;
  unregister(tag: string): void;
};

export type ClaudeDriverOpts = {
  exe: string;
  cwd: string;
  env: Record<string, string | undefined>;
  procs: ProcessSet;
  hub: PermHub;
  /** argv that starts the MCP permission server (`manthan remote permission-mcp`). */
  permServerArgv: string[];
  /** Private folder for the per-session MCP config file (0600, deleted on close). */
  runDir: string;
  wrap: WrapArgv;
  transcript?: string;
  cancelGraceMs?: number;
};

export function claudeHeadlessArgs(opts: { mcpConfigPath: string; resumeId?: string }): string[] {
  const args = [
    "-p",
    "--input-format", "stream-json",
    "--output-format", "stream-json",
    "--verbose",
    "--include-partial-messages",
    "--permission-mode", "manual",
    "--permission-prompt-tool", PERM_TOOL,
    "--mcp-config", opts.mcpConfigPath,
  ];
  if (opts.resumeId) args.push("--resume", opts.resumeId);
  return args;
}

export function toolKind(name: string): string {
  if (/^(Write|Edit|MultiEdit|NotebookEdit)$/.test(name)) return "edit";
  if (/^(Bash|BashOutput|KillShell|PowerShell)$/.test(name)) return "execute";
  if (/^(Read|Glob|Grep|LS)$/.test(name)) return "read";
  if (/^(WebFetch|WebSearch)$/.test(name)) return "fetch";
  return "other";
}

export class ClaudeDriver implements Driver {
  readonly agent = "claude" as const;
  readonly canPrompt = true;
  agentSessionId?: string;
  private proc?: ReturnType<typeof Bun.spawn>;
  private cbs: ((e: BridgeEvent) => void)[] = [];
  private pending = new Map<string, (d: { allow: boolean; message?: string }) => void>();
  private tag = `claude-${randomToken(9)}`;
  private turnActive = false;
  private turnEnds = 0;
  private cancelling = false;
  /** Set by cancel(), cleared by the next prompt: an exit in between is the end of a cancelled turn. */
  private cancelRequested = false;
  private needsRespawn = false;
  private closed = false;
  private mcpConfigPath: string;

  constructor(private opts: ClaudeDriverOpts) {
    this.mcpConfigPath = join(opts.runDir, `${this.tag}.mcp.json`);
  }

  onEvent(cb: (e: BridgeEvent) => void) {
    this.cbs.push(cb);
  }
  private emit(e: BridgeEvent) {
    for (const cb of this.cbs) cb(e);
  }
  private rec(dir: string, msg: unknown) {
    if (this.opts.transcript) appendFileSync(this.opts.transcript, JSON.stringify({ t: new Date().toISOString(), dir, msg }) + "\n");
  }
  pids() {
    return this.proc && this.proc.exitCode === null ? [this.proc.pid] : [];
  }

  async start({ resumeId }: { resumeId?: string } = {}) {
    this.emit({ kind: "status", state: "starting" });
    this.opts.hub.register(this.tag, (toolName, input) => this.askPermission(toolName, input));
    mkdirSync(this.opts.runDir, { recursive: true, mode: 0o700 });
    const [command, ...args] = this.opts.permServerArgv;
    writeFileSync(
      this.mcpConfigPath,
      JSON.stringify({
        mcpServers: {
          [PERM_SERVER_NAME]: {
            type: "stdio",
            command,
            args,
            env: { MANTHAN_REMOTE_PERM_URL: `${this.opts.hub.url}/perm`, MANTHAN_REMOTE_PERM_TOKEN: this.opts.hub.token, MANTHAN_REMOTE_PERM_TAG: this.tag },
          },
        },
      }),
      { mode: 0o600 },
    );
    if (resumeId) this.agentSessionId = resumeId;
    this.spawn(resumeId);
    this.emit({ kind: "status", state: "ready", agentSessionId: this.agentSessionId });
  }

  private spawn(resumeId?: string) {
    const argv = this.opts.wrap([this.opts.exe, ...claudeHeadlessArgs({ mcpConfigPath: this.mcpConfigPath, resumeId })]);
    this.rec("spawn", { resume: !!resumeId });
    const proc = this.opts.procs.track(Bun.spawn(argv, { cwd: this.opts.cwd, env: this.opts.env, stdin: "pipe", stdout: "pipe", stderr: "pipe" }));
    this.proc = proc;
    this.needsRespawn = false;
    void readLines(proc.stdout as ReadableStream<Uint8Array>, (line) => this.onLine(line));
    void readLines(proc.stderr as ReadableStream<Uint8Array>, (line) => this.rec("stderr", line.slice(0, 500)));
    void proc.exited.then((code) => {
      if (this.proc !== proc) return;
      this.denyAllPending("The session stopped");
      if (this.turnActive) {
        this.turnActive = false;
        this.turnEnds++;
        this.emit({ kind: "turn_end", stopReason: this.cancelling ? "cancelled" : "process_exit", isError: !this.cancelling });
      }
      if (this.cancelRequested && !this.closed && this.agentSessionId) {
        // Claude Code ends a -p process on SIGINT (after a result of subtype error_during_execution).
        // The conversation is saved; the next prompt continues it in a new process with --resume.
        this.needsRespawn = true;
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId, detail: "cancelled" });
      } else {
        this.emit({ kind: "status", state: "ended", agentSessionId: this.agentSessionId, detail: `exit ${code}` });
      }
      this.cancelling = false;
    });
  }

  private askPermission(toolName: string, input: unknown): Promise<{ allow: boolean; message?: string }> {
    const requestId = `perm_${randomToken(9)}`;
    return new Promise((resolve) => {
      this.pending.set(requestId, resolve);
      this.emit({ kind: "permission_request", requestId, toolName, input, options: DEFAULT_OPTIONS });
    });
  }

  private denyAllPending(message: string) {
    for (const [id, r] of this.pending) {
      this.emit({ kind: "permission_resolved", requestId: id, outcome: "cancelled" });
      r({ allow: false, message });
    }
    this.pending.clear();
  }

  replyPermission(requestId: string, optionId: string | null): boolean {
    const r = this.pending.get(requestId);
    if (!r) return false;
    this.pending.delete(requestId);
    this.emit({ kind: "permission_resolved", requestId, outcome: optionId ?? "cancelled" });
    r(optionId === "allow_once" ? { allow: true } : { allow: false, message: optionId ? "Denied from Manthan Remote" : "Cancelled from Manthan Remote" });
    return true;
  }

  private onLine(line: string) {
    const m = parseJson(line);
    if (!m) return;
    const ev = obj(m.event);
    this.rec("<-", m.type === "stream_event" ? { type: "stream_event", event: { type: ev.type } } : { type: m.type, subtype: m.subtype });
    switch (m.type) {
      case "system":
        if (m.subtype === "init" && typeof m.session_id === "string") {
          this.agentSessionId = m.session_id;
          this.emit({ kind: "status", state: "running", agentSessionId: m.session_id });
        }
        break;
      case "stream_event": {
        const delta = obj(ev.delta);
        if (ev.type === "content_block_delta" && delta.type === "text_delta" && !m.parent_tool_use_id) this.emit({ kind: "message_chunk", text: str(delta.text) ?? "" });
        break;
      }
      case "assistant":
        for (const raw of arr(obj(m.message).content)) {
          const b = obj(raw);
          if (b.type === "tool_use") {
            const name = str(b.name) ?? "tool";
            this.emit({ kind: "tool_call", toolCallId: str(b.id) ?? "", title: name, toolKind: toolKind(name), input: b.input, status: "pending" });
          }
        }
        break;
      case "user":
        for (const raw of arr(obj(m.message).content)) {
          const b = obj(raw);
          if (b.type !== "tool_result") continue;
          const out = typeof b.content === "string" ? b.content : arr(b.content).map((c) => str(obj(c).text) ?? "").join("");
          this.emit({ kind: "tool_call_update", toolCallId: str(b.tool_use_id) ?? "", status: b.is_error ? "failed" : "completed", output: out.slice(0, 500) });
        }
        break;
      case "result":
        if (typeof m.session_id === "string") this.agentSessionId = m.session_id;
        if (!this.turnActive) break;
        this.turnActive = false;
        this.turnEnds++;
        this.emit({ kind: "turn_end", stopReason: this.cancelling ? "cancelled" : m.subtype === "success" ? "end_turn" : String(m.subtype), isError: !this.cancelling && !!m.is_error });
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId });
        this.cancelling = false;
        break;
    }
  }

  async prompt(text: string) {
    if (this.closed) throw new Error("session_ended");
    if (this.turnActive) throw new Error("turn_in_progress");
    this.cancelRequested = false;
    if (this.needsRespawn || !this.proc || this.proc.exitCode !== null) this.spawn(this.agentSessionId);
    this.turnActive = true;
    this.emit({ kind: "status", state: "running", agentSessionId: this.agentSessionId });
    if (!writeLine(this.proc!, JSON.stringify({ type: "user", message: { role: "user", content: [{ type: "text", text }] }, parent_tool_use_id: null }))) {
      this.emit({ kind: "error", message: "Claude Code is not accepting input" });
    }
  }

  async cancel() {
    if (!this.turnActive || !this.proc) return;
    const before = this.turnEnds;
    this.cancelling = true;
    this.cancelRequested = true;
    this.denyAllPending("Cancelled from Manthan Remote");
    this.proc.kill("SIGINT");
    const grace = this.opts.cancelGraceMs ?? 5000;
    const t0 = Date.now();
    while (Date.now() - t0 < grace) {
      if (this.turnEnds !== before) return;
      await sleep(20);
    }
    this.rec("cancel", "no turn end after SIGINT; stopping the process");
    this.proc.kill("SIGTERM");
  }

  async close() {
    this.closed = true;
    this.denyAllPending("The session was closed");
    this.opts.hub.unregister(this.tag);
    const p = this.proc;
    if (p && p.exitCode === null) {
      endStdin(p);
      const t = setTimeout(() => p.kill("SIGTERM"), 3000);
      await p.exited;
      clearTimeout(t);
    }
    rmSync(this.mcpConfigPath, { force: true });
  }
}
