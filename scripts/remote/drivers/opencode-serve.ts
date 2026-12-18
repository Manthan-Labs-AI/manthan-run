/**
 * OpenCode native server driver (`opencode serve`, primary OpenCode driver; route names of the pinned
 * OpenCode version, see OPENCODE_SERVE_PINNED in ../agents.ts).
 *
 * One loopback server per bridge, shared by every OpenCode session: the bridge's own sessions and the
 * terminal sessions started with `manthan launch opencode --remote` (`opencode --server <url>`).
 * Bound to 127.0.0.1 with a random per-run password (HTTP Basic, user "opencode"). The bridge calls
 * only the routes in policy.ts OPENCODE_ALLOWED_ROUTES; never /shell, /command, /synthetic, /move,
 * /api/shell, pairing, machine, terminal or saved-permission routes.
 */

import { openCodeRouteAllowed } from "../policy";
import { freeLoopbackPort, randomToken, readLines, sleep, type ProcessSet } from "../proc";
import { arr, obj, str, type BridgeEvent, type Driver, type PermissionOption, type Wire, type WrapArgv } from "../types";

const OPTIONS: PermissionOption[] = [
  { optionId: "once", name: "Allow once", kind: "allow_once" },
  { optionId: "reject", name: "Deny", kind: "reject_once" },
];

/** Event types that mean a session is active right now (used to notice terminal sessions). */
const ACTIVITY_EVENTS = new Set(["session.execution.started", "permission.asked", "session.text.delta", "session.tool.called"]);

export class OpenCodeServer {
  url = "";
  readonly password = randomToken(24);
  proc?: ReturnType<typeof Bun.spawn>;
  private listeners = new Set<(e: Wire) => void>();
  private sseAbort?: AbortController;

  constructor(private opts: { exe: string; cwd: string; env: Record<string, string | undefined>; procs: ProcessSet; wrap: WrapArgv; port?: number }) {}

  async start(): Promise<void> {
    const port = this.opts.port || freeLoopbackPort();
    const env = { ...this.opts.env, OPENCODE_SERVER_PASSWORD: this.password };
    const proc = this.opts.procs.track(
      Bun.spawn(this.opts.wrap([this.opts.exe, "serve", "--hostname", "127.0.0.1", "--port", String(port)]), { cwd: this.opts.cwd, env, stdout: "pipe", stderr: "pipe" }),
    );
    this.proc = proc;
    // The server may print its password; its output is drained and never logged.
    void readLines(proc.stdout as ReadableStream<Uint8Array>, () => {});
    void readLines(proc.stderr as ReadableStream<Uint8Array>, () => {});
    this.url = `http://127.0.0.1:${port}`;
    for (let i = 0; i < 300; i++) {
      if (proc.exitCode !== null) throw new Error(`opencode serve exited (${proc.exitCode}) before it was ready`);
      try {
        const r = await fetch(`${this.url}/api/session`, { headers: this.headers() });
        if (r.status === 200) {
          await r.body?.cancel();
          break;
        }
      } catch {
        /* not up yet */
      }
      if (i === 299) throw new Error("opencode serve did not become ready");
      await sleep(100);
    }
    this.sseAbort = new AbortController();
    void this.followEvents(this.sseAbort.signal);
  }

  private async followEvents(signal: AbortSignal) {
    while (!signal.aborted) {
      try {
        const r = await fetch(`${this.url}/api/event`, { headers: this.headers(), signal });
        await readLines(r.body as ReadableStream<Uint8Array>, (l) => {
          if (!l.startsWith("data:")) return;
          try {
            const e = obj(JSON.parse(l.slice(5).trim()));
            for (const cb of this.listeners) cb(e);
          } catch {
            /* ignore */
          }
        });
      } catch {
        /* reconnect */
      }
      if (!signal.aborted) await sleep(200);
    }
  }

  headers(): Record<string, string> {
    return { authorization: "Basic " + btoa(`opencode:${this.password}`), "content-type": "application/json" };
  }

  async call(method: string, path: string, body?: unknown): Promise<Wire> {
    if (!openCodeRouteAllowed(method, path)) throw new Error(`refused by the bridge allowlist: ${method} ${path.split("?")[0]}`);
    const r = await fetch(this.url + path, { method, headers: this.headers(), body: body === undefined ? undefined : JSON.stringify(body), redirect: "error" });
    const t = await r.text();
    if (!r.ok) throw new Error(`${method} ${path.split("?")[0]} -> ${r.status}`);
    return t ? obj(JSON.parse(t)) : {};
  }

  subscribe(cb: (e: Wire) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  /** Calls cb with the session id of activity on a session the bridge does not know yet. */
  onActivity(isKnown: (sessionId: string) => boolean, cb: (sessionId: string) => void): () => void {
    return this.subscribe((e) => {
      const sid = str(obj(e.data).sessionID);
      if (sid && ACTIVITY_EVENTS.has(String(e.type)) && !isKnown(sid)) cb(sid);
    });
  }

  async stop(): Promise<void> {
    this.sseAbort?.abort();
    const p = this.proc;
    if (p && p.exitCode === null) {
      p.kill("SIGTERM");
      const t = setTimeout(() => p.kill("SIGKILL"), 3000);
      await p.exited;
      clearTimeout(t);
    }
  }
}

export class OpenCodeServeDriver implements Driver {
  readonly agent = "opencode" as const;
  readonly canPrompt = true;
  agentSessionId?: string;
  private cbs: ((e: BridgeEvent) => void)[] = [];
  private unsub?: () => void;
  private pending = new Set<string>();
  private turnActive = false;

  constructor(private server: OpenCodeServer, private opts: { cwd: string }) {}

  onEvent(cb: (e: BridgeEvent) => void) {
    this.cbs.push(cb);
  }
  private emit(e: BridgeEvent) {
    for (const cb of this.cbs) cb(e);
  }
  /** The shared server belongs to the bridge, not to one session. */
  pids() {
    return [];
  }

  async start({ resumeId }: { resumeId?: string } = {}) {
    this.emit({ kind: "status", state: "starting" });
    this.unsub = this.server.subscribe((e) => this.onServerEvent(e));
    if (resumeId) {
      const r = await this.server.call("GET", `/api/session/${resumeId}`);
      this.agentSessionId = str(obj(r.data).id) ?? resumeId;
      // Catch up on permission requests that were already waiting.
      const p = await this.server.call("GET", `/api/session/${resumeId}/permission`);
      for (const req of arr(p.data)) this.onPermissionAsked(obj(req));
    } else {
      const r = await this.server.call("POST", "/api/session", { location: { directory: this.opts.cwd } });
      this.agentSessionId = str(obj(r.data).id);
      if (!this.agentSessionId) throw new Error("opencode serve did not return a session id");
    }
    this.emit({ kind: "status", state: this.pending.size ? "running" : "ready", agentSessionId: this.agentSessionId });
  }

  private onPermissionAsked(d: Wire) {
    const id = str(d.id);
    if (!id || this.pending.has(id)) return;
    this.pending.add(id);
    const meta = obj(d.metadata);
    const files = arr(meta.files).map((f) => {
      const o = obj(f);
      return { file: o.file, status: o.status, additions: o.additions, deletions: o.deletions };
    });
    this.emit({ kind: "permission_request", requestId: id, toolName: str(d.action) ?? "tool", input: { resources: d.resources, files, command: meta.command }, options: OPTIONS });
  }

  private onServerEvent(e: Wire) {
    const d = obj(e.data);
    if (!this.agentSessionId || d.sessionID !== this.agentSessionId) return;
    switch (e.type) {
      case "session.text.delta":
        this.emit({ kind: "message_chunk", text: str(d.delta) ?? "" });
        break;
      case "session.tool.called":
        this.emit({ kind: "tool_call", toolCallId: str(d.id) ?? "", title: str(d.name) ?? "tool", input: d.input, status: "pending" });
        break;
      case "session.tool.success":
        this.emit({ kind: "tool_call_update", toolCallId: str(d.id) ?? "", status: "completed", output: arr(d.content).map((c) => str(obj(c).text) ?? "").join("").slice(0, 500) });
        break;
      case "session.tool.failed":
      case "session.tool.error":
        this.emit({ kind: "tool_call_update", toolCallId: str(d.id) ?? "", status: "failed", output: JSON.stringify(d.error ?? d.content ?? "").slice(0, 500) });
        break;
      case "permission.asked":
        this.onPermissionAsked(d);
        break;
      case "permission.replied": {
        const rid = str(d.requestID);
        if (rid && this.pending.delete(rid)) this.emit({ kind: "permission_resolved", requestId: rid, outcome: str(d.reply) ?? "replied" });
        break;
      }
      case "session.execution.started":
        this.turnActive = true;
        this.emit({ kind: "status", state: "running", agentSessionId: this.agentSessionId });
        break;
      case "session.execution.succeeded":
      case "session.execution.interrupted":
      case "session.execution.failed":
        this.turnActive = false;
        this.pending.clear();
        this.emit({
          kind: "turn_end",
          stopReason: e.type === "session.execution.succeeded" ? "end_turn" : e.type === "session.execution.interrupted" ? "cancelled" : "error",
          isError: e.type === "session.execution.failed",
        });
        this.emit({ kind: "status", state: "idle", agentSessionId: this.agentSessionId });
        break;
    }
  }

  async prompt(text: string) {
    if (this.turnActive) throw new Error("turn_in_progress");
    this.turnActive = true;
    await this.server.call("POST", `/api/session/${this.agentSessionId}/prompt`, { text });
  }

  replyPermission(requestId: string, optionId: string | null): boolean {
    if (!this.pending.has(requestId)) return false;
    // "always" is never forwarded from a remote client; null (cancel) maps to reject.
    const decision = optionId === "once" ? "once" : "reject";
    void this.server
      .call("POST", `/api/session/${this.agentSessionId}/permission/${requestId}/reply`, { decision })
      .catch((e: unknown) => this.emit({ kind: "error", message: e instanceof Error ? e.message : String(e) }));
    return true;
  }

  async cancel() {
    for (const id of [...this.pending]) this.replyPermission(id, null);
    await this.server.call("POST", `/api/session/${this.agentSessionId}/interrupt`);
  }

  async close() {
    this.unsub?.();
    this.unsub = undefined;
  }
}
