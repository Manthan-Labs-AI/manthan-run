/**
 * Manthan Remote bridge (M1, local only): an HTTP + WebSocket server on 127.0.0.1 that drives coding
 * agent sessions on this Mac for the person sitting at it (a page in their browser), and that their
 * terminal sessions started with `manthan launch <agent> --remote` join.
 *
 * Security model (design doc 4.7 and 5.4, M0 results):
 * - Binds 127.0.0.1 only (assertLoopbackBind); there is no option to listen anywhere else. Host header
 *   must be a loopback name (DNS rebinding), WebSocket Origin must be the page's own (cross-site).
 * - Random bearer token per start, stored 0600 in <data>/remote/bridge-token, deleted on stop. Every
 *   WebSocket must send {type:"auth", token} first (5 s deadline), every /rpc call carries it.
 * - Fixed RPC allowlist (policy.ts checkCall). No shell, terminal, file, path, env, mode or model method.
 *   OpenCode server routes are allowlisted too (policy.ts openCodeRouteAllowed).
 * - Sessions only in the owner's projects (picked by id); prompts are passed verbatim; "always" permission
 *   options are refused; agents never run in a bypass permission mode.
 * - A project with its own agent settings (opencode.json, .opencode/, .claude/settings*.json, hooks, plugins,
 *   .mcp.json) gets no session until the owner trusts it on the Mac, re-checked by content hash at every start
 *   (state.ts projectTrust, `manthan remote projects trust`).
 * - Through the relay (M2): when Manthan says the phone's sign-in is older than the re-authentication limit
 *   (12 h by default), starting a session, sending a prompt, resuming and approving are refused with
 *   reauth_required until the person signs in again on the phone. Reading and Deny keep working.
 * - Nothing is exposed through Manthan's servers: no relay, no outbound connection of its own. Agents
 *   call the Manthan API for inference exactly as `manthan launch` configures them.
 * - The metadata log (<data>/remote/bridge.log) holds method names, ids and timings: never prompt text,
 *   tool input, tokens or keys.
 */

import { appendFileSync, mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
// The page ships inside the binary as text (".txt" so Bun treats it as a string, not an HTML bundle).
import page from "./web/page.html.txt" with { type: "text" };
import { openCodeServeSupported, readVersion, remoteClaudeEnv, remoteOpenCodeEnv, type RemoteBackend } from "./agents";
import { AcpDriver } from "./drivers/acp";
import { ClaudeDriver, type PermHub, type PermissionAsk } from "./drivers/claude";
import { ClaudeHookSession } from "./drivers/claude-hooks";
import { OpenCodeServeDriver, OpenCodeServer } from "./drivers/opencode-serve";
import { assertLoopbackBind, BRIDGE_HOST, checkCall, hostHeaderAllowed, originAllowed, remoteOptionAllowed, tokenEquals, type Params } from "./policy";
import { ProcessSet, randomToken } from "./proc";
import { collectChanges, projectDiff, requestWritePaths, toolWritePath } from "./changes";
import { historyDir, loadSessions, saveSession } from "./history";
import { RelayHost, type PairingStatus, type RelayStatus } from "./relay-host";
import { ensurePrivateDir, hookToken, insideProjects, projectTrust, remotePaths, removeFiles, writePrivateFile, type ProjectTrust, type RemoteProject } from "./state";
import { noWrap, obj, parseJson, type AgentKind, type BridgeEvent, type Driver, type PermissionOption, type SessionOrigin, type SessionState, type SessionSummary, type Wire, type WrapArgv } from "./types";

export type OpenCodeDriverKind = "serve" | "acp";
export type { SessionSummary };

export type BridgeOptions = {
  /** The Manthan data folder; the bridge's files go in <stateDir>/remote. */
  stateDir: string;
  /** Must be 127.0.0.1. Anything else is refused (there is no way to open the bridge to a network). */
  host?: string;
  /** 0 or absent: a random free port. */
  port?: number;
  backend: RemoteBackend;
  projects: RemoteProject[];
  /** Environment the agents start from (the person's own, so their login and tools work; tests isolate it). */
  agentBaseEnv: Record<string, string | undefined>;
  exes: { claude?: string | null; opencode?: string | null };
  /** Versions, when already known (otherwise `<exe> --version`). */
  versions?: { claude?: string | null; opencode?: string | null };
  opencodeDriver?: OpenCodeDriverKind;
  /** Claude Code driver and hooks (EXPERIMENTAL): only when the owner turned it on. */
  claudeEnabled?: boolean;
  maxAgentProcesses?: number;
  /** argv that starts the MCP permission server (`manthan remote permission-mcp`). */
  permServerArgv: string[];
  wrap?: WrapArgv;
  /** How long a terminal Claude Code permission request waits for the page before the terminal asks. */
  hookWaitMs?: number;
  /** Environment for the version pin escape hatch. */
  env?: NodeJS.ProcessEnv;
  /** Keep per-session agent transcripts (wire shapes, no keys) in this folder. Off by default. */
  transcriptDir?: string;
  /** Session history in <data>/remote/sessions (owner-only). Default on; false keeps nothing after stop. */
  history?: boolean;
  /**
   * Phone access through Manthan (M2): the end-to-end encrypted relay. Absent: local only (M1). The key is the
   * member API key `manthan connect` saved; the install identity proves this Mac is the fleet row's installation.
   */
  relay?: { origin: string; apiKey: string; machineId: string; install: { installId: string; secret: string }; notify?: (line: string) => void };
  /** Whether a session may start in a project (default: the owner's trust records in <stateDir>/remote). */
  projectTrust?: (p: RemoteProject) => ProjectTrust;
};

/** What the transport knows about the caller of one request (the relay's re-authentication flag). */
export type RequestContext = { reauthRequired?: boolean };

/** Requests that start or steer an agent: refused while the phone's sign-in needs renewing. */
function needsFreshSignIn(method: string, p: Params, options: PermissionOption[] | undefined): boolean {
  if (method === "session/new" || method === "session/prompt" || method === "session/resume") return true;
  if (method === "session/permission_reply") {
    const opt = options?.find((x) => x.optionId === p.optionId);
    return opt?.kind !== "reject_once"; // Deny stays possible; anything else needs a fresh sign-in
  }
  return false;
}


export type BridgeHandle = {
  url: string;
  port: number;
  token: string;
  tokenFile: string;
  opencodeServerUrl: string | null;
  stop(): Promise<void>;
  /** Every process the bridge started that is still running. */
  pids(): number[];
  /** Phone access (M2): null when the bridge runs local only. */
  relay: RelayHost | null;
  /** A client that is not a local WebSocket (the relay's end-to-end channel): same frames, same allow-list. */
  addClient(send: (frame: string) => void): { handle(text: string, ctx?: RequestContext): Promise<void>; close(): void };
};

type EventRec = { seq: number; at: number; event: BridgeEvent };
type Session = {
  id: string;
  agent: AgentKind;
  origin: SessionOrigin;
  project: RemoteProject | null;
  label: string;
  driver?: Driver;
  state: string;
  agentSessionId?: string;
  seq: number;
  events: EventRec[];
  pendingPerms: Map<string, PermissionOption[]>;
  created: number;
  canPrompt: boolean;
  /** Terminal Claude Code session: the launch tag its hooks carry. */
  hookTag?: string;
  /** Project-relative paths the agent's own write or edit tools touched (changes view). */
  touched: Set<string>;
  /** Paths named by approval requests still open, added to `touched` when approved. */
  askedPaths: Map<string, string[]>;
  lastChanges?: import("../../shared/remote-protocol").ChangedFile[];
  updated: number;
  restored?: boolean;
};

type WsData = { authed: boolean };
/** Anything that receives the bridge's broadcasts: a local page WebSocket or a relay channel. */
type Client = { send(frame: string): unknown; close?(code?: number, reason?: string): unknown };

const RING = 2000;
const MAX_FRAME = 1 << 20;
const HOOK_TAG = /^[A-Za-z0-9_-]{8,64}$/;

export class BridgeError extends Error {}

export async function startBridge(o: BridgeOptions): Promise<BridgeHandle> {
  const host = o.host ?? BRIDGE_HOST;
  assertLoopbackBind(host);
  const paths = remotePaths(o.stateDir);
  ensurePrivateDir(paths.dir);
  ensurePrivateDir(paths.runDir);
  const wrap = o.wrap ?? noWrap;
  const env = o.env ?? process.env;
  const procs = new ProcessSet();
  const TOKEN = randomToken(32);
  const PERM_TOKEN = randomToken(32);
  const opencodeDriver: OpenCodeDriverKind = o.opencodeDriver ?? "serve";
  const claudeEnabled = !!o.claudeEnabled;
  const maxProcs = o.maxAgentProcesses ?? 3;
  const hookWaitMs = o.hookWaitMs ?? 120_000;
  const versions = {
    claude: o.versions?.claude !== undefined ? o.versions.claude : o.exes.claude ? readVersion(o.exes.claude) : null,
    opencode: o.versions?.opencode !== undefined ? o.versions.opencode : o.exes.opencode ? readVersion(o.exes.opencode) : null,
  };
  const opencodeReason = !o.exes.opencode
    ? "not installed"
    : opencodeDriver === "serve" && !openCodeServeSupported(versions.opencode, env)
      ? `version ${versions.opencode ?? "unknown"} is not one the OpenCode server driver supports; use --opencode-driver acp`
      : opencodeDriver === "acp" && !(versions.opencode ?? "").startsWith("2.")
        ? `version ${versions.opencode ?? "unknown"}: the ACP driver needs OpenCode 2`
        : null;
  const claudeReason = !claudeEnabled ? "experimental, off (MANTHAN_REMOTE_CLAUDE=1 turns it on)" : !o.exes.claude ? "not installed" : null;

  const log = (m: Record<string, unknown>) => {
    try {
      appendFileSync(paths.log, JSON.stringify({ t: new Date().toISOString(), ...m }) + "\n", { mode: 0o600 });
    } catch {
      /* logging never breaks the bridge */
    }
  };

  const sessions = new Map<string, Session>();
  const hookSessions = new Map<string, string>();
  const discovering = new Set<string>();
  let nextSession = 1;
  const clients = new Set<Client>();
  const permHandlers = new Map<string, PermissionAsk>();
  let ocServer: OpenCodeServer | null = null;
  let relay: RelayHost | null = null;

  function broadcast(frame: unknown) {
    const s = JSON.stringify(frame);
    for (const ws of clients) ws.send(s);
  }

  function summary(s: Session): SessionSummary {
    return {
      sessionId: s.id,
      agent: s.agent,
      origin: s.origin,
      projectId: s.project?.id ?? null,
      label: s.label,
      state: s.state,
      canPrompt: s.canPrompt,
      agentSessionId: s.agentSessionId,
      lastSeq: s.seq,
      pendingPermissions: [...s.pendingPerms.keys()],
      created: s.created,
      updated: s.updated,
      ...(s.restored ? { restored: true } : {}),
    };
  }

  // Session history on this Mac (history.ts): owner-only files, written shortly after changes.
  const historyPath = historyDir(paths.dir);
  const keepHistory = o.history !== false;
  const dirty = new Set<string>();
  let flushTimer: ReturnType<typeof setTimeout> | null = null;
  function persistNow(s: Session) {
    if (!keepHistory || s.origin !== "bridge") return;
    try {
      saveSession(historyPath, { v: 1, id: s.id, agent: s.agent, origin: s.origin, projectId: s.project?.id ?? null, label: s.label, agentSessionId: s.agentSessionId, created: s.created, updated: s.updated, events: s.events, touched: [...s.touched] });
    } catch (e) {
      log({ history: "write failed", error: e instanceof Error ? e.message.slice(0, 120) : "error" });
    }
  }
  function persistSoon(s: Session) {
    if (!keepHistory) return;
    dirty.add(s.id);
    if (flushTimer) return;
    flushTimer = setTimeout(() => {
      flushTimer = null;
      for (const id of dirty) {
        const x = sessions.get(id);
        if (x) persistNow(x);
      }
      dirty.clear();
    }, 1000);
    flushTimer.unref?.();
  }

  // Earlier runs' sessions come back as ended, with their transcript; Resume continues the agent's own session.
  if (keepHistory) {
    for (const h of loadSessions(historyPath)) {
      const n = Number(h.id.slice(1));
      if (Number.isFinite(n) && n >= nextSession) nextSession = n + 1;
      const project = h.projectId ? (o.projects.find((x) => x.id === h.projectId) ?? null) : null;
      const seq = h.events.length ? h.events[h.events.length - 1]!.seq : 0;
      sessions.set(h.id, {
        id: h.id, agent: h.agent, origin: h.origin, project, label: h.label, state: "ended", agentSessionId: h.agentSessionId,
        seq, events: h.events, pendingPerms: new Map(), created: h.created, canPrompt: true, touched: new Set(h.touched), askedPaths: new Map(), updated: h.updated, restored: true,
      });
    }
  }

  function publish(s: Session, event: BridgeEvent) {
    const rec = { seq: ++s.seq, at: Date.now(), event };
    s.events.push(rec);
    if (s.events.length > RING) s.events.shift();
    if (event.kind === "status") {
      s.state = event.state;
      if (event.agentSessionId) s.agentSessionId = event.agentSessionId;
    }
    if (event.kind === "permission_request") s.pendingPerms.set(event.requestId, event.options);
    if (event.kind === "permission_resolved") s.pendingPerms.delete(event.requestId);
    if (event.kind === "turn_end") s.pendingPerms.clear();
    if (event.kind === "permission_request") s.askedPaths.set(event.requestId, requestWritePaths(event.input, s.project?.path ?? null));
    if (event.kind === "permission_resolved") {
      const asked = s.askedPaths.get(event.requestId);
      s.askedPaths.delete(event.requestId);
      if (asked && !/reject|deny|cancel/i.test(event.outcome)) for (const p of asked) s.touched.add(p);
    }
    if (event.kind === "tool_call" && event.status !== "failed") {
      const path = toolWritePath(event.toolKind === "edit" ? "edit" : event.title, event.input, s.project?.path ?? null);
      if (path) s.touched.add(path);
    }
    s.updated = rec.at;
    persistSoon(s);
    broadcast({ type: "event", sessionId: s.id, seq: rec.seq, at: rec.at, event });
    if (event.kind !== "message_chunk") log({ session: s.id, seq: rec.seq, kind: event.kind, state: event.kind === "status" ? event.state : undefined });
  }

  function newSession(agent: AgentKind, origin: SessionOrigin, project: RemoteProject | null, label: string, canPrompt: boolean): Session {
    const s: Session = { id: `s${nextSession++}`, agent, origin, project, label, state: "starting", seq: 0, events: [], pendingPerms: new Map(), created: Date.now(), canPrompt, touched: new Set(), askedPaths: new Map(), updated: Date.now() };
    sessions.set(s.id, s);
    return s;
  }

  function attachDriver(s: Session, d: Driver) {
    s.driver = d;
    s.canPrompt = d.canPrompt;
    d.onEvent((e) => {
      if (s.driver === d) publish(s, e);
    });
  }

  function liveAgentProcesses(): number {
    let n = ocServer?.proc && ocServer.proc.exitCode === null ? 1 : 0;
    for (const s of sessions.values()) if (s.driver) n += s.driver.pids().length;
    return n;
  }

  const hub: PermHub = {
    url: "",
    token: PERM_TOKEN,
    register: (tag, ask) => void permHandlers.set(tag, ask),
    unregister: (tag) => void permHandlers.delete(tag),
  };

  const transcript = (s: Session) => (o.transcriptDir ? join(o.transcriptDir, `${s.id}-${s.agent}.jsonl`) : undefined);

  async function ensureOpenCodeServer(): Promise<OpenCodeServer> {
    if (ocServer) return ocServer;
    if (!o.exes.opencode) throw new BridgeError("agent_not_installed");
    const server = new OpenCodeServer({
      exe: o.exes.opencode,
      cwd: o.projects[0]?.path ?? o.stateDir,
      env: remoteOpenCodeEnv(o.backend, o.agentBaseEnv),
      procs,
      wrap,
    });
    await server.start();
    ocServer = server;
    writePrivateFile(paths.opencodeServer, JSON.stringify({ url: server.url, password: server.password, pid: process.pid, model: o.backend.model.id }) + "\n");
    // Terminal sessions (`manthan launch opencode --remote`) appear as soon as they do anything.
    server.onActivity(
      (sid) => discovering.has(sid) || [...sessions.values()].some((s) => s.agent === "opencode" && s.agentSessionId === sid && s.driver),
      (sid) => void discoverOpenCodeSession(sid),
    );
    return server;
  }

  async function discoverOpenCodeSession(sid: string) {
    if (!ocServer || discovering.has(sid)) return;
    discovering.add(sid);
    try {
      const existing = [...sessions.values()].find((s) => s.agent === "opencode" && s.agentSessionId === sid);
      const s = existing ?? newSession("opencode", "terminal", null, "terminal session", true);
      const d = new OpenCodeServeDriver(ocServer, { cwd: "" });
      attachDriver(s, d);
      await d.start({ resumeId: sid });
      broadcast({ type: "session", session: summary(s) });
      log({ discovered: s.id, agent: "opencode" });
    } catch (e) {
      log({ discoverFailed: true, error: e instanceof Error ? e.message : String(e) });
    } finally {
      discovering.delete(sid);
    }
  }

  async function makeDriver(s: Session): Promise<Driver> {
    const cwd = s.project!.path;
    if (s.agent === "claude") {
      return new ClaudeDriver({
        exe: o.exes.claude!,
        cwd,
        env: remoteClaudeEnv(o.backend, o.agentBaseEnv),
        procs,
        hub,
        permServerArgv: o.permServerArgv,
        runDir: paths.runDir,
        wrap,
        transcript: transcript(s),
      });
    }
    if (opencodeDriver === "acp") {
      return new AcpDriver({ agent: "opencode", argv: [o.exes.opencode!, "acp"], cwd, env: remoteOpenCodeEnv(o.backend, o.agentBaseEnv), procs, wrap, transcript: transcript(s) });
    }
    return new OpenCodeServeDriver(await ensureOpenCodeServer(), { cwd });
  }

  function needsNewProcess(agent: AgentKind): boolean {
    return agent === "claude" || opencodeDriver === "acp" || !ocServer;
  }

  async function startDriver(s: Session, resumeId?: string) {
    const d = await makeDriver(s);
    attachDriver(s, d);
    try {
      await d.start({ resumeId });
    } catch (e) {
      await d.close().catch(() => {});
      publish(s, { kind: "error", message: e instanceof Error ? e.message : String(e) });
      publish(s, { kind: "status", state: "ended", agentSessionId: s.agentSessionId, detail: "start failed" });
      s.driver = undefined;
      throw new BridgeError("agent_start_failed");
    }
  }

  function agentUsable(agent: AgentKind): string | null {
    return agent === "claude" ? claudeReason : opencodeReason;
  }

  const trustOf = o.projectTrust ?? ((p: RemoteProject) => projectTrust(paths, p));

  /** Refuses a start in a folder whose own agent settings the owner has not trusted (or that changed since). */
  function assertTrusted(project: RemoteProject): void {
    const t = trustOf(project);
    if (t.state !== "untrusted") return;
    throw new BridgeError(t.reason === "changed" ? "project_untrusted: its agent settings changed since you trusted it; run `manthan remote projects trust <folder>` on the Mac" : t.reason === "unverifiable" ? "project_untrusted: its agent settings cannot be checked" : "project_untrusted: it has its own agent settings; run `manthan remote projects trust <folder>` on the Mac");
  }

  function get(p: Params): Session {
    const s = sessions.get(String(p.sessionId));
    if (!s) throw new BridgeError("unknown_session");
    return s;
  }

  async function rpc(method: string, p: Params): Promise<unknown> {
    switch (method) {
      case "machine/info":
        return {
          bridge: "manthan-remote",
          protocol: 1,
          model: o.backend.model.id,
          agents: {
            opencode: { installed: !!o.exes.opencode, version: versions.opencode, driver: opencodeDriver, usable: !opencodeReason, reason: opencodeReason },
            claude: { installed: !!o.exes.claude, version: versions.claude, enabled: claudeEnabled, experimental: true, usable: !claudeReason, reason: claudeReason },
          },
          maxAgentProcesses: maxProcs,
          liveAgentProcesses: liveAgentProcesses(),
        };
      case "project/list":
        return o.projects.map((p) => {
          const t = trustOf(p);
          return t.state === "clean"
            ? { id: p.id, label: p.label, trust: "clean" }
            : { id: p.id, label: p.label, trust: t.state, settings: t.files.slice(0, 30), settingsCount: t.files.length, ...(t.state === "untrusted" ? { reason: t.reason } : {}) };
        });
      case "session/list":
        return [...sessions.values()].map(summary);
      case "session/new": {
        const agent = p.agent as AgentKind;
        const project = o.projects.find((x) => x.id === p.projectId);
        if (!project) throw new BridgeError("unknown_project");
        assertTrusted(project);
        const why = agentUsable(agent);
        if (why) throw new BridgeError(agent === "claude" && !claudeEnabled ? "claude_experimental_off" : `agent_unavailable: ${why}`);
        if (needsNewProcess(agent) && liveAgentProcesses() >= maxProcs) throw new BridgeError("capacity");
        const s = newSession(agent, "bridge", project, project.label, true);
        await startDriver(s);
        return summary(s);
      }
      case "session/attach": {
        const s = get(p);
        const since = Number(p.sinceSeq || 0);
        const first = s.events[0];
        return { ...summary(s), events: s.events.filter((e) => e.seq > since), truncated: !!first && first.seq > since + 1 };
      }
      case "session/prompt": {
        const s = get(p);
        if (!s.driver || s.state === "ended") throw new BridgeError("session_ended");
        if (!s.driver.canPrompt) throw new BridgeError("terminal_session_prompt_unsupported");
        await s.driver.prompt(String(p.text)); // verbatim: never edited, prefixed or appended
        return { accepted: true };
      }
      case "session/cancel": {
        const s = get(p);
        if (!s.driver) return { cancelled: false };
        if (!s.driver.canPrompt) throw new BridgeError("terminal_session_cancel_unsupported");
        await s.driver.cancel();
        return { cancelled: true };
      }
      case "session/permission_reply": {
        const s = get(p);
        const options = s.pendingPerms.get(String(p.requestId));
        if (!options) throw new BridgeError("unknown_or_stale_request");
        const opt = options.find((x) => x.optionId === p.optionId);
        if (!opt) throw new BridgeError("unknown_option");
        if (!remoteOptionAllowed(opt.kind)) throw new BridgeError("option_not_allowed_remotely");
        if (!s.driver?.replyPermission(String(p.requestId), opt.optionId)) throw new BridgeError("unknown_or_stale_request");
        return { replied: opt.optionId };
      }
      case "session/resume": {
        const s = get(p);
        if (s.driver && s.state !== "ended") throw new BridgeError("session_running");
        if (!s.agentSessionId) throw new BridgeError("nothing_to_resume");
        if (s.agent === "claude" && s.origin === "terminal") {
          // Continue a finished terminal session from the page: a bridge Claude Code process resumes it,
          // only in one of the owner's projects. Never two writers: the terminal session has ended.
          const cwd = s.driver instanceof ClaudeHookSession ? s.driver.cwd : undefined;
          const proj = cwd ? insideProjects(o.projects, cwd) : null;
          if (!proj) throw new BridgeError("project_not_allowed");
          assertTrusted(proj);
          s.project = proj;
          s.origin = "bridge";
          s.label = proj.label;
        }
        if (s.agent === "opencode" && s.origin === "terminal") {
          if (!ocServer) throw new BridgeError("session_ended");
          const d = new OpenCodeServeDriver(ocServer, { cwd: "" });
          attachDriver(s, d);
          await d.start({ resumeId: s.agentSessionId });
          return summary(s);
        }
        const why = agentUsable(s.agent);
        if (why) throw new BridgeError(`agent_unavailable: ${why}`);
        // A session from an earlier run resumes only in a project the owner still offers.
        if (s.origin === "bridge" && !s.project) throw new BridgeError("project_not_allowed");
        if (s.project) assertTrusted(s.project);
        if (needsNewProcess(s.agent) && liveAgentProcesses() >= maxProcs) throw new BridgeError("capacity");
        await startDriver(s, s.agentSessionId);
        return summary(s);
      }
      case "session/changes": {
        const s = get(p);
        const r = await collectChanges(s.project?.path ?? null, [...s.touched]);
        s.lastChanges = r.files;
        return { sessionId: s.id, ...r };
      }
      case "session/diff": {
        const s = get(p);
        if (!s.project) throw new BridgeError("no_project");
        const entry = typeof p.entry === "number" ? p.entry : null;
        // An entry is a number from this session's last session/changes list: the client never names a path.
        const list = s.lastChanges ?? (await collectChanges(s.project.path, [...s.touched])).files;
        const file = entry === null ? null : list.find((f) => f.entry === entry);
        if (entry !== null && !file) throw new BridgeError("unknown_entry");
        const r = await projectDiff(s.project.path, file ?? null);
        return { sessionId: s.id, entry, path: file?.path ?? null, ...r };
      }
      case "session/close": {
        const s = get(p);
        const d = s.driver;
        s.driver = undefined;
        await d?.close();
        publish(s, { kind: "status", state: "ended", agentSessionId: s.agentSessionId, detail: "closed" });
        if (s.hookTag) hookSessions.delete(s.hookTag);
        return summary(s);
      }
    }
    throw new BridgeError("method_not_allowed");
  }

  async function handleRpc(msg: unknown, ctx: RequestContext = {}): Promise<string> {
    const m = obj(msg);
    const t0 = performance.now();
    const chk = checkCall(m.method, m.params);
    const id = m.id ?? null;
    if (!chk.ok) {
      log({ rpc: String(m.method).slice(0, 60), refused: chk.error });
      return JSON.stringify({ id, error: chk.error });
    }
    const params = obj(m.params);
    if (ctx.reauthRequired) {
      const s = sessions.get(String(params.sessionId));
      if (needsFreshSignIn(String(m.method), params, s?.pendingPerms.get(String(params.requestId)))) {
        log({ rpc: m.method, refused: "reauth_required" });
        return JSON.stringify({ id, error: "reauth_required: sign in again on the phone to start, prompt or approve" });
      }
    }
    try {
      const result = await rpc(String(m.method), params);
      log({ rpc: m.method, session: params.sessionId, ms: Math.round(performance.now() - t0) });
      return JSON.stringify({ id, result });
    } catch (e) {
      const error = e instanceof BridgeError ? e.message : e instanceof Error ? e.message.slice(0, 200) : "error";
      log({ rpc: m.method, session: params.sessionId, error });
      return JSON.stringify({ id, error });
    }
  }

  async function handleClaudeHook(tag: string, body: Wire): Promise<Wire> {
    let sid = hookSessions.get(tag);
    let s = sid ? sessions.get(sid) : undefined;
    if (!s || !(s.driver instanceof ClaudeHookSession)) {
      s = newSession("claude", "terminal", null, "terminal session", false);
      s.hookTag = tag;
      const d = new ClaudeHookSession(hookWaitMs);
      attachDriver(s, d);
      hookSessions.set(tag, s.id);
      sid = s.id;
      broadcast({ type: "session", session: summary(s) });
      log({ discovered: s.id, agent: "claude" });
    }
    const d = s.driver as ClaudeHookSession;
    const out = await d.onHook(body);
    if (d.cwd && !s.project) {
      const proj = insideProjects(o.projects, d.cwd);
      if (proj) s.label = `${proj.label} (terminal)`;
    }
    return out;
  }

  async function control(method: string, path: string, body: Wire): Promise<[unknown, number]> {
    if (!relay) return [{ error: "phone access is off (manthan remote --local-only, or this Mac is not connected)" }, 409];
    if (method === "GET" && path === "/control/relay") return [{ status: relay.status() satisfies RelayStatus }, 200];
    if (method === "POST" && path === "/control/pair") return [relay.openPairing(), 200];
    const m = path.match(/^\/control\/pair\/([0-9a-f]{12})(\/confirm)?$/);
    if (m && method === "GET" && !m[2]) {
      const st: PairingStatus | null = relay.pairingStatus(m[1]!);
      return st ? [st, 200] : [{ error: "unknown pairing" }, 404];
    }
    if (m && method === "POST" && m[2]) {
      const st = await relay.confirmPairing(m[1]!, body.accept === true);
      return st ? [st, 200] : [{ error: "unknown pairing" }, 404];
    }
    if (method === "GET" && path === "/control/devices") return [{ devices: relay.devices().map(({ deviceId, label, pairedAt }) => ({ deviceId, label, pairedAt })) }, 200];
    const r = path.match(/^\/control\/devices\/(d_[A-Za-z0-9_-]{8,40})\/revoke$/);
    if (r && method === "POST") return [{ revoked: relay.revokeDevice(r[1]!) }, 200];
    return [{ error: "not found" }, 404];
  }

  function addClient(send: (frame: string) => void): { handle(text: string, ctx?: RequestContext): Promise<void>; close(): void } {
    const c: Client = { send };
    clients.add(c);
    return {
      handle: async (text: string, ctx?: RequestContext) => {
        const msg = parseJson(text);
        // Same allow-list and handler as the local page (policy.ts checkCall inside handleRpc).
        send(msg ? await handleRpc(msg, ctx) : JSON.stringify({ id: null, error: "bad_frame" }));
      },
      close: () => void clients.delete(c),
    };
  }

  const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

  const server = Bun.serve<WsData, never>({
    hostname: host,
    port: o.port ?? 0,
    idleTimeout: 0,
    maxRequestBodySize: MAX_FRAME,
    async fetch(req, srv) {
      const url = new URL(req.url);
      if (!hostHeaderAllowed(req.headers.get("host"))) return new Response("forbidden host", { status: 403 });
      if (url.pathname === "/" && req.method === "GET") {
        return new Response(page, {
          headers: {
            "content-type": "text/html; charset=utf-8",
            "cache-control": "no-store",
            "content-security-policy": `default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src ws://127.0.0.1:${srv.port} ws://localhost:${srv.port}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
            "referrer-policy": "no-referrer",
            "x-frame-options": "DENY",
          },
        });
      }
      if (url.pathname === "/ws") {
        if (!originAllowed(req.headers.get("origin"), srv.port ?? 0)) return new Response("forbidden origin", { status: 403 });
        if (srv.upgrade(req, { data: { authed: false } })) return undefined;
        return new Response("upgrade required", { status: 426 });
      }
      if (url.pathname === "/rpc" && req.method === "POST") {
        const auth = req.headers.get("authorization") || "";
        if (!tokenEquals(auth.replace(/^Bearer /, ""), TOKEN)) return json({ error: "unauthorized" }, 401);
        return new Response(await handleRpc(await req.json().catch(() => null)), { headers: { "content-type": "application/json" } });
      }
      if (url.pathname === "/perm" && req.method === "POST") {
        // The MCP permission server of a bridge Claude Code session (long-poll until the person answers).
        if (!tokenEquals((req.headers.get("authorization") || "").replace(/^Bearer /, ""), PERM_TOKEN)) return json({ error: "unauthorized" }, 401);
        const body = obj(await req.json().catch(() => null));
        const ask = permHandlers.get(String(body.session_tag || ""));
        if (!ask) return json({ behavior: "deny", message: "Unknown Manthan Remote session" });
        const d = await ask(String(body.tool_name || "tool"), body.input);
        return json(d.allow ? { behavior: "allow" } : { behavior: "deny", message: d.message || "Denied from Manthan Remote" });
      }
      if (url.pathname.startsWith("/control/")) {
        // Owner-only controls for `manthan remote pair|devices` on this Mac. Never reachable through the relay
        // (a phone only reaches handleRpc, whose allow-list has no pairing or device method).
        if (!tokenEquals((req.headers.get("authorization") || "").replace(/^Bearer /, ""), TOKEN)) return json({ error: "unauthorized" }, 401);
        return json(...(await control(req.method, url.pathname, obj(await req.json().catch(() => null)))));
      }
      if (url.pathname.startsWith("/hook/claude/") && req.method === "POST") {
        const tag = url.pathname.slice("/hook/claude/".length);
        if (!claudeEnabled || !HOOK_TAG.test(tag)) return json({ error: "not found" }, 404);
        if (!tokenEquals((req.headers.get("authorization") || "").replace(/^Bearer /, ""), hookToken(TOKEN, tag))) return json({ error: "unauthorized" }, 401);
        const body = obj(await req.json().catch(() => null));
        return json(await handleClaudeHook(tag, body));
      }
      return new Response("not found", { status: 404 });
    },
    websocket: {
      maxPayloadLength: MAX_FRAME,
      open(ws) {
        setTimeout(() => {
          if (!ws.data.authed) ws.close(4401, "auth timeout");
        }, 5000);
      },
      async message(ws, raw) {
        const msg = parseJson(String(raw));
        if (!msg) {
          ws.close(4400, "bad frame");
          return;
        }
        if (!ws.data.authed) {
          if (msg.type === "auth" && tokenEquals(msg.token, TOKEN)) {
            ws.data.authed = true;
            clients.add(ws);
            ws.send(JSON.stringify({ type: "auth_ok" }));
          } else {
            log({ ws: "auth_refused" });
            ws.close(4401, "unauthorized");
          }
          return;
        }
        ws.send(await handleRpc(msg));
      },
      close(ws) {
        clients.delete(ws);
      },
    },
  });

  const port = server.port ?? 0;
  const url = `http://${BRIDGE_HOST}:${port}`;
  hub.url = url;
  writePrivateFile(paths.token, TOKEN);
  writePrivateFile(paths.bridge, JSON.stringify({ pid: process.pid, port, url, startedAt: new Date().toISOString(), claude: claudeEnabled, opencodeDriver, hookWaitSec: Math.round(hookWaitMs / 1000) }) + "\n");
  log({ started: true, port, opencodeDriver, claude: claudeEnabled, projects: o.projects.length, phone: !!o.relay });
  if (o.relay) {
    relay = new RelayHost({
      origin: o.relay.origin,
      apiKey: o.relay.apiKey,
      machineId: o.relay.machineId,
      install: o.relay.install,
      hostKeyPath: join(paths.dir, "host-key.json"),
      devicesPath: join(paths.dir, "devices.json"),
      bridge: { addClient },
      log: (m) => log({ relay: true, ...m }),
      notify: o.relay.notify,
    });
    await relay.start();
  }

  // The bridge's shared OpenCode server starts now, so `manthan launch opencode --remote` can join it.
  if (opencodeDriver === "serve" && !opencodeReason) {
    try {
      await ensureOpenCodeServer();
    } catch (e) {
      log({ opencodeServer: "failed", error: e instanceof Error ? e.message.slice(0, 200) : String(e) });
    }
  }

  let stopped = false;
  async function stop() {
    if (stopped) return;
    stopped = true;
    if (flushTimer) clearTimeout(flushTimer);
    for (const s of sessions.values()) persistNow(s);
    for (const s of sessions.values()) {
      const d = s.driver;
      s.driver = undefined;
      await d?.close().catch(() => {});
    }
    await ocServer?.stop().catch(() => {});
    await relay?.stop();
    for (const c of clients) c.close?.(1001, "bridge stopped");
    server.stop(true);
    procs.killAll("SIGTERM");
    await procs.waitAll(3000);
    procs.killAll("SIGKILL");
    removeFiles(paths.token, paths.bridge, paths.opencodeServer);
    rmSync(paths.runDir, { recursive: true, force: true });
    mkdirSync(paths.runDir, { recursive: true, mode: 0o700 });
    log({ stopped: true });
  }

  const currentServer = (): OpenCodeServer | null => ocServer;
  return { url, port, token: TOKEN, tokenFile: paths.token, opencodeServerUrl: currentServer()?.url ?? null, stop, pids: () => procs.pids(), relay, addClient };
}
