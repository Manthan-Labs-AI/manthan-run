/**
 * Manthan Remote protocol: the typed messages between a remote client (the phone page today; a chat adapter such
 * as Slack or Discord later) and the bridge on the owner's Mac, independent of any UI and of how bytes travel.
 *
 * Layers:
 *   transport   RemoteTransport: carries ServerFrame in and RpcRequest out. Implementations: the end-to-end
 *               encrypted relay connection (shared/remote-phone.ts) and the local loopback page (M1).
 *   client      RemoteClient: typed calls (one method per allow-listed bridge method), session and event streams,
 *               catch-up by sequence number after a reconnect.
 *   UI          shared/remote-ui.ts (or an adapter) uses only RemoteClient.
 *
 * The bridge enforces the same allow-list whatever the transport (scripts/remote/policy.ts checkCall); this file
 * only describes it. No imports: runs in Bun and in the browser.
 */

export const REMOTE_PROTOCOL_VERSION = 2;

/**
 * Manthan Remote is off for every workspace unless org.remote.control is granted to the caller's role explicitly
 * (no default role holds it). Every Remote route and socket refuses a caller without it with this one message and
 * code; `manthan remote` prints the same message.
 */
export const REMOTE_NOT_ENABLED_CODE = "remote_not_enabled";
export const REMOTE_NOT_ENABLED_MESSAGE = "Remote is not enabled for this workspace.";

// ------------------------------------------------------------------------------------------------
// Events (ACP-shaped) and sessions
// ------------------------------------------------------------------------------------------------

export type PermissionOptionKind = "allow_once" | "allow_always" | "reject_once" | "reject_always";
export type PermissionOption = { optionId: string; name: string; kind: PermissionOptionKind };
export type SessionState = "starting" | "ready" | "running" | "idle" | "ended";
export type AgentKind = "claude" | "opencode";
/** Where a session came from: started from a remote page, or a terminal session launched with --remote. */
export type SessionOrigin = "bridge" | "terminal";

export type BridgeEvent =
  | { kind: "status"; state: SessionState; agentSessionId?: string; detail?: string }
  | { kind: "message_chunk"; text: string; replay?: boolean }
  | { kind: "user_message"; text: string; replay?: boolean }
  | { kind: "tool_call"; toolCallId: string; title: string; toolKind?: string; input?: unknown; status?: string; replay?: boolean }
  | { kind: "tool_call_update"; toolCallId: string; status: string; output?: string; replay?: boolean }
  | { kind: "permission_request"; requestId: string; toolName: string; input: unknown; options: PermissionOption[] }
  | { kind: "permission_resolved"; requestId: string; outcome: string }
  | { kind: "turn_end"; stopReason: string; isError?: boolean }
  | { kind: "error"; message: string };

/**
 * One of the owner's projects as a remote client sees it. trust: "clean" (no agent settings of its own), "trusted"
 * (the owner trusted its settings on the Mac) or "untrusted" (sessions refused; settings lists what it found).
 */
export type RemoteProjectInfo = {
  id: string;
  label: string;
  trust?: "clean" | "trusted" | "untrusted";
  settings?: string[];
  settingsCount?: number;
  reason?: "not_trusted" | "changed" | "unverifiable";
};

export type SessionSummary = {
  sessionId: string;
  agent: AgentKind;
  origin: SessionOrigin;
  projectId: string | null;
  label: string;
  state: SessionState | string;
  canPrompt: boolean;
  agentSessionId?: string;
  lastSeq: number;
  pendingPermissions: string[];
  created: number;
  /** Restored from the Mac's session history after `manthan remote` restarted (Resume continues it). */
  restored?: boolean;
  /** Last activity (ms epoch). */
  updated?: number;
};

export type EventRecord = { seq: number; at: number; event: BridgeEvent };

export type AgentInfo = { installed: boolean; version: string | null; driver?: string; usable: boolean; reason: string | null; enabled?: boolean; experimental?: boolean };
export type MachineInfo = {
  bridge: string;
  protocol: number;
  model: string;
  agents: { opencode: AgentInfo; claude: AgentInfo };
  maxAgentProcesses: number;
  liveAgentProcesses: number;
};

/** A file the session changed: from the agent's own tool calls, and from `git status` of the project. */
export type ChangedFile = { entry: number; path: string; source: "agent" | "git" | "both"; status: string; added?: number; removed?: number };
export type SessionChanges = { sessionId: string; git: boolean; files: ChangedFile[]; truncated: boolean };
export type SessionDiff = { sessionId: string; entry: number | null; path: string | null; diff: string; truncated: boolean };

// ------------------------------------------------------------------------------------------------
// Methods: the allow-list (policy.ts ALLOWED_METHODS must equal REMOTE_METHODS; a test checks it)
// ------------------------------------------------------------------------------------------------

export type RemoteMethods = {
  "machine/info": { params: Record<string, never>; result: MachineInfo };
  "project/list": { params: Record<string, never>; result: RemoteProjectInfo[] };
  "session/list": { params: Record<string, never>; result: SessionSummary[] };
  "session/new": { params: { agent: AgentKind; projectId: string }; result: SessionSummary };
  "session/attach": { params: { sessionId: string; sinceSeq?: number }; result: SessionSummary & { events: EventRecord[]; truncated: boolean } };
  "session/prompt": { params: { sessionId: string; text: string }; result: { accepted: boolean } };
  "session/cancel": { params: { sessionId: string }; result: { cancelled: boolean } };
  "session/permission_reply": { params: { sessionId: string; requestId: string; optionId: string }; result: { replied: string } };
  "session/resume": { params: { sessionId: string }; result: SessionSummary };
  "session/close": { params: { sessionId: string }; result: SessionSummary };
  /** Read-only: files the session changed (agent tool calls plus `git status` of its project). */
  "session/changes": { params: { sessionId: string }; result: SessionChanges };
  /** Read-only: `git diff` of the project, or of one entry of session/changes (picked by number, never by path). */
  "session/diff": { params: { sessionId: string; entry?: number }; result: SessionDiff };
};

export type RemoteMethod = keyof RemoteMethods;
export const REMOTE_METHODS: readonly RemoteMethod[] = [
  "machine/info",
  "project/list",
  "session/list",
  "session/new",
  "session/attach",
  "session/prompt",
  "session/cancel",
  "session/permission_reply",
  "session/resume",
  "session/close",
  "session/changes",
  "session/diff",
];

// ------------------------------------------------------------------------------------------------
// Frames
// ------------------------------------------------------------------------------------------------

export type RpcRequest = { id: number | string; method: string; params?: Record<string, unknown> };
export type RpcReply = { id: number | string | null; result?: unknown; error?: string };

export type ServerFrame =
  | { type: "auth_ok" }
  | { type: "event"; sessionId: string; seq: number; at?: number; event: BridgeEvent }
  | { type: "session"; session: SessionSummary }
  | ({ type: "reply" } & RpcReply);

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);

/** Validates an incoming bridge frame. Unknown shapes are dropped (null), never trusted. */
export function parseServerFrame(v: unknown): ServerFrame | null {
  if (!isObj(v)) return null;
  if (v.type === "auth_ok") return { type: "auth_ok" };
  if (v.type === "event") {
    if (typeof v.sessionId !== "string" || typeof v.seq !== "number" || !isObj(v.event) || typeof v.event.kind !== "string") return null;
    return { type: "event", sessionId: v.sessionId, seq: v.seq, at: typeof v.at === "number" ? v.at : undefined, event: v.event as BridgeEvent };
  }
  if (v.type === "session") {
    if (!isObj(v.session) || typeof v.session.sessionId !== "string") return null;
    return { type: "session", session: v.session as SessionSummary };
  }
  if ("id" in v && (typeof v.id === "number" || typeof v.id === "string" || v.id === null)) {
    return { type: "reply", id: v.id as number | string | null, result: v.result, error: typeof v.error === "string" ? v.error : undefined };
  }
  return null;
}

// ------------------------------------------------------------------------------------------------
// Transport and client
// ------------------------------------------------------------------------------------------------

export type TransportStatus = { text: string; retry: boolean };

export interface RemoteTransport {
  connect(h: { onFrame(f: unknown): void; onClose(s: TransportStatus): void; onStatus?(text: string): void }): void;
  send(req: RpcRequest): void;
  close(): void;
}

export class RemoteCallError extends Error {
  constructor(readonly code: string) {
    super(code);
    this.name = "RemoteCallError";
  }
}

export type ClientHandlers = {
  /** The Mac accepted this client (after every (re)connect). */
  onReady?: () => void;
  onEvent?: (sessionId: string, rec: EventRecord) => void;
  onSession?: (s: SessionSummary) => void;
  onStatus?: (text: string, connected: boolean) => void;
};

/** Typed client over any transport. Keeps per-session sequence numbers so a reconnect catches up exactly. */
export class RemoteClient {
  private nextId = 1;
  private pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();
  private lastSeq = new Map<string, number>();
  connected = false;

  constructor(
    private transport: RemoteTransport,
    private h: ClientHandlers = {},
  ) {}

  start(): void {
    this.transport.connect({
      onFrame: (raw) => {
        const f = parseServerFrame(raw);
        if (!f) return;
        if (f.type === "auth_ok") {
          this.connected = true;
          this.h.onStatus?.("connected", true);
          this.h.onReady?.();
          return;
        }
        if (f.type === "event") return this.deliver(f.sessionId, { seq: f.seq, at: f.at ?? Date.now(), event: f.event });
        if (f.type === "session") return this.h.onSession?.(f.session);
        if (typeof f.id !== "number") return;
        const p = this.pending.get(f.id);
        if (!p) return;
        this.pending.delete(f.id);
        if (f.error !== undefined) p.reject(new RemoteCallError(f.error));
        else p.resolve(f.result);
      },
      onClose: (s) => {
        this.connected = false;
        for (const p of this.pending.values()) p.reject(new RemoteCallError(s.text));
        this.pending.clear();
        this.h.onStatus?.(s.text, false);
      },
      onStatus: (t) => this.h.onStatus?.(t, false),
    });
  }

  private deliver(sessionId: string, rec: EventRecord): void {
    if ((this.lastSeq.get(sessionId) ?? 0) >= rec.seq) return; // duplicate (catch-up overlapping live events)
    this.lastSeq.set(sessionId, rec.seq);
    this.h.onEvent?.(sessionId, rec);
  }

  call<M extends RemoteMethod>(method: M, params?: RemoteMethods[M]["params"]): Promise<RemoteMethods[M]["result"]> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: (v) => resolve(v as RemoteMethods[M]["result"]), reject });
      this.transport.send({ id, method, params: params as Record<string, unknown> | undefined });
    });
  }

  /** Fetches every session and the events this client has not seen yet (after connect or reconnect). */
  async sync(): Promise<SessionSummary[]> {
    const list = await this.call("session/list");
    for (const s of list) {
      this.h.onSession?.(s);
      const a = await this.call("session/attach", { sessionId: s.sessionId, sinceSeq: this.lastSeq.get(s.sessionId) ?? 0 });
      for (const e of a.events) this.deliver(s.sessionId, e);
    }
    return list;
  }

  close(): void {
    this.transport.close();
  }
}
