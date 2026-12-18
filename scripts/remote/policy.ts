/**
 * Manthan Remote policy gate (design doc 5.4). Everything a remote client may ask is listed here;
 * anything else is refused, whatever the caller sends. There is no shell, terminal, command, file,
 * path, env, MCP, mode or provider method, by construction.
 */

export const BRIDGE_HOST = "127.0.0.1";

export const ALLOWED_METHODS: ReadonlySet<string> = new Set([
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
  // M2 overnight: read-only change summary and diff (fixed git invocation in the session's project; no path from the client).
  "session/changes",
  "session/diff",
]);

export const REMOTE_AGENTS = ["claude", "opencode"] as const;
export const MAX_PROMPT_CHARS = 32_000;

const NO_SESSION_METHODS = new Set(["machine/info", "project/list", "session/list", "session/new"]);
const FORBIDDEN_PARAM = /^(path|cwd|dir|directory|file|command|cmd|shell|exec|env|args|argv|mode|permissionmode|model|provider|mcp|mcpservers)$/i;

export type Params = Record<string, unknown>;
export type CheckResult = { ok: true } | { ok: false; error: string };

export function checkCall(method: unknown, params: unknown): CheckResult {
  if (typeof method !== "string" || !ALLOWED_METHODS.has(method)) return { ok: false, error: "method_not_allowed" };
  if (params !== undefined && params !== null && (typeof params !== "object" || Array.isArray(params))) return { ok: false, error: "bad_params" };
  const p = (params || {}) as Params;
  // No path, command, env, mode or model argument anywhere: projects are picked by id from the owner's list.
  for (const k of Object.keys(p)) if (FORBIDDEN_PARAM.test(k)) return { ok: false, error: `param_not_allowed:${k}` };
  switch (method) {
    case "session/new":
      if (!REMOTE_AGENTS.includes(p.agent as (typeof REMOTE_AGENTS)[number])) return { ok: false, error: "bad_agent" };
      if (typeof p.projectId !== "string" || !p.projectId) return { ok: false, error: "bad_project" };
      break;
    case "session/prompt":
      if (typeof p.text !== "string" || !p.text.length || p.text.length > MAX_PROMPT_CHARS) return { ok: false, error: "bad_text" };
      break;
    case "session/permission_reply":
      if (typeof p.requestId !== "string") return { ok: false, error: "bad_request_id" };
      if (typeof p.optionId !== "string") return { ok: false, error: "bad_option" };
      break;
    case "session/diff":
      if (p.entry !== undefined && (typeof p.entry !== "number" || !Number.isInteger(p.entry) || p.entry < 0 || p.entry > 10_000)) return { ok: false, error: "bad_entry" };
      break;
    case "session/attach":
      if (p.sinceSeq !== undefined && (typeof p.sinceSeq !== "number" || !Number.isFinite(p.sinceSeq) || p.sinceSeq < 0)) return { ok: false, error: "bad_since" };
      break;
  }
  if (!NO_SESSION_METHODS.has(method) && typeof p.sessionId !== "string") return { ok: false, error: "bad_session" };
  return { ok: true };
}

/** A remote device may answer "once" or "deny". "Always" options are never accepted remotely (design 5.4). */
export function remoteOptionAllowed(kind: string | undefined): boolean {
  return kind === "allow_once" || kind === "reject_once";
}

/** Constant-time string comparison for tokens. */
export function tokenEquals(a: unknown, b: unknown): boolean {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length || a.length === 0) return false;
  let x = 0;
  for (let i = 0; i < a.length; i++) x |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return x === 0;
}

export class BindRefused extends Error {
  constructor(host: string) {
    super(`Manthan Remote only listens on ${BRIDGE_HOST} (this Mac). Refused to listen on "${host}".`);
    this.name = "BindRefused";
  }
}

/** The bridge binds 127.0.0.1 and nothing else. There is no option to open it. */
export function assertLoopbackBind(host: string): void {
  if (host !== BRIDGE_HOST) throw new BindRefused(host);
}

/** DNS-rebinding guard: the Host header must name this Mac's loopback address. */
export function hostHeaderAllowed(host: string | null): boolean {
  if (!host) return false;
  const name = host.replace(/:\d+$/, "").toLowerCase();
  return name === "127.0.0.1" || name === "localhost";
}

/** Cross-site WebSocket guard: a browser page from another origin may not open the socket. No Origin (a local tool) is fine. */
export function originAllowed(origin: string | null, port: number): boolean {
  if (!origin) return true;
  return origin === `http://127.0.0.1:${port}` || origin === `http://localhost:${port}`;
}

// ------------------------------------------------------------------------------------------------
// OpenCode native server (`opencode serve`): the only routes the bridge ever calls.
// ------------------------------------------------------------------------------------------------

export const OPENCODE_ALLOWED_ROUTES: ReadonlyArray<{ method: string; pattern: RegExp }> = [
  { method: "GET", pattern: /^\/api\/session$/ },
  { method: "POST", pattern: /^\/api\/session$/ },
  { method: "GET", pattern: /^\/api\/session\/ses_[A-Za-z0-9]+$/ },
  { method: "POST", pattern: /^\/api\/session\/ses_[A-Za-z0-9]+\/prompt$/ },
  { method: "POST", pattern: /^\/api\/session\/ses_[A-Za-z0-9]+\/interrupt$/ },
  { method: "GET", pattern: /^\/api\/session\/ses_[A-Za-z0-9]+\/permission$/ },
  { method: "POST", pattern: /^\/api\/session\/ses_[A-Za-z0-9]+\/permission\/per_[A-Za-z0-9]+\/reply$/ },
  { method: "GET", pattern: /^\/api\/event$/ },
];

/** Never /shell, /command, /synthetic, /move, /api/shell, pairing, machine, terminal or saved-permission routes. */
export function openCodeRouteAllowed(method: string, path: string): boolean {
  const p = path.split("?")[0]!;
  if (p.includes("..") || p.includes("//")) return false;
  return OPENCODE_ALLOWED_ROUTES.some((r) => r.method === method && r.pattern.test(p));
}

// ------------------------------------------------------------------------------------------------
// `manthan launch ... --remote`: client arguments that would defeat remote approval.
// ------------------------------------------------------------------------------------------------

/** Claude Code flags a remote launch refuses: the launcher pins the permission mode and adds its own settings. */
const CLAUDE_REMOTE_REFUSED = /^(--dangerously-skip-permissions|--allow-dangerously-skip-permissions|--permission-mode|--settings|--permission-prompt-tool)(=|$)/;
/** OpenCode flags a remote launch refuses: it must use the bridge's server, and never auto-approve. */
const OPENCODE_REMOTE_REFUSED = /^(--auto|--standalone|--server)(=|$)/;

export function refusedRemoteClientArg(client: "claude" | "opencode", args: string[]): string | null {
  const re = client === "claude" ? CLAUDE_REMOTE_REFUSED : OPENCODE_REMOTE_REFUSED;
  return args.find((a) => re.test(a)) ?? null;
}
