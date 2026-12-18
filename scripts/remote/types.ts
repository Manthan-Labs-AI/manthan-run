/**
 * Manthan Remote (M1, local bridge): the event model every driver speaks. ACP-shaped (session update,
 * permission request, stop reason), so a page or a later relay sees one shape for every agent.
 */

// The event and session model lives in the protocol module, shared with the phone page and future adapters.
import type { AgentKind, BridgeEvent, PermissionOption } from "../../shared/remote-protocol";
export type { AgentKind, BridgeEvent, PermissionOption, PermissionOptionKind, SessionOrigin, SessionState, SessionSummary } from "../../shared/remote-protocol";

export interface Driver {
  readonly agent: AgentKind;
  /** The agent's own session id (Claude Code session_id, OpenCode session id), once known. */
  agentSessionId?: string;
  /** What a remote client may do with this session. A terminal-observed Claude Code session can only approve or deny. */
  readonly canPrompt: boolean;
  start(opts: { resumeId?: string }): Promise<void>;
  prompt(text: string): Promise<void>;
  cancel(): Promise<void>;
  replyPermission(requestId: string, optionId: string | null): boolean;
  close(): Promise<void>;
  onEvent(cb: (e: BridgeEvent) => void): void;
  /** Process ids this driver started itself (for the cleanup check). */
  pids(): number[];
}

export const DEFAULT_OPTIONS: PermissionOption[] = [
  { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
  { optionId: "reject_once", name: "Deny", kind: "reject_once" },
];

/** Turns argv into the argv actually spawned (tests wrap agents in a loopback-only sandbox). */
export type WrapArgv = (argv: string[]) => string[];
export const noWrap: WrapArgv = (argv) => argv;

// ------------------------------------------------------------------------------------------------
// Wire data helpers: agent output is untyped JSON; read it through these instead of `any`.
// ------------------------------------------------------------------------------------------------

export type Wire = Record<string, unknown>;
export const obj = (v: unknown): Wire => (v && typeof v === "object" && !Array.isArray(v) ? (v as Wire) : {});
export const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
export const str = (v: unknown): string | undefined => (typeof v === "string" ? v : undefined);
export const parseJson = (line: string): Wire | null => {
  try {
    const v: unknown = JSON.parse(line);
    return v && typeof v === "object" && !Array.isArray(v) ? (v as Wire) : null;
  } catch {
    return null;
  }
};
