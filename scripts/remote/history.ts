/**
 * Session history on the Mac (overnight M2 item): each bridge session is kept in
 * <data>/remote/sessions/<sessionId>.json (folder 0700, files 0600, owner only), so after `manthan remote` restarts
 * (or the Mac sleeps and wakes) the phone still lists earlier sessions with their transcript, and Resume continues
 * the agent's own session by id. Nothing leaves the Mac; nothing goes to Manthan. Bounded: the last
 * HISTORY_EVENTS events of the last HISTORY_SESSIONS sessions.
 */

import { readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import type { AgentKind, EventRecord, SessionOrigin } from "../../shared/remote-protocol";
import { ensurePrivateDir, writePrivateFile } from "./state";

export const HISTORY_EVENTS = 500;
export const HISTORY_SESSIONS = 50;

export type StoredSession = {
  v: 1;
  id: string;
  agent: AgentKind;
  origin: SessionOrigin;
  projectId: string | null;
  label: string;
  agentSessionId?: string;
  created: number;
  updated: number;
  events: EventRecord[];
  touched: string[];
};

export function historyDir(remoteDir: string): string {
  return join(remoteDir, "sessions");
}

export function saveSession(dir: string, s: StoredSession): void {
  ensurePrivateDir(dir);
  // Streaming text is kept, but merged: consecutive chunks become one event so the file stays small.
  const merged: EventRecord[] = [];
  for (const e of s.events) {
    const last = merged[merged.length - 1];
    if (last && last.event.kind === "message_chunk" && e.event.kind === "message_chunk") {
      merged[merged.length - 1] = { seq: e.seq, at: e.at, event: { kind: "message_chunk", text: last.event.text + e.event.text } };
    } else merged.push(e);
  }
  writePrivateFile(join(dir, `${s.id}.json`), JSON.stringify({ ...s, events: merged.slice(-HISTORY_EVENTS) }) + "\n");
}

/** Sessions saved by earlier runs, newest last; files others can read are ignored; the oldest beyond the cap are deleted. */
export function loadSessions(dir: string): StoredSession[] {
  let names: string[] = [];
  try {
    names = readdirSync(dir).filter((n) => /^s\d+\.json$/.test(n));
  } catch {
    return [];
  }
  const out: StoredSession[] = [];
  for (const n of names) {
    const p = join(dir, n);
    try {
      if ((statSync(p).mode & 0o077) !== 0) continue;
      const j = JSON.parse(readFileSync(p, "utf8")) as StoredSession;
      if (j.v === 1 && typeof j.id === "string" && Array.isArray(j.events)) out.push({ ...j, touched: Array.isArray(j.touched) ? j.touched : [] });
    } catch {
      /* unreadable: skip */
    }
  }
  out.sort((a, b) => a.updated - b.updated);
  for (const old of out.splice(0, Math.max(0, out.length - HISTORY_SESSIONS))) rmSync(join(dir, `${old.id}.json`), { force: true });
  return out;
}
