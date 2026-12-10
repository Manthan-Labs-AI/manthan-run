/**
 * The engine process a local-mode agent started: its pid and process group, kept in memory and in
 * a record in the state folder (`engine.json`, mode 0600), so every exit path can stop it by pid.
 * No process listing is involved: `ps` and `pgrep` may be missing, and a sandbox refuses the
 * setuid `/bin/ps`.
 *
 * - Local mode spawns the engine as its own process group leader, so a signal to `-pgid` reaches
 *   it and anything it started.
 * - The agent's signal shutdown stops it with a bound: SIGTERM, wait, then SIGKILL.
 * - Any other exit of the agent (an uncaught error, `process.exit`) kills it from the `exit` hook.
 * - The record names the agent pid that owns it. The caffeinate wrapper reads it once the inner
 *   agent is gone (it exited or had to be killed) and stops an engine that is still there.
 *
 * Connected mode does not use this module: its engine lifecycle is unchanged.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Subprocess } from "bun";
import { isLocalMode, localStateDir } from "./run-mode";

type Env = Record<string, string | undefined>;

export const ENGINE_RECORD_FILE = "engine.json";
/** After SIGTERM, how long the engine gets before SIGKILL. */
export const ENGINE_STOP_GRACE_MS = 3_000;
/** After SIGKILL, how long to wait for the exit to be seen. */
export const ENGINE_KILL_WAIT_MS = 1_000;

export type EngineRecordEntry = { pid: number; pgid: number | null; port: number | null; startedAt: string };
export type EngineRecord = { agentPid: number; engines: EngineRecordEntry[] };

type Owned = { proc: Subprocess; pid: number; group: boolean; port: number | null; startedAt: string };
const owned = new Map<number, Owned>();

export function engineRecordPath(env: Env = process.env): string {
  return join(localStateDir(env), ENGINE_RECORD_FILE);
}

/** Local mode starts the engine as its own process group leader (POSIX only). */
export function engineOwnsGroup(env: Env = process.env): boolean {
  return isLocalMode(env) && process.platform !== "win32";
}

/** Send `sig` to the engine's process group (when it leads one) and to the pid itself. */
export function signalEngine(pid: number, group: boolean, sig: NodeJS.Signals): void {
  if (!pid || pid <= 1) return;
  if (group) {
    try {
      process.kill(-pid, sig);
    } catch {
      // group already gone
    }
  }
  try {
    process.kill(pid, sig);
  } catch {
    // already gone
  }
}

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function writeRecord(): void {
  const path = engineRecordPath();
  try {
    if (owned.size === 0) {
      const cur = readEngineRecord();
      if (cur && cur.agentPid === process.pid) rmSync(path, { force: true });
      return;
    }
    const record: EngineRecord = {
      agentPid: process.pid,
      engines: [...owned.values()].map((o) => ({
        pid: o.pid,
        pgid: o.group ? o.pid : null,
        port: o.port,
        startedAt: o.startedAt,
      })),
    };
    mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
    const tmp = `${path}.${process.pid}.tmp`;
    writeFileSync(tmp, `${JSON.stringify(record, null, 2)}\n`, { mode: 0o600 });
    renameSync(tmp, path);
  } catch {
    // The in-memory record still drives this process's own shutdown.
  }
}

/** Record an engine process this agent started (local mode only; a no-op otherwise). */
export function trackEngine(proc: Subprocess, opts: { group: boolean; port?: number | null }): void {
  if (!isLocalMode()) return;
  const pid = proc.pid;
  if (!pid || pid <= 1) return;
  owned.set(pid, { proc, pid, group: opts.group, port: opts.port ?? null, startedAt: new Date().toISOString() });
  writeRecord();
  // An engine that ends on its own leaves the record at once, so no stale pid is ever signalled.
  void proc.exited.then(
    () => untrackEngine(pid),
    () => untrackEngine(pid),
  );
}

/** Forget an engine (it was stopped). Removes the record when no engine is left. */
export function untrackEngine(pid: number | undefined): void {
  if (!pid || !owned.delete(pid)) return;
  writeRecord();
}

export function ownedEngineCount(): number {
  return owned.size;
}

function exited(proc: Subprocess): boolean {
  return proc.exitCode !== null || proc.signalCode !== null;
}

/** SIGTERM then SIGKILL at once, synchronously: for the `exit` hook, where nothing can be awaited. */
export function killEngineNow(proc: Subprocess, group: boolean): void {
  const pid = proc.pid;
  if (!pid || pid <= 1) return;
  if (!exited(proc)) {
    signalEngine(pid, group, "SIGTERM");
    signalEngine(pid, group, "SIGKILL");
  } else if (group) {
    // The leader is gone; anything left in its group still goes.
    try {
      process.kill(-pid, "SIGKILL");
    } catch {
      // empty group
    }
  }
  untrackEngine(pid);
}

/**
 * Stop every engine this agent started: SIGTERM to each pid and group, wait up to `graceMs`,
 * SIGKILL what is left (and the rest of each group), wait up to `killWaitMs`. Always resolves.
 */
export async function stopOwnedEngines(opts: { graceMs?: number; killWaitMs?: number } = {}): Promise<void> {
  const graceMs = Math.max(0, opts.graceMs ?? ENGINE_STOP_GRACE_MS);
  const killWaitMs = Math.max(0, opts.killWaitMs ?? ENGINE_KILL_WAIT_MS);
  const list = [...owned.values()];
  if (list.length === 0) return;
  for (const o of list) if (!exited(o.proc)) signalEngine(o.pid, o.group, "SIGTERM");
  const allExited = (): Promise<unknown> => Promise.all(list.map((o) => o.proc.exited.catch(() => null)));
  await Promise.race([allExited(), Bun.sleep(graceMs)]);
  for (const o of list) {
    if (!exited(o.proc)) signalEngine(o.pid, o.group, "SIGKILL");
    else if (o.group) {
      try {
        process.kill(-o.pid, "SIGKILL");
      } catch {
        // empty group
      }
    }
  }
  await Promise.race([allExited(), Bun.sleep(killWaitMs)]);
  for (const o of list) untrackEngine(o.pid);
}

export function readEngineRecord(env: Env = process.env): EngineRecord | null {
  const path = engineRecordPath(env);
  if (!existsSync(path)) return null;
  try {
    const raw = JSON.parse(readFileSync(path, "utf8")) as Partial<EngineRecord>;
    const agentPid = Number(raw.agentPid);
    if (!Number.isInteger(agentPid) || agentPid <= 1 || !Array.isArray(raw.engines)) return null;
    const engines: EngineRecordEntry[] = [];
    for (const e of raw.engines) {
      const pid = Number(e?.pid);
      if (!Number.isInteger(pid) || pid <= 1) continue;
      const pgid = e?.pgid == null ? null : Number(e.pgid);
      engines.push({
        pid,
        pgid: pgid != null && Number.isInteger(pgid) && pgid > 1 ? pgid : null,
        port: e?.port == null ? null : Number(e.port),
        startedAt: String(e?.startedAt ?? ""),
      });
    }
    return { agentPid, engines };
  } catch {
    return null;
  }
}

/**
 * For the process that launched the agent (the caffeinate wrapper): once the agent `agentPid` is
 * gone, stop any engine its record still lists, by pid and process group, SIGTERM then SIGKILL
 * after `graceMs`, and remove the record. A record written by any other agent is left alone.
 * Returns the engine pids that were still running.
 */
export async function reapRecordedEngines(
  agentPid: number,
  opts: { graceMs?: number; env?: Env } = {},
): Promise<number[]> {
  const env = opts.env ?? process.env;
  if (!isLocalMode(env)) return [];
  const record = readEngineRecord(env);
  if (!record || record.agentPid !== agentPid) return [];
  const live = record.engines.filter((e) => pidAlive(e.pid) || (e.pgid != null && groupAlive(e.pgid)));
  for (const e of live) signalRecorded(e, "SIGTERM");
  const deadline = Date.now() + Math.max(0, opts.graceMs ?? ENGINE_STOP_GRACE_MS);
  while (Date.now() < deadline && live.some((e) => pidAlive(e.pid))) await Bun.sleep(50);
  for (const e of live) signalRecorded(e, "SIGKILL");
  try {
    rmSync(engineRecordPath(env), { force: true });
  } catch {
    // ignore
  }
  return live.map((e) => e.pid);
}

function groupAlive(pgid: number): boolean {
  try {
    process.kill(-pgid, 0);
    return true;
  } catch {
    return false;
  }
}

function signalRecorded(e: EngineRecordEntry, sig: NodeJS.Signals): void {
  if (e.pgid != null) {
    try {
      process.kill(-e.pgid, sig);
    } catch {
      // group gone
    }
  }
  try {
    process.kill(e.pid, sig);
  } catch {
    // gone
  }
}
