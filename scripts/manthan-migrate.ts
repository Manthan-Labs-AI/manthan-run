/**
 * `manthan migrate`: move the data folder from `~/.infer-pool` to `~/.manthan`. Explicit, optional,
 * reversible. Nothing ever moves unless the user types `manthan migrate --yes`.
 *
 *   manthan migrate          dry run: print the checks and the plan, change nothing
 *   manthan migrate --yes    do it: one rename(2) of the whole folder, write the marker
 *                            `~/.manthan/.manthan-home`, leave `~/.infer-pool -> .manthan` so older
 *                            binaries, Python venvs and saved absolute paths keep working
 *   manthan migrate --undo   reverse exactly: remove that symlink, remove the marker, rename back
 *
 * Refuses (and changes nothing) when: Manthan or an engine is running; MANTHAN_HOME is set; not
 * macOS (Linux GPU machines are never migrated); `~/.infer-pool` is a symlink to
 * somewhere else or is not owned by this user; `~/.manthan` exists and is not an empty folder
 * holding only our marker (a foreign `~/.manthan` is never read, listed, merged or overwritten);
 * the two paths are on different volumes (no copy, ever); a credential file is not owned by this
 * user. Never copies, never deletes user data. The only file it removes is its own marker.
 */
import { spawnSync } from "node:child_process";
import {
  chmodSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  renameSync,
  rmdirSync,
  statSync,
  symlinkSync,
  unlinkSync,
  type Stats,
} from "node:fs";
import { join } from "node:path";
import { ManthanUserError, manthanError } from "../shared/manthan-cli-errors";
import {
  homeFor,
  LEGACY_STATE_DIR_NAME,
  MANTHAN_HOME_ENV,
  markerBody,
  NEW_STATE_DIR_NAME,
  readStateDirMarker,
  realStateDirFs,
  STATE_DIR_MARKER,
  type StateDirFs,
} from "../shared/state-dir";

/** Files that hold secrets or security state: tightened to 0600 when looser (never read). */
export const CREDENTIAL_FILES = ["manthan.json", "cli.json", "install-id.json", "local-api-key", "agent-secrets.env"] as const;
/** State files that record a live process (field names ending in "pid"). */
const PID_STATE_FILES = ["local-server.json", "keep-llama-leader.json", "keep-llama-helper.json"] as const;

export type MigrateDeps = {
  env: NodeJS.ProcessEnv;
  platform: NodeJS.Platform;
  selfPid: number;
  uid: () => number | null;
  lstat: (p: string) => Stats | null;
  stat: (p: string) => Stats | null;
  readdir: (p: string) => string[];
  readlink: (p: string) => string | null;
  /** Small JSON state files with pids (local-server.json, keep-llama-*.json). Never credentials. */
  readPidFile: (p: string) => unknown;
  pidAlive: (pid: number) => boolean;
  /** Pids whose command line matches the extended regex. */
  pgrep: (pattern: string) => number[];
  rename: (from: string, to: string) => void;
  symlink: (target: string, path: string) => void;
  unlink: (p: string) => void;
  rmdir: (p: string) => void;
  mkdirPrivate: (p: string) => void;
  chmod: (p: string, mode: number) => void;
  markerFs: StateDirFs;
  now: () => Date;
};

function tryStat(fn: () => Stats): Stats | null {
  try {
    return fn();
  } catch {
    return null;
  }
}

export function realMigrateDeps(env: NodeJS.ProcessEnv = process.env): MigrateDeps {
  return {
    env,
    platform: process.platform,
    selfPid: process.pid,
    uid: () => (typeof process.getuid === "function" ? process.getuid() : null),
    lstat: (p) => tryStat(() => lstatSync(p)),
    stat: (p) => tryStat(() => statSync(p)),
    readdir: (p) => readdirSync(p),
    readlink: (p) => {
      try {
        return readlinkSync(p);
      } catch {
        return null;
      }
    },
    readPidFile: (p) => {
      try {
        const st = lstatSync(p);
        if (!st.isFile() || st.size > 64 * 1024) return null;
        return JSON.parse(readFileSync(p, "utf8"));
      } catch {
        return null;
      }
    },
    pidAlive: (pid) => {
      try {
        process.kill(pid, 0);
        return true;
      } catch (err) {
        return (err as NodeJS.ErrnoException).code === "EPERM";
      }
    },
    pgrep: (pattern) => {
      const r = spawnSync("pgrep", ["-f", pattern], { encoding: "utf8", timeout: 10_000 });
      if (r.status !== 0) return [];
      return String(r.stdout || "")
        .split(/\s+/)
        .filter((x) => /^\d+$/.test(x))
        .map(Number);
    },
    rename: renameSync,
    symlink: (target, path) => symlinkSync(target, path),
    unlink: unlinkSync,
    rmdir: rmdirSync,
    mkdirPrivate: (p) => mkdirSync(p, { mode: 0o700 }),
    chmod: chmodSync,
    markerFs: realStateDirFs,
    now: () => new Date(),
  };
}

export type ChmodStep = { path: string; from: number; to: number };
export type MigratePlan =
  | { kind: "refuse"; old: string; next: string; reasons: string[] }
  | { kind: "nothing"; old: string; next: string; message: string }
  | { kind: "migrate"; old: string; next: string; removeEmptyMarkerDir: boolean; chmods: ChmodStep[]; steps: string[] }
  | { kind: "undo"; old: string; next: string; steps: string[] };

const oct = (m: number) => `0${(m & 0o777).toString(8)}`;

/** Live Manthan or engine processes that use either folder name. Built from parts, not literals. */
export function runningProcesses(deps: MigrateDeps, dirs: string[]): string[] {
  const found: string[] = [];
  for (const dir of dirs) {
    for (const name of PID_STATE_FILES) {
      const raw = deps.readPidFile(join(dir, name)) as Record<string, unknown> | null;
      if (!raw || typeof raw !== "object") continue;
      for (const [k, v] of Object.entries(raw)) {
        if (!/pid$/i.test(k) || typeof v !== "number" || !Number.isInteger(v) || v <= 1 || v === deps.selfPid) continue;
        if (deps.pidAlive(v)) found.push(`process ${v} recorded in ${name}`);
      }
    }
  }
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const patterns = [
    `/${esc(LEGACY_STATE_DIR_NAME)}/`,
    `/${esc(NEW_STATE_DIR_NAME)}/`,
    // The CLI itself (packed binary names), started from anywhere.
    `(^|/)${["manthan"].join("")}(-darwin-arm64|-node)?( |$)`,
  ];
  for (const p of patterns) {
    for (const pid of deps.pgrep(p)) {
      if (pid !== deps.selfPid) found.push(`process ${pid} (command line matches ${p})`);
    }
  }
  return [...new Set(found)];
}

export function planMigration(deps: MigrateDeps): MigratePlan {
  const home = homeFor(deps.env);
  const old = join(home, LEGACY_STATE_DIR_NAME);
  const next = join(home, NEW_STATE_DIR_NAME);
  const reasons: string[] = [];
  const refuse = (): MigratePlan => ({ kind: "refuse", old, next, reasons });
  if ((deps.env[MANTHAN_HOME_ENV] ?? "").trim()) {
    reasons.push(`MANTHAN_HOME is set (${deps.env[MANTHAN_HOME_ENV]}): this Mac already chose its data folder; migrate only moves the default one.`);
    return refuse();
  }
  if (deps.platform !== "darwin") {
    reasons.push("manthan migrate is for macOS only; fleet and GPU machines keep their folder.");
    return refuse();
  }
  const uid = deps.uid();
  const oldL = deps.lstat(old);
  const nextL = deps.lstat(next);
  const nextMarker = nextL?.isDirectory() && !nextL.isSymbolicLink() ? readStateDirMarker(next, deps.markerFs) : null;

  if (oldL?.isSymbolicLink()) {
    const target = deps.readlink(old);
    if ((target === NEW_STATE_DIR_NAME || target === next) && nextMarker?.migratedFrom === old) {
      return { kind: "nothing", old, next, message: `Already migrated: ${old} -> ${next}. Nothing to do.` };
    }
    reasons.push(`${old} is a symlink (to ${target ?? "an unreadable target"}); migrate does not move a linked folder. Keep it, or set MANTHAN_HOME.`);
    return refuse();
  }
  if (!oldL) {
    if (nextMarker) return { kind: "nothing", old, next, message: `This Mac already uses ${next}. Nothing to migrate.` };
    return { kind: "nothing", old, next, message: `No ${old} on this Mac. Nothing to migrate.` };
  }
  if (!oldL.isDirectory()) {
    reasons.push(`${old} is not a folder.`);
    return refuse();
  }
  if (uid !== null && oldL.uid !== uid) reasons.push(`${old} is not owned by you (uid ${oldL.uid}).`);

  let removeEmptyMarkerDir = false;
  if (nextL) {
    if (nextL.isSymbolicLink() || !nextL.isDirectory()) {
      reasons.push(`${next} already exists and is not a Manthan data folder. It is left alone; move it away yourself, or keep ${old}.`);
    } else if (!nextMarker || nextMarker.migratedFrom) {
      // No marker: something else owns it. Its contents are never read or listed.
      reasons.push(`${next} already exists and does not belong to Manthan. It is left alone (not read, not merged); move it away yourself, or keep ${old}.`);
    } else {
      const entries = deps.readdir(next);
      if (entries.length === 1 && entries[0] === STATE_DIR_MARKER && (uid === null || nextL.uid === uid)) {
        removeEmptyMarkerDir = true;
      } else {
        reasons.push(`${next} already holds Manthan data. Both folders exist; migrate never merges. Keep using ${next}, or move one away yourself.`);
      }
    }
  }
  const homeSt = deps.stat(home);
  const oldSt = deps.stat(old);
  if (!homeSt || !oldSt) reasons.push("Could not read the home folder.");
  else if (homeSt.dev !== oldSt.dev) {
    reasons.push(`${old} is on a different volume from ${home}; migrate never copies (models can be tens of GB). Keep it, or set MANTHAN_HOME.`);
  }
  const chmods: ChmodStep[] = [];
  if ((oldL.mode & 0o077) !== 0) chmods.push({ path: old, from: oldL.mode & 0o777, to: 0o700 });
  for (const name of CREDENTIAL_FILES) {
    const p = join(old, name);
    const st = deps.lstat(p);
    if (!st) continue;
    if (st.isSymbolicLink() || !st.isFile()) {
      reasons.push(`${p} is not a regular file; it is left alone and nothing is moved.`);
      continue;
    }
    if (uid !== null && st.uid !== uid) reasons.push(`${p} is not owned by you (uid ${st.uid}).`);
    else if ((st.mode & 0o077) !== 0) chmods.push({ path: p, from: st.mode & 0o777, to: 0o600 });
  }
  const running = runningProcesses(deps, [old, next]);
  if (running.length) {
    reasons.push(`Manthan or a model server is running (${running.join("; ")}). Quit Manthan, then run \`manthan migrate\` again.`);
  }
  if (reasons.length) return refuse();
  const steps = [
    ...chmods.map((c) => `chmod ${oct(c.to)} ${c.path} (was ${oct(c.from)})`),
    ...(removeEmptyMarkerDir ? [`remove the empty ${next} (it holds only the Manthan marker)`] : []),
    `rename ${old} -> ${next} (one rename on the same volume; nothing is copied)`,
    `write ${join(next, STATE_DIR_MARKER)} (0600)`,
    `create the symlink ${old} -> ${NEW_STATE_DIR_NAME} (older binaries and venvs keep working)`,
  ];
  return { kind: "migrate", old, next, removeEmptyMarkerDir, chmods, steps };
}

export function executeMigration(deps: MigrateDeps, plan: Extract<MigratePlan, { kind: "migrate" }>): void {
  const { old, next } = plan;
  for (const c of plan.chmods) deps.chmod(c.path, c.to);
  const markerPath = join(next, STATE_DIR_MARKER);
  if (plan.removeEmptyMarkerDir) {
    deps.unlink(markerPath);
    deps.rmdir(next);
  }
  const putBackEmpty = () => {
    if (!plan.removeEmptyMarkerDir) return;
    try {
      deps.mkdirPrivate(next);
      deps.markerFs.writeExclusive(markerPath, markerBody(undefined, deps.now()), 0o600);
    } catch {
      // the empty folder is re-created by the next run
    }
  };
  try {
    deps.rename(old, next);
  } catch (err) {
    putBackEmpty();
    throw migrateError("The data folder could not be renamed; nothing was moved.", err);
  }
  try {
    const r = deps.markerFs.writeExclusive(
      markerPath,
      markerBody({ migratedFrom: old, migratedAt: deps.now().toISOString() }, deps.now()),
      0o600,
    );
    if (r !== "written") throw new Error(`${markerPath} already exists`);
  } catch (err) {
    deps.rename(next, old);
    putBackEmpty();
    throw migrateError("The marker file could not be written; the folder was renamed back.", err);
  }
  try {
    deps.symlink(NEW_STATE_DIR_NAME, old);
  } catch (err) {
    try {
      deps.unlink(markerPath);
    } catch {
      // ignore
    }
    deps.rename(next, old);
    putBackEmpty();
    throw migrateError("The compatibility symlink could not be created; the folder was renamed back.", err);
  }
}

export function planUndo(deps: MigrateDeps): MigratePlan {
  const home = homeFor(deps.env);
  const old = join(home, LEGACY_STATE_DIR_NAME);
  const next = join(home, NEW_STATE_DIR_NAME);
  const reasons: string[] = [];
  if ((deps.env[MANTHAN_HOME_ENV] ?? "").trim()) reasons.push("MANTHAN_HOME is set; migrate --undo only reverses the default folder.");
  if (deps.platform !== "darwin") reasons.push("manthan migrate is for macOS only.");
  if (reasons.length) return { kind: "refuse", old, next, reasons };
  const oldL = deps.lstat(old);
  const nextL = deps.lstat(next);
  const marker = nextL?.isDirectory() && !nextL.isSymbolicLink() ? readStateDirMarker(next, deps.markerFs) : null;
  if (oldL && !oldL.isSymbolicLink() && oldL.isDirectory() && !nextL) {
    return { kind: "nothing", old, next, message: `Not migrated: ${old} is in place. Nothing to undo.` };
  }
  if (!oldL?.isSymbolicLink()) {
    reasons.push(`${old} is not the symlink manthan migrate leaves; nothing to reverse safely.`);
  } else {
    const target = deps.readlink(old);
    if (target !== NEW_STATE_DIR_NAME && target !== next) reasons.push(`${old} points at ${target ?? "?"}, not at ${NEW_STATE_DIR_NAME}; it was changed since the migration.`);
  }
  if (!marker) reasons.push(`${next} is not a Manthan data folder with a marker.`);
  else if (marker.migratedFrom !== old) reasons.push(`${next} was not created by manthan migrate from ${old} (a fresh install cannot be undone).`);
  const running = runningProcesses(deps, [old, next]);
  if (running.length) reasons.push(`Manthan or a model server is running (${running.join("; ")}). Quit Manthan, then run \`manthan migrate --undo\` again.`);
  if (reasons.length) return { kind: "refuse", old, next, reasons };
  return {
    kind: "undo",
    old,
    next,
    steps: [`remove the symlink ${old}`, `remove ${join(next, STATE_DIR_MARKER)}`, `rename ${next} -> ${old}`],
  };
}

export function executeUndo(deps: MigrateDeps, plan: Extract<MigratePlan, { kind: "undo" }>): void {
  const { old, next } = plan;
  const markerPath = join(next, STATE_DIR_MARKER);
  const markerText = deps.markerFs.readSmall(markerPath, 4096) ?? markerBody({ migratedFrom: old }, deps.now());
  deps.unlink(old);
  try {
    deps.unlink(markerPath);
  } catch (err) {
    deps.symlink(NEW_STATE_DIR_NAME, old);
    throw migrateError("The marker could not be removed; nothing was changed.", err);
  }
  try {
    deps.rename(next, old);
  } catch (err) {
    try {
      deps.markerFs.writeExclusive(markerPath, markerText, 0o600);
      deps.symlink(NEW_STATE_DIR_NAME, old);
    } catch {
      // reported below
    }
    throw migrateError("The folder could not be renamed back; the migrated layout was kept.", err);
  }
}

function migrateError(title: string, err: unknown): ManthanUserError {
  return new ManthanUserError(
    manthanError("CLI_UPDATE_FAILED", {
      title,
      action: "Check the folder permissions, then run `manthan migrate` again.",
      detail: err instanceof Error ? err.message : String(err),
    }),
  );
}

/** The CLI command. Returns the plan it acted on (tests). */
export async function cmdMigrate(
  opts: { yes: boolean; undo: boolean },
  deps: MigrateDeps = realMigrateDeps(),
  log: (s: string) => void = console.log,
): Promise<MigratePlan> {
  const plan = opts.undo ? planUndo(deps) : planMigration(deps);
  if (plan.kind === "refuse") {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: opts.undo ? "manthan migrate --undo refused; nothing was changed." : "manthan migrate refused; nothing was changed.",
        action: plan.reasons.join("\n"),
        detail: `migrate:refused old=${plan.old} next=${plan.next}`,
      }),
    );
  }
  if (plan.kind === "nothing") {
    log(`[manthan] ${plan.message}`);
    return plan;
  }
  log(opts.undo ? "[manthan] Plan to reverse the migration:" : "[manthan] Plan to move the Manthan data folder:");
  for (const s of plan.steps) log(`  - ${s}`);
  if (!opts.yes) {
    log(opts.undo ? "Dry run. Run `manthan migrate --undo --yes` to do it." : "Dry run. Run `manthan migrate --yes` to do it.");
    return plan;
  }
  if (plan.kind === "migrate") {
    executeMigration(deps, plan);
    log(`[manthan] Moved ${plan.old} to ${plan.next}. ${plan.old} now points at it, so older versions keep working.`);
    log("  To reverse: manthan migrate --undo --yes");
  } else {
    executeUndo(deps, plan);
    log(`[manthan] Reversed: the data folder is ${plan.old} again.`);
  }
  return plan;
}
