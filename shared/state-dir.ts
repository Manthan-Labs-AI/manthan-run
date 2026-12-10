/**
 * The Manthan state directory (config, update state, install identity, models, engine, caches).
 *
 * One resolver, used by every Mac code path:
 *   1. MANTHAN_HOME, when set: an absolute, normalized path (refused otherwise). Never adopted
 *      from anywhere else, never created here (callers create subfolders as before).
 *   2. Not macOS (Linux fleet and GPU machines): `$HOME/.infer-pool`, exactly as
 *      before. Nothing about managed or fleet machines changes.
 *   3. `~/.manthan` when it is a real directory holding our marker file `.manthan-home`
 *      (new install, or migrated with `manthan migrate`).
 *   4. `~/.infer-pool` when it exists (an existing install keeps working where it is). A symlink
 *      is followed as before: after `manthan migrate` it points at `.manthan` (case 3 already
 *      answered), and a user who moved the folder to another disk keeps working.
 *   5. `~/.manthan` exists WITHOUT our marker: it belongs to something else. It is never adopted,
 *      read, written or migrated into; `~/.infer-pool` is used (created on demand, as before).
 *   6. Nothing exists: create `~/.manthan` (0700) with the marker (0600) and use it.
 *
 * MANTHAN_STATE_DIR keeps its old meaning: the few call sites that honoured it still check it
 * first. The specific per-file overrides (MANTHAN_CONFIG, MANTHAN_CLI_STATE, MODELS_DIR,
 * LLAMA_BIN_DIR, ...) keep winning for their own file.
 */
import { closeSync, lstatSync, mkdirSync, openSync, readFileSync, statSync, writeSync, type Stats } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, join, normalize } from "node:path";

export const MANTHAN_HOME_ENV = "MANTHAN_HOME";
export const STATE_DIR_MARKER = ".manthan-home";
export const NEW_STATE_DIR_NAME = ".manthan";
export const LEGACY_STATE_DIR_NAME = ".infer-pool";
export const MARKER_SCHEMA = 1;
const MAX_MARKER_BYTES = 4096;

export type StateDirSource = "env" | "platform-legacy" | "marker" | "legacy" | "legacy-foreign-new" | "fresh";
export type StateDirResolution = { dir: string; source: StateDirSource };

export type StateDirMarker = {
  schema: 1;
  createdAt: string;
  /** Set by `manthan migrate`: the folder that was renamed here. `--undo` needs it. */
  migratedFrom?: string;
  migratedAt?: string;
};

export class StateDirError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StateDirError";
  }
}

/** File-system calls the resolver makes; tests inject them. */
export type StateDirFs = {
  lstat(p: string): Stats | null;
  stat(p: string): Stats | null;
  readSmall(p: string, max: number): string | null;
  mkdirPrivate(p: string): "created" | "exists";
  writeExclusive(p: string, data: string, mode: number): "written" | "exists";
  uid(): number | null;
};

function tryStat(fn: () => Stats): Stats | null {
  try {
    return fn();
  } catch {
    return null;
  }
}

export const realStateDirFs: StateDirFs = {
  lstat: (p) => tryStat(() => lstatSync(p)),
  stat: (p) => tryStat(() => statSync(p)),
  readSmall: (p, max) => {
    try {
      const st = lstatSync(p);
      if (!st.isFile() || st.size > max) return null;
      return readFileSync(p, "utf8");
    } catch {
      return null;
    }
  },
  mkdirPrivate: (p) => {
    try {
      mkdirSync(p, { mode: 0o700 });
      return "created";
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === "EEXIST") return "exists";
      throw err;
    }
  },
  writeExclusive: (p, data, mode) => {
    let fd: number;
    try {
      fd = openSync(p, "wx", mode);
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === "EEXIST") return "exists";
      throw err;
    }
    try {
      writeSync(fd, data);
    } finally {
      closeSync(fd);
    }
    return "written";
  },
  uid: () => (typeof process.getuid === "function" ? process.getuid() : null),
};

/** The home folder: $HOME first (Bun caches os.homedir() at startup), as cliStatePath always did. */
export function homeFor(env: NodeJS.ProcessEnv = process.env): string {
  return env.HOME?.trim() || homedir();
}

/** Validate MANTHAN_HOME: absolute, normalized, not the filesystem root, no NUL. */
export function validateManthanHome(value: string): string {
  const v = value.trim();
  if (!v) throw new StateDirError("MANTHAN_HOME is empty.");
  if (v.includes("\0")) throw new StateDirError("MANTHAN_HOME contains a NUL character.");
  if (!isAbsolute(v)) throw new StateDirError(`MANTHAN_HOME must be an absolute path (got ${JSON.stringify(v)}).`);
  const n = normalize(v).replace(/\/+$/, "");
  if (!n || n === "/") throw new StateDirError("MANTHAN_HOME must not be the filesystem root.");
  if (n !== v.replace(/\/+$/, "")) throw new StateDirError(`MANTHAN_HOME must be a normalized path (no "." or ".." parts): ${JSON.stringify(v)}.`);
  return n;
}

/** Parse our marker; null when it is not ours (missing, not a regular file, wrong shape). */
export function readStateDirMarker(dir: string, fs: StateDirFs = realStateDirFs): StateDirMarker | null {
  const path = join(dir, STATE_DIR_MARKER);
  const st = fs.lstat(path);
  if (!st || !st.isFile() || st.isSymbolicLink()) return null;
  const text = fs.readSmall(path, MAX_MARKER_BYTES);
  if (text == null) return null;
  try {
    const m = JSON.parse(text) as Record<string, unknown>;
    if (m?.schema !== MARKER_SCHEMA || typeof m.createdAt !== "string" || !m.createdAt) return null;
    return m as unknown as StateDirMarker;
  } catch {
    return null;
  }
}

/** Our new-layout folder: a real directory (not a symlink) with a valid marker, owned by us. */
export function isOurNewStateDir(dir: string, fs: StateDirFs = realStateDirFs): boolean {
  const st = fs.lstat(dir);
  if (!st || !st.isDirectory() || st.isSymbolicLink()) return false;
  const uid = fs.uid();
  if (uid !== null && st.uid !== uid) return false;
  return readStateDirMarker(dir, fs) !== null;
}

export function markerBody(extra?: Partial<StateDirMarker>, now: Date = new Date()): string {
  const m: StateDirMarker = { schema: MARKER_SCHEMA, createdAt: now.toISOString(), ...extra };
  return `${JSON.stringify(m, null, 2)}\n`;
}

export type ResolveStateDirOptions = {
  env?: NodeJS.ProcessEnv;
  platform?: NodeJS.Platform;
  fs?: StateDirFs;
  /** Default true: case 6 creates `~/.manthan` and its marker. false: report only. */
  create?: boolean;
  now?: () => Date;
};

/**
 * An env object that names neither HOME nor MANTHAN_HOME (for example `{}` or
 * `{ MANTHAN_STATE_DIR: "" }`) is read on top of the process environment, so MANTHAN_HOME (and the
 * test guard that sets it) still applies; before, such callers used os.homedir().
 */
export function effectiveStateEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  if (env === process.env || env.HOME !== undefined || env[MANTHAN_HOME_ENV] !== undefined) return env;
  return { ...process.env, ...env };
}

export function resolveStateDir(opts: ResolveStateDirOptions = {}): StateDirResolution {
  const env = effectiveStateEnv(opts.env ?? process.env);
  const fs = opts.fs ?? realStateDirFs;
  const platform = opts.platform ?? process.platform;
  const explicit = env[MANTHAN_HOME_ENV];
  if (explicit !== undefined && explicit.trim() !== "") {
    return { dir: validateManthanHome(explicit), source: "env" };
  }
  const home = homeFor(env);
  const legacy = join(home, LEGACY_STATE_DIR_NAME);
  if (platform !== "darwin") return { dir: legacy, source: "platform-legacy" };
  const next = join(home, NEW_STATE_DIR_NAME);
  if (isOurNewStateDir(next, fs)) return { dir: next, source: "marker" };
  const legacyTarget = fs.stat(legacy);
  if (legacyTarget?.isDirectory()) return { dir: legacy, source: "legacy" };
  if (fs.lstat(next)) return { dir: legacy, source: "legacy-foreign-new" };
  if (opts.create === false) return { dir: next, source: "fresh" };
  // Fresh install. mkdir without `recursive`, so an existing folder (a race, or something else
  // created it a moment ago) is never adopted: only the process that created it writes the marker.
  // A home that cannot be written (or does not exist) keeps the old name, as before this change.
  try {
    const made = fs.mkdirPrivate(next);
    if (made === "created") {
      fs.writeExclusive(join(next, STATE_DIR_MARKER), markerBody(undefined, opts.now?.() ?? new Date()), 0o600);
    }
  } catch {
    return { dir: legacy, source: "legacy" };
  }
  if (isOurNewStateDir(next, fs)) return { dir: next, source: "fresh" };
  return { dir: legacy, source: "legacy-foreign-new" };
}

const cache = new Map<string, StateDirResolution>();

/**
 * The state directory for this process. Cached per (MANTHAN_HOME, HOME, platform), so tests that
 * point HOME at a temp folder get their own answer, and the folder never changes mid-run.
 */
export function manthanStateDir(envIn: NodeJS.ProcessEnv = process.env): string {
  const env = effectiveStateEnv(envIn);
  const key = `${env[MANTHAN_HOME_ENV] ?? ""}\u0000${homeFor(env)}\u0000${process.platform}`;
  let r = cache.get(key);
  if (!r) {
    r = resolveStateDir({ env });
    cache.set(key, r);
  }
  return r.dir;
}

/** For `manthan doctor` and tests: where state lives and why. */
export function describeStateDir(envIn: NodeJS.ProcessEnv = process.env): StateDirResolution {
  const env = effectiveStateEnv(envIn);
  manthanStateDir(env);
  return cache.get(`${env[MANTHAN_HOME_ENV] ?? ""}\u0000${homeFor(env)}\u0000${process.platform}`)!;
}

/** Tests only: forget cached answers. */
export function resetStateDirCacheForTests(): void {
  cache.clear();
}
