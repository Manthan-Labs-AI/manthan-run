/**
 * ~/.infer-pool/slot-cache grows without a cap: each distinct shared-prefix
 * or base-prefix save is a new multi-GB .bin. main-slot-N.bin is overwritten
 * in place and must stay. Oldest other .bin files are deleted until the
 * folder is under SLOT_CACHE_MAX_GB (default 20). SLOT_CACHE_MAX_GB=0 keeps
 * everything.
 */
import { existsSync, readdirSync, rmSync, statSync, statfsSync, unlinkSync, utimesSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import { classifySlotCacheFilename } from "./debug-dump";
import { isLocalMode } from "./run-mode";

const DEFAULT_MAX_GB = 20;

export function slotCacheMaxBytes(
  env: NodeJS.ProcessEnv = process.env,
): number | null {
  const raw = (env.SLOT_CACHE_MAX_GB ?? String(DEFAULT_MAX_GB)).trim().toLowerCase();
  if (
    raw === "" ||
    raw === "0" ||
    raw === "-1" ||
    raw === "off" ||
    raw === "false" ||
    raw === "unlimited"
  ) {
    return null;
  }
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) return null;
  return Math.floor(n * 1024 * 1024 * 1024);
}

export type SlotCachePruneFile = {
  name: string;
  size: number;
  mtimeMs: number;
};

export function planSlotCacheEvictions(
  files: SlotCachePruneFile[],
  opts: { maxBytes: number; keep?: Iterable<string> },
): string[] {
  const keep = new Set(opts.keep || []);
  const protectedBytes = files
    .filter(
      (f) =>
        classifySlotCacheFilename(f.name) === "main-slot" || keep.has(f.name),
    )
    .reduce((n, f) => n + f.size, 0);
  let total =
    protectedBytes +
    files
      .filter(
        (f) =>
          classifySlotCacheFilename(f.name) !== "main-slot" &&
          !keep.has(f.name) &&
          f.name.endsWith(".bin"),
      )
      .reduce((n, f) => n + f.size, 0);
  // Non-bin files are neither counted nor deleted.
  const victims = files
    .filter(
      (f) =>
        f.name.endsWith(".bin") &&
        classifySlotCacheFilename(f.name) !== "main-slot" &&
        !keep.has(f.name),
    )
    .sort((a, b) => a.mtimeMs - b.mtimeMs || a.name.localeCompare(b.name));
  const drop: string[] = [];
  for (const f of victims) {
    if (total <= opts.maxBytes) break;
    drop.push(f.name);
    total -= f.size;
  }
  return drop;
}

export function pruneSlotCacheDir(
  dir: string,
  opts?: {
    keep?: Iterable<string>;
    env?: NodeJS.ProcessEnv;
    maxBytes?: number | null;
  },
): { deleted: string[]; freedBytes: number } {
  const env = opts?.env ?? process.env;
  const localRoot = localSlotCacheRoot(env);
  if (localRoot && isLocalMode(env) && pathWithin(localRoot, dir)) {
    return pruneLocalSlotCache(localRoot, {
      currentDir: dir,
      keep: opts?.keep,
      maxBytes: opts?.maxBytes !== undefined ? opts.maxBytes : localSlotCacheMaxBytes(env, freeDiskBytes(localRoot)),
    });
  }
  const maxBytes =
    opts?.maxBytes !== undefined ? opts.maxBytes : slotCacheMaxBytes(opts?.env);
  if (maxBytes == null) return { deleted: [], freedBytes: 0 };
  let names: string[] = [];
  try {
    names = readdirSync(dir);
  } catch {
    return { deleted: [], freedBytes: 0 };
  }
  const files: SlotCachePruneFile[] = [];
  for (const name of names) {
    try {
      const st = statSync(join(dir, name));
      if (!st.isFile()) continue;
      files.push({ name, size: st.size, mtimeMs: st.mtimeMs });
    } catch {
      // skip
    }
  }
  const drop = planSlotCacheEvictions(files, {
    maxBytes,
    keep: opts?.keep,
  });
  const sizeOf = new Map(files.map((f) => [f.name, f.size]));
  const deleted: string[] = [];
  let freedBytes = 0;
  for (const name of drop) {
    try {
      unlinkSync(join(dir, name));
      deleted.push(name);
      freedBytes += sizeOf.get(name) || 0;
    } catch {
      // in use or already gone
    }
  }
  if (deleted.length > 0) {
    const gb = (freedBytes / (1024 * 1024 * 1024)).toFixed(1);
    console.log(
      `[slot-cache] pruned ${deleted.length} old prefix file(s), freed ${gb} GB (cap ${Math.round(maxBytes / (1024 * 1024 * 1024))} GB)`,
    );
  }
  return { deleted, freedBytes };
}

/* ------------------------------------------------------------------ local mode (manthan serve) */

/**
 * Local mode keeps saved slot state per model build under one root (`<state dir>/slot-cache/<build>`,
 * set by `serve`), bounded as a whole. Release-candidate testing filled the folder to 6.3 GB in 51 files (1.1 GB
 * after two short runs) under the old 20 GB cap. The root is exported by `serve` as this variable.
 */
export const LOCAL_SLOT_CACHE_ROOT_ENV = "MANTHAN_LOCAL_SLOT_CACHE_ROOT";
/** The absolute cap of the local slot cache, GiB. */
export const LOCAL_SLOT_CACHE_MAX_GIB = 4;
/** At most this share of the free disk (where the slot cache lives). */
export const LOCAL_SLOT_CACHE_DISK_SHARE = 0.1;

export function localSlotCacheRoot(env: NodeJS.ProcessEnv = process.env): string | null {
  const raw = (env[LOCAL_SLOT_CACHE_ROOT_ENV] || "").trim();
  return raw ? resolve(raw) : null;
}

function pathWithin(root: string, path: string): boolean {
  const rel = relative(resolve(root), resolve(path));
  return rel === "" || (!rel.startsWith("..") && !rel.startsWith(sep));
}

/** Free bytes on the disk that holds `path` (or its nearest existing parent); null when unknown. */
export function freeDiskBytes(path: string): number | null {
  let p = resolve(path);
  for (let i = 0; i < 64 && !existsSync(p); i++) p = resolve(p, "..");
  try {
    const st = statfsSync(p);
    return Number(st.bavail) * Number(st.bsize);
  } catch {
    return null;
  }
}

/**
 * The local slot-cache cap, bytes: `SLOT_CACHE_MAX_GB` when set (0 / off keeps everything), else
 * min(4 GiB, 10% of the free disk). An unknown free disk uses the 4 GiB cap.
 */
export function localSlotCacheMaxBytes(env: NodeJS.ProcessEnv, freeBytes: number | null): number | null {
  if ((env.SLOT_CACHE_MAX_GB ?? "").trim() !== "") return slotCacheMaxBytes(env);
  const abs = LOCAL_SLOT_CACHE_MAX_GIB * 1024 ** 3;
  if (freeBytes == null || !Number.isFinite(freeBytes) || freeBytes < 0) return abs;
  return Math.floor(Math.min(abs, freeBytes * LOCAL_SLOT_CACHE_DISK_SHARE));
}

export type LocalSlotCacheFile = { path: string; size: number; mtimeMs: number; protected: boolean };

/**
 * Least recently used first (a restore refreshes a file's time, `noteSlotFileUsed`), until the
 * whole cache is within `maxBytes`. Protected files (the running model's slot files and the file
 * just saved) are counted but never deleted.
 */
export function planLocalSlotCacheEvictions(files: readonly LocalSlotCacheFile[], maxBytes: number): string[] {
  let total = files.reduce((n, f) => n + f.size, 0);
  const victims = files.filter((f) => !f.protected).sort((a, b) => a.mtimeMs - b.mtimeMs || a.path.localeCompare(b.path));
  const drop: string[] = [];
  for (const f of victims) {
    if (total <= maxBytes) break;
    drop.push(f.path);
    total -= f.size;
  }
  return drop;
}

/** Every slot file (`.bin`) in the root and one level of build folders below it. */
export function listLocalSlotCacheFiles(root: string): Array<{ path: string; size: number; mtimeMs: number }> {
  const out: Array<{ path: string; size: number; mtimeMs: number }> = [];
  const scan = (dir: string, depth: number): void => {
    let names: string[] = [];
    try {
      names = readdirSync(dir);
    } catch {
      return;
    }
    for (const name of names) {
      const p = join(dir, name);
      try {
        const st = statSync(p);
        if (st.isDirectory()) {
          if (depth === 0) scan(p, 1);
        } else if (st.isFile() && name.endsWith(".bin")) {
          out.push({ path: p, size: st.size, mtimeMs: st.mtimeMs });
        }
      } catch {
        // gone meanwhile
      }
    }
  };
  scan(root, 0);
  return out;
}

export function pruneLocalSlotCache(
  root: string,
  opts: { currentDir: string; keep?: Iterable<string>; maxBytes: number | null },
): { deleted: string[]; freedBytes: number } {
  if (opts.maxBytes == null) return { deleted: [], freedBytes: 0 };
  const current = resolve(opts.currentDir);
  const keep = new Set(opts.keep || []);
  const files: LocalSlotCacheFile[] = listLocalSlotCacheFiles(root).map((f) => {
    const inCurrent = resolve(f.path, "..") === current;
    const name = f.path.slice(f.path.lastIndexOf(sep) + 1);
    return { ...f, protected: inCurrent && (classifySlotCacheFilename(name) === "main-slot" || keep.has(name)) };
  });
  const drop = planLocalSlotCacheEvictions(files, opts.maxBytes);
  const sizeOf = new Map(files.map((f) => [f.path, f.size]));
  const deleted: string[] = [];
  let freedBytes = 0;
  for (const p of drop) {
    try {
      unlinkSync(p);
      deleted.push(p);
      freedBytes += sizeOf.get(p) || 0;
    } catch {
      // in use or already gone
    }
  }
  if (deleted.length > 0) {
    console.log(
      `[slot-cache] removed ${deleted.length} least recently used file(s), freed ${(freedBytes / 1024 ** 3).toFixed(2)} GB (cap ${(opts.maxBytes / 1024 ** 3).toFixed(1)} GB)`,
    );
  }
  return { deleted, freedBytes };
}

/** A restored slot file was just used: refresh its time so the cache evicts least recently used first. */
export function noteSlotFileUsed(path: string, env: NodeJS.ProcessEnv = process.env): void {
  if (!isLocalMode(env) || !localSlotCacheRoot(env)) return;
  try {
    const now = new Date();
    utimesSync(path, now, now);
  } catch {
    // gone meanwhile
  }
}

/**
 * Remove the slot-cache folders of model builds that are no longer installed (`serve` runs this at
 * start; `rm` removes the folder of the build it deletes). Only folders named after a known build
 * are touched; anything else in the root is left alone (the cap still bounds it).
 */
export function removeStaleLocalSlotCaches(root: string, knownKeys: ReadonlySet<string>, installedKeys: ReadonlySet<string>): string[] {
  const removed: string[] = [];
  let names: string[] = [];
  try {
    names = readdirSync(root);
  } catch {
    return removed;
  }
  for (const name of names) {
    if (!knownKeys.has(name) || installedKeys.has(name)) continue;
    const p = join(root, name);
    try {
      if (!statSync(p).isDirectory()) continue;
      rmSync(p, { recursive: true, force: true });
      removed.push(p);
    } catch {
      // gone meanwhile
    }
  }
  return removed;
}
