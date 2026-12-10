/**
 * Local model management for the CLI: `pull`, `rm`, `ps` / `status`, and the licence table of
 * `models`. Catalog builds only: each has a pinned upstream revision and a sha256, so a download
 * is either the published file or it is removed.
 *
 * There is one downloader (resume, progress, size checks) and one verifier; both live in the
 * agent runtime and are reused here. Nothing in this file contacts the Manthan API.
 */
import { createHash } from "node:crypto";
import {
  chmodSync,
  createReadStream,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  statfsSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { dirname, join } from "node:path";
import { manthanStateDir } from "../shared/state-dir";
import { readLocalServerState, type LocalServerState } from "../apps/agent/src/local-server";
import { ensureCatalogBuild, findBuild, verifyBuildSha256 } from "../apps/agent/src/mac-catalog-build";
import { DownloadInterrupted, pullCommand } from "../apps/agent/src/model-download";
import { buildFiles, buildVerifyCachePath, recordedSha256 } from "../apps/agent/src/mac-hardware";
import { isLoopbackHost } from "../apps/agent/src/local-http-guard";
import { isOffline, licensesAcceptedPath, localServerStatePath, localStateDir, offlineRefusal } from "../apps/agent/src/run-mode";
import { MAC_CATALOG, macBuildForTier, macPresetIdForBuild } from "../shared/mac-catalog";
import { localMemoryFit, localMinUsableCtx } from "../shared/local-serve-memory";
import type { MacCatalogEntry, MacGgufBuild } from "../shared/mac-catalog-types";
import { distributionForBuild, type Distribution } from "../shared/release-channels";

type Env = Record<string, string | undefined>;

export const MODEL_ORIGIN = "https://huggingface.co";
export const RELEASES_URL = "https://github.com/Manthan-Labs-AI/manthan-run/releases";

/** A refusal the CLI prints as is; `exitCode` is the process exit code. */
export class LocalModelError extends Error {
  constructor(
    message: string,
    readonly exitCode: number = 1,
  ) {
    super(message);
    this.name = "LocalModelError";
  }
}

/**
 * The catalog the model commands use: the built-in one. Under `NODE_ENV=test` only, a JSON file
 * named by `MANTHAN_TEST_CATALOG` replaces it, so a test can pull a small file with a known hash.
 * Test seam: not compiled into the release binary (apps/agent/src/test-seams.ts), so the
 * condition below must stay spelled out here.
 */
export function localCatalog(env: Env = process.env): readonly MacCatalogEntry[] {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const override = env.NODE_ENV === "test" ? (env.MANTHAN_TEST_CATALOG || "").trim() : "";
    if (override) return JSON.parse(readFileSync(override, "utf8")) as MacCatalogEntry[];
  }
  return MAC_CATALOG;
}

/** A memory reading of this Mac, GiB (RAM, memory free now, Metal working-set limit). */
export type MemoryReading = { ramGb: number; availableGb: number | null; wiredCapGb: number | null };

/**
 * The memory readings the local memory policy uses, replaced under `NODE_ENV=test` only by
 * `MANTHAN_TEST_MEMORY` ("<ram>:<free now>[:<Metal limit>]", GiB; an empty field means unknown), so
 * a test can drive the refusal paths without filling this Mac's memory. Several readings separated
 * by ";" are returned one per read, the last one repeating (memory that settles after a run). Test
 * seam: not compiled into the release binary (apps/agent/src/test-seams.ts), so the condition stays
 * spelled out here.
 */
export function testMemoryReadings(env: Env = process.env): MemoryReading[] | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const raw = env.NODE_ENV === "test" ? (env.MANTHAN_TEST_MEMORY || "").trim() : "";
    if (!raw) return null;
    const out: MemoryReading[] = [];
    for (const one of raw.split(";")) {
      const [ram, free, wired] = one.split(":").map((v) => (v == null || v.trim() === "" ? null : Number(v)));
      const ok = (n: number | null | undefined): n is number => n != null && Number.isFinite(n) && n > 0;
      if (!ok(ram)) return null;
      out.push({ ramGb: ram, availableGb: ok(free) ? free : null, wiredCapGb: ok(wired) ? wired : null });
    }
    return out.length ? out : null;
  }
  return null;
}

let testMemoryReadIndex = 0;

/** The next test memory reading (see `testMemoryReadings`); null without the seam. */
export function testMemoryReading(env: Env = process.env): MemoryReading | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const all = testMemoryReadings(env);
    if (!all) return null;
    const r = all[Math.min(testMemoryReadIndex, all.length - 1)]!;
    if (all.length > 1) testMemoryReadIndex += 1;
    return r;
  }
  return null;
}

/**
 * How long `serve` waits for memory to settle before an "occupied" refusal, and how often it reads
 * again, ms. Under the memory test seam: no wait for a single fixed reading (it cannot change), and
 * `MANTHAN_TEST_MEMORY_SETTLE_MS` (NODE_ENV=test only) shortens the wait for a sequence.
 */
export function localMemorySettleMs(env: Env = process.env): { maxMs: number; stepMs: number } {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const all = testMemoryReadings(env);
    if (all) {
      if (all.length < 2) return { maxMs: 0, stepMs: 0 };
      const raw = Number((env.MANTHAN_TEST_MEMORY_SETTLE_MS || "").trim());
      const maxMs = Number.isFinite(raw) && raw > 0 ? raw : 20_000;
      return { maxMs, stepMs: Math.min(2_000, Math.max(50, Math.floor(maxMs / 4))) };
    }
  }
  return { maxMs: 20_000, stepMs: 2_000 };
}

/* ------------------------------------------------------------------ the previous start of a model */

/** What `serve` read when it last started a model build (for the next start's memory check). */
export type LastLocalStart = { file: string; at: number; availableGb: number | null; fileCacheGb: number | null };

export function lastLocalStartPath(env: Env = process.env): string {
  return join(localStateDir(env), "last-local-start.json");
}

export function readLastLocalStart(env: Env = process.env): LastLocalStart | null {
  try {
    const j = JSON.parse(readFileSync(lastLocalStartPath(env), "utf8")) as Partial<LastLocalStart>;
    if (typeof j.file !== "string" || typeof j.at !== "number") return null;
    const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
    return { file: j.file, at: j.at, availableGb: num(j.availableGb), fileCacheGb: num(j.fileCacheGb) };
  } catch {
    return null;
  }
}

export function writeLastLocalStart(rec: LastLocalStart, env: Env = process.env): void {
  try {
    mkdirSync(dirname(lastLocalStartPath(env)), { recursive: true });
    writeFileSync(lastLocalStartPath(env), `${JSON.stringify(rec)}\n`, { mode: 0o600 });
  } catch {
    // Only a hint for the next start.
  }
}

/**
 * Where model files come from. Under `NODE_ENV=test` only, `MANTHAN_TEST_MODEL_ORIGIN` (a loopback
 * http origin) replaces the upstream host, so a test never leaves the machine. Test seam: not
 * compiled into the release binary (apps/agent/src/test-seams.ts).
 */
export function modelOrigin(env: Env = process.env): string {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    if (env.NODE_ENV !== "test") return MODEL_ORIGIN;
    const raw = (env.MANTHAN_TEST_MODEL_ORIGIN || "").trim().replace(/\/+$/, "");
    if (!raw) return MODEL_ORIGIN;
    try {
      const u = new URL(raw);
      return u.protocol === "http:" && isLoopbackHost(u.hostname) ? raw : MODEL_ORIGIN;
    } catch {
      return MODEL_ORIGIN;
    }
  }
  return MODEL_ORIGIN;
}

/** A pinned catalog URL with the origin in force (identity outside tests). */
export function downloadUrlFor(url: string, env: Env = process.env): string {
  const origin = modelOrigin(env);
  return origin !== MODEL_ORIGIN && url.startsWith(`${MODEL_ORIGIN}/`) ? origin + url.slice(MODEL_ORIGIN.length) : url;
}

export type LocalModelPick = { entry: MacCatalogEntry; build: MacGgufBuild };

function norm(id: string): string {
  return String(id || "").trim().toLowerCase();
}

/**
 * The catalog build behind a model id: a preset id names its build; an entry id takes `quant`,
 * else the build the catalog plans for this machine's memory, else the entry's first build.
 */
export function findLocalModel(opts: {
  catalog: readonly MacCatalogEntry[];
  id: string;
  quant?: string | null;
  ramGb?: number | null;
  /** The measured Metal limit (GiB), as the serve memory policy reads it; null: the default 2/3 of RAM. */
  wiredCapGb?: number | null;
}): LocalModelPick {
  const key = norm(opts.id);
  if (!key) throw new LocalModelError("Name a model. `manthan models` lists the ids.", 2);
  let entry = opts.catalog.find((e) => norm(e.id) === key);
  let presetBuild: MacGgufBuild | null = null;
  if (!entry) {
    for (const e of opts.catalog) {
      const hit = e.builds.find((b) => (b.presetIds ?? []).some((p) => norm(p) === key));
      if (hit) {
        entry = e;
        presetBuild = hit;
        break;
      }
    }
  }
  if (!entry) {
    throw new LocalModelError(`${opts.id} is not in the model catalog. \`manthan models\` lists the ids.`, 2);
  }
  if (opts.quant) {
    const build = findBuild(entry, opts.quant);
    if (!build) {
      throw new LocalModelError(
        `${entry.id} has no ${opts.quant} build. Available: ${entry.builds.map((b) => b.quant).join(", ")}.`,
        2,
      );
    }
    return { entry, build };
  }
  if (presetBuild) return { entry, build: presetBuild };
  const planned =
    opts.ramGb && opts.catalog === MAC_CATALOG ? macBuildForTier(entry.id, opts.ramGb) : null;
  const build = planned ?? entry.builds[0];
  if (!build) throw new LocalModelError(`${entry.id} has no downloadable build.`, 2);
  return { entry, build: opts.ramGb ? buildThisMacCanRun(entry, build, opts.ramGb, opts.wiredCapGb ?? null) : build };
}

/**
 * The default build, never one this Mac's physical memory cannot run. The catalog tier table is a
 * static estimate; the serve memory policy (`localMemoryFit`, the same judgment `serve` refuses
 * with) decides. When it says the planned build does not fit this Mac even with nothing else
 * running, the largest smaller build that does fit is the default instead, so `pull` never
 * downloads a build `serve` then refuses (Qwen3.6 35B-A3B Q4_K_M, 22.3 GB, on 32 GB: 9 Dec 2026).
 * Judged at physical memory only (no live reading): closing apps can free memory, buying it cannot.
 * The Metal limit is the measured one when given (serve, models and doctor judge with it too), so
 * a Mac whose limit was raised keeps the larger tier build serve accepts.
 * An explicit `--quant` or preset id is never changed. Without memory facts the plan stands.
 */
export function buildThisMacCanRun(entry: MacCatalogEntry, planned: MacGgufBuild, ramGb: number, wiredCapGb: number | null = null): MacGgufBuild {
  if (!entry.memory) return planned;
  const fits = (b: MacGgufBuild) =>
    localMemoryFit({
      ramGb,
      wiredCapGb,
      availableGb: null,
      weightsBytes: b.sizeBytes,
      arch: entry.memory!,
      nativeCtx: entry.nativeContext,
      minCtx: localMinUsableCtx(entry),
      ctx: null,
      ctxTyped: false,
    }).verdict !== "too_large";
  if (fits(planned)) return planned;
  const smaller = entry.builds.filter((b) => b.sizeBytes < planned.sizeBytes).sort((a, b) => b.sizeBytes - a.sizeBytes);
  return smaller.find(fits) ?? planned;
}

/** The id the agent is started with for a build: its preset when it has one, else the file path. */
export function runIdForBuild(build: MacGgufBuild, modelsDir: string, isKnownPreset: (id: string) => boolean): string {
  const preset = macPresetIdForBuild(build);
  return preset && isKnownPreset(preset) ? preset : join(modelsDir, build.file);
}

export function buildPresent(build: MacGgufBuild, modelsDir: string, minBytes = 1_000_000): boolean {
  return buildFiles(build).every((f) => {
    try {
      return statSync(join(modelsDir, f)).size >= minBytes;
    } catch {
      return false;
    }
  });
}

/* ------------------------------------------------------------------ what the public build offers */

/** True when the catalog records no licence for the model's weights ("none declared"). */
export function licenseUndeclared(entry: Pick<MacCatalogEntry, "license">): boolean {
  const l = norm(entry.license);
  return !l || l === "none declared" || l === "none" || l === "unknown" || l === "unspecified";
}

/**
 * Why the public build does not download or serve an entry, or null when it does. Customer-hidden
 * entries (kept only so older account setups still start) and entries whose licence is undeclared
 * are not offered there. The account (commercial) build offers every entry, as before.
 */
export function notOfferedReason(
  entry: MacCatalogEntry,
  distribution: Distribution = distributionForBuild(),
): string | null {
  if (distribution !== "public") return null;
  if (licenseUndeclared(entry)) return "its licence is not declared";
  if (entry.lifecycle === "hidden") {
    const why = (entry.lifecycleReason ?? entry.limitations[0] ?? "").trim().replace(/[.\s]+$/, "");
    return why || "kept only for older setups";
  }
  return null;
}

/** Refuse (exit 2) a model the public build does not offer; a no-op in the account build. */
export function assertOfferedInBuild(entry: MacCatalogEntry, distribution: Distribution = distributionForBuild()): void {
  const why = notOfferedReason(entry, distribution);
  if (why) {
    throw new LocalModelError(`${entry.id} is not offered in this build: ${why}. \`manthan models\` lists the models you can download.`, 2);
  }
}

/* ------------------------------------------------------------------ licence consent */

export type AcceptedLicenses = Record<string, { license: string; acceptedAt: string }>;

export function readAcceptedLicenses(path: string): AcceptedLicenses {
  try {
    if (!existsSync(path)) return {};
    const raw = JSON.parse(readFileSync(path, "utf8")) as AcceptedLicenses;
    return raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
  } catch {
    return {};
  }
}

export function recordAcceptedLicense(path: string, entry: MacCatalogEntry, now: Date = new Date()): void {
  const all = readAcceptedLicenses(path);
  all[entry.id] = { license: entry.license, acceptedAt: now.toISOString() };
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  writeFileSync(path, `${JSON.stringify(all, null, 2)}\n`, { mode: 0o600 });
  chmodSync(path, 0o600);
}

/** What the user reads before the first download of a model. */
export function licenseNotice(pick: LocalModelPick): string {
  const { entry, build } = pick;
  const gb = build.sizeBytes > 0 ? `${(build.sizeBytes / 1e9).toFixed(1)} GB` : "size unknown";
  return [
    `${entry.displayName} (${entry.id}), ${build.quant}, ${gb}`,
    `  Developer:  ${entry.developer}`,
    `  Licence:    ${entry.license}`,
    ...(entry.licenseNote ? [`  Note:       ${entry.licenseNote}`] : []),
    `  Source:     ${MODEL_ORIGIN}/${build.hfRepo} (revision ${build.revision.slice(0, 12)})`,
    "You are responsible for following the model's licence.",
  ].join("\n");
}

/* ------------------------------------------------------------------ verify a present file */

/** Files at least this big print hashing progress. */
const PROGRESS_MIN_BYTES = 256 * 1024 * 1024;

/** Streamed sha256 that logs every quarter of a large file (the hash given to verifyBuildSha256). */
function hashWithProgress(log: (line: string) => void): (path: string) => Promise<string> {
  return (path) =>
    new Promise((resolve, reject) => {
      const total = statSync(path).size;
      const h = createHash("sha256");
      let seen = 0;
      let next = 25;
      createReadStream(path)
        .on("data", (c) => {
          h.update(c);
          seen += c.length;
          while (total >= PROGRESS_MIN_BYTES && next < 100 && seen * 100 >= total * next) {
            log(`[manthan]   ${next}%`);
            next += 25;
          }
        })
        .on("error", reject)
        .on("end", () => resolve(h.digest("hex")));
    });
}

/**
 * Check a build already on disk against its catalog pin before it is reported present or loaded:
 * total size first (the same tolerance as the downloaded-builds scan), then the sha256 of the first
 * file through the runtime's verifier. A successful hash is recorded for that size and mtime
 * (`model-verify.json` in the state folder, mode 0600), so later checks are instant until the
 * file changes; a stale record is ignored and the file is hashed again.
 */
export async function verifyPresentBuild(
  build: MacGgufBuild,
  modelsDir: string,
  log: (line: string) => void = (l) => console.log(l),
): Promise<{ ok: true } | { ok: false; reason: string }> {
  const path = join(modelsDir, build.file);
  let size = 0;
  for (const f of buildFiles(build)) size += statSync(join(modelsDir, f)).size;
  if (build.sizeBytes > 0 && Math.abs(size - build.sizeBytes) > Math.max(4096, build.sizeBytes * 0.001)) {
    return { ok: false, reason: `size ${size} bytes, expected ${build.sizeBytes} (truncated or a different file)` };
  }
  const cached = recordedSha256(path) !== null;
  const started = Date.now();
  if (!cached) log(`[manthan] checking ${path} (${(size / 1e9).toFixed(1)} GB) against the catalog sha256...`);
  const v = await verifyBuildSha256(build, path, hashWithProgress(log));
  if (!cached) {
    privateVerifyRecord();
    log(`[manthan] sha256 ${v.ok ? "verified" : "checked"} in ${((Date.now() - started) / 1000).toFixed(1)} s`);
  }
  return v.ok ? { ok: true } : { ok: false, reason: `expected sha256 ${build.sha256.toLowerCase()}, got ${v.got}` };
}

/** The hash record holds local paths: owner-only, like the other state files. */
function privateVerifyRecord(): void {
  try {
    chmodSync(buildVerifyCachePath(), 0o600);
  } catch {
    // The record is only a cache of a hash.
  }
}

/** Move a file that failed verification aside (`<file>.corrupt`, numbered if taken); never deletes. */
function keepCorrupt(path: string): string {
  let dest = `${path}.corrupt`;
  for (let n = 2; existsSync(dest); n++) dest = `${path}.corrupt.${n}`;
  renameSync(path, dest);
  return dest;
}

/* ------------------------------------------------------------------ pull */

/**
 * A failed download or check, in the user's words: what failed, why (the downloader's own reason)
 * and the next step. `pull` and local `serve` print it instead of a generic start-up error.
 */
export function downloadFailedMessage(id: string, quant: string, err: unknown, quantTyped = false): string {
  const reason = (err instanceof Error ? err.message : String(err)).replace(/\s+/g, " ").trim().replace(/[.\s]+$/, "");
  return (
    `Could not download ${id} (${quant}): ${reason || "unknown error"}. ` +
    `Check the network connection and free disk space, then run \`${pullCommand(id, quantTyped ? quant : null)}\` again ` +
    "(an interrupted download resumes where it stopped)."
  );
}

export type PullResult = { entry: MacCatalogEntry; build: MacGgufBuild; path: string; downloaded: boolean };

/**
 * Make one catalog build present and verified. The first download of a model shows its licence
 * and source and needs a yes (`--yes` answers it for scripts); the answer is recorded. A file
 * already on disk is verified against the catalog pin first (instant when a record for its size
 * and mtime exists); one that fails is kept as `<file>.corrupt` and downloaded again only with a
 * yes. Local `serve` / `run` load a model only through this function.
 */
export async function pullModel(opts: {
  id: string;
  quant?: string | null;
  yes?: boolean;
  modelsDir: string;
  ramGb?: number | null;
  /** Same as findLocalModel: pull and serve must pick the same build. */
  wiredCapGb?: number | null;
  env?: Env;
  /** Ask the user; resolves true for yes. Called only when consent is needed and `yes` is off. */
  confirm: (question: string) => Promise<boolean>;
  /** The downloader (the agent runtime's). */
  download: (url: string, dest: string) => Promise<void>;
  log?: (line: string) => void;
  minBytes?: number;
  /** Free bytes on the volume of a folder (tests). Default: statfs. */
  freeBytes?: (dir: string) => number | null;
  /** Which build is asking (default: this binary's). The public build refuses entries it does not offer. */
  distribution?: Distribution;
}): Promise<PullResult> {
  const env = opts.env ?? process.env;
  const log = opts.log ?? ((l: string) => console.log(l));
  const pick = findLocalModel({ catalog: localCatalog(env), id: opts.id, quant: opts.quant, ramGb: opts.ramGb, wiredCapGb: opts.wiredCapGb });
  const { entry, build } = pick;
  // Before anything on disk is checked or downloaded, and before the licence prompt.
  assertOfferedInBuild(entry, opts.distribution);
  const path = join(opts.modelsDir, build.file);

  let redownload = false;
  if (buildPresent(build, opts.modelsDir, opts.minBytes)) {
    const check = await verifyPresentBuild(build, opts.modelsDir, log);
    if (check.ok) {
      log(`[manthan] ${entry.id} (${build.quant}) is already downloaded and verified: ${path}`);
      return { entry, build, path, downloaded: false };
    }
    const kept = keepCorrupt(path);
    log(`[manthan] ${path} does not match the catalog build of ${entry.id} (${build.quant}): ${check.reason}.`);
    log(`[manthan] It was not used. Kept as ${kept}; nothing was deleted.`);
    if (isOffline(env)) throw new LocalModelError(offlineRefusal(`${entry.id} (${build.quant})`), 1);
    if (!opts.yes && !(await opts.confirm(`Download ${entry.id} (${build.quant}) again? y or n`))) {
      throw new LocalModelError(
        `Not downloaded: ${entry.id} failed verification (kept as ${kept}). Answer y, or pass --yes, to download it again.`,
        1,
      );
    }
    redownload = true;
  }
  if (!redownload && isOffline(env)) throw new LocalModelError(offlineRefusal(`${entry.id} (${build.quant})`), 1);

  const acceptedPath = licensesAcceptedPath(env);
  if (!readAcceptedLicenses(acceptedPath)[entry.id]) {
    log(licenseNotice(pick));
    if (!opts.yes) {
      const ok = await opts.confirm("Download this model? y or n");
      if (!ok) {
        throw new LocalModelError(
          `Not downloaded: ${entry.id} needs a yes to its licence (answer y, or pass --yes in a script).`,
          1,
        );
      }
    }
    recordAcceptedLicense(acceptedPath, entry);
  }

  mkdirSync(opts.modelsDir, { recursive: true });
  assertDiskRoomForDownload(entry.id, build, opts.modelsDir, opts.freeBytes ?? diskFreeBytes);
  let fetched = false;
  let ensured: Awaited<ReturnType<typeof ensureCatalogBuild>>;
  try {
    ensured = await ensureCatalogBuild({
      entry,
      quant: build.quant,
      modelsDir: opts.modelsDir,
      minBytes: opts.minBytes,
      download: async (url, dest) => {
        fetched = true;
        await opts.download(downloadUrlFor(url, env), dest);
      },
      log: (l) => log(`[manthan] ${l}`),
    });
  } catch (err) {
    // Ctrl-C or SIGTERM: not a failure; the CLI says the partial is kept and how to resume.
    if (err instanceof LocalModelError || err instanceof DownloadInterrupted) throw err;
    throw new LocalModelError(downloadFailedMessage(entry.id, build.quant, err, opts.quant != null && opts.quant !== ""), 1);
  }
  privateVerifyRecord();
  if (!ensured) throw new LocalModelError(`${entry.id} has no ${build.quant} build.`, 2);
  log(`[manthan] ${entry.id} (${build.quant}) is ready: ${ensured.path}`);
  return { entry, build, path: ensured.path, downloaded: fetched };
}

/** Space a download must leave free on the models volume, beyond the file itself. */
export const MODEL_DOWNLOAD_FREE_FLOOR_BYTES = 3 * 1024 ** 3;

function diskFreeBytes(dir: string): number | null {
  try {
    const st = statfsSync(dir);
    return Number(st.bavail) * Number(st.bsize);
  } catch {
    return null;
  }
}

/**
 * Refuse a download that would leave the models volume nearly full (an 18 GB file on a disk with
 * 10 GB free used to fill it to zero). A partial file from an earlier try counts as already there.
 * When free space cannot be read the download goes ahead, as before.
 */
export function assertDiskRoomForDownload(
  id: string,
  build: Pick<MacGgufBuild, "quant" | "file" | "sizeBytes">,
  modelsDir: string,
  freeBytes: (dir: string) => number | null,
): void {
  const free = freeBytes(modelsDir);
  if (free == null || !(build.sizeBytes > 0)) return;
  let partial = 0;
  try {
    partial = statSync(join(modelsDir, `${build.file}.partial`)).size;
  } catch {
    // no partial file
  }
  const remaining = Math.max(0, build.sizeBytes - partial);
  const need = remaining + MODEL_DOWNLOAD_FREE_FLOOR_BYTES;
  if (free >= need) return;
  const gb = (b: number) => (b / 1e9).toFixed(1);
  throw new LocalModelError(
    `Not enough disk space to download ${id} (${build.quant}): it needs ${gb(remaining)} GB more, and Manthan keeps ${gb(MODEL_DOWNLOAD_FREE_FLOOR_BYTES)} GB free for macOS. Free now on that disk: ${gb(free)} GB. Free about ${gb(need - free)} GB (\`manthan rm <model>\` removes a downloaded model), then run the same command again. Nothing was downloaded.`,
    1,
  );
}

/* ------------------------------------------------------------------ rm */

function dropVerifyRecords(paths: string[]): void {
  const cache = buildVerifyCachePath();
  try {
    if (!existsSync(cache)) return;
    const all = JSON.parse(readFileSync(cache, "utf8")) as Record<string, unknown>;
    let changed = false;
    for (const p of paths) {
      if (p in all) {
        delete all[p];
        changed = true;
      }
    }
    if (changed) writeFileSync(cache, `${JSON.stringify(all, null, 2)}\n`);
  } catch {
    // The record is only a cache of a hash.
  }
}

/**
 * Local mode keeps a build's saved slot state in its own folder, `<state dir>/slot-cache/<key>`,
 * so `rm` can delete it with the model and `serve` can drop the folders of builds no longer
 * installed. The key is the build's file name without `.gguf`.
 */
export function slotCacheKeyForBuild(build: Pick<MacGgufBuild, "file">): string {
  return build.file.replace(/\.gguf$/i, "").replace(/[^A-Za-z0-9._-]/g, "_").slice(0, 120);
}

/** The local slot-cache root, `<state dir>/slot-cache` (the folder every build's folder sits in). */
export function localSlotCacheDir(env: Env = process.env): string {
  return join(localStateDir(env), "slot-cache");
}

/**
 * Delete a model's downloaded files (every build, or one with `quant`), their partial downloads,
 * their hash records and their saved slot state. Refused while the local server has that model loaded.
 */
export function removeModel(opts: {
  id: string;
  quant?: string | null;
  modelsDir: string;
  env?: Env;
  /** The model the running local server has loaded, or null. */
  loadedModel: string | null;
}): { entry: MacCatalogEntry; removed: string[] } {
  const env = opts.env ?? process.env;
  const catalog = localCatalog(env);
  const { entry } = findLocalModel({ catalog, id: opts.id, quant: opts.quant });
  const builds = opts.quant ? entry.builds.filter((b) => norm(b.quant) === norm(opts.quant || "")) : entry.builds;
  if (opts.loadedModel) {
    const loaded = norm(opts.loadedModel);
    const names = new Set<string>([norm(entry.id)]);
    for (const b of builds) {
      for (const p of b.presetIds ?? []) names.add(norm(p));
      names.add(norm(b.file.replace(/\.gguf$/i, "")));
    }
    if (names.has(loaded)) {
      throw new LocalModelError(
        `${entry.id} is loaded by the running local server. Stop it (Ctrl+C in its terminal), then remove the model.`,
        1,
      );
    }
  }
  const removed: string[] = [];
  const touched: string[] = [];
  for (const b of builds) {
    for (const f of buildFiles(b)) {
      const path = join(opts.modelsDir, f);
      touched.push(path);
      for (const p of [path, `${path}.partial`]) {
        if (!existsSync(p)) continue;
        unlinkSync(p);
        removed.push(p);
      }
    }
  }
  dropVerifyRecords(touched);
  // The build's saved slot state (prompt cache files) goes with it.
  for (const b of builds) {
    const dir = join(localSlotCacheDir(env), slotCacheKeyForBuild(b));
    if (!existsSync(dir)) continue;
    rmSync(dir, { recursive: true, force: true });
    removed.push(dir);
  }
  // MLX weights (`--backend mlx` downloads them to <state>/models/mlx/<id>, as mlxModelDir in
  // apps/agent/src/mlx-runtime.ts) go too, unless one GGUF build was named with --quant.
  if (!opts.quant) {
    const mlxDir = join(manthanStateDir(env as NodeJS.ProcessEnv), "models", "mlx", entry.id);
    if (existsSync(mlxDir)) {
      rmSync(mlxDir, { recursive: true, force: true });
      removed.push(mlxDir);
    }
  }
  return { entry, removed };
}

/* ------------------------------------------------------------------ ps / status */

export type LocalServerStatus =
  | { running: false; stale: boolean; state: LocalServerState | null }
  | { running: true; state: LocalServerState; health: Record<string, unknown> };

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** The local server on this machine: its state file, and what `/health` says when it answers. */
/** Path of the lock that allows one `manthan serve` per state folder. */
export function serveLockPath(env: Env = process.env): string {
  return join(localStateDir(env), "serve.lock");
}

export type ServeLockHolder = { pid: number; port: number | null; startedAt: string };

/**
 * Take the single-serve lock, or report who holds it. Two serves in one state folder share the
 * engine record and the shutdown cleanup, so a second one would stop the first one's model: it is
 * refused instead. A lock whose process is gone is taken over. Created with O_EXCL, so two serves
 * starting at the same moment cannot both win.
 */
export function acquireServeLock(port: number | null, env: Env = process.env): { ok: true; release: () => void } | { ok: false; holder: ServeLockHolder } {
  const path = serveLockPath(env);
  mkdirSync(dirname(path), { recursive: true });
  const body = JSON.stringify({ pid: process.pid, port, startedAt: new Date().toISOString() });
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      writeFileSync(path, body, { flag: "wx", mode: 0o600 });
      const release = () => {
        try {
          const cur = JSON.parse(readFileSync(path, "utf8")) as ServeLockHolder;
          if (cur.pid === process.pid) unlinkSync(path);
        } catch {
          // already gone
        }
      };
      process.on("exit", release);
      return { ok: true, release };
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
      let holder: ServeLockHolder | null = null;
      try {
        holder = JSON.parse(readFileSync(path, "utf8")) as ServeLockHolder;
      } catch {
        holder = null;
      }
      if (holder && Number.isInteger(holder.pid) && holder.pid !== process.pid && pidAlive(holder.pid)) return { ok: false, holder };
      // Left behind by a serve that is gone (or unreadable): take it over.
      try {
        unlinkSync(path);
      } catch {
        // another serve took it over first; the next attempt sees its lock
      }
    }
  }
  const holder = JSON.parse(readFileSync(path, "utf8")) as ServeLockHolder;
  return { ok: false, holder };
}

export function serveLockRefusal(holder: ServeLockHolder): string {
  const where = holder.port ? ` on port ${holder.port}` : "";
  return `Manthan is already serving${where} (pid ${holder.pid}). Only one \`manthan serve\` runs at a time: stop it (Ctrl-C in its terminal), then start again. Nothing was started.`;
}

export async function localServerStatus(opts: {
  env?: Env;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
} = {}): Promise<LocalServerStatus> {
  const state = readLocalServerState(localServerStatePath(opts.env ?? process.env));
  if (!state) return { running: false, stale: false, state: null };
  if (!pidAlive(state.pid)) return { running: false, stale: true, state };
  const host = isLoopbackHost(state.host) ? state.host : "127.0.0.1";
  const url = `http://${host.includes(":") ? `[${host}]` : host}:${state.port}/health`;
  try {
    const res = await (opts.fetchImpl ?? fetch)(url, { signal: AbortSignal.timeout(opts.timeoutMs ?? 3000) });
    if (!res.ok) return { running: false, stale: false, state };
    return { running: true, state, health: (await res.json()) as Record<string, unknown> };
  } catch {
    return { running: false, stale: false, state };
  }
}

export function formatLocalServerStatus(status: LocalServerStatus): string {
  if (!status.running) {
    if (!status.state) return "[manthan] No local server is running. Start one with `manthan serve`.";
    return status.stale
      ? `[manthan] No local server is running (a state file from pid ${status.state.pid} was left behind).`
      : `[manthan] A local server (pid ${status.state.pid}, port ${status.state.port}) is recorded but does not answer.`;
  }
  const { state, health } = status;
  const slots = (health.slots || {}) as { total?: number; active?: number; queued?: number };
  const backendLine = state.backend ? `\nBackend: ${state.backend === "mlx" ? "MLX" : "llama.cpp"}` : "";
  return [
    "MODEL                    PID      PORT   CONTEXT  SLOTS  ACTIVE  QUEUED  READY",
    [
      String(health.model ?? state.model).padEnd(24),
      String(state.pid).padEnd(8),
      String(state.port).padEnd(6),
      String(health.ctx ?? state.ctx ?? "-").padEnd(8),
      String(slots.total ?? "-").padEnd(6),
      String(slots.active ?? "-").padEnd(7),
      String(slots.queued ?? "-").padEnd(7),
      health.ready === true ? "yes" : "no",
    ].join(" "),
  ].join("\n") + backendLine;
}

/* ------------------------------------------------------------------ models (licence table) */

/** Ids, builds on disk, and licences: the part of `manthan models` that local mode adds. */
export function formatLicenseTable(
  catalog: readonly MacCatalogEntry[],
  modelsDir: string,
  distribution: Distribution = distributionForBuild(),
): string {
  const idW = Math.max(8, ...catalog.map((e) => e.id.length));
  const licW = Math.max(7, ...catalog.map((e) => e.license.length));
  const lines = ["", `${"MODEL ID".padEnd(idW)}  ${"LICENCE".padEnd(licW)}  ON DISK  NOTE`];
  for (const e of catalog) {
    const onDisk = e.builds.filter((b) => buildPresent(b, modelsDir)).map((b) => b.quant);
    // `--all` also lists entries kept only so older setups still start: say so, with the reason.
    // The public build does not download or serve those (or any entry without a licence).
    const notOffered = notOfferedReason(e, distribution);
    const note = notOffered
      ? `Not offered: ${notOffered}.`
      : e.lifecycle === "hidden"
        ? `Not offered for new setups: ${e.lifecycleReason ?? e.limitations[0] ?? "kept for older setups"}`
        : (e.licenseNote ?? "");
    lines.push(
      `${e.id.padEnd(idW)}  ${e.license.padEnd(licW)}  ${(onDisk.length ? onDisk.join(",") : "-").padEnd(7)}  ${note}`.trimEnd(),
    );
  }
  lines.push("");
  lines.push("manthan pull <model id>     download a model (pinned revision, sha256 verified)");
  lines.push("manthan serve <model id>    serve it on this machine");
  return lines.join("\n");
}
