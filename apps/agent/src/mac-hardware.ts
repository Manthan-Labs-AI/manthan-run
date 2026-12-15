/**
 * macOS hardware probes for the Mac recommendation engine. darwin only; every
 * other platform returns `null` and runs no command (Linux vLLM path unchanged).
 *
 * Static facts (chip, GPU cores, memsize) are read once per process. Live facts
 * (pressure, swap, vm_stat) are re-read at most every LIVE_TTL_MS. Nothing here
 * spawns llama-server: the Metal budget comes from the `--list-devices` call the
 * sidecar placement already makes, or a llama log line, cached on disk.
 */
import { testMachineMemory } from "./test-memory-seam";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  createReadStream,
  existsSync,
  mkdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { MacCatalogEntry } from "../../../shared/mac-catalog-types";
import {
  bytesToGib,
  parseChipBrand,
  parseIoregGpuCores,
  parseLlamaLogWorkingSetMib,
  parseMemBytes,
  parsePressureLevel,
  parseSwapUsedMib,
  parseVmStatAvailableBytes,
  parseVmStatCountedCacheBytes,
  parseVmStatUnavailableFileCacheBytes,
  parseWiredLimitMb,
  type MacActiveWeights,
  type MacDownloadedBuild,
  type MacGpuBudgetSource,
  type MacHardwareFacts,
  type MacMeasuredDecode,
} from "../../../shared/mac-hardware";
import { manthanStateDir } from "../../../shared/state-dir";

export type CommandRunner = (cmd: string, args: string[]) => string | null;

const defaultRunner: CommandRunner = (cmd, args) => {
  try {
    const r = spawnSync(cmd, args, { encoding: "utf8", timeout: 2000 });
    if (r.status !== 0 || typeof r.stdout !== "string") return null;
    return r.stdout;
  } catch {
    return null;
  }
};

function stateDir(): string {
  return process.env.MANTHAN_STATE_DIR?.trim() || manthanStateDir();
}

export function metalBudgetCachePath(): string {
  return join(stateDir(), "metal-budget.json");
}

export function measuredDecodePath(): string {
  return join(stateDir(), "measured-decode.json");
}

export function buildVerifyCachePath(): string {
  return join(stateDir(), "model-verify.json");
}

function readJson<T>(path: string): T | null {
  try {
    if (!existsSync(path)) return null;
    return JSON.parse(readFileSync(path, "utf8")) as T;
  } catch {
    return null;
  }
}

function writeJson(path: string, value: unknown): void {
  try {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, JSON.stringify(value, null, 2));
  } catch {
    /* best effort */
  }
}

// ---------------------------------------------------------------- Metal budget

type MetalBudgetRecord = {
  mib: number;
  source: MacGpuBudgetSource;
  memBytes: number | null;
  wiredLimitMb: number | null;
  at: number;
};

/**
 * Remember a real Metal budget reading. Keyed by memsize + wired limit so a
 * changed `iogpu.wired_limit_mb` (or a moved state dir) never reuses a stale value.
 */
export function recordMetalBudget(
  mib: number,
  source: MacGpuBudgetSource,
  runner: CommandRunner = defaultRunner,
  platform: NodeJS.Platform = process.platform,
): void {
  if (platform !== "darwin" || !(mib > 0)) return;
  const memBytes = parseMemBytes(runner("sysctl", ["-n", "hw.memsize"]));
  const wiredLimitMb = parseWiredLimitMb(runner("sysctl", ["-n", "iogpu.wired_limit_mb"]));
  writeJson(metalBudgetCachePath(), {
    mib: Math.floor(mib),
    source,
    memBytes,
    wiredLimitMb,
    at: Date.now(),
  } satisfies MetalBudgetRecord);
}

/** Cached Metal budget when it still matches this machine's memsize and wired limit. */
export function readMetalBudget(
  memBytes: number | null,
  wiredLimitMb: number | null,
): { mib: number; source: MacGpuBudgetSource } | null {
  const rec = readJson<MetalBudgetRecord>(metalBudgetCachePath());
  if (!rec || !(rec.mib > 0)) return null;
  if (memBytes != null && rec.memBytes != null && rec.memBytes !== memBytes) return null;
  if ((rec.wiredLimitMb ?? 0) !== (wiredLimitMb ?? 0)) return null;
  return { mib: rec.mib, source: rec.source };
}

// ---------------------------------------------------------------- probes

let staticCache: Pick<
  MacHardwareFacts,
  "chipBrand" | "chipFamily" | "chipTier" | "gpuCores" | "memBytes" | "macosVersion"
> | null = null;
let liveCache: { at: number; facts: MacHardwareFacts } | null = null;
const LIVE_TTL_MS = 10_000;

/** Test hook. */
export function resetMacHardwareCache(): void {
  staticCache = null;
  liveCache = null;
  downloadCache = null;
}

function staticFacts(runner: CommandRunner) {
  if (staticCache) return staticCache;
  const brand = (runner("sysctl", ["-n", "machdep.cpu.brand_string"]) || "").trim();
  const chip = parseChipBrand(brand);
  const cores = parseIoregGpuCores(runner("ioreg", ["-rc", "AGXAccelerator", "-d1"]));
  const memBytes = parseMemBytes(runner("sysctl", ["-n", "hw.memsize"]));
  const macosVersion = (runner("sw_vers", ["-productVersion"]) || "").trim();
  staticCache = {
    ...(/^\d{1,3}(\.\d{1,4}){0,3}$/.test(macosVersion) ? { macosVersion } : {}),
    ...(brand ? { chipBrand: brand } : {}),
    ...(chip ? { chipFamily: chip.family, chipTier: chip.tier } : {}),
    ...(cores != null ? { gpuCores: cores } : {}),
    ...(memBytes != null ? { memBytes } : {}),
  };
  return staticCache;
}

/**
 * The file cache now that is not counted as available memory (vm_stat file-backed pages minus the
 * inactive, speculative and purgeable pages), GiB; null off macOS or when unknown. Read only by the
 * local memory policy of `serve` (never part of the reported facts). The total file cache alone
 * missed a model file that was already cached and only moved from inactive to active when the
 * engine mapped it (a release-candidate run, 8 Dec 2026: Qwen3.6 35B-A3B restart refused). Never throws.
 */
export function readMacFileCacheGb(opts?: { runner?: CommandRunner; platform?: NodeJS.Platform }): number | null {
  if ((opts?.platform ?? process.platform) !== "darwin") return null;
  try {
    const bytes = parseVmStatUnavailableFileCacheBytes((opts?.runner ?? defaultRunner)("vm_stat", []));
    return bytes != null ? bytesToGib(bytes) : null;
  } catch {
    return null;
  }
}

/**
 * vm_stat inactive + speculative + purgeable pages now, GiB, unrounded; null off macOS or when
 * unknown. Read only by the local memory policy of `serve` (`localResidentModelCreditGb`). Never throws.
 */
export function readMacCountedCacheGb(opts?: { runner?: CommandRunner; platform?: NodeJS.Platform }): number | null {
  if ((opts?.platform ?? process.platform) !== "darwin") return null;
  try {
    const bytes = parseVmStatCountedCacheBytes((opts?.runner ?? defaultRunner)("vm_stat", []));
    return bytes != null ? bytes / 1024 ** 3 : null;
  } catch {
    return null;
  }
}

/**
 * Chip, cores, memory, GPU budget, pressure, swap, available memory.
 * Returns null off macOS. Never throws.
 */
export function detectMacHardware(opts?: {
  runner?: CommandRunner;
  platform?: NodeJS.Platform;
  force?: boolean;
}): MacHardwareFacts | null {
  const platform = opts?.platform ?? process.platform;
  if (platform !== "darwin") return null;
  const runner = opts?.runner ?? defaultRunner;
  const now = Date.now();
  if (!opts?.force && liveCache && now - liveCache.at < LIVE_TTL_MS) return liveCache.facts;
  try {
    const st = staticFacts(runner);
    const wiredLimitMb = parseWiredLimitMb(runner("sysctl", ["-n", "iogpu.wired_limit_mb"]));
    const pressure = parsePressureLevel(
      runner("sysctl", ["-n", "kern.memorystatus_vm_pressure_level"]),
    );
    const swapUsedMib = parseSwapUsedMib(runner("sysctl", ["-n", "vm.swapusage"]));
    const availBytes = parseVmStatAvailableBytes(runner("vm_stat", []));
    const facts: MacHardwareFacts = { ...st };
    if (wiredLimitMb != null) facts.wiredLimitMb = wiredLimitMb;
    if (wiredLimitMb != null && wiredLimitMb > 0) {
      // A user-set wired limit is the cap macOS enforces.
      facts.gpuBudgetMib = wiredLimitMb;
      facts.gpuBudgetSource = "wired_limit_override";
    } else {
      const cached = readMetalBudget(st.memBytes ?? null, wiredLimitMb);
      if (cached) {
        facts.gpuBudgetMib = cached.mib;
        facts.gpuBudgetSource = cached.source;
      }
    }
    if (pressure) facts.pressure = pressure;
    if (swapUsedMib != null) facts.swapUsedMib = swapUsedMib;
    if (availBytes != null) facts.availableGb = bytesToGib(availBytes);
    // Test seam (NODE_ENV=test only, compiled out of the release binary): the same machine as MANTHAN_TEST_MEMORY.
    const fake = testMachineMemory();
    if (fake) {
      facts.memBytes = Math.round(fake.ramGb * 1024 ** 3);
      if (fake.freeGb != null) facts.availableGb = fake.freeGb;
      else delete facts.availableGb;
      if (fake.wiredGb != null) {
        facts.gpuBudgetMib = Math.round(fake.wiredGb * 1024);
        facts.gpuBudgetSource = "list_devices";
      } else {
        delete facts.gpuBudgetMib;
        delete facts.gpuBudgetSource;
      }
    }
    liveCache = { at: now, facts };
    return facts;
  } catch {
    return null;
  }
}

// ---------------------------------------------------------------- measured decode

type MeasuredStore = Record<string, { modelId: string; quant: string | null; samples: number[]; at: number }>;
const MEASURE_KEEP = 9;

/**
 * Record a decode speed llama.cpp reported (`timings.predicted_per_second`).
 * Short replies are skipped (a few tokens do not measure decode).
 */
export function recordMeasuredDecode(opts: {
  modelId: string;
  quant?: string | null;
  tokS: number | null | undefined;
  tokensOut: number | null | undefined;
  platform?: NodeJS.Platform;
}): void {
  if ((opts.platform ?? process.platform) !== "darwin") return;
  const tokS = Number(opts.tokS);
  if (!Number.isFinite(tokS) || tokS <= 0 || tokS > 10_000) return;
  if (!(Number(opts.tokensOut) >= 32)) return;
  const path = measuredDecodePath();
  const store = readJson<MeasuredStore>(path) || {};
  const key = `${opts.modelId}|${opts.quant ?? ""}`;
  const row = store[key] || { modelId: opts.modelId, quant: opts.quant ?? null, samples: [], at: 0 };
  row.samples = [...row.samples, Math.round(tokS * 10) / 10].slice(-MEASURE_KEEP);
  row.at = Date.now();
  store[key] = row;
  writeJson(path, store);
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid]! : (s[mid - 1]! + s[mid]!) / 2;
}

/** Recorded decode speeds (real llama timings only). Empty when none. */
export function readMeasuredDecode(): MacMeasuredDecode[] {
  const store = readJson<MeasuredStore>(measuredDecodePath());
  if (!store) return [];
  const out: MacMeasuredDecode[] = [];
  for (const row of Object.values(store)) {
    if (!row || !Array.isArray(row.samples) || row.samples.length === 0) continue;
    out.push({
      modelId: row.modelId,
      quant: row.quant ?? null,
      tokS: Math.round(median(row.samples) * 10) / 10,
      samples: row.samples.length,
      at: row.at,
    });
  }
  return out;
}

// ---------------------------------------------------------------- downloaded builds

type VerifyRecord = Record<string, { size: number; mtimeMs: number; sha256: string }>;
let downloadCache: { at: number; dir: string; rows: MacDownloadedBuild[] } | null = null;
const DOWNLOAD_TTL_MS = 60_000;

/** Files of a build that must all be present. */
export function buildFiles(b: { file: string; extraFiles?: string[] }): string[] {
  return [b.file, ...(b.extraFiles ?? [])];
}

/** Recorded sha256 for this exact file (size + mtime). Never hashes. */
export function recordedSha256(path: string): string | null {
  try {
    const st = statSync(path);
    const rec = readJson<VerifyRecord>(buildVerifyCachePath())?.[path];
    if (rec && rec.size === st.size && rec.mtimeMs === st.mtimeMs) return rec.sha256;
  } catch {
    /* missing */
  }
  return null;
}

/** Store a sha256 computed elsewhere (the download path) for this size + mtime. */
export function rememberSha256(path: string, sha256: string): void {
  try {
    const st = statSync(path);
    const all = readJson<VerifyRecord>(buildVerifyCachePath()) || {};
    all[path] = { size: st.size, mtimeMs: st.mtimeMs, sha256: sha256.toLowerCase() };
    writeJson(buildVerifyCachePath(), all);
  } catch {
    /* best effort */
  }
}

/** Streamed sha256 of a file (multi-GB safe). */
export function sha256FileStream(path: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const h = createHash("sha256");
    createReadStream(path)
      .on("data", (c) => h.update(c))
      .on("error", reject)
      .on("end", () => resolve(h.digest("hex")));
  });
}

/**
 * Catalog builds present in the model cache. Matches by exact file name and
 * size. `verified` comes only from a recorded hash for the same size + mtime;
 * this never re-hashes a multi-GB file.
 */
export function scanDownloadedBuilds(opts: {
  modelsDir: string;
  catalog: readonly MacCatalogEntry[];
  force?: boolean;
}): MacDownloadedBuild[] {
  const now = Date.now();
  if (
    !opts.force &&
    downloadCache &&
    downloadCache.dir === opts.modelsDir &&
    now - downloadCache.at < DOWNLOAD_TTL_MS
  ) {
    return downloadCache.rows;
  }
  const rows: MacDownloadedBuild[] = [];
  for (const entry of opts.catalog) {
    for (const b of entry.builds) {
      const files = buildFiles(b);
      // stat only (shards may sit in a sub-folder); a missing file skips the build.
      let size = 0;
      try {
        for (const f of files) size += statSync(join(opts.modelsDir, f)).size;
      } catch {
        continue;
      }
      // A partial or different file with the same name is not this build.
      if (b.sizeBytes > 0 && Math.abs(size - b.sizeBytes) > Math.max(4096, b.sizeBytes * 0.001)) continue;
      const rec = recordedSha256(join(opts.modelsDir, b.file));
      rows.push({
        modelId: entry.id,
        quant: b.quant,
        file: b.file,
        sizeBytes: size,
        verified: rec == null ? null : rec === b.sha256.toLowerCase(),
      });
    }
  }
  downloadCache = { at: now, dir: opts.modelsDir, rows };
  return rows;
}

/**
 * Watch llama-server startup output for `recommendedMaxWorkingSetSize` and
 * record it once. Handles a line split across chunks.
 */
export function createMetalBudgetLogScanner(
  record: (mib: number) => void = (mib) => recordMetalBudget(mib, "llama_log"),
): { push: (chunk: string) => void; found: () => number | null } {
  let carry = "";
  let found: number | null = null;
  return {
    push(chunk: string) {
      if (found != null) return;
      const text = carry + chunk;
      const mib = parseLlamaLogWorkingSetMib(text);
      if (mib != null) {
        found = mib;
        carry = "";
        record(mib);
        return;
      }
      carry = text.slice(-256);
    },
    found: () => found,
  };
}

// ---------------------------------------------------------------- planner hook

let pinnedBudget: { memGib: number | null; budgetGib: number | null } | undefined;

/**
 * GPU budget (GiB) for the Metal planner, from a measured probe on this Mac.
 * Read once per process and pinned, so the spawn ctx cannot move mid-session.
 * Returns null when the asked RAM is not this Mac's (API shapes, tests) or
 * nothing has been measured yet.
 */
export function thisMacGpuBudgetGib(ramTotalGb: number, opts?: { platform?: NodeJS.Platform }): number | null {
  if ((opts?.platform ?? process.platform) !== "darwin") return null;
  if (pinnedBudget === undefined) {
    const facts = detectMacHardware();
    pinnedBudget = {
      memGib: facts?.memBytes != null ? facts.memBytes / 1024 ** 3 : null,
      budgetGib: facts?.gpuBudgetMib != null ? facts.gpuBudgetMib / 1024 : null,
    };
  }
  const { memGib, budgetGib } = pinnedBudget;
  if (budgetGib == null || memGib == null) return null;
  if (Math.abs(memGib - ramTotalGb) > 0.6) return null;
  return budgetGib;
}

/** Test hook. */
export function resetPinnedGpuBudget(): void {
  pinnedBudget = undefined;
}

/**
 * Cap the Metal planner by this Mac's measured GPU budget. Called by the agent
 * entry and the CLI (`manthan run` / `manthan models`), never at import time.
 * Escape hatch: MANTHAN_GPU_BUDGET_CAP=0 keeps the RAM-only plan.
 */
export function installThisMacGpuBudgetProvider(
  install: (p: ((ramTotalGb: number) => number | null) | null) => void,
): void {
  if (process.platform !== "darwin") return;
  if (/^(0|false|off|no)$/i.test((process.env.MANTHAN_GPU_BUDGET_CAP || "").trim())) return;
  install((ram) => thisMacGpuBudgetGib(ram));
}

// ---------------------------------------------------------------- wire block

let activeWeights: MacActiveWeights | null = null;

/**
 * Record the catalog build the runtime is about to load (weights revision and
 * quant for job execution metadata). null clears it (non-catalog preset).
 */
export function setActiveMacWeights(w: MacActiveWeights | null): void {
  activeWeights = w ? { ...w } : null;
}

export function getActiveMacWeights(): MacActiveWeights | null {
  return activeWeights ? { ...activeWeights } : null;
}

let wireCatalog: readonly MacCatalogEntry[] = [];
let wireModelsDir: string | null = null;

/**
 * Tell the heartbeat which catalog and model folder to scan for downloaded
 * builds. Until set, `downloadedBuilds` is omitted (never guessed).
 */
export function setMacBuildScanSource(opts: { catalog: readonly MacCatalogEntry[]; modelsDir: string } | null): void {
  wireCatalog = opts?.catalog ?? [];
  wireModelsDir = opts?.modelsDir ?? null;
  downloadCache = null;
}

/**
 * The optional `macHardware` block for hello / heartbeat. undefined off macOS,
 * so Linux (vLLM / SGLang) payloads are byte-identical to before.
 */
export function macHardwareWireFacts(opts?: {
  platform?: NodeJS.Platform;
  runner?: CommandRunner;
}): MacHardwareFacts | undefined {
  const platform = opts?.platform ?? process.platform;
  if (platform !== "darwin") return undefined;
  const facts = detectMacHardware({ platform, runner: opts?.runner });
  if (!facts) return undefined;
  const out: MacHardwareFacts = { ...facts };
  if (activeWeights) out.activeWeights = { ...activeWeights };
  try {
    if (wireModelsDir && wireCatalog.length) {
      out.downloadedBuilds = scanDownloadedBuilds({ modelsDir: wireModelsDir, catalog: wireCatalog });
    }
    const measured = readMeasuredDecode();
    if (measured.length) out.measuredDecode = measured;
  } catch {
    /* facts without the extras */
  }
  return out;
}
