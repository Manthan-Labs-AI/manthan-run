/**
 * Apple Silicon hardware facts: pure parsers for macOS probe output and the
 * optional `macHardware` block an agent adds to hello / heartbeat.
 *
 * No I/O here. The agent runs the commands (`apps/agent/src/mac-hardware.ts`);
 * the API sanitizes what arrives (`sanitizeMacHardwareFacts`). Old agents send
 * nothing, which is valid.
 *
 * Probe commands (research doc section 6):
 *   sysctl -n machdep.cpu.brand_string         -> "Apple M1 Pro"
 *   sysctl -n hw.memsize                       -> 34359738368
 *   ioreg -rc AGXAccelerator -d1               -> "gpu-core-count" = 14
 *   sysctl -n iogpu.wired_limit_mb             -> 0 (system default)
 *   sysctl -n kern.memorystatus_vm_pressure_level -> 1 | 2 | 4
 *   sysctl -n vm.swapusage                     -> "total = 19456.00M  used = 18915.25M ..."
 *   vm_stat                                    -> pages free / inactive / speculative / purgeable
 *   llama-server --list-devices                -> "MTL0: Apple M1 Pro (25559 MiB, 25558 MiB free)"
 */

export type MacChipFamily = "M1" | "M2" | "M3" | "M4" | "M5";
export type MacChipTier = "base" | "pro" | "max" | "ultra";
export type MacPressureLevel = "normal" | "warn" | "critical";

/** Where the GPU (Metal working set) budget figure came from. */
export type MacGpuBudgetSource =
  /** `llama-server --list-devices` MTL0 MiB (exact recommendedMaxWorkingSetSize). */
  | "list_devices"
  /** `ggml_metal_init: recommendedMaxWorkingSetSize` in a llama log. */
  | "llama_log"
  /** User set `iogpu.wired_limit_mb` to a non-zero value. */
  | "wired_limit_override";

/** One build of a catalog model found in the local model cache. */
export type MacDownloadedBuild = {
  modelId: string;
  quant: string;
  file: string;
  sizeBytes: number;
  /** sha256 matched the catalog value (checked once per size+mtime). null = not checked. */
  verified: boolean | null;
};

/** A decode speed the agent actually observed from llama.cpp timings. */
export type MacMeasuredDecode = {
  modelId: string;
  quant: string | null;
  /** Median of recent replies (tok/s). */
  tokS: number;
  samples: number;
  /** Epoch ms of the last sample. */
  at: number;
};

/**
 * The catalog build the running llama.cpp loaded (what job records cite as
 * weights revision and quant). Set by the agent after `ensureCatalogBuild`;
 * absent for non-catalog presets and older binaries.
 */
export type MacActiveWeights = {
  modelId: string;
  quant: string;
  /** Pinned Hugging Face commit the file was downloaded from. */
  revision: string;
  file: string;
  /** true = sha256 matched the catalog, false = it did not, null = not checked. */
  sha256Verified: boolean | null;
};

/**
 * Optional Mac facts. Every field is optional; any subset is valid. Values are
 * what the machine reported, never estimates.
 */
export type MacHardwareFacts = {
  chipBrand?: string;
  chipFamily?: MacChipFamily;
  chipTier?: MacChipTier;
  gpuCores?: number;
  /** hw.memsize bytes. */
  memBytes?: number;
  /** Metal working-set budget in MiB, when known from a real probe. */
  gpuBudgetMib?: number;
  gpuBudgetSource?: MacGpuBudgetSource;
  /** iogpu.wired_limit_mb (0 = system default). */
  wiredLimitMb?: number;
  pressure?: MacPressureLevel;
  swapUsedMib?: number;
  /** vm_stat free + inactive + speculative + purgeable, GiB. */
  availableGb?: number;
  downloadedBuilds?: MacDownloadedBuild[];
  measuredDecode?: MacMeasuredDecode[];
  /** `sw_vers -productVersion`, e.g. "15.1.1". */
  macosVersion?: string;
  /** Catalog build the running model loaded. */
  activeWeights?: MacActiveWeights;
};

const GIB = 1024 ** 3;

/** "Apple M3 Max" -> { family: "M3", tier: "max" }. Unknown strings -> null. */
export function parseChipBrand(
  brand: string | null | undefined,
): { family: MacChipFamily; tier: MacChipTier } | null {
  const m = String(brand || "").match(/\bApple\s+M([1-9])\b(?:\s+(Pro|Max|Ultra))?/i);
  if (!m) return null;
  const n = Number(m[1]);
  if (n < 1 || n > 5) return null;
  const tierRaw = (m[2] || "").toLowerCase();
  const tier: MacChipTier =
    tierRaw === "pro" ? "pro" : tierRaw === "max" ? "max" : tierRaw === "ultra" ? "ultra" : "base";
  return { family: `M${n}` as MacChipFamily, tier };
}

/** `ioreg -rc AGXAccelerator -d1` -> 14 (from `"gpu-core-count" = 14`). */
export function parseIoregGpuCores(stdout: string | null | undefined): number | null {
  const m = String(stdout || "").match(/"gpu-core-count"\s*=\s*(\d+)/);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isFinite(n) && n > 0 && n < 1024 ? n : null;
}

/** `sysctl -n kern.memorystatus_vm_pressure_level` -> 1 normal, 2 warn, 4 critical. */
export function parsePressureLevel(raw: string | number | null | undefined): MacPressureLevel | null {
  const n = Number(String(raw ?? "").trim());
  if (!Number.isFinite(n)) return null;
  if (n === 1) return "normal";
  if (n === 2) return "warn";
  if (n === 4) return "critical";
  return null;
}

/** `sysctl -n vm.swapusage` -> used MiB. Accepts M or G suffixes. */
export function parseSwapUsedMib(raw: string | null | undefined): number | null {
  const m = String(raw || "").match(/used\s*=\s*([\d.]+)\s*([KMG])?/i);
  if (!m) return null;
  const v = Number(m[1]);
  if (!Number.isFinite(v)) return null;
  const unit = (m[2] || "M").toUpperCase();
  const mib = unit === "G" ? v * 1024 : unit === "K" ? v / 1024 : v;
  return Math.round(mib * 100) / 100;
}

/** `sysctl -n iogpu.wired_limit_mb` -> MiB (0 = default). */
export function parseWiredLimitMb(raw: string | null | undefined): number | null {
  const t = String(raw ?? "").trim();
  if (!/^\d+$/.test(t)) return null;
  return Number(t);
}

/** `sysctl -n hw.memsize` -> bytes. */
export function parseMemBytes(raw: string | null | undefined): number | null {
  const t = String(raw ?? "").trim();
  if (!/^\d+$/.test(t)) return null;
  const n = Number(t);
  return n > 0 ? n : null;
}

/** vm_stat free + inactive + speculative + purgeable, in bytes. */
export function parseVmStatAvailableBytes(stdout: string | null | undefined): number | null {
  const text = String(stdout || "");
  if (!/Pages free/i.test(text)) return null;
  const pageSizeMatch = text.match(/page size of (\d+) bytes/i);
  const pageSize = pageSizeMatch ? Number(pageSizeMatch[1]) : 16384;
  const num = (label: string) => {
    const m = text.match(new RegExp(`${label}:\\s+(\\d+)`, "i"));
    return m ? Number(m[1]) : 0;
  };
  const pages =
    num("Pages free") + num("Pages inactive") + num("Pages speculative") + num("Pages purgeable");
  return pages * pageSize;
}

/**
 * vm_stat "File-backed pages" (the file cache: pages that hold file contents and can be dropped and
 * read back again), in bytes. null when the line is missing.
 */
export function parseVmStatFileBackedBytes(stdout: string | null | undefined): number | null {
  const text = String(stdout || "");
  const m = text.match(/File-backed pages:\s+(\d+)/i);
  if (!m) return null;
  const pageSizeMatch = text.match(/page size of (\d+) bytes/i);
  return Number(m[1]) * (pageSizeMatch ? Number(pageSizeMatch[1]) : 16384);
}

/**
 * The part of the file cache that `parseVmStatAvailableBytes` does NOT count as available, in bytes:
 * file-backed pages minus the inactive, speculative and purgeable pages (clamped at 0). The inactive
 * count also holds anonymous pages, so this reads low, never high. This is what the local memory
 * policy credits back: when a model file that was already cached (after `pull` or the sha256
 * re-verify) is mapped by the engine, its pages move from inactive to active, so the available
 * memory drops while the total file cache stays the same (Qwen3.6 35B-A3B in a release-candidate run, 8 Dec 2026:
 * file-backed 16.8 -> 16.5 GiB, active 5.8 -> 11.1 GiB, the restart refused). null when unknown.
 */
export function parseVmStatUnavailableFileCacheBytes(stdout: string | null | undefined): number | null {
  const fileBacked = parseVmStatFileBackedBytes(stdout);
  const text = String(stdout || "");
  if (fileBacked == null || !/Pages inactive/i.test(text)) return null;
  const pageSizeMatch = text.match(/page size of (\d+) bytes/i);
  const pageSize = pageSizeMatch ? Number(pageSizeMatch[1]) : 16384;
  const num = (label: string) => {
    const m = text.match(new RegExp(`${label}:\\s+(\\d+)`, "i"));
    return m ? Number(m[1]) : 0;
  };
  const reclaimable = (num("Pages inactive") + num("Pages speculative") + num("Pages purgeable")) * pageSize;
  return Math.max(0, fileBacked - reclaimable);
}

/**
 * vm_stat inactive + speculative + purgeable pages, in bytes: the part of `parseVmStatAvailableBytes`
 * that is not free pages. A model file's cached pages can only be counted as available through
 * these, so the local memory policy subtracts them from the file's resident pages before it credits
 * any (`localResidentModelCreditGb`). null when the reading is missing.
 */
export function parseVmStatCountedCacheBytes(stdout: string | null | undefined): number | null {
  const text = String(stdout || "");
  if (!/Pages inactive/i.test(text)) return null;
  const pageSizeMatch = text.match(/page size of (\d+) bytes/i);
  const pageSize = pageSizeMatch ? Number(pageSizeMatch[1]) : 16384;
  const num = (label: string) => {
    const m = text.match(new RegExp(`${label}:\\s+(\\d+)`, "i"));
    return m ? Number(m[1]) : 0;
  };
  return (num("Pages inactive") + num("Pages speculative") + num("Pages purgeable")) * pageSize;
}

/**
 * `llama-server --list-devices` -> first Metal device budget in MiB.
 * Line: `  MTL0: Apple M1 Pro (25559 MiB, 25558 MiB free)`.
 */
export function parseListDevicesMetalMib(stdout: string | null | undefined): number | null {
  for (const line of String(stdout || "").split("\n")) {
    const m = line.match(/^\s*(?:MTL|Metal)\d*\s*:[^(]*\((\d+)\s*MiB/i);
    if (m) {
      const n = Number(m[1]);
      if (Number.isFinite(n) && n > 0) return n;
    }
  }
  return null;
}

/** `ggml_metal_init: recommendedMaxWorkingSetSize = 26800.60 MB` -> MiB. */
export function parseLlamaLogWorkingSetMib(text: string | null | undefined): number | null {
  const m = String(text || "").match(/recommendedMaxWorkingSetSize\s*=\s*([\d.]+)\s*MB/i);
  if (!m) return null;
  const mb = Number(m[1]);
  if (!Number.isFinite(mb) || mb <= 0) return null;
  // ggml prints MB as bytes / 1e6.
  return Math.floor((mb * 1e6) / (1024 * 1024));
}

export function bytesToGib(bytes: number): number {
  return Math.max(0, Math.round((bytes / GIB) * 10) / 10);
}

const FAMILIES = new Set(["M1", "M2", "M3", "M4", "M5"]);
const TIERS = new Set(["base", "pro", "max", "ultra"]);
const PRESSURES = new Set(["normal", "warn", "critical"]);
const BUDGET_SOURCES = new Set(["list_devices", "llama_log", "wired_limit_override"]);

function finitePos(v: unknown, max: number): number | undefined {
  const n = typeof v === "number" ? v : NaN;
  return Number.isFinite(n) && n >= 0 && n <= max ? n : undefined;
}

function shortStr(v: unknown, max = 128): string | undefined {
  return typeof v === "string" && v.trim() && v.length <= max ? v.trim() : undefined;
}

/**
 * Keep only well-typed fields from an agent-supplied block. Returns undefined
 * when nothing usable is left (old agents send nothing; that is fine).
 */
export function sanitizeMacHardwareFacts(raw: unknown): MacHardwareFacts | undefined {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined;
  const r = raw as Record<string, unknown>;
  const out: MacHardwareFacts = {};
  const brand = shortStr(r.chipBrand);
  if (brand) out.chipBrand = brand;
  if (typeof r.chipFamily === "string" && FAMILIES.has(r.chipFamily)) {
    out.chipFamily = r.chipFamily as MacChipFamily;
  }
  if (typeof r.chipTier === "string" && TIERS.has(r.chipTier)) out.chipTier = r.chipTier as MacChipTier;
  const cores = finitePos(r.gpuCores, 1024);
  if (cores != null && Number.isInteger(cores) && cores > 0) out.gpuCores = cores;
  const mem = finitePos(r.memBytes, 2 ** 44);
  if (mem != null && mem > 0) out.memBytes = Math.floor(mem);
  const budget = finitePos(r.gpuBudgetMib, 2 ** 22);
  if (budget != null && budget > 0) out.gpuBudgetMib = Math.floor(budget);
  if (typeof r.gpuBudgetSource === "string" && BUDGET_SOURCES.has(r.gpuBudgetSource)) {
    out.gpuBudgetSource = r.gpuBudgetSource as MacGpuBudgetSource;
  }
  const wired = finitePos(r.wiredLimitMb, 2 ** 22);
  if (wired != null) out.wiredLimitMb = Math.floor(wired);
  if (typeof r.pressure === "string" && PRESSURES.has(r.pressure)) out.pressure = r.pressure as MacPressureLevel;
  const swap = finitePos(r.swapUsedMib, 2 ** 24);
  if (swap != null) out.swapUsedMib = swap;
  const avail = finitePos(r.availableGb, 16384);
  if (avail != null) out.availableGb = avail;
  if (Array.isArray(r.downloadedBuilds)) {
    const builds: MacDownloadedBuild[] = [];
    for (const b of r.downloadedBuilds.slice(0, 64)) {
      if (!b || typeof b !== "object") continue;
      const o = b as Record<string, unknown>;
      const modelId = shortStr(o.modelId);
      const quant = shortStr(o.quant, 32);
      const file = shortStr(o.file, 256);
      const size = finitePos(o.sizeBytes, 2 ** 44);
      if (!modelId || !quant || !file || size == null) continue;
      builds.push({
        modelId,
        quant,
        file,
        sizeBytes: Math.floor(size),
        verified: typeof o.verified === "boolean" ? o.verified : null,
      });
    }
    if (builds.length) out.downloadedBuilds = builds;
  }
  if (Array.isArray(r.measuredDecode)) {
    const rows: MacMeasuredDecode[] = [];
    for (const d of r.measuredDecode.slice(0, 32)) {
      if (!d || typeof d !== "object") continue;
      const o = d as Record<string, unknown>;
      const modelId = shortStr(o.modelId);
      const tokS = finitePos(o.tokS, 10_000);
      const samples = finitePos(o.samples, 1e9);
      const at = finitePos(o.at, 1e14);
      if (!modelId || tokS == null || tokS <= 0 || samples == null || at == null) continue;
      rows.push({
        modelId,
        quant: shortStr(o.quant, 32) ?? null,
        tokS,
        samples: Math.floor(samples),
        at: Math.floor(at),
      });
    }
    if (rows.length) out.measuredDecode = rows;
  }
  if (typeof r.macosVersion === "string" && /^\d{1,3}(\.\d{1,4}){0,3}$/.test(r.macosVersion.trim())) {
    out.macosVersion = r.macosVersion.trim();
  }
  if (r.activeWeights && typeof r.activeWeights === "object" && !Array.isArray(r.activeWeights)) {
    const w = r.activeWeights as Record<string, unknown>;
    const modelId = shortStr(w.modelId);
    const quant = shortStr(w.quant, 32);
    const revision = typeof w.revision === "string" && /^[0-9a-f]{7,64}$/i.test(w.revision.trim()) ? w.revision.trim().toLowerCase() : undefined;
    const file = shortStr(w.file, 256);
    if (modelId && quant && revision && file) {
      out.activeWeights = {
        modelId,
        quant,
        revision,
        file,
        sha256Verified: typeof w.sha256Verified === "boolean" ? w.sha256Verified : null,
      };
    }
  }
  return Object.keys(out).length ? out : undefined;
}

/** Merge a newer partial report over an older one (heartbeats send live fields only). */
export function mergeMacHardwareFacts(
  prev: MacHardwareFacts | undefined,
  next: MacHardwareFacts | undefined,
): MacHardwareFacts | undefined {
  if (!next) return prev;
  if (!prev) return next;
  return { ...prev, ...next };
}
