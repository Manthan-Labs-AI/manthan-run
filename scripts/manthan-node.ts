#!/usr/bin/env bun
/**
 * The `manthan` command-line tool (compiled into one binary). No repo checkout needed.
 *
 *   manthan serve         # local mode: serve a model on this machine, no account
 *   manthan pull / rm / ps # local model files and the running local server
 *   manthan configure     # connected mode: organisation id, API host, API key
 *   manthan run           # no account: local mode; configured: connect to Manthan
 *   manthan models        # list recipes that fit this Mac
 *   manthan update        # latest Manthan CLI and llama server
 *   manthan doctor        # support JSON (OS, RAM, runtime lane)
 *
 * Compliance: hello uses the member API key (not a GPU machine token).
 *
 * From source: bun scripts/manthan-node.ts <command>
 */
import { cmdLicenses } from "./manthan-notices";
import { chmodSync, existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";
import { createServer } from "node:net";
import { manthanDebugSharedNote, pinManthanDebugDir } from "../apps/agent/src/debug-dump";
import { DEFAULT_API_HOST, legacyApiHostReplacement } from "../apps/agent/src/connect/defaults";
import { apiHostAliases, loadConnectedCli, modelCuration } from "../apps/agent/src/extension-ports";
import { createInterface } from "node:readline/promises";
import { stdin as input, stdout as output } from "node:process";
import {
  detectMachineCapabilities,
  isNvidiaVllmOnlyModel,
} from "../apps/agent/src/capabilities";
import { runMacPreflight } from "../apps/agent/src/mac-preflight";
import { buildDoctorReport } from "../apps/agent/src/runtime-lane";
import { downloadModelFile, MODEL_PRESETS, modelsCacheDir, syncManthanLlamaPin } from "../apps/agent/src/runtime";
import { DownloadInterrupted, installDownloadInterruptHandlers, interruptedMessage } from "../apps/agent/src/model-download";
import {
  detectMacHardware,
  readMacFileCacheGb,
  readMacCountedCacheGb,
  buildFiles,
  installThisMacGpuBudgetProvider,
  readMeasuredDecode,
  scanDownloadedBuilds,
} from "../apps/agent/src/mac-hardware";
import { filesResidentBytes } from "../apps/agent/src/file-residency";
import { setMetalGpuBudgetProvider } from "../shared/metal-memory-plan";
import { customerVisibleMacCatalog, getMacCatalogEntry, MAC_CATALOG } from "../shared/mac-catalog";
import { macPracticalCtxCap, wiredFraction } from "../shared/mac-memory-model";
import { recommendMacModel, useCaseForCategory, type MacRecommendation } from "../shared/mac-recommend";
import {
  buildMacModelList,
  catalogEntryIdFor,
  doctorModelRows,
  downloadedEntryIds,
  fetchOrgMacEnablement,
  formatMacModelList,
  macFactsFromHardware,
  pickerEnterHint,
  presetIdForPick,
  resolvePickerAnswer,
  visibleMacEntries,
  type MacModelList,
  type MacModelMemoryStatus,
} from "./manthan-mac-models";
import {
  filterMacModelsForMachine,
  classifyMacModelFit,
  type MacModelFitRow,
} from "../shared/mac-model-fit";
import {
  formatManthanError,
  ManthanUserError,
  mapUnknownToManthanError,
  manthanError,
} from "../shared/manthan-cli-errors";
import { getFleetModelRecipe } from "../shared/model-recipes";
import { isVideoModel, VIDEO_MIN_RAM_GB } from "../shared/video-generation";
import {
  macMlxEnabled,
  mlxDeclForCanonicalId,
  mlxPromptCacheBudgetBytes,
  resolveMacRuntimeChoice,
  type MacRuntimeChoice,
} from "../shared/mac-mlx";
import { capabilitiesForModelRef } from "../shared/model-capabilities";
import {
  getModelNativeLimits,
  honorRequestedContext,
  maxOutputForContext,
  recommendSpawnLimits,
  type SpawnLimitRecommendation,
} from "../shared/model-limits";
import {
  ABS_MAX_WORKER_CONTEXT,
  MIN_WORKER_CONTEXT,
} from "../shared/worker-context";
import {
  installManthanToPath,
  loadCliUpdateState,
  releaseVerificationNote,
  resolveSelfBinaryPath,
  rollbackManthanBinary,
  runManthanPublicSelfUpdate,
  runManthanSelfUpdate,
  sha256File,
} from "./manthan-self-update";
import { CURRENT_BUILD_STAMP, parseBuildStamp } from "./manthan-build-stamp";
import { DEFINED_VERSION, distributionForBuild, isDevBuild, type Distribution } from "../shared/release-channels";
import {
  localLoadAvailableGb,
  localRefusalIsOccupied,
  localRestartAvailableGb,
  localResidentModelCreditGb,
  localAvailableWithResidentGb,
  localStartFileCacheBaselineGb,
  localWiredCapGb,
  localDefaultWiredCapGb,
  localMemoryAlternative,
  localMemoryDecision,
  localMemoryFit,
  localMemoryPlanLine,
  localMemoryRefusal,
  localMemoryTightWarning,
  localMinUsableCtx,
  planLocalServeMemory,
  type LocalMemoryCandidate,
  type LocalMemoryFit,
  type LocalServeMemoryInput,
  type LocalServeMemoryPlan,
} from "../shared/local-serve-memory";
import type { MacCatalogEntry, MacGgufBuild } from "../shared/mac-catalog-types";
import { productText } from "../shared/product-text";
import { cmdMigrate } from "./manthan-migrate";
import { defaultModel, fetchLaunchModels, findModel, launch, LaunchError, parseLaunchArgs, type LaunchArgs, type LaunchIO } from "./manthan-launch";
import { cmdRemote, parseRemoteArgs, remoteLaunchInfo, RemoteError, remoteRelayOrigin } from "./manthan-remote";
import { installIdentityStateDir, loadOrCreateInstallIdentity } from "../apps/agent/src/install-identity";
import { describeStateDir } from "../shared/state-dir";
import {
  BACKEND_CHOICE_ERROR,
  backendConfigPath,
  backendStartLine,
  parseBackendChoice,
  readBackendConfig,
  resolveBackendChoice,
  writeBackendConfig,
  type MlxRuntimeState,
} from "../shared/mlx-backend";
import { mlxQualificationFor, mlxWeightsBytes } from "../shared/mac-mlx";
import { planMlxServeMemory, mlxServePlanEnv } from "../shared/mlx-memory-plan";
import {
  backendRows,
  decideLocalBackend,
  formatBackendTable,
  mlxFitFor,
  mlxLicenseNotice,
  stopOtherBackendEngine,
  thisMacMlxHardware,
} from "./manthan-backend";
import { installMlxRuntime, mlxRuntimeInstalled, MLX_RUNTIME_LOCK, pullMlxWeights } from "./manthan-mlx-install";
import { MLX_LOCKED_RUNTIME_ENV, MLX_VERIFIED_MODEL_DIR_ENV, mlxVenvPython } from "../apps/agent/src/mlx-runtime";
import { configFileState, resolveRunMode, savedModeOf } from "./manthan-mode";
import {
  assertOfferedInBuild,
  buildPresent,
  findLocalModel,
  formatLicenseTable,
  formatLocalServerStatus,
  localCatalog,
  LocalModelError,
  localServerStatus,
  localSlotCacheDir,
  notOfferedReason,
  pullModel,
  removeModel,
  runIdForBuild,
  acquireServeLock,
  serveLockRefusal,
  slotCacheKeyForBuild,
  testMemoryReading,
  testMemoryReadings,
  localMemorySettleMs,
  readLastLocalStart,
  writeLastLocalStart,
  downloadUrlFor,
  modelOrigin,
  readAcceptedLicenses,
  recordAcceptedLicense,
  type MemoryReading,
  type PullResult,
} from "./manthan-local-models";
import { LOCAL_SLOT_CACHE_ROOT_ENV, removeStaleLocalSlotCaches } from "../apps/agent/src/slot-cache-prune";
import { LocalBindError, resolveLocalServerOptions, SERVE_ALLOW_REMOTE_ENV, SERVE_CORS_ORIGINS_ENV, SERVE_HOST_ENV, SERVE_PORT_ENV } from "../apps/agent/src/local-server";
import { isLocalMode, isOffline, licensesAcceptedPath, MODE_ENV, OFFLINE_ENV, testEngineUrl } from "../apps/agent/src/run-mode";
import {
  fetchModelCatalog,
  formatMergedModelCatalog,
  mergeCatalogWithLocal,
} from "./manthan-model-catalog";
import { manthanStateDir } from "../shared/state-dir";
import { resolveMachineCredential } from "../apps/agent/src/machine-credential";
import {
  AccountError,
  apiKeyOf,
  canonicalApiHost,
  clearInstallCodePending,
  connectedNextSteps,
  DISCONNECTED_MESSAGE,
  formatStatus,
  interactiveTerminal,
  machineLabel,
  keychainFor,
  migrateKeyToKeychain,
  readConfigRecord,
  readHidden,
  readStdinSecret,
  redeemInstallCode,
  remoteUseLines,
  removeStoredKey,
  runSelector,
  trustedApiOrigin,
  verifyConnection,
  withStoredKey,
  writeConfigRecord,
  type ConfigRecord,
} from "./manthan-account";

export { DEFAULT_API_HOST };
export const CONFIG_PATH =
  process.env.MANTHAN_CONFIG?.trim() ||
  join(manthanStateDir(), "manthan.json");

export type ManthanConfig = {
  enterpriseId: string;
  apiHost: string;
  /** Org member API key from Connect (required to register the worker). */
  apiKey: string;
  /** Last model used by `run` (optional convenience). */
  lastModel?: string;
  /** Last context tokens chosen at `run` (optional). */
  lastCtx?: number;
  /** Last max output tokens chosen at `run` (optional). */
  lastMaxOutput?: number;
  /** Saved choice from `manthan setup` / `manthan mode` (unified runtime). */
  mode?: "local" | "connected";
};

export type CliCommand =
  | "launch"
  | "remote"
  | "configure"
  | "run"
  | "pull"
  | "rm"
  | "ps"
  | "models"
  | "update"
  | "migrate"
  | "install"
  | "doctor"
  | "backend"
  | "licenses"
  | "connect"
  | "setup"
  | "disconnect"
  | "status"
  | "mode"
  | "workers-mcp"
  | "help"
  | "version";

export type ParsedCli = {
  command: CliCommand;
  /** `manthan mode local|connected`. */
  modeSet?: "local" | "connected";
  /** `manthan connect --code <install code>` (single use, short-lived). */
  installCode?: string;
  /** `--key-stdin` / `--api-key-stdin`: read the API key from stdin (never argv). */
  keyStdin?: boolean;
  enterpriseId?: string;
  apiHost?: string;
  apiKey?: string;
  model?: string;
  /** Explicit context tokens (`LLAMA_CTX`). */
  ctx?: number;
  /** Explicit max generation tokens (`LLAMA_MAX_TOKENS`). */
  maxOutput?: number;
  /** Accept recommended ctx / max_output without prompting. */
  yes: boolean;
  sidecar: boolean;
  /** Detailed logs for support (default is quiet). */
  verbose: boolean;
  /** Write each llama.cpp request into ./manthan-debug in the start folder. */
  debug: boolean;
  /** `update --check`: report only, do not download. */
  check: boolean;
  /** `update --rollback`: put the previous binary back (public build keeps `<bin>.previous`). */
  rollback: boolean;
  /** `migrate --undo`: reverse `manthan migrate`. */
  undo: boolean;
  /** `models --all`: show models that do not fit this Mac, and hidden recipes, too. */
  all: boolean;
  /**
   * `run --runtime llamacpp`. "mlx" still parses so an old command keeps working,
   * but runs llama.cpp unless the undocumented MANTHAN_EXPERIMENTAL_MLX=1 is set.
   */
  runtime?: MacRuntimeChoice;
  /** `serve --backend auto|mlx|llamacpp` (local serve; shared/mlx-backend.ts). Raw text, checked when parsed. */
  backend?: string;
  /** `manthan backend [auto|mlx|llamacpp]`: the choice to save (none: show). */
  backendSet?: string;
  /** `connect claude` target. */
  connectTarget?: string;
  /** `manthan launch ...`: its own arguments, parsed by scripts/manthan-launch.ts. */
  launchArgv?: string[];
  /** `manthan remote ...`: its own arguments, parsed by scripts/manthan-remote.ts. */
  remoteArgv?: string[];
  /** `connect claude --write-policy`. */
  writePolicy: boolean;
  /** `connect claude --uninstall`. */
  uninstall: boolean;
  /** `connect claude --status`. */
  status: boolean;
  /** `connect claude --doctor`. Runs the readiness completion again. */
  doctor: boolean;
  /** `run --research`. Off unless this experiment passes the flag. */
  research: boolean;
  /** `run --no-share`. Private to this member. A connected run is shared with the organisation by default. */
  noShare: boolean;
  /** `run --research --research-llama <path>`. This process only. */
  researchLlama?: string;
  /** `serve`: an alias of `run --local`. */
  serve: boolean;
  /** `run --local`: serve on this machine only, whatever is configured. */
  local: boolean;
  /** `run --connected`: connect to Manthan; an error when nothing is configured. */
  connected: boolean;
  /** `--offline`: no download of any kind. */
  offline: boolean;
  /** Local server port (`--port`). */
  port?: number;
  /** Local server host (`--host`). Loopback unless `--allow-remote`. */
  host?: string;
  /** `--allow-remote`: accept connections from other machines (an API key is then required). */
  allowRemote: boolean;
  /**
   * `serve --allow-tight-memory` (advanced): smaller memory safety margins for a model the default
   * estimate refuses. The hard floor for macOS stays; never the default.
   */
  allowTightMemory: boolean;
  /** `--cors-origin <origin>` (repeatable): browser origins that may call the local server. */
  corsOrigins: string[];
  /** `pull --quant <q>` / `rm --quant <q>`. */
  quant?: string;
}

/** Mac llama.cpp recipes (GGUF presets that are not NVIDIA-only). */
export function listMacModelRecipes(): string[] {
  const ids = new Set<string>();
  for (const p of Object.values(MODEL_PRESETS)) {
    if (!p.filename || !p.url) continue;
    if (isNvidiaVllmOnlyModel(p.id)) continue;
    ids.add(p.id);
  }
  const preferred = [
    "qwen1.5b",
    "qwen3.5-2b",
    "laguna-xs-2.1",
    "qwen3.5-4b",
    "north-mini-code-1.0",
    "north-mini-code-1.0-iq3",
    "nemotron-cascade-2",
    "bonsai-2",
    "qwen3-coder-30b-a3b",
    "qwen3-coder-30b-a3b-iq3",
    "deepseek-coder-v2-lite",
    "glm-4.7-flash",
    "glm-4.7-flash-iq3",
    "qwen3-14b",
    "ministral-3-14b",
    "mellum2-12b-thinking",
    "qwen3.6-27b",
    "qwen3.8-27b",
    "llama3.1-8b",
  ];
  const ordered = preferred.filter((id) => ids.has(id));
  for (const id of [...ids].sort()) {
    if (!ordered.includes(id)) ordered.push(id);
  }
  // Video (Wan 2.2) is not offered to customers (scope, 25 Nov). The id still
  // runs when passed explicitly; it is no longer appended to the picker.
  return ordered.filter((id) => id !== "wan2.2-ti2v-5b");
}

/**
 * Recipes offered in the `manthan run` picker and the default `manthan models`
 * list: hidden and deferred ids are left out. They still run by id
 * (`manthan run --model <id>`), and `manthan models --all` lists them.
 */
export function listMacPickerModelRecipes(): string[] {
  const { isCustomerHiddenModel } = modelCuration();
  return listMacModelRecipes().filter((id) => !isCustomerHiddenModel(id));
}

function modelLabel(id: string): string {
  return getFleetModelRecipe(id)?.label || id;
}

function modelSizeLabel(id: string): string {
  const w = getModelNativeLimits(id).weightGbApprox;
  if (w == null || !Number.isFinite(w)) return "";
  const text = Number.isInteger(w) ? String(w) : w.toFixed(1);
  return `${text} GB`;
}

/** Supported models first, larger files before toy models. */
export function orderMacModelsForDisplay(
  rows: MacModelFitRow[],
): MacModelFitRow[] {
  return [...rows].sort((a, b) => {
    if (a.fit !== b.fit) return a.fit === "supported" ? -1 : 1;
    const aw = getModelNativeLimits(a.id).weightGbApprox ?? 0;
    const bw = getModelNativeLimits(b.id).weightGbApprox ?? 0;
    return bw - aw;
  });
}

/** Plain catalog for `manthan models` and the `manthan run` picker. */
export function formatMacModelCatalog(opts: {
  ramTotalGb: number;
  rows: MacModelFitRow[];
}): string {
  const rows = orderMacModelsForDisplay(opts.rows);
  const nameW = Math.max(12, ...rows.map((r) => modelLabel(r.id).length));
  const lines = [
    `This Mac  ${opts.ramTotalGb.toFixed(0)} GB`,
    "",
    `     ${"Model".padEnd(nameW)}   Size     Context`,
  ];
  rows.forEach((row, i) => {
    const name = modelLabel(row.id).padEnd(nameW);
    const size = modelSizeLabel(row.id).padStart(8);
    const ctx = row.recommendedCtx.toLocaleString().padStart(9);
    lines.push(`  ${String(i + 1).padStart(2)}  ${name}  ${size}  ${ctx}`);
    lines.push(`      ${row.id}`);
    if (row.fit === "tight") lines.push(`      ${row.reason}`);
  });
  lines.push("");
  lines.push("manthan run");
  lines.push("manthan run --model <id>");
  return lines.join("\n");
}

/**
 * Recipes that fit this Mac (supported + tight by default). Customer-hidden
 * recipes are left out unless `includeHidden` is set.
 */
export function listMacModelsForThisMachine(opts?: {
  includeUnavailable?: boolean;
  includeTight?: boolean;
  includeHidden?: boolean;
  ramTotalGb?: number;
  ramFreeGb?: number;
}): MacModelFitRow[] {
  const caps = detectMachineCapabilities({ force: true });
  return filterMacModelsForMachine({
    modelIds: opts?.includeHidden
      ? listMacModelRecipes()
      : listMacPickerModelRecipes(),
    ramTotalGb: opts?.ramTotalGb ?? caps.ramTotalGb,
    ramFreeGb: opts?.ramFreeGb ?? caps.ramFreeGb,
    includeUnavailable: opts?.includeUnavailable,
    includeTight: opts?.includeTight,
  });
}

/**
 * `manthan doctor` hardware block: what the model picker uses. The GPU budget is the measured
 * Metal working set (or a user wired limit) when known, else the RAM-based estimate the
 * recommendation engine falls back to, labelled `estimate`. null off macOS.
 */
export function doctorHardware(
  hw: ReturnType<typeof detectMacHardware> = detectMacHardware({ force: true }),
  opts: { local?: boolean } = {},
): Record<string, unknown> | null {
  if (!hw) return null;
  const ramGb = hw.memBytes ? hw.memBytes / 1024 ** 3 : null;
  const measured = hw.gpuBudgetMib != null && hw.gpuBudgetMib > 0;
  // Local mode: the estimate is the memory policy's conservative default (shared/local-serve-memory.ts).
  const budgetGib = measured
    ? hw.gpuBudgetMib! / 1024
    : ramGb != null
      ? opts.local
        ? localDefaultWiredCapGb(ramGb)
        : ramGb * wiredFraction(ramGb)
      : null;
  const round1 = (n: number) => Math.round(n * 10) / 10;
  return {
    chip: hw.chipBrand ?? null,
    chipFamily: hw.chipFamily ?? null,
    chipTier: hw.chipTier ?? null,
    gpuCores: hw.gpuCores ?? null,
    memBytes: hw.memBytes ?? null,
    ramGb: ramGb != null ? round1(ramGb) : null,
    gpuBudgetGb: budgetGib != null ? round1(budgetGib) : null,
    gpuBudgetSource: measured ? hw.gpuBudgetSource ?? "measured" : "estimate",
    wiredLimitMb: hw.wiredLimitMb ?? null,
    pressure: hw.pressure ?? null,
    availableGb: hw.availableGb != null ? round1(hw.availableGb) : null,
    swapUsedMib: hw.swapUsedMib ?? null,
  };
}

/** Mac only: cap Metal plans by the measured GPU budget (pinned per process). */
function installMacGpuBudget(): void {
  installThisMacGpuBudgetProvider(setMetalGpuBudgetProvider);
}

/**
 * Customer-visible Mac catalog for this Mac (`manthan models`, `manthan run`
 * picker): MAC_CATALOG intersected with the models the org enables
 * when signed in, ranked by the recommendation engine. Offline or signed out
 * falls back to the built-in catalog with a one-line note.
 */
export async function loadThisMacModelList(opts: {
  apiHost: string;
  apiKey?: string | null;
  enterpriseId?: string | null;
  /** Local mode: the built-in catalog only. Nothing is fetched. */
  localOnly?: boolean;
  /** Print the `manthan run` footer (default on; `manthan models` in local mode prints its own). */
  footer?: boolean;
}): Promise<{ list: MacModelList; text: string }> {
  const caps = detectMachineCapabilities({ force: true });
  const enabled = opts.localOnly
    ? null
    : await fetchOrgMacEnablement({
        apiHost: opts.apiHost,
        apiKey: opts.apiKey,
        enterpriseId: opts.enterpriseId,
      });
  const note =
    enabled != null || opts.localOnly
      ? null
      : opts.apiKey?.trim()
        ? "Could not reach Manthan: showing the built-in catalog."
        : "Not signed in: showing the built-in catalog.";
  // The public build also leaves out entries it does not offer (pull and serve refuse them); the
  // account build offers every entry, so this filter changes nothing there.
  const entries = visibleMacEntries({ catalog: MAC_CATALOG, enabledIds: enabled, isHidden: modelCuration().isCustomerHiddenModel }).filter(
    (e) => !notOfferedReason(e),
  );
  const modelsDir = modelsCacheDir();
  const hw = detectMacHardware();
  const localMemory = opts.localOnly && process.platform === "darwin";
  const memoryFacts = localMemory ? localServeMemoryFacts(process.env, detectMacHardware({ force: true }), caps.ramTotalGb) : null;
  const hwFacts = macFactsFromHardware(caps.ramTotalGb, {
    ...(hw ?? {}),
    downloadedBuilds: hw ? scanDownloadedBuilds({ modelsDir, catalog: MAC_CATALOG }) : [],
    measuredDecode: hw ? readMeasuredDecode() : [],
  });
  // Local mode: the same Metal limit as the memory policy (measured, else the conservative default),
  // so a "this Mac allows" reason and the memory verdict never quote two different limits.
  const facts = memoryFacts
    ? { ...hwFacts, gpuBudgetMib: Math.round(localWiredCapGb(memoryFacts.ramGb, memoryFacts.wiredCapGb) * 1024) }
    : hwFacts;
  const list = buildMacModelList({
    entries,
    facts,
    downloadedIds: downloadedEntryIds({
      entries,
      modelsDir,
      presetFilename: (pid) => MODEL_PRESETS[pid]?.filename,
    }),
    // Show the context `manthan run` will start with by default.
    runCtxFor: (entry, rec) => {
      const pid = presetIdForPick({ entry, rec }, (id) => id in MODEL_PRESETS);
      return pid in MODEL_PRESETS ? recommendForMachine(pid, caps).ctx : rec.ctx;
    },
    // Local mode: the memory policy `serve` enforces, so the list, doctor and serve agree.
    ...(memoryFacts
      ? { memoryFor: (entry: MacCatalogEntry, rec: MacRecommendation) => localMemoryStatusFor(entry, memoryFacts, caps.ramTotalGb, rec) }
      : {}),
  });
  // The public build shows no formula speed estimates (see formatMacModelList).
  const estimates = distributionForBuild() !== "public";
  return { list, text: formatMacModelList({ list, facts, note, footer: opts.footer, estimates }) };
}

/**
 * One line when the engine thinks a named model will not run well here. Never
 * blocks: `--model <id>` keeps working; the memory check below still blocks.
 */
function macEngineWarning(model: string): string | null {
  const entryId = catalogEntryIdFor(model);
  const entry = entryId ? MAC_CATALOG.find((e) => e.id === entryId) : undefined;
  if (!entry) return null;
  const hit = entry.builds.find((b) => (b.presetIds ?? []).includes(model.trim().toLowerCase()));
  const caps = detectMachineCapabilities({ force: true });
  const rec = recommendMacModel({
    entry: hit ? { ...entry, builds: [hit] } : entry,
    facts: macFactsFromHardware(caps.ramTotalGb, detectMacHardware()),
    useCase: useCaseForCategory(entry.primaryCategory),
  });
  return rec.verdict === "not_suitable" ? `${entry.displayName} may not run well on this Mac: ${rec.reason}.` : null;
}

/**
 * Retired public API hosts and their replacement come from the build (`apiHostAliases`). A saved
 * config or a --api flag naming one is moved to the current host (same API, same keys).
 */
export function normalizeApiHost(raw: string): string {
  const host = raw
    .trim()
    .replace(/^https?:\/\//, "")
    .replace(/^wss?:\/\//, "")
    .split("/")[0]!
    .split(":")[0]!;
  const h = host.toLowerCase();
  return legacyApiHostReplacement(h) ?? apiHostAliases()[h] ?? host;
}

function isLocalApiHost(host: string): boolean {
  const bare = host.trim().toLowerCase();
  if (
    bare === "localhost" ||
    bare === "127.0.0.1" ||
    bare === "::1" ||
    bare.endsWith(".local")
  ) {
    return true;
  }
  return /^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[0-1])\.|100\.)/.test(bare);
}

/**
 * Point the agent at the saved host. A developer `.env.local` often sets
 * `API_TLS=0` and `PORT=3000` for a laptop API. Keep that for a local host.
 * A public host (the default API host, for example) must stay `wss` on 443.
 */
export function pinConfiguredApiEnv(
  host: string,
  env: NodeJS.ProcessEnv = process.env,
): void {
  env.API_HOST = host;
  env.MANTHAN_API_HOST = host;
  delete env.API_URL;
  if (isLocalApiHost(host) || !/[a-z]/.test(host) || !host.includes(".")) return;
  env.API_TLS = "1";
  delete env.API_HTTPS;
  delete env.PORT;
}

/**
 * User CLI args for a Bun-compiled binary.
 * Drops execPath and Bun's virtual `/$bunfs/root/…` entry (argv[1] after compile).
 * Dev `bun scripts/manthan-node.ts …` also leaves the script path as argv[1].
 */
export function userCliArgv(argv: string[] = process.argv): string[] {
  const args = argv.slice(1).filter(
    (a) => !a.startsWith("/$bunfs/") && !a.includes("/$bunfs/"),
  );
  const head = args[0] || "";
  if (
    head &&
    (head.includes("/$bunfs/") ||
      /manthan-node\.ts$/i.test(head) ||
      /(^|\/)manthan(-darwin|-linux|-windows)?(-arm64|-x64)?$/i.test(head))
  ) {
    return args.slice(1);
  }
  return args;
}

function parsePositiveIntFlag(raw: string, flag: string): number {
  const n = Number(String(raw).trim());
  if (!Number.isFinite(n) || n < MIN_WORKER_CONTEXT) {
    throw new Error(
      `${flag} must be an integer ≥ ${MIN_WORKER_CONTEXT} (got ${raw})`,
    );
  }
  return Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(n));
}

export function parseCli(argv: string[]): ParsedCli {
  const out: ParsedCli = {
    command: "help",
    sidecar: false,
    verbose: false,
    debug: false,
    yes: false,
    check: false,
    rollback: false,
    undo: false,
    all: false,
    writePolicy: false,
    uninstall: false,
    status: false,
    doctor: false,
    research: false,
    noShare: false,
    serve: false,
    local: false,
    connected: false,
    offline: false,
    allowRemote: false,
    allowTightMemory: false,
    corsOrigins: [],
  };
  if (argv.length === 0) {
    out.command = "help";
    return out;
  }

  const cmd = argv[0]!;
  let rest = argv.slice(1);
  if (cmd === "launch") {
    // Its own flags and `-- <client args>`: parsed by manthan-launch.ts, never by the loop below.
    out.command = "launch";
    out.launchArgv = rest;
    return out;
  }
  if (cmd === "remote") {
    // Manthan Remote (local bridge): its own flags, parsed by manthan-remote.ts.
    out.command = "remote";
    out.remoteArgv = rest;
    return out;
  }
  if (cmd === "configure" || cmd === "config") {
    out.command = "configure";
  } else if (cmd === "run" || cmd === "start") {
    out.command = "run";
  } else if (cmd === "serve") {
    out.command = "run";
    out.serve = true;
  } else if (cmd === "pull") {
    out.command = "pull";
  } else if (cmd === "rm" || cmd === "remove") {
    out.command = "rm";
  } else if (cmd === "ps") {
    out.command = "ps";
  } else if (cmd === "status") {
    out.command = "status";
  } else if (cmd === "setup") {
    out.command = "setup";
  } else if (cmd === "disconnect") {
    out.command = "disconnect";
  } else if (cmd === "mode") {
    out.command = "mode";
    const m = rest[0];
    if (m !== "local" && m !== "connected") throw new Error("Use: manthan mode local | manthan mode connected");
    out.modeSet = m;
    rest = rest.slice(1);
  } else if (cmd === "models" || cmd === "list-models") {
    out.command = "models";
  } else if (cmd === "update" || cmd === "upgrade") {
    out.command = "update";
  } else if (cmd === "migrate") {
    out.command = "migrate";
  } else if (cmd === "install") {
    out.command = "install";
  } else if (cmd === "doctor") {
    out.command = "doctor";
  } else if (cmd === "backend") {
    out.command = "backend";
  } else if (cmd === "licenses" || cmd === "--licenses") {
    out.command = "licenses";
  } else if (cmd === "workers-mcp") {
    out.command = "workers-mcp";
  } else if (cmd === "connect") {
    out.command = "connect";
    if (rest[0] === "claude") {
      out.connectTarget = "claude";
      rest = rest.slice(1);
    }
  } else if (cmd === "help" || cmd === "-h" || cmd === "--help") {
    out.command = "help";
  } else if (cmd === "version" || cmd === "-V" || cmd === "--version") {
    out.command = "version";
  } else if (cmd.startsWith("-")) {
    throw new Error(
      `Unknown command "${cmd}". Use: manthan serve | run | pull | rm | ps | status | models | setup | connect | launch | remote | disconnect | mode | configure | update | migrate | install | doctor | help`,
    );
  } else {
    throw new Error(
      `Unknown command "${cmd}". Use: manthan serve | run | pull | rm | ps | status | models | setup | connect | launch | remote | disconnect | mode | configure | update | migrate | install | doctor | help`,
    );
  }

  for (let i = 0; i < rest.length; i++) {
    const a = rest[i]!;
    const next = () => {
      const v = rest[++i];
      if (!v || v.startsWith("-")) throw new Error(`Missing value after ${a}`);
      return v;
    };
    if (a === "-h" || a === "--help") {
      out.command = "help";
      continue;
    }
    if (a === "--no-share") {
      out.noShare = true;
      continue;
    }
    if (a === "--sidecar") {
      out.sidecar = true;
      continue;
    }
    if (a === "-v" || a === "--verbose") {
      out.verbose = true;
      continue;
    }
    if (a === "--debug" || a === "--debug-session") {
      out.debug = true;
      continue;
    }
    if (a === "-y" || a === "--yes") {
      out.yes = true;
      continue;
    }
    if (a === "--check") {
      out.check = true;
      continue;
    }
    if (a === "--rollback") {
      out.rollback = true;
      continue;
    }
    if (a === "--undo") {
      out.undo = true;
      continue;
    }
    if (a === "--all") {
      out.all = true;
      continue;
    }
    if (a === "--write-policy") {
      out.writePolicy = true;
      continue;
    }
    if (a === "--uninstall") {
      out.uninstall = true;
      continue;
    }
    if (a === "--status") {
      out.status = true;
      continue;
    }
    if (a === "--doctor") {
      out.doctor = true;
      continue;
    }
    if (a === "-k" || a === "--api-key" || a === "--token") {
      out.apiKey = next();
      continue;
    }
    if (a === "--key-stdin" || a === "--api-key-stdin") {
      out.keyStdin = true;
      continue;
    }
    if (a === "--code") {
      out.installCode = next();
      continue;
    }
    if (a === "-a" || a === "--api" || a === "--base-url") {
      out.apiHost = next();
      continue;
    }
    if (a === "-m" || a === "--model") {
      out.model = next();
      continue;
    }
    if (a === "--ctx" || a === "--context") {
      out.ctx = parsePositiveIntFlag(next(), a);
      continue;
    }
    if (a === "--runtime") {
      const v = next().trim().toLowerCase();
      if (v !== "mlx" && v !== "llamacpp") {
        // MLX is hidden from users (not a supported runtime); name it only
        // when the undocumented escape hatch is on.
        throw new Error(
          macMlxEnabled() ? "--runtime must be mlx or llamacpp" : "--runtime must be llamacpp",
        );
      }
      out.runtime = v;
      continue;
    }
    if (a === "--backend") {
      const v = next();
      if (!parseBackendChoice(v)) throw new Error(BACKEND_CHOICE_ERROR);
      out.backend = v;
      continue;
    }
    if (a === "--research") {
      out.research = true;
      continue;
    }
    if (a === "--local") {
      out.local = true;
      continue;
    }
    if (a === "--connected") {
      out.connected = true;
      continue;
    }
    if (a === "--offline") {
      out.offline = true;
      continue;
    }
    if (a === "--allow-remote") {
      out.allowRemote = true;
      continue;
    }
    if (a === "--allow-tight-memory") {
      out.allowTightMemory = true;
      continue;
    }
    if (a === "--port") {
      const n = Number(next());
      if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error("--port must be a number from 1 to 65535");
      out.port = n;
      continue;
    }
    if (a === "--host") {
      out.host = next();
      continue;
    }
    if (a === "--cors-origin") {
      out.corsOrigins.push(next());
      continue;
    }
    if (a === "--quant") {
      out.quant = next();
      continue;
    }
    if (a === "--research-llama") {
      out.researchLlama = next();
      continue;
    }
    if (a === "--max-output" || a === "--max-tokens") {
      const n = Number(String(next()).trim());
      if (!Number.isFinite(n) || n < 256) {
        throw new Error(`${a} must be an integer ≥ 256`);
      }
      out.maxOutput = Math.min(ABS_MAX_WORKER_CONTEXT, Math.floor(n));
      continue;
    }
    if (a === "-o" || a === "--org" || a === "--enterprise-id") {
      out.enterpriseId = next();
      continue;
    }
    if (a.startsWith("-")) throw new Error(`Unknown flag: ${a}`);
    // `serve <model>`, `run <model>`, `pull <model>`, `rm <model>`.
    if ((out.command === "run" || out.command === "pull" || out.command === "rm") && !out.model) {
      out.model = a;
      continue;
    }
    // `manthan backend <auto|mlx|llamacpp>`.
    if (out.command === "backend" && out.backendSet == null) {
      if (!parseBackendChoice(a)) throw new Error("Use: manthan backend [auto|mlx|llamacpp] [--model <id>]");
      out.backendSet = a;
      continue;
    }
    throw new Error(`Unexpected argument: ${a}`);
  }
  return out;
}

function optionalPositiveInt(raw: unknown): number | undefined {
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 256) return undefined;
  return Math.floor(n);
}

export function loadConfig(path = CONFIG_PATH): ManthanConfig | null {
  const raw = readConfigRecord(path) as (ConfigRecord & { lastModel?: string; lastCtx?: unknown; lastMaxOutput?: unknown }) | null;
  if (!raw) return null;
  // The key: the Keychain item (unified runtime) or the file copy (older installs, non-macOS).
  const apiKey = apiKeyOf(path, raw) || "";
  if (!apiKey || !String(raw.apiHost || "").trim()) return null;
  return {
    enterpriseId: String(raw.enterpriseId || "").trim(),
    apiHost: normalizeApiHost(String(raw.apiHost)),
    apiKey,
    lastModel: typeof raw.lastModel === "string" ? raw.lastModel.trim() || undefined : undefined,
    lastCtx: optionalPositiveInt(raw.lastCtx),
    lastMaxOutput: optionalPositiveInt(raw.lastMaxOutput),
    mode: raw.mode === "local" || raw.mode === "connected" ? raw.mode : undefined,
  };
}

export function saveConfig(cfg: ManthanConfig, path = CONFIG_PATH): void {
  const prior = readConfigRecord(path);
  let rec: ConfigRecord = {
    enterpriseId: cfg.enterpriseId.trim(),
    apiHost: normalizeApiHost(cfg.apiHost),
    mode: cfg.mode ?? (prior?.mode === "local" || prior?.mode === "connected" ? prior.mode : undefined),
  };
  if (cfg.lastModel?.trim()) rec.lastModel = cfg.lastModel.trim();
  if (cfg.lastCtx != null) rec.lastCtx = cfg.lastCtx;
  if (cfg.lastMaxOutput != null) rec.lastMaxOutput = cfg.lastMaxOutput;
  const key = cfg.apiKey.trim();
  // Same key already in the Keychain: keep it there without writing it again.
  if (prior?.apiKeyStorage === "keychain" && apiKeyOf(path, prior) === key) rec.apiKeyStorage = "keychain";
  else rec = withStoredKey(path, rec, key);
  // writeConfigRecord writes 0600 and tightens an existing file (it may hold the key on non-macOS).
  writeConfigRecord(path, rec);
}

function printHelp(): void {
  console.log(helpText());
}

/**
 * `manthan help`. MLX is never listed (not a supported runtime). The build-dependent parts
 * (account onboarding, connected-only and research commands) come from `productText`: a public
 * build gets the neutral text, which leaves them out.
 */
export function helpText(distribution: Distribution = distributionForBuild()): string {
  const listed = customerVisibleMacCatalog().length;
  const { configureLine, connectLines, firstTime, noShareLine, researchLines, connectedExamples, configureExample } =
    productText(distribution).help({ configPath: CONFIG_PATH, apiHost: DEFAULT_API_HOST });
  // `serve` accepts --quant too; the public help says so (the account build's help is unchanged).
  const pullFlagsHeading = distribution === "public" ? "Flags (pull, rm, serve):" : "Flags (pull, rm):";
  // The memory override is documented in the public help (the account build's help is unchanged).
  const tightMemoryLines =
    distribution === "public"
      ? "\n  --allow-tight-memory   Advanced: start a model the memory estimate refuses, with a smaller\n                         safety margin (macOS keeps a hard minimum; the Mac may slow down or swap)" +
        "\n  --backend <b>          auto (default), llamacpp or mlx. auto picks MLX only for a model whose MLX\n                         path is ready and fits; otherwise llama.cpp. Also: MANTHAN_BACKEND,\n                         or save a default with `manthan backend <b>`"
      : "";
  return `manthan - private inference on this Mac (no source checkout)

Requires a Mac with Apple silicon (M1 or later) and macOS 14 or later. Intel Macs are not supported.
Models run with the bundled llama.cpp server, from a curated catalog of ${listed} models (\`manthan models\`).
No Xcode, Command Line Tools, Homebrew or Python needed.

Two modes:
  Local       No account. The model serves an OpenAI-compatible and an Anthropic-compatible API
              on this Mac (http://127.0.0.1:11500). Local serving sends nothing to Manthan.
  Connected   The Mac registers with Manthan using the connection set by \`manthan connect\`.
  The first \`manthan run\` in a terminal asks which mode you want and remembers it; scripts and
  servers run locally unless MANTHAN_API_HOST, MANTHAN_ENTERPRISE_ID and MANTHAN_API_KEY (or a
  single-use MANTHAN_INSTALL_CODE) are set, which connect without a question.
  A connected run never falls back to local: if Manthan cannot be reached or refuses the key, it stops.

Commands:
  manthan serve [model]   Local mode: serve a model on this Mac (same as \`manthan run --local\`)
  manthan pull <model>    Download a catalog model (pinned revision, sha256 verified)
  manthan rm <model>      Delete a downloaded model
  manthan ps              Show the running local server
  manthan status          Mode, workspace, where the key is kept, then the local server (--check asks Manthan)
  manthan setup           Choose again: run locally or connect to Manthan Cloud
  manthan connect         Connect this Mac (install code with --code, or --key-stdin; checked before it is saved)
  manthan launch [claude|opencode] [--model <id>]
                          Start Claude Code or OpenCode in this folder on your Manthan models, with the
                          key \`manthan connect\` saved (set only for that run; no config file is written).
                          --yes accepts a pay-as-you-go model; opencode --config prints the config
                          --remote joins the running Manthan Remote bridge (see \`manthan remote\`)
  manthan remote [--opencode-driver serve|acp] [--experimental-claude] [--local-only]
                          Manthan Remote: drive and approve coding-agent sessions on this Mac from a
                          browser page on this Mac (127.0.0.1 only; off until you run it; Ctrl+C stops it),
                          and from your paired phone through Manthan, end-to-end encrypted (connected Macs).
                          Also: manthan remote status | stop | pair | devices [revoke <id>]
                                | projects [add <folder>|remove <id>]
  manthan disconnect      Remove the saved key from this Mac; models and settings stay
  manthan mode local|connected
                          Switch the saved mode without reconnecting
${configureLine}
  manthan run [model] Check this Mac, install the right runtime, start a model
  manthan models      Hardware-aware model catalog for this Mac
  manthan models --all
                      Full catalog (includes models that do not fit)
  manthan install     Put \`manthan\` on your PATH (~/.local/bin)
  manthan update      Update Manthan now (only when you run it). A public build installs signed
                      public releases only; a Manthan account build updates from your account only
  manthan update --rollback
                      Put the previous Manthan back (kept by the last update)
  manthan migrate     Move the data folder from ~/.infer-pool to ~/.manthan (dry run; --yes to do it,
                      --undo to reverse). Optional: older folders keep working where they are
  manthan doctor      Pasteable support report (JSON)
  manthan licenses    Third-party notices and licence texts of this binary
${connectLines}  manthan help

${firstTime}

Flags (serve, run):
  --local                Local mode, whatever is configured
  --connected            Connected mode; an error when nothing is configured
  --offline              No download of any kind (the model must already be on disk)
  --port <n>             Local server port (default 11500)
  --host <addr>          Local server address (default 127.0.0.1)
  --allow-remote         Accept connections from other machines. Needs --host, and every
                         request must then carry the key in <data folder>/local-api-key
  --cors-origin <origin> Let a web page at this origin call the local server (repeatable)${tightMemoryLines}

${pullFlagsHeading}
  --quant <q>            A specific build, for example Q4_K_M
  --yes, -y              Accept the model licence without the prompt (for scripts)

Flags (run):
  --model <id>           Model id (see \`manthan models\`)
  --ctx <n>              Context tokens (default: recommend for this Mac)
  --max-output <n>       Max generation tokens
  --yes, -y              Accept recommended ctx / max_output (no prompt)
${noShareLine}
  --sidecar              Enable helper sidecar
  --verbose, -v          Detailed logs for support (default is quiet)
  --debug, --debug-session
                         Save each llama.cpp call in ./manthan-debug/<job-id>/
${researchLines}
Flags (update):
  --check                Report whether an update is available (no download)
  --rollback             Restore the previous binary

Flags (migrate):
  --yes, -y              Do it (default: print the plan only)
  --undo                 Reverse a migration

Examples:
  ./manthan install
  manthan pull qwen3.5-4b
  manthan serve qwen3.5-4b
  manthan ps
${connectedExamples}  manthan update
  manthan update --check
  manthan doctor
${configureExample}`;
}

async function promptLine(
  rl: ReturnType<typeof createInterface>,
  label: string,
  opts?: { default?: string },
): Promise<string> {
  const def = opts?.default;
  const suffix = def ? ` [${def}]` : "";
  const answer = (await rl.question(`${label}${suffix}: `)).trim();
  return answer || def || "";
}

export async function runConfigureInteractive(
  flags: ParsedCli,
  path = CONFIG_PATH,
): Promise<ManthanConfig> {
  const existing = loadConfig(path);
  if (!input.isTTY) {
    const enterpriseId =
      flags.enterpriseId?.trim() ||
      process.env.MANTHAN_ENTERPRISE_ID?.trim() ||
      existing?.enterpriseId ||
      "";
    const apiHost = normalizeApiHost(
      flags.apiHost ||
        process.env.MANTHAN_API_HOST ||
        process.env.API_HOST ||
        existing?.apiHost ||
        DEFAULT_API_HOST,
    );
    // --api-key-stdin: the platform installer passes the key on stdin, never on the command line.
    const stdinKey = flags.keyStdin ? await readStdinSecret() : "";
    const apiKey =
      stdinKey ||
      flags.apiKey?.trim() ||
      process.env.MANTHAN_API_KEY?.trim() ||
      process.env.MACHINE_TOKEN?.trim() ||
      existing?.apiKey ||
      "";
    if (!apiKey) {
      throw new Error(productText().configure.apiKeyFlagRequired);
    }
    if (!enterpriseId) {
      throw new Error(
        "Non-interactive configure needs --enterprise-id (or MANTHAN_ENTERPRISE_ID).",
      );
    }
    const cfg: ManthanConfig = {
      enterpriseId,
      apiHost,
      apiKey,
      lastModel: existing?.lastModel,
      lastCtx: existing?.lastCtx,
      lastMaxOutput: existing?.lastMaxOutput,
    };
    saveConfig(cfg, path);
    return cfg;
  }

  // Build-dependent wording (a public build names no console paths).
  const text = productText().configure;
  const orgLabel = text.orgLabel;
  console.log("Manthan Mac worker setup\n");
  console.log(text.intro);
  const rl = createInterface({ input, output });
  try {
    const enterpriseId =
      flags.enterpriseId?.trim() ||
      (await promptLine(rl, orgLabel, {
        default: existing?.enterpriseId || undefined,
      }));
    if (!enterpriseId) {
      throw new Error(`${orgLabel} is required.`);
    }

    const apiRaw =
      flags.apiHost?.trim() ||
      (await promptLine(rl, "API base URL / host", {
        default: existing?.apiHost || DEFAULT_API_HOST,
      }));
    const apiHost = normalizeApiHost(apiRaw || DEFAULT_API_HOST);

    // Hidden input; Enter keeps the saved key.
    rl.pause();
    const apiKeyRaw =
      flags.apiKey?.trim() ||
      (await readHidden(`${text.apiKeyPrompt}${existing?.apiKey ? " (Enter keeps the saved key)" : ""}: `)).trim();
    rl.resume();
    const apiKey = !apiKeyRaw && existing?.apiKey ? existing.apiKey : apiKeyRaw;
    if (!apiKey) {
      throw new Error(text.apiKeyRequired);
    }

    const cfg: ManthanConfig = {
      enterpriseId,
      apiHost,
      apiKey,
      lastModel: existing?.lastModel,
      lastCtx: existing?.lastCtx,
      lastMaxOutput: existing?.lastMaxOutput,
    };
    saveConfig(cfg, path);
    console.log(`\nSaved ${path}`);
    console.log(`  enterpriseId=${enterpriseId}`);
    console.log(`  apiHost=${apiHost}`);
    console.log(`  apiKey=stored in ${readConfigRecord(path)?.apiKeyStorage === "keychain" ? "the macOS Keychain" : "this file (0600)"}`);
    return cfg;
  } finally {
    rl.close();
  }
}

/**
 * Machine-aware defaults for this Mac + model (exported for tests).
 * On a Mac the default context is also capped at the practical ceiling for its memory
 * (`macPracticalCtxCap`, the same rule as the catalog and `manthan models`), so a 256K-native
 * model does not default to 256K just because the KV cache would fit. A typed --ctx still wins.
 */
export function recommendForMachine(
  modelId: string,
  caps = detectMachineCapabilities({ force: true }),
  platform: NodeJS.Platform = process.platform,
): SpawnLimitRecommendation {
  const rec = recommendSpawnLimits({
    modelId,
    ramTotalGb: caps.ramTotalGb,
    ramFreeGb: caps.ramFreeGb,
  });
  if (platform !== "darwin") return rec;
  const entry = getMacCatalogEntry(modelId);
  const cap = macPracticalCtxCap(caps.ramTotalGb, entry?.tierUseCase === "long" ? "long" : null);
  if (rec.ctx <= cap) return rec;
  return {
    ...rec,
    ctx: cap,
    maxOutput: maxOutputForContext(modelId, cap),
    rationale: [...rec.rationale, `capped at the practical ${cap.toLocaleString()} for a ${Math.round(caps.ramTotalGb)}GB Mac (memory fits more; type --ctx to override)`],
  };
}

/** y/yes turns thinking on. Enter, n, and no leave it off. */
export function parseThinkingAnswer(raw: string): boolean {
  const s = raw.trim().toLowerCase();
  if (!s || s === "n" || s === "no" || s === "off") return false;
  if (s === "y" || s === "yes" || s === "on") return true;
  throw new Error(`thinking must be y or n (got ${raw.trim()})`);
}

export function modelOffersThinking(modelId: string): boolean {
  const id = MODEL_PRESETS[modelId]?.id || modelId;
  return capabilitiesForModelRef(id).reasoning_mode === "optional";
}

/** "Starting · context 16384 · replies up to 4,096 (--yes)": the context and reply budget the engine starts with. */
export function spawnStartLine(o: { ctx: number; maxOutput: number; thinking: boolean | null; yes: boolean }): string {
  const thinkLabel = o.thinking == null ? "" : o.thinking ? " · thinking on" : " · thinking off";
  return `Starting · context ${o.ctx} · replies up to ${o.maxOutput.toLocaleString()}${thinkLabel}${o.yes ? " (--yes)" : ""}`;
}

async function promptSpawnParams(
  modelId: string,
  opts: {
    ctx?: number;
    maxOutput?: number;
    lastCtx?: number;
    lastMaxOutput?: number;
    yes?: boolean;
    /** The title line (default: the recipe label, else the id). Local serve passes the catalog id. */
    label?: string;
    /**
     * Print the "Starting · context ..." line here (default). Local serve on a Mac prints it itself,
     * after the memory plan has settled the context, so the line never shows a context the plan lowers.
     */
    announce?: boolean;
  },
): Promise<{ ctx: number; maxOutput: number; thinking: boolean | null }> {
  const caps = detectMachineCapabilities({ force: true });
  const rec = recommendForMachine(modelId, caps);
  const native = getModelNativeLimits(modelId).nativeContext;

  const skipPrompt =
    !!opts.yes ||
    (opts.ctx != null && opts.maxOutput != null) ||
    !input.isTTY ||
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_ASSUME_YES || "");

  console.log("");
  console.log(opts.label?.trim() || modelLabel(modelId));
  console.log(
    `Recommended context for this machine: ${rec.ctx}`,
  );

  /** Explicit flag wins; else scale with chosen ctx (not stale lastMaxOutput). */
  const resolveMaxForCtx = (ctx: number): number => {
    if (opts.maxOutput != null) {
      return Math.max(
        256,
        Math.min(opts.maxOutput, Math.max(256, ctx - 2_048)),
      );
    }
    // Keep last max only when reusing the same last context.
    if (
      opts.lastMaxOutput != null &&
      opts.lastCtx != null &&
      opts.lastCtx === ctx &&
      opts.ctx == null
    ) {
      return Math.max(
        256,
        Math.min(opts.lastMaxOutput, Math.max(256, ctx - 2_048)),
      );
    }
    return maxOutputForContext(modelId, ctx);
  };

  const offersThinking = modelOffersThinking(modelId);

  const finish = (
    requested: number | undefined,
    thinking: boolean | null,
    typedMax?: number,
  ): { ctx: number; maxOutput: number; thinking: boolean | null } => {
    const honored = honorRequestedContext({
      requested,
      recommended: rec.ctx,
      nativeContext: native,
    });
    if (honored.warning) console.warn(honored.warning);
    const maxOutput =
      typedMax != null
        ? Math.max(256, Math.min(typedMax, Math.max(256, honored.ctx - 2_048)))
        : resolveMaxForCtx(honored.ctx);
    if (opts.announce !== false) {
      console.log(spawnStartLine({ ctx: honored.ctx, maxOutput, thinking, yes: skipPrompt && !!(opts.yes || process.env.MANTHAN_ASSUME_YES) }));
    }
    return { ctx: honored.ctx, maxOutput, thinking };
  };

  // --yes and a non-interactive shell skip the question and leave
  // LLAMA_REASONING as it already is. A typed --ctx still gets the question.
  if (skipPrompt) {
    return finish(opts.ctx, null);
  }

  const rl = createInterface({ input, output });
  try {
    let requested: number | undefined = opts.ctx;
    if (opts.ctx == null) {
      const ctxRaw = await promptLine(
        rl,
        "Press Enter to accept, or type another context",
        { default: String(rec.ctx) },
      );
      const typed = ctxRaw.trim();
      if (typed && typed !== String(rec.ctx)) {
        const n = Number(typed);
        if (!Number.isFinite(n)) {
          throw new Error(`context must be an integer ≥ ${MIN_WORKER_CONTEXT} (got ${typed})`);
        }
        requested = Math.floor(n);
      }
    }
    // Reply budget: the recommendation scales with the chosen context. A
    // runaway turn (an unterminated tool string) runs to this limit, so the
    // operator sees the number before accepting it.
    let typedMax: number | undefined;
    if (opts.maxOutput == null) {
      const chosenCtx = honorRequestedContext({
        requested,
        recommended: rec.ctx,
        nativeContext: native,
      }).ctx;
      const recMax = resolveMaxForCtx(chosenCtx);
      const maxRaw = await promptLine(
        rl,
        "Max tokens per reply. Press Enter to accept, or type another",
        { default: String(recMax) },
      );
      const typed = maxRaw.trim();
      if (typed && typed !== String(recMax)) {
        const n = Number(typed);
        if (!Number.isFinite(n) || n < 256) {
          throw new Error(`max tokens per reply must be an integer ≥ 256 (got ${typed})`);
        }
        typedMax = Math.floor(n);
      }
    }
    let thinking: boolean | null = null;
    if (offersThinking) {
      const thinkRaw = await promptLine(rl, "Turn thinking on? y or n", {
        default: "n",
      });
      thinking = parseThinkingAnswer(thinkRaw);
    }
    return finish(requested, thinking, typedMax);
  } finally {
    rl.close();
  }
}

async function promptModel(
  loaded: { list: MacModelList; text: string },
  lastModel?: string,
): Promise<string> {
  if (!input.isTTY) {
    throw new ManthanUserError(
      manthanError("MODEL_UNSUPPORTED", {
        title: "No --model and stdin is not a TTY.",
        action: "Pass --model <id> or run in a terminal.",
      }),
    );
  }
  console.log(loaded.text);
  const isKnownModel = (id: string) => id in MODEL_PRESETS && !isNvidiaVllmOnlyModel(id);
  const labelFor = (id: string) => {
    const eid = catalogEntryIdFor(id);
    return (eid && MAC_CATALOG.find((e) => e.id === eid)?.displayName) || modelLabel(id);
  };
  const hint = pickerEnterHint({ lastModel, isKnownModel, labelFor });
  const rl = createInterface({ input, output });
  try {
    const answer = await rl.question(`\nNumber, or Enter${hint}: `);
    const r = resolvePickerAnswer({
      answer,
      choices: loaded.list.choices,
      lastModel,
      isKnownModel,
      labelFor,
      entryIdFor: catalogEntryIdFor,
    });
    if (r.kind === "error") {
      throw new ManthanUserError(manthanError("MODEL_UNSUPPORTED", { detail: r.detail }));
    }
    if (r.notice) console.log(`[manthan] ${r.notice}`);
    // A number picks the build for this Mac (its preset); Enter and typed ids run as named.
    const n = Number(answer.trim());
    if (answer.trim() && Number.isInteger(n) && n >= 1 && n <= loaded.list.choices.length) {
      return presetIdForPick(loaded.list.choices[n - 1]!, isKnownModel);
    }
    if (!isKnownModel(r.id)) {
      const row = loaded.list.choices.find((c) => c.entry.id === r.id);
      if (row) return presetIdForPick(row, isKnownModel);
      throw new ManthanUserError(manthanError("MODEL_UNSUPPORTED", { detail: `Unknown model: ${r.id}` }));
    }
    return r.id;
  } finally {
    rl.close();
  }
}

function canonicalModelId(model: string): string {
  const key = model.trim().toLowerCase();
  return MODEL_PRESETS[key]?.id || key;
}

/**
 * Runtime for `manthan run`. llama.cpp on every Mac; `--runtime mlx` falls back
 * with a one-line notice unless the undocumented MANTHAN_EXPERIMENTAL_MLX=1 is set.
 */
export function resolveRunRuntime(opts: {
  model: string;
  flag?: MacRuntimeChoice;
  yes?: boolean;
  appleSilicon: boolean;
  mlxEnabled?: boolean;
}) {
  return resolveMacRuntimeChoice({
    appleSilicon: opts.appleSilicon,
    decl: mlxDeclForCanonicalId(canonicalModelId(opts.model)),
    flag: opts.flag,
    yes: opts.yes,
    mlxEnabled: opts.mlxEnabled,
  });
}

/** Only reachable with the MLX escape hatch on (resolveMacRuntimeChoice never asks otherwise). */
async function promptRuntime(): Promise<MacRuntimeChoice> {
  if (!input.isTTY) return "llamacpp";
  console.log("\nRuntime");
  console.log("  1  llama.cpp (recommended)");
  console.log("  2  MLX");
  const rl = createInterface({ input, output });
  try {
    const answer = (await rl.question("\nNumber, or Enter [llama.cpp]: ")).trim();
    if (!answer || answer === "1" || answer.toLowerCase() === "llamacpp") return "llamacpp";
    if (answer === "2" || answer.toLowerCase() === "mlx") return "mlx";
    throw new Error(`Unknown runtime: ${answer}`);
  } finally {
    rl.close();
  }
}

function assertModelFitsThisMac(model: string): MacModelFitRow {
  if (isNvidiaVllmOnlyModel(model)) {
    throw new ManthanUserError(manthanError("MODEL_UNSUPPORTED"));
  }
  const caps = detectMachineCapabilities({ force: true });
  const row = classifyMacModelFit({
    modelId: model,
    ramTotalGb: caps.ramTotalGb,
    ramFreeGb: caps.ramFreeGb,
  });
  if (row.fit === "unavailable") {
    throw new ManthanUserError(
      manthanError("MEMORY_TOO_LOW", {
        title: `Not enough memory for ${model} on this Mac.`,
        // The public build is used from PATH; the account build's wording is unchanged.
        action: row.reason + (distributionForBuild() === "public" ? " Run `manthan models` for options that fit." : " Run `./manthan models` for options that fit."),
        detail: `model=${model} ram=${caps.ramTotalGb}GB free=${caps.ramFreeGb}GB`,
      }),
    );
  }
  return row;
}

function pathInside(root: string, target: string): boolean {
  const prefix = root.endsWith(sep) ? root : root + sep;
  return target === root || target.startsWith(prefix);
}

/** Packed `manthan` has no repo next to it. Match the path the user passed. */
function isUnderResearchTree(real: string): boolean {
  const parts = real.split(sep);
  for (let i = 0; i < parts.length - 1; i++) {
    if (parts[i] === "research" && parts[i + 1] === "inference-speed") return true;
  }
  return false;
}

function researchLlamaError(title: string): ManthanUserError {
  return new ManthanUserError(
    manthanError("UNKNOWN", {
      title,
      action:
        "Pass a llama-server under research/inference-speed. A normal manthan run does not need --research.",
    }),
  );
}

/** Research override for this process. Absent flag leaves llama binary selection alone. */
export function applyResearchMode(
  flags: Pick<ParsedCli, "research" | "researchLlama">,
  runtime: MacRuntimeChoice,
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  if (flags.researchLlama && !flags.research) {
    throw researchLlamaError("--research-llama requires --research");
  }
  if (!flags.research) return null;
  if (runtime !== "llamacpp") {
    throw researchLlamaError("--research is llama.cpp only");
  }
  env.MANTHAN_RESEARCH = "1";
  if (!flags.researchLlama) return null;
  const abs = isAbsolute(flags.researchLlama)
    ? flags.researchLlama
    : resolve(flags.researchLlama);
  if (!existsSync(abs)) {
    throw researchLlamaError(`--research-llama not found: ${abs}`);
  }
  const real = realpathSync(abs);
  if (basename(real) !== "llama-server") {
    throw researchLlamaError("--research-llama must be a llama-server binary");
  }
  const pinRoot = join(manthanStateDir(), "bin");
  if (existsSync(pinRoot) && pathInside(realpathSync(pinRoot), real)) {
    throw researchLlamaError(`--research-llama must not point inside ${pinRoot}`);
  }
  if (!isUnderResearchTree(real)) {
    throw researchLlamaError("--research-llama must live under research/inference-speed");
  }
  env.LLAMA_SERVER_BIN = real;
  env.RPC_SERVER_BIN = real;
  return real;
}

export function applyConfigToEnv(
  cfg: ManthanConfig,
  model: string,
  sidecar: boolean,
  opts?: {
    verbose?: boolean;
    debug?: boolean;
    ctx?: number;
    maxOutput?: number;
    thinking?: boolean | null;
    runtime?: MacRuntimeChoice;
    noShare?: boolean;
  },
): void {
  process.env.MANTHAN_STANDALONE = "1";
  // The agent's connection carries the credential: only to a trusted Manthan Cloud host.
  try {
    canonicalApiHost(cfg.apiHost);
  } catch (err) {
    accountExit(err);
  }
  // Agent hello still sends `token` (the member API key for Mac BYO), but the key is not copied into
  // the environment, which every child process would inherit: the agent reads it from the Keychain
  // or the 0600 settings file (shared/stored-credential.ts).
  delete process.env.MACHINE_TOKEN;
  delete process.env.MANTHAN_API_KEY;
  process.env.MANTHAN_CREDENTIAL_FROM = "config";
  process.env.MANTHAN_CONFIG = CONFIG_PATH;
  process.env.MODEL = model;
  pinConfiguredApiEnv(cfg.apiHost);
  process.env.MANTHAN_ENTERPRISE_ID = cfg.enterpriseId;
  process.env.MANTHAN_ENTERPRISE_SHARED = opts?.noShare ? "0" : "1";
  // The Mac binary is always a full node. Ignore ambient SHARD_ROLE=auto
  // from the shell so laptops never enter leader/helper election.
  const shardOverride = (process.env.MANTHAN_SHARD_ROLE || "").trim().toLowerCase();
  process.env.SHARD_ROLE =
    shardOverride === "leader" ||
    shardOverride === "helper" ||
    shardOverride === "auto"
      ? shardOverride
      : "full";
  if (opts?.runtime) {
    process.env.MANTHAN_RUNTIME = opts.runtime;
  } else if (!(process.env.MANTHAN_RUNTIME || "").trim()) {
    process.env.MANTHAN_RUNTIME = "llamacpp";
  }
  if (opts?.ctx != null && opts.ctx >= MIN_WORKER_CONTEXT) {
    process.env.LLAMA_CTX = String(opts.ctx);
    process.env.MANTHAN_CONTEXT_LIMIT = String(opts.ctx);
  }
  if (opts?.maxOutput != null && opts.maxOutput >= 256) {
    process.env.LLAMA_MAX_TOKENS = String(opts.maxOutput);
  }
  if (opts?.thinking != null) {
    process.env.LLAMA_REASONING = opts.thinking ? "on" : "off";
    // Thinking on means a real thought: clients that send no effort (Claude
    // Code) get the medium budget, not the fleet's cheap low one.
    if (opts.thinking && !process.env.LLAMA_REASONING_UNSET?.trim()) {
      process.env.LLAMA_REASONING_UNSET = "medium";
    }
  }
  if (sidecar) {
    process.env.SIDECAR_ENABLED = "1";
  } else if (
    !/^(1|true|yes|on)$/i.test(process.env.SIDECAR_ENABLED || "")
  ) {
    process.env.SIDECAR_ENABLED = "0";
  }

  const verbose =
    !!opts?.verbose ||
    /^(1|true|yes|on)$/i.test((process.env.MANTHAN_VERBOSE || "").trim());
  if (opts?.debug) process.env.MANTHAN_DEBUG = "1";
  if (verbose) {
    process.env.MANTHAN_VERBOSE = "1";
    delete process.env.MANTHAN_QUIET;
  } else {
    // Default: short status lines, no sudo purge password prompt.
    if (!(process.env.MANTHAN_QUIET || "").trim()) {
      process.env.MANTHAN_QUIET = "1";
    }
    if (!(process.env.NO_PURGE || "").trim()) {
      process.env.NO_PURGE = "1";
    }
  }

  // ≤16GB Macs: one parallel slot unless the operator set LLAMA_PARALLEL.
  const caps = detectMachineCapabilities({ force: true });
  if (!(process.env.LLAMA_PARALLEL || "").trim()) {
    if (caps.ramTotalGb > 0 && caps.ramTotalGb <= 16) {
      process.env.LLAMA_PARALLEL = "1";
    }
  }
  // llama's RAM prompt cache shares unified memory with the weights. Size it
  // like the MLX snapshot budget (half the room after weights and OS headroom)
  // instead of the fleet's flat 8192 MiB, unless the operator set it.
  if (!(process.env.LLAMA_CACHE_RAM ?? "").trim() && caps.ramTotalGb > 0) {
    const weightGb = getModelNativeLimits(model).weightGbApprox ?? 0;
    const room = Math.max(0, caps.ramTotalGb - weightGb - 6);
    const mib = Math.floor(mlxPromptCacheBudgetBytes(room) / 2 ** 20);
    if (mib < 8192) process.env.LLAMA_CACHE_RAM = String(mib);
  }
}

/** Settings that belong to a connected account or a fleet role. A local start carries none of them. */
const CONNECTED_ONLY_ENV = [
  "MACHINE_TOKEN",
  "MANTHAN_API_KEY",
  "MANTHAN_CREDENTIAL_FROM",
  "MANTHAN_ENTERPRISE_ID",
  "ENTERPRISE_ID",
  "MANTHAN_ENTERPRISE_SHARED",
  "MANTHAN_STANDALONE",
  "MANTHAN_SHARD_ROLE",
  "MANTHAN_IS_SIDECAR",
  "API_URL",
  "API_HOST",
  "MANTHAN_API_HOST",
  "RPC_PEERS",
] as const;

/**
 * Environment for a local start: the mode, one full node on loopback, no sidecar, no
 * package-manager install, and no setting of a connected account (even when a config file exists).
 */
function applyLocalEnv(
  model: string,
  opts?: {
    verbose?: boolean;
    debug?: boolean;
    ctx?: number;
    maxOutput?: number;
    thinking?: boolean | null;
    /** The local serve memory plan: its slots, prompt cache and checkpoints replace the RAM rules below. */
    memoryPlan?: LocalServeMemoryPlan | null;
    /** The catalog id the user selected, shown to clients when `model` is an internal preset id or a file path. */
    publicModelId?: string | null;
  },
): void {
  process.env[MODE_ENV] = "local";
  for (const key of CONNECTED_ONLY_ENV) delete process.env[key];
  process.env.MODEL = model;
  if (opts?.publicModelId?.trim()) process.env.MANTHAN_LOCAL_MODEL_ID = opts.publicModelId.trim();
  else delete process.env.MANTHAN_LOCAL_MODEL_ID;
  process.env.SHARD_ROLE = "full";
  process.env.SIDECAR_ENABLED = "0";
  process.env.MANTHAN_AUTO_BREW_LLAMA = "0";
  process.env.LLAMA_HOST = "127.0.0.1";
  process.env.MANTHAN_RUNTIME = "llamacpp";
  if (opts?.ctx != null && opts.ctx >= MIN_WORKER_CONTEXT) {
    process.env.LLAMA_CTX = String(opts.ctx);
    process.env.MANTHAN_CONTEXT_LIMIT = String(opts.ctx);
  }
  if (opts?.maxOutput != null && opts.maxOutput >= 256) {
    process.env.LLAMA_MAX_TOKENS = String(opts.maxOutput);
  }
  if (opts?.thinking != null) {
    process.env.LLAMA_REASONING = opts.thinking ? "on" : "off";
    if (opts.thinking && !process.env.LLAMA_REASONING_UNSET?.trim()) {
      process.env.LLAMA_REASONING_UNSET = "medium";
    }
  }
  const verbose = !!opts?.verbose || /^(1|true|yes|on)$/i.test((process.env.MANTHAN_VERBOSE || "").trim());
  if (opts?.debug) process.env.MANTHAN_DEBUG = "1";
  if (verbose) {
    process.env.MANTHAN_VERBOSE = "1";
    delete process.env.MANTHAN_QUIET;
  } else {
    if (!(process.env.MANTHAN_QUIET || "").trim()) process.env.MANTHAN_QUIET = "1";
  }
  // Local mode never purges, verbose or not (the agent refuses it too: purge-mac.ts).
  process.env.NO_PURGE = "1";
  if (opts?.memoryPlan) {
    Object.assign(process.env, localServePlanEnv(opts.memoryPlan));
    return;
  }
  // Same slot and prompt-cache sizing as a connected start on this Mac.
  const caps = detectMachineCapabilities({ force: true });
  if (!(process.env.LLAMA_PARALLEL || "").trim() && caps.ramTotalGb > 0 && caps.ramTotalGb <= 16) {
    process.env.LLAMA_PARALLEL = "1";
  }
  if (!(process.env.LLAMA_CACHE_RAM ?? "").trim() && caps.ramTotalGb > 0) {
    const weightGb = getModelNativeLimits(model).weightGbApprox ?? 0;
    const room = Math.max(0, caps.ramTotalGb - weightGb - 6);
    const mib = Math.floor(mlxPromptCacheBudgetBytes(room) / 2 ** 20);
    if (mib < 8192) process.env.LLAMA_CACHE_RAM = String(mib);
  }
}

/** `--port`, `--host`, `--allow-remote`, `--cors-origin` for the local server (the agent reads them). */
function applyServeFlagsToEnv(flags: ParsedCli): void {
  if (flags.port != null) process.env[SERVE_PORT_ENV] = String(flags.port);
  if (flags.host) process.env[SERVE_HOST_ENV] = flags.host;
  if (flags.allowRemote) process.env[SERVE_ALLOW_REMOTE_ENV] = "1";
  if (flags.corsOrigins.length > 0) process.env[SERVE_CORS_ORIGINS_ENV] = flags.corsOrigins.join(",");
}

/**
 * True when a command other than `run` behaves as local: asked for, the saved choice is local mode
 * (`manthan mode local` keeps the connection), or there is no usable connected configuration. Such a command reads the built-in catalog and contacts nothing.
 */
function commandIsLocal(flags: ParsedCli): boolean {
  if (flags.local) return true;
  if (flags.connected) return false;
  return configState() !== "valid" || savedModeOf(CONFIG_PATH) === "local";
}

async function confirmYesNo(question: string): Promise<boolean> {
  if (!input.isTTY) return false;
  const rl = createInterface({ input, output });
  try {
    return /^y(es)?$/i.test((await rl.question(`${question}: `)).trim());
  } finally {
    rl.close();
  }
}

async function startAgent(): Promise<void> {
  await import("../apps/agent/src/index");
}

function isEnvDrivenChild(): boolean {
  const hasAuth = resolveMachineCredential(process.env).ok && !!process.env.MODEL?.trim();
  if (
    hasAuth &&
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_IS_SIDECAR || "")
  ) {
    return true;
  }
  // Caffeinate re-exec: parent already applied config env.
  if (hasAuth && process.env.INFER_POOL_CAFFEINATED === "1") {
    return true;
  }
  // The same re-exec for a local start: the parent already decided the mode and the model.
  if (isLocalMode() && !!process.env.MODEL?.trim() && process.env.INFER_POOL_CAFFEINATED === "1") {
    return true;
  }
  return false;
}

/** `manthan models` with no connected account: the built-in catalog and each model's licence. */
async function cmdModelsLocal(flags: ParsedCli): Promise<void> {
  installMacGpuBudget();
  if (process.platform === "darwin") {
    const loaded = await loadThisMacModelList({ apiHost: "", localOnly: true, footer: false });
    console.log(loaded.text);
  }
  const catalog = localCatalog();
  const rows = flags.all
    ? catalog
    : catalog.filter((e) => (e.lifecycle === "recommended" || e.lifecycle === "available") && !notOfferedReason(e));
  console.log(formatLicenseTable(rows, modelsCacheDir()));
  if (distributionForBuild() === "public") {
    const choice = resolveBackendChoice({ flag: flags.backend, env: process.env, config: readBackendConfig() }).choice;
    console.log(formatBackendTable(backendRows(rows, choice), choice));
  }
}

/**
 * Run a model download (pull, or the download step of a local serve) with Ctrl-C and SIGTERM
 * handled: the transfer stops, the partial file is kept, one line says the same `pull` resumes it,
 * and the exit code is 130 (SIGINT) or 143 (SIGTERM).
 */
export async function withDownloadInterrupt(id: string, run: () => Promise<PullResult>, quant?: string | null): Promise<PullResult> {
  const remove = installDownloadInterruptHandlers(id, { quant });
  try {
    return await run();
  } catch (err) {
    if (err instanceof DownloadInterrupted) {
      console.error(interruptedMessage(id, err.partialBytes, quant));
      process.exit(err.exitCode);
    }
    throw err;
  } finally {
    remove();
  }
}

async function cmdPull(flags: ParsedCli): Promise<void> {
  if (flags.offline) process.env[OFFLINE_ENV] = "1";
  const caps = detectMachineCapabilities({ force: true });
  const id = flags.model || "";
  await withDownloadInterrupt(id, () =>
    pullModel({
      id,
      quant: flags.quant,
      yes: flags.yes,
      modelsDir: modelsCacheDir(),
      ramGb: caps.ramTotalGb,
      wiredCapGb: localWiredCapReading(),
      confirm: confirmYesNo,
      download: downloadModelFile,
    }),
    flags.quant,
  );
}

async function cmdRm(flags: ParsedCli): Promise<void> {
  const status = await localServerStatus();
  const loaded = status.running ? String(status.health.model ?? status.state.model) : null;
  const { entry, removed } = removeModel({
    id: flags.model || "",
    quant: flags.quant,
    modelsDir: modelsCacheDir(),
    loadedModel: loaded,
  });
  if (removed.length === 0) {
    console.log(`[manthan] ${entry.id}: nothing to remove.`);
    return;
  }
  for (const p of removed) console.log(`[manthan] removed ${p}`);
}

async function cmdPs(): Promise<void> {
  console.log(formatLocalServerStatus(await localServerStatus()));
}

async function cmdModels(flags: ParsedCli): Promise<void> {
  if (commandIsLocal(flags)) {
    await cmdModelsLocal(flags);
    return;
  }
  const caps = detectMachineCapabilities({ force: true });
  const cfg = loadConfig();
  const apiHost = normalizeApiHost(
    flags.apiHost || cfg?.apiHost || DEFAULT_API_HOST,
  );
  installMacGpuBudget();
  if (!flags.all && process.platform === "darwin") {
    const loaded = await loadThisMacModelList({
      apiHost,
      apiKey: cfg?.apiKey,
      enterpriseId: cfg?.enterpriseId,
    });
    console.log(loaded.text);
    return;
  }
  const catalog = await fetchModelCatalog({ apiHost });
  const cards = mergeCatalogWithLocal({
    localModelIds: flags.all
      ? listMacModelRecipes()
      : listMacPickerModelRecipes(),
    cloudModels: catalog.models,
    ramTotalGb: caps.ramTotalGb,
    ramFreeGb: caps.ramFreeGb,
    all: flags.all,
  });
  console.log(
    formatMergedModelCatalog({
      ramTotalGb: caps.ramTotalGb,
      cards,
      catalogSource: catalog.source,
      catalogStale: catalog.stale,
      showAll: flags.all,
    }),
  );
}

/** The Mac model list `manthan models` prints for these flags (built-in catalog, or the org's). */
async function modelsCommandList(flags: ParsedCli, cfg: ManthanConfig | null): Promise<MacModelList> {
  installMacGpuBudget();
  if (commandIsLocal(flags)) return (await loadThisMacModelList({ apiHost: "", localOnly: true, footer: false })).list;
  const apiHost = normalizeApiHost(flags.apiHost || cfg?.apiHost || DEFAULT_API_HOST);
  return (await loadThisMacModelList({ apiHost, apiKey: cfg?.apiKey, enterpriseId: cfg?.enterpriseId })).list;
}

/**
 * The `models` part of `manthan doctor`. Public build: the rows of the list `manthan models`
 * prints (same offered models, same fit verdict), so the two never disagree. Account build:
 * unchanged (every recipe and its memory fit).
 */
export function doctorModels(
  distribution: Distribution,
  list: MacModelList | null,
  // Optional memory snapshot (tests): free RAM moves between two reads on a busy machine.
  memory?: { ramTotalGb?: number; ramFreeGb?: number },
): Array<{ id: string; fit: string; reason?: string }> {
  if (distribution === "public" && list) return doctorModelRows(list);
  return listMacModelsForThisMachine({
    includeUnavailable: true,
    includeHidden: true,
    ...memory,
  }).map(
    (r) => ({
      id: r.id,
      fit: r.fit,
    }),
  );
}

/** `doctor` (public build): the backend choice, MLX runtime availability, and each model's MLX status. */
function doctorBackendSection(): Record<string, unknown> {
  const resolved = resolveBackendChoice({ env: process.env, config: readBackendConfig() });
  const hw = thisMacMlxHardware();
  const installed = hw.appleSilicon ? mlxRuntimeInstalled() : false;
  return {
    choice: resolved.choice,
    source: resolved.source,
    configFile: backendConfigPath(),
    mlxRuntime: {
      appleSilicon: hw.appleSilicon,
      macosMajor: hw.macosMajor ?? null,
      installed,
      python: installed ? mlxVenvPython() : null,
      pins: MLX_RUNTIME_LOCK.pins,
      downloadIfNeeded: installed ? null : `${MLX_RUNTIME_LOCK.wheels.length} wheels and Python ${MLX_RUNTIME_LOCK.python.version}, each checked by sha256`,
    },
    models: backendRows(localOfferedEntries(localCatalog()), resolved.choice),
  };
}

async function cmdDoctor(flags: ParsedCli): Promise<void> {
  const cfg = loadConfig();
  let preflight: Record<string, unknown> | null = null;
  try {
    // No connected account: the report is built from this machine alone.
    const local = commandIsLocal(flags);
    const pf = await runMacPreflight({
      apiHost: local ? undefined : flags.apiHost || cfg?.apiHost,
      skipApi: local,
      quiet: false,
    });
    preflight = pf as unknown as Record<string, unknown>;
  } catch (err) {
    preflight = {
      ok: false,
      error: mapUnknownToManthanError(err, { verbose: true }),
    };
  }
  const selfPath = resolveSelfBinaryPath();
  const report = buildDoctorReport({
    config: cfg
      ? {
          enterpriseId: cfg.enterpriseId,
          apiHost: cfg.apiHost,
          hasApiKey: !!cfg.apiKey,
          lastModel: cfg.lastModel || null,
        }
      : null,
    cli: {
      path: selfPath,
      sha256: selfPath && existsSync(selfPath) ? sha256File(selfPath) : null,
      lastUpdate: loadCliUpdateState(),
    },
    preflight,
    // Chip, GPU cores, memory, GPU budget and pressure exactly as the model picker sees them.
    hardware: doctorHardware(undefined, { local: commandIsLocal(flags) }),
    models: doctorModels(
      distributionForBuild(),
      distributionForBuild() === "public" && process.platform === "darwin" ? await modelsCommandList(flags, cfg) : null,
    ),
  });
  const docConfigState = configState();
  const serverStatus = await localServerStatus();
  const modelsDir = modelsCacheDir();
  const localSection = {
    // What a plain `manthan run` does on this machine.
    runMode:
      docConfigState === "valid" ? (savedModeOf(CONFIG_PATH) === "local" ? "local (saved choice)" : "connected") : docConfigState === "absent" || docConfigState === "local-only" ? "local" : "error: configuration file unusable",
    configFile: docConfigState,
    // Where Manthan keeps its data (shared/state-dir.ts) and why.
    dataFolder: describeStateDir(),
    offline: /^(1|true|yes|on)$/i.test((process.env[OFFLINE_ENV] || "").trim()),
    modelsDir,
    downloaded: localCatalog().flatMap((e) =>
      e.builds
        .filter((b) => existsSync(join(modelsDir, b.file)))
        .map((b) => ({ id: e.id, quant: b.quant, license: e.license })),
    ),
    server: serverStatus.running
      ? { running: true, pid: serverStatus.state.pid, port: serverStatus.state.port, health: serverStatus.health, backend: serverStatus.state.backend ?? null }
      : { running: false, stale: serverStatus.stale },
    ...(distributionForBuild() === "public" ? { backend: doctorBackendSection() } : {}),
  };
  console.log(JSON.stringify({ ...report, local: localSection }, null, 2));
}

function cmdInstall(): void {
  const result = installManthanToPath();
  if (result.alreadyThere) {
    console.log(`[manthan] Already installed at ${result.path}`);
  } else {
    console.log(`[manthan] Installed to ${result.path}`);
  }
  // The next step: the public build starts in local mode (pick a model); the account build configures.
  const next = installNextStep(distributionForBuild());
  if (result.onPath) {
    console.log(`You can run: manthan ${next}`);
  } else if (result.pathHint) {
    console.log("");
    console.log(result.pathHint);
    console.log("");
    console.log("Or run directly:");
    console.log(`  ${result.path} ${next}`);
  }
}

/** What `manthan install` suggests next: `models` in the public build, `configure` in the account build. */
export function installNextStep(distribution: Distribution): string {
  return distribution === "public" ? "models" : "configure";
}

/**
 * What `manthan update` does, fixed by the build (shared/release-channels.ts). A public build
 * updates only from the public releases, whatever is configured; a commercial build only from the
 * Manthan account. Neither ever switches to the other channel.
 */
export type UpdatePlan =
  | { kind: "public" }
  | { kind: "public-refuse-connected" }
  | { kind: "commercial" }
  | { kind: "commercial-no-account"; reason: "absent" | "local-flag" };

export function planUpdate(opts: {
  distribution: Distribution;
  local: boolean;
  connected: boolean;
  configState: "valid" | "absent" | "invalid" | "local-only";
}): UpdatePlan {
  if (opts.distribution === "public") {
    return opts.connected ? { kind: "public-refuse-connected" } : { kind: "public" };
  }
  if (opts.local) return { kind: "commercial-no-account", reason: "local-flag" };
  // Valid config, --connected, or an unusable config file: the connected update, as in the
  // release before the open-source work (an unusable file starts `manthan configure`, or fails
  // with CONFIG_MISSING under --check). Never the public channel.
  if (opts.configState === "valid" || opts.connected || opts.configState === "invalid") return { kind: "commercial" };
  return { kind: "commercial-no-account", reason: "absent" };
}

/** Printed by a commercial build when it has no account to update from. Never points at GitHub. */
export function commercialNoAccountMessage(): string {
  return productText().updateNoAccount;
}

async function cmdUpdate(flags: ParsedCli): Promise<void> {
  if (flags.rollback) {
    const r = rollbackManthanBinary();
    console.log("[manthan] Rolled back to the previous Manthan.");
    console.log(`  path=${r.path}`);
    console.log(`  sha256=${r.restoredSha256}`);
    console.log(`  the version you rolled back from is kept as ${r.path}.previous`);
    return;
  }
  const plan = planUpdate({
    distribution: distributionForBuild(),
    local: flags.local,
    connected: flags.connected,
    configState: configState(),
  });
  if (plan.kind === "public-refuse-connected") {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "This is the public Manthan build: it updates only from the public releases.",
        action: "Run `manthan update` without --connected. A Manthan account does not change where this build updates from.",
        detail: "update_channel:public",
      }),
    );
  }
  if (plan.kind === "commercial-no-account") {
    console.log(commercialNoAccountMessage());
    if (isDevBuild()) console.log("  (development build: run from source; it does not update itself)");
    return;
  }
  if (plan.kind === "public") {
    // A connected Mac that cannot reach GitHub falls back to the platform's mirror of the same signed files.
    const conn = configState() === "valid" ? loadConfig() : null;
    // The mirror request carries the key: only to a canonical HTTPS host (otherwise no mirror).
    let mirrorHost = "";
    try {
      mirrorHost = conn ? canonicalApiHost(conn.apiHost) : "";
    } catch {
      mirrorHost = "";
    }
    const r = await runManthanPublicSelfUpdate({
      checkOnly: flags.check,
      mirror: conn && mirrorHost ? { baseUrl: `https://${mirrorHost}/v1/enterprise/manthan-node/signed`, headers: { authorization: `Bearer ${conn.apiKey}`, "x-enterprise-id": conn.enterpriseId, "x-manthan-update": "signed-v1" } } : null,
    });
    const signer = `release ${r.version}, signed by release key ${r.keyId} (${r.trustedComment})`;
    if (r.status === "up_to_date") {
      console.log("[manthan] Already up to date.");
      console.log(`  path=${r.path}`);
      console.log(`  sha256=${r.sha256}`);
    } else if (r.status === "check_only") {
      console.log("[manthan] Update available.");
      console.log(`  path=${r.path}`);
      console.log(`  current  ${r.current}`);
      console.log(`  latest   ${r.remote}`);
      console.log(`  ${signer}`);
      console.log("Run `manthan update` to install.");
      return;
    } else {
      console.log("[manthan] Updated.");
      console.log(`  path=${r.path}`);
      console.log(`  sha256=${r.sha256}`);
      console.log(`  previous version kept at ${r.previousPath} (manthan update --rollback)`);
      console.log("Quit manthan if it is running, then start it again.");
    }
    console.log(`  ${signer}`);
    console.log(`  releases: ${r.releasesPage}`);
    return;
  }
  let cfg = loadConfig();
  if (!cfg?.apiKey?.trim() || !cfg.enterpriseId?.trim()) {
    if (!flags.check) {
      console.log("No config yet - starting setup before update.\n");
      cfg = await runConfigureInteractive(flags);
    } else {
      throw new ManthanUserError(manthanError("CONFIG_MISSING"));
    }
  }
  if (!cfg?.apiKey?.trim()) {
    throw new ManthanUserError(manthanError("CONFIG_MISSING"));
  }

  const apiHost = normalizeApiHost(
    flags.apiHost || cfg.apiHost || DEFAULT_API_HOST,
  );
  const apiKey = flags.apiKey?.trim() || cfg.apiKey;
  const enterpriseId = flags.enterpriseId?.trim() || cfg.enterpriseId;
  process.env.API_HOST = apiHost;
  process.env.MANTHAN_API_HOST = apiHost;
  // The key is passed to the updater directly; helpers that need it read it from storage.
  if (!flags.apiKey?.trim()) {
    process.env.MANTHAN_CREDENTIAL_FROM = "config";
    process.env.MANTHAN_CONFIG = CONFIG_PATH;
  }
  process.env.MANTHAN_ENTERPRISE_ID = enterpriseId;

  const result = await runManthanSelfUpdate({
    apiHost,
    apiKey,
    enterpriseId,
    checkOnly: flags.check,
  });
  const pin = await syncManthanLlamaPin({ checkOnly: flags.check });
  const pinNote =
    pin.status === "current"
      ? `llama pin current (${pin.sha256})`
      : pin.status === "updated"
        ? `llama pin updated (${pin.sha256})`
        : pin.status === "available"
          ? `llama pin update available (${pin.sha256})`
          : "llama pin not published";
  const releaseNote = releaseVerificationNote(result.verification);

  if (result.status === "up_to_date" && (pin.status === "current" || pin.status === "unavailable")) {
    console.log("[manthan] Already up to date.");
    console.log(`  api=${result.apiHost}  artifact=${result.artifactId}`);
    console.log(`  path=${result.path}`);
    console.log(`  sha256=${result.sha256}`);
    console.log(`  ${releaseNote}`);
    console.log(`  ${pinNote}`);
    console.log(
      "  (Editing source is not enough - pack + restart API, then update again.)",
    );
    return;
  }
  if (result.status === "check_only" || pin.status === "available") {
    console.log("[manthan] Update available.");
    console.log(`  api=${apiHost}  artifact=${result.artifactId}`);
    console.log(`  path=${result.path}`);
    if (result.status === "check_only") {
      console.log(`  cli current  ${result.current}`);
      console.log(`  cli latest   ${result.remote}`);
    } else {
      console.log(`  cli sha256=${result.sha256}`);
    }
    console.log(`  ${releaseNote}`);
    console.log(`  ${pinNote}`);
    console.log("Run `./manthan update` to install.");
    return;
  }
  console.log("[manthan] Updated.");
  console.log(`  api=${result.apiHost}  artifact=${result.artifactId}`);
  console.log(`  path=${result.path}`);
  console.log(`  sha256=${result.sha256}`);
  console.log(`  ${releaseNote}`);
  console.log(`  ${pinNote}`);
  if (pin.status === "updated") {
    console.log("Quit manthan run if it is open, then start it again.");
  }
}

/**
 * `manthan run` / `manthan serve`. The mode is decided here, once, before any network or engine
 * work, and exported as MANTHAN_MODE. A connected run never becomes a local one.
 */
/** The configuration file as the mode decision sees it (Keychain-aware). */
function configState(): ReturnType<typeof configFileState> {
  return configFileState(CONFIG_PATH, {
    exists: existsSync,
    read: (p) => readFileSync(p, "utf8"),
    keychainKey: () => keychainFor(CONFIG_PATH)?.read() ?? null,
  });
}

/**
 * Before the first run decides its mode (unified runtime):
 * - unattended platform installs: MANTHAN_API_HOST, MANTHAN_ENTERPRISE_ID and MANTHAN_API_KEY (or a
 *   single-use MANTHAN_INSTALL_CODE) configure connected mode without a question;
 * - an interactive first run (no settings at all) shows the selector once and saves the choice;
 * - an older file with a plaintext key moves the key into the Keychain.
 * Nothing here runs for `serve`, `--local` or `--connected` (explicit choices).
 */
async function prepareFirstRun(flags: ParsedCli): Promise<void> {
  if (configState() === "valid") {
    if (migrateKeyToKeychain(CONFIG_PATH)) console.log("[manthan] Your Manthan Cloud key now lives in the macOS Keychain.");
    return;
  }
  if (flags.serve || flags.local || flags.connected || configState() !== "absent") return;
  const env = process.env;
  if (env.MANTHAN_INSTALL_CODE?.trim() || (env.MANTHAN_API_KEY?.trim() && env.MANTHAN_ENTERPRISE_ID?.trim())) {
    await connectAccount({ ...flags, installCode: env.MANTHAN_INSTALL_CODE?.trim() || undefined }, { quietIntro: true });
    return;
  }
  if (!interactiveTerminal(env, flags.yes)) return;
  const choice = await runSelector();
  if (choice === null) {
    console.log("[manthan] Nothing chosen. Run `manthan setup` to choose later.");
    process.exit(0);
  }
  if (choice === "local") {
    saveModeChoice("local");
    console.log("[manthan] Local mode saved. Change it any time with `manthan setup`.");
    return;
  }
  await connectAccount(flags, {});
}

async function cmdRun(flags: ParsedCli): Promise<void> {
  await prepareFirstRun(flags);
  const decision = resolveRunMode({
    command: flags.serve ? "serve" : "run",
    local: flags.local,
    connected: flags.connected,
    config: configState(),
    savedMode: savedModeOf(CONFIG_PATH),
    configPath: CONFIG_PATH,
  });
  if ("error" in decision) {
    console.error(`[manthan] ${decision.error}`);
    process.exit(decision.exitCode);
  }
  process.env[MODE_ENV] = decision.mode;
  if (decision.notice) console.log(decision.notice);
  if (flags.offline) process.env[OFFLINE_ENV] = "1";
  if (decision.mode === "local") {
    await cmdRunLocal(flags);
    return;
  }
  await cmdRunConnected(flags);
}

/** True when something already listens on `hostname:port` (the local server could not bind it). */
export function portInUse(hostname: string, port: number): Promise<boolean> {
  return new Promise((done) => {
    const probe = createServer();
    probe.once("error", (err: NodeJS.ErrnoException) => done(err.code === "EADDRINUSE"));
    probe.listen({ host: hostname, port, exclusive: true }, () => probe.close(() => done(false)));
  });
}

export function portInUseMessage(hostname: string, port: number): string {
  return (
    `Port ${port} on ${hostname} is already in use. Another \`manthan serve\` may be running (check with \`manthan ps\`): ` +
    "stop it, or choose another port with --port <n>."
  );
}

/** The MLX runtime state for the selection: present, installable now, or neither. */
function mlxRuntimeState(): MlxRuntimeState {
  if (mlxRuntimeInstalled()) return "installed";
  return isOffline() ? "missing" : "installable";
}

/** Where a refused backend choice came from, when the user did not type it on this command line. */
export function backendChoiceOrigin(source: string, modelId: string): string {
  if (source === "env") return " (The backend was chosen by MANTHAN_BACKEND; unset it, or pass --backend auto.)";
  if (source === "model-config") return ` (The backend for ${modelId} is saved in ${backendConfigPath()}; \`manthan backend auto --model ${modelId}\` resets it, or pass --backend auto.)`;
  if (source === "config") return ` (The backend is saved in ${backendConfigPath()}; \`manthan backend auto\` resets it, or pass --backend auto.)`;
  return "";
}

/**
 * The backend step of a local serve: choose, refuse or warn, release the other backend's engine,
 * print the backend line. MLX then starts here ("mlx"); llama.cpp returns to the existing path.
 */
async function localServeBackend(
  flags: ParsedCli,
  entry: MacCatalogEntry,
  readFacts: () => LocalMemoryFacts,
): Promise<"llamacpp" | "mlx"> {
  const resolved = resolveBackendChoice({ flag: flags.backend, env: process.env, config: readBackendConfig(), modelId: entry.id });
  if (resolved.notice) console.log(`[manthan] ${resolved.notice}`);
  const q = mlxQualificationFor(entry.id);
  // Python and memory are only read when MLX could be used at all: on the llama.cpp path the
  // memory readings (and their order) are exactly the ones the policy below takes.
  const mlxPossible = resolved.choice !== "llamacpp" && q.status !== "unavailable";
  const runtime: MlxRuntimeState = mlxPossible ? mlxRuntimeState() : "missing";
  const decision = decideLocalBackend({
    entry,
    choice: resolved.choice,
    hardware: thisMacMlxHardware(),
    runtime,
    facts: mlxPossible ? readFacts() : { ramGb: 0 },
    typedCtx: flags.ctx ?? null,
    allowTight: flags.allowTightMemory,
    stage: "before-download",
    qualification: q,
  });
  if ("refusal" in decision) throw new LocalModelError(`${decision.refusal}${backendChoiceOrigin(resolved.source, entry.id)}`, decision.exitCode);
  // Never stop the engine of a serve that is still running (another port).
  if (!(await localServerStatus()).running) stopOtherBackendEngine(decision.backend);
  process.env.MANTHAN_LOCAL_BACKEND = decision.backend;
  console.log(backendStartLine(decision.backend, decision.reason));
  if (decision.warning) console.log(`[manthan] ${decision.warning}`);
  if (decision.backend === "llamacpp") return "llamacpp";
  await serveLocalMlx(flags, entry, decision.qualification, readFacts);
  return "mlx";
}

/** Local serve on MLX: licence, locked runtime, checked weights, memory policy again, plan, start. */
async function serveLocalMlx(
  flags: ParsedCli,
  entry: MacCatalogEntry,
  q: ReturnType<typeof mlxQualificationFor>,
  readFacts: () => LocalMemoryFacts,
): Promise<void> {
  const acceptedPath = licensesAcceptedPath();
  if (!readAcceptedLicenses(acceptedPath)[entry.id]) {
    console.log(mlxLicenseNotice(entry, q, modelOrigin()));
    if (!flags.yes && !(await confirmYesNo("Download this model? y or n"))) {
      throw new LocalModelError(`Not downloaded: ${entry.id} needs a yes to its licence (answer y, or pass --yes in a script).`, 1);
    }
    recordAcceptedLicense(acceptedPath, entry);
  }
  // MLX runtime wheels and MLX config files are often under 1 MB; downloadChecked verifies the exact
  // size and sha256 of each, so the downloader's "tiny file" floor is lowered to 1 byte here only.
  const download = (url: string, dest: string) => downloadModelFile(downloadUrlFor(url), dest, { minBytes: 1 });
  let dir: string;
  try {
    await installMlxRuntime({ download: (url: string, dest: string) => downloadModelFile(url, dest, { minBytes: 1 }) });
    dir = await pullMlxWeights({ id: entry.id, qualification: q, download, origin: modelOrigin() });
  } catch (err) {
    // Install and weight-check failures carry a plain, actionable message (which file, what to do).
    if (err instanceof LocalModelError) throw err;
    throw new LocalModelError(err instanceof Error ? err.message : String(err), 1);
  }
  // Everything is on disk and checked. From here on nothing is downloaded.
  process.env[OFFLINE_ENV] = "1";
  const facts = readFacts();
  const fit = mlxFitFor(entry, q, facts, flags.ctx ?? null);
  if (!fit || !entry.memory) throw new LocalModelError(`MLX is not available for ${entry.displayName}: its memory plan cannot be computed. Use --backend llamacpp.`, 2);
  const verdict = localMemoryDecision(fit, flags.allowTightMemory);
  if (verdict === "refuse") {
    throw new LocalModelError(
      localMemoryRefusal({ displayName: entry.displayName, quant: "MLX", fit, alternative: null, stage: "before-load", allowTight: flags.allowTightMemory }),
      2,
    );
  }
  if (verdict === "start_tight") console.log(localMemoryTightWarning({ displayName: entry.displayName, quant: "MLX", fit }));
  const runId = entry.id;
  const isPreset = runId in MODEL_PRESETS && !isNvidiaVllmOnlyModel(runId);
  let spawn: { ctx?: number; maxOutput?: number; thinking: boolean | null } = { ctx: flags.ctx, maxOutput: flags.maxOutput, thinking: null };
  if (isPreset) {
    spawn = await promptSpawnParams(runId, { ctx: flags.ctx, maxOutput: flags.maxOutput, yes: flags.yes, label: entry.id, announce: false });
  }
  const ctx = spawn.ctx ?? flags.ctx ?? localMinUsableCtx(entry);
  const plan = planMlxServeMemory({
    ...facts,
    safetensorsBytes: mlxWeightsBytes(q),
    arch: entry.memory,
    nativeCtx: entry.nativeContext,
    ctx,
    ctxTyped: flags.ctx != null,
    minCtx: localMinUsableCtx(entry),
    tight: verdict === "start_tight",
  });
  console.log(localMemoryPlanLine(plan));
  spawn =
    plan.ctx !== ctx && isPreset
      ? { ...spawn, ctx: plan.ctx, maxOutput: Math.min(spawn.maxOutput ?? Infinity, maxOutputForContext(runId, plan.ctx)) }
      : { ...spawn, ctx: plan.ctx };
  if (spawn.ctx != null && spawn.maxOutput != null) {
    console.log(spawnStartLine({ ctx: spawn.ctx, maxOutput: spawn.maxOutput, thinking: spawn.thinking, yes: !!(flags.yes || process.env.MANTHAN_ASSUME_YES) }));
  }
  applyLocalEnv(runId, {
    verbose: flags.verbose,
    debug: flags.debug,
    ctx: spawn.ctx,
    maxOutput: spawn.maxOutput,
    thinking: spawn.thinking,
    memoryPlan: plan,
    publicModelId: entry.id,
  });
  Object.assign(process.env, mlxServePlanEnv(plan), {
    MANTHAN_RUNTIME: "mlx",
    MANTHAN_LOCAL_BACKEND: "mlx",
    [MLX_VERIFIED_MODEL_DIR_ENV]: dir,
    [MLX_LOCKED_RUNTIME_ENV]: "1",
  });
  const debugDir = pinManthanDebugDir(process.env, process.cwd());
  if (debugDir) console.log(`[manthan] debug folder ${debugDir}`);
  const debugSharedNote = debugDir ? manthanDebugSharedNote(process.env) : null;
  if (debugSharedNote) console.log(debugSharedNote);
  console.log(localRunLine(entry.id, "MLX"));
  await startAgent();
}

/** `manthan backend [auto|mlx|llamacpp] [--model <id>]`: show or save the backend choice. */
function cmdBackend(flags: ParsedCli): void {
  const path = backendConfigPath();
  if (flags.backendSet != null) {
    const choice = parseBackendChoice(flags.backendSet)!;
    // Saved under the catalog id serve looks up (a preset id or alias resolves to it; an unknown
    // name is refused instead of being saved and never used).
    const model = flags.model ? findLocalModel({ catalog: localCatalog(), id: flags.model }).entry.id : null;
    writeBackendConfig(choice, { model, path });
    console.log(`[manthan] Backend ${model ? `for ${model} ` : ""}saved: ${choice} (${path}).`);
    return;
  }
  const resolved = resolveBackendChoice({ env: process.env, config: readBackendConfig(path), modelId: flags.model ?? null });
  if (resolved.notice) console.log(`[manthan] ${resolved.notice}`);
  console.log(`[manthan] Backend: ${resolved.choice} (from ${resolved.source}).`);
  console.log(formatBackendTable(backendRows(localOfferedEntries(localCatalog()), resolved.choice), resolved.choice));
}

/** Local mode: the model on disk (pulled with consent when missing), the engine, the local API server. */
async function cmdRunLocal(flags: ParsedCli): Promise<void> {
  applyServeFlagsToEnv(flags);
  // A bind the server would refuse ends the run now, before anything is downloaded or loaded.
  let bind: { hostname: string; port: number };
  try {
    bind = resolveLocalServerOptions();
  } catch (err) {
    if (err instanceof LocalBindError) {
      console.error(`[manthan] ${err.message}`);
      process.exit(err.exitCode);
    }
    throw err;
  }
  // A port that is already taken ends the run now, not after the model has loaded.
  if (await portInUse(bind.hostname, bind.port)) {
    console.error(`[manthan] ${portInUseMessage(bind.hostname, bind.port)}`);
    process.exit(2);
  }
  // One serve per state folder: a second one would share the engine record and its shutdown
  // cleanup would stop the first one's model. Refused before anything is downloaded or loaded.
  const serveLock = acquireServeLock(bind.port);
  if (!serveLock.ok) {
    console.error(`[manthan] ${serveLockRefusal(serveLock.holder)}`);
    process.exit(2);
  }

  // Test seam (local mode under NODE_ENV=test only): a stand-in engine, so no model file is needed.
  if (testEngineUrl()) {
    applyLocalEnv(flags.model?.trim() || "local-test-model", {
      verbose: flags.verbose,
      debug: flags.debug,
      ctx: flags.ctx,
      maxOutput: flags.maxOutput,
    });
    await startAgent();
    return;
  }

  await runMacPreflight({ skipApi: true, quiet: !flags.verbose });
  installMacGpuBudget();
  let model = flags.model?.trim() || "";
  if (!model) {
    const loaded = await loadThisMacModelList({ apiHost: "", localOnly: true });
    if (loaded.list.choices.length === 0) {
      throw new ManthanUserError(manthanError("MEMORY_TOO_LOW"));
    }
    model = await promptModel(loaded);
  }
  const caps = detectMachineCapabilities({ force: true });
  const modelsDir = modelsCacheDir();
  const isPreset = (id: string) => id in MODEL_PRESETS && !isNvidiaVllmOnlyModel(id);
  // The memory check runs before anything is downloaded: a model this Mac cannot load is refused
  // before a multi-GB download, not after it. Same build choice as pullModel below.
  const wiredCapGb = localWiredCapReading();
  const planned = findLocalModel({ catalog: localCatalog(), id: model, quant: flags.quant, ramGb: caps.ramTotalGb, wiredCapGb });
  // The public build does not serve hidden entries or ones without a declared licence (pullModel
  // refuses them too); say so before the memory check.
  assertOfferedInBuild(planned.entry);
  // A typed --ctx outside the model's range is refused now, before the memory check (which caps it
  // at the native maximum) and before a multi-GB download, with the rule the start applies later.
  if (flags.ctx != null) assertTypedContextInRange(runIdForBuild(planned.build, modelsDir, isPreset), flags.ctx);
  // The memory policy (macOS): a model whose smallest usable configuration does not fit the memory
  // available now is refused here, before anything is downloaded, and again before it is loaded.
  const memoryPolicy = (entry: MacCatalogEntry, build: MacGgufBuild, facts: LocalMemoryFacts, stage: "before-download" | "before-load") =>
    process.platform === "darwin"
      ? enforceLocalMemoryPolicy({
          entry,
          build,
          facts,
          typedCtx: flags.ctx ?? null,
          allowTight: flags.allowTightMemory,
          stage,
          candidates: localOfferedEntries(localCatalog()),
        })
      : null;
  const readMemoryFacts = () => localServeMemoryFacts(process.env, detectMacHardware({ force: true }), caps.ramTotalGb);
  // The file cache beside each reading (none under the memory test seam): reading the model file
  // for the download or the sha256 re-verify must not make it fail its own check before the load.
  const readFileCache = () => (testMemoryReadings(process.env) ? null : readMacFileCacheGb());
  // The model file's own cached pages the reading left out (an engine mapped them earlier, so they
  // stay active): the load reuses them without allocating (shared/local-serve-memory.ts
  // localResidentModelCreditGb). None under the memory test seam or before the file is on disk.
  const readResidentCredit = (build: MacGgufBuild): number => {
    if (testMemoryReadings(process.env) || process.platform !== "darwin") return 0;
    const residentBytes = filesResidentBytes(buildFiles(build).map((f) => join(modelsDir, f)));
    return localResidentModelCreditGb({
      residentGb: residentBytes != null ? residentBytes / 1024 ** 3 : null,
      countedCacheGb: readMacCountedCacheGb(),
      weightsBytes: build.sizeBytes,
    });
  };
  // The backend (public build on a Mac; the account build's local serve is unchanged). llama.cpp
  // continues below exactly as before; MLX runs its own download, memory check and start.
  if (distributionForBuild() === "public" && process.platform === "darwin") {
    if ((await localServeBackend(flags, planned.entry, readMemoryFacts)) === "mlx") return;
  }
  // Right after a run, macOS reads low for a while (the model's file cache, apps it compressed): an
  // "occupied" refusal first reads again for a bounded time (never for physical memory, and never
  // past the hard limits: each reading goes through the same policy).
  let settleNoted = false;
  const settleMemory = async <R,>(entry: MacCatalogEntry, build: MacGgufBuild, read: () => R, factsOf: (r: R) => LocalMemoryFacts): Promise<R> => {
    let r = read();
    if (process.platform !== "darwin") return r;
    const occupied = (x: R): boolean => {
      const fit = localMemoryFitFor(entry, build, factsOf(x), flags.ctx ?? null);
      return !!fit && localRefusalIsOccupied(fit, flags.allowTightMemory);
    };
    const { maxMs, stepMs } = localMemorySettleMs(process.env);
    if (maxMs <= 0 || stepMs <= 0 || !occupied(r)) return r;
    if (!settleNoted) {
      console.log(`[manthan] Waiting for memory to settle (up to ${Math.round(maxMs / 1000)} s) before deciding whether ${entry.id} fits...`);
      settleNoted = true;
    }
    const deadline = Date.now() + maxMs;
    while (Date.now() < deadline) {
      await new Promise((done) => setTimeout(done, Math.max(1, Math.min(stepMs, deadline - Date.now()))));
      r = read();
      if (!occupied(r)) break;
    }
    return r;
  };
  // The previous start of this same build: its file cache may be credited back (shared/local-serve-memory.ts).
  const previousStart = readLastLocalStart();
  const startReading = await settleMemory(
    planned.entry,
    planned.build,
    () => {
      const facts = readMemoryFacts();
      const fileCacheGb = readFileCache();
      const restartAvailableGb = localRestartAvailableGb({
        previous: previousStart,
        file: planned.build.file,
        now: Date.now(),
        availableGb: facts.availableGb,
        fileCacheGb,
        weightsBytes: planned.build.sizeBytes,
      });
      const availableGb = localAvailableWithResidentGb({
        rawAvailableGb: facts.availableGb,
        creditedAvailableGb: restartAvailableGb,
        residentCreditGb: readResidentCredit(planned.build),
      });
      return { facts: { ...facts, availableGb }, rawAvailableGb: facts.availableGb, restartAvailableGb, fileCacheGb };
    },
    (r) => r.facts,
  );
  const downloadFacts = startReading.facts;
  // A credited start keeps the previous start's file-cache baseline for the before-load check too
  // (the restart credit only: the resident-page credit is measured again before the load).
  const downloadFileCacheGb = localStartFileCacheBaselineGb({
    previous: previousStart,
    rawAvailableGb: startReading.rawAvailableGb,
    creditedAvailableGb: startReading.restartAvailableGb,
    fileCacheGb: startReading.fileCacheGb,
  });
  memoryPolicy(planned.entry, planned.build, downloadFacts, "before-download");
  const plannedRunId = runIdForBuild(planned.build, modelsDir, isPreset);
  if (isPreset(plannedRunId)) assertModelFitsThisMac(plannedRunId);
  const pulled = await withDownloadInterrupt(model, () =>
    pullModel({
      id: model,
      quant: flags.quant,
      yes: flags.yes,
      modelsDir,
      ramGb: caps.ramTotalGb,
      wiredCapGb,
      confirm: confirmYesNo,
      download: downloadModelFile,
    }),
    flags.quant,
  );
  // The model is on disk and verified. From here on nothing is downloaded.
  process.env[OFFLINE_ENV] = "1";
  const runId = runIdForBuild(pulled.build, modelsDir, isPreset);
  let spawn: { ctx?: number; maxOutput?: number; thinking: boolean | null } = {
    ctx: flags.ctx,
    maxOutput: flags.maxOutput,
    thinking: null,
  };
  // On a Mac the memory plan below may lower the context: the start line waits for it.
  const planWillRun = process.platform === "darwin" && !!pulled.entry.memory;
  if (isPreset(runId)) {
    if (runId !== plannedRunId) assertModelFitsThisMac(runId);
    const engineWarning = macEngineWarning(runId);
    if (engineWarning) console.log(`[manthan] ${engineWarning}`);
    spawn = await promptSpawnParams(runId, {
      ctx: flags.ctx,
      maxOutput: flags.maxOutput,
      yes: flags.yes,
      // Clients and the console see the catalog id the user chose, never an internal preset id.
      label: getFleetModelRecipe(runId)?.label || pulled.entry.id,
      announce: !planWillRun,
    });
  }
  // The memory free now may have changed during the download: the policy again, before the load.
  const loadFacts: LocalMemoryFacts = await settleMemory(
    pulled.entry,
    pulled.build,
    (): LocalMemoryFacts => {
      const nowFacts = readMemoryFacts();
      return {
        ...nowFacts,
        availableGb: localAvailableWithResidentGb({
          rawAvailableGb: nowFacts.availableGb,
          creditedAvailableGb: localLoadAvailableGb({
            // The re-verify credit is bounded by the earlier reading without the resident-page credit.
            beforeAvailableGb: startReading.restartAvailableGb,
            afterAvailableGb: nowFacts.availableGb,
            beforeFileCacheGb: downloadFileCacheGb,
            afterFileCacheGb: readFileCache(),
            weightsBytes: pulled.build.sizeBytes,
          }),
          residentCreditGb: readResidentCredit(pulled.build),
        }),
      };
    },
    (f) => f,
  );
  const memory = memoryPolicy(pulled.entry, pulled.build, loadFacts, "before-load");
  // For the next start of this build: the reading before this one's load (a credited reading keeps
  // the earlier file-cache baseline, so a chain of restarts never credits more than the first).
  if (memory) {
    writeLastLocalStart({
      file: pulled.build.file,
      at: Date.now(),
      // Without the resident-page credit: the next start measures its own.
      availableGb: startReading.restartAvailableGb ?? null,
      fileCacheGb: downloadFileCacheGb,
    });
  }
  if (memory?.decision === "start_tight") {
    console.log(localMemoryTightWarning({ displayName: pulled.entry.displayName, quant: pulled.build.quant, fit: memory.fit }));
  }
  // One memory budget for context, slots, checkpoints and prompt cache (local mode only).
  const memoryPlan =
    process.platform === "darwin" && pulled.entry.memory && spawn.ctx != null
      ? planLocalServeMemory({
          ...loadFacts,
          weightsBytes: pulled.build.sizeBytes,
          arch: pulled.entry.memory,
          preferredKvType: pulled.entry.memory.metalKvType ?? null,
          nativeCtx: pulled.entry.nativeContext,
          ctx: spawn.ctx,
          ctxTyped: flags.ctx != null,
          minCtx: localMinUsableCtx(pulled.entry),
          tight: memory?.decision === "start_tight",
        })
      : null;
  if (memoryPlan) {
    console.log(localMemoryPlanLine(memoryPlan));
    if (memoryPlan.ctx !== spawn.ctx) {
      spawn = { ...spawn, ctx: memoryPlan.ctx, maxOutput: Math.min(spawn.maxOutput ?? Infinity, maxOutputForContext(runId, memoryPlan.ctx)) };
    }
  }
  // The context and reply budget the engine really starts with (a release-candidate build printed "context 65536 ·
  // replies up to 8,192" and then lowered the context to 16,384 with replies up to 4,096).
  if (planWillRun && isPreset(runId) && spawn.ctx != null && spawn.maxOutput != null) {
    console.log(spawnStartLine({ ctx: spawn.ctx, maxOutput: spawn.maxOutput, thinking: spawn.thinking, yes: !!(flags.yes || process.env.MANTHAN_ASSUME_YES) }));
  }
  applyLocalEnv(runId, {
    verbose: flags.verbose,
    debug: flags.debug,
    ctx: spawn.ctx,
    maxOutput: spawn.maxOutput,
    thinking: spawn.thinking,
    memoryPlan,
    publicModelId: pulled.entry.id,
  });
  applyLocalSlotCacheEnv(pulled.build, modelsDir);
  const debugDir = pinManthanDebugDir(process.env, process.cwd());
  if (debugDir) console.log(`[manthan] debug folder ${debugDir}`);
  const debugSharedNote = debugDir ? manthanDebugSharedNote(process.env) : null;
  if (debugSharedNote) console.log(debugSharedNote);
  console.log(localRunLine(pulled.entry.id, pulled.build.quant));
  await startAgent();
}

/**
 * RAM, the measured Metal limit and the memory free now, as the local memory policy reads them.
 * Under `NODE_ENV=test` only, `MANTHAN_TEST_MEMORY` replaces the reading (testMemoryReading).
 */
export function localMemoryReading(env: NodeJS.ProcessEnv, hw: ReturnType<typeof detectMacHardware>, ramTotalGb: number): MemoryReading {
  const fake = testMemoryReading(env);
  if (fake) return fake;
  return {
    ramGb: hw?.memBytes ? hw.memBytes / 1024 ** 3 : ramTotalGb,
    wiredCapGb: hw?.gpuBudgetMib != null && hw.gpuBudgetMib > 0 ? hw.gpuBudgetMib / 1024 : null,
    availableGb: hw?.availableGb ?? null,
  };
}

/** `--ctx` against the model's native range (honorRequestedContext), as a refusal with exit code 2. */
export function assertTypedContextInRange(runId: string, ctx: number): void {
  const native = getModelNativeLimits(runId).nativeContext;
  try {
    honorRequestedContext({ requested: ctx, recommended: native, nativeContext: native });
  } catch (err) {
    const why = err instanceof Error ? err.message : String(err);
    throw new LocalModelError(`--ctx ${ctx} cannot be used: ${why}. Nothing was downloaded or loaded.`, 2);
  }
}

/** The measured Metal limit (GiB) the memory policy uses; the default build is judged with it too. */
function localWiredCapReading(): number | null {
  // The test seam's limit is the same in every reading; peek it without consuming a free-memory reading.
  const fake = testMemoryReadings(process.env);
  if (fake) return fake[0]!.wiredCapGb;
  if (process.platform !== "darwin") return null;
  const hw = detectMacHardware({ force: true });
  return hw?.gpuBudgetMib != null && hw.gpuBudgetMib > 0 ? hw.gpuBudgetMib / 1024 : null;
}

export type LocalMemoryFacts = Pick<LocalServeMemoryInput, "ramGb" | "wiredCapGb" | "availableGb" | "slots" | "cacheRamMib" | "kvType">;

/** The memory policy for one build: does its smallest usable configuration fit (null without memory facts)? */
export function localMemoryFitFor(
  entry: LocalMemoryCandidate,
  build: { sizeBytes: number },
  facts: LocalMemoryFacts,
  typedCtx?: number | null,
): LocalMemoryFit | null {
  if (!entry.memory) return null;
  return localMemoryFit({
    ...facts,
    weightsBytes: build.sizeBytes,
    arch: entry.memory,
    nativeCtx: entry.nativeContext,
    minCtx: localMinUsableCtx(entry),
    ctx: typedCtx ?? null,
    ctxTyped: typedCtx != null,
  });
}

/** The entries this build offers to download and serve (the alternatives a refusal may suggest). */
export function localOfferedEntries(catalog: readonly MacCatalogEntry[]): MacCatalogEntry[] {
  return visibleMacEntries({ catalog, enabledIds: null, isHidden: modelCuration().isCustomerHiddenModel }).filter((e) => !notOfferedReason(e));
}

/**
 * The local memory policy of `serve` (local mode, macOS), before the download and again before the
 * load: when even the smallest usable configuration does not fit, refuse (exit 2) and say whether
 * physical memory or memory occupied by other applications is the limit, with the smaller choice
 * that fits. `allowTight` (`--allow-tight-memory`) starts it with smaller margins when the hard
 * floor allows. null when the entry has no memory facts.
 */
export function enforceLocalMemoryPolicy(opts: {
  entry: MacCatalogEntry;
  build: MacGgufBuild;
  facts: LocalMemoryFacts;
  typedCtx?: number | null;
  allowTight: boolean;
  stage: "before-download" | "before-load";
  candidates: readonly MacCatalogEntry[];
}): { fit: LocalMemoryFit; decision: "start" | "start_tight" } | null {
  const fit = localMemoryFitFor(opts.entry, opts.build, opts.facts, opts.typedCtx);
  if (!fit) return null;
  const decision = localMemoryDecision(fit, opts.allowTight);
  if (decision !== "refuse") return { fit, decision };
  // Alternatives are judged at their own smallest usable context, as `serve <id>` would start them.
  const fitFor = (c: LocalMemoryCandidate, b: { sizeBytes: number }) => localMemoryFitFor(c, b, opts.facts)!;
  const alternative = localMemoryAlternative({ entry: opts.entry, build: opts.build, refusal: fit.verdict, candidates: opts.candidates, fitFor });
  const smallerCtxFits = fit.minimum.ctxTyped && localMemoryFitFor(opts.entry, opts.build, opts.facts)?.verdict === "fits_now";
  throw new LocalModelError(
    localMemoryRefusal({ displayName: opts.entry.displayName, quant: opts.build.quant, fit, alternative, smallerCtxFits, stage: opts.stage, allowTight: opts.allowTight }),
    2,
  );
}

/**
 * `models` / `doctor` (local mode): the memory policy for the build the row shows: the build already
 * downloaded (the row's size and "Downloaded" are of it), else the build a plain `serve <id>`
 * starts. A release-candidate build showed the downloaded UD-IQ3_XXS size beside the Q4_K_M verdict ("free about 12 GB").
 */
export function localMemoryStatusFor(
  entry: MacCatalogEntry,
  facts: LocalMemoryFacts,
  ramTotalGb: number,
  rec?: Pick<MacRecommendation, "downloaded" | "build"> | null,
): MacModelMemoryStatus | null {
  let serveBuild: MacGgufBuild;
  try {
    serveBuild = findLocalModel({ catalog: MAC_CATALOG, id: entry.id, ramGb: ramTotalGb, wiredCapGb: facts.wiredCapGb ?? null }).build;
  } catch {
    return null;
  }
  const downloaded = rec?.downloaded && rec.build ? entry.builds.find((b) => b.quant === rec.build!.quant) ?? null : null;
  const build = downloaded ?? serveBuild;
  const fit = localMemoryFitFor(entry, build, facts);
  if (!fit) return null;
  // The `--quant` a refusal would suggest (same model only).
  const smaller =
    fit.verdict === "fits_now"
      ? null
      : localMemoryAlternative({ entry, build, refusal: fit.verdict, candidates: [], fitFor: (c, b) => localMemoryFitFor(c, b, facts)! });
  return {
    smallerBuild: smaller ? { quant: smaller.quant, verdict: smaller.verdict } : null,
    verdict: fit.verdict,
    quant: build.quant,
    sizeBytes: build.sizeBytes,
    ...(build.quant !== serveBuild.quant ? { notDefault: true } : {}),
    needGb: fit.minimum.requiredGb,
    freeForModelGb: fit.freeBudgetGb,
    macBudgetGb: fit.macBudgetGb,
    toFreeGb: fit.toFreeGb,
  };
}

/**
 * The live and fixed inputs of the local serve memory plan: RAM, the measured Metal limit, the
 * memory free now, and what the user pinned (LLAMA_PARALLEL, LLAMA_CACHE_RAM, LLAMA_CACHE_TYPE_K).
 */
export function localServeMemoryFacts(
  env: NodeJS.ProcessEnv,
  hw: ReturnType<typeof detectMacHardware>,
  ramTotalGb: number,
): LocalMemoryFacts {
  const slotsRaw = Number((env.LLAMA_PARALLEL || "").trim());
  const cacheRaw = (env.LLAMA_CACHE_RAM ?? "").trim().toLowerCase();
  const cacheRamMib =
    cacheRaw === ""
      ? null
      : ["0", "off", "false", "no"].includes(cacheRaw)
        ? 0
        : Number.isFinite(Number(cacheRaw)) && Number(cacheRaw) > 0
          ? Math.floor(Number(cacheRaw))
          : null;
  return {
    ...localMemoryReading(env, hw, ramTotalGb),
    slots: Number.isInteger(slotsRaw) && slotsRaw >= 1 ? slotsRaw : null,
    cacheRamMib,
    kvType: (env.LLAMA_CACHE_TYPE_K || "").trim() || "q8_0",
  };
}

/**
 * Local serve: the build's saved slot state lives in `<state dir>/slot-cache/<build>`, under one
 * root the agent keeps within its cap (apps/agent/src/slot-cache-prune.ts: min(4 GiB, 10% of the
 * free disk), least recently used first). Folders of builds no longer installed are removed here.
 * A slot-save path the user set is kept as is (and bounded the same way).
 */
export function applyLocalSlotCacheEnv(build: Pick<MacGgufBuild, "file">, modelsDir: string, env: NodeJS.ProcessEnv = process.env): void {
  const userPath = (env.LLAMA_SLOT_SAVE_PATH || env.INFER_POOL_SLOT_CACHE_DIR || "").trim();
  if (userPath) {
    env[LOCAL_SLOT_CACHE_ROOT_ENV] = userPath;
    return;
  }
  const root = localSlotCacheDir(env);
  env.LLAMA_SLOT_SAVE_PATH = join(root, slotCacheKeyForBuild(build));
  env[LOCAL_SLOT_CACHE_ROOT_ENV] = root;
  const builds = localCatalog(env).flatMap((e) => e.builds);
  const known = new Set(builds.map(slotCacheKeyForBuild));
  const installed = new Set(builds.filter((b) => buildPresent(b, modelsDir)).map(slotCacheKeyForBuild));
  installed.add(slotCacheKeyForBuild(build));
  removeStaleLocalSlotCaches(root, known, installed);
}

/** The engine settings of a local serve memory plan (read by the agent). */
export function localServePlanEnv(plan: LocalServeMemoryPlan): Record<string, string> {
  const env: Record<string, string> = {
    MANTHAN_LOCAL_MEMORY_PLAN: "1",
    LLAMA_PARALLEL: String(plan.slots),
    LLAMA_CACHE_RAM: String(plan.cacheRamMib),
  };
  if (plan.ctxCheckpoints != null) env.MANTHAN_LOCAL_CTX_CHECKPOINTS = String(plan.ctxCheckpoints);
  // The KV type the plan budgeted when it is not the q8_0 default (Gemma 4: f16). A pinned
  // LLAMA_CACHE_TYPE_K still wins in the agent.
  if (plan.kvType !== "q8_0") env.MANTHAN_LOCAL_KV_TYPE = plan.kvType;
  return env;
}

/** The line `serve` prints before the engine starts. Public build: plain words, no key=value. */
export function localRunLine(id: string, quant: string, distribution: Distribution = distributionForBuild()): string {
  return distribution === "public"
    ? `[manthan] Model ${id} (${quant}), running on this Mac only.`
    : `[manthan] model=${id}  build=${quant}  mode=local`;
}

async function cmdRunConnected(flags: ParsedCli): Promise<void> {
  // The mode decision already required a usable configuration file.
  const cfg = loadConfig();
  if (!cfg || !cfg.apiKey.trim()) {
    throw new ManthanUserError(manthanError("CONFIG_MISSING"));
  }

  await runMacPreflight({
    apiHost: cfg.apiHost,
    quiet: !flags.verbose,
  });

  installMacGpuBudget();
  let model =
    flags.model?.trim() ||
    process.env.MODEL?.trim() ||
    process.env.MODEL_ID?.trim() ||
    "";
  if (!model) {
    const loaded = await loadThisMacModelList({
      apiHost: normalizeApiHost(cfg.apiHost || DEFAULT_API_HOST),
      apiKey: cfg.apiKey,
      enterpriseId: cfg.enterpriseId,
    });
    if (loaded.list.choices.length === 0 && !(cfg.lastModel && cfg.lastModel in MODEL_PRESETS)) {
      throw new ManthanUserError(manthanError("MEMORY_TOO_LOW"));
    }
    model = await promptModel(loaded, cfg.lastModel);
  }
  if (isVideoModel(model)) {
    // Wan video runs on MLX only. MLX is hidden (not a supported runtime)
    // unless the undocumented MANTHAN_EXPERIMENTAL_MLX=1 is set.
    if (!macMlxEnabled()) {
      throw new ManthanUserError(
        manthanError("MODEL_UNSUPPORTED", {
          title: "Video generation is not available in this build.",
          action: "Run `manthan models` for models that run on this Mac.",
        }),
      );
    }
    if (flags.research || flags.researchLlama) {
      throw new Error("--research is llama.cpp only");
    }
    if (flags.runtime === "llamacpp") {
      throw new ManthanUserError(
        manthanError("MODEL_UNSUPPORTED", {
          title: "Wan runs on MLX.",
          action: "Use --runtime mlx.",
        }),
      );
    }
    const caps = detectMachineCapabilities({ force: true });
    if (caps.platform !== "darwin" || caps.arch !== "arm64") {
      throw new ManthanUserError(
        manthanError("MODEL_UNSUPPORTED", {
          title: "Wan requires Apple Silicon.",
          action: "Run this model on the 36GB Mac.",
        }),
      );
    }
    if (caps.ramTotalGb < VIDEO_MIN_RAM_GB) {
      throw new ManthanUserError(
        manthanError("MEMORY_TOO_LOW", {
          title: `Wan needs ${VIDEO_MIN_RAM_GB}GB unified memory.`,
          detail: `ram=${caps.ramTotalGb}GB`,
        }),
      );
    }
    cfg.lastModel = model;
    saveConfig(cfg);
    applyConfigToEnv(cfg, model, flags.sidecar, {
      verbose: flags.verbose,
      debug: flags.debug,
      runtime: "mlx",
      noShare: flags.noShare,
    });
    process.env.MANTHAN_VIDEO = "1";
    console.log(`[manthan] model=${model}  runtime=mlx  video=1  sharing=${flags.noShare ? "private" : "workspace"}`);
    await startAgent();
    return;
  }
  assertModelFitsThisMac(model);
  const engineWarning = macEngineWarning(model);
  if (engineWarning) console.log(`[manthan] ${engineWarning}`);

  let picked = resolveRunRuntime({
    model,
    flag: flags.runtime,
    yes: flags.yes,
    appleSilicon: process.platform === "darwin" && process.arch === "arm64",
  });
  if (picked.notice) console.log(`[manthan] ${picked.notice}`);
  if (picked.ask) {
    picked = { runtime: await promptRuntime(), ask: false };
  }

  const spawn = await promptSpawnParams(model, {
    ctx: flags.ctx,
    maxOutput: flags.maxOutput,
    lastCtx: cfg.lastCtx,
    lastMaxOutput: cfg.lastMaxOutput,
    yes: flags.yes,
  });

  cfg.lastModel = model;
  cfg.lastCtx = spawn.ctx;
  cfg.lastMaxOutput = spawn.maxOutput;
  saveConfig(cfg);

  applyConfigToEnv(cfg, model, flags.sidecar, {
    verbose: flags.verbose,
    debug: flags.debug,
    ctx: spawn.ctx,
    maxOutput: spawn.maxOutput,
    thinking: spawn.thinking,
    runtime: picked.runtime,
    noShare: flags.noShare,
  });
  const researchLlama = applyResearchMode(flags, picked.runtime);
  const debugDir = pinManthanDebugDir(process.env, process.cwd());
  if (debugDir) console.log(`[manthan] debug folder ${debugDir}`);
  const debugSharedNote = debugDir ? manthanDebugSharedNote(process.env) : null;
  if (debugSharedNote) console.log(debugSharedNote);
  console.log(
    `[manthan] model=${model}  runtime=${picked.runtime}  ctx=${spawn.ctx.toLocaleString()}  max_output=${spawn.maxOutput.toLocaleString()}  sharing=${flags.noShare ? "private" : "workspace"}` +
      (flags.research ? `  research=1` : "") +
      (researchLlama ? `  research-llama=${researchLlama}` : ""),
  );
  try {
    console.log(remoteUseLines({ apiOrigin: trustedApiOrigin(cfg.apiHost || DEFAULT_API_HOST), model, shared: !flags.noShare }));
  } catch {
    // An untrusted host is refused when the agent connects; the hint is only skipped here.
  }
  if (flags.verbose) {
    console.log(`[manthan] apiHost=${cfg.apiHost}`);
    console.log(`[manthan] enterpriseId=${cfg.enterpriseId}`);
    console.log("[manthan] auth=member API key (stored; not shown)");
    console.log(
      `[manthan] sidecar=${/^(1|true|yes|on)$/i.test(process.env.SIDECAR_ENABLED || "0") ? "on" : "off"}`,
    );
    console.log(
      `[manthan] preparing Manthan runtime / model if needed, then connecting…`,
    );
  }
  await startAgent();
}

/* ------------------------------------------------------------------ Manthan Cloud connection */

/** Save the mode choice, keeping any saved connection. */
function saveModeChoice(mode: "local" | "connected"): void {
  const rec = readConfigRecord(CONFIG_PATH) ?? {};
  writeConfigRecord(CONFIG_PATH, { ...rec, mode });
}

function accountExit(err: unknown): never {
  if (err instanceof AccountError) {
    console.error(`[manthan] ${err.message}`);
    process.exit(err.exitCode);
  }
  throw err;
}

/**
 * Connect this Mac to a Manthan workspace. The key comes from (first that applies): a single-use
 * install code (`--code` or MANTHAN_INSTALL_CODE), `--key-stdin`, MANTHAN_API_KEY (unattended
 * installs), the key already saved (reconnect), or a hidden prompt. It is checked with the API
 * before anything is saved, then stored in the Keychain (or the 0600 file where there is none).
 */
async function connectAccount(flags: ParsedCli, opts: { quietIntro?: boolean }): Promise<void> {
  const env = process.env;
  const prior = readConfigRecord(CONFIG_PATH);
  const rawHost = flags.apiHost || env.MANTHAN_API_HOST || env.API_HOST || String(prior?.apiHost || "") || DEFAULT_API_HOST;
  try {
    // HTTPS and a canonical host name, checked on the address as given (before the normalizer
    // drops a scheme), so no credential is ever sent to an http:// or odd address.
    canonicalApiHost(rawHost);
  } catch (err) {
    accountExit(err);
  }
  let apiHost = normalizeApiHost(rawHost);
  let enterpriseId = (flags.enterpriseId || env.MANTHAN_ENTERPRISE_ID || String(prior?.enterpriseId || "")).trim();
  let apiKey = "";
  let redeemed = false;
  try {
    const code = flags.installCode?.trim() || env.MANTHAN_INSTALL_CODE?.trim();
    if (code) {
      const r = await redeemInstallCode({ apiHost, code, statePath: CONFIG_PATH });
      apiKey = r.apiKey;
      redeemed = true;
      enterpriseId = r.enterpriseId;
      apiHost = normalizeApiHost(r.apiHost);
    } else if (flags.keyStdin) {
      apiKey = await readStdinSecret();
    } else if (env.MANTHAN_API_KEY?.trim()) {
      apiKey = env.MANTHAN_API_KEY.trim();
    } else if (apiKeyOf(CONFIG_PATH, prior)) {
      apiKey = apiKeyOf(CONFIG_PATH, prior)!;
    } else if (interactiveTerminal(env, flags.yes)) {
      if (!opts.quietIntro) console.log("Connect this Mac to your Manthan workspace. Create an install code or key in the console.");
      if (!enterpriseId) {
        const rl = createInterface({ input, output });
        try {
          enterpriseId = (await promptLine(rl, productText().configure.orgLabel, {})).trim();
        } finally {
          rl.close();
        }
      }
      const entered = (await readHidden("Install code or API key (hidden): ")).trim();
      if (/^[A-Za-z0-9]{4}(-[A-Za-z0-9]{4}){1,7}$/.test(entered)) {
        const r = await redeemInstallCode({ apiHost, code: entered, statePath: CONFIG_PATH });
        apiKey = r.apiKey;
        redeemed = true;
        enterpriseId = r.enterpriseId;
        apiHost = normalizeApiHost(r.apiHost);
      } else {
        apiKey = entered;
      }
    }
    if (!apiKey) throw new AccountError("No install code or key was given. Use `manthan connect --code <code>` or `--key-stdin`.", 2);
    if (!enterpriseId) throw new AccountError("The workspace id is missing. Pass --enterprise-id or set MANTHAN_ENTERPRISE_ID.", 2);
    await verifyConnection({ apiHost, enterpriseId, apiKey });
  } catch (err) {
    accountExit(err);
  }
  const base: ConfigRecord = { ...(prior ?? {}), enterpriseId, apiHost, mode: "connected" };
  delete (base as { apiKey?: string }).apiKey;
  const rec = withStoredKey(CONFIG_PATH, base, apiKey);
  writeConfigRecord(CONFIG_PATH, rec);
  // Only now, with the credential and the settings saved, is the install-code retry record dropped.
  if (redeemed) clearInstallCodePending(CONFIG_PATH);
  console.log(`[manthan] Connected to Manthan Cloud (workspace ${enterpriseId}). Key stored in ${rec.apiKeyStorage === "keychain" ? "the macOS Keychain" : `${CONFIG_PATH} (0600)`}.`);
}

/**
 * `manthan launch [claude|opencode]`: the saved key (or the connect flow when none is saved), then
 * scripts/manthan-launch.ts. Exits with the client's exit code.
 */
async function cmdLaunch(flags: ParsedCli): Promise<void> {
  const fail = (err: unknown): never => {
    if (err instanceof LaunchError || err instanceof AccountError) {
      console.error(`[manthan] ${err.message}`);
      process.exit(err.exitCode);
    }
    throw err;
  };
  let args: LaunchArgs;
  try {
    args = parseLaunchArgs(flags.launchArgv ?? []);
  } catch (err) {
    return fail(err);
  }
  const interactive = interactiveTerminal(process.env, false);
  let cfg = configState() === "valid" ? loadConfig() : null;
  if (!cfg) {
    if (!interactive) {
      return fail(new LaunchError("No Manthan connection is saved on this computer. Run `manthan connect --code <install code>` first, then `manthan launch` again."));
    }
    // Connecting for the launcher must not change how `manthan run` behaves: a saved local choice stays.
    const priorMode = savedModeOf(CONFIG_PATH);
    await connectAccount({ ...flags, yes: false }, {});
    if (priorMode === "local") saveModeChoice("local");
    cfg = loadConfig();
    if (!cfg) return fail(new LaunchError("The connection was not saved. Run `manthan connect` and try again."));
  }
  let apiBase: string;
  try {
    apiBase = trustedApiOrigin(cfg.apiHost);
  } catch (err) {
    return fail(err);
  }
  const io: LaunchIO = {
    interactive,
    log: (line) => console.log(line),
    confirm: (q) => confirmYesNo(`${q} [y/N]`),
    choose: async (title, lines, defaultIndex) => {
      console.log(title);
      for (const l of lines) console.log(l);
      const rl = createInterface({ input, output });
      try {
        for (;;) {
          const hint = defaultIndex >= 0 ? ` [${defaultIndex + 1}]` : "";
          const a = (await rl.question(`Number${hint} (q to cancel): `)).trim();
          if (/^q(uit)?$/i.test(a)) return null;
          if (!a && defaultIndex >= 0) return defaultIndex;
          const n = Number(a);
          if (Number.isInteger(n) && n >= 1 && n <= lines.length) return n - 1;
          console.log(`Type a number from 1 to ${lines.length}.`);
        }
      } finally {
        rl.close();
      }
    },
  };
  try {
    const code = await launch(args, {
      apiBase,
      apiKey: cfg.apiKey,
      enterpriseId: cfg.enterpriseId || undefined,
      remote: (client) => remoteLaunchInfo(manthanStateDir(), client),
    }, io);
    process.exit(code);
  } catch (err) {
    fail(err);
  }
}

/**
 * `manthan remote ...` (scripts/manthan-remote.ts). Sessions use the key `manthan connect` saved and its
 * model list, with the launcher's rules: a pay-as-you-go model only with --model and --yes.
 */
async function cmdRemoteCli(flags: ParsedCli): Promise<void> {
  const fail = (err: unknown): never => {
    if (err instanceof RemoteError || err instanceof LaunchError || err instanceof AccountError) {
      console.error(`[manthan] ${err.message}`);
      process.exit(err.exitCode);
    }
    throw err;
  };
  try {
    const args = parseRemoteArgs(flags.remoteArgv ?? []);
    const code = await cmdRemote(args, {
      stateDir: manthanStateDir(),
      loadBackend: async ({ model: wanted, yes }) => {
        const cfg = configState() === "valid" ? loadConfig() : null;
        if (!cfg) throw new RemoteError("No Manthan connection is saved on this computer. Run `manthan connect --code <install code>` first, then `manthan remote` again.");
        const apiBase = trustedApiOrigin(cfg.apiHost);
        const enterpriseId = cfg.enterpriseId || undefined;
        const models = await fetchLaunchModels({ apiBase, apiKey: cfg.apiKey, enterpriseId });
        const model = wanted ? findModel(models, wanted) : defaultModel(models);
        if (!model) throw new RemoteError("Every model your key can use is pay-as-you-go (charged per use). Choose one with --model <id> --yes.");
        if (model.access === "payg" && !yes) throw new RemoteError(`${model.id} is pay-as-you-go (charged per use). Add --yes to use it for remote sessions.`);
        return { apiBase, apiKey: cfg.apiKey, enterpriseId, model, models };
      },
      // Phone access (M2): the relay is the saved connection's own API host; the Mac is identified by the
      // same machine id and installation identity `manthan run` presents on /agent/connect.
      relayFor: () => {
        const cfg = configState() === "valid" ? loadConfig() : null;
        if (!cfg) return null;
        const install = loadOrCreateInstallIdentity(installIdentityStateDir(process.env));
        return {
          origin: remoteRelayOrigin(trustedApiOrigin(cfg.apiHost)),
          machineId: process.env.MACHINE_ID?.trim() || machineLabel().machineId,
          install: { installId: install.installId, secret: install.secret },
        };
      },
      pairLinkInfo: () => {
        const cfg = configState() === "valid" ? loadConfig() : null;
        return cfg ? { apiOrigin: trustedApiOrigin(cfg.apiHost), enterpriseId: cfg.enterpriseId || undefined } : null;
      },
    });
    process.exit(code);
  } catch (err) {
    fail(err);
  }
}

async function cmdDisconnect(): Promise<void> {
  const prior = readConfigRecord(CONFIG_PATH);
  if (!prior || !apiKeyOf(CONFIG_PATH, prior) && prior.apiKeyStorage !== "keychain") {
    console.log("[manthan] This Mac is not connected. Nothing to do.");
    return;
  }
  removeStoredKey(CONFIG_PATH);
  saveModeChoice("local");
  console.log(DISCONNECTED_MESSAGE);
}

async function cmdMode(flags: ParsedCli): Promise<void> {
  const want = flags.modeSet!;
  if (want === "connected" && configState() !== "valid") {
    console.error("[manthan] No Manthan Cloud connection is saved on this Mac. Run `manthan connect` first.");
    process.exit(2);
  }
  saveModeChoice(want);
  console.log(want === "local" ? "[manthan] Mode: local. The model runs on this Mac; the saved connection is kept." : "[manthan] Mode: connected to Manthan Cloud.");
}

async function cmdSetup(flags: ParsedCli): Promise<void> {
  if (!interactiveTerminal(process.env, flags.yes)) {
    console.error("[manthan] `manthan setup` asks a question; in scripts use `manthan mode local` or `manthan connect --code <code>`.");
    process.exit(2);
  }
  const choice = await runSelector();
  if (choice === null) return;
  if (choice === "local") {
    saveModeChoice("local");
    console.log("[manthan] Local mode saved.");
    return;
  }
  await connectAccount(flags, {});
  console.log(connectedNextSteps());
}

async function cmdStatus(flags: ParsedCli): Promise<void> {
  const rec = readConfigRecord(CONFIG_PATH);
  const state = configState();
  const saved = savedModeOf(CONFIG_PATH);
  const mode = state === "valid" && saved !== "local" ? "connected" : "local";
  const keyStorage = !rec?.apiHost ? "none" : rec.apiKeyStorage === "keychain" ? (apiKeyOf(CONFIG_PATH, rec) ? "keychain" : "missing") : apiKeyOf(CONFIG_PATH, rec) ? "file" : "none";
  let reachable: "ok" | "refused" | "unreachable" | undefined;
  if (flags.check && state === "valid" && rec?.apiHost) {
    try {
      await verifyConnection({ apiHost: String(rec.apiHost), enterpriseId: String(rec.enterpriseId || ""), apiKey: apiKeyOf(CONFIG_PATH, rec)! });
      reachable = "ok";
    } catch (err) {
      reachable = err instanceof AccountError && err.exitCode === 77 ? "refused" : "unreachable";
    }
  }
  const selfPath = resolveSelfBinaryPath();
  const versionLine = formatVersionLine(selfPath && existsSync(selfPath) ? sha256File(selfPath).slice(0, 12) : "dev");
  console.log(formatStatus({
    mode,
    savedMode: saved,
    apiHost: rec?.apiHost ? String(rec.apiHost) : undefined,
    enterpriseId: rec?.enterpriseId ? String(rec.enterpriseId) : undefined,
    keyStorage,
    reachable,
    version: versionLine.replace(/^manthan /, ""),
    updateChannel: "signed releases (minisign)",
    configPath: CONFIG_PATH,
  }));
  console.log("");
  await cmdPs();
}

async function cmdConnect(flags: ParsedCli): Promise<void> {
  if (flags.connectTarget !== "claude") {
    await connectAccount(flags, {});
    console.log(connectedNextSteps());
    return;
  }
  // Connected-only command: its code (the MCP client for the connected service) loads on demand.
  const { connectClaude } = await loadConnectedCli();
  await connectClaude({
    flags,
    configPath: CONFIG_PATH,
    selfBinaryPath: resolveSelfBinaryPath(),
    scriptPath: join(import.meta.dir, "manthan-node.ts"),
    hasConfig: () => Boolean(loadConfig()),
    configure: async () => {
      await runConfigureInteractive(flags);
    },
  });
}

/**
 * `manthan --version`. The commercial line is unchanged ("manthan 0.1.1 (<sha>)"). A public build
 * prints its own version, the build stamp (time, and the commit when the build had one) and its
 * channel.
 */
export function formatVersionLine(
  sha: string,
  opts: { distribution?: Distribution; version?: string | null; stamp?: string | null } = {},
): string {
  const distribution = opts.distribution ?? distributionForBuild();
  if (distribution !== "public") return `manthan 0.1.1 (${sha})`;
  const version = (opts.version !== undefined ? opts.version : DEFINED_VERSION) ?? "0.0.0-dev";
  const st = parseBuildStamp(opts.stamp !== undefined ? opts.stamp : CURRENT_BUILD_STAMP);
  // A build from an exported tree has no git commit ("unknown" in the stamp): print the time only.
  const commit = st && st.commit !== "unknown" ? ` ${st.commit}` : "";
  const built = st ? ` built ${new Date(st.epoch * 1000).toISOString().replace(/\.000Z$/, "Z")}${commit}` : " unstamped";
  return `manthan ${version} (${sha})${built} channel=public`;
}

async function main(): Promise<void> {
  if (userCliArgv()[0] === "remote" && userCliArgv()[1] === "permission-mcp") {
    // Claude Code's permission tool for a Manthan Remote session (stdio MCP; never the agent or a server).
    const { runPermissionMcpServer } = await import("./remote/perm-mcp");
    await runPermissionMcpServer();
    process.exit(0);
  }
  if (userCliArgv()[0] === "workers-mcp") {
    (await loadConnectedCli()).startWorkerMcpStdio();
    return;
  }
  if (isEnvDrivenChild()) {
    process.env.MANTHAN_STANDALONE = "1";
    await startAgent();
    return;
  }

  let flags: ParsedCli;
  try {
    flags = parseCli(userCliArgv());
  } catch (err) {
    // The error and one pointer to the help, not the whole help: the error must stay visible.
    console.error(`[manthan] ${err instanceof Error ? err.message : String(err)}`);
    console.error("Run `manthan help` for commands and flags.");
    process.exit(2);
  }

  // A bare `manthan` in a terminal on a Mac with no choice saved yet starts the first-run flow (the
  // selector, then the chosen mode). Everywhere else, and once a choice exists, it prints help.
  if (userCliArgv().length === 0 && configState() === "absent" && interactiveTerminal(process.env, false)) {
    flags = { ...flags, command: "run" };
  }

  switch (flags.command) {
    case "help":
      printHelp();
      return;
    case "version": {
      const selfPath = resolveSelfBinaryPath();
      const sha =
        selfPath && existsSync(selfPath)
          ? sha256File(selfPath).slice(0, 12)
          : "dev";
      // Build stamp for release / `./manthan update` sha checks.
      console.log(formatVersionLine(sha));
      return;
    }
    case "models":
      await cmdModels(flags);
      return;
    case "update":
      await cmdUpdate(flags);
      return;
    case "migrate":
      await cmdMigrate({ yes: flags.yes, undo: flags.undo });
      return;
    case "install":
      cmdInstall();
      return;
    case "doctor":
      await cmdDoctor(flags);
      return;
    case "backend":
      cmdBackend(flags);
      return;
    case "licenses":
      cmdLicenses();
      return;
    case "launch":
      await cmdLaunch(flags);
      return;
    case "remote":
      await cmdRemoteCli(flags);
      return;
    case "configure":
      await runConfigureInteractive(flags);
      return;
    case "run":
      await cmdRun(flags);
      return;
    case "pull":
      await cmdPull(flags);
      return;
    case "rm":
      await cmdRm(flags);
      return;
    case "ps":
      await cmdPs();
      return;
    case "connect":
      await cmdConnect(flags);
      return;
    case "setup":
      await cmdSetup(flags);
      return;
    case "disconnect":
      await cmdDisconnect();
      return;
    case "mode":
      await cmdMode(flags);
      return;
    case "status":
      await cmdStatus(flags);
      return;
    case "workers-mcp":
      (await loadConnectedCli()).startWorkerMcpStdio();
      return;
  }
}

if (import.meta.main) {
  main().catch((err) => {
    const verbose =
      /^(1|true|yes|on)$/i.test((process.env.MANTHAN_VERBOSE || "").trim()) ||
      userCliArgv().includes("--verbose") ||
      userCliArgv().includes("-v");
    if (err instanceof LocalModelError) {
      console.error(`[manthan] ${err.message}`);
      process.exit(err.exitCode);
    }
    const mapped = mapUnknownToManthanError(err, { verbose: true });
    console.error(formatManthanError(mapped, verbose));
    if (verbose && err instanceof Error && err.stack) {
      console.error(err.stack);
    }
    process.exit(1);
  });
}