/**
 * Content-addressed shared-prefix KV for llama.cpp one-slot aux borrows.
 *
 * Aux/classifier prompts often share a huge exact prefix with each other but
 * almost none with the main Claude session. Session-keyed LCP misses them, and
 * withMainSlotPreserved restores main afterward so the warm aux KV is discarded.
 *
 * This store saves aux slot state under (runtime fingerprint + prompt bytes)
 * and restores the best matching prefix before the next aux run - independent
 * of session /aux ids.
 */
import { createHash } from "node:crypto";
import {
  estimateTokensFromChars,
  longestCommonPrefixBytes,
  shortHash,
} from "../../../shared/prompt-lcp";
import { appendManthanDebugEvent, manthanDebugEnabled } from "./debug-dump";
import { slotFileAction } from "./slot-kv-guard";

export type SharedPrefixRuntimeKeyInput = {
  modelId: string;
  chatTemplate: string;
  cacheTypeK: string;
  cacheTypeV: string;
  ctx: string | number;
  /**
   * Caller cache scope (caller-cache-scope.ts). Aux prefixes of one caller are never restored for another: the
   * restore is a timing signal for what the other caller sent. Absent: the key is what it was before.
   */
  callerScope?: string | null;
};

export type SharedPrefixEntry = {
  runtimeKey: string;
  promptBytes: string;
  promptHash: string;
  promptTokens: number;
  filename: string;
  savedAt: number;
};

export type SharedPrefixMatch = {
  entry: SharedPrefixEntry;
  sharedBytes: number;
  sharedTokens: number;
  freshBytes: number;
};

export type SharedPrefixKvMetrics = {
  promptTokens: number | null;
  bestSharedPrefixTokens: number;
  restoredKvTokens: number;
  freshTokens: number | null;
  restoreTimeMs: number;
  ttftMs: number | null;
  cacheSource:
    | "shared_prefix_bin"
    | "none"
    | "lookup_below_threshold"
    | "restore_failed";
  mainRestored: boolean | null;
  sharedBytes: number;
  promptBytes: number;
  filename: string | null;
};

const DEFAULT_MIN_LCP_BYTES = 8192;
const DEFAULT_MAX_ENTRIES = 12;

let entries: SharedPrefixEntry[] = [];
let maxEntries = DEFAULT_MAX_ENTRIES;

export function resetSharedPrefixKvForTests(): void {
  entries = [];
  maxEntries = DEFAULT_MAX_ENTRIES;
}

export function setSharedPrefixKvMaxEntriesForTests(n: number): void {
  maxEntries = Math.max(1, Math.floor(n) || 1);
}

export function sharedPrefixKvEnabled(): boolean {
  const raw = (process.env.MANTHAN_SHARED_PREFIX_KV || "1").trim();
  return !/^(0|false|off|no)$/i.test(raw);
}

export function sharedPrefixMinLcpBytes(): number {
  const n = Number(process.env.MANTHAN_SHARED_PREFIX_KV_MIN_BYTES || "");
  if (Number.isFinite(n) && n >= 0) return Math.floor(n);
  return DEFAULT_MIN_LCP_BYTES;
}

export function sharedPrefixRuntimeKey(
  opts: SharedPrefixRuntimeKeyInput,
): string {
  const raw = [
    String(opts.modelId || "").trim(),
    String(opts.chatTemplate || "").trim(),
    String(opts.cacheTypeK || "").trim(),
    String(opts.cacheTypeV || "").trim(),
    String(opts.ctx ?? "").trim(),
    ...(opts.callerScope ? [`scope:${opts.callerScope}`] : []),
  ].join("|");
  return shortHash(raw, 20);
}

export function sharedPrefixFilename(
  runtimeKey: string,
  promptHash: string,
): string {
  return `shared-prefix-${runtimeKey.slice(0, 12)}-${promptHash.slice(0, 16)}.bin`;
}

export function promptHashOf(promptBytes: string): string {
  return createHash("sha256").update(promptBytes).digest("hex");
}

export type SharedPrefixBinConsidered = {
  filename: string;
  prompt_hash: string;
  prompt_tokens: number;
  shared_bytes: number;
  shared_tokens: number;
  above_threshold: boolean;
};

/** All same-runtime bins scored for this prompt (debug / archive). */
export function inspectSharedPrefixLookup(opts: {
  runtimeKey: string;
  promptBytes: string;
  minLcpBytes?: number;
}): {
  lookup_key: { runtime_key: string; prompt_hash: string };
  bins_considered: SharedPrefixBinConsidered[];
  selected: SharedPrefixMatch | null;
} {
  const min = opts.minLcpBytes ?? sharedPrefixMinLcpBytes();
  const curr = opts.promptBytes || "";
  const promptHash = promptHashOf(curr);
  const bins_considered: SharedPrefixBinConsidered[] = [];
  let selected: SharedPrefixMatch | null = null;
  for (const entry of entries) {
    if (entry.runtimeKey !== opts.runtimeKey) continue;
    const sharedBytes = longestCommonPrefixBytes(entry.promptBytes, curr);
    const sharedTokens = estimateSharedTokens(
      entry.promptTokens,
      entry.promptBytes.length,
      sharedBytes,
    );
    const above = sharedBytes >= min;
    bins_considered.push({
      filename: entry.filename,
      prompt_hash: entry.promptHash,
      prompt_tokens: entry.promptTokens,
      shared_bytes: sharedBytes,
      shared_tokens: sharedTokens,
      above_threshold: above,
    });
    if (!above) continue;
    if (
      !selected ||
      sharedBytes > selected.sharedBytes ||
      (sharedBytes === selected.sharedBytes &&
        entry.promptTokens > selected.entry.promptTokens)
    ) {
      selected = {
        entry,
        sharedBytes,
        sharedTokens,
        freshBytes: Math.max(0, curr.length - sharedBytes),
      };
    }
  }
  bins_considered.sort((a, b) => b.shared_bytes - a.shared_bytes);
  return {
    lookup_key: { runtime_key: opts.runtimeKey, prompt_hash: promptHash },
    bins_considered,
    selected,
  };
}

function estimateSharedTokens(
  entryPromptTokens: number,
  entryBytes: number,
  sharedBytes: number,
): number {
  if (entryBytes <= 0) return 0;
  return Math.max(
    0,
    Math.min(
      entryPromptTokens,
      Math.round((sharedBytes / entryBytes) * entryPromptTokens),
    ),
  );
}

/** Best saved prefix for this runtime whose byte LCP clears the threshold. */
export function findBestSharedPrefix(opts: {
  runtimeKey: string;
  promptBytes: string;
  minLcpBytes?: number;
}): SharedPrefixMatch | null {
  const min = opts.minLcpBytes ?? sharedPrefixMinLcpBytes();
  const curr = opts.promptBytes || "";
  if (!curr || !opts.runtimeKey) return null;

  let best: SharedPrefixMatch | null = null;
  for (const entry of entries) {
    if (entry.runtimeKey !== opts.runtimeKey) continue;
    const sharedBytes = longestCommonPrefixBytes(entry.promptBytes, curr);
    if (sharedBytes < min) continue;
    const sharedTokens = estimateSharedTokens(
      entry.promptTokens,
      entry.promptBytes.length,
      sharedBytes,
    );
    if (
      !best ||
      sharedBytes > best.sharedBytes ||
      (sharedBytes === best.sharedBytes &&
        entry.promptTokens > best.entry.promptTokens)
    ) {
      best = {
        entry,
        sharedBytes,
        sharedTokens,
        freshBytes: Math.max(0, curr.length - sharedBytes),
      };
    }
  }
  return best;
}

export function rememberSharedPrefix(opts: {
  runtimeKey: string;
  promptBytes: string;
  promptTokens: number;
  filename?: string;
  now?: number;
}): SharedPrefixEntry {
  const promptBytes = opts.promptBytes || "";
  const promptHash = promptHashOf(promptBytes);
  const filename =
    opts.filename || sharedPrefixFilename(opts.runtimeKey, promptHash);
  const entry: SharedPrefixEntry = {
    runtimeKey: opts.runtimeKey,
    promptBytes,
    promptHash,
    promptTokens: Math.max(0, Math.floor(opts.promptTokens) || 0),
    filename,
    savedAt: opts.now ?? Date.now(),
  };
  const idx = entries.findIndex(
    (e) =>
      e.runtimeKey === entry.runtimeKey && e.promptHash === entry.promptHash,
  );
  if (idx >= 0) entries.splice(idx, 1);
  entries.push(entry);
  while (entries.length > maxEntries) entries.shift();
  return entry;
}

export function listSharedPrefixEntriesForTests(): SharedPrefixEntry[] {
  return entries.slice();
}

/**
 * Restore best matching shared-prefix bin (if any), then return lookup metrics
 * for the caller to finish after inference.
 */
export async function restoreSharedPrefixIfAny(opts: {
  llamaUrl: string;
  slotId: number;
  runtimeKey: string;
  promptBytes: string;
  minLcpBytes?: number;
}): Promise<{
  match: SharedPrefixMatch | null;
  restored: boolean;
  restoreTimeMs: number;
  cacheSource: SharedPrefixKvMetrics["cacheSource"];
  error?: string;
  lookup?: ReturnType<typeof inspectSharedPrefixLookup>;
  restoredTokensFromLlama?: number | null;
}> {
  const lookup = inspectSharedPrefixLookup({
    runtimeKey: opts.runtimeKey,
    promptBytes: opts.promptBytes,
    minLcpBytes: opts.minLcpBytes,
  });
  const match = lookup.selected;
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "shared_prefix_lookup",
      slot: opts.slotId,
      lookup_key: lookup.lookup_key,
      bins_considered: lookup.bins_considered,
      selected_bin: match?.entry.filename ?? null,
      exact_shared_prefix_tokens: match?.sharedTokens ?? 0,
      shared_bytes: match?.sharedBytes ?? 0,
    });
  }
  if (!match) {
    const anySameRuntime = entries.some(
      (e) => e.runtimeKey === opts.runtimeKey,
    );
    return {
      match: null,
      restored: false,
      restoreTimeMs: 0,
      cacheSource: anySameRuntime ? "lookup_below_threshold" : "none",
      lookup,
    };
  }
  const t0 = Date.now();
  const res = await slotFileAction(
    opts.llamaUrl,
    opts.slotId,
    "restore",
    match.entry.filename,
  );
  const restoreTimeMs = Date.now() - t0;
  if (!res.ok) {
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: "shared_prefix_restore",
        slot: opts.slotId,
        selected_bin: match.entry.filename,
        restored: false,
        restore_duration_ms: restoreTimeMs,
        error: res.error ?? null,
        restored_tokens: null,
      });
    }
    return {
      match,
      restored: false,
      restoreTimeMs,
      cacheSource: "restore_failed",
      error: res.error,
      lookup,
      restoredTokensFromLlama: res.restoredTokens ?? null,
    };
  }
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "shared_prefix_restore",
      slot: opts.slotId,
      selected_bin: match.entry.filename,
      restored: true,
      restore_duration_ms: restoreTimeMs,
      exact_shared_prefix_tokens: match.sharedTokens,
      restored_tokens: res.restoredTokens ?? match.sharedTokens,
      fresh_bytes: match.freshBytes,
    });
  }
  return {
    match,
    restored: true,
    restoreTimeMs,
    cacheSource: "shared_prefix_bin",
    lookup,
    restoredTokensFromLlama: res.restoredTokens ?? null,
  };
}

/** Persist current slot KV under the prompt's content-addressed name. */
export async function saveSharedPrefixKv(opts: {
  llamaUrl: string;
  slotId: number;
  runtimeKey: string;
  promptBytes: string;
  promptTokens: number;
}): Promise<{ ok: boolean; entry?: SharedPrefixEntry; error?: string }> {
  const entry = rememberSharedPrefix({
    runtimeKey: opts.runtimeKey,
    promptBytes: opts.promptBytes,
    promptTokens: opts.promptTokens,
  });
  const res = await slotFileAction(
    opts.llamaUrl,
    opts.slotId,
    "save",
    entry.filename,
  );
  if (!res.ok) {
    // Drop the remember so we do not restore a missing file later.
    entries = entries.filter(
      (e) =>
        !(
          e.runtimeKey === entry.runtimeKey && e.promptHash === entry.promptHash
        ),
    );
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: "shared_prefix_save",
        slot: opts.slotId,
        output_bin_filename: entry.filename,
        saved_prefix_tokens: entry.promptTokens,
        prompt_hash: entry.promptHash,
        ok: false,
        error: res.error ?? null,
        saved_file_size: res.fileSize ?? null,
        duration_ms: res.durationMs ?? null,
      });
    }
    return { ok: false, error: res.error };
  }
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "shared_prefix_save",
      slot: opts.slotId,
      output_bin_filename: entry.filename,
      saved_prefix_tokens: entry.promptTokens,
      prompt_hash: entry.promptHash,
      ok: true,
      saved_file_size: res.fileSize ?? null,
      duration_ms: res.durationMs ?? null,
    });
  }
  return { ok: true, entry };
}

export function buildSharedPrefixKvMetrics(opts: {
  promptBytes: number;
  promptTokens: number | null;
  match: SharedPrefixMatch | null;
  restored: boolean;
  restoreTimeMs: number;
  cacheSource: SharedPrefixKvMetrics["cacheSource"];
  cachedTokens: number | null;
  ttftMs: number | null;
  mainRestored: boolean | null;
}): SharedPrefixKvMetrics {
  const bestShared = opts.match?.sharedTokens ?? 0;
  const restoredKv = opts.restored ? bestShared : 0;
  let fresh: number | null = null;
  if (opts.promptTokens != null && opts.cachedTokens != null) {
    fresh = Math.max(0, opts.promptTokens - opts.cachedTokens);
  } else if (opts.promptTokens != null && opts.match) {
    fresh = Math.max(0, opts.promptTokens - restoredKv);
  } else if (opts.match) {
    fresh = estimateTokensFromChars(opts.match.freshBytes);
  }
  return {
    promptTokens: opts.promptTokens,
    bestSharedPrefixTokens: bestShared,
    restoredKvTokens: restoredKv,
    freshTokens: fresh,
    restoreTimeMs: opts.restoreTimeMs,
    ttftMs: opts.ttftMs,
    cacheSource: opts.cacheSource,
    mainRestored: opts.mainRestored,
    sharedBytes: opts.match?.sharedBytes ?? 0,
    promptBytes: opts.promptBytes,
    filename: opts.match?.entry.filename ?? null,
  };
}

export function sharedPrefixKvLogFields(
  metrics: SharedPrefixKvMetrics,
  extra?: Record<string, unknown>,
): Record<string, unknown> {
  return {
    event: "shared_prefix_kv",
    prompt_tokens: metrics.promptTokens,
    best_shared_prefix_tokens: metrics.bestSharedPrefixTokens,
    restored_kv_tokens: metrics.restoredKvTokens,
    fresh_tokens: metrics.freshTokens,
    kv_restore_time_ms: metrics.restoreTimeMs,
    ttft_ms: metrics.ttftMs,
    cache_source: metrics.cacheSource,
    main_kv_restored: metrics.mainRestored,
    shared_bytes: metrics.sharedBytes,
    prompt_bytes: metrics.promptBytes,
    filename: metrics.filename,
    ...extra,
  };
}
