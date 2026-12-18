import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { noteSlotFileUsed, pruneSlotCacheDir } from "./slot-cache-prune";
import {
  appendManthanDebugEvent,
  classifySlotCacheFilename,
  listSlotCacheDirNames,
  manthanDebugEnabled,
  slotCacheDirFromEnv,
} from "./debug-dump";
import { llamaCppRuntimeMeta } from "../../../shared/llama-cpp-baseline";
import { isClaudeAuxJobShape, isClaudeAuxSession } from "./llama-slot";

export function slotSaveDir(): string {
  return slotCacheDirFromEnv(process.env);
}

/**
 * Who last committed KV on a llama.cpp slot.
 * An aux request on the only slot must not commit: it saves, runs, and
 * restores, so the next main turn still matches this owner.
 */
export type RequestKind = "main" | "aux";

/** resident: the owner map matches live KV. unknown: a restore failed after aux ran. */
export type KvState = "resident" | "unknown";

/** One llama.cpp slot. `kind` is main or aux. */
export type SlotSnapshot = {
  sessionId: string;
  kind: RequestKind;
  promptTokens: number;
  lastUsedAt: number;
  inFlight: boolean;
  generation: number;
  kvState: KvState;
};

export type SlotPick = {
  slotId: number;
  reason: string;
  /** Aux may run here, but must not become the owner. */
  borrow: boolean;
};

/** This session already has an in-flight slot. Wait. Do not take another slot. */
export const SLOT_WAIT_SESSION = "wait_session" as const;

const owners = new Map<number, SlotSnapshot>();
let generationSeq = 1;
let safeSlotCapacity = 1;
let requestedSlots: number | null = null;
let effectiveSlots = 1;
let kvBytesPerSlot = 0;
let evictions = 0;
let startupFailures = 0;
let oomFailures = 0;
let cacheHitSamples = 0;
let cacheHitSum = 0;
let lastEvictLine: string | null = null;
let lastRestoreFailedLine: string | null = null;

export type SlotSchedulerMetrics = {
  /** Slots that fit in RAM after weights and KV. */
  safeSlotCapacity: number;
  /** LLAMA_PARALLEL when set. Null when the process is using the safe count. */
  requestedSlots: number | null;
  /** min(requested, safe). This is how many slots are opened. */
  effectiveSlots: number;
  occupiedSlots: number;
  kvBytesPerSlot: number;
  evictions: number;
  cacheHitPct: number | null;
  startupFailures: number;
  oomFailures: number;
};

/** Jobs waiting on their own in-flight slot are not running inference. */
export function inferenceCapacityCount(
  activeJobIds: Iterable<string>,
  sessionWaitJobIds: ReadonlySet<string>,
): number {
  let n = 0;
  for (const id of activeJobIds) {
    if (!sessionWaitJobIds.has(id)) n += 1;
  }
  return n;
}

export function resetSlotOwnersForTests(): void {
  owners.clear();
  holds.clear();
  generationSeq = 1;
  safeSlotCapacity = 1;
  requestedSlots = null;
  effectiveSlots = 1;
  kvBytesPerSlot = 0;
  evictions = 0;
  startupFailures = 0;
  oomFailures = 0;
  cacheHitSamples = 0;
  cacheHitSum = 0;
  lastEvictLine = null;
  lastRestoreFailedLine = null;
}

export function noteSafeCapacity(opts: {
  slots: number;
  kvBytesPerSlot?: number;
  requestedSlots?: number | null;
  effectiveSlots?: number;
}): void {
  safeSlotCapacity = Math.max(1, Math.floor(opts.slots) || 1);
  if (opts.requestedSlots !== undefined) requestedSlots = opts.requestedSlots;
  if (opts.effectiveSlots != null && Number.isFinite(opts.effectiveSlots)) {
    effectiveSlots = Math.max(1, Math.floor(opts.effectiveSlots));
  }
  if (opts.kvBytesPerSlot != null && Number.isFinite(opts.kvBytesPerSlot)) {
    kvBytesPerSlot = Math.max(0, opts.kvBytesPerSlot);
  }
}

export function noteCacheHit(pct: number): void {
  if (!Number.isFinite(pct) || pct < 0) return;
  cacheHitSamples += 1;
  cacheHitSum += Math.min(100, pct);
}

export function noteStartupFailure(opts: { oom: boolean }): void {
  startupFailures += 1;
  if (opts.oom) oomFailures += 1;
  console.log(JSON.stringify({ event: "slot_scheduler_metrics", ...slotSchedulerMetrics() }));
}

export function lastCacheEvictLine(): string | null {
  return lastEvictLine;
}

export function lastCacheRestoreFailedLine(): string | null {
  return lastRestoreFailedLine;
}

export function slotSchedulerMetrics(): SlotSchedulerMetrics {
  let occupiedSlots = 0;
  const started = Math.max(1, effectiveSlots);
  for (let i = 0; i < started; i++) {
    if (occupied(owners.get(i))) occupiedSlots += 1;
  }
  return {
    safeSlotCapacity,
    requestedSlots,
    effectiveSlots,
    occupiedSlots,
    kvBytesPerSlot,
    evictions,
    cacheHitPct: cacheHitSamples > 0 ? Math.round(cacheHitSum / cacheHitSamples) : null,
    startupFailures,
    oomFailures,
  };
}

/** Capacity nack. The API soft-requeues this instead of starting another slot. */
export function slotCapacityError(slots: number): string {
  return `at capacity (${Math.max(1, Math.floor(slots) || 1)} parallel slots)`;
}

export function requestKindFromSession(sessionId?: string | null): RequestKind {
  return isClaudeAuxSession(sessionId) ? "aux" : "main";
}

/** Prefer /aux session id; fall back to sidecar message shape (Archive 13). */
export function requestKindFromJob(opts: {
  sessionId?: string | null;
  messages?: Array<{ role?: string }>;
  tools?: unknown;
}): RequestKind {
  return isClaudeAuxJobShape(opts) ? "aux" : "main";
}

/**
 * The request kind of a job in local mode. A session without a client header (an OpenAI or
 * Anthropic client that sends none: the id is derived from the first user message, or taken from
 * the body) is never a helper: its first turn has no tools and no assistant turn, so the helper
 * shape would put it on an aux slot while turn two runs as main on another slot, and turn two
 * re-read the whole prompt (a release-candidate run, Qwen3.5 9B: cached_tokens 0 on turn 2, a 2.7k-token re-prefill).
 * A header session is a helper only when its key says so (`/aux`): the local wire gives that key to
 * the helpers of the coding clients that send them (Claude Code, OpenCode, Kilo Code; local-wire.ts
 * `localSessionId`, shared/session-id.ts). Any other client's first turn under a header (`x-session-id`)
 * is its conversation (another release-candidate run, Qwen3.6 35B-A3B: cached_tokens 0 on turn 2). A job without a session
 * source keeps the shape rule, and connected mode is unchanged (`requestKindFromJob`).
 */
export function localRequestKindFromJob(opts: {
  sessionId?: string | null;
  sessionSource?: "header" | "body" | "derived" | "missing" | null;
  messages?: Array<{ role?: string }>;
  tools?: unknown;
}): RequestKind {
  if (opts.sessionSource) return isClaudeAuxSession(opts.sessionId) ? "aux" : "main";
  return requestKindFromJob(opts);
}

export function slotOwner(slotId: number): SlotSnapshot | null {
  return owners.get(slotId) ?? null;
}

export function commitSlotOwner(
  slotId: number,
  snap: {
    sessionId: string;
    kind: RequestKind;
    promptTokens: number;
    lastUsedAt?: number;
    inFlight?: boolean;
    generation?: number;
    kvState?: KvState;
  },
): void {
  owners.set(slotId, {
    sessionId: snap.sessionId,
    kind: snap.kind,
    promptTokens: snap.promptTokens,
    lastUsedAt: snap.lastUsedAt ?? 0,
    inFlight: snap.inFlight ?? false,
    generation: snap.generation ?? 0,
    kvState: snap.kvState ?? "resident",
  });
}

function occupied(slot: SlotSnapshot | null | undefined): slot is SlotSnapshot {
  return !!slot && slot.sessionId.length > 0;
}

function lruIdle(
  slots: Array<SlotSnapshot | null>,
  kind: RequestKind,
  only?: ((i: number) => boolean) | null,
): number | null {
  let best: number | null = null;
  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    if (!occupied(slot) || slot.inFlight || slot.kind !== kind) continue;
    if (only && !only(i)) continue;
    if (best == null) {
      best = i;
      continue;
    }
    const prev = slots[best]!;
    if (slot.lastUsedAt < prev.lastUsedAt) best = i;
  }
  return best;
}

/**
 * Manthan picks `id_slot` inside the safe slot count from RAM, weights, and KV.
 * It does not open a slot past that count.
 * Main: own slot, empty, LRU idle aux, LRU idle main.
 * Aux: own aux slot, empty, LRU idle aux. Never a main-owned slot.
 * One slot: aux borrows slot 0 when it is idle and does not become the owner.
 * `auxBorrowIdleMain` (local mode): with every slot owned by a main session, aux borrows the LRU
 * idle main slot the same way (save its KV, run, restore; the owner does not change), instead of
 * finding no slot at all. Nothing else admits jobs locally, so without it aux never runs.
 * An in-flight slot is not an eviction candidate. The caller queues instead.
 * Eviction drops KV only. The next request still sends the full transcript.
 * `callerScope` (caller-cache-scope.ts, set only once the API sends scopes): a session's slot counts only while its
 * KV was written by this caller, and among empty or idle slots one this caller wrote last comes first, so a member
 * stays on their own warm slot and a slot is erased for another caller only when no own slot is free.
 */
export function scheduleSlot(opts: {
  parallelSlots: number;
  sessionId: string;
  type: RequestKind;
  auxBorrowIdleMain?: boolean;
  /** Caller cache scope of the job; null or absent keeps the scheduling exactly as before. */
  callerScope?: string | null;
  /** Scope that last wrote each slot's KV (caller-cache-scope.ts `slotKvScopeOf`). */
  kvScopeOf?: (slotId: number) => string | null;
}): SlotPick | typeof SLOT_WAIT_SESSION | null {
  const n = Math.max(1, Math.floor(opts.parallelSlots) || 1);
  const slots: Array<SlotSnapshot | null> = [];
  for (let i = 0; i < n; i++) slots.push(owners.get(i) ?? null);
  const scope = opts.callerScope ?? null;
  // Scoped: a slot is "own" only when this caller wrote its KV. Unscoped: every slot is, as before.
  const own = (i: number): boolean => scope == null || (opts.kvScopeOf?.(i) ?? null) === scope;

  if (opts.type === "aux" && n === 1) {
    const only = slots[0];
    if (only?.inFlight) {
      if (occupied(only) && only.sessionId === opts.sessionId && only.kind === "aux") {
        return SLOT_WAIT_SESSION;
      }
      return null;
    }
    return { slotId: 0, reason: "aux_borrow_main", borrow: true };
  }

  if (opts.type === "main") {
    for (let i = 0; i < n; i++) {
      const slot = slots[i];
      if (
        occupied(slot) &&
        slot.sessionId === opts.sessionId &&
        slot.kind === "main" &&
        own(i)
      ) {
        if (slot.inFlight) return SLOT_WAIT_SESSION;
        return { slotId: i, reason: "session_slot", borrow: false };
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      const slot = slots[i];
      if (
        occupied(slot) &&
        slot.sessionId === opts.sessionId &&
        slot.kind === "aux" &&
        own(i)
      ) {
        if (slot.inFlight) return SLOT_WAIT_SESSION;
        return { slotId: i, reason: "aux_session_slot", borrow: false };
      }
    }
  }

  // Scoped: first pass takes only slots this caller wrote; the second pass is today's rule.
  const passes: Array<((i: number) => boolean) | null> = scope == null ? [null] : [own, null];
  for (const only of passes) {
    for (let i = 0; i < n; i++) {
      const slot = slots[i];
      if (slot?.inFlight) continue;
      if (only && !only(i)) continue;
      if (!occupied(slot)) return { slotId: i, reason: "empty_slot", borrow: false };
    }
  }

  if (opts.type === "main") {
    for (const only of passes) {
      const aux = lruIdle(slots, "aux", only);
      if (aux != null) return { slotId: aux, reason: "lru_idle_aux", borrow: false };
      const main = lruIdle(slots, "main", only);
      if (main != null) return { slotId: main, reason: "lru_idle_main", borrow: false };
    }
    return null;
  }

  for (const only of passes) {
    const aux = lruIdle(slots, "aux", only);
    if (aux != null) return { slotId: aux, reason: "lru_idle_aux", borrow: false };
  }
  if (opts.auxBorrowIdleMain) {
    for (const only of passes) {
      const main = lruIdle(slots, "main", only);
      if (main != null) return { slotId: main, reason: "aux_borrow_idle_main", borrow: true };
    }
  }
  return null;
}

type HeldLease = {
  generation: number;
  previous: SlotSnapshot | null;
  borrow: boolean;
  sessionId: string;
  type: RequestKind;
  reason?: string;
};

const holds = new Map<number, HeldLease>();

function restoreHeld(slotId: number, hold: HeldLease): void {
  holds.delete(slotId);
  if (!hold.previous || !hold.previous.sessionId) {
    owners.delete(slotId);
    return;
  }
  owners.set(slotId, { ...hold.previous, inFlight: false });
}

function noteEviction(slotId: number, previous: SlotSnapshot, nextSession: string, reason: string): void {
  evictions += 1;
  lastEvictLine =
    `CACHE_EVICT slot=${slotId} previous_session=${previous.sessionId} ` +
    `new_session=${nextSession} reason=${reason}`;
  console.log(lastEvictLine);
  console.log(JSON.stringify({ event: "slot_scheduler_metrics", ...slotSchedulerMetrics() }));
}

/**
 * Mark the slot busy without changing its owner.
 * Ownership commits in finishSlotRequest, only after llama succeeds.
 */
export function beginSlotLease(opts: {
  slotId: number;
  sessionId: string;
  type: RequestKind;
  borrow: boolean;
  now: number;
  reason?: string;
}): number {
  const generation = generationSeq++;
  const cur = owners.get(opts.slotId) ?? null;
  const previous = cur
    ? { ...cur, inFlight: false }
    : null;
  holds.set(opts.slotId, {
    generation,
    previous,
    borrow: opts.borrow,
    sessionId: opts.sessionId,
    type: opts.type,
    reason: opts.reason,
  });
  owners.set(opts.slotId, {
    sessionId: previous?.sessionId ?? "",
    kind: previous?.kind ?? "main",
    promptTokens: previous?.promptTokens ?? 0,
    lastUsedAt: previous?.lastUsedAt ?? opts.now,
    inFlight: true,
    generation,
    kvState: previous?.kvState ?? "resident",
  });
  return generation;
}

/** Failure path. Puts the previous owner back and does not count an eviction. */
export function releaseSlotLease(slotId: number, generation: number): void {
  const hold = holds.get(slotId);
  if (!hold || hold.generation !== generation) return;
  restoreHeld(slotId, hold);
}

/**
 * Commit the slot to whoever ran, unless this was a borrow or a stale lease.
 * A borrow clears in-flight and leaves the previous owner in place.
 */
export function finishSlotRequest(opts: {
  slotId: number;
  sessionId: string;
  kind: RequestKind;
  promptTokens: number;
  preservedMain: boolean;
  generation?: number;
  borrow?: boolean;
  /** Aux ran, then restore failed. Live KV is not the main prompt. */
  restoreFailed?: boolean;
}): void {
  const hold = holds.get(opts.slotId);
  if (opts.generation != null && (!hold || hold.generation !== opts.generation)) return;
  const previous = hold?.previous ?? null;
  const borrow = opts.borrow === true || hold?.borrow === true;
  if (hold) holds.delete(opts.slotId);
  if (opts.restoreFailed) {
    const owner = previous?.sessionId || opts.sessionId || "";
    lastRestoreFailedLine =
      `CACHE_RESTORE_FAILED slot=${opts.slotId} owner=${owner} kv_state=unknown`;
    console.log(lastRestoreFailedLine);
    if (!previous?.sessionId) {
      owners.delete(opts.slotId);
      return;
    }
    owners.set(opts.slotId, {
      ...previous,
      inFlight: false,
      kvState: "unknown",
    });
    return;
  }
  if (opts.preservedMain || borrow) {
    if (!previous?.sessionId) {
      const cur = owners.get(opts.slotId);
      if (!cur?.sessionId) owners.delete(opts.slotId);
      else owners.set(opts.slotId, { ...cur, inFlight: false });
      return;
    }
    owners.set(opts.slotId, { ...previous, inFlight: false });
    return;
  }
  const reason = hold?.reason;
  if (
    previous &&
    occupied(previous) &&
    previous.sessionId !== opts.sessionId &&
    (reason === "lru_idle_aux" || reason === "lru_idle_main")
  ) {
    noteEviction(opts.slotId, previous, opts.sessionId, reason);
  }
  commitSlotOwner(opts.slotId, {
    sessionId: opts.sessionId,
    kind: opts.kind,
    promptTokens: opts.promptTokens,
    lastUsedAt: Date.now(),
    inFlight: false,
    generation: hold?.generation ?? opts.generation ?? 0,
    kvState: "resident",
  });
}

/** Aux on one llama slot would replace the chat KV. Two slots already isolate it. */
export function auxMustPreserveMainKv(opts: {
  kind: RequestKind;
  parallelSlots: number;
  llama: boolean;
}): boolean {
  return opts.llama && opts.kind === "aux" && opts.parallelSlots <= 1;
}

export function mainSlotFilename(slotId: number): string {
  return `main-slot-${Math.max(0, Math.floor(slotId))}.bin`;
}

/**
 * Cached tokens for the next main turn, given who still owns the slot.
 * The main prompt is a prefix of the follow-up. An aux prompt is not.
 */
export function cachedTokensForNextMain(opts: {
  owner: SlotSnapshot | null;
  turn2PromptTokens: number;
}): { cachedTokens: number; reusePct: number; matched: "main" | "aux" | "empty" | "unknown" } {
  const prompt = Math.max(0, Math.floor(opts.turn2PromptTokens) || 0);
  if (!opts.owner) {
    return { cachedTokens: 0, reusePct: 0, matched: "empty" };
  }
  if (opts.owner.kvState === "unknown") {
    return { cachedTokens: 0, reusePct: 0, matched: "unknown" };
  }
  if (opts.owner.kind !== "main") {
    return { cachedTokens: 0, reusePct: 0, matched: "aux" };
  }
  const cached = Math.min(Math.max(0, opts.owner.promptTokens), prompt);
  const reusePct = prompt > 0 ? Math.round((cached / prompt) * 100) : 0;
  return { cachedTokens: cached, reusePct, matched: "main" };
}

export function reusePct(cached: number | null | undefined, prompt: number | null | undefined): number | null {
  if (cached == null || prompt == null || !Number.isFinite(prompt) || prompt <= 0) return null;
  if (!Number.isFinite(cached) || cached < 0) return null;
  return Math.round((Math.min(cached, prompt) / prompt) * 100);
}

export type SlotActionResult = {
  ok: boolean;
  error?: string;
  httpStatus?: number;
  responseBody?: string;
  durationMs?: number;
  fileSize?: number | null;
  restoredTokens?: number | null;
  expectedPath?: string;
};

function parseRestoredTokens(body: string): number | null {
  if (!body) return null;
  try {
    const json = JSON.parse(body) as Record<string, unknown>;
    for (const key of [
      "n_tokens",
      "tokens",
      "n_restored",
      "n_ctx",
      "token_count",
    ]) {
      const v = json[key];
      if (typeof v === "number" && Number.isFinite(v)) return Math.max(0, Math.floor(v));
    }
  } catch {
    // not JSON
  }
  return null;
}

/** POST /slots/{id}?action=save|restore with a filename under --slot-save-path. */
export async function slotFileAction(
  llamaUrl: string,
  slotId: number,
  action: "save" | "restore",
  filename: string,
): Promise<SlotActionResult> {
  const expectedPath = join(slotSaveDir(), filename);
  const fileType = classifySlotCacheFilename(filename);
  const t0 = Date.now();
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: action === "save" ? "slot_save_requested" : "slot_restore_requested",
      slot: slotId,
      filename,
      expected_path: expectedPath,
      file_type: fileType,
      llama_url: llamaUrl,
    });
  }
  try {
    const res = await fetch(
      `${llamaUrl}/slots/${slotId}?action=${action}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename }),
        signal: AbortSignal.timeout(180_000),
      },
    );
    const text = await res.text().catch(() => "");
    const durationMs = Date.now() - t0;
    const restoredTokens =
      action === "restore" ? parseRestoredTokens(text) : null;
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event:
          action === "save" ? "slot_save_http_result" : "slot_restore_http_result",
        slot: slotId,
        filename,
        expected_path: expectedPath,
        file_type: fileType,
        http_status: res.status,
        ok: res.ok,
        duration_ms: durationMs,
        response_body: text.slice(0, 500),
        restored_token_count: restoredTokens,
      });
    }
    if (!res.ok) {
      const err = `${action} HTTP ${res.status}: ${text.slice(0, 180)}`;
      if (manthanDebugEnabled()) {
        appendManthanDebugEvent({
          event: action === "save" ? "slot_save_failed" : "slot_restore_failed",
          slot: slotId,
          filename,
          expected_path: expectedPath,
          error: err,
          duration_ms: durationMs,
        });
      }
      return {
        ok: false,
        error: err,
        httpStatus: res.status,
        responseBody: text.slice(0, 500),
        durationMs,
        expectedPath,
        restoredTokens,
      };
    }
    // Archive 15: HTTP 200 with an empty ~/.infer-pool/slot-cache meant preserve
    // never actually persisted - treat missing files as failure.
    if (action === "save") {
      const abs = expectedPath;
      if (!existsSync(abs)) {
        const listing = listSlotCacheDirNames();
        const integrity = {
          event: "slot_save_integrity_failure",
          slot: slotId,
          filename,
          expected_path: abs,
          endpoint_response: {
            http_status: res.status,
            body: text.slice(0, 500),
          },
          directory_listing: listing,
          llama_build: llamaCppRuntimeMeta(),
          configured_slot_save_path: slotSaveDir(),
          duration_ms: durationMs,
        };
        console.error(JSON.stringify(integrity));
        if (manthanDebugEnabled()) {
          appendManthanDebugEvent(integrity);
        }
        return {
          ok: false,
          error: `save HTTP ok but missing file ${abs}`,
          httpStatus: res.status,
          responseBody: text.slice(0, 500),
          durationMs,
          fileSize: null,
          expectedPath: abs,
        };
      }
      let fileSize: number | null = null;
      try {
        fileSize = statSync(abs).size;
      } catch {
        fileSize = null;
      }
      if (manthanDebugEnabled()) {
        appendManthanDebugEvent({
          event: "slot_save_file_verified",
          slot: slotId,
          filename,
          expected_path: abs,
          file_exists: true,
          saved_file_size: fileSize,
          save_duration_ms: durationMs,
          file_type: fileType,
        });
      }
      pruneSlotCacheDir(slotSaveDir(), { keep: [filename] });
      return {
        ok: true,
        httpStatus: res.status,
        responseBody: text.slice(0, 500),
        durationMs,
        fileSize,
        expectedPath: abs,
      };
    }
    // Local mode: the slot cache evicts least recently used files first; a restore is a use.
    noteSlotFileUsed(expectedPath);
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: "slot_restore_completed",
        slot: slotId,
        filename,
        expected_path: expectedPath,
        restore_duration_ms: durationMs,
        restored_token_count: restoredTokens,
        file_type: fileType,
      });
    }
    return {
      ok: true,
      httpStatus: res.status,
      responseBody: text.slice(0, 500),
      durationMs,
      restoredTokens,
      expectedPath,
    };
  } catch (err) {
    const durationMs = Date.now() - t0;
    const error = err instanceof Error ? err.message : String(err);
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: action === "save" ? "slot_save_failed" : "slot_restore_failed",
        slot: slotId,
        filename,
        expected_path: expectedPath,
        error,
        duration_ms: durationMs,
      });
    }
    return { ok: false, error, durationMs, expectedPath };
  }
}

/** @deprecated use slotFileAction */
async function slotAction(
  llamaUrl: string,
  slotId: number,
  action: "save" | "restore",
  filename: string,
): Promise<SlotActionResult> {
  return slotFileAction(llamaUrl, slotId, action, filename);
}

/**
 * What llama reports as cache_n when the next prompt does not extend the
 * tokens already resident in the slot. An aux prompt does not extend a main
 * chat, so running it replaces that KV and the following main turn sees 0.
 */
export function cacheNAfterUnrelatedPrompt(): number {
  return 0;
}

/**
 * Run an aux completion on the only slot without leaving its KV behind.
 * If the save fails, aux is not run. A completion would replace the live KV
 * even if the owner map still said main.
 *
 * Main restore always runs in `finally` after a successful save - success,
 * malformed classifier output, afterRun/shared-prefix failures, cancellation,
 * and thrown inference errors must not leave the coding KV clobbered.
 */
export async function withMainSlotPreserved<T>(opts: {
  llamaUrl: string;
  slotId: number;
  run: () => Promise<T>;
  attemptSave?: () => Promise<{ ok: boolean; error?: string }>;
  attemptRestore?: () => Promise<{ ok: boolean; error?: string }>;
  /** After main KV is saved, before aux inference (e.g. restore shared prefix). */
  beforeRun?: () => Promise<void>;
  /** After aux succeeds, before main KV is restored (e.g. save shared prefix). */
  afterRun?: (result: T) => Promise<void>;
  /** Main KV token count before aux (debug archive only). */
  mainKvTokensBefore?: number | null;
}): Promise<{ result?: T; ran: boolean; saved: boolean; restored: boolean; error?: string }> {
  const filename = mainSlotFilename(opts.slotId);
  const mainTokensBefore =
    opts.mainKvTokensBefore ?? slotOwner(opts.slotId)?.promptTokens ?? null;
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "main_preserve_begin",
      slot: opts.slotId,
      main_snapshot_filename: filename,
      main_kv_tokens_before: mainTokensBefore,
    });
  }
  const doRestore = () =>
    opts.attemptRestore
      ? opts.attemptRestore()
      : slotAction(opts.llamaUrl, opts.slotId, "restore", filename);
  const saved = opts.attemptSave
    ? await opts.attemptSave()
    : await slotAction(opts.llamaUrl, opts.slotId, "save", filename);
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "main_preserve_save",
      slot: opts.slotId,
      main_snapshot_filename: filename,
      preserve_success: saved.ok,
      error: saved.error ?? null,
      main_kv_tokens_before: mainTokensBefore,
    });
  }
  if (!saved.ok) {
    return {
      ran: false,
      saved: false,
      restored: false,
      error: saved.error ?? "save failed",
    };
  }
  let result: T | undefined;
  let ran = false;
  let afterRunError: string | undefined;
  try {
    if (opts.beforeRun) await opts.beforeRun();
    result = await opts.run();
    ran = true;
    if (opts.afterRun) {
      try {
        await opts.afterRun(result);
      } catch (err) {
        afterRunError = err instanceof Error ? err.message : String(err);
      }
    }
  } catch (err) {
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: "main_preserve_restore_attempted",
        slot: opts.slotId,
        main_snapshot_filename: filename,
        reason: "run_threw",
      });
    }
    const restored = await doRestore();
    if (manthanDebugEnabled()) {
      appendManthanDebugEvent({
        event: "main_preserve_restore",
        slot: opts.slotId,
        main_snapshot_filename: filename,
        restore_success: restored.ok,
        error: restored.error ?? null,
        slot_owner_after: slotOwner(opts.slotId),
      });
    }
    if (!restored.ok) {
      const restoreErr = restored.error ?? "restore failed";
      throw new Error(
        `${err instanceof Error ? err.message : String(err)} (main KV restore: ${restoreErr})`,
      );
    }
    throw err;
  }
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "main_preserve_restore_attempted",
      slot: opts.slotId,
      main_snapshot_filename: filename,
      reason: "after_aux",
    });
  }
  const restored = await doRestore();
  // One retry - a transient slot API flake must not leave classifier KV resident.
  const restoredFinal =
    restored.ok || (await doRestore()).ok
      ? { ok: true as const }
      : restored;
  const ownerAfter = slotOwner(opts.slotId);
  if (manthanDebugEnabled()) {
    appendManthanDebugEvent({
      event: "main_preserve_restore",
      slot: opts.slotId,
      main_snapshot_filename: filename,
      restore_success: restoredFinal.ok,
      tokens_after_restore: ownerAfter?.promptTokens ?? null,
      slot_owner_after: ownerAfter
        ? {
            session_id: ownerAfter.sessionId,
            kind: ownerAfter.kind,
            prompt_tokens: ownerAfter.promptTokens,
            kv_state: ownerAfter.kvState,
          }
        : null,
      error: restoredFinal.ok
        ? afterRunError ?? null
        : restored.error ?? afterRunError ?? "restore failed",
    });
  }
  return {
    result,
    ran,
    saved: true,
    restored: restoredFinal.ok,
    error: restoredFinal.ok
      ? afterRunError
      : restored.error ?? afterRunError ?? "restore failed",
  };
}
