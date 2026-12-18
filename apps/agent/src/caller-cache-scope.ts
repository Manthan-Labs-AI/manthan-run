/**
 * Caller-scoped prompt cache (17 Dec 2026).
 *
 * A llama.cpp slot keeps the KV of the last prompt it ran. When caller A's prefix is resident and caller B sends the
 * same prefix, B's first token comes from cache (0.011 s against 0.322 s cold on the CPU audit,
 * research/persistent-state/bench/caller_timing_audit.py), so B can test whether A recently sent that prefix. The API
 * sends an opaque per-caller scope in the job frame (`caller_scope`, `cs1:<32 hex>`, a hash of the machine id and org +
 * member or key). Here a request may reuse slot KV only when that KV was written by its own scope; otherwise the slot
 * is erased first (llama.cpp `POST /slots/<id>?action=erase`), which also keeps llama-server from loading another
 * caller's prompt out of its RAM cache into the slot (b11146 consults the RAM cache for a pinned slot only when the
 * slot is non-empty).
 *
 * Fail-safe on a shared machine (17 Dec 2026): missing or invalid caller scopes fail safely on shared machines, and
 * tenant isolation is never traded for performance. A connected machine that is not explicitly private
 * (`MANTHAN_ENTERPRISE_SHARED` is not `0`; a Mac shared with the workspace, an org or Manthan GPU machine) serves more
 * than one caller. There a job whose scope is missing, malformed or of an unknown version reuses no cache at all
 * (`resolveJobCacheScope` -> `noReuse`): its llama.cpp slot is erased first and the request goes out with
 * `cache_prompt: false`, no shared-prefix or base-prefix file is read or written, vLLM / SGLang get a fresh random
 * `cache_salt` (shares no block with anyone, and no later request can match its blocks), MLX gets `cache_prompt: false`
 * (no snapshot restored or saved). The slot is left of unknown origin, so the next scoped job erases it again.
 *
 * Private (`--no-share`) machines and local `manthan serve` keep the earlier rule: scoped mode latches on the first job
 * that carries a valid scope. Before that (an API without the field, MOCK runs) nothing changes: the scope is null and
 * no slot is ever erased. After it, a job without a valid scope runs as one anonymous scope, so an unidentified request
 * never reuses a member's KV.
 */
import { randomBytes } from "node:crypto";
import { isLocalMode } from "./run-mode";

export const CALLER_SCOPE_RE = /^cs1:[0-9a-f]{32}$/;
/** Jobs without a valid scope once scoped mode is on. Not a hash: no API value can equal it. */
export const ANONYMOUS_CALLER_SCOPE = "cs1:anonymous";
/** Slot KV written by a job that had no scope (before scoped mode latched). */
const LEGACY_KV = "legacy";

let scopedMode = false;
/** Scope that last wrote KV into each llama.cpp slot. Missing: unknown (startup, a pre-warm) and never reused. */
const slotKvScope = new Map<number, string>();

export function resetCallerCacheScopeForTests(): void {
  scopedMode = false;
  slotKvScope.clear();
}

export function callerScopedMode(): boolean {
  return scopedMode;
}

/**
 * Scheduling scope of a job that may reuse nothing (shared machine, no valid scope). No slot is ever recorded with it
 * (`noteSlotKvScope` keeps the slot unknown), so it never matches a slot as "own" and every plan for it erases.
 */
export const NO_REUSE_CALLER_SCOPE = "cs1:no-reuse";

/** Why a job's `caller_scope` is not usable. Logged; the value itself never is (it may carry anything). */
export type CallerScopeFault = "missing" | "malformed" | "unknown_version";

export function callerScopeFault(raw: unknown): CallerScopeFault | null {
  if (typeof raw === "string" && CALLER_SCOPE_RE.test(raw)) return null;
  if (raw == null || raw === "") return "missing";
  // A later scheme (`cs2:...`) from a newer API: this agent cannot vouch for it, so it is not trusted.
  if (typeof raw === "string" && /^cs\d+:/.test(raw) && !raw.startsWith("cs1:")) return "unknown_version";
  return "malformed";
}

/**
 * Does this machine serve more than one caller? Connected and not explicitly private. `manthan run` always sets
 * MANTHAN_ENTERPRISE_SHARED (1 by default, 0 for `--no-share`); org and Manthan GPU machines do not set it and are open
 * to every member of their org (gpu-fleet-playground.ts `playgroundCallerCanTargetMachine`), so unset counts as shared.
 * Local `manthan serve` has one caller.
 */
export function sharedCallerMachine(env: NodeJS.ProcessEnv = process.env): boolean {
  if (isLocalMode(env)) return false;
  return !/^(0|false|no|off)$/i.test((env.MANTHAN_ENTERPRISE_SHARED || "").trim());
}

export type JobCacheDecision = {
  /** Scope for slot scheduling and bookkeeping; null = unscoped (exactly the behaviour before caller scopes). */
  scope: string | null;
  /** Reuse nothing and leave nothing reusable: shared machine, no valid scope. */
  noReuse: boolean;
  /** Set when the frame's scope was not usable (also on private machines, where it is not acted on). */
  fault: CallerScopeFault | null;
};

/** The cache rule a job runs under. See the header for the shared / private split. */
export function resolveJobCacheScope(raw: unknown, opts: { sharedMachine: boolean }): JobCacheDecision {
  const fault = callerScopeFault(raw);
  if (fault == null) {
    scopedMode = true;
    return { scope: raw as string, noReuse: false, fault: null };
  }
  if (opts.sharedMachine) return { scope: NO_REUSE_CALLER_SCOPE, noReuse: true, fault };
  return { scope: scopedMode ? ANONYMOUS_CALLER_SCOPE : null, noReuse: false, fault };
}

/** Private-machine rule (no fail-safe): the cache scope a job runs under, or null when it runs as before. */
export function jobCacheScope(raw: unknown): string | null {
  return resolveJobCacheScope(raw, { sharedMachine: false }).scope;
}

/**
 * One warning line for a job that runs without cache reuse. Ids and the reason only: never the scope value, the
 * prompt, or anything from the messages.
 */
export function callerScopeNoReuseLog(opts: {
  jobId: string;
  fault: CallerScopeFault | null;
  runtime: string;
}): string {
  return JSON.stringify({
    event: "caller_scope_no_reuse",
    job_id: opts.jobId,
    reason: opts.fault ?? "missing",
    runtime: opts.runtime,
    note: "shared machine: no valid caller scope, so this job reuses no prompt cache and leaves none reusable",
  });
}

/** A fresh salt nobody else holds (vLLM / SGLang): the request matches no cached block and no later request matches its blocks. */
export function noReuseCacheSalt(): string {
  return `cs1:nr-${randomBytes(16).toString("hex")}`;
}

export type SlotScopePlan = {
  /** The slot holds KV of another scope (or of unknown origin): erase it before this request. */
  erase: boolean;
  /** Scope that last wrote the slot; null when unknown. */
  previous: string | null;
};

/** May a request of `scope` reuse what slot `slotId` holds? A null scope (scoped mode off) always may. */
export function planSlotForScope(slotId: number, scope: string | null): SlotScopePlan {
  const previous = slotKvScope.get(slotId) ?? null;
  if (scope == null) return { erase: false, previous };
  return { erase: previous !== scope, previous };
}

/**
 * Record who wrote the slot's KV. Called before inference: a cancelled or failed request still leaves its prefix.
 * A no-reuse job leaves the slot unknown, so nobody (not even another no-reuse job) is ever planned onto its KV.
 */
export function noteSlotKvScope(slotId: number, scope: string | null): void {
  if (scope === NO_REUSE_CALLER_SCOPE) {
    slotKvScope.delete(slotId);
    return;
  }
  slotKvScope.set(slotId, scope ?? LEGACY_KV);
}

/** The slot's KV is not known any more (an erase or a restore failed). The next scoped request erases it. */
export function forgetSlotKvScope(slotId: number): void {
  slotKvScope.delete(slotId);
}

/** Scope that last wrote the slot, if known. Slot scheduling uses it to keep a caller on its own warm slot. */
export function slotKvScopeOf(slotId: number): string | null {
  return slotKvScope.get(slotId) ?? null;
}

/**
 * `POST /slots/<id>?action=erase` on llama-server. Returns false on any failure; the caller then sends
 * `cache_prompt: false` so this request reuses nothing.
 */
export type SlotFetch = (url: string, init?: RequestInit) => Promise<Response>;

export async function eraseLlamaSlot(
  llamaUrl: string,
  slotId: number,
  fetchImpl: SlotFetch = fetch,
): Promise<{ ok: boolean; error?: string }> {
  try {
    const res = await fetchImpl(`${llamaUrl}/slots/${Math.max(0, Math.floor(slotId))}?action=erase`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      return { ok: false, error: `erase HTTP ${res.status}: ${text.slice(0, 160)}` };
    }
    return { ok: true };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Apply a slot plan before the request: erase when the slot holds another scope's KV. `failed` means the slot may
 * still hold it, and the request must go out with `cache_prompt: false`.
 */
export async function isolateSlotForScope(opts: {
  llamaUrl: string;
  slotId: number;
  plan: SlotScopePlan;
  fetchImpl?: SlotFetch;
}): Promise<{ erased: boolean; failed: boolean; error?: string }> {
  if (!opts.plan.erase) return { erased: false, failed: false };
  const r = await eraseLlamaSlot(opts.llamaUrl, opts.slotId, opts.fetchImpl);
  return { erased: r.ok, failed: !r.ok, ...(r.error ? { error: r.error } : {}) };
}

/**
 * Engines with their own cross-request prefix cache and no slot to erase take the scope as `cache_salt`: vLLM and
 * SGLang mix it into the prefix-cache block hashes (requests with different salts share nothing), and the Manthan MLX
 * server folds it into its snapshot fingerprint. Null scope: no field, body unchanged.
 */
export function cacheSaltField(scope: string | null): { cache_salt?: string } {
  return scope ? { cache_salt: scope } : {};
}

/** The engine a job's request goes to, as far as cache isolation is concerned. */
export type CacheIsolationEngine = "llamacpp" | "mlx" | "vllm" | "sglang";

/**
 * The cache fields of one inference request (`cache_prompt`, `cache_salt`), per engine:
 * - llama.cpp slots: isolation is the slot erase; `cache_prompt` is off when the erase failed or the job may reuse
 *   nothing. Never a salt (llama-server has no such field).
 * - vLLM, SGLang: the caller scope as `cache_salt` (prefix-cache namespace in both engines; verified from source at the
 *   pinned versions); a no-reuse job gets a fresh random salt.
 * - MLX (Manthan server): the salt is part of the snapshot fingerprint; a no-reuse job also sends `cache_prompt: false`,
 *   so no snapshot is restored or saved.
 * `cachePrompt` is the job's own value (undefined = engine default, on).
 */
export function engineCacheRequest(opts: {
  engine: CacheIsolationEngine;
  decision: JobCacheDecision;
  cachePrompt: boolean | undefined;
  slotIsolationFailed: boolean;
  salt?: () => string;
}): { cachePrompt: boolean | undefined; cacheSalt: string | undefined } {
  const { decision } = opts;
  if (opts.engine === "llamacpp") {
    return {
      cachePrompt: opts.slotIsolationFailed || decision.noReuse ? false : opts.cachePrompt,
      cacheSalt: undefined,
    };
  }
  if (decision.noReuse) {
    return { cachePrompt: false, cacheSalt: (opts.salt ?? noReuseCacheSalt)() };
  }
  return { cachePrompt: opts.cachePrompt, cacheSalt: decision.scope ?? undefined };
}
