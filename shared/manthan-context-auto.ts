/**
 * Recommended OpenCode / Laguna RPC context-cache defaults ("auto").
 *
 * MANTHAN_CONTEXT_CACHE_AUTO=auto|1 (default): enable research-backed bundle
 * when individual knobs are unset.
 * MANTHAN_CONTEXT_CACHE_AUTO=off|0: unset knobs stay off / zero.
 * Explicit env always wins over auto.
 */

export type ContextCacheMode = "auto" | "off";

export function resolveContextCacheMode(
  env: NodeJS.ProcessEnv = process.env,
): ContextCacheMode {
  const raw = (
    env.MANTHAN_CONTEXT_CACHE_AUTO ??
    env.MANTHAN_CONTEXT_CACHE_MODE ??
    "auto"
  )
    .trim()
    .toLowerCase();
  if (
    raw === "0" ||
    raw === "false" ||
    raw === "off" ||
    raw === "no" ||
    raw === "disabled"
  ) {
    return "off";
  }
  return "auto";
}

function envTruthy(raw: string): boolean {
  return /^(1|true|on|yes)$/i.test(raw.trim());
}

function envExplicit(raw: string | undefined): boolean {
  return raw != null && String(raw).trim() !== "";
}

/** P1 digests - auto default ON. */
export function toolContextEditingEnabled(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  const raw = env.MANTHAN_TOOL_CONTEXT_EDITING;
  if (envExplicit(raw)) return envTruthy(String(raw));
  return resolveContextCacheMode(env) === "auto";
}

/** P2 active budget - off by default (honor compact@% only). Set tokens to enable. */
export function resolveTargetActiveContextTokens(
  env: NodeJS.ProcessEnv = process.env,
): number {
  const raw = env.MANTHAN_TARGET_ACTIVE_CONTEXT_TOKENS;
  if (envExplicit(raw)) {
    const n = Number(raw);
    if (!Number.isFinite(n) || n <= 0) return 0;
    return n >= 4_000 ? Math.floor(n) : 0;
  }
  return 0;
}

/** Recent raw tool window - auto / default 8000. */
export function resolveRecentRawContextTokens(
  env: NodeJS.ProcessEnv = process.env,
): number {
  const n = Number(env.MANTHAN_RECENT_RAW_CONTEXT_TOKENS || "");
  if (Number.isFinite(n) && n >= 1_000) return Math.floor(n);
  return 8_000;
}

/**
 * P3: normal Stop preserves slot KV (abort generation; skip erase).
 * Auto default ON. Force-erase reasons still wipe.
 */
export function preserveSlotOnStopEnabled(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  const raw = env.MANTHAN_PRESERVE_SLOT_ON_STOP;
  if (envExplicit(raw)) return envTruthy(String(raw));
  return resolveContextCacheMode(env) === "auto";
}

/**
 * Reasons that must wipe KV even when preserve-on-stop is on.
 *
 * Note: `superseded_by` must NOT erase. On LLAMA_PARALLEL=1 the successor job
 * warms/reuses the same slot; a fire-and-forget erase was wiping that warm
 * before inference (OpenCode cancel→retry → cache_n=0 every New Chat).
 */
export function cancelReasonRequiresErase(reason: string): boolean {
  return /shard_detach|force_erase|model_reload|erase_required|abort_all|helper_gone|unload|replace_model/i.test(
    reason || "",
  );
}

/**
 * Laguna hybrid/sliding-window: --cache-reuse stays experimental.
 * Auto default 0; set LLAMA_CACHE_REUSE=256|512 to A/B.
 */
export function resolveCacheReuseDefault(
  env: NodeJS.ProcessEnv = process.env,
): number {
  const raw = env.LLAMA_CACHE_REUSE;
  if (envExplicit(raw)) {
    const n = Number(String(raw).trim());
    if (
      String(raw).trim() === "0" ||
      /^(off|false|no)$/i.test(String(raw).trim())
    ) {
      return 0;
    }
    if (Number.isFinite(n) && n >= 0) return Math.floor(n);
    return 0;
  }
  // Explicit unset: auto bundle prefers 0 for Laguna correctness.
  return 0;
}
