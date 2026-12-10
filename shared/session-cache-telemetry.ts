/**
 * P0 session/cache telemetry - one shape for logs + usage.
 * Prefer llama cache_n over Manthan LCP. Always pair reuse_pct with fresh_tokens.
 */

export type SessionCacheTelemetry = {
  event: "session_cache_telemetry";
  job_id: string | null;
  session_id: string | null;
  /** Client-sent history size (estimate) before Manthan canonicalize. */
  prompt_tokens_total: number | null;
  /** Canonical prompt Manthan sent / llama prompt_n. */
  prompt_tokens_canonical: number | null;
  /** Stable system/tools base - filled when known; null until measured. */
  stable_base_tokens: number | null;
  /** Recent raw tool window - null until P1/P2. */
  recent_raw_tokens: number | null;
  /** Compacted/summarized state - null until P2. */
  compacted_state_tokens: number | null;
  /** Actual llama timings.cache_n (capped to prompt). */
  cache_n: number | null;
  /** max(0, prompt - cache_n). */
  fresh_tokens: number | null;
  /** 0–100, from cache_n / prompt. Never use without fresh_tokens. */
  reuse_pct: number | null;
  /** Manthan LCP estimate - not a KV hit claim. */
  lcp_tokens: number | null;
  canonicalize_ms: number | null;
  tokenizer_ms: number | null;
  slot_lookup_ms: number | null;
  checkpoint_restore_ms: number | null;
  llama_prompt_ms: number | null;
  /** Best-effort; often unknown outside llama-server. */
  rpc_prepare_ms: number | null;
  first_decode_ms: number | null;
  ttft_ms: number | null;
  cache_generation: number | null;
  cache_branch_reset: boolean | null;
  affinity_hit: boolean | null;
  slot_id: number | null;
  base_prefix_hit: boolean | null;
  /** Conversation checkpoint hit - false/0 until P4. */
  conversation_checkpoint_hit: boolean | null;
  cancel_preserved_kv: number;
  cancel_erased_kv: number;
};

export function computeFreshTokens(
  promptTokens: number | null | undefined,
  cacheN: number | null | undefined,
): number | null {
  if (promptTokens == null || !Number.isFinite(promptTokens)) return null;
  if (cacheN == null || !Number.isFinite(cacheN)) return null;
  const prompt = Math.max(0, Math.floor(promptTokens));
  const cached = Math.max(0, Math.min(prompt, Math.floor(cacheN)));
  return Math.max(0, prompt - cached);
}

/** Percent 0–100, one decimal. */
export function computeReusePct(
  promptTokens: number | null | undefined,
  cacheN: number | null | undefined,
): number | null {
  if (promptTokens == null || !Number.isFinite(promptTokens) || promptTokens <= 0) {
    return null;
  }
  if (cacheN == null || !Number.isFinite(cacheN)) return null;
  const prompt = Math.max(0, Number(promptTokens));
  const cached = Math.max(0, Math.min(prompt, Number(cacheN)));
  return Math.round((cached / prompt) * 1000) / 10;
}

/** Process-local Stop/cancel KV outcome counters (agent). */
let cancelPreservedKv = 0;
let cancelErasedKv = 0;

export function recordCancelPreservedKv(n = 1): void {
  if (Number.isFinite(n) && n > 0) cancelPreservedKv += Math.floor(n);
}

export function recordCancelErasedKv(n = 1): void {
  if (Number.isFinite(n) && n > 0) cancelErasedKv += Math.floor(n);
}

export function getCancelKvCounters(): {
  cancel_preserved_kv: number;
  cancel_erased_kv: number;
} {
  return {
    cancel_preserved_kv: cancelPreservedKv,
    cancel_erased_kv: cancelErasedKv,
  };
}

/** Test helper. */
export function resetCancelKvCountersForTests(): void {
  cancelPreservedKv = 0;
  cancelErasedKv = 0;
}

export function buildSessionCacheTelemetry(
  partial: Omit<
    SessionCacheTelemetry,
    "event" | "cancel_preserved_kv" | "cancel_erased_kv" | "fresh_tokens" | "reuse_pct"
  > & {
    fresh_tokens?: number | null;
    reuse_pct?: number | null;
    cancel_preserved_kv?: number;
    cancel_erased_kv?: number;
  },
): SessionCacheTelemetry {
  const counters = getCancelKvCounters();
  const prompt = partial.prompt_tokens_canonical;
  const cacheN = partial.cache_n;
  return {
    event: "session_cache_telemetry",
    ...partial,
    fresh_tokens:
      partial.fresh_tokens !== undefined
        ? partial.fresh_tokens
        : computeFreshTokens(prompt, cacheN),
    reuse_pct:
      partial.reuse_pct !== undefined
        ? partial.reuse_pct
        : computeReusePct(prompt, cacheN),
    cancel_preserved_kv:
      partial.cancel_preserved_kv ?? counters.cancel_preserved_kv,
    cancel_erased_kv: partial.cancel_erased_kv ?? counters.cancel_erased_kv,
    conversation_checkpoint_hit: partial.conversation_checkpoint_hit ?? false,
    checkpoint_restore_ms: partial.checkpoint_restore_ms ?? 0,
    recent_raw_tokens: partial.recent_raw_tokens ?? null,
    compacted_state_tokens: partial.compacted_state_tokens ?? null,
  };
}
