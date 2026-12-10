import { describe, expect, test, beforeEach } from "bun:test";
import {
  buildSessionCacheTelemetry,
  computeFreshTokens,
  computeReusePct,
  getCancelKvCounters,
  recordCancelErasedKv,
  recordCancelPreservedKv,
  resetCancelKvCountersForTests,
} from "./session-cache-telemetry";

describe("session-cache-telemetry", () => {
  beforeEach(() => resetCancelKvCountersForTests());

  test("fresh_tokens and reuse_pct pair (90% of 50k = 5k fresh)", () => {
    expect(computeFreshTokens(50_000, 45_000)).toBe(5_000);
    expect(computeReusePct(50_000, 45_000)).toBe(90);
  });

  test("caps cache_n to prompt", () => {
    expect(computeFreshTokens(1000, 5000)).toBe(0);
    expect(computeReusePct(1000, 5000)).toBe(100);
  });

  test("null when cache unknown", () => {
    expect(computeFreshTokens(1000, null)).toBeNull();
    expect(computeReusePct(1000, undefined)).toBeNull();
  });

  test("cancel counters and unified event", () => {
    recordCancelErasedKv(2);
    recordCancelPreservedKv(1);
    expect(getCancelKvCounters()).toEqual({
      cancel_preserved_kv: 1,
      cancel_erased_kv: 2,
    });
    const row = buildSessionCacheTelemetry({
      job_id: "j1",
      session_id: "s1",
      prompt_tokens_total: 60_000,
      prompt_tokens_canonical: 24_000,
      stable_base_tokens: 4000,
      recent_raw_tokens: null,
      compacted_state_tokens: null,
      cache_n: 20_000,
      lcp_tokens: 19_500,
      canonicalize_ms: 12,
      tokenizer_ms: null,
      slot_lookup_ms: 3,
      checkpoint_restore_ms: 0,
      llama_prompt_ms: 8000,
      rpc_prepare_ms: null,
      first_decode_ms: 40,
      ttft_ms: 8100,
      cache_generation: 2,
      cache_branch_reset: false,
      affinity_hit: true,
      slot_id: 0,
      base_prefix_hit: true,
      conversation_checkpoint_hit: false,
    });
    expect(row.event).toBe("session_cache_telemetry");
    expect(row.fresh_tokens).toBe(4_000);
    expect(row.reuse_pct).toBe(83.3);
    expect(row.cancel_erased_kv).toBe(2);
    expect(row.cancel_preserved_kv).toBe(1);
  });
});
