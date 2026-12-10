import { describe, expect, test } from "bun:test";
import { resolvePrefillProgress } from "./prefill-progress";

describe("resolvePrefillProgress", () => {
  test("n_batch slot snapshots use expected total, not 2048/2048", () => {
    const a = resolvePrefillProgress({
      expectedTotal: 12000,
      slot: {
        n_prompt_tokens: 2048,
        n_prompt_tokens_processed: 2048,
        n_prompt_tokens_cache: 100,
      },
    });
    expect(a).toEqual({
      prompt_tokens: 12000,
      prompt_tokens_processed: 2048,
      prompt_tokens_cached: 100,
      percent: 17,
    });

    const b = resolvePrefillProgress({
      expectedTotal: 12000,
      slot: {
        n_prompt_tokens: 4096,
        n_prompt_tokens_processed: 4096,
        n_prompt_tokens_cache: 100,
      },
    });
    expect(b?.prompt_tokens).toBe(12000);
    expect(b?.prompt_tokens_processed).toBe(4096);
    expect(b?.percent).toBe(34);
  });

  test("classic slots: n_prompt_tokens is full size", () => {
    const s = resolvePrefillProgress({
      expectedTotal: 10000,
      slot: {
        n_prompt_tokens: 11800,
        n_prompt_tokens_processed: 2048,
        n_prompt_tokens_cache: 400,
      },
    });
    expect(s?.prompt_tokens).toBe(11800);
    expect(s?.prompt_tokens_processed).toBe(2048);
    expect(s?.percent).toBe(17);
  });

  test("SSE prompt_progress is authoritative", () => {
    const s = resolvePrefillProgress({
      expectedTotal: 8000,
      slot: {
        n_prompt_tokens: 2048,
        n_prompt_tokens_processed: 2048,
      },
      sse: { total: 10500, processed: 2048, cache: 50 },
    });
    expect(s).toEqual({
      prompt_tokens: 10500,
      prompt_tokens_processed: 2048,
      prompt_tokens_cached: 50,
      percent: 20,
    });
  });

  test("SSE total beats a high char estimate so cache hit reads true", () => {
    const s = resolvePrefillProgress({
      expectedTotal: 62000,
      sse: { total: 33500, processed: 33445, cache: 33445 },
    });
    expect(s).toEqual({
      prompt_tokens: 33500,
      prompt_tokens_processed: 33445,
      prompt_tokens_cached: 33445,
      percent: 100,
    });
  });

  test("classic slot poll reports the server's prompt size, not the estimate", () => {
    const s = resolvePrefillProgress({
      expectedTotal: 55174,
      slot: {
        n_prompt_tokens: 33140,
        n_prompt_tokens_processed: 9942,
        n_prompt_tokens_cache: 0,
      },
    });
    expect(s).toEqual({
      prompt_tokens: 33140,
      prompt_tokens_processed: 9942,
      prompt_tokens_cached: 0,
      percent: 30,
    });
  });

  test("pp_progress fraction uses expected total", () => {
    const s = resolvePrefillProgress({
      expectedTotal: 8000,
      slot: {
        n_prompt_tokens: 2048,
        n_prompt_tokens_processed: 2048,
        pp_progress: 0.25,
      },
    });
    expect(s?.prompt_tokens).toBe(8000);
    expect(s?.prompt_tokens_processed).toBe(2048);
    expect(s?.percent).toBe(26);
  });

  test("no slot yet → 0 / expected", () => {
    expect(resolvePrefillProgress({ expectedTotal: 9000 })).toEqual({
      prompt_tokens: 9000,
      prompt_tokens_processed: 0,
      prompt_tokens_cached: 0,
      percent: 0,
    });
  });
});
