/** Live prefill % from llama /slots + optional SSE `prompt_progress`. */

export type LlamaSlotPrefill = {
  n_prompt_tokens?: number;
  n_prompt_tokens_processed?: number;
  n_prompt_tokens_cache?: number;
  /** llama.cpp #25813 - fraction of full prompt done (0–1). */
  pp_progress?: number;
};

export type LlamaSsePromptProgress = {
  total?: number;
  processed?: number;
  cache?: number;
  time_ms?: number;
};

export type PrefillSnapshot = {
  prompt_tokens: number;
  prompt_tokens_processed: number;
  prompt_tokens_cached: number;
  percent: number;
};

function n(v: unknown): number {
  const x = Number(v);
  return Number.isFinite(x) && x > 0 ? Math.floor(x) : 0;
}

/**
 * llama /slots during chunked prefill often grows `n_prompt_tokens` with
 * n_batch (2048, 4096, …) and reports processed == that value → fake 100%.
 * Prefer SSE `prompt_progress.total`, else a pre-request expected size.
 */
export function resolvePrefillProgress(opts: {
  expectedTotal: number;
  slot?: LlamaSlotPrefill | null;
  sse?: LlamaSsePromptProgress | null;
}): PrefillSnapshot | null {
  const expected = Math.max(0, Math.floor(Number(opts.expectedTotal) || 0));
  const sse = opts.sse;
  if (sse && (n(sse.total) > 0 || n(sse.processed) > 0 || n(sse.cache) > 0)) {
    const processed = Math.max(n(sse.processed), n(sse.cache));
    // The server's total is the tokenized prompt. The char estimate runs
    // high on purpose for the /slots path and made a full hit read as 55%.
    const total = Math.max(n(sse.total) > 0 ? n(sse.total) : expected, processed);
    if (total <= 0) return null;
    const done = Math.min(processed, total);
    return {
      prompt_tokens: total,
      prompt_tokens_processed: done,
      prompt_tokens_cached: n(sse.cache),
      percent: Math.max(0, Math.min(100, Math.round((100 * done) / total))),
    };
  }

  const slot = opts.slot;
  if (!slot) {
    if (expected <= 0) return null;
    return {
      prompt_tokens: expected,
      prompt_tokens_processed: 0,
      prompt_tokens_cached: 0,
      percent: 0,
    };
  }

  const nPrompt = n(slot.n_prompt_tokens);
  const nProc = n(slot.n_prompt_tokens_processed);
  const nCache = n(slot.n_prompt_tokens_cache);
  const ingested = Math.max(nPrompt, nProc, nCache);
  const pp = Number(slot.pp_progress);

  let total = expected;
  let processed = ingested;

  if (Number.isFinite(pp) && pp >= 0 && pp <= 1.0001) {
    if (expected > 0) {
      processed = Math.max(ingested, Math.round(pp * expected));
      total = Math.max(expected, processed);
    } else if (nPrompt > nProc && nPrompt > 0) {
      total = nPrompt;
      processed = Math.max(nProc, nCache, Math.round(pp * nPrompt));
    } else if (ingested > 0) {
      total = ingested;
      processed = Math.max(0, Math.min(ingested, Math.round(pp * ingested)));
    }
  } else if (nPrompt > 0 && nProc > 0 && nProc < nPrompt) {
    // Classic slots: n_prompt_tokens = full prompt, processed climbs. The
    // server's count is the tokenized prompt; the char estimate runs high.
    total = nPrompt;
    processed = Math.max(nProc, nCache);
  } else {
    // Chunked ingest: n_prompt_tokens grows with n_batch.
    total = Math.max(expected, ingested);
    processed = ingested;
  }

  if (total <= 0 && processed <= 0) return null;
  total = Math.max(total, processed, 1);
  processed = Math.min(Math.max(processed, 0), total);
  return {
    prompt_tokens: total,
    prompt_tokens_processed: processed,
    prompt_tokens_cached: nCache,
    percent: Math.max(0, Math.min(100, Math.round((100 * processed) / total))),
  };
}
