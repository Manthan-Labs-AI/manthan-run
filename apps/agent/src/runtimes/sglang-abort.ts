/**
 * SGLang cancel: closing the HTTP stream often leaves a zombie decode on the GPU
 * (--max-running-requests 1 blocks the next client). Use a stable rid + /abort_request.
 *
 * SGLang 0.5.18 regression (issues #36333 / #36876): if the HTTP stream is torn
 * down first, TokenizerManager deletes rid_to_state and /abort_request(rid)
 * becomes a no-op while the scheduler keeps decoding. Call abort endpoints
 * BEFORE aborting the fetch, and fall back to abort_all / stop_all.
 */

/** OpenAI body field - SGLang uses this as the scheduler request id. */
export function sglangRidForJob(jobId: string): string {
  return jobId.trim();
}

export function attachSglangRequestRid(
  body: Record<string, unknown>,
  jobId: string | undefined,
): void {
  if (!jobId?.trim()) return;
  body.rid = sglangRidForJob(jobId);
}

export function sglangAbortEnabled(): boolean {
  const raw = (process.env.SGLANG_ABORT_ON_CANCEL || "1").trim().toLowerCase();
  return raw !== "0" && raw !== "off" && raw !== "false" && raw !== "no";
}

/** Default on: after rid abort, also abort_all (needed on buggy 0.5.18). */
export function sglangAbortAllOnCancel(): boolean {
  const raw = (process.env.SGLANG_ABORT_ALL_ON_CANCEL || "1").trim().toLowerCase();
  return raw !== "0" && raw !== "off" && raw !== "false" && raw !== "no";
}

function abortUrl(baseUrl: string, path: string): string {
  return `${baseUrl.replace(/\/$/, "")}${path}`;
}

/** Best-effort stop of one in-flight SGLang generation. */
export async function abortSglangRequest(
  baseUrl: string,
  rid: string,
): Promise<{ ok: boolean; status?: number }> {
  if (!sglangAbortEnabled()) return { ok: false };
  const trimmed = rid.trim();
  if (!trimmed) return { ok: false };
  try {
    const res = await fetch(abortUrl(baseUrl, "/abort_request"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rid: trimmed }),
      signal: AbortSignal.timeout(
        Math.max(500, Number(process.env.SGLANG_ABORT_TIMEOUT_MS || 3000) || 3000),
      ),
    });
    return { ok: res.ok, status: res.status };
  } catch {
    return { ok: false };
  }
}

/** Nuclear option - clears running + queued SGLang work. */
export async function abortSglangStopAll(baseUrl: string): Promise<boolean> {
  try {
    const res = await fetch(abortUrl(baseUrl, "/stop_all"), {
      method: "POST",
      headers: { "Content-Length": "0" },
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok) return true;
  } catch {
    /* fall through */
  }
  try {
    const res = await fetch(abortUrl(baseUrl, "/abort_request"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ abort_all: true }),
      signal: AbortSignal.timeout(5000),
    });
    return res.ok;
  } catch {
    return false;
  }
}

/**
 * Cancel in-flight SGLang work for a job.
 * Prefer rid abort first (while tokenizer state may still exist), then abort_all.
 */
export async function cancelSglangJob(
  baseUrl: string,
  rid: string,
): Promise<{ ridOk: boolean; ridStatus?: number; allOk: boolean }> {
  const ridResult = await abortSglangRequest(baseUrl, rid);
  let allOk = false;
  if (sglangAbortEnabled() && sglangAbortAllOnCancel()) {
    allOk = await abortSglangStopAll(baseUrl);
  }
  return {
    ridOk: ridResult.ok,
    ridStatus: ridResult.status,
    allOk,
  };
}
