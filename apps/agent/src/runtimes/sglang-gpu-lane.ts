/**
 * Single-flight SGLang GPU lane - one decode on the GPU at a time.
 * Holds the lane from acquire until SGLang is confirmed idle on release
 * (including abort after client cancel).
 */

import {
  abortSglangRequest,
  abortSglangStopAll,
  sglangRidForJob,
} from "./sglang-abort";

type Waiter = {
  jobId: string;
  resolve: () => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  onWait?: () => void;
};

let holderJobId: string | null = null;
let holderSince = 0;
let lastActivityAt = 0;
const waiters: Waiter[] = [];
let watchdogTimer: ReturnType<typeof setInterval> | null = null;
let watchdogLlamaUrl = "";

function stallMs(): number {
  return Math.max(
    30_000,
    Number(process.env.SGLANG_GPU_STALL_MS || 90_000) || 90_000,
  );
}

function waitPollMs(): number {
  return Math.max(200, Number(process.env.SGLANG_GPU_WAIT_POLL_MS || 500) || 500);
}

function stopAllOnStall(): boolean {
  const raw = (process.env.SGLANG_GPU_STALL_STOP_ALL || "1").trim().toLowerCase();
  return raw !== "0" && raw !== "off" && raw !== "false";
}

function stopAllOnFailedAbort(): boolean {
  const raw = (process.env.SGLANG_GPU_ABORT_STOP_ALL || "1").trim().toLowerCase();
  return raw !== "0" && raw !== "off" && raw !== "false";
}

function abortWaitMs(): number {
  return Math.max(100, Number(process.env.SGLANG_GPU_RELEASE_WAIT_MS || 250) || 250);
}

function drainWaiters() {
  while (waiters.length > 0 && !holderJobId) {
    const next = waiters.shift()!;
    if (next.signal?.aborted) {
      next.reject(new Error("Generation stopped."));
      continue;
    }
    holderJobId = next.jobId;
    holderSince = Date.now();
    lastActivityAt = holderSince;
    next.resolve();
  }
}

export function sglangGpuLaneHolder(): string | null {
  return holderJobId;
}

export function sglangGpuLaneOccupied(): boolean {
  return holderJobId != null;
}

export function touchSglangGpuLaneActivity(jobId: string | undefined): void {
  if (!jobId || holderJobId !== jobId) return;
  lastActivityAt = Date.now();
}

export function acquireSglangGpuLane(
  jobId: string,
  signal?: AbortSignal,
  onWait?: () => void,
): Promise<void> {
  const trimmed = jobId.trim();
  if (!trimmed) return Promise.resolve();
  if (signal?.aborted) {
    return Promise.reject(new Error("Generation stopped."));
  }
  if (holderJobId === trimmed) {
    touchSglangGpuLaneActivity(trimmed);
    return Promise.resolve();
  }
  if (!holderJobId) {
    holderJobId = trimmed;
    holderSince = Date.now();
    lastActivityAt = holderSince;
    return Promise.resolve();
  }

  return new Promise<void>((resolve, reject) => {
    const waiter: Waiter = { jobId: trimmed, resolve, reject, signal, onWait };
    const onAbort = () => {
      const idx = waiters.indexOf(waiter);
      if (idx >= 0) waiters.splice(idx, 1);
      reject(new Error("Generation stopped."));
    };
    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }
    waiters.push(waiter);
    onWait?.();

    const poll = setInterval(() => {
      if (signal?.aborted) {
        clearInterval(poll);
        onAbort();
        return;
      }
      if (waiters[0] === waiter) onWait?.();
    }, waitPollMs());

    const origResolve = resolve;
    waiter.resolve = () => {
      clearInterval(poll);
      signal?.removeEventListener("abort", onAbort);
      origResolve();
    };
    waiter.reject = (err) => {
      clearInterval(poll);
      signal?.removeEventListener("abort", onAbort);
      reject(err);
    };
  });
}

async function confirmSglangReleased(
  baseUrl: string,
  jobId: string,
  aborted: boolean,
): Promise<void> {
  if (!baseUrl.trim()) return;
  const rid = sglangRidForJob(jobId);
  if (aborted) {
    const result = await abortSglangRequest(baseUrl, rid);
    if (!result.ok && stopAllOnFailedAbort()) {
      await abortSglangStopAll(baseUrl);
    }
    await new Promise((r) => setTimeout(r, abortWaitMs()));
    return;
  }
  // Successful stream end - brief yield so SGLang can retire the rid before
  // the next lane holder opens a new /v1/chat/completions.
  await new Promise((r) => setTimeout(r, abortWaitMs()));
}

export async function releaseSglangGpuLane(
  jobId: string,
  opts?: { llamaUrl?: string; aborted?: boolean },
): Promise<void> {
  const trimmed = jobId.trim();
  if (!trimmed || holderJobId !== trimmed) return;
  try {
    await confirmSglangReleased(
      opts?.llamaUrl || watchdogLlamaUrl,
      trimmed,
      opts?.aborted === true,
    );
  } finally {
    holderJobId = null;
    holderSince = 0;
    lastActivityAt = 0;
    drainWaiters();
  }
}

async function onGpuStall(): Promise<void> {
  const jobId = holderJobId;
  const baseUrl = watchdogLlamaUrl;
  if (!jobId || !baseUrl) return;
  const idleFor = Date.now() - lastActivityAt;
  console.warn(
    JSON.stringify({
      event: "sglang_gpu_stall",
      job_id: jobId,
      idle_ms: idleFor,
      holder_ms: Date.now() - holderSince,
      waiters: waiters.length,
    }),
  );
  const rid = sglangRidForJob(jobId);
  const aborted = await abortSglangRequest(baseUrl, rid);
  if (!aborted.ok && stopAllOnStall()) {
    await abortSglangStopAll(baseUrl);
  }
  await releaseSglangGpuLane(jobId, { llamaUrl: baseUrl, aborted: true });
}

export function startSglangGpuLaneWatchdog(llamaUrl: string): void {
  watchdogLlamaUrl = llamaUrl.replace(/\/$/, "");
  if (watchdogTimer) return;
  const tickMs = Math.max(
    5_000,
    Number(process.env.SGLANG_GPU_WATCHDOG_MS || 15_000) || 15_000,
  );
  watchdogTimer = setInterval(() => {
    if (!holderJobId) return;
    const idleFor = Date.now() - lastActivityAt;
    if (idleFor < stallMs()) return;
    void onGpuStall();
  }, tickMs);
  if (typeof watchdogTimer === "object" && "unref" in watchdogTimer) {
    watchdogTimer.unref();
  }
}

export function stopSglangGpuLaneWatchdog(): void {
  if (watchdogTimer) clearInterval(watchdogTimer);
  watchdogTimer = null;
}

/** Test-only reset. */
export function resetSglangGpuLaneForTests(): void {
  holderJobId = null;
  holderSince = 0;
  lastActivityAt = 0;
  waiters.length = 0;
}
