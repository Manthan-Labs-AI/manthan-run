/**
 * Local admission and event routing for the agent's job path.
 *
 * The cloud pool admits a job before it assigns it. Locally nothing does, and the agent's job
 * handler supersedes the running job when a second one arrives on a single slot. Coding clients
 * send requests in parallel (title, small model, subagents), so the local front admits at most
 * `parallelSlots()` jobs and holds the rest in a FIFO queue.
 *
 * The broker is also the local transport: the agent sends its job events here and each event is
 * routed to the sink of the request that owns the job id.
 *
 * Guarantees:
 * - A sink receives exactly one terminal event (`job_result` or `job_failed`), and `submit`
 *   resolves right after it. Events for a job id the broker does not hold are dropped.
 * - `send` never throws, whatever the frame or the sink does.
 * - Abort while queued: the job is removed and never started; the sink gets
 *   `job_failed` "Generation stopped.".
 * - Abort while running: `cancelJob(id)` is called once and the broker keeps the slot until the
 *   agent's own terminal event arrives. If none arrives within `cancelFallbackMs` (default 15 s:
 *   the agent's cancel path aborts the engine request at once and its slot calls time out at
 *   2 to 3 s each), the broker reports `job_failed` "Generation stopped." itself and frees the
 *   slot, so a lost event cannot hold a slot for ever.
 * - `handleJob` rejecting, or returning without a terminal event (bounded by `settleGraceMs`,
 *   default 1 s; the agent sends its terminal event before it returns), frees the slot with a
 *   `job_failed`.
 */
import {
  isJobEvent,
  isTerminalJobEvent,
  type AgentJob,
  type JobEvent,
} from "../../../shared/agent-job";
import type { AgentOutboundFrame, AgentTransport } from "./job-transport";

/** The agent's own wording for a cancelled job; clients and the wire layer key on it. */
export const JOB_STOPPED_MESSAGE = "Generation stopped.";

export const DEFAULT_LOCAL_MAX_QUEUED = 16;
export const DEFAULT_CANCEL_FALLBACK_MS = 15_000;
export const DEFAULT_SETTLE_GRACE_MS = 1_000;
export const DEFAULT_QUEUE_RETRY_AFTER_SECONDS = 5;

/** The queue is full. The HTTP layer answers 429 with `retry-after: retryAfterSeconds`. */
export class LocalQueueFullError extends Error {
  readonly code = "local_queue_full" as const;
  readonly status = 429 as const;
  readonly retryAfterSeconds: number;
  constructor(queued: number, retryAfterSeconds: number) {
    super(`The local model is busy and ${queued} requests are already waiting. Retry shortly.`);
    this.name = "LocalQueueFullError";
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

/** A job with this id is already queued or running. The HTTP layer answers 409. */
export class LocalDuplicateJobError extends Error {
  readonly code = "local_duplicate_job" as const;
  readonly status = 409 as const;
  constructor(jobId: string) {
    super(`A job with id ${jobId} is already queued or running.`);
    this.name = "LocalDuplicateJobError";
  }
}

export interface JobSink {
  /** Called for every event of the job, in order. The last one is `job_result` or `job_failed`. */
  onEvent(ev: JobEvent): void;
}

export interface LocalBrokerStats {
  active: number;
  queued: number;
  slots: number;
}

export interface LocalBroker extends AgentTransport {
  readonly kind: "local";
  /**
   * Run `job` when a slot is free. Resolves after the sink received the terminal event.
   * Rejects with LocalQueueFullError or LocalDuplicateJobError, before any event is sent.
   */
  submit(job: AgentJob, sink: JobSink, signal: AbortSignal): Promise<void>;
  stats(): LocalBrokerStats;
}

export interface LocalBrokerDeps {
  /** The agent's job handler. It reports through the installed transport, which is this broker. */
  handleJob(job: AgentJob): Promise<void>;
  /** The agent's cancel path for a running job. */
  cancelJob(jobId: string): void;
  /** Jobs the engine runs at once (the agent's effective parallel slots). Read at each admission. */
  parallelSlots(): number;
  /** Jobs that may wait. Default 16; one more is refused with LocalQueueFullError. */
  maxQueued?: number;
  /** How long a cancelled running job may take to report its terminal event. Default 15 s. */
  cancelFallbackMs?: number;
  /** How long after `handleJob` returns a terminal event is still awaited. Default 1 s. */
  settleGraceMs?: number;
  /** `retry-after` seconds carried by LocalQueueFullError. Default 5. */
  queueRetryAfterSeconds?: number;
}

type Entry = {
  job: AgentJob;
  sink: JobSink;
  signal: AbortSignal;
  resolve: () => void;
  state: "queued" | "running" | "done";
  cancelRequested: boolean;
  onAbort: () => void;
  timer: ReturnType<typeof setTimeout> | null;
};

export function createLocalBroker(deps: LocalBrokerDeps): LocalBroker {
  const maxQueued = Math.max(0, Math.floor(deps.maxQueued ?? DEFAULT_LOCAL_MAX_QUEUED));
  const cancelFallbackMs = Math.max(0, deps.cancelFallbackMs ?? DEFAULT_CANCEL_FALLBACK_MS);
  const settleGraceMs = Math.max(0, deps.settleGraceMs ?? DEFAULT_SETTLE_GRACE_MS);
  const retryAfter = Math.max(1, Math.floor(deps.queueRetryAfterSeconds ?? DEFAULT_QUEUE_RETRY_AFTER_SECONDS));

  const active = new Map<string, Entry>();
  const queue: Entry[] = [];

  const slots = (): number => {
    let n = 1;
    try {
      n = Math.floor(Number(deps.parallelSlots()));
    } catch {
      n = 1;
    }
    return Number.isFinite(n) && n >= 1 ? n : 1;
  };

  const deliver = (entry: Entry, ev: JobEvent): void => {
    try {
      entry.sink.onEvent(ev);
    } catch {
      // A sink that throws must not break the agent's job path or another request.
    }
  };

  const clearTimer = (entry: Entry): void => {
    if (entry.timer != null) {
      clearTimeout(entry.timer);
      entry.timer = null;
    }
  };

  /** Deliver the terminal event, release the slot, resolve `submit`, admit the next job. */
  const finish = (entry: Entry, terminal: JobEvent): void => {
    if (entry.state === "done") return;
    const wasRunning = entry.state === "running";
    entry.state = "done";
    clearTimer(entry);
    entry.signal.removeEventListener("abort", entry.onAbort);
    if (wasRunning && active.get(entry.job.id) === entry) active.delete(entry.job.id);
    deliver(entry, terminal);
    entry.resolve();
    pump();
  };

  const failed = (entry: Entry, error: string): JobEvent => ({
    type: "job_failed",
    jobId: entry.job.id,
    error,
  });

  const start = (entry: Entry): void => {
    entry.state = "running";
    active.set(entry.job.id, entry);
    let run: Promise<void>;
    try {
      run = Promise.resolve(deps.handleJob(entry.job));
    } catch (err) {
      run = Promise.reject(err);
    }
    run.then(
      () => {
        if (entry.state !== "running") return;
        // The agent sends its terminal event before it returns. If it did not, wait briefly,
        // then free the slot; a cancel already in flight keeps its own (longer) bound.
        if (entry.timer != null) return;
        entry.timer = setTimeout(() => {
          entry.timer = null;
          finish(
            entry,
            failed(entry, entry.cancelRequested ? JOB_STOPPED_MESSAGE : "The engine ended this request without a result."),
          );
        }, settleGraceMs);
      },
      (err: unknown) => {
        if (entry.state !== "running") return;
        const message = err instanceof Error && err.message ? err.message : String(err || "inference failed");
        finish(entry, failed(entry, entry.cancelRequested ? JOB_STOPPED_MESSAGE : message));
      },
    );
  };

  function pump(): void {
    while (queue.length > 0 && active.size < slots()) {
      const next = queue.shift()!;
      if (next.state !== "queued") continue;
      start(next);
    }
  }

  const abortEntry = (entry: Entry): void => {
    if (entry.state === "queued") {
      const at = queue.indexOf(entry);
      if (at >= 0) queue.splice(at, 1);
      finish(entry, failed(entry, JOB_STOPPED_MESSAGE));
      return;
    }
    if (entry.state !== "running" || entry.cancelRequested) return;
    entry.cancelRequested = true;
    try {
      deps.cancelJob(entry.job.id);
    } catch {
      // The fallback below still frees the slot.
    }
    clearTimer(entry);
    entry.timer = setTimeout(() => {
      entry.timer = null;
      finish(entry, failed(entry, JOB_STOPPED_MESSAGE));
    }, cancelFallbackMs);
  };

  const submit = (job: AgentJob, sink: JobSink, signal: AbortSignal): Promise<void> => {
    if (active.has(job.id) || queue.some((e) => e.job.id === job.id)) {
      return Promise.reject(new LocalDuplicateJobError(job.id));
    }
    const hasSlot = active.size < slots() && queue.length === 0;
    if (!hasSlot && !signal.aborted && queue.length >= maxQueued) {
      return Promise.reject(new LocalQueueFullError(queue.length, retryAfter));
    }
    return new Promise<void>((resolve) => {
      const entry: Entry = {
        job,
        sink,
        signal,
        resolve,
        state: "queued",
        cancelRequested: false,
        onAbort: () => abortEntry(entry),
        timer: null,
      };
      if (signal.aborted) {
        // The client left before admission: nothing starts.
        finish(entry, failed(entry, JOB_STOPPED_MESSAGE));
        return;
      }
      signal.addEventListener("abort", entry.onAbort, { once: true });
      if (hasSlot) {
        start(entry);
        return;
      }
      queue.push(entry);
      deliver(entry, { type: "job_progress", jobId: job.id, stage: "queue", at: Date.now() });
    });
  };

  const send = (msg: AgentOutboundFrame): void => {
    try {
      if (!isJobEvent(msg)) return; // heartbeat, hello and control frames have no local reader
      const entry = active.get(msg.jobId);
      if (!entry || entry.state !== "running") return;
      if (isTerminalJobEvent(msg)) {
        finish(entry, msg);
        return;
      }
      deliver(entry, msg);
    } catch {
      // never throws
    }
  };

  return {
    kind: "local",
    send,
    isLive: () => true,
    submit,
    stats: () => ({ active: active.size, queued: queue.length, slots: slots() }),
  };
}
