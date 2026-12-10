import { describe, expect, test } from "bun:test";
import type { AgentJob, JobEvent } from "../../../shared/agent-job";
import {
  JOB_STOPPED_MESSAGE,
  LocalDuplicateJobError,
  LocalQueueFullError,
  createLocalBroker,
  type LocalBroker,
} from "./local-broker";

const job = (id: string): AgentJob => ({ id, messages: [{ role: "user", content: id }] });

function collector() {
  const events: JobEvent[] = [];
  return { events, sink: { onEvent: (ev: JobEvent) => void events.push(ev) } };
}

const result = (jobId: string, content = "ok"): JobEvent => ({
  type: "job_result",
  jobId,
  content,
  finish_reason: "stop",
  stop_sequence: null,
});

/**
 * A scripted agent: `handleJob` records the start and stays pending until the test completes it,
 * the way the real handler stays in flight while the engine streams.
 */
function harness(opts: { slots?: number; maxQueued?: number; cancelFallbackMs?: number; settleGraceMs?: number } = {}) {
  const started: string[] = [];
  const cancelled: string[] = [];
  const pending = new Map<string, { resolve: () => void; reject: (e: unknown) => void }>();
  let slots = opts.slots ?? 1;
  const broker: LocalBroker = createLocalBroker({
    handleJob: (j) =>
      new Promise<void>((resolve, reject) => {
        started.push(j.id);
        pending.set(j.id, { resolve, reject });
      }),
    cancelJob: (id) => void cancelled.push(id),
    parallelSlots: () => slots,
    maxQueued: opts.maxQueued,
    cancelFallbackMs: opts.cancelFallbackMs,
    settleGraceMs: opts.settleGraceMs,
  });
  return {
    broker,
    started,
    cancelled,
    setSlots: (n: number) => void (slots = n),
    /** The agent finishes the job: terminal event first, then the handler returns. */
    complete(id: string, ev: JobEvent = result(id)) {
      broker.send(ev);
      pending.get(id)?.resolve();
    },
    reject(id: string, err: unknown) {
      pending.get(id)?.reject(err);
    },
    returnWithoutEvent(id: string) {
      pending.get(id)?.resolve();
    },
  };
}

const never = new AbortController().signal;
const tick = () => new Promise<void>((r) => setTimeout(r, 0));

describe("local broker admission", () => {
  test("is the local transport", () => {
    const h = harness();
    expect(h.broker.kind).toBe("local");
    expect(h.broker.isLive()).toBe(true);
    expect(h.broker.stats()).toEqual({ active: 0, queued: 0, slots: 1 });
  });

  test("two submits on one slot run one at a time, in order, and both complete", async () => {
    const h = harness({ slots: 1 });
    const a = collector();
    const b = collector();
    const order: string[] = [];
    const pa = h.broker.submit(job("a"), a.sink, never).then(() => order.push("a"));
    const pb = h.broker.submit(job("b"), b.sink, never).then(() => order.push("b"));
    expect(h.started).toEqual(["a"]);
    expect(h.broker.stats()).toEqual({ active: 1, queued: 1, slots: 1 });
    // The waiting request is told it is queued, so the HTTP layer can keep the client alive.
    expect(b.events).toEqual([expect.objectContaining({ type: "job_progress", jobId: "b", stage: "queue" })]);

    h.broker.send({ type: "job_token", jobId: "a", at: 1, delta: { content: "hi" } });
    h.complete("a");
    await pa;
    expect(h.started).toEqual(["a", "b"]);
    expect(a.events.map((e) => e.type)).toEqual(["job_token", "job_result"]);

    h.complete("b", result("b", "second"));
    await pb;
    expect(order).toEqual(["a", "b"]);
    expect(b.events.at(-1)).toEqual(result("b", "second"));
    expect(h.cancelled).toEqual([]);
    expect(h.broker.stats()).toEqual({ active: 0, queued: 0, slots: 1 });
  });

  test("FIFO order holds across several queued jobs", async () => {
    const h = harness({ slots: 1 });
    const ps = ["a", "b", "c", "d"].map((id) => h.broker.submit(job(id), collector().sink, never));
    for (const id of ["a", "b", "c", "d"]) {
      expect(h.started.at(-1)).toBe(id);
      h.complete(id);
      await tick();
    }
    await Promise.all(ps);
    expect(h.started).toEqual(["a", "b", "c", "d"]);
  });

  test("admits up to parallelSlots at once, and a later submit never jumps the queue", async () => {
    const h = harness({ slots: 2 });
    const ps = ["a", "b", "c"].map((id) => h.broker.submit(job(id), collector().sink, never));
    expect(h.started).toEqual(["a", "b"]);
    expect(h.broker.stats()).toEqual({ active: 2, queued: 1, slots: 2 });
    h.complete("b");
    await tick();
    expect(h.started).toEqual(["a", "b", "c"]);
    h.complete("a");
    h.complete("c");
    await Promise.all(ps);
  });

  test("queue overflow rejects with a typed 429 error and sends no event", async () => {
    const h = harness({ slots: 1, maxQueued: 2 });
    const ps = ["a", "b", "c"].map((id) => h.broker.submit(job(id), collector().sink, never));
    const over = collector();
    let err: unknown;
    await h.broker.submit(job("d"), over.sink, never).catch((e) => (err = e));
    expect(err).toBeInstanceOf(LocalQueueFullError);
    const e = err as LocalQueueFullError;
    expect(e.status).toBe(429);
    expect(e.code).toBe("local_queue_full");
    expect(e.retryAfterSeconds).toBeGreaterThan(0);
    expect(over.events).toEqual([]);
    expect(h.broker.stats().queued).toBe(2);
    for (const id of ["a", "b", "c"]) {
      h.complete(id);
      await tick();
    }
    await Promise.all(ps);
  });

  test("the default queue bound is 16", async () => {
    const h = harness({ slots: 1 });
    const ps: Promise<void>[] = [];
    for (let i = 0; i < 17; i++) ps.push(h.broker.submit(job(`j${i}`), collector().sink, never));
    expect(h.broker.stats()).toEqual({ active: 1, queued: 16, slots: 1 });
    await expect(h.broker.submit(job("extra"), collector().sink, never)).rejects.toBeInstanceOf(LocalQueueFullError);
    for (let i = 0; i < 17; i++) {
      h.complete(`j${i}`);
      await tick();
    }
    await Promise.all(ps);
  });

  test("a duplicate job id is refused", async () => {
    const h = harness();
    const p = h.broker.submit(job("a"), collector().sink, never);
    await expect(h.broker.submit(job("a"), collector().sink, never)).rejects.toBeInstanceOf(LocalDuplicateJobError);
    h.complete("a");
    await p;
  });
});

describe("local broker cancellation", () => {
  test("abort of a queued job removes it without starting it", async () => {
    const h = harness({ slots: 1 });
    const pa = h.broker.submit(job("a"), collector().sink, never);
    const ac = new AbortController();
    const b = collector();
    const pb = h.broker.submit(job("b"), b.sink, ac.signal);
    const pc = h.broker.submit(job("c"), collector().sink, never);
    ac.abort();
    await pb;
    expect(b.events.at(-1)).toEqual({ type: "job_failed", jobId: "b", error: JOB_STOPPED_MESSAGE });
    expect(h.cancelled).toEqual([]);
    expect(h.broker.stats()).toEqual({ active: 1, queued: 1, slots: 1 });
    h.complete("a");
    await pa;
    expect(h.started).toEqual(["a", "c"]);
    h.complete("c");
    await pc;
  });

  test("a signal already aborted at submit never starts the job", async () => {
    const h = harness();
    const ac = new AbortController();
    ac.abort();
    const c = collector();
    await h.broker.submit(job("a"), c.sink, ac.signal);
    expect(h.started).toEqual([]);
    expect(c.events).toEqual([{ type: "job_failed", jobId: "a", error: JOB_STOPPED_MESSAGE }]);
  });

  test("abort of a running job calls cancelJob once and waits for the agent's terminal event", async () => {
    const h = harness({ slots: 1 });
    const ac = new AbortController();
    const a = collector();
    let resolved = false;
    const pa = h.broker.submit(job("a"), a.sink, ac.signal).then(() => (resolved = true));
    const pb = h.broker.submit(job("b"), collector().sink, never);
    ac.abort();
    ac.abort();
    await tick();
    expect(h.cancelled).toEqual(["a"]);
    expect(resolved).toBe(false);
    // The slot is still held: b must not start while the engine is still stopping a.
    expect(h.started).toEqual(["a"]);
    h.complete("a", { type: "job_failed", jobId: "a", error: JOB_STOPPED_MESSAGE });
    await pa;
    expect(a.events).toEqual([{ type: "job_failed", jobId: "a", error: JOB_STOPPED_MESSAGE }]);
    expect(h.started).toEqual(["a", "b"]);
    h.complete("b");
    await pb;
  });

  test("a cancelled job whose terminal event is lost frees the slot after the bound", async () => {
    const h = harness({ slots: 1, cancelFallbackMs: 20 });
    const ac = new AbortController();
    const a = collector();
    const t0 = Date.now();
    const pa = h.broker.submit(job("a"), a.sink, ac.signal);
    const pb = h.broker.submit(job("b"), collector().sink, never);
    ac.abort();
    await pa;
    expect(Date.now() - t0).toBeGreaterThanOrEqual(15);
    expect(a.events).toEqual([{ type: "job_failed", jobId: "a", error: JOB_STOPPED_MESSAGE }]);
    expect(h.started).toEqual(["a", "b"]);
    // A late event for the finished job is dropped, and does not disturb b.
    h.broker.send(result("a", "late"));
    expect(a.events.length).toBe(1);
    h.complete("b");
    await pb;
  });
});

describe("local broker event routing and failure paths", () => {
  test("events are routed by job id; unknown ids and non-job frames are dropped", async () => {
    const h = harness({ slots: 2 });
    const a = collector();
    const b = collector();
    const pa = h.broker.submit(job("a"), a.sink, never);
    const pb = h.broker.submit(job("b"), b.sink, never);
    h.broker.send({ type: "job_token", jobId: "b", at: 1, delta: { content: "B" } });
    h.broker.send({ type: "job_token", jobId: "ghost", at: 1, delta: { content: "X" } });
    h.broker.send(result("ghost"));
    h.broker.send({ type: "heartbeat", status: "idle" });
    h.broker.send({ type: "job_progress", jobId: "a", stage: "prompt_eval", percent: 50 });
    expect(a.events).toEqual([{ type: "job_progress", jobId: "a", stage: "prompt_eval", percent: 50 }]);
    expect(b.events).toEqual([{ type: "job_token", jobId: "b", at: 1, delta: { content: "B" } }]);
    h.complete("a");
    h.complete("b");
    await Promise.all([pa, pb]);
    expect(h.broker.stats().active).toBe(0);
  });

  test("send never throws, even for junk frames or a sink that throws", async () => {
    const h = harness();
    const p = h.broker.submit(
      job("a"),
      {
        onEvent: () => {
          throw new Error("sink broke");
        },
      },
      never,
    );
    expect(() => h.broker.send({ type: "job_token", jobId: "a", at: 1, delta: { content: "x" } })).not.toThrow();
    // Frames the type does not allow can still arrive from untyped callers.
    for (const junk of [null, undefined, 42, "frame", []] as unknown[]) {
      expect(() => Reflect.apply(h.broker.send, h.broker, [junk])).not.toThrow();
    }
    expect(() => h.broker.send({ type: "job_result" })).not.toThrow();
    h.complete("a");
    await p;
    expect(h.broker.stats().active).toBe(0);
  });

  test("the slot is released when handleJob rejects", async () => {
    const h = harness({ slots: 1 });
    const a = collector();
    const pa = h.broker.submit(job("a"), a.sink, never);
    const pb = h.broker.submit(job("b"), collector().sink, never);
    h.reject("a", new Error("engine exploded"));
    await pa;
    expect(a.events).toEqual([{ type: "job_failed", jobId: "a", error: "engine exploded" }]);
    expect(h.started).toEqual(["a", "b"]);
    h.complete("b");
    await pb;
  });

  test("the slot is released when handleJob throws synchronously", async () => {
    const c = collector();
    const broker = createLocalBroker({
      handleJob: () => {
        throw new Error("sync boom");
      },
      cancelJob: () => undefined,
      parallelSlots: () => 1,
    });
    await broker.submit(job("a"), c.sink, never);
    expect(c.events).toEqual([{ type: "job_failed", jobId: "a", error: "sync boom" }]);
    expect(broker.stats().active).toBe(0);
  });

  test("handleJob returning with no terminal event frees the slot after the grace", async () => {
    const h = harness({ slots: 1, settleGraceMs: 10 });
    const a = collector();
    const pa = h.broker.submit(job("a"), a.sink, never);
    h.returnWithoutEvent("a");
    await pa;
    expect(a.events.at(-1)?.type).toBe("job_failed");
    expect(h.broker.stats().active).toBe(0);
  });

  test("a growing slot count admits queued jobs at the next completion", async () => {
    const h = harness({ slots: 1 });
    const ps = ["a", "b", "c"].map((id) => h.broker.submit(job(id), collector().sink, never));
    h.setSlots(2);
    h.complete("a");
    await tick();
    expect(h.started).toEqual(["a", "b", "c"]);
    h.complete("b");
    h.complete("c");
    await Promise.all(ps);
  });
});
