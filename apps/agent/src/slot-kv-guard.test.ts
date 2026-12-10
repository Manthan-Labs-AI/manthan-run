import { beforeEach, describe, expect, test } from "bun:test";
import {
  auxMustPreserveMainKv,
  beginSlotLease,
  cacheNAfterUnrelatedPrompt,
  cachedTokensForNextMain,
  commitSlotOwner,
  finishSlotRequest,
  inferenceCapacityCount,
  lastCacheEvictLine,
  lastCacheRestoreFailedLine,
  noteSafeCapacity,
  releaseSlotLease,
  SLOT_WAIT_SESSION,
  requestKindFromSession,
  localRequestKindFromJob,
  requestKindFromJob,
  resetSlotOwnersForTests,
  scheduleSlot,
  slotCapacityError,
  slotOwner,
  slotSchedulerMetrics,
  withMainSlotPreserved,
  type SlotPick,
} from "./slot-kv-guard";

/** A scheduled slot; fails the test when the scheduler waited or found none. */
function requirePick(pick: ReturnType<typeof scheduleSlot>): SlotPick {
  if (pick == null || pick === SLOT_WAIT_SESSION) {
    throw new Error(`expected a slot pick, got ${JSON.stringify(pick)}`);
  }
  return pick;
}

const MAIN = "33ed40fd-59ca-45db-bbc0-3a466ceb4c96";
const AUX = `${MAIN}/auxb3hha646q`;

describe("aux must not replace the main slot", () => {
  beforeEach(() => {
    resetSlotOwnersForTests();
  });

  test("turn 2 reuses the main prefix after an aux request", () => {
    const slot = 0;
    expect(requestKindFromSession(MAIN)).toBe("main");
    expect(requestKindFromSession(AUX)).toBe("aux");
    expect(
      auxMustPreserveMainKv({ kind: "aux", parallelSlots: 1, llama: true }),
    ).toBe(true);
    expect(
      auxMustPreserveMainKv({ kind: "main", parallelSlots: 1, llama: true }),
    ).toBe(false);
    expect(
      auxMustPreserveMainKv({ kind: "aux", parallelSlots: 2, llama: true }),
    ).toBe(false);

    commitSlotOwner(slot, {
      sessionId: MAIN,
      kind: "main",
      promptTokens: 54_861,
    });
    const before = slotOwner(slot);
    expect(before?.kind).toBe("main");

    finishSlotRequest({
      slotId: slot,
      sessionId: AUX,
      kind: "aux",
      promptTokens: 716,
      preservedMain: true,
    });
    expect(slotOwner(slot)?.sessionId).toBe(MAIN);
    expect(slotOwner(slot)?.promptTokens).toBe(54_861);

    const turn2 = cachedTokensForNextMain({
      owner: slotOwner(slot),
      turn2PromptTokens: 55_080,
    });
    expect(turn2.matched).toBe("main");
    expect(turn2.cachedTokens).toBe(54_861);
    expect(turn2.reusePct).toBeGreaterThan(90);
  });

  test("an aux commit would make the next main turn miss", () => {
    const slot = 1;
    commitSlotOwner(slot, {
      sessionId: MAIN,
      kind: "main",
      promptTokens: 54_861,
    });
    finishSlotRequest({
      slotId: slot,
      sessionId: AUX,
      kind: "aux",
      promptTokens: 716,
      preservedMain: false,
    });
    const turn2 = cachedTokensForNextMain({
      owner: slotOwner(slot),
      turn2PromptTokens: 55_080,
    });
    expect(turn2.matched).toBe("aux");
    expect(turn2.cachedTokens).toBe(0);
    expect(turn2.reusePct).toBe(0);
  });
});

describe("bounded slot scheduler", () => {
  beforeEach(() => {
    resetSlotOwnersForTests();
  });

  test("aux with every slot owned by an idle main session: none by default, a borrow in local mode", () => {
    noteSafeCapacity({ slots: 2, kvBytesPerSlot: 6_000_000_000, effectiveSlots: 2 });
    commitSlotOwner(0, { sessionId: "A", kind: "main", promptTokens: 1000, lastUsedAt: 20 });
    commitSlotOwner(1, { sessionId: "B", kind: "main", promptTokens: 1000, lastUsedAt: 10 });
    // Connected mode: unchanged, the API requeues.
    expect(scheduleSlot({ parallelSlots: 2, sessionId: "B", type: "aux" })).toBeNull();
    // Local mode: borrow the least recently used idle main slot; the owner stays.
    const pick = requirePick(scheduleSlot({ parallelSlots: 2, sessionId: "B", type: "aux", auxBorrowIdleMain: true }));
    expect(pick).toEqual({ slotId: 1, reason: "aux_borrow_idle_main", borrow: true });
    const generation = beginSlotLease({ slotId: 1, sessionId: "B", type: "aux", borrow: true, now: 30, reason: pick.reason });
    // While it runs, a second aux finds the other idle main slot; with both in flight, none.
    expect(scheduleSlot({ parallelSlots: 2, sessionId: "C", type: "aux", auxBorrowIdleMain: true })).toEqual({
      slotId: 0,
      reason: "aux_borrow_idle_main",
      borrow: true,
    });
    beginSlotLease({ slotId: 0, sessionId: "C", type: "aux", borrow: true, now: 31 });
    expect(scheduleSlot({ parallelSlots: 2, sessionId: "D", type: "aux", auxBorrowIdleMain: true })).toBeNull();
    finishSlotRequest({ slotId: 1, sessionId: "B", kind: "aux", promptTokens: 50, preservedMain: true, generation, borrow: true });
    expect(slotOwner(1)).toMatchObject({ sessionId: "B", kind: "main", promptTokens: 1000, inFlight: false });
  });

  test("a third session reuses the least-recently-used idle main slot", () => {
    noteSafeCapacity({
      slots: 2,
      kvBytesPerSlot: 6_000_000_000,
      effectiveSlots: 2,
    });
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 10,
    });
    commitSlotOwner(1, {
      sessionId: "B",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 20,
    });
    const picked = scheduleSlot({ parallelSlots: 2, sessionId: "C", type: "main" });
    expect(picked).toEqual({ slotId: 0, reason: "lru_idle_main", borrow: false });
    const pick = requirePick(picked);
    expect(pick.slotId).toBeLessThan(2);
    const generation = beginSlotLease({
      slotId: pick.slotId,
      sessionId: "C",
      type: "main",
      borrow: false,
      now: 30,
      reason: pick.reason,
    });
    expect(lastCacheEvictLine()).toBeNull();
    expect(slotOwner(0)?.sessionId).toBe("A");
    finishSlotRequest({
      slotId: 0,
      sessionId: "C",
      kind: "main",
      promptTokens: 1100,
      preservedMain: false,
      generation,
    });
    expect(lastCacheEvictLine()).toBe(
      "CACHE_EVICT slot=0 previous_session=A new_session=C reason=lru_idle_main",
    );
    expect(slotSchedulerMetrics().evictions).toBe(1);
    expect(slotOwner(0)?.sessionId).toBe("C");
    expect(slotSchedulerMetrics().safeSlotCapacity).toBe(2);
    expect(slotSchedulerMetrics().occupiedSlots).toBe(2);
    expect(slotSchedulerMetrics().kvBytesPerSlot).toBe(6_000_000_000);
    const again = scheduleSlot({ parallelSlots: 2, sessionId: "D", type: "main" });
    expect(requirePick(again).slotId).not.toBe(2);
    expect(requirePick(again).slotId).toBe(1);
  });

  test("idle aux is evicted before an older idle main", () => {
    commitSlotOwner(0, {
      sessionId: "aux-old",
      kind: "aux",
      promptTokens: 100,
      lastUsedAt: 50,
    });
    commitSlotOwner(1, {
      sessionId: "main-older",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
    });
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "C", type: "main" }),
    ).toEqual({ slotId: 0, reason: "lru_idle_aux", borrow: false });
  });

  test("an empty safe slot is used before any eviction", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
    });
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "B", type: "main" }),
    ).toEqual({ slotId: 1, reason: "empty_slot", borrow: false });
  });

  test("a session reuses the slot it already owns", () => {
    commitSlotOwner(1, {
      sessionId: "B",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 5,
    });
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "B", type: "main" }),
    ).toEqual({ slotId: 1, reason: "session_slot", borrow: false });
  });

  test("aux never takes a main-owned slot", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
    });
    commitSlotOwner(1, {
      sessionId: "B",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 2,
    });
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "title/auxabc", type: "aux" }),
    ).toBeNull();
    expect(slotSchedulerMetrics().evictions).toBe(0);
  });

  test("in-flight slots are queued instead of evicted", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
      inFlight: true,
    });
    commitSlotOwner(1, {
      sessionId: "B",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 2,
      inFlight: true,
    });
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "C", type: "main" }),
    ).toBeNull();
    expect(slotCapacityError(2)).toBe("at capacity (2 parallel slots)");
  });

  test("one slot: aux borrows and does not become the owner", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 54_861,
      lastUsedAt: 1,
    });
    const picked = scheduleSlot({
      parallelSlots: 1,
      sessionId: "A/auxabc",
      type: "aux",
    });
    expect(picked).toEqual({ slotId: 0, reason: "aux_borrow_main", borrow: true });
    const generation = beginSlotLease({
      slotId: 0,
      sessionId: "A/auxabc",
      type: "aux",
      borrow: true,
      now: 2,
      reason: requirePick(picked).reason,
    });
    finishSlotRequest({
      slotId: 0,
      sessionId: "A/auxabc",
      kind: "aux",
      promptTokens: 716,
      preservedMain: true,
      generation,
      borrow: true,
    });
    expect(slotOwner(0)?.sessionId).toBe("A");
    expect(slotOwner(0)?.promptTokens).toBe(54_861);
    expect(slotSchedulerMetrics().evictions).toBe(0);
    expect(lastCacheEvictLine()).toBeNull();
  });

  test("one in-flight slot is not borrowed or evicted", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
      inFlight: true,
    });
    expect(
      scheduleSlot({ parallelSlots: 1, sessionId: "A/auxabc", type: "aux" }),
    ).toBeNull();
    expect(
      scheduleSlot({ parallelSlots: 1, sessionId: "C", type: "main" }),
    ).toBeNull();
  });

  test("a failed replacement restores the previous owner", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 54_861,
      lastUsedAt: 10,
    });
    const generation = beginSlotLease({
      slotId: 0,
      sessionId: "B",
      type: "main",
      borrow: false,
      now: 20,
      reason: "lru_idle_main",
    });
    expect(slotOwner(0)?.sessionId).toBe("A");
    expect(slotOwner(0)?.promptTokens).toBe(54_861);
    expect(slotOwner(0)?.inFlight).toBe(true);
    releaseSlotLease(0, generation);
    expect(slotOwner(0)?.sessionId).toBe("A");
    expect(slotOwner(0)?.kind).toBe("main");
    expect(slotOwner(0)?.promptTokens).toBe(54_861);
    expect(slotOwner(0)?.lastUsedAt).toBe(10);
    expect(slotOwner(0)?.inFlight).toBe(false);
    expect(slotSchedulerMetrics().evictions).toBe(0);
    expect(lastCacheEvictLine()).toBeNull();
  });

  test("a second request for A waits and does not block B", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 1000,
      lastUsedAt: 1,
    });
    const generation = beginSlotLease({
      slotId: 0,
      sessionId: "A",
      type: "main",
      borrow: false,
      now: 2,
      reason: "session_slot",
    });
    expect(generation).toBeGreaterThan(0);
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "A", type: "main" }),
    ).toBe(SLOT_WAIT_SESSION);
    expect(
      scheduleSlot({ parallelSlots: 2, sessionId: "B", type: "main" }),
    ).toEqual({ slotId: 1, reason: "empty_slot", borrow: false });
    const active = new Set(["job-a", "job-a2"]);
    const waiting = new Set(["job-a2"]);
    expect(inferenceCapacityCount(active, waiting)).toBe(1);
    expect(inferenceCapacityCount(active, waiting) < 2).toBe(true);
  });

  test("save failure does not run aux, so resident cache_n stays", async () => {
    const live = { cache_n: 54_861, promptTokens: 54_861 };
    let ran = false;
    const wrapped = await withMainSlotPreserved({
      llamaUrl: "http://127.0.0.1:9",
      slotId: 0,
      attemptSave: async () => ({ ok: false, error: "save failed" }),
      run: async () => {
        ran = true;
        live.cache_n = cacheNAfterUnrelatedPrompt();
        live.promptTokens = 716;
        return { cache_n: live.cache_n };
      },
    });
    expect(wrapped.ran).toBe(false);
    expect(ran).toBe(false);
    expect(live.cache_n).toBe(54_861);
    expect(cacheNAfterUnrelatedPrompt()).toBe(0);
  });

  test("beforeRun/afterRun run between main save and main restore", async () => {
    const order: string[] = [];
    const wrapped = await withMainSlotPreserved({
      llamaUrl: "http://127.0.0.1:9",
      slotId: 0,
      attemptSave: async () => {
        order.push("save_main");
        return { ok: true };
      },
      beforeRun: async () => {
        order.push("restore_shared");
      },
      run: async () => {
        order.push("aux");
        return { ok: true };
      },
      afterRun: async () => {
        order.push("save_shared");
      },
      attemptRestore: async () => {
        order.push("restore_main");
        return { ok: true };
      },
    });
    expect(wrapped.ran).toBe(true);
    expect(wrapped.restored).toBe(true);
    expect(order).toEqual([
      "save_main",
      "restore_shared",
      "aux",
      "save_shared",
      "restore_main",
    ]);
  });

  test("a failed restore marks KV unknown and the next main expects a miss", () => {
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 54_861,
      lastUsedAt: 10,
    });
    const generation = beginSlotLease({
      slotId: 0,
      sessionId: "A/auxabc",
      type: "aux",
      borrow: true,
      now: 20,
      reason: "aux_borrow_main",
    });
    finishSlotRequest({
      slotId: 0,
      sessionId: "A/auxabc",
      kind: "aux",
      promptTokens: 716,
      preservedMain: false,
      generation,
      borrow: true,
      restoreFailed: true,
    });
    expect(lastCacheRestoreFailedLine()).toBe(
      "CACHE_RESTORE_FAILED slot=0 owner=A kv_state=unknown",
    );
    expect(slotOwner(0)?.sessionId).toBe("A");
    expect(slotOwner(0)?.kvState).toBe("unknown");
    const miss = cachedTokensForNextMain({
      owner: slotOwner(0),
      turn2PromptTokens: 55_080,
    });
    expect(miss.matched).toBe("unknown");
    expect(miss.cachedTokens).toBe(0);
    const next = beginSlotLease({
      slotId: 0,
      sessionId: "A",
      type: "main",
      borrow: false,
      now: 30,
      reason: "session_slot",
    });
    finishSlotRequest({
      slotId: 0,
      sessionId: "A",
      kind: "main",
      promptTokens: 55_080,
      preservedMain: false,
      generation: next,
    });
    expect(slotOwner(0)?.kvState).toBe("resident");
    expect(slotOwner(0)?.promptTokens).toBe(55_080);
    expect(slotSchedulerMetrics().evictions).toBe(0);
  });

  test("occupiedSlots counts only started slots", () => {
    noteSafeCapacity({ slots: 2, effectiveSlots: 1 });
    commitSlotOwner(0, {
      sessionId: "A",
      kind: "main",
      promptTokens: 10,
      lastUsedAt: 1,
    });
    commitSlotOwner(1, {
      sessionId: "B",
      kind: "main",
      promptTokens: 10,
      lastUsedAt: 2,
    });
    const metrics = slotSchedulerMetrics();
    expect(metrics.safeSlotCapacity).toBe(2);
    expect(metrics.effectiveSlots).toBe(1);
    expect(metrics.occupiedSlots).toBe(1);
  });
});

describe("localRequestKindFromJob (local mode)", () => {
  const firstTurn = [
    { role: "system", content: "s" },
    { role: "user", content: "hi" },
  ];
  test("a header-less session is never a helper, even with the helper shape", () => {
    expect(localRequestKindFromJob({ sessionId: "c:abc", sessionSource: "derived", messages: firstTurn })).toBe("main");
    expect(localRequestKindFromJob({ sessionId: "user:u1", sessionSource: "body", messages: firstTurn })).toBe("main");
  });
  test("a header session is a helper only by its /aux key (OpenCode title, Claude Code helpers); connected mode is unchanged", () => {
    // RC10: an OpenAI client with x-session-id ran turn 1 as aux by shape, turn 2 re-read the prompt.
    expect(localRequestKindFromJob({ sessionId: "ses_1", sessionSource: "header", messages: firstTurn })).toBe("main");
    expect(localRequestKindFromJob({ sessionId: "ses_1/aux0123abcd", sessionSource: "header", messages: firstTurn })).toBe("aux");
    expect(localRequestKindFromJob({ sessionId: "ses_1", sessionSource: "header", messages: firstTurn, tools: [{ type: "function" }] })).toBe("main");
    expect(localRequestKindFromJob({ sessionId: "c:abc", messages: firstTurn })).toBe("aux");
    expect(requestKindFromJob({ sessionId: "c:abc", messages: firstTurn })).toBe("aux");
  });
});
