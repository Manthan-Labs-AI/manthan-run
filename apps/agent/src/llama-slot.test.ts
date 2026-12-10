import { describe, expect, test } from "bun:test";
import { isClaudeAuxSession } from "./llama-slot";
import { resetSlotOwnersForTests, scheduleSlot } from "./slot-kv-guard";

describe("aux session id", () => {
  test("matches the Claude /aux suffix", () => {
    expect(isClaudeAuxSession("c45ecd08-8014-4250-8dc5-8fe38fc25312/aux145da68a98")).toBe(
      true,
    );
    expect(isClaudeAuxSession("parent/b5b392b7847d5")).toBe(false);
  });
});

describe("live slot pick is scheduleSlot", () => {
  test("aux takes an empty slot instead of always the last slot", () => {
    resetSlotOwnersForTests();
    expect(
      scheduleSlot({
        parallelSlots: 2,
        sessionId: "parent/aux145da68a98",
        type: "aux",
      }),
    ).toEqual({ slotId: 0, reason: "empty_slot", borrow: false });
  });
});
