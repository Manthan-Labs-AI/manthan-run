import { describe, expect, test } from "bun:test";
import {
  cancelReasonRequiresErase,
  preserveSlotOnStopEnabled,
  resolveCacheReuseDefault,
  resolveContextCacheMode,
  resolveTargetActiveContextTokens,
  toolContextEditingEnabled,
} from "./manthan-context-auto";

describe("manthan-context-auto", () => {
  test("auto defaults enable digests + preserve-stop; active budget off; reuse 0", () => {
    const env = { MANTHAN_CONTEXT_CACHE_AUTO: "auto" };
    expect(resolveContextCacheMode(env)).toBe("auto");
    expect(toolContextEditingEnabled(env)).toBe(true);
    expect(resolveTargetActiveContextTokens(env)).toBe(0);
    expect(preserveSlotOnStopEnabled(env)).toBe(true);
    expect(resolveCacheReuseDefault(env)).toBe(0);
  });

  test("off mode disables unset knobs", () => {
    const env = { MANTHAN_CONTEXT_CACHE_AUTO: "off" };
    expect(toolContextEditingEnabled(env)).toBe(false);
    expect(resolveTargetActiveContextTokens(env)).toBe(0);
    expect(preserveSlotOnStopEnabled(env)).toBe(false);
  });

  test("explicit env wins over auto", () => {
    expect(
      toolContextEditingEnabled({
        MANTHAN_CONTEXT_CACHE_AUTO: "auto",
        MANTHAN_TOOL_CONTEXT_EDITING: "0",
      }),
    ).toBe(false);
    expect(
      resolveTargetActiveContextTokens({
        MANTHAN_CONTEXT_CACHE_AUTO: "auto",
        MANTHAN_TARGET_ACTIVE_CONTEXT_TOKENS: "24000",
      }),
    ).toBe(24_000);
    expect(
      resolveTargetActiveContextTokens({
        MANTHAN_CONTEXT_CACHE_AUTO: "auto",
        MANTHAN_TARGET_ACTIVE_CONTEXT_TOKENS: "0",
      }),
    ).toBe(0);
    expect(
      resolveCacheReuseDefault({ LLAMA_CACHE_REUSE: "512" }),
    ).toBe(512);
  });

  test("cancel reason erase gate", () => {
    expect(cancelReasonRequiresErase("job_cancel:x")).toBe(false);
    // Successor reuses slot 0 - supersede must abort only, not erase.
    expect(cancelReasonRequiresErase("superseded_by:y")).toBe(false);
    expect(cancelReasonRequiresErase("shard_detach")).toBe(true);
    expect(cancelReasonRequiresErase("force_erase")).toBe(true);
  });
});
