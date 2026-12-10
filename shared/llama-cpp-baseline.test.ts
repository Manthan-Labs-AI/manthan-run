import { describe, expect, test } from "bun:test";
import {
  LLAMA_CPP_BASELINE,
  formatLlamaCppBaseline,
  isManthanSlotCkptPin,
  llamaCppRuntimeMeta,
} from "./llama-cpp-baseline";

describe("llama.cpp baseline", () => {
  test("pins Manthan slot-ckpt build on upstream 7fe450e", () => {
    expect(LLAMA_CPP_BASELINE.build).toBe("b11146-slotckpt1");
    expect(LLAMA_CPP_BASELINE.upstreamBuild).toBe("b11146");
    expect(LLAMA_CPP_BASELINE.commit).toBe("7fe450e");
    expect(LLAMA_CPP_BASELINE.patch).toBe("b11146-slot-checkpoint-persist");
    expect(llamaCppRuntimeMeta({})).toEqual({
      release: "v0.5.0",
      build: "b11146-slotckpt1",
      commit: "7fe450e",
      upstreamBuild: "b11146",
      patch: "b11146-slot-checkpoint-persist",
    });
    expect(formatLlamaCppBaseline(llamaCppRuntimeMeta({}))).toContain(
      "b11146-slotckpt1",
    );
    expect(formatLlamaCppBaseline(llamaCppRuntimeMeta({}))).toContain(
      "b11146-slot-checkpoint-persist",
    );
    expect(isManthanSlotCkptPin(llamaCppRuntimeMeta({}))).toBe(true);
  });

  test("stock upstream b11146 override keeps commit without claiming the patch", () => {
    expect(llamaCppRuntimeMeta({ LLAMA_RELEASE: "b11146" })).toEqual({
      release: "v0.5.0",
      build: "b11146",
      commit: "7fe450e",
    });
    expect(isManthanSlotCkptPin(llamaCppRuntimeMeta({ LLAMA_RELEASE: "b11146" }))).toBe(
      false,
    );
  });

  test("an unrelated LLAMA_RELEASE override does not claim the v0.5.0 commit", () => {
    expect(llamaCppRuntimeMeta({ LLAMA_RELEASE: "b10223" })).toEqual({
      release: "",
      build: "b10223",
      commit: "",
    });
  });
});
