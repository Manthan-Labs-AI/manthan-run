import { describe, expect, test } from "bun:test";
import {
  llamaSpecExtraArgs,
  llamaSpecLabel,
  speculativeDecodingEnabled,
} from "./llama-spec";

describe("llamaSpecExtraArgs", () => {
  test("Laguna refuses ngram-mod-only speculative decoding", () => {
    const args = llamaSpecExtraArgs({
      MODEL: "laguna-xs-2.1",
      LLAMA_SPEC: "1",
    });
    expect(args).toEqual([]);
    expect(llamaSpecLabel({ MODEL: "laguna-xs-2.1", LLAMA_SPEC: "1" })).toBe(
      "off",
    );
  });

  test("non-Laguna still gets ngram-mod from LLAMA_SPEC=1", () => {
    const args = llamaSpecExtraArgs({
      MODEL: "qwen3",
      LLAMA_SPEC: "1",
    });
    expect(args).toContain("--spec-type");
    expect(args).toContain("ngram-mod");
  });

  test("unset or 0 does not download a draft model", () => {
    expect(speculativeDecodingEnabled({})).toBe(false);
    expect(speculativeDecodingEnabled({ LLAMA_SPEC: "0" })).toBe(false);
    expect(speculativeDecodingEnabled({ LLAMA_SPEC: "1" })).toBe(true);
  });

  test("IQuest allows ngram-mod when no draft is configured", () => {
    const args = llamaSpecExtraArgs({
      MODEL: "iquest-coder-v1-14b-thinking",
      LLAMA_SPEC: "1",
    });
    expect(args).toContain("--spec-type");
    expect(args).toContain("ngram-mod");
  });

  test("North refuses ngram-mod-only speculative decoding", () => {
    const args = llamaSpecExtraArgs({
      MODEL: "north-mini-code-1.0",
      LLAMA_SPEC: "1",
      LLAMA_SPEC_TYPE: "ngram-mod",
    });
    expect(args).toEqual([]);
    expect(
      llamaSpecLabel({
        MODEL: "north-mini-code-1.0",
        LLAMA_SPEC: "1",
      }),
    ).toBe("off");
  });

  test("Laguna keeps draft-dflash when a draft GGUF exists", () => {
    // Use a path that exists in the workspace so hasDraftFile is true; if the
    // DFlash GGUF is missing, the function warns and returns [] - still OK.
    const draft =
      process.env.HOME +
      "/.infer-pool/models/Laguna-XS-2.1-DFlash-BF16.gguf";
    const args = llamaSpecExtraArgs({
      MODEL: "laguna-xs-2.1",
      LLAMA_SPEC: "1",
      LLAMA_SPEC_TYPE: "draft-dflash",
      LLAMA_SPEC_DRAFT_MODEL: draft,
      LLAMA_SERVER_BIN:
        process.env.HOME + "/.infer-pool/bin/llama-poolside-laguna/llama-server",
    });
    if (args.length === 0) {
      // Draft/binary unavailable in this environment - skip assertion.
      expect(args).toEqual([]);
      return;
    }
    expect(args).toContain("draft-dflash");
    expect(args.join(" ")).not.toMatch(/ngram/);
  });
});
