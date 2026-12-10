import { describe, expect, test, beforeEach } from "bun:test";
import {
  findBestSharedPrefix,
  rememberSharedPrefix,
  resetSharedPrefixKvForTests,
  setSharedPrefixKvMaxEntriesForTests,
  sharedPrefixFilename,
  sharedPrefixRuntimeKey,
  buildSharedPrefixKvMetrics,
} from "./shared-prefix-kv";

const RUNTIME_A = sharedPrefixRuntimeKey({
  modelId: "gemma-4-26b-a4b",
  chatTemplate: "gemma",
  cacheTypeK: "q8_0",
  cacheTypeV: "q8_0",
  ctx: 262144,
});

const RUNTIME_B = sharedPrefixRuntimeKey({
  modelId: "gemma-4-26b-a4b",
  chatTemplate: "gemma",
  cacheTypeK: "q4_0",
  cacheTypeV: "q4_0",
  ctx: 262144,
});

function big(label: string, n = 20_000): string {
  return `${label}:` + "x".repeat(n);
}

describe("shared-prefix-kv", () => {
  beforeEach(() => {
    resetSharedPrefixKvForTests();
  });

  test("runtime key changes with KV type", () => {
    expect(RUNTIME_A).not.toBe(RUNTIME_B);
  });

  test("identical classifier prompts match fully", () => {
    const prompt = big("CLASSIFIER-RULES") + "\n<severity>N only";
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: prompt,
      promptTokens: 30_417,
    });
    const hit = findBestSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: prompt,
      minLcpBytes: 8192,
    });
    expect(hit).not.toBeNull();
    expect(hit!.sharedBytes).toBe(prompt.length);
    expect(hit!.sharedTokens).toBe(30_417);
    expect(hit!.freshBytes).toBe(0);
  });

  test("agent vs bash-like tails share nearly all bytes", () => {
    // Archive-shaped diverge: long identical stem, different classifier tails.
    const shared = big("SECURITY-MONITOR") + '\nfrom scratch as requested."}\n\n';
    const agent = shared + "</transcript>\n\nStage 1 <severity>N</severity>";
    const bash =
      shared + '{"Bash":"npm init -y && npm install express"}\n\n</transcript>';
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: agent,
      promptTokens: 30_417,
    });
    const hit = findBestSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: bash,
      minLcpBytes: 8192,
    });
    expect(hit).not.toBeNull();
    expect(hit!.sharedBytes).toBe(shared.length);
    expect(hit!.sharedTokens).toBeGreaterThan(29_000);
    expect(hit!.freshBytes).toBe(bash.length - shared.length);
  });

  test("main Claude prompt does not match classifier (tiny LCP)", () => {
    const main =
      big("CLAUDE-CODE-SYSTEM", 15_000) + "\nYou are Claude Code…";
    const classifier =
      big("SECURITY-MONITOR", 20_000) + "\nYou are a security monitor…";
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: main,
      promptTokens: 33_000,
    });
    const hit = findBestSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: classifier,
      minLcpBytes: 8192,
    });
    expect(hit).toBeNull();
  });

  test("different runtime keys never reuse", () => {
    const prompt = big("CLASSIFIER");
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: prompt,
      promptTokens: 10_000,
    });
    expect(
      findBestSharedPrefix({
        runtimeKey: RUNTIME_B,
        promptBytes: prompt,
        minLcpBytes: 100,
      }),
    ).toBeNull();
  });

  test("below threshold is ignored", () => {
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: "short-prefix-only",
      promptTokens: 10,
    });
    expect(
      findBestSharedPrefix({
        runtimeKey: RUNTIME_A,
        promptBytes: "short-prefix-only and more",
        minLcpBytes: 8192,
      }),
    ).toBeNull();
  });

  test("LRU caps entries", () => {
    setSharedPrefixKvMaxEntriesForTests(2);
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: big("A"),
      promptTokens: 100,
      now: 1,
    });
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: big("B"),
      promptTokens: 100,
      now: 2,
    });
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: big("C"),
      promptTokens: 100,
      now: 3,
    });
    expect(
      findBestSharedPrefix({
        runtimeKey: RUNTIME_A,
        promptBytes: big("A"),
        minLcpBytes: 100,
      }),
    ).toBeNull();
    expect(
      findBestSharedPrefix({
        runtimeKey: RUNTIME_A,
        promptBytes: big("C"),
        minLcpBytes: 100,
      }),
    ).not.toBeNull();
  });

  test("filename is content-addressed", () => {
    const h = "abc123def4567890ffff";
    expect(sharedPrefixFilename("runtimekey1234567890", h)).toBe(
      "shared-prefix-runtimekey12-abc123def4567890.bin",
    );
  });

  test("aux shared-prefix filenames never collide with main-slot bins", () => {
    const main = "main-slot-0.bin";
    const shared = sharedPrefixFilename(RUNTIME_A, "deadbeefdeadbeef");
    expect(shared.startsWith("shared-prefix-")).toBe(true);
    expect(shared).not.toBe(main);
    expect(shared.includes("main-slot")).toBe(false);
  });

  test("metrics prefer engine cached tokens for fresh count", () => {
    const prompt = big("X");
    rememberSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: prompt,
      promptTokens: 30_417,
    });
    const match = findBestSharedPrefix({
      runtimeKey: RUNTIME_A,
      promptBytes: prompt,
      minLcpBytes: 100,
    });
    const m = buildSharedPrefixKvMetrics({
      promptBytes: prompt.length,
      promptTokens: 30_417,
      match,
      restored: true,
      restoreTimeMs: 40,
      cacheSource: "shared_prefix_bin",
      cachedTokens: 30_400,
      ttftMs: 900,
      mainRestored: true,
    });
    expect(m.restoredKvTokens).toBe(30_417);
    expect(m.freshTokens).toBe(17);
    expect(m.cacheSource).toBe("shared_prefix_bin");
    expect(m.mainRestored).toBe(true);
  });
});
