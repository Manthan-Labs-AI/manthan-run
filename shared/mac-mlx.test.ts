import { describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  agentMlxAllowed,
  isMlxPack,
  MAC_MLX_BY_ID,
  macMlxEnabled,
  macRuntimeCatalogLine,
  MLX_NOT_AVAILABLE_NOTICE,
  mlxDeclForCanonicalId,
  mlxPromptCacheBudgetBytes,
  planMlxContext,
  readRememberedRuntimes,
  resolveMacRuntimeChoice,
  writeRememberedRuntime,
} from "./mac-mlx";

describe("MLX hidden by default", () => {
  test("the escape hatch is off unless MANTHAN_EXPERIMENTAL_MLX is set", () => {
    expect(macMlxEnabled({})).toBe(false);
    expect(macMlxEnabled({ MANTHAN_EXPERIMENTAL_MLX: "0" })).toBe(false);
    expect(macMlxEnabled({ MANTHAN_EXPERIMENTAL_MLX: "1" })).toBe(true);
  });

  test("a pack shows no MLX catalog line", () => {
    expect(macRuntimeCatalogLine(mlxDeclForCanonicalId("qwen3.5-4b"), false)).toBeNull();
  });

  test("Apple Silicon with a pack picks llama.cpp and never asks", () => {
    expect(
      resolveMacRuntimeChoice({
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3-coder-30b-a3b"),
        mlxEnabled: false,
      }),
    ).toEqual({ runtime: "llamacpp", ask: false });
  });

  test("--runtime mlx falls back to llama.cpp with one notice", () => {
    expect(
      resolveMacRuntimeChoice({
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        flag: "mlx",
        mlxEnabled: false,
      }),
    ).toEqual({ runtime: "llamacpp", ask: false, notice: MLX_NOT_AVAILABLE_NOTICE });
    expect(MLX_NOT_AVAILABLE_NOTICE).toBe("MLX is not available in this build; using llama.cpp.");
  });

  test("a saved mlx choice starts on llama.cpp", () => {
    const dir = mkdtempSync(join(tmpdir(), "mlx-runtime-"));
    const path = join(dir, "runtime.json");
    writeRememberedRuntime(path, "qwen3.5-4b", "mlx");
    expect(readRememberedRuntimes(path, false)["qwen3.5-4b"]).toBe("llamacpp");
    expect(readRememberedRuntimes(path, true)["qwen3.5-4b"]).toBe("mlx");
    expect(
      resolveMacRuntimeChoice({
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        remembered: "mlx",
        mlxEnabled: false,
      }).runtime,
    ).toBe("llamacpp");
    rmSync(dir, { recursive: true, force: true });
  });

  test("MLX recipe data still exists (hidden, not removed)", () => {
    const packs = Object.values(MAC_MLX_BY_ID).filter(isMlxPack);
    expect(packs.length).toBeGreaterThan(5);
    const decl = mlxDeclForCanonicalId("qwen3-coder-30b-a3b");
    expect(isMlxPack(decl) && decl.hfRepo).toBe("mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit");
  });
});

describe("mac mlx picker (MANTHAN_EXPERIMENTAL_MLX=1)", () => {
  test("a pack lists llama.cpp as recommended and MLX as the alternate", () => {
    const decl = mlxDeclForCanonicalId("qwen3.5-4b");
    expect(isMlxPack(decl)).toBe(true);
    expect(macRuntimeCatalogLine(decl, true)).toBe(
      "llama.cpp recommended, MLX alternate",
    );
  });

  test("no pack means llama.cpp and does not ask", () => {
    const decl = mlxDeclForCanonicalId("laguna-xs-2.1");
    expect(isMlxPack(decl)).toBe(false);
    expect(macRuntimeCatalogLine(decl, true)).toBeNull();
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl,
        yes: true,
      }),
    ).toEqual({ runtime: "llamacpp", ask: false });
  });

  test("Nemotron Cascade 2 has an MLX pack and llama.cpp stays recommended", () => {
    const decl = mlxDeclForCanonicalId("nemotron-cascade-2");
    expect(isMlxPack(decl)).toBe(true);
    if (isMlxPack(decl)) {
      expect(decl.hfRepo).toBe("mlx-community/Nemotron-Cascade-2-30B-A3B-4bit");
      expect(decl.loader).toBeUndefined();
    }
    expect(macRuntimeCatalogLine(decl, true)).toBe(
      "llama.cpp recommended, MLX alternate",
    );
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl,
        yes: true,
      }).runtime,
    ).toBe("llamacpp");
  });

  test("IQ3 stays on llama.cpp", () => {
    expect(isMlxPack(mlxDeclForCanonicalId("qwen3-coder-30b-a3b-iq3"))).toBe(
      false,
    );
  });

  test("--yes on Apple Silicon picks llama.cpp when a pack exists", () => {
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        yes: true,
      }),
    ).toEqual({ runtime: "llamacpp", ask: false });
  });

  test("an explicit llama.cpp flag overrides the recommendation", () => {
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        flag: "llamacpp",
        yes: true,
      }).runtime,
    ).toBe("llamacpp");
  });

  test("Intel does not ask and rejects MLX", () => {
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: false,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        yes: true,
      }),
    ).toEqual({ runtime: "llamacpp", ask: false });
    expect(() =>
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: false,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        flag: "mlx",
      }),
    ).toThrow(/Apple Silicon/);
  });

  test("a previous choice does not skip the prompt", () => {
    const dir = mkdtempSync(join(tmpdir(), "mlx-runtime-"));
    const path = join(dir, "runtime.json");
    writeRememberedRuntime(path, "qwen3.5-4b", "llamacpp");
    const remembered = readRememberedRuntimes(path, true)["qwen3.5-4b"];
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3.5-4b"),
        remembered,
      }),
    ).toEqual({ runtime: "llamacpp", ask: true });
    rmSync(dir, { recursive: true, force: true });
  });

  test("without a memory or --yes, Apple Silicon asks and recommends llama.cpp", () => {
    expect(
      resolveMacRuntimeChoice({
        mlxEnabled: true,
        appleSilicon: true,
        decl: mlxDeclForCanonicalId("qwen3-coder-30b-a3b"),
      }),
    ).toEqual({ runtime: "llamacpp", ask: true });
  });
});

describe("mlx memory plan", () => {
  test("keeps the typed context when it exceeds the RAM estimate", () => {
    const tight = planMlxContext({
      ramTotalGb: 16,
      weightGb: 8,
      requestedCtx: 262144,
    });
    expect(tight.ctx).toBe(262144);
    expect(tight.note).toContain("estimated fit");
    const under = planMlxContext({
      ramTotalGb: 24,
      weightGb: 4,
      requestedCtx: 32768,
    });
    expect(under.ctx).toBe(32768);
  });

  test("a context planned by serve is used exactly; only the unplanned path keeps the 8192 floor", () => {
    // `serve --backend mlx --ctx 4096` plans memory for 4096 and reports 4096 to the client.
    expect(planMlxContext({ ramTotalGb: 32, weightGb: 5, requestedCtx: 4096, exact: true }).ctx).toBe(4096);
    expect(planMlxContext({ ramTotalGb: 32, weightGb: 5, requestedCtx: 4096 }).ctx).toBe(8192);
    expect(planMlxContext({ ramTotalGb: 32, weightGb: 5, requestedCtx: 40000, exact: true }).ctx).toBe(40000);
  });

  test("the RAM snapshot budget is sized to the room after weights", () => {
    // 24 GB Mac, Gemma 4 26B-A4B 4-bit: room 3.56 GB, half of it for snapshots.
    // Two 870 MiB snapshots plus the live KV under a flat 8 GiB budget was
    // "[METAL] Command buffer execution failed: Insufficient Memory".
    const laptop = planMlxContext({ ramTotalGb: 24, weightGb: 14.44, requestedCtx: 131072 });
    expect(laptop.promptCacheBytes).toBeLessThan(2 * 2 ** 30);
    expect(laptop.promptCacheBytes).toBeGreaterThan(1.5 * 2 ** 30);
    expect(laptop.note).toContain("prompt cache");
    // Plenty of RAM: llama's --cache-ram 8192 cap.
    expect(mlxPromptCacheBudgetBytes(60)).toBe(8192 * 2 ** 20);
    // No room: a floor, never zero (the server keeps the latest snapshot anyway).
    expect(mlxPromptCacheBudgetBytes(0)).toBe(256 * 2 ** 20);
  });
});

describe("agent MLX gate (open-source serve --backend mlx)", () => {
  test("off by default, and a stray MANTHAN_RUNTIME=mlx alone does not turn it on", () => {
    expect(agentMlxAllowed({})).toBe(false);
    expect(agentMlxAllowed({ MANTHAN_RUNTIME: "mlx" })).toBe(false);
    expect(agentMlxAllowed({ MANTHAN_LOCAL_BACKEND: "mlx" })).toBe(false);
    expect(agentMlxAllowed({ MANTHAN_MLX_LOCKED_RUNTIME: "1" })).toBe(false);
  });
  test("on when the checked serve path chose MLX (locked runtime), or with the escape hatch", () => {
    expect(agentMlxAllowed({ MANTHAN_LOCAL_BACKEND: "mlx", MANTHAN_MLX_LOCKED_RUNTIME: "1" })).toBe(true);
    expect(agentMlxAllowed({ MANTHAN_LOCAL_BACKEND: "llamacpp", MANTHAN_MLX_LOCKED_RUNTIME: "1" })).toBe(false);
    expect(agentMlxAllowed({ MANTHAN_EXPERIMENTAL_MLX: "1" })).toBe(true);
  });
});
