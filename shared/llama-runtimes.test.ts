import { describe, expect, test } from "bun:test";
import { LLAMA_CPP_BASELINE } from "./llama-cpp-baseline";
import {
  DEFAULT_LLAMA_RUNTIME_ID,
  LATEST_LLAMA_RUNTIME_ID,
  LLAMA_RUNTIMES,
  llamaRuntimeAssetName,
  resolveLlamaRuntimeId,
} from "./llama-runtimes";
import { MAC_CATALOG } from "./mac-catalog";

describe("llama runtime registry", () => {
  test("the default is the existing slot-checkpoint pin", () => {
    expect(DEFAULT_LLAMA_RUNTIME_ID).toBe("b11146-slotckpt1");
    const d = LLAMA_RUNTIMES[DEFAULT_LLAMA_RUNTIME_ID]!;
    expect(d.build).toBe(LLAMA_CPP_BASELINE.build);
    expect(d.commit).toBe(LLAMA_CPP_BASELINE.commit);
    expect(d.patches).toEqual(["b11146-slot-checkpoint-persist", "b11146-required-tool-grammar"]);
    expect(llamaRuntimeAssetName(DEFAULT_LLAMA_RUNTIME_ID)).toBe("llama-b11146-slotckpt1-bin-macos-arm64.tar.gz");
  });

  test("llama-latest is upstream v1.1.0 with the ported grammar patch", () => {
    const l = LLAMA_RUNTIMES[LATEST_LLAMA_RUNTIME_ID]!;
    expect(l.upstreamTag).toBe("v1.1.0");
    expect(l.commit).toBe("1715275");
    expect(l.patches).toEqual(["v1.1.0-required-tool-grammar"]);
    expect(llamaRuntimeAssetName(LATEST_LLAMA_RUNTIME_ID)).toBe("llama-v1.1.0-manthan1-bin-macos-arm64.tar.gz");
  });

  test("no runtime id given means the default", () => {
    expect(resolveLlamaRuntimeId({ env: {} })).toBe(DEFAULT_LLAMA_RUNTIME_ID);
  });

  test("every catalog llamaRuntime names a bundled runtime", () => {
    for (const e of MAC_CATALOG) {
      if (e.llamaRuntime) expect(Object.keys(LLAMA_RUNTIMES)).toContain(e.llamaRuntime);
    }
  });
});

describe("llama-latest opt-in (Inkling 2 Mini only)", () => {
  test("only inkling-2-mini opts into llama-latest; every other model stays on the default", () => {
    const optedIn = MAC_CATALOG.filter((e) => e.llamaRuntime).map((e) => e.id);
    expect(optedIn).toEqual(["inkling-2-mini"]);
    for (const e of MAC_CATALOG) {
      if (e.id !== "inkling-2-mini") expect(resolveLlamaRuntimeId({ catalogRuntime: e.llamaRuntime, env: {} })).toBe(DEFAULT_LLAMA_RUNTIME_ID);
    }
  });

  test("the catalog literal matches LATEST_LLAMA_RUNTIME_ID", () => {
    const e = MAC_CATALOG.find((x) => x.id === "inkling-2-mini")!;
    expect(e.llamaRuntime).toBe(LATEST_LLAMA_RUNTIME_ID);
    expect(resolveLlamaRuntimeId({ catalogRuntime: e.llamaRuntime, env: {} })).toBe(LATEST_LLAMA_RUNTIME_ID);
  });
});
