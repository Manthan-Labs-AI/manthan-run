import { describe, expect, test } from "bun:test";
import { decideLocalBackend, macosMajorFromDarwin, manthanEnginePatterns, stopOtherBackendEngine, backendRows, type BackendEntry } from "./manthan-backend";
import { MLX_QUALIFICATION_BY_ID, type MlxQualification } from "../shared/mac-mlx";
import { planLocalServeMemory } from "../shared/local-serve-memory";
import { localServePlanEnv } from "./manthan-node";

const SHA = "b".repeat(64);
const ENTRY: BackendEntry = { id: "qwen3.6-35b-a3b", displayName: "Qwen3.6 35B-A3B", nativeContext: 262144, memory: { kvBytesPerToken: 10880, fixedStateGb: 0.06 } };
const Q: MlxQualification = {
  status: "qualified",
  hfRepo: "org/repo",
  revision: "0123456789abcdef0123456789abcdef01234567",
  files: [
    { path: "config.json", sizeBytes: 10, sha256: SHA },
    { path: "model.safetensors", sizeBytes: 12e9, sha256: SHA },
  ],
  toolCallQualified: true,
  preferred: "mlx",
  note: "ok",
};
const MAC = { appleSilicon: true, macosMajor: 26 };
const ROOMY = { ramGb: 64, wiredCapGb: 48, availableGb: 50 };

describe("llama.cpp stays as it was", () => {
  test("auto on an Apple Silicon Mac with plenty of memory runs llama.cpp for every release model", () => {
    for (const id of Object.keys(MLX_QUALIFICATION_BY_ID)) {
      const d = decideLocalBackend({ entry: { ...ENTRY, id, displayName: id }, choice: "auto", hardware: MAC, runtime: "installed", facts: ROOMY });
      expect(d, id).toEqual({ backend: "llamacpp", reason: `auto: MLX is ${MLX_QUALIFICATION_BY_ID[id]!.status} for this model` });
      expect(MLX_QUALIFICATION_BY_ID[id]!.status, id).not.toBe("qualified");
    }
  });

  test("explicit llamacpp decides without MLX facts, and the llama.cpp plan env is unchanged by the backend step", () => {
    expect(decideLocalBackend({ entry: { ...ENTRY, memory: null }, choice: "llamacpp", hardware: { appleSilicon: false }, runtime: "missing", facts: { ramGb: 8 } })).toEqual({ backend: "llamacpp", reason: "llama.cpp was chosen" });
    // The llama.cpp memory plan env has no MLX key: the backend step adds nothing to it.
    const plan = planLocalServeMemory({ ramGb: 32, weightsBytes: 5e9, arch: ENTRY.memory!, nativeCtx: 262144, ctx: 65536 });
    const env = localServePlanEnv(plan);
    expect(Object.keys(env).sort()).toEqual(["LLAMA_CACHE_RAM", "LLAMA_PARALLEL", "MANTHAN_LOCAL_CTX_CHECKPOINTS", "MANTHAN_LOCAL_MEMORY_PLAN"]);
    for (const k of Object.keys(env)) expect(k.includes("MLX")).toBe(false);
  });

  test("starting llama.cpp stops only a leftover MLX engine, never a llama-server", () => {
    const calls: string[][] = [];
    const pattern = stopOtherBackendEngine("llamacpp", { MANTHAN_HOME: "/var/tmp/mlx-state" }, (c, a) => calls.push([c, ...a]));
    expect(pattern).toBe("/var/tmp/mlx-state/mlx/manthan_mlx_server\\.py");
    expect(calls).toEqual([["pkill", "-TERM", "-f", pattern], ["sleep", "0.5"], ["pkill", "-9", "-f", pattern]]);
    const mlxCalls: string[][] = [];
    expect(stopOtherBackendEngine("mlx", { MANTHAN_HOME: "/var/tmp/mlx-state" }, (c, a) => mlxCalls.push([c, ...a]))).toBe("/var/tmp/mlx-state/bin/.*/llama-server");
    expect(manthanEnginePatterns("/a.b")).toEqual({ llamacpp: "/a\\.b/bin/.*/llama-server", mlx: "/a\\.b/mlx/manthan_mlx_server\\.py" });
  });
});

describe("MLX decisions", () => {
  test("a qualified model that fits runs MLX under auto", () => {
    const d = decideLocalBackend({ entry: ENTRY, choice: "auto", hardware: MAC, runtime: "installed", facts: ROOMY, qualification: Q });
    expect("backend" in d && d.backend).toBe("mlx");
  });

  test("auto falls back to llama.cpp when the MLX plan does not fit now", () => {
    const d = decideLocalBackend({ entry: ENTRY, choice: "auto", hardware: MAC, runtime: "installed", facts: { ramGb: 64, wiredCapGb: 48, availableGb: 10 }, qualification: Q });
    expect(d).toEqual({ backend: "llamacpp", reason: "auto: the MLX memory plan does not fit the memory free right now" });
  });

  test("explicit mlx that does not fit refuses with the llama.cpp refusal text", () => {
    const d = decideLocalBackend({ entry: ENTRY, choice: "mlx", hardware: MAC, runtime: "installed", facts: { ramGb: 16, wiredCapGb: 10.7, availableGb: 9 }, qualification: Q });
    expect("refusal" in d).toBe(true);
    if ("refusal" in d) {
      expect(d.exitCode).toBe(2);
      expect(d.refusal.split("\n")[0]).toBe("Qwen3.6 35B-A3B (MLX) does not fit in the memory of this Mac, even with nothing else running.");
      expect(d.refusal).toContain("Closing apps will not help.");
    }
  });

  test("explicit mlx on an unavailable release model refuses", () => {
    const d = decideLocalBackend({ entry: { ...ENTRY, id: "inkling-2-mini", displayName: "Inkling 2 Mini" }, choice: "mlx", hardware: MAC, runtime: "installed", facts: ROOMY });
    expect(d).toEqual({
      refusal:
        "MLX is not available for Inkling 2 Mini yet; llama.cpp runs it. Use --backend llamacpp, or --backend auto.",
      exitCode: 2,
    });
  });

  test("models table rows say what auto runs", () => {
    const rows = backendRows([ENTRY], "auto");
    expect(rows[0]).toMatchObject({
      id: "qwen3.6-35b-a3b",
      llamacpp: "supported",
      mlx: "unavailable",
      auto: "llamacpp",
      note: "MLX is not available for this model yet; llama.cpp runs it.",
    });
  });

  test("macOS major from the Darwin release", () => {
    expect(macosMajorFromDarwin("23.6.0")).toBe(14);
    expect(macosMajorFromDarwin("24.1.0")).toBe(15);
    expect(macosMajorFromDarwin("25.0.0")).toBe(26);
    expect(macosMajorFromDarwin("x")).toBeNull();
  });
});

describe("a refused backend choice names where it came from", () => {
  test("env, saved per model, saved default: each says how to reset it; a typed flag adds nothing", async () => {
    const { backendChoiceOrigin } = await import("./manthan-node");
    expect(backendChoiceOrigin("env", "gemma-4-26b-a4b")).toContain("MANTHAN_BACKEND");
    expect(backendChoiceOrigin("model-config", "gemma-4-26b-a4b")).toContain("manthan backend auto --model gemma-4-26b-a4b");
    expect(backendChoiceOrigin("config", "gemma-4-26b-a4b")).toContain("manthan backend auto");
    expect(backendChoiceOrigin("flag", "gemma-4-26b-a4b")).toBe("");
    expect(backendChoiceOrigin("default", "gemma-4-26b-a4b")).toBe("");
  });
});
