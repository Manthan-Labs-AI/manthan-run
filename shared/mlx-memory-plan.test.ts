import { describe, expect, test } from "bun:test";
import { LOCAL_MEMORY_CALIBRATION, localMemoryFit, localMemoryRefusal, planLocalServeMemory } from "./local-serve-memory";
import { MLX_ALLOCATOR_CACHE_LIMIT_GIB, MLX_MEMORY_CALIBRATION, mlxAllocatorCacheLimitBytes, mlxMemoryFit, mlxServePlanEnv, planMlxServeMemory } from "./mlx-memory-plan";
import { mlxQualificationFor, mlxWeightsBytes } from "./mac-mlx";

const GIB = 1024 ** 3;
// Qwen3.6 35B-A3B-like facts: 10 full-attention layers, 2 KV heads x 256, q8_0 rate (catalog form).
const ARCH = { kvBytesPerToken: Math.round(10 * 2 * 2 * 256 * 1.0625), fixedStateGb: 0.06 };

describe("MLX calibration never weakens a llama.cpp limit", () => {
  test("every component factor is at least llama.cpp's; margins, floors and caps are unchanged", () => {
    const k = MLX_MEMORY_CALIBRATION;
    const l = LOCAL_MEMORY_CALIBRATION;
    expect(k.engineOverheadGib).toBeGreaterThanOrEqual(l.engineOverheadGib + MLX_ALLOCATOR_CACHE_LIMIT_GIB);
    for (const key of ["weightsFactor", "kvFactor", "stateFactor", "computeBaseGib", "computePerMTokGib", "loadPeakShareOfWeights", "loadPeakMinGib"] as const) {
      expect(k[key], key).toBeGreaterThanOrEqual(l[key]);
    }
    for (const key of ["liveMarginMinGib", "liveMarginRamShare", "tightLiveMarginMinGib", "tightLiveMarginRamShare", "hardFloorMinGib", "hardFloorRamShare", "promptCacheMaxMib", "promptCacheMinMib", "minUsableCtx"] as const) {
      expect(k[key], key).toBe(l[key]);
    }
    // 16-bit KV is twice the q8_0 rate (2 / 1.0625 rounded up).
    expect(k.kvFactor).toBeGreaterThanOrEqual(2 / 1.0625);
    expect(k.slotOptions).toEqual([1]);
    expect(k.checkpointSteps).toEqual([0]);
  });

  test("the same weights need more memory on MLX than on llama.cpp", () => {
    const facts = { ramGb: 32, wiredCapGb: 21.3, availableGb: 24 };
    const base = { ...facts, arch: ARCH, nativeCtx: 262144, minCtx: 8192 };
    const llama = localMemoryFit({ ...base, weightsBytes: 18 * GIB });
    const mlx = mlxMemoryFit({ ...base, safetensorsBytes: 18 * GIB });
    expect(mlx.minimum.requiredGb).toBeGreaterThan(llama.minimum.requiredGb);
    expect(mlx.minimum.slots).toBe(1);
    expect(mlx.minimum.ctxCheckpoints).toBe(0);
  });
});

describe("MLX memory math", () => {
  test("components: weights + runtime + allocator cache, 16-bit KV, compute, load peak", () => {
    const plan = planMlxServeMemory({ ramGb: 64, wiredCapGb: 48, availableGb: 50, safetensorsBytes: 10 * GIB, arch: { kvBytesPerToken: 1000, fixedStateGb: 0 }, nativeCtx: 131072, ctx: 32768, ctxTyped: true, minCtx: 8192 });
    expect(plan.slots).toBe(1);
    expect(plan.ctx).toBe(32768);
    expect(plan.components.weights).toBeCloseTo(10 + 2.0, 2);
    expect(plan.components.kv).toBeCloseTo((32768 * 1000 * 2) / GIB, 2);
    expect(plan.components.compute).toBeCloseTo(0.5 + (32768 / 1e6) * 2, 2);
    expect(plan.loadPeakGb).toBeCloseTo(1.0, 2);
    expect(plan.overBudget).toBe(false);
    expect(plan.cacheRamMib).toBe(2048);
  });

  test("verdicts and refusal text are the llama.cpp ones", () => {
    const fit = mlxMemoryFit({ ramGb: 16, wiredCapGb: 10.7, availableGb: 8, safetensorsBytes: 20.4e9, arch: ARCH, nativeCtx: 262144, minCtx: 8192 });
    expect(fit.verdict).toBe("too_large");
    const text = localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "MLX", fit, alternative: null, stage: "before-download" });
    expect(text.split("\n")[0]).toBe("Qwen3.6 35B-A3B (MLX) does not fit in the memory of this Mac, even with nothing else running.");
    expect(text).toContain("Nothing was downloaded or loaded.");
    const occupied = mlxMemoryFit({ ramGb: 64, wiredCapGb: 48, availableGb: 12, safetensorsBytes: 10 * GIB, arch: ARCH, nativeCtx: 262144, minCtx: 8192 });
    expect(occupied.verdict).toBe("close_apps");
  });

  test("a pinned conversion's weight size feeds the plan", () => {
    expect(mlxWeightsBytes(mlxQualificationFor("qwen3.6-35b-a3b"))).toBe(20_402_204_271);
    expect(mlxWeightsBytes(mlxQualificationFor("qwen3.5-9b"))).toBe(5_950_221_072);
    expect(mlxWeightsBytes(mlxQualificationFor("gpt-oss-20b"))).toBe(13_761_325_828);
    expect(mlxWeightsBytes(mlxQualificationFor("gemma-4-26b-a4b"))).toBe(15_786_714_692);
    expect(mlxWeightsBytes(mlxQualificationFor("inkling-2-mini"))).toBe(0);
  });

  test("plan env: one request, snapshot budget, allocator cap", () => {
    const plan = planLocalServeMemory({ ramGb: 64, weightsBytes: GIB, arch: ARCH, nativeCtx: 32768, ctx: 32768, calibration: MLX_MEMORY_CALIBRATION, slots: 1 });
    expect(mlxServePlanEnv(plan)).toEqual({
      MANTHAN_LOCAL_MEMORY_PLAN: "1",
      LLAMA_PARALLEL: "1",
      MLX_PROMPT_CACHE_BYTES: String(plan.cacheRamMib * 1024 * 1024),
      MANTHAN_MLX_CACHE_LIMIT_BYTES: String(mlxAllocatorCacheLimitBytes()),
    });
    expect(mlxAllocatorCacheLimitBytes()).toBe(GIB);
  });
});
