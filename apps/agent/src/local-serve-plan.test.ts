import { afterEach, describe, expect, test } from "bun:test";
import { localCtxCheckpointArgs, localMemoryPlanActive, resolveLlamaSlotPlan } from "./runtime";

const KEYS = ["MANTHAN_MODE", "MANTHAN_LOCAL_MEMORY_PLAN", "LLAMA_PARALLEL", "MANTHAN_LOCAL_CTX_CHECKPOINTS"] as const;
const saved = Object.fromEntries(KEYS.map((k) => [k, process.env[k]]));
afterEach(() => {
  for (const k of KEYS) {
    if (saved[k] == null) delete process.env[k];
    else process.env[k] = saved[k];
  }
});

describe("local serve memory plan reaches the engine; connected mode is unchanged", () => {
  test("context checkpoints: local mode with a plan only", () => {
    expect(localCtxCheckpointArgs({ MANTHAN_LOCAL_CTX_CHECKPOINTS: "8" }, true)).toEqual(["--ctx-checkpoints", "8"]);
    expect(localCtxCheckpointArgs({ MANTHAN_LOCAL_CTX_CHECKPOINTS: "8" }, false)).toEqual([]);
    expect(localCtxCheckpointArgs({}, true)).toEqual([]);
    expect(localCtxCheckpointArgs({ MANTHAN_LOCAL_CTX_CHECKPOINTS: "x" }, true)).toEqual([]);
  });

  test("the plan flag is ignored outside local mode", () => {
    expect(localMemoryPlanActive({ MANTHAN_LOCAL_MEMORY_PLAN: "1" }, true)).toBe(true);
    expect(localMemoryPlanActive({ MANTHAN_LOCAL_MEMORY_PLAN: "1" }, false)).toBe(false);
    expect(localMemoryPlanActive({}, true)).toBe(false);
  });

  test("slots: local mode takes the planned count; connected mode keeps the RAM rule", () => {
    // A model path that does not exist (size 0): the RAM rule gives a fixed answer here.
    const opts = { modelPath: "/nonexistent/model.gguf", ctx: 65_536, modelId: "qwen3.5-9b" };
    process.env.LLAMA_PARALLEL = "2";
    process.env.MANTHAN_LOCAL_MEMORY_PLAN = "1";
    delete process.env.MANTHAN_MODE;
    const connected = resolveLlamaSlotPlan(opts);
    process.env.MANTHAN_MODE = "local";
    const local = resolveLlamaSlotPlan(opts);
    expect(local).toEqual({ requested: 2, safe: 2, effective: 2 });
    delete process.env.MANTHAN_LOCAL_MEMORY_PLAN;
    const localNoPlan = resolveLlamaSlotPlan(opts);
    delete process.env.MANTHAN_MODE;
    // Without the local plan both follow the existing rule, identically.
    expect(localNoPlan).toEqual(connected);
  });
});
