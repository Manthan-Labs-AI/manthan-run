/**
 * Model-gated fixes of the public build (8 Dec 2026 release campaign). PUBLIC BUILD ONLY: this file
 * comes from oss/overrides. Each fix is behind a named predicate (capabilities.ts) and another model
 * is asserted unchanged.
 *
 * - Gemma 4: f16 KV on Metal when the local serve memory plan budgeted it (RC12 decode-gap cells:
 *   q8_0 KV costs 23-32% decode).
 * - Inkling 2 Mini: the max_tokens cap never sends the RC13 empty-reply shape (budget 0 and no
 *   `reasoning_effort`); the boot block names the runtime Inkling really runs on (llama-latest).
 * - Inkling 2 Mini: the memory plan counts the calibrated compute buffer (RC14).
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { formatLlamaCppBaseline } from "../../../shared/llama-cpp-baseline";
import { MAC_CATALOG, getMacCatalogEntry } from "../../../shared/mac-catalog";
import { localMemoryComponents, localMemoryFit, planLocalServeMemory } from "../../../shared/local-serve-memory";
import { isGemma4Model } from "./capabilities";
import {
  capReasoningBudgetFieldsForMaxTokens,
  llamaCppBaselineLabelForModel,
  llamaPresetRuntime,
  llamaReasoningBudgetFields,
  localPlannedKvType,
} from "./runtime";

const GEMMA = "gemma-4-26b-a4b";
const INK = "inkling-2-mini";
const OTHER = "qwen3.5-9b";
const OTHER_REASONING = "nemotron-cascade-2";
const GIB = 1024 ** 3;

/** The environment `serve` hands the agent for a local start with a memory plan. */
function localPlanEnv(model: string, extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  return {
    MANTHAN_MODE: "local",
    MANTHAN_LOCAL_MEMORY_PLAN: "1",
    MANTHAN_LOCAL_KV_TYPE: "f16",
    MODEL: model,
    MANTHAN_LOCAL_MODEL_ID: model,
    ...extra,
  };
}

describe("Gemma 4: f16 KV on Metal from the local serve memory plan", () => {
  test("isGemma4Model: catalog ids, preset aliases and GGUF files; not the drafter or other models", () => {
    for (const id of [GEMMA, "gemma4-26b-a4b", "gemma-4-31b", "gemma-4-e4b", "/m/gemma-4-26B_q4_0-it.gguf"]) {
      expect(isGemma4Model(id), id).toBe(true);
    }
    for (const id of ["mtp-gemma-4-26B-A4B-it-Q8_0.gguf", OTHER, INK, "gemma-3-27b", "", null]) {
      expect(isGemma4Model(id), String(id)).toBe(false);
    }
  });

  test("the plan's f16 reaches Gemma 4 only, and only in local mode with a plan and no pin", () => {
    expect(localPlannedKvType(localPlanEnv(GEMMA))).toBe("f16");
    expect(localPlannedKvType(localPlanEnv(OTHER))).toBeNull();
    expect(localPlannedKvType(localPlanEnv(INK))).toBeNull();
    expect(localPlannedKvType({ ...localPlanEnv(GEMMA), MANTHAN_MODE: "connected" })).toBeNull();
    expect(localPlannedKvType({ ...localPlanEnv(GEMMA), MANTHAN_LOCAL_MEMORY_PLAN: "" })).toBeNull();
    expect(localPlannedKvType({ ...localPlanEnv(GEMMA), MANTHAN_LOCAL_KV_TYPE: "q4_0" })).toBeNull();
    expect(localPlannedKvType(localPlanEnv(GEMMA, { LLAMA_CACHE_TYPE_K: "q8_0" }))).toBeNull();
  });

  test("spawn KV: Gemma 4 f16/f16 with the plan; Gemma without it and every other model keep q8_0", () => {
    expect(llamaPresetRuntime(GEMMA, localPlanEnv(GEMMA))).toMatchObject({ cacheTypeK: "f16", cacheTypeV: "f16" });
    const { MANTHAN_LOCAL_KV_TYPE: _drop, ...noKv } = localPlanEnv(GEMMA);
    expect(llamaPresetRuntime(GEMMA, noKv)).toMatchObject({ cacheTypeK: "q8_0", cacheTypeV: "q8_0" });
    expect(llamaPresetRuntime(OTHER, localPlanEnv(OTHER))).toMatchObject({ cacheTypeK: "q8_0", cacheTypeV: "q8_0" });
    expect(llamaPresetRuntime(INK, localPlanEnv(INK))).toMatchObject({ cacheTypeK: "q8_0", cacheTypeV: "q8_0" });
    // A pinned KV type wins over the plan.
    expect(llamaPresetRuntime(GEMMA, localPlanEnv(GEMMA, { LLAMA_CACHE_TYPE_K: "q8_0", LLAMA_CACHE_TYPE_V: "q8_0" }))).toMatchObject({
      cacheTypeK: "q8_0",
      cacheTypeV: "q8_0",
    });
  });

  test("public catalog: Gemma 4 entries prefer f16 (sliding-window state follows it); no other entry does", () => {
    for (const e of MAC_CATALOG) {
      const gemma = e.llamaArch === "gemma4";
      expect(e.memory?.metalKvType, e.id).toBe(gemma ? "f16" : undefined);
      expect(e.memory?.fixedStateIsKv, e.id).toBe(gemma ? true : undefined);
    }
    expect(getMacCatalogEntry(GEMMA)!.memory!.metalKvType).toBe("f16");
  });

  test("RC12 shape (32 GB, about 20 GiB for the model): f16 at the q8_0 plan's context, budgeted in full", () => {
    const e = getMacCatalogEntry(GEMMA)!;
    const b = e.builds[0]!;
    const base = { ramGb: 32, wiredCapGb: 21.3, availableGb: 23.3, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, ctx: 65_536 };
    const q8 = planLocalServeMemory(base);
    const pref = planLocalServeMemory({ ...base, preferredKvType: e.memory!.metalKvType });
    expect(q8.kvType).toBe("q8_0");
    expect(pref.kvType).toBe("f16");
    expect(pref.ctx).toBe(q8.ctx);
    // KV and the sliding-window state are counted at f16 (2 / 1.0625 of q8_0 per token and slot;
    // plan components are rounded to 0.01 GiB).
    const perTokenRatio = (pref.components.kv / (pref.ctx * pref.slots)) / (q8.components.kv / (q8.ctx * q8.slots));
    expect(perTokenRatio).toBeCloseTo(2 / 1.0625, 1);
    expect(pref.components.state / pref.slots / (q8.components.state / q8.slots)).toBeCloseTo(2 / 1.0625, 1);
    expect(pref.overBudget).toBe(false);
    expect(pref.requiredGb).toBeLessThanOrEqual(pref.budgetGb + 0.01);
    // The refusal decision is unchanged: its minimum stays the q8_0 one.
    const { ctx: _c, ...fitIn } = base;
    expect(localMemoryFit({ ...fitIn, preferredKvType: "f16" })).toEqual(localMemoryFit(fitIn));
  });
});

describe("Inkling 2 Mini: the max_tokens cap never leaves an empty reply", () => {
  let saved: string | undefined;
  beforeEach(() => {
    saved = process.env.LLAMA_REASONING;
    process.env.LLAMA_REASONING = "on";
  });
  afterEach(() => {
    if (saved === undefined) delete process.env.LLAMA_REASONING;
    else process.env.LLAMA_REASONING = saved;
  });

  test("thinking on with a max_tokens too small to think: Inkling's verified thinking-off fields, never budget 0", () => {
    const off = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "none" });
    expect(off).toEqual({ chat_template_kwargs: { enable_thinking: false, reasoning_effort: "none" }, reasoning_budget_tokens: -1, reasoning_budget_message: "" });
    for (const effort of ["low", "medium", "high"]) {
      for (const maxTok of [32, 64, 100, 127]) {
        const f = capReasoningBudgetFieldsForMaxTokens(llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: effort }), maxTok)!;
        expect(f, `${effort} ${maxTok}`).toEqual(off!);
      }
    }
  });

  test("a cap that leaves room keeps Inkling thinking at its level; a large max_tokens changes nothing", () => {
    const f = capReasoningBudgetFieldsForMaxTokens(llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "high" }), 256)!;
    expect(f.reasoning_budget_tokens).toBe(128);
    expect(f.chat_template_kwargs).toEqual({ enable_thinking: true, reasoning_effort: "high" });
    expect(f.reasoning_budget_end_tag).toBe("<|end_message|>");
    const full = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "high" });
    expect(capReasoningBudgetFieldsForMaxTokens(full, 8192)).toEqual(full);
  });

  test("another reasoning model keeps the generic cap (budget 0, enable_thinking false)", () => {
    const f = capReasoningBudgetFieldsForMaxTokens(llamaReasoningBudgetFields({ modelId: OTHER_REASONING, reasoningEffort: "high" }), 64)!;
    expect(f.reasoning_budget_tokens).toBe(0);
    expect(f.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(f.reasoning_budget_message).toBe("");
  });
});

describe("Inkling 2 Mini: the boot block names the runtime it runs on", () => {
  test("Inkling prints llama-latest v1.1.0-manthan1; another model keeps the default pin label", () => {
    expect(llamaCppBaselineLabelForModel(INK)).toBe("llama.cpp v1.1.0 commit 1715275 binaries v1.1.0-manthan1 + v1.1.0-required-tool-grammar");
    expect(llamaCppBaselineLabelForModel(OTHER)).toBe(formatLlamaCppBaseline());
    expect(llamaCppBaselineLabelForModel(OTHER)).toContain("b11146-slotckpt1");
  });
});

describe("Inkling 2 Mini: memory plan counts the calibrated compute buffer (RC14)", () => {
  const ink = getMacCatalogEntry(INK)!;
  const build = ink.builds[0]!;

  test("compute grows with one slot's context; the catalog carries the RC14 calibration", () => {
    expect(ink.memory!.computeBytesPerSlotCtxToken).toBe(110_000);
    expect(ink.memory!.computeBaseGib).toBe(0.75);
    const at = (ctx: number, slots: number) =>
      localMemoryComponents({ weightsBytes: build.sizeBytes, arch: ink.memory!, ctx, slots, ctxCheckpoints: 2, cacheRamMib: 0 }).compute;
    expect(at(32_768, 2)).toBeCloseTo(0.75 + (32_768 * 110_000) / GIB, 9);
    expect(at(32_768, 1)).toBeCloseTo(at(32_768, 2), 9);
    expect(at(65_536, 1)).toBeGreaterThan(at(32_768, 2));
  });

  test("the RC14 plans cover what was measured (2 x 32,768: about 21.7 GiB; 1 x 65,536: at most about 24.6)", () => {
    const parts = (ctx: number, slots: number, ckpt: number, cacheRamMib: number) =>
      localMemoryComponents({ weightsBytes: build.sizeBytes, arch: ink.memory!, ctx, slots, ctxCheckpoints: ckpt, cacheRamMib });
    const sum = (c: ReturnType<typeof parts>) => c.weights + c.kv + c.state + c.checkpoints + c.compute + c.promptCache;
    // Calibration doc section 4: plans of about 22.9 and 26.2 GiB.
    expect(sum(parts(32_768, 2, 2, 522))).toBeGreaterThanOrEqual(21.7);
    expect(sum(parts(32_768, 2, 2, 522))).toBeCloseTo(22.9, 1);
    expect(sum(parts(65_536, 1, 4, 777))).toBeGreaterThanOrEqual(24.6);
    expect(Math.abs(sum(parts(65_536, 1, 4, 777)) - 26.2)).toBeLessThan(0.1);
  });

  test("RC14 shape (32 GB, about 22.3 GB free): no longer the 65,536 x 1 plan that drove memory pressure 2", () => {
    const p = planLocalServeMemory({
      ramGb: 32,
      wiredCapGb: 21.3,
      availableGb: 22.3,
      weightsBytes: build.sizeBytes,
      arch: ink.memory!,
      nativeCtx: ink.nativeContext,
      ctx: 65_536,
      minCtx: ink.minUsableContext,
    });
    expect(p.ctx === 65_536 && p.slots === 1 && !p.overBudget).toBe(false);
    // At about 22 GB free the smallest usable setting (20,480 x 1) does not fit: serve refuses
    // with "close apps" (the honest result of the safety limits); with 24 GB free it starts there.
    const fit = (availableGb: number) =>
      localMemoryFit({ ramGb: 32, wiredCapGb: 21.3, availableGb, weightsBytes: build.sizeBytes, arch: ink.memory!, nativeCtx: ink.nativeContext, minCtx: ink.minUsableContext });
    expect(fit(22).verdict).toBe("close_apps");
    expect(fit(24).verdict).toBe("fits_now");
    expect(fit(24).minimum).toMatchObject({ ctx: 20_480, slots: 1 });
  });

  test("another model's compute estimate is unchanged (generic: 0.25 GiB + 1 GiB per million tokens of total context)", () => {
    const q = getMacCatalogEntry(OTHER)!;
    const c = localMemoryComponents({ weightsBytes: q.builds[0]!.sizeBytes, arch: q.memory!, ctx: 65_536, slots: 2, ctxCheckpoints: 2, cacheRamMib: 0 }).compute;
    expect(c).toBeCloseTo(0.25 + (65_536 * 2) / 1e6, 9);
  });
});
