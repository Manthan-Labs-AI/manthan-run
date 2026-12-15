import { describe, expect, test } from "bun:test";
import { getMacCatalogEntry } from "./mac-catalog";
import { CTX_LADDER, kvBytesPerTokenQ8, macBudgets, macPracticalCtxCap, type MacArchFacts } from "./mac-memory-model";
import {
  LOCAL_MEMORY_CALIBRATION,
  localHardFloorGb,
  localLoadAvailableGb,
  localLoadPeakGb,
  localServeCommand,
  localMemoryAlternative,
  localMemoryBudget,
  localMemoryComponents,
  localMemoryDecision,
  localMemoryFit,
  localMemoryPlanLine,
  localMemoryRefusal,
  localMemoryRequiredGb,
  localMemoryTightWarning,
  localGbToFree,
  localMinUsableCtx,
  localRefusalIsOccupied,
  localDefaultWiredCapGb,
  localRestartAvailableGb,
  localResidentModelCreditGb,
  localAvailableWithResidentGb,
  localStartFileCacheBaselineGb,
  LOCAL_RESTART_CREDIT_WINDOW_MS,
  planLocalServeMemory,
  shellArg,
  type LocalMemoryCandidate,
  type LocalMemoryFit,
  type LocalServeMemoryPlan,
} from "./local-serve-memory";

/**
 * Inkling 2 Mini is in the public catalog only (oss/overrides/shared/mac-catalog.ts). In the
 * account tree the same facts come from this copy; in the public tree the test checks they match.
 */
const INKLING_FALLBACK = {
  nativeContext: 1_048_576,
  minUsableContext: 20_480,
  memory: {
    kvBytesPerToken: kvBytesPerTokenQ8(8, 8, 128),
    fixedStateGb: Math.round(((40 * 2 * 8 * 128 * 1.0625 * (1024 + 2048)) / 1e9) * 1000) / 1000,
    // Calibrated from a recorded 32 GB M1 Pro run, 8 Dec 2026.
    computeBaseGib: 0.75,
    computeBytesPerSlotCtxToken: 110_000,
  },
  builds: [{ quant: "UD-Q4_K_M", sizeBytes: 16_610_544_608 }],
};

type Target = {
  id: string;
  nativeContext: number;
  minUsableContext?: number;
  memory: Pick<MacArchFacts, "kvBytesPerToken" | "fixedStateGb">;
  builds: Array<{ quant: string; sizeBytes: number }>;
};

function target(id: string, quants: string[] | null): Target {
  const e = getMacCatalogEntry(id);
  if (!e) {
    expect(id).toBe("inkling-2-mini");
    return { id, ...INKLING_FALLBACK };
  }
  expect(e.memory).toBeTruthy();
  const builds = e.builds.filter((b) => !quants || quants.includes(b.quant)).map((b) => ({ quant: b.quant, sizeBytes: b.sizeBytes }));
  if (quants) expect(builds.map((b) => b.quant).sort()).toEqual([...quants].sort());
  return { id, nativeContext: e.nativeContext, minUsableContext: e.minUsableContext, memory: e.memory!, builds };
}

const TARGETS: Target[] = [
  target("qwen3.5-9b", null),
  target("gpt-oss-20b", null),
  target("gemma-4-26b-a4b", null),
  target("inkling-2-mini", null),
  target("qwen3.6-35b-a3b", ["UD-IQ3_XXS", "UD-IQ4_XS", "Q4_K_M"]),
];
const RAMS = [16, 24, 32, 48];
/** Free memory now, GiB: unknown, an idle Mac, a busy desktop, a nearly full one. */
const FREE = (ram: number): Array<number | null> => [null, ram * 0.8, ram * 0.45, Math.max(2, ram * 0.2)];

function offeredCtx(t: Target, ram: number): number {
  return Math.min(t.nativeContext, macPracticalCtxCap(ram));
}

function plan(t: Target, b: { sizeBytes: number }, ram: number, availableGb: number | null, extra: Partial<Parameters<typeof planLocalServeMemory>[0]> = {}): LocalServeMemoryPlan {
  return planLocalServeMemory({
    ramGb: ram,
    availableGb,
    weightsBytes: b.sizeBytes,
    arch: t.memory,
    nativeCtx: t.nativeContext,
    ctx: offeredCtx(t, ram),
    minCtx: localMinUsableCtx(t),
    ...extra,
  });
}

function fitOf(t: Target, b: { sizeBytes: number }, ram: number, availableGb: number | null, extra: Partial<Parameters<typeof localMemoryFit>[0]> = {}): LocalMemoryFit {
  return localMemoryFit({
    ramGb: ram,
    availableGb,
    weightsBytes: b.sizeBytes,
    arch: t.memory,
    nativeCtx: t.nativeContext,
    minCtx: localMinUsableCtx(t),
    ...extra,
  });
}

describe("local serve memory plan: five models x builds x RAM x free memory", () => {
  test("inkling facts match the public catalog when it is present", () => {
    const e = getMacCatalogEntry("inkling-2-mini");
    if (!e) return;
    expect(e.memory!.kvBytesPerToken).toBe(INKLING_FALLBACK.memory.kvBytesPerToken);
    expect(e.memory!.fixedStateGb).toBe(INKLING_FALLBACK.memory.fixedStateGb);
    expect(e.memory!.computeBaseGib).toBe(INKLING_FALLBACK.memory.computeBaseGib);
    expect(e.memory!.computeBytesPerSlotCtxToken).toBe(INKLING_FALLBACK.memory.computeBytesPerSlotCtxToken);
    expect(e.nativeContext).toBe(INKLING_FALLBACK.nativeContext);
    expect(e.minUsableContext).toBe(INKLING_FALLBACK.minUsableContext);
    expect(e.builds.map((b) => [b.quant, b.sizeBytes])).toEqual(INKLING_FALLBACK.builds.map((b) => [b.quant, b.sizeBytes]));
  });

  for (const t of TARGETS) {
    for (const b of t.builds) {
      test(`${t.id} ${b.quant}`, () => {
        for (const ram of RAMS) {
          let prevEstimate = Infinity;
          for (const free of FREE(ram)) {
            const p = plan(t, b, ram, free);
            const label = `${t.id} ${b.quant} ram=${ram} free=${free}`;
            const static_ = macBudgets(ram);
            // Shape: 1 or 2 slots, a ladder context no larger than offered, components add up.
            expect([1, 2], label).toContain(p.slots);
            expect(p.ctx, label).toBeLessThanOrEqual(offeredCtx(t, ram));
            const minCtx = Math.min(localMinUsableCtx(t), p.offeredCtx);
            expect(p.ctx === p.offeredCtx || p.ctx === minCtx || (CTX_LADDER as readonly number[]).includes(p.ctx), label).toBe(true);
            // Never below the smallest usable context (8,192, or the catalog floor).
            expect(p.ctx, label).toBeGreaterThanOrEqual(minCtx);
            // The plan and the policy agree: the plan fits exactly when the smallest usable setting does.
            expect(p.overBudget, label).toBe(fitOf(t, b, ram, free).verdict !== "fits_now");
            const c = p.components;
            expect(Math.abs(c.weights + c.kv + c.state + c.checkpoints + c.compute + c.promptCache - p.estimatedGb), label).toBeLessThan(0.05);
            expect(p.cacheRamMib, label).toBeLessThanOrEqual(LOCAL_MEMORY_CALIBRATION.promptCacheMaxMib);
            expect(p.budgetGb, label).toBeLessThanOrEqual(Math.max(static_.recBudget, static_.minBudget) + 0.01);
            if (!p.overBudget) {
              // Never over the budget (the load peak included), and macOS and apps keep at least max(6 GB, 20% of RAM).
              expect(p.estimatedGb, label).toBeLessThanOrEqual(p.budgetGb + 0.01);
              expect(p.requiredGb, label).toBeLessThanOrEqual(p.budgetGb + 0.01);
              expect(p.requiredGb, label).toBeGreaterThanOrEqual(p.estimatedGb - 0.01);
              expect(ram - p.estimatedGb, label).toBeGreaterThanOrEqual(Math.max(6, 0.2 * ram) - 0.01);
              if (free != null) {
                const margin = Math.max(LOCAL_MEMORY_CALIBRATION.liveMarginMinGib, LOCAL_MEMORY_CALIBRATION.liveMarginRamShare * ram);
                expect(p.estimatedGb, label).toBeLessThanOrEqual(free - margin + 0.01);
              }
              // Context goes last: a lowered context means slots, checkpoints and cache went first.
              if (p.steppedDown) {
                expect(p.slots, label).toBe(1);
                expect(p.cacheRamMib, label).toBe(0);
                // ... and the smallest configuration at the next larger context did not fit.
                const larger = [p.offeredCtx, ...CTX_LADDER].filter((x) => x > p.ctx && x <= p.offeredCtx).sort((a, b) => a - b)[0]!;
                const smallest = localMemoryComponents({
                  weightsBytes: b.sizeBytes,
                  arch: t.memory,
                  ctx: larger,
                  slots: 1,
                  ctxCheckpoints: (t.memory.fixedStateGb ?? 0) > 0 ? Math.min(...LOCAL_MEMORY_CALIBRATION.checkpointSteps) : null,
                  cacheRamMib: 0,
                });
                expect(localMemoryRequiredGb(smallest, localLoadPeakGb(b.sizeBytes)), label).toBeGreaterThan(p.budgetGb - 0.01);
              }
            } else {
              // Flagged, smallest everything except the context, and the line says so.
              expect(p.slots, label).toBe(1);
              expect(p.cacheRamMib, label).toBe(0);
              expect(localMemoryPlanLine(p), label).toMatch(/more than/);
            }
            // Less free memory never plans more memory (free list goes from most to least).
            if (free != null && !p.overBudget) {
              expect(p.estimatedGb, label).toBeLessThanOrEqual(prevEstimate + 0.01);
              prevEstimate = p.estimatedGb;
            }
          }
        }
      });
    }
  }
});

describe("local serve memory plan: the cases behind the fix", () => {
  const q9 = TARGETS[0]!;
  const q9q4 = q9.builds.find((b) => b.quant === "Q4_K_M")!;

  test("qwen3.5-9b on 32 GB keeps the catalog's 65,536 context, far under the 17 GiB the RC7 engine pinned", () => {
    // RC7: 8 slots x 65,536 plus an 8 GiB prompt cache pinned about 17 GiB beyond baseline.
    const idle = plan(q9, q9q4, 32, null);
    expect(idle.ctx).toBe(65_536);
    expect(idle.overBudget).toBe(false);
    expect(idle.slots).toBeLessThanOrEqual(2);
    expect(idle.estimatedGb).toBeLessThan(idle.budgetGb);
    expect(idle.estimatedGb).toBeLessThan(13);
    // The desktop of the GPU run: about 15.4 GiB free before the start.
    const busy = plan(q9, q9q4, 32, 15.4);
    expect(busy.ctx).toBe(65_536);
    expect(busy.overBudget).toBe(false);
    expect(busy.estimatedGb).toBeLessThanOrEqual(15.4 - 3.2 + 0.01);
  });

  test("qwen3.5-9b on 16 GB steps down when memory is short", () => {
    const p32 = plan(q9, q9q4, 32, null);
    const p16 = plan(q9, q9q4, 16, null);
    expect(p16.estimatedGb).toBeLessThan(p32.estimatedGb);
    expect(p16.budget).toBe("minimum");
    const busy = plan(q9, q9q4, 16, 9, { ctx: 65_536 });
    expect(busy.overBudget).toBe(false);
    expect(busy.steppedDown).toBe(true);
    expect(busy.ctx).toBeLessThanOrEqual(32_768);
    expect(busy.slots).toBe(1);
    expect(localMemoryPlanLine(busy)).toMatch(/Context lowered from 65,536 to fit the memory free right now\./);
    expect(localMemoryPlanLine(busy)).toMatch(/stored at (8|16)-bit/);
    // Below 32K the line says coding clients need more; at or above it, it does not.
    const coding = /Coding clients such as Claude Code/;
    if (busy.ctx < 32_768) expect(localMemoryPlanLine(busy)).toMatch(coding);
    else expect(localMemoryPlanLine(busy)).not.toMatch(coding);
    // A deterministic case below 32K (very little free memory): the note must be there.
    let tiny: LocalServeMemoryPlan | undefined;
    for (const t of TARGETS) {
      for (const bld of t.builds) {
        for (let free = 30; free >= 4 && !tiny; free -= 0.5) {
          const p = plan(t, bld, 32, free, { ctx: 65_536 });
          if (p.steppedDown && p.ctx < 32_768 && !p.overBudget) tiny = p;
        }
      }
    }
    expect(tiny).toBeDefined();
    expect(localMemoryPlanLine(tiny!)).toMatch(coding);
  });

  test("a large model on 32 GB keeps headroom for macOS and apps; Q4_K_M does not fit the measured Metal limit", () => {
    const q36 = TARGETS[4]!;
    for (const b of q36.builds) {
      // 21.33 GiB: the Metal working-set limit measured on the M1 Pro 32 GB.
      const p = plan(q36, b, 32, null, { wiredCapGb: 21.33 });
      expect(p.overBudget).toBe(b.quant === "Q4_K_M");
      if (!p.overBudget) expect(32 - p.requiredGb).toBeGreaterThanOrEqual(6.4);
    }
  });

  test("a typed context is never lowered; an over-budget plan is flagged", () => {
    const p = plan(q9, q9q4, 16, 6, { ctx: 131_072, ctxTyped: true });
    expect(p.ctx).toBe(131_072);
    expect(p.overBudget).toBe(true);
    expect(localMemoryPlanLine(p)).toMatch(/more than is free right now/);
  });

  test("pinned slots and prompt cache are kept and counted", () => {
    const p = plan(q9, q9q4, 32, null, { slots: 1, cacheRamMib: 0 });
    expect(p.slots).toBe(1);
    expect(p.cacheRamMib).toBe(0);
    expect(p.components.promptCache).toBe(0);
  });

  test("architecture changes the KV: hybrid and SWA layers are not counted as dense attention", () => {
    const one = (t: Target) =>
      localMemoryComponents({ weightsBytes: 0, arch: t.memory, ctx: 65_536, slots: 1, ctxCheckpoints: null, cacheRamMib: 0 }).kv;
    // Qwen3.5 9B: 8 of 32 layers keep a growing KV; gpt-oss: 12 of 24 (the rest slide).
    expect(one(q9)).toBeCloseTo((65_536 * kvBytesPerTokenQ8(8, 4, 256)) / 1024 ** 3, 5);
    const f16 = localMemoryComponents({ weightsBytes: 0, arch: q9.memory, ctx: 65_536, slots: 1, ctxCheckpoints: null, cacheRamMib: 0, kvType: "f16" }).kv;
    expect(f16 / one(q9)).toBeCloseTo(2 / 1.0625, 5);
  });

  test("budget: the static fit-model budget, capped by the memory free now less a margin", () => {
    const b = localMemoryBudget({ ramGb: 32, availableGb: 15.4 });
    expect(b.recommended).toBeCloseTo(15.4 - 3.2, 5);
    expect(localMemoryBudget({ ramGb: 32 }).recommended).toBeCloseTo(macBudgets(32).recBudget, 5);
  });

  test("the start line: one line, plain words, the chosen context, slots and the estimate", () => {
    const line = localMemoryPlanLine(plan(q9, q9q4, 32, 15.4));
    expect(line.split("\n")).toHaveLength(1);
    expect(line).toMatch(/^\[manthan\] Memory plan: context 65,536 tokens, 2 requests at a time, about \d+\.\d+ GB of the \d+\.\d+ GB the model may use now \(weights 5\.\d\d GB, context /);
    expect(line).toMatch(/; up to \d+\.\d+ GB while it loads\)\.$/);
    expect(line).not.toMatch(/llama|slot|kv|cache-ram|GiB/i);
  });
});

describe("local memory policy: refuse what does not fit, say why, suggest what does", () => {
  const q9 = TARGETS[0]!;
  const gptoss = TARGETS[1]!;
  const ink = TARGETS[3]!;
  const q36 = TARGETS[4]!;
  const q36b = (quant: string) => q36.builds.find((b) => b.quant === quant)!;
  /** The measured Metal working set of a 32 GB Mac (about two thirds of RAM). */
  const WIRED32 = 21.33;
  const asCandidate = (t: Target): LocalMemoryCandidate => {
    const e = getMacCatalogEntry(t.id);
    return {
      id: t.id,
      displayName: e?.displayName ?? t.id,
      family: e?.family ?? t.id,
      developer: e?.developer ?? "",
      nativeContext: t.nativeContext,
      minUsableContext: t.minUsableContext,
      memory: t.memory,
      builds: e ? e.builds.map((b) => ({ quant: b.quant, sizeBytes: b.sizeBytes })) : t.builds,
    };
  };
  const fitFor = (ram: number, free: number | null, wired: number | null = null) => (c: LocalMemoryCandidate, b: { sizeBytes: number }) =>
    localMemoryFit({ ramGb: ram, availableGb: free, wiredCapGb: wired, weightsBytes: b.sizeBytes, arch: c.memory!, nativeCtx: c.nativeContext, minCtx: localMinUsableCtx(c) });

  test("the minimum viable configuration: 1 slot, fewest checkpoints, no prompt cache, smallest usable context", () => {
    const f = fitOf(q9, q9.builds[0]!, 32, null);
    expect(f.minimum).toMatchObject({ ctx: 8192, slots: 1, cacheRamMib: 0, ctxTyped: false });
    expect(f.minimum.ctxCheckpoints).toBe(Math.min(...LOCAL_MEMORY_CALIBRATION.checkpointSteps));
    // Inkling's catalog floor (20,480) is its smallest usable context; the plan never goes below it.
    expect(localMinUsableCtx(ink)).toBe(20_480);
    expect(fitOf(ink, ink.builds[0]!, 32, null).minimum.ctx).toBe(20_480);
    const squeezed = plan(ink, ink.builds[0]!, 48, 26, { ctx: 131_072 });
    expect(squeezed.ctx).toBeGreaterThanOrEqual(20_480);
    // A model whose native context is smaller than the floor uses its native context.
    expect(localMinUsableCtx({ nativeContext: 4096 })).toBe(4096);
    // A typed context is the minimum (never lowered).
    expect(fitOf(q9, q9.builds[0]!, 32, null, { ctx: 131_072, ctxTyped: true }).minimum).toMatchObject({ ctx: 131_072, ctxTyped: true });
  });

  test("physical memory: does not fit this Mac even with nothing else running, whatever is free", () => {
    for (const free of [null, 6, 14.8, 30]) {
      const f = fitOf(q36, q36b("Q4_K_M"), 32, free, { wiredCapGb: WIRED32 });
      expect(f.verdict).toBe("too_large");
      expect(f.minimum.requiredGb).toBeGreaterThan(f.macBudgetGb);
      expect(f.toFreeGb).toBeNull();
    }
    const f = fitOf(q36, q36b("Q4_K_M"), 32, 14.8, { wiredCapGb: WIRED32 });
    const msg = localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "Q4_K_M", fit: f, alternative: null, stage: "before-download" });
    expect(msg).toMatch(/^Qwen3\.6 35B-A3B \(Q4_K_M\) does not fit in the memory of this Mac, even with nothing else running\./);
    expect(msg).toMatch(/smallest usable setting \(8,192 tokens of context, 1 request at a time, no prompt cache\) it needs about \d+\.\d GB, including about \d\.\d\d GB used only while it loads\./);
    expect(msg).toMatch(/This Mac \(32 GB\) can give a model at most about \d+\.\d GB; the rest stays with macOS\. Closing apps will not help\./);
    expect(msg).toMatch(/Nothing was downloaded or loaded\.$/);
    expect(msg).not.toMatch(/other applications|close apps to free/);
    expect(msg).not.toMatch(/llama|slot|kv|GiB|—|–/i);
  });

  test("memory occupied by other applications: fits after closing apps, with how much to free", () => {
    const f = fitOf(gptoss, gptoss.builds[0]!, 32, 14.8, { wiredCapGb: WIRED32 });
    expect(f.verdict).toBe("close_apps");
    expect(f.minimum.requiredGb).toBeLessThanOrEqual(f.macBudgetGb);
    expect(f.freeBudgetGb).toBeCloseTo(14.8 - 3.2, 1);
    expect(f.toFreeGb).toBeCloseTo(f.minimum.requiredGb - f.freeBudgetGb!, 1);
    // Closing that much makes it fit now.
    expect(fitOf(gptoss, gptoss.builds[0]!, 32, 14.8 + f.toFreeGb! + 0.01, { wiredCapGb: WIRED32 }).verdict).toBe("fits_now");
    const msg = localMemoryRefusal({ displayName: "gpt-oss 20B", quant: "MXFP4", fit: f, alternative: null, stage: "before-download" });
    expect(msg).toMatch(/^gpt-oss 20B \(MXFP4\) needs more memory than is free right now: other applications are using it\./);
    expect(msg).toMatch(/Free now: 15\.9 GB\. Manthan keeps 3\.44 GB of that for macOS, which leaves 12\.4 GB for the model\./);
    expect(msg).toMatch(/It fits this Mac with fewer apps open: close apps to free about \d+(\.\d)? GB, then run the same command again\./);
    expect(msg).not.toMatch(/even with nothing else running/);
    // The override would start it: printed only as "Advanced".
    expect(f.tightAllowed).toBe(true);
    expect(msg).toMatch(/\n  Advanced: if you know this estimate is too cautious for your Mac, add --allow-tight-memory\./);
    expect(localMemoryRefusal({ displayName: "x", quant: "q", fit: f, alternative: null, stage: "before-load" })).toMatch(/The model was not loaded\.$/);
  });

  test("fits now: the plan starts without a refusal", () => {
    const f = fitOf(q9, q9.builds[0]!, 32, 14.8, { wiredCapGb: WIRED32 });
    expect(f.verdict).toBe("fits_now");
    expect(localMemoryDecision(f, false)).toBe("start");
    expect(localMemoryDecision(f, true)).toBe("start");
    expect(f.tightAllowed).toBe(false);
  });

  test("a smaller build of the same model is suggested: Qwen3.6 Q4_K_M -> UD-IQ4_XS or UD-IQ3_XXS", () => {
    const candidates = TARGETS.map(asCandidate);
    const entry = asCandidate(q36);
    const alt = (free: number | null) => {
      const f = fitOf(q36, q36b("Q4_K_M"), 32, free, { wiredCapGb: WIRED32 });
      return { f, a: localMemoryAlternative({ entry, build: q36b("Q4_K_M"), refusal: f.verdict, candidates, fitFor: fitFor(32, free, WIRED32) }) };
    };
    // Plenty free: the largest smaller build that fits now.
    const roomy = alt(22.5);
    expect(roomy.a).toMatchObject({ id: "qwen3.6-35b-a3b", quant: "UD-IQ4_XS", sameModel: true, verdict: "fits_now" });
    // Less free: a smaller one.
    const busy = alt(18);
    expect(busy.a).toMatchObject({ id: "qwen3.6-35b-a3b", quant: "UD-IQ3_XXS", sameModel: true, verdict: "fits_now" });
    // Nothing fits now: a physical refusal still names the build that fits after closing apps.
    const full = alt(10);
    expect(full.a).toMatchObject({ quant: "UD-IQ4_XS", verdict: "close_apps" });
    const msg = localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "Q4_K_M", fit: roomy.f, alternative: roomy.a, stage: "before-download" });
    expect(msg).toContain("A smaller build of the same model fits now (about ");
    expect(msg).toContain("): manthan serve qwen3.6-35b-a3b --quant UD-IQ4_XS");
    expect(localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "Q4_K_M", fit: busy.f, alternative: busy.a, stage: "before-download" })).toContain(
      "manthan serve qwen3.6-35b-a3b --quant UD-IQ3_XXS",
    );
  });

  test("otherwise a smaller model of the same family (or developer)", () => {
    const q4 = getMacCatalogEntry("qwen3.5-4b")!;
    const q2 = getMacCatalogEntry("qwen3.5-2b")!;
    const candidates = [asCandidate(q9), ...[q4, q2].map((e) => ({ ...e, builds: e.builds.map((b) => ({ quant: b.quant, sizeBytes: b.sizeBytes })) }))];
    const f = fitOf(q9, q9.builds[0]!, 16, 8);
    expect(f.verdict).toBe("close_apps");
    const a = localMemoryAlternative({ entry: asCandidate(q9), build: q9.builds[0]!, refusal: f.verdict, candidates, fitFor: fitFor(16, 8) });
    expect(a).toMatchObject({ id: "qwen3.5-4b", sameModel: false, verdict: "fits_now" });
    expect(localMemoryRefusal({ displayName: "Qwen3.5 9B", quant: "Q4_K_M", fit: f, alternative: a, stage: "before-download" })).toContain(
      `A smaller model, Qwen3.5 4B fits now (about `,
    );
    // An occupied refusal never suggests something that also needs apps closed.
    const none = localMemoryAlternative({ entry: asCandidate(q9), build: q9.builds[0]!, refusal: "close_apps", candidates, fitFor: fitFor(16, 2.5) });
    expect(none === null || none.verdict === "fits_now").toBe(true);
  });

  test("override: relaxes only the margins, never the hard floor, never the default", () => {
    // Occupied, within the smaller margin: allowed, with a plain warning.
    const occ = fitOf(gptoss, gptoss.builds[0]!, 32, 14.8, { wiredCapGb: WIRED32 });
    expect(localMemoryDecision(occ, false)).toBe("refuse");
    expect(localMemoryDecision(occ, true)).toBe("start_tight");
    const warn = localMemoryTightWarning({ displayName: "gpt-oss 20B", quant: "MXFP4", fit: occ });
    expect(warn).toMatch(/^\[manthan\] Warning: starting gpt-oss 20B \(MXFP4\) with --allow-tight-memory\./);
    expect(warn).toMatch(/macOS may compress memory or swap, and this Mac and the model may become slow\./);
    // Occupied beyond even the smaller margin: still refused, and the refusal does not offer it.
    const full = fitOf(gptoss, gptoss.builds[0]!, 32, 6, { wiredCapGb: WIRED32 });
    expect(full.verdict).toBe("close_apps");
    expect(full.tightRefusal).toBe("occupied");
    expect(localMemoryDecision(full, true)).toBe("refuse");
    expect(localMemoryRefusal({ displayName: "g", quant: "q", fit: full, alternative: null, stage: "before-download" })).not.toContain("--allow-tight-memory");
    // Physical by the default margins but within the hard limits: allowed (a Metal limit of 22.5 GiB).
    const soft = fitOf(q36, q36b("Q4_K_M"), 32, null, { wiredCapGb: 22.5 });
    expect(soft.verdict).toBe("too_large");
    expect(soft.tightAllowed).toBe(true);
    // Beyond the Metal working set: refused even with the override.
    const metal = fitOf(q36, q36b("Q4_K_M"), 32, null, { wiredCapGb: WIRED32 });
    expect(metal.tightRefusal).toBe("physical");
    expect(localMemoryDecision(metal, true)).toBe("refuse");
    // The RAM hard floor (max(2 GB, 8%)) holds even when the Metal limit is raised to all of RAM.
    expect(localHardFloorGb(16)).toBe(2);
    expect(localHardFloorGb(64)).toBeCloseTo(5.12, 5);
    const q8 = getMacCatalogEntry("qwen3.6-35b-a3b")!.builds.find((b) => b.quant === "Q8_0")!;
    const raised = localMemoryFit({ ramGb: 36, availableGb: null, wiredCapGb: 36, weightsBytes: q8.sizeBytes, arch: q36.memory, nativeCtx: q36.nativeContext, minCtx: 8192 });
    expect(raised.minimum.steadyGb).toBeGreaterThan(36 - localHardFloorGb(36));
    expect(raised.hardLimitGb).toBeCloseTo(36 - localHardFloorGb(36), 1);
    expect(raised.tightRefusal).toBe("physical");
    expect(localMemoryDecision(raised, true)).toBe("refuse");
    // Every non-fitting verdict refuses without the flag.
    for (const f of [occ, full, soft, metal, raised]) expect(localMemoryDecision(f, false)).toBe("refuse");
  });

  test("override plan: smaller margins, still within the hard limit, flagged tight", () => {
    const b = gptoss.builds[0]!;
    const normal = plan(gptoss, b, 32, 14.8, { wiredCapGb: WIRED32 });
    expect(normal.overBudget).toBe(true);
    const tight = plan(gptoss, b, 32, 14.8, { wiredCapGb: WIRED32, tight: true });
    expect(tight.tight).toBe(true);
    expect(tight.overBudget).toBe(false);
    expect(tight.budgetGb).toBeGreaterThan(normal.budgetGb);
    expect(tight.budgetGb).toBeLessThanOrEqual(14.8 - Math.max(LOCAL_MEMORY_CALIBRATION.tightLiveMarginMinGib, 0.03 * 32) + 0.01);
    expect(tight.requiredGb).toBeLessThanOrEqual(tight.budgetGb + 0.01);
    expect(localMemoryBudget({ ramGb: 32, wiredCapGb: WIRED32, tight: true }).minimum).toBeCloseTo(Math.min(WIRED32, 32 - localHardFloorGb(32)), 5);
  });

  test("load peak: a calibratable transient term on top of the steady state", () => {
    expect(LOCAL_MEMORY_CALIBRATION.loadPeakShareOfWeights).toBeGreaterThan(0);
    expect(localLoadPeakGb(0)).toBe(LOCAL_MEMORY_CALIBRATION.loadPeakMinGib);
    expect(localLoadPeakGb(20 * 1024 ** 3)).toBeCloseTo(20 * LOCAL_MEMORY_CALIBRATION.loadPeakShareOfWeights, 5);
    const c = localMemoryComponents({ weightsBytes: 10 * 1024 ** 3, arch: q9.memory, ctx: 8192, slots: 1, ctxCheckpoints: 2, cacheRamMib: 0 });
    const steady = Object.values(c).reduce((x, y) => x + y, 0);
    expect(localMemoryRequiredGb(c, 1)).toBeCloseTo(steady + 1, 5);
    // The prompt cache fills after the load: a cache larger than the peak sets the requirement.
    const cached = { ...c, promptCache: 2 };
    expect(localMemoryRequiredGb(cached, 1)).toBeCloseTo(steady + 2, 5);
    // The term decides a borderline case, and calibrating it to zero changes the verdict.
    const b = gptoss.builds[0]!;
    const base = fitOf(gptoss, b, 32, null, { wiredCapGb: WIRED32 });
    const free = base.minimum.steadyGb + base.liveMarginGb + base.minimum.loadPeakGb / 2;
    expect(fitOf(gptoss, b, 32, free, { wiredCapGb: WIRED32 }).verdict).toBe("close_apps");
    const noPeak = { ...LOCAL_MEMORY_CALIBRATION, loadPeakShareOfWeights: 0, loadPeakMinGib: 0 };
    expect(fitOf(gptoss, b, 32, free, { wiredCapGb: WIRED32, calibration: noPeak }).verdict).toBe("fits_now");
    expect(plan(gptoss, b, 32, null).loadPeakGb).toBeCloseTo(localLoadPeakGb(b.sizeBytes), 2);
  });
});

describe("RC10: calibration from the real-model runs, tight wording, copy-pasteable commands, file cache", () => {
  const entry = (id: string) => getMacCatalogEntry(id)!;
  const build = (id: string, quant: string) => entry(id).builds.find((b) => b.quant === quant)!;

  test("calibration (7 Dec 2026, M1 Pro 32 GB): smaller load peak and compute, and still never under the measured steady state", () => {
    expect(LOCAL_MEMORY_CALIBRATION.loadPeakShareOfWeights).toBe(0.02);
    expect(LOCAL_MEMORY_CALIBRATION.loadPeakMinGib).toBe(0.25);
    expect(LOCAL_MEMORY_CALIBRATION.computeBaseGib).toBe(0.25);
    expect(LOCAL_MEMORY_CALIBRATION.weightsFactor).toBe(1);
    expect(LOCAL_MEMORY_CALIBRATION.kvFactor).toBe(1);
    expect(LOCAL_MEMORY_CALIBRATION.stateFactor).toBe(1);
    // [model, build, slots, prompt cache MiB, measured steady GiB (largest of the runs)], 65,536 context, 8 checkpoints.
    const measured: Array<[string, string, number, number, number]> = [
      ["qwen3.5-9b", "Q4_K_M", 2, 1461, 9.15],
      ["gpt-oss-20b", "MXFP4", 1, 0, 12.63],
      ["gemma-4-26b-a4b", "QAT Q4_0", 1, 0, 15.35],
      ["qwen3.6-35b-a3b", "UD-IQ3_XXS", 1, 0, 13.73],
    ];
    for (const [id, quant, slots, cache, actual] of measured) {
      const e = entry(id);
      const b = build(id, quant);
      const c = localMemoryComponents({
        weightsBytes: b.sizeBytes,
        arch: e.memory!,
        ctx: 65_536,
        slots,
        ctxCheckpoints: (e.memory!.fixedStateGb ?? 0) > 0 ? 8 : null,
        cacheRamMib: cache,
      });
      const steady = Object.values(c).reduce((x, y) => x + y, 0);
      expect({ id, under: steady < actual }).toEqual({ id, under: false });
      // No load transient above steady was measured: the term stays small.
      expect(localLoadPeakGb(b.sizeBytes)).toBeLessThanOrEqual(0.3);
    }
  });

  test("the refusal decision uses the minimum (no prompt cache, 2 checkpoints) while the plan counts the caps", () => {
    const e = entry("qwen3.5-9b");
    const b = build("qwen3.5-9b", "Q4_K_M");
    const fit = localMemoryFit({ ramGb: 32, availableGb: 20, wiredCapGb: 21.33, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: 8192 });
    expect(fit.minimum).toMatchObject({ slots: 1, ctxCheckpoints: 2, cacheRamMib: 0, ctx: 8192 });
    const p = planLocalServeMemory({ ramGb: 32, availableGb: 20, wiredCapGb: 21.33, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, ctx: 65_536 });
    expect(p.components.promptCache).toBeGreaterThan(0);
    expect(p.ctxCheckpoints).toBe(8);
  });

  test("RC10 start decisions on a 32 GB Mac with 17 GB free: gpt-oss and Qwen3.6 UD-IQ3_XXS start (RC9 refused them)", () => {
    const at = (id: string, quant: string, free: number) => {
      const e = entry(id);
      return localMemoryFit({ ramGb: 32, availableGb: free, wiredCapGb: 21.33, weightsBytes: build(id, quant).sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: localMinUsableCtx(e) }).verdict;
    };
    expect(at("gpt-oss-20b", "MXFP4", 17)).toBe("fits_now");
    expect(at("qwen3.6-35b-a3b", "UD-IQ3_XXS", 17)).toBe("fits_now");
    expect(at("qwen3.6-35b-a3b", "Q4_K_M", 30)).toBe("too_large");
  });

  test("--allow-tight-memory refusal shows the tight margin and says the override refuses too", () => {
    const e = entry("gpt-oss-20b");
    const b = build("gpt-oss-20b", "MXFP4");
    // RC9 run: 13.3 GB free; the default margin is 3.2 GiB, the tight one about 1 GiB.
    const fit = localMemoryFit({ ramGb: 32, availableGb: 11, wiredCapGb: 21.33, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: 8192 });
    expect(fit.verdict).toBe("close_apps");
    expect(fit.tightRefusal).toBe("occupied");
    const msg = localMemoryRefusal({ displayName: "gpt-oss 20B", quant: "MXFP4", fit, alternative: null, stage: "before-load", allowTight: true });
    expect(msg).toContain("even with --allow-tight-memory");
    expect(msg).toContain(`With --allow-tight-memory Manthan keeps 1.07 GB of that for macOS (normally 3.44 GB)`);
    expect(msg).toContain("--allow-tight-memory does not start it either");
    expect(msg).not.toContain("Manthan keeps 3.44 GB of that for macOS, which leaves");
    // Without the flag the wording is the default one.
    const plain = localMemoryRefusal({ displayName: "gpt-oss 20B", quant: "MXFP4", fit, alternative: null, stage: "before-load" });
    expect(plain).toContain("Manthan keeps 3.44 GB of that for macOS");
    expect(plain).not.toContain("even with --allow-tight-memory");
    // Physical under the override: the hard limit and the floor are named.
    const q36 = entry("qwen3.6-35b-a3b");
    const big = localMemoryFit({ ramGb: 32, availableGb: 30, wiredCapGb: 21.33, weightsBytes: build("qwen3.6-35b-a3b", "Q4_K_M").sizeBytes, arch: q36.memory!, nativeCtx: q36.nativeContext, minCtx: 8192 });
    expect(big.tightRefusal).toBe("physical");
    const phys = localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "Q4_K_M", fit: big, alternative: null, stage: "before-download", allowTight: true });
    expect(phys).toContain("Even with --allow-tight-memory this Mac (32 GB) can give a model at most about");
  });

  test("RC11: a refusal never prints the room at or above the need; the amount to free is rounded up, at least 0.1 GB", () => {
    // RC10, Qwen3.6 UD-IQ3_XXS with --allow-tight-memory: "leaves 14.3 GB" against "needs about
    // 14.3 GB", then "close apps to free about 1 GB" for a shortfall well under 0.1 GB.
    const e = entry("qwen3.6-35b-a3b");
    const b = build("qwen3.6-35b-a3b", "UD-IQ3_XXS");
    const fitAt = (free: number) =>
      localMemoryFit({ ramGb: 32, availableGb: free, wiredCapGb: 21.33, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: localMinUsableCtx(e) });
    const probe = fitAt(30);
    const near = fitAt(probe.minimum.requiredGb + probe.tightLiveMarginGb - 0.02);
    expect(near.tightRefusal).toBe("occupied");
    const msg = localMemoryRefusal({ displayName: "Qwen3.6 35B-A3B", quant: "UD-IQ3_XXS", fit: near, alternative: null, stage: "before-load", allowTight: true });
    const num = (re: RegExp) => Number(msg.match(re)![1]);
    const need = num(/it needs about (\d+(?:\.\d+)?) GB/);
    const leaves = num(/which leaves (\d+(?:\.\d+)?) GB for the model/);
    expect(leaves).toBeLessThan(need);
    expect(msg).toContain("close apps to free about 0.1 GB");
    // Every refusal over a sweep of free memory, plain and under the override, physical too.
    const builds = ["UD-IQ3_XXS", "UD-IQ4_XS", "Q4_K_M"];
    for (const quant of builds) {
      for (let free = 8; free <= 24; free += 0.037) {
        const f = localMemoryFit({ ramGb: 32, availableGb: free, wiredCapGb: 21.33, weightsBytes: build("qwen3.6-35b-a3b", quant).sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: localMinUsableCtx(e) });
        for (const allowTight of [false, true]) {
          if (localMemoryDecision(f, allowTight) !== "refuse") continue;
          const text = localMemoryRefusal({ displayName: "Q", quant, fit: f, alternative: null, stage: "before-load", allowTight });
          const n = Number(text.match(/it needs about (\d+(?:\.\d+)?) GB/)![1]);
          const room = text.match(/(?:which leaves|at most about) (\d+(?:\.\d+)?) GB/);
          expect(room).not.toBeNull();
          expect(Number(room![1])).toBeLessThan(n);
          const toFree = text.match(/free about (\d+(?:\.\d+)?) GB/);
          if (toFree) expect(Number(toFree[1])).toBeGreaterThanOrEqual(0.1);
        }
      }
    }
  });

  test("localGbToFree: rounded up, 0.1 GB steps below 10 GB, whole GB above, at least 0.1 GB", () => {
    const GIB = 1024 ** 3;
    expect(localGbToFree(0)).toBe("0.1 GB");
    expect(localGbToFree(0.004)).toBe("0.1 GB");
    expect(localGbToFree(0.25e9 / GIB)).toBe("0.3 GB");
    expect(localGbToFree(2e9 / GIB)).toBe("2 GB");
    expect(localGbToFree(2.01e9 / GIB)).toBe("2.1 GB");
    expect(localGbToFree(11.2e9 / GIB)).toBe("12 GB");
  });

  test("suggested commands are copy-pasteable: a build name with a space is quoted", () => {
    expect(shellArg("QAT Q4_0")).toBe("'QAT Q4_0'");
    expect(shellArg("UD-IQ4_XS")).toBe("UD-IQ4_XS");
    expect(shellArg("it's")).toBe(`'it'\\''s'`);
    expect(localServeCommand("gemma-4-12b", "QAT Q4_0")).toBe("manthan serve gemma-4-12b --quant 'QAT Q4_0'");
    const e = entry("gemma-4-26b-a4b");
    const fit = localMemoryFit({ ramGb: 32, availableGb: 19, wiredCapGb: 21.33, weightsBytes: build("gemma-4-26b-a4b", "QAT Q4_0").sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: 8192 });
    const msg = localMemoryRefusal({
      displayName: "Gemma 4 26B-A4B",
      quant: "QAT Q4_0",
      fit: { ...fit, verdict: "close_apps", toFreeGb: 1 },
      alternative: { id: "gemma-4-12b", displayName: "Gemma 4 12B", quant: "QAT Q4_0", sameModel: false, verdict: "fits_now", requiredGb: 8 },
      stage: "before-download",
    });
    expect(msg).toContain(": manthan serve gemma-4-12b --quant 'QAT Q4_0'");
  });

  test("reading the model file does not make it fail its own check: file-cache growth is credited back, bounded", () => {
    const gib = 1024 ** 3;
    // Gemma, 7 Dec: 19.0 GB free, then 14.3 GB after the 14.4 GB re-verify filled the file cache.
    const w = 14.4e9;
    expect(localLoadAvailableGb({ beforeAvailableGb: 17.7, afterAvailableGb: 13.3, beforeFileCacheGb: 3, afterFileCacheGb: 9, weightsBytes: w })).toBeCloseTo(17.7, 5);
    // Never more than the earlier reading, never more than the file, never without both readings.
    expect(localLoadAvailableGb({ beforeAvailableGb: 15, afterAvailableGb: 13, beforeFileCacheGb: 3, afterFileCacheGb: 20, weightsBytes: w })).toBeCloseTo(15, 5);
    expect(localLoadAvailableGb({ beforeAvailableGb: 30, afterAvailableGb: 10, beforeFileCacheGb: 0, afterFileCacheGb: 25, weightsBytes: 2 * gib })).toBeCloseTo(12, 5);
    expect(localLoadAvailableGb({ beforeAvailableGb: 15, afterAvailableGb: 13, beforeFileCacheGb: null, afterFileCacheGb: 9, weightsBytes: w })).toBe(13);
    // Other apps took the memory (the file cache did not grow): no credit.
    expect(localLoadAvailableGb({ beforeAvailableGb: 18, afterAvailableGb: 13, beforeFileCacheGb: 5, afterFileCacheGb: 5, weightsBytes: w })).toBe(13);
    expect(localLoadAvailableGb({ beforeAvailableGb: 18, afterAvailableGb: null, beforeFileCacheGb: 5, afterFileCacheGb: 9, weightsBytes: w })).toBeNull();
  });

  test("RC11: a restart of the same build credits back the file cache its previous run filled, bounded", () => {
    // Gemma, 7 Dec: started at 16.3 GiB free; right after its run 11.1 GiB free (11.9 GB), with the
    // file cache grown by the model file. The next start of the same file gets that growth back.
    const w = 14.44e9;
    const prev = { file: "gemma-4-26B_q4_0-it.gguf", at: 1_000_000, availableGb: 16.3, fileCacheGb: 2 };
    const at = (o: Partial<Parameters<typeof localRestartAvailableGb>[0]>) =>
      localRestartAvailableGb({ previous: prev, file: prev.file, now: prev.at + 60_000, availableGb: 11.1, fileCacheGb: 15, weightsBytes: w, ...o });
    expect(at({})).toBeCloseTo(16.3, 5);
    // Bounded by the file size, and never above the earlier reading.
    expect(at({ fileCacheGb: 4 })).toBeCloseTo(13.1, 5);
    expect(at({ weightsBytes: 2 * 1024 ** 3 })).toBeCloseTo(13.1, 5);
    // A different build, an older start, an unknown reading: no credit.
    expect(at({ file: "other.gguf" })).toBe(11.1);
    expect(at({ now: prev.at + LOCAL_RESTART_CREDIT_WINDOW_MS + 1 })).toBe(11.1);
    expect(at({ previous: { ...prev, fileCacheGb: null } })).toBe(11.1);
    expect(at({ fileCacheGb: null })).toBe(11.1);
    expect(at({ previous: null })).toBe(11.1);
  });

  test("RC11: no measured Metal limit (fresh HOME): the conservative default keeps the physical verdict right", () => {
    // RC10 n08: a fresh HOME on a 32 GB Mac rated Qwen3.6 Q4_K_M "fits after closing apps" (RAM rule,
    // 24 GiB) and suggested it for Q8_0; with the measured limit (about 21.3 GiB) it does not fit.
    expect(localDefaultWiredCapGb(32)).toBeCloseTo(21.33, 2);
    expect(localDefaultWiredCapGb(16)).toBeCloseTo(10.67, 2);
    expect(localDefaultWiredCapGb(36)).toBeCloseTo(24, 5);
    expect(localDefaultWiredCapGb(64)).toBeCloseTo(48, 5);
    const q36 = entry("qwen3.6-35b-a3b");
    const fitOfQuant = (quant: string, wiredCapGb: number | null) =>
      localMemoryFit({ ramGb: 32, availableGb: 28, wiredCapGb, weightsBytes: build("qwen3.6-35b-a3b", quant).sizeBytes, arch: q36.memory!, nativeCtx: q36.nativeContext, minCtx: localMinUsableCtx(q36) });
    expect(fitOfQuant("Q4_K_M", null).verdict).toBe("too_large");
    expect(fitOfQuant("Q4_K_M", null).macBudgetGb).toBe(fitOfQuant("Q4_K_M", 21.33).macBudgetGb);
    // The Q8_0 refusal suggests a smaller build that fits this Mac, not Q4_K_M.
    const cand: LocalMemoryCandidate = {
      id: "qwen3.6-35b-a3b",
      displayName: "Qwen3.6 35B-A3B",
      family: q36.family,
      developer: q36.developer,
      nativeContext: q36.nativeContext,
      minUsableContext: q36.minUsableContext,
      memory: q36.memory,
      builds: q36.builds.map((b) => ({ quant: b.quant, sizeBytes: b.sizeBytes })),
    };
    const q8 = build("qwen3.6-35b-a3b", "Q8_0");
    const alt = localMemoryAlternative({
      entry: cand,
      build: q8,
      refusal: fitOfQuant("Q8_0", null).verdict,
      candidates: [cand],
      fitFor: (c, b) => localMemoryFit({ ramGb: 32, availableGb: 28, wiredCapGb: null, weightsBytes: b.sizeBytes, arch: c.memory!, nativeCtx: c.nativeContext, minCtx: localMinUsableCtx(c) }),
    });
    expect(alt).not.toBeNull();
    expect(alt!.quant).not.toBe("Q4_K_M");
    expect(["fits_now", "close_apps"]).toContain(alt!.verdict);
    // A measured limit still wins over the default.
    expect(fitOfQuant("UD-IQ3_XXS", 30).macBudgetGb).toBeGreaterThan(fitOfQuant("UD-IQ3_XXS", null).macBudgetGb);
  });

  test("RC11: only an occupied refusal may wait for memory to settle (never physical, never a start)", () => {
    const e = entry("gpt-oss-20b");
    const b = build("gpt-oss-20b", "MXFP4");
    const fit = (free: number) =>
      localMemoryFit({ ramGb: 32, availableGb: free, wiredCapGb: 21.33, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: 8192 });
    expect(localRefusalIsOccupied(fit(12), false)).toBe(true);
    expect(localRefusalIsOccupied(fit(20), false)).toBe(false);
    // The override would start it at 14.8: nothing to wait for. At 9 it refuses as occupied.
    expect(localRefusalIsOccupied(fit(14.8), true)).toBe(false);
    expect(localRefusalIsOccupied(fit(9), true)).toBe(true);
    const q36 = entry("qwen3.6-35b-a3b");
    const big = localMemoryFit({ ramGb: 32, availableGb: 30, wiredCapGb: 21.33, weightsBytes: build("qwen3.6-35b-a3b", "Q4_K_M").sizeBytes, arch: q36.memory!, nativeCtx: q36.nativeContext, minCtx: 8192 });
    expect(localRefusalIsOccupied(big, false)).toBe(false);
    expect(localRefusalIsOccupied(big, true)).toBe(false);
  });
});

describe("restart credit survives the before-load check (RC11 overnight, Gemma 4 26B-A4B)", () => {
  // Readings of 8 Dec 2026, GiB: the start 8 min earlier read 18.8 free with 6.5 of file cache; the
  // restart read 14.0 free with 18.5 of file cache (the model's own file). Weights 14.44 GB.
  const w = 14_439_363_584;
  const prev = { file: "gemma-4-26B_q4_0-it.gguf", at: 1_000_000, availableGb: 18.8, fileCacheGb: 6.5 };
  const raw = 14.0;
  const fc = 18.5;
  const credited = localRestartAvailableGb({ previous: prev, file: prev.file, now: prev.at + 8 * 60_000, availableGb: raw, fileCacheGb: fc, weightsBytes: w });

  test("the before-load reading keeps the credit (same readings, nothing downloaded)", () => {
    expect(credited).toBeCloseTo(18.8, 5);
    const baseline = localStartFileCacheBaselineGb({ previous: prev, rawAvailableGb: raw, creditedAvailableGb: credited, fileCacheGb: fc });
    expect(baseline).toBe(6.5);
    const beforeLoad = localLoadAvailableGb({ beforeAvailableGb: credited, afterAvailableGb: raw, beforeFileCacheGb: baseline, afterFileCacheGb: fc, weightsBytes: w });
    expect(beforeLoad).toBeCloseTo(18.8, 5);
  });

  test("without a credit the baseline is this start's own reading", () => {
    expect(localStartFileCacheBaselineGb({ previous: null, rawAvailableGb: raw, creditedAvailableGb: raw, fileCacheGb: fc })).toBe(fc);
    expect(localStartFileCacheBaselineGb({ previous: prev, rawAvailableGb: raw, creditedAvailableGb: raw, fileCacheGb: fc })).toBe(fc);
    expect(localStartFileCacheBaselineGb({ previous: prev, rawAvailableGb: null, creditedAvailableGb: null, fileCacheGb: null })).toBeNull();
  });
});

describe("preferred KV type (Gemma 4 f16 on Metal): only when it keeps the context, budgeted in full", () => {
  const gemma = TARGETS.find((t) => t.id === "gemma-4-26b-a4b")!;
  // Sliding-window state is KV: f16 doubles it too (catalog `fixedStateIsKv`, Gemma 4 in the public build).
  const arch = { ...gemma.memory, fixedStateIsKv: true };
  const b = gemma.builds[0]!;
  const at = (availableGb: number, extra: Partial<Parameters<typeof planLocalServeMemory>[0]> = {}) =>
    planLocalServeMemory({ ramGb: 32, wiredCapGb: 21.3, availableGb, weightsBytes: b.sizeBytes, arch, nativeCtx: gemma.nativeContext, ctx: 65_536, minCtx: localMinUsableCtx(gemma), ...extra });

  test("f16 when its plan keeps the q8_0 plan's context, else q8_0; never a smaller context than q8_0", () => {
    let chose = 0;
    let fellBack = 0;
    for (let free = 30; free >= 14; free -= 0.1) {
      const q8 = at(free);
      const f16 = at(free, { kvType: "f16" });
      const pref = at(free, { preferredKvType: "f16" });
      const label = `free=${free.toFixed(1)}`;
      expect(q8.kvType, label).toBe("q8_0");
      expect(pref.ctx, label).toBe(q8.ctx);
      const wantF16 = !q8.overBudget && !f16.overBudget && f16.ctx >= q8.ctx;
      expect(pref, label).toEqual(wantF16 ? f16 : q8);
      if (wantF16) chose++;
      else fellBack++;
    }
    expect(chose).toBeGreaterThan(0);
    expect(fellBack).toBeGreaterThan(0);
  });

  test("f16 counts twice the q8_0 bytes per token for KV and for sliding-window state", () => {
    const parts = (kvType: string) =>
      localMemoryComponents({ weightsBytes: b.sizeBytes, arch, ctx: 65_536, slots: 1, ctxCheckpoints: 2, cacheRamMib: 0, kvType });
    expect(parts("f16").kv).toBeCloseTo(parts("q8_0").kv * (2 / 1.0625), 9);
    expect(parts("f16").state).toBeCloseTo(parts("q8_0").state * (2 / 1.0625), 9);
    expect(parts("f16").checkpoints).toBeCloseTo(parts("q8_0").checkpoints * (2 / 1.0625), 9);
    // Recurrent state (no `fixedStateIsKv`) does not follow the KV type.
    const q9 = TARGETS[0]!;
    const rec = (kvType: string) =>
      localMemoryComponents({ weightsBytes: 1, arch: q9.memory, ctx: 65_536, slots: 1, ctxCheckpoints: 2, cacheRamMib: 0, kvType }).state;
    expect(rec("f16")).toBe(rec("q8_0"));
  });

  test("a pinned KV type other than q8_0 ignores the preference; the refusal decision ignores it", () => {
    expect(at(26, { kvType: "q4_0", preferredKvType: "f16" })).toEqual(at(26, { kvType: "q4_0" }));
    const fitIn = { ramGb: 32, wiredCapGb: 21.3, availableGb: 18, weightsBytes: b.sizeBytes, arch, nativeCtx: gemma.nativeContext, minCtx: localMinUsableCtx(gemma) };
    expect(localMemoryFit({ ...fitIn, preferredKvType: "f16" })).toEqual(localMemoryFit(fitIn));
  });

  test("models without a preference plan exactly as before: q8_0, same plan with or without the field", () => {
    for (const t of TARGETS) {
      for (const free of [null, 24, 16]) {
        const base = plan(t, t.builds[0]!, 32, free);
        expect(base.kvType, t.id).toBe("q8_0");
        expect(plan(t, t.builds[0]!, 32, free, { preferredKvType: null })).toEqual(base);
      }
    }
    // Only Gemma 4 entries carry the preference (public build); the account catalog has none.
    for (const id of ["qwen3.5-9b", "gpt-oss-20b", "qwen3.6-35b-a3b", "inkling-2-mini"]) {
      expect(getMacCatalogEntry(id)?.memory?.metalKvType, id).toBeUndefined();
    }
  });
});

describe("per-model compute fact (Inkling 2: compute grows with one slot's context)", () => {
  const ink = TARGETS.find((t) => t.id === "inkling-2-mini")!;
  const q9 = TARGETS[0]!;

  test("the fact replaces the generic estimate and is never below it", () => {
    for (const ctx of [8_192, 20_480, 32_768, 65_536]) {
      for (const slots of [1, 2]) {
        const c = localMemoryComponents({ weightsBytes: 1, arch: ink.memory, ctx, slots, ctxCheckpoints: 2, cacheRamMib: 0 }).compute;
        expect(c).toBeCloseTo(0.75 + (ctx * 110_000) / 1024 ** 3, 9);
        expect(c).toBeGreaterThan(LOCAL_MEMORY_CALIBRATION.computeBaseGib + ((ctx * slots) / 1e6) * LOCAL_MEMORY_CALIBRATION.computePerMTokGib);
      }
    }
  });

  test("a model without the fact keeps the generic estimate", () => {
    const c = localMemoryComponents({ weightsBytes: 1, arch: q9.memory, ctx: 65_536, slots: 2, ctxCheckpoints: 2, cacheRamMib: 0 }).compute;
    expect(c).toBeCloseTo(LOCAL_MEMORY_CALIBRATION.computeBaseGib + (131_072 / 1e6) * LOCAL_MEMORY_CALIBRATION.computePerMTokGib, 9);
  });
});

describe("start line discloses context precision and warns when coding clients will not fit (10 Dec 2026)", () => {
  test("precision in plain words; a lowered context under 32K says coding clients need more", async () => {
    const { contextPrecisionWords, CODING_CLIENT_MIN_CTX } = await import("./local-serve-memory");
    expect(contextPrecisionWords("q8_0")).toBe("8-bit");
    expect(contextPrecisionWords("f16")).toBe("16-bit");
    expect(CODING_CLIENT_MIN_CTX).toBe(32_768);
  });
});

describe("the model file's own cached pages (15 Dec 2026, Gemma 4 26B-A4B refused on a 32 GB M1 Pro)", () => {
  const GIB = 1024 ** 3;
  const gemma = getMacCatalogEntry("gemma-4-26b-a4b")!;
  const q4 = gemma.builds.find((b) => b.quant === "QAT Q4_0")!;
  // The refusal: "Free now: 17.0 GB" (15.83 GiB) right after raw llama-server runs of the same GGUF;
  // vm_stat free pages 6,944-7,561 MiB around it, so inactive + speculative + purgeable was at most
  // 15.83 - 6.78 = 9.05 GiB. The whole file resident is an assumption (the engine had just run it).
  const raw = 17.0e9 / GIB;
  const counted = raw - 6944 / 1024;
  const resident = q4.sizeBytes / GIB;
  const fit = (availableGb: number, slots: number | null = null) =>
    localMemoryFit({
      ramGb: 32,
      wiredCapGb: 21.33,
      availableGb,
      weightsBytes: q4.sizeBytes,
      arch: gemma.memory!,
      nativeCtx: gemma.nativeContext,
      ctx: 40_960,
      ctxTyped: true,
      slots,
      cacheRamMib: 0,
    });

  test("credit = resident pages of the file not possibly among the counted ones, at most the file, never on unknowns", () => {
    expect(localResidentModelCreditGb({ residentGb: 13.45, countedCacheGb: 9.05, weightsBytes: q4.sizeBytes })).toBeCloseTo(4.4, 2);
    // All resident pages could be counted already: no credit (no double count).
    expect(localResidentModelCreditGb({ residentGb: 5, countedCacheGb: 9.05, weightsBytes: q4.sizeBytes })).toBe(0);
    // Never more than the file, whatever the probe says.
    expect(localResidentModelCreditGb({ residentGb: 99, countedCacheGb: 0, weightsBytes: 2 * GIB })).toBeCloseTo(2, 5);
    // Not cached (or not on disk yet), or an unknown reading: none.
    expect(localResidentModelCreditGb({ residentGb: 0, countedCacheGb: 0, weightsBytes: q4.sizeBytes })).toBe(0);
    expect(localResidentModelCreditGb({ residentGb: null, countedCacheGb: 0, weightsBytes: q4.sizeBytes })).toBe(0);
    expect(localResidentModelCreditGb({ residentGb: 13, countedCacheGb: null, weightsBytes: q4.sizeBytes })).toBe(0);
    expect(localResidentModelCreditGb({ residentGb: Number.NaN, countedCacheGb: 1, weightsBytes: q4.sizeBytes })).toBe(0);
  });

  test("the larger of the restart credit and the resident credit, never their sum; unknown stays unknown", () => {
    expect(localAvailableWithResidentGb({ rawAvailableGb: 15.83, creditedAvailableGb: 15.83, residentCreditGb: 4.4 })).toBeCloseTo(20.23, 5);
    expect(localAvailableWithResidentGb({ rawAvailableGb: 12, creditedAvailableGb: 17, residentCreditGb: 4 })).toBe(17);
    expect(localAvailableWithResidentGb({ rawAvailableGb: 12, creditedAvailableGb: 14, residentCreditGb: 4 })).toBe(16);
    expect(localAvailableWithResidentGb({ rawAvailableGb: 12, creditedAvailableGb: null, residentCreditGb: 0 })).toBe(12);
    expect(localAvailableWithResidentGb({ rawAvailableGb: null, creditedAvailableGb: null, residentCreditGb: 5 })).toBeNull();
  });

  test("admits the measured case: one request at 40,960 tokens with the file cached", () => {
    // Before the fix: refused as occupied (the overnight message), 1 slot or 2.
    expect(fit(raw).verdict).toBe("close_apps");
    expect(fit(raw, 2).verdict).toBe("close_apps");
    const credit = localResidentModelCreditGb({ residentGb: resident, countedCacheGb: counted, weightsBytes: q4.sizeBytes });
    expect(credit).toBeGreaterThan(4);
    const available = localAvailableWithResidentGb({ rawAvailableGb: raw, creditedAvailableGb: raw, residentCreditGb: credit })!;
    const now = fit(available);
    expect(now.verdict).toBe("fits_now");
    expect(localMemoryDecision(now, false)).toBe("start");
    // The live margin for macOS is still kept in full.
    expect(now.liveMarginGb).toBeCloseTo(3.2, 5);
    expect(now.freeBudgetGb!).toBeCloseTo(available - 3.2, 1);
  });

  test("refuses a real shortage: same reading with the file not cached, or apps holding the memory", () => {
    const none = localResidentModelCreditGb({ residentGb: 0, countedCacheGb: counted, weightsBytes: q4.sizeBytes });
    expect(fit(localAvailableWithResidentGb({ rawAvailableGb: raw, creditedAvailableGb: raw, residentCreditGb: none })!).verdict).toBe("close_apps");
    // The file cached, but every cached page could be among the counted ones (lots of inactive memory): no credit.
    const counted2 = localResidentModelCreditGb({ residentGb: resident, countedCacheGb: 14, weightsBytes: q4.sizeBytes });
    expect(counted2).toBe(0);
    // Little free memory and only part of the file cached: the credit (2 GiB) leaves too little.
    const low = 9;
    const part = localResidentModelCreditGb({ residentGb: 4, countedCacheGb: 2, weightsBytes: q4.sizeBytes });
    expect(part).toBeCloseTo(2, 5);
    const f = fit(localAvailableWithResidentGb({ rawAvailableGb: low, creditedAvailableGb: low, residentCreditGb: part })!);
    expect(f.verdict).toBe("close_apps");
    expect(localMemoryDecision(f, false)).toBe("refuse");
  });

  test("a physical refusal never changes: the credit only touches the free-memory reading", () => {
    const big = gemma.builds.reduce((a, b) => (b.sizeBytes > a.sizeBytes ? b : a));
    const f = localMemoryFit({
      ramGb: 16,
      wiredCapGb: 10.67,
      availableGb: localAvailableWithResidentGb({ rawAvailableGb: 6, creditedAvailableGb: 6, residentCreditGb: 50 }),
      weightsBytes: big.sizeBytes,
      arch: gemma.memory!,
      nativeCtx: gemma.nativeContext,
      minCtx: 8192,
    });
    expect(f.verdict).toBe("too_large");
    expect(localMemoryDecision(f, false)).toBe("refuse");
    expect(localMemoryDecision(f, true)).toBe("refuse");
  });
});
