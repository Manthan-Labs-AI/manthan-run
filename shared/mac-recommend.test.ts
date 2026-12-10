import { describe, expect, test } from "bun:test";
import type { MacCatalogEntry, MacGgufBuild, MacModelCategory } from "./mac-catalog-types";
import { MAC_MEMORY_TIERS_GB } from "./mac-catalog-types";
import {
  pickMacDefault,
  practicalCtxFor,
  quantBits,
  quantFloorBits,
  recommendMacModel,
  recommendMacModels,
  reserveRecGb,
  tierAtOrBelow,
  verdictRank,
  type MacArchFacts,
  type MacFacts,
  type MacUseCase,
} from "./mac-recommend";

const GB = 1e9;

function build(quant: string, gb: number): MacGgufBuild {
  return {
    quant,
    hfRepo: "example/repo",
    revision: "0123456789abcdef0123456789abcdef01234567",
    file: `model-${quant}.gguf`,
    sizeBytes: Math.round(gb * GB),
    sha256: "a".repeat(64),
  };
}

function entry(
  id: string,
  builds: MacGgufBuild[],
  opts: { nativeContext: number; category?: MacModelCategory },
): MacCatalogEntry {
  const category = opts.category ?? "coding";
  return {
    id,
    displayName: id,
    family: "test",
    developer: "test",
    license: "Apache-2.0",
    licenseNote: null,
    categories: [category],
    primaryCategory: category,
    lifecycle: "recommended",
    validation: "not_tested_on_mac",
    evidence: "test",
    llamaArch: "test",
    nativeContext: opts.nativeContext,
    supportsTools: true,
    supportsReasoning: false,
    summary: "test",
    limitations: [],
    builds,
    tiers: [],
  };
}

// Constants from research doc sections 3.2 / 9.3.
const QWEN3_4B = entry("qwen3-4b", [build("Q4_K_M", 2.5)], { nativeContext: 40960 });
const LLAMA_8B = entry("llama-8b", [build("Q4_K_M", 4.92)], { nativeContext: 131072 });
const QWEN3_14B = entry("qwen3-14b", [build("Q4_K_M", 9.0)], { nativeContext: 40960 });
const GPT_OSS_20B = entry("gpt-oss-20b", [build("MXFP4", 12.1)], { nativeContext: 131072 });
const QWEN3_30B = entry(
  "qwen3-30b-a3b",
  [build("Q4_K_M", 18.6), build("Q6_K", 25.1), build("Q8_0", 32.5)],
  { nativeContext: 262144 },
);
const GLM_AIR = entry("glm-air", [build("Q2_K", 45)], { nativeContext: 131072 });

const ARCH: Record<string, MacArchFacts> = {
  "qwen3-4b": { kvBytesPerToken: 78336, activeParamsB: 4 },
  "llama-8b": { kvBytesPerToken: 69632, activeParamsB: 8.03 },
  "qwen3-14b": { kvBytesPerToken: 87040, activeParamsB: 14.8 },
  "gpt-oss-20b": { kvBytesPerToken: 13056, fixedStateGb: 0.03, activeParamsB: 3.6, totalParamsB: 21 },
  "qwen3-30b-a3b": { kvBytesPerToken: 52224, activeParamsB: 3.3, totalParamsB: 30.5 },
  "glm-air": { kvBytesPerToken: 100096, activeParamsB: 12, totalParamsB: 106 },
};

const ALL = [QWEN3_4B, LLAMA_8B, QWEN3_14B, GPT_OSS_20B, QWEN3_30B, GLM_AIR];

function rec(e: MacCatalogEntry, facts: MacFacts, useCase: MacUseCase = "coding") {
  return recommendMacModel({ entry: e, facts, useCase, arch: ARCH[e.id] });
}

const M1PRO = { chipFamily: "M1", chipTier: "pro", gpuCores: 14 } as const;
const M4 = { chipFamily: "M4", chipTier: "base", gpuCores: 10 } as const;
const M4PRO = { chipFamily: "M4", chipTier: "pro", gpuCores: 20 } as const;
const M4MAX40 = { chipFamily: "M4", chipTier: "max", gpuCores: 40 } as const;

describe("research doc tier table (memory verdicts, coding)", () => {
  test("16 GB: Qwen3-4B recommended, Llama 8B minimum, gpt-oss-20b not suitable", () => {
    const f: MacFacts = { ramGb: 16, ...M4 };
    expect(rec(QWEN3_4B, f).verdict).toBe("recommended");
    expect(rec(LLAMA_8B, f).verdict).toBe("minimum");
    const g = rec(GPT_OSS_20B, f);
    expect(g.verdict).toBe("not_suitable");
    expect(g.reason).toContain("GPU memory");
  });

  test("24 GB M4 Pro: Qwen3-14B and gpt-oss-20b recommended, 30B-A3B not suitable", () => {
    const f: MacFacts = { ramGb: 24, ...M4PRO };
    expect(rec(QWEN3_14B, f).verdict).toBe("recommended");
    expect(rec(GPT_OSS_20B, f).verdict).toBe("recommended");
    expect(rec(QWEN3_30B, f).verdict).toBe("not_suitable");
  });

  test("32 GB M1 Pro: 30B-A3B minimum at Q4 (recommended budget holds only 16k)", () => {
    const r = rec(QWEN3_30B, { ramGb: 32, ...M1PRO });
    expect(r.verdict).toBe("minimum");
    expect(r.quant).toBe("Q4_K_M");
  });

  test("64 GB M4 Max 40c: 30B-A3B recommended and picks the highest quality that stays recommended", () => {
    const r = rec(QWEN3_30B, { ramGb: 64, ...M4MAX40 });
    expect(r.verdict).toBe("recommended");
    expect(r.quant).toBe("Q8_0");
  });

  test("8 GB: no coding models", () => {
    const r = rec(QWEN3_4B, { ramGb: 8, chipFamily: "M1", chipTier: "base" });
    expect(r.verdict).toBe("not_suitable");
    expect(r.reasons.join(" ")).toContain("8 GB");
  });
});

describe("speed estimate", () => {
  test("M1 Pro 14c Llama 8B anchor within 10% of the measured 21-22.5 tok/s", () => {
    const r = rec(LLAMA_8B, { ramGb: 32, ...M1PRO });
    const [lo, hi] = r.estimated.decodeTokS!;
    const mid = (lo + hi) / 2;
    expect(mid).toBeGreaterThan(21.11 * 0.9);
    expect(mid).toBeLessThan(22.48 * 1.1);
  });

  test("unknown chip: no speed estimate and no measured value invented", () => {
    const r = rec(LLAMA_8B, { ramGb: 32 });
    expect(r.estimated.decodeTokS).toBeNull();
    expect(r.measured.decodeTokS).toBeNull();
  });
});

describe("monotonic across tiers", () => {
  for (const chip of [M1PRO, M4, M4PRO, M4MAX40]) {
    for (const useCase of ["coding", "chat", "long", "reasoning"] as MacUseCase[]) {
      test(`${chip.chipFamily} ${chip.chipTier} ${useCase}: more memory never lowers a verdict`, () => {
        for (const e of ALL) {
          let prev = -1;
          for (const ramGb of MAC_MEMORY_TIERS_GB) {
            const v = verdictRank(rec(e, { ramGb, ...chip }, useCase).verdict);
            expect(v).toBeGreaterThanOrEqual(prev);
            prev = v;
          }
        }
      });
    }
  }
});

describe("live state only lowers", () => {
  const states: Array<Partial<MacFacts>> = [
    { pressure: "normal" },
    { pressure: "warn" },
    { pressure: "critical" },
    { availableGb: 1 },
    { availableGb: 200 },
    { pressure: "warn", availableGb: 2 },
  ];
  test("every model, tier and state: verdict <= static verdict", () => {
    for (const e of ALL) {
      for (const ramGb of MAC_MEMORY_TIERS_GB) {
        const base = rec(e, { ramGb, ...M4PRO });
        for (const s of states) {
          const r = rec(e, { ramGb, ...M4PRO, ...s });
          expect(r.staticVerdict).toBe(base.staticVerdict);
          expect(verdictRank(r.verdict)).toBeLessThanOrEqual(verdictRank(base.verdict));
        }
      }
    }
  });

  test("critical pressure is not suitable now with a close-apps reason", () => {
    const r = rec(QWEN3_4B, { ramGb: 32, ...M4PRO, pressure: "critical" });
    expect(r.staticVerdict).toBe("recommended");
    expect(r.verdict).toBe("not_suitable");
    expect(r.reasons.join(" ")).toContain("close apps");
  });

  test("warn lowers recommended to minimum", () => {
    const r = rec(QWEN3_4B, { ramGb: 32, ...M4PRO, pressure: "warn" });
    expect(r.verdict).toBe("minimum");
  });
});

describe("GPU budget cap", () => {
  test("a measured budget below the RAM estimate excludes a model that fits by RAM", () => {
    const f: MacFacts = { ramGb: 24, ...M4PRO };
    expect(rec(GPT_OSS_20B, f).verdict).toBe("recommended");
    // Measured 12 GiB budget: 12.1 GB weights cannot fit under budget - 1 GiB.
    const capped = rec(GPT_OSS_20B, { ...f, gpuBudgetMib: 12 * 1024 });
    expect(capped.verdict).toBe("not_suitable");
    expect(capped.estimated.gpuBudgetMeasured).toBe(true);
    expect(capped.estimated.gpuBudgetGib).toBe(12);
  });

  test("estimated budget uses the RAM fraction when not measured", () => {
    const r = rec(QWEN3_4B, { ramGb: 24, ...M4PRO });
    expect(r.estimated.gpuBudgetMeasured).toBe(false);
    expect(r.estimated.gpuBudgetGib).toBe(18);
  });

  test("recommended reserve is max(10, 0.4 x RAM)", () => {
    expect(reserveRecGb(16)).toBe(10);
    expect(reserveRecGb(64)).toBeCloseTo(25.6, 5);
    expect(reserveRecGb(8)).toBe(5.5);
  });
});

describe("quant floor", () => {
  test("labels map to bits", () => {
    expect(quantBits("Q4_K_M")).toBe(4);
    expect(quantBits("UD-IQ3_XXS")).toBe(3);
    expect(quantBits("IQ4_XS")).toBe(4);
    expect(quantBits("Q8_0")).toBe(8);
    expect(quantBits("MXFP4")).toBe(4);
    expect(quantBits("Q2_K")).toBe(2);
    expect(quantBits("PTQ1_0")).toBe(1);
    expect(quantBits("BF16")).toBe(16);
  });

  test("floor is 3-bit for 30B+ and 4-bit below", () => {
    expect(quantFloorBits(106)).toBe(3);
    expect(quantFloorBits(8)).toBe(4);
  });

  test("a 2-bit 106B build is never offered even with memory to spare", () => {
    const r = rec(GLM_AIR, { ramGb: 64, ...M4MAX40, gpuBudgetMib: 60 * 1024 });
    expect(r.verdict).toBe("not_suitable");
    expect(r.build).toBeNull();
    expect(r.reason).toContain("quality floor");
  });
});

describe("configured / estimated / measured split", () => {
  test("measured only from recorded data for the same model (and quant when recorded)", () => {
    const facts: MacFacts = {
      ramGb: 32,
      ...M1PRO,
      measuredDecode: [
        { modelId: "llama-8b", quant: "Q4_K_M", tokS: 21.1, samples: 5, at: 1000 },
        { modelId: "other", quant: null, tokS: 99, samples: 1, at: 2000 },
      ],
    };
    const r = rec(LLAMA_8B, facts);
    expect(r.measured.decodeTokS).toBe(21.1);
    expect(r.measured.samples).toBe(5);
    expect(rec(QWEN3_4B, facts).measured.decodeTokS).toBeNull();
  });

  test("downloaded build is marked and preferred at the same verdict", () => {
    const facts: MacFacts = {
      ramGb: 64,
      ...M4MAX40,
      downloaded: [{ modelId: "qwen3-30b-a3b", quant: "Q6_K" }],
    };
    const r = rec(QWEN3_30B, facts);
    expect(r.verdict).toBe("recommended");
    expect(r.quant).toBe("Q6_K");
    expect(r.downloaded).toBe(true);
  });

  test("no architecture facts falls back to the catalog tier plan", () => {
    const e: MacCatalogEntry = {
      ...LLAMA_8B,
      tiers: [{ tierGb: 16, quant: "Q4_K_M", verdict: "minimum", ctx: 16384, estDecodeTokS: [12, 16] }],
    };
    const r = recommendMacModel({ entry: e, facts: { ramGb: 16 }, useCase: "coding", arch: null });
    expect(r.estimated.basis).toBe("catalog");
    expect(r.verdict).toBe("minimum");
    expect(r.quant).toBe("Q4_K_M");
    expect(r.configured.ctx).toBe(16384);
    expect(r.configured.estDecodeTokS).toEqual([12, 16]);
  });

  test("tierAtOrBelow rounds a reported 15.9 GB to the 16 GB tier", () => {
    expect(tierAtOrBelow(15.9)).toBe(16);
    expect(tierAtOrBelow(6)).toBeNull();
    expect(tierAtOrBelow(96)).toBe(64);
  });
});

describe("recommendMacModels ordering", () => {
  test("recommended first, catalog order kept within a verdict", () => {
    const rows = recommendMacModels({
      entries: ALL,
      facts: { ramGb: 16, ...M4 },
      useCase: "coding",
      arch: (e) => ARCH[e.id] ?? null,
    });
    const ranks = rows.map((r) => verdictRank(r.verdict));
    for (let i = 1; i < ranks.length; i++) expect(ranks[i]!).toBeLessThanOrEqual(ranks[i - 1]!);
    expect(rows[0]!.id).toBe("qwen3-4b");
  });
});

describe("rule 10 follows the catalog's Mac validation", () => {
  const hybrid = (validation: MacCatalogEntry["validation"]): MacCatalogEntry => ({
    ...entry("hybrid-4b", [build("Q4_K_M", 2.7)], { nativeContext: 262144, category: "lightweight" }),
    validation,
  });
  const arch: MacArchFacts = { kvBytesPerToken: 34816, fixedStateGb: 0.08, activeParamsB: 4, hybridLinear: true };
  const facts: MacFacts = { ramGb: 32, chipFamily: "M1", chipTier: "pro", gpuCores: 16 };

  test("unmeasured hybrid is capped at minimum", () => {
    const r = recommendMacModel({ entry: hybrid("static_checked"), facts, useCase: "lightweight", arch });
    expect(r.verdict).toBe("minimum");
    expect(r.reason).toContain("not yet measured");
  });

  test("measured_on_mac lifts the cap (CLI agrees with the catalog tiers)", () => {
    const r = recommendMacModel({ entry: hybrid("measured_on_mac"), facts, useCase: "lightweight", arch });
    expect(r.verdict).toBe("recommended");
  });

  test("real catalog: Qwen3.5 2B and 4B match their catalog tier verdict at 32 GB", async () => {
    const { MAC_CATALOG } = await import("./mac-catalog");
    for (const id of ["qwen3.5-2b", "qwen3.5-4b"]) {
      const e = MAC_CATALOG.find((x) => x.id === id);
      if (!e) continue;
      const tier = e.tiers.find((t) => t.tierGb === 32);
      const r = recommendMacModel({ entry: e, facts, useCase: "lightweight" });
      expect(r.verdict).toBe(tier!.verdict);
    }
  });
});

describe("per-model decode derate (catalog memory.decodeDerate)", () => {
  const facts: MacFacts = { ramGb: 64, chipFamily: "M4", chipTier: "max", gpuCores: 40 };
  const e = entry("d", [build("Q4_K_M", 18.6)], { nativeContext: 131072 });
  const arch: MacArchFacts = { kvBytesPerToken: 52224, activeParamsB: 3.3, totalParamsB: 30.5 };
  test("derate scales the decode estimate", () => {
    const base = recommendMacModel({ entry: e, facts, useCase: "chat", arch }).estimated.decodeTokS!;
    const slow = recommendMacModel({ entry: e, facts, useCase: "chat", arch: { ...arch, decodeDerate: 0.45 } }).estimated
      .decodeTokS!;
    expect(slow[1]).toBeCloseTo(base[1] * 0.45, 0);
  });
  test("real catalog: engine decode equals the memory model estimate", async () => {
    const { MAC_CATALOG } = await import("./mac-catalog");
    const { estimateDecodeTokS } = await import("./mac-memory-model");
    for (const id of ["qwen3-coder-next", "qwen3.6-35b-a3b"]) {
      const ent = MAC_CATALOG.find((x) => x.id === id);
      if (!ent?.memory?.decodeDerate) continue;
      const r = recommendMacModel({ entry: { ...ent, builds: [ent.builds[0]!] }, facts, useCase: "chat" });
      const want = estimateDecodeTokS({ family: "M4", tier: "max", gpuCores: 40 }, { ...ent.memory, weightsGb: ent.builds[0]!.sizeBytes / 1e9 });
      const mid = (r.estimated.decodeTokS![0] + r.estimated.decodeTokS![1]) / 2;
      expect(Math.abs(mid - want)).toBeLessThan(0.3);
    }
  });
});

describe("rule 11: practical context, not the model max", () => {
  test("ceiling per memory: 8K on 8 GB, 32K on 16-18 GB, 64K on 24-36 GB, 128K on 48-64 GB", () => {
    expect(practicalCtxFor(8, "chat")).toBe(8192);
    expect(practicalCtxFor(15.9, "coding")).toBe(32768);
    expect(practicalCtxFor(18, "coding")).toBe(32768);
    for (const gb of [24, 32, 36]) expect(practicalCtxFor(gb, "coding")).toBe(65536);
    for (const gb of [48, 64, 128]) expect(practicalCtxFor(gb, "coding")).toBe(131072);
    // Long documents get one step more, never past 128K.
    expect(practicalCtxFor(16, "long")).toBe(65536);
    expect(practicalCtxFor(32, "long")).toBe(131072);
    expect(practicalCtxFor(64, "long")).toBe(131072);
    expect(practicalCtxFor(4, "chat")).toBe(4096);
  });

  test("a 256K-native model on a 64 GB M4 Max gets 128K, not 256K", () => {
    const r = recommendMacModel({ entry: QWEN3_30B, facts: { ramGb: 64, chipFamily: "M4", chipTier: "max", gpuCores: 40 }, useCase: "coding", arch: ARCH["qwen3-30b-a3b"] });
    expect(r.verdict).toBe("recommended");
    expect(r.ctx).toBe(131072);
  });

  test("real catalog: every recommendation fits memory with the reserve and stays under the ceiling", async () => {
    const { customerVisibleMacCatalog } = await import("./mac-catalog");
    const { macBudgets } = await import("./mac-memory-model");
    const chips: Array<Pick<MacFacts, "chipFamily" | "chipTier">> = [
      { chipFamily: "M1", chipTier: "base" }, { chipFamily: "M2", chipTier: "pro" }, { chipFamily: "M4", chipTier: "max" },
    ];
    for (const ent of customerVisibleMacCatalog()) {
      for (const ramGb of [8, 16, 18, 24, 32, 36, 48, 64]) {
        for (const chip of chips) {
          const r = recommendMacModel({ entry: ent, facts: { ramGb, ...chip } });
          if (r.verdict === "not_suitable" || !r.build) continue;
          const useCase = r.primaryCategory === "long_context" ? "long" : "coding";
          expect(r.ctx).toBeLessThanOrEqual(practicalCtxFor(ramGb, useCase));
          expect(r.ctx).toBeLessThanOrEqual(ent.nativeContext);
          const { recBudget, minBudget } = macBudgets(ramGb);
          const budget = r.verdict === "recommended" ? recBudget : minBudget;
          expect(r.estimated.needGib!).toBeLessThanOrEqual(Math.round(budget * 10) / 10 + 0.05);
        }
      }
    }
  });
});

describe("rule 12: default pick per use case", () => {
  const row = (id: string, tested: boolean, verdict: "recommended" | "minimum" | "not_suitable" = "minimum", primaryCategory: MacModelCategory = "coding") => ({ id, tested, verdict, primaryCategory });
  test("an untested model ranked first loses to a tested one that runs", () => {
    expect(pickMacDefault([row("new", false), row("proven", true)], "coding")?.id).toBe("proven");
  });
  test("tested beats untested even when the untested one has the better verdict", () => {
    expect(pickMacDefault([row("new", false, "recommended"), row("proven", true, "minimum")], "coding")?.id).toBe("proven");
  });
  test("catalog-recommended lifecycle comes before tested", () => {
    expect(pickMacDefault([{ ...row("listed", true), lifecycle: "available" as const }, { ...row("featured", false), lifecycle: "recommended" as const }], "coding")?.id).toBe("featured");
  });
  test("catalog order decides between two tested models; not-suitable rows never win", () => {
    expect(pickMacDefault([row("a", true), row("b", true)], "coding")?.id).toBe("a");
    expect(pickMacDefault([row("a", true, "not_suitable"), row("b", false)], "coding")?.id).toBe("b");
    expect(pickMacDefault([row("chat", true, "recommended", "chat")], "coding")?.id).toBe("chat");
    expect(pickMacDefault([], "coding")).toBeNull();
  });

  test("real catalog: Qwen3 Coder 30B-A3B is the coding default on every Mac it runs on", async () => {
    const { MAC_CATALOG, customerVisibleMacCatalog } = await import("./mac-catalog");
    const entries = customerVisibleMacCatalog().filter((e) => e.categories.includes("coding"));
    const order = new Map(MAC_CATALOG.map((e, i) => [e.id, i] as const));
    const macs: MacFacts[] = [
      { ramGb: 24, chipFamily: "M4", chipTier: "pro" },
      { ramGb: 32, chipFamily: "M1", chipTier: "pro" },
      { ramGb: 36, chipFamily: "M3", chipTier: "max" },
      { ramGb: 48, chipFamily: "M4", chipTier: "pro", gpuCores: 20 },
      { ramGb: 64, chipFamily: "M4", chipTier: "max", gpuCores: 40 },
    ];
    for (const facts of macs) {
      const rows = recommendMacModels({ entries, facts, useCase: "coding" });
      const q36 = rows.find((r) => r.id === "qwen3.6-35b-a3b")!;
      expect(q36.tested).toBe(false);
      expect(pickMacDefault(rows, "coding", order)?.id).toBe("qwen3-coder-30b-a3b");
    }
  });
});

describe("measured values name their runtime", () => {
  test("agent-recorded decode is llama.cpp; nothing recorded means no runtime", () => {
    const facts: MacFacts = { ramGb: 32, chipFamily: "M1", chipTier: "pro", measuredDecode: [{ modelId: "qwen3-30b-a3b", quant: "Q4_K_M", tokS: 41, samples: 3, at: 1 }] };
    const r = recommendMacModel({ entry: QWEN3_30B, facts, arch: ARCH["qwen3-30b-a3b"] });
    expect(r.measured.runtime).toBe("llamacpp");
    const none = recommendMacModel({ entry: QWEN3_30B, facts: { ramGb: 32 }, arch: ARCH["qwen3-30b-a3b"] });
    expect(none.measured.runtime).toBeNull();
  });
});
