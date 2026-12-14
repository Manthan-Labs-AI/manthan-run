import { beforeEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { getMacCatalogEntry, MAC_CATALOG, macBuildForPresetId, macBuildForTier, macPresetIdForBuild } from "./mac-catalog";
import { localViewForModel } from "./mac-model-local";
import {
  classifyMacModelFit,
  filterMacModelsForMachine,
} from "./mac-model-fit";
import { setMetalGpuBudgetProvider } from "./metal-memory-plan";
import { catalogFileWeightGb, explicitWeightGbApprox, getModelNativeLimits, recommendSpawnLimits } from "./model-limits";

describe("classifyMacModelFit", () => {
  test("8GB marks large models unavailable", () => {
    const row = classifyMacModelFit({
      modelId: "qwen3.6-27b",
      ramTotalGb: 8,
      ramFreeGb: 5,
    });
    expect(row.fit).toBe("unavailable");
  });

  test("8GB keeps small models supported or tight", () => {
    const row = classifyMacModelFit({
      modelId: "qwen1.5b",
      ramTotalGb: 8,
      ramFreeGb: 5,
    });
    expect(row.fit === "supported" || row.fit === "tight").toBe(true);
  });

  test("32GB can support mid-size models", () => {
    const row = classifyMacModelFit({
      modelId: "qwen3.5-4b",
      ramTotalGb: 32,
      ramFreeGb: 20,
    });
    expect(row.fit).not.toBe("unavailable");
  });

  test("64GB with tiny reported free is still supported (macOS reclaimable)", () => {
    // Activity Monitor often shows ~4–8GB "free" on a quiet 64GB Mac.
    const row = classifyMacModelFit({
      modelId: "qwen2.5-coder-14b",
      ramTotalGb: 64,
      ramFreeGb: 6,
    });
    expect(row.fit).toBe("supported");
    expect(row.recommendedCtx).toBeGreaterThanOrEqual(32_768);
  });
});

describe("filterMacModelsForMachine", () => {
  test("hides unavailable by default", () => {
    const rows = filterMacModelsForMachine({
      modelIds: ["qwen1.5b", "qwen3.6-27b"],
      ramTotalGb: 8,
      ramFreeGb: 5,
    });
    expect(rows.every((r) => r.fit !== "unavailable")).toBe(true);
    expect(rows.some((r) => r.id === "qwen1.5b")).toBe(true);
    expect(rows.some((r) => r.id === "qwen3.6-27b")).toBe(false);
  });

  test("includeUnavailable lists them", () => {
    const rows = filterMacModelsForMachine({
      modelIds: ["qwen3.6-27b"],
      ramTotalGb: 8,
      includeUnavailable: true,
    });
    expect(rows).toHaveLength(1);
    expect(rows[0]!.fit).toBe("unavailable");
  });
});

describe("catalog builds without an explicit memory plan use the pinned file size", () => {
  // Hash of localViewForModel + recommendSpawnLimits for every catalog id (entry and preset ids)
  // whose recipe row states its own weight, at ten memory sizes, recorded before the file-size
  // fallback existed (7 Dec 2026). Those ids must stay byte-identical.
// 14 Dec 2026: changed only by the Gemma 4 26B f16-first KV policy (gemma-4, gemma-4-26b, gemma-4-26b-a4b,
// gemma4-26b-a4b at 32 GB and above: cacheTypeK/V and the rationale text; context and slots unchanged; every other
// id identical, verified by a per-id diff against the previous tree).
  const EXPLICIT_PLANS_SHA256 = "802f8bd8368c7f8a6bf6ee5e092b4859f9dbdc0af4b044c8917da6b493a8cdc2";
  const EXPLICIT_IDS = [
    "bonsai-2", "bonsai-2-27b", "cascade-2", "deepseek-coder-v2-lite",
    "deepseek-coder-v2-lite-instruct", "devstral-small-2", "devstral-small-2-24b",
    "devstral-small-2-2512", "gemma-4", "gemma-4-26b", "gemma-4-26b-a4b", "gemma-4-31b",
    "gemma-4-e4b", "gemma4-26b-a4b", "glm-4.7", "glm-4.7-flash", "glm-4.7-flash-iq3", "glm-4.7-iq3",
    "glm4.7-flash", "iquest-14b-thinking", "iquest-coder-v1-14b", "iquest-coder-v1-14b-thinking",
    "laguna-xs", "laguna-xs-2.1", "llama3.1-8b", "mellum2-12b-a2.5b-thinking",
    "mellum2-12b-thinking", "mellum2-thinking", "mellum2.1-12b-thinking", "mellum2.1-thinking",
    "ministral-3-14b", "ministral-3-14b-instruct", "ministral-3-14b-instruct-2512",
    "ministral3-14b", "nemotron-cascade-2", "nemotron-cascade-2-30b-a3b", "north-mini-code",
    "north-mini-code-1.0", "north-mini-code-1.0-iq3", "north-mini-code-iq3", "qwen-3-14b",
    "qwen1.5b", "qwen3-14b", "qwen3-coder-30b", "qwen3-coder-30b-a3b", "qwen3-coder-30b-a3b-iq3",
    "qwen3-coder-30b-iq3", "qwen3-omni", "qwen3-omni-30b-a3b", "qwen3.14b", "qwen3.5",
    "qwen3.5-27b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-4b-sidecar", "qwen3.5-9b", "qwen3.6",
    "qwen3.6-27b", "qwen3.6-35b-a3b", "qwen3.6-35b-a3b-iq3", "qwen3.6-35b-a3b-iq4",
    "qwen3.6-35b-a3b-q3", "qwen3.6-35b-a3b-q5", "qwen3.6-35b-a3b-q6", "qwen3.6-35b-a3b-q8",
    "qwen3.8-27b", "ternary-bonsai-2",
  ];
  const RAMS = [8, 16, 18, 24, 32, 36, 48, 64, 96, 128];
  const catalogIds = (): string[] =>
    [...new Set(MAC_CATALOG.flatMap((e) => [e.id, ...e.builds.flatMap((b) => b.presetIds ?? [])]))].sort();

  beforeEach(() => setMetalGpuBudgetProvider(null));

  test("ids with an explicit plan are unchanged", () => {
    const explicit = EXPLICIT_IDS;
    const ids = catalogIds();
    for (const id of explicit) {
      expect(ids).toContain(id);
      expect(explicitWeightGbApprox(id)).toBeDefined();
    }
    const out = explicit.map((id) => [
      id,
      RAMS.map((r) => [localViewForModel({ modelId: id, ramTotalGb: r }), recommendSpawnLimits({ modelId: id, ramTotalGb: r })]),
    ]);
    expect(createHash("sha256").update(JSON.stringify(out)).digest("hex")).toBe(EXPLICIT_PLANS_SHA256);
    for (const id of explicit) expect(getModelNativeLimits(id).weightGbApprox).toBe(explicitWeightGbApprox(id)!);
  });

  test("ids without one get the size of their pinned build (all shards), not 8 GB", () => {
    const rest = catalogIds().filter((id) => explicitWeightGbApprox(id) == null);
    // The catalog ids without an explicit plan on 7 Dec 2026 (a build may add explicit rows).
    for (const id of [
      "devstral-small-24b",
      "gemma-4-12b",
      "gpt-oss-20b",
      "laguna-xs-2",
      "laguna-xs.2",
      "qwen3-coder-30b-a3b-instruct",
      "qwen3-coder-next",
      "qwen3-coder-next-fp8",
      "qwen3-omni-30b-a3b-instruct",
      "qwen3.coder-next",
    ]) expect(rest).toContain(id);
    expect(rest.some((id) => EXPLICIT_IDS.includes(id))).toBe(false);
    for (const id of rest) {
      const build = macBuildForPresetId(id)?.build ?? getMacCatalogEntry(id)!.builds[0]!;
      const gb = getModelNativeLimits(id).weightGbApprox!;
      expect(Math.abs(gb - build.sizeBytes / 1e9)).toBeLessThan(0.006);
      expect(catalogFileWeightGb(id)).toBe(gb);
    }
    // An id outside the catalog keeps the generic default.
    expect(catalogFileWeightGb("not-a-catalog-model")).toBeNull();
    expect(getModelNativeLimits("not-a-catalog-model").weightGbApprox).toBe(8);
  });

  test("gpt-oss-20b: a realistic estimate (12.11 GB MXFP4 file)", () => {
    expect(getModelNativeLimits("gpt-oss-20b").weightGbApprox).toBe(12.11);
    // 16 GB cannot hold 12.1 GB of weights plus runtime and macOS (the catalog plan agrees).
    expect(classifyMacModelFit({ modelId: "gpt-oss-20b", ramTotalGb: 16 }).fit).toBe("unavailable");
    expect(getMacCatalogEntry("gpt-oss-20b")!.tiers.find((t) => t.tierGb === 16)!.verdict).toBe("not_suitable");
    const v32 = localViewForModel({ modelId: "gpt-oss-20b", ramTotalGb: 32 });
    expect(v32.fit).toBe("supported");
    expect(v32.weightGb).toBe(12.11);
    expect(v32.recommendedCtx).toBe(65_536);
  });

  test("qwen3-coder-next is refused on a 32 GB Mac (the check `serve` runs before any download)", () => {
    // `serve` resolves the build first (findLocalModel: the tier's build, else the first), then
    // checks its run id with classifyMacModelFit, then pulls.
    const build = macBuildForTier("qwen3-coder-next", 32) ?? getMacCatalogEntry("qwen3-coder-next")!.builds[0]!;
    expect(build.sizeBytes).toBeGreaterThan(36e9);
    const runId = macPresetIdForBuild(build)!;
    expect(runId).toBe("qwen3-coder-next");
    const row = classifyMacModelFit({ modelId: runId, ramTotalGb: 32 });
    expect(row.fit).toBe("unavailable");
    expect(row.reason).toBe("Needs more memory than this Mac has (32GB).");
    expect(classifyMacModelFit({ modelId: runId, ramTotalGb: 36 }).fit).toBe("unavailable");
    expect(classifyMacModelFit({ modelId: runId, ramTotalGb: 48 }).fit).not.toBe("unavailable");
  });
});
