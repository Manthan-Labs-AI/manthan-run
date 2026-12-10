import { describe, expect, test } from "bun:test";
import type { MacCatalogEntry, MacTierPlan } from "./mac-catalog-types";
import {
  buildBits,
  buildText,
  contextShort,
  customerMacViews,
  downloadSizeLabel,
  isCustomerMacLifecycle,
  MAC_NOT_TESTED_LABEL,
  MAC_TESTED_LABEL,
  macDefaultFor,
  macFitAt,
  macModelView,
  macPicksFor,
  macTierAtOrBelow,
  runsOnMac,
  speedRangeText,
} from "./mac-catalog-view";

function entry(over: Partial<MacCatalogEntry> & { id: string; tiers: MacTierPlan[] }): MacCatalogEntry {
  return {
    displayName: over.id.toUpperCase(),
    family: "Fam",
    developer: "Dev",
    license: "Apache-2.0",
    licenseNote: null,
    categories: ["chat"],
    primaryCategory: "chat",
    lifecycle: "available",
    validation: "not_tested_on_mac",
    evidence: "fixture",
    llamaArch: "qwen3",
    nativeContext: 131072,
    supportsTools: true,
    supportsReasoning: false,
    summary: "A fixture model.",
    limitations: [],
    builds: [
      { quant: "Q4_K_M", hfRepo: "x/y", revision: "r", file: "a.gguf", sizeBytes: 17_700_000_000, sha256: "0" },
      { quant: "UD-IQ3_XXS", hfRepo: "x/y", revision: "r", file: "b.gguf", sizeBytes: 12_000_000_000, sha256: "0" },
    ],
    ...over,
  };
}

const tier = (tierGb: MacTierPlan["tierGb"], verdict: MacTierPlan["verdict"], quant = "Q4_K_M", est: [number, number] | null = [20, 35]): MacTierPlan => ({
  tierGb,
  verdict,
  quant,
  ctx: 32768,
  estDecodeTokS: est,
});

describe("mac-catalog-view formatting", () => {
  test("tier at or below rounds and floors", () => {
    expect(macTierAtOrBelow(15.9)).toBe(16);
    expect(macTierAtOrBelow(20)).toBe(18);
    expect(macTierAtOrBelow(128)).toBe(64);
    expect(macTierAtOrBelow(6)).toBeNull();
    expect(macTierAtOrBelow(null)).toBeNull();
  });
  test("build bits and plain build text, no engine names", () => {
    expect(buildBits("Q4_K_M")).toBe(4);
    expect(buildBits("UD-IQ3_XXS")).toBe(3);
    expect(buildBits("Q8_0")).toBe(8);
    expect(buildBits("BF16")).toBe(16);
    expect(buildBits("MXFP4")).toBe(4);
    expect(buildText({ quant: "Q4_K_M", sizeBytes: 17_700_000_000 })).toBe("4-bit, 17.7 GB download");
    expect(buildText({ quant: "Q4_K_M", sizeBytes: 17_700_000_000 })).not.toMatch(/gguf|llama|mlx|Q4_K/i);
  });
  test("sizes, speeds and context", () => {
    expect(downloadSizeLabel(850_000_000)).toBe("850 MB");
    expect(downloadSizeLabel(0)).toBeNull();
    expect(speedRangeText([20, 35])).toBe("About 20-35 tokens/s");
    expect(speedRangeText([12, 12])).toBe("About 12 tokens/s");
    expect(speedRangeText(null)).toBeNull();
    expect(contextShort(32768)).toBe("32K");
    expect(contextShort(1_048_576)).toBe("1M");
  });
});

describe("mac-catalog-view projections", () => {
  const big = entry({ id: "big", tiers: [tier(16, "not_suitable"), tier(24, "minimum", "UD-IQ3_XXS"), tier(32, "recommended")] });
  const small = entry({ id: "small", lifecycle: "recommended", validation: "measured_on_mac", tiers: [tier(8, "minimum"), tier(16, "recommended")] });
  const hidden = entry({ id: "gone", lifecycle: "hidden", tiers: [tier(16, "recommended")] });
  const internal = entry({ id: "lab", lifecycle: "internal", tiers: [tier(16, "recommended")] });

  test("validation label only says tested with a measured run", () => {
    expect(macModelView(small).validationLabel).toBe(MAC_TESTED_LABEL);
    expect(macModelView(small).tested).toBe(true);
    expect(macModelView(big).validationLabel).toBe(MAC_NOT_TESTED_LABEL);
    expect(macModelView(entry({ id: "s", validation: "static_checked", tiers: [] })).validationLabel).toBe(MAC_NOT_TESTED_LABEL);
  });

  test("view carries tiers, smallest memory and downloads per tier build", () => {
    const v = macModelView(big);
    expect(v.minMemoryGb).toBe(24);
    expect(v.recommendedMemoryGb).toBe(32);
    expect(v.smallestDownloadBytes).toBe(12_000_000_000);
    expect(v.tiers.find((t) => t.tierGb === 24)?.buildText).toBe("3-bit, 12.0 GB download");
    expect(v.runCommand).toBe("manthan run --model big");
  });

  test("customer views drop hidden and internal", () => {
    expect(isCustomerMacLifecycle("hidden")).toBe(false);
    expect(customerMacViews([big, small, hidden, internal]).map((v) => v.id)).toEqual(["big", "small"]);
  });

  test("fit at memory uses the tier at or below; runsOnMac excludes not suitable", () => {
    const v = macModelView(big);
    expect(macFitAt(v, 16)?.verdict).toBe("not_suitable");
    expect(macFitAt(v, 36)?.tierGb).toBe(32);
    expect(runsOnMac(v, 16)).toBe(false);
    expect(runsOnMac(v, 24)).toBe(true);
    expect(runsOnMac(v, 4)).toBe(false);
  });

  test("picks rank recommended first, then lifecycle, and filter by use case", () => {
    const coder = entry({ id: "coder", categories: ["coding", "chat"], primaryCategory: "coding", tiers: [tier(16, "recommended", "Q4_K_M", [10, 15])] });
    const views = customerMacViews([big, small, coder, hidden]);
    expect(macPicksFor(views, 16, "chat").map((v) => v.id)).toEqual(["small", "coder"]);
    expect(macPicksFor(views, 16, "coding").map((v) => v.id)).toEqual(["coder"]);
    expect(macPicksFor(views, 32, null)[0]?.id).toBe("small");
    expect(macPicksFor(views, 4, null)).toEqual([]);
  });
});

describe("macDefaultFor: tested on a Mac beats catalog order", () => {
  const coder = (id: string, validation: MacCatalogEntry["validation"], tiers = [tier(32, "minimum")]) =>
    entry({ id, validation, categories: ["coding"], primaryCategory: "coding", lifecycle: "recommended", tiers });
  test("an untested model ranked first is not the default while a tested one runs", () => {
    const views = customerMacViews([coder("new-untested", "static_checked"), coder("proven", "measured_on_mac")]);
    expect(macDefaultFor(views, 32, "coding")?.id).toBe("proven");
  });
  test("once both are tested, catalog order decides", () => {
    const views = customerMacViews([coder("new", "measured_on_mac"), coder("proven", "measured_on_mac")]);
    expect(macDefaultFor(views, 32, "coding")?.id).toBe("new");
  });
  test("a catalog-recommended model still beats a tested one the catalog only lists as available", () => {
    const listed = entry({ id: "listed-tested", validation: "measured_on_mac", categories: ["chat"], primaryCategory: "chat", lifecycle: "available", tiers: [tier(32, "minimum")] });
    const featured = entry({ id: "featured", validation: "static_checked", categories: ["chat"], primaryCategory: "chat", lifecycle: "recommended", tiers: [tier(32, "minimum")] });
    expect(macDefaultFor(customerMacViews([listed, featured]), 32, "chat")?.id).toBe("featured");
  });
  test("an untested model is the default when it is the only one that runs", () => {
    const views = customerMacViews([coder("small-untested", "static_checked", [tier(16, "minimum")]), coder("proven", "measured_on_mac", [tier(16, "not_suitable"), tier(32, "minimum")])]);
    expect(macDefaultFor(views, 16, "coding")?.id).toBe("small-untested");
  });
});

describe("macDefaultFor with the real catalog", () => {
  test("coding defaults to the proven Qwen3 Coder 30B-A3B wherever it runs", async () => {
    const { MAC_CATALOG } = await import("./mac-catalog");
    const { macDefaultFor } = await import("./mac-catalog-view");
    const views = customerMacViews(MAC_CATALOG);
    for (const gb of [24, 32, 36, 48, 64]) expect(macDefaultFor(views, gb, "coding")?.id).toBe("qwen3-coder-30b-a3b");
    // Too small for 30B-class models: the small coder is the only one that runs.
    expect(macDefaultFor(views, 16, "coding")?.id).toBe("mellum2.1-12b-thinking");
    // 8 GB: no coding pick at all, never a chat model in its place.
    expect(macDefaultFor(views, 8, "coding")).toBeNull();
    expect(macDefaultFor(views, 8, "chat")).not.toBeNull();
    // No hidden or internal model is ever proposed.
    for (const gb of [8, 16, 24, 32, 64]) for (const u of ["chat", "coding", "reasoning", "long_context", "lightweight"] as const) {
      const v = macDefaultFor(views, gb, u);
      if (v) expect(["recommended", "available"]).toContain(v.lifecycle);
    }
  });
});
