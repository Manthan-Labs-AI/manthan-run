/**
 * Customer view of the Mac catalog (Lane C). Pure projections over `MacCatalogEntry`
 * (shared/mac-catalog-types.ts) used by the API marketplace enrichment and the console.
 *
 * Rules carried here:
 *   - A customer picks a model, never an engine. Nothing in this view names an engine or a
 *     file format. The build appears only as plain language ("4-bit, 17.7 GB download").
 *   - Configured, estimated and measured values stay distinct. Speed ranges from the tier
 *     plan are estimates; context per tier is the configured plan.
 *   - "Tested on a Mac" only when the catalog records a measured Mac run.
 *   - Hidden and internal models are never listed for discovery (they still run by id).
 */
import { MAC_MEMORY_TIERS_GB, type MacCatalogEntry, type MacGgufBuild, type MacLifecycle, type MacMemoryTierGb, type MacModelCategory, type MacTierPlan, type MacValidation } from "./mac-catalog-types";

export type MacVerdict = MacTierPlan["verdict"];

export const MAC_VERDICT_LABEL: Record<MacVerdict, string> = {
  recommended: "Recommended",
  minimum: "Minimum",
  not_suitable: "Not suitable",
};

/** One line per verdict for customers (docs and tooltips use the same words). */
export const MAC_VERDICT_HELP: Record<MacVerdict, string> = {
  recommended: "Runs well with your usual apps open.",
  minimum: "Runs with little else open. Close heavy apps first.",
  not_suitable: "Needs more memory than this Mac has.",
};

export const MAC_CATEGORY_LABEL: Record<MacModelCategory, string> = {
  chat: "Chat",
  coding: "Coding",
  reasoning: "Reasoning",
  tool_calling: "Tool calling",
  long_context: "Long context",
  lightweight: "Lightweight",
  structured_output: "Structured output",
};

export const MAC_CATEGORY_ORDER: readonly MacModelCategory[] = ["chat", "coding", "reasoning", "tool_calling", "long_context", "structured_output", "lightweight"];

/** Use cases a person picks on Your Mac and Deploy (a subset of categories, in this order). */
export const MAC_USE_CASES: readonly MacModelCategory[] = ["chat", "coding", "reasoning", "long_context", "lightweight"];

export const MAC_TESTED_LABEL = "Tested on a Mac";
export const MAC_NOT_TESTED_LABEL = "Not yet tested on a Mac";

export function macValidationLabel(v: MacValidation): string {
  return v === "measured_on_mac" ? MAC_TESTED_LABEL : MAC_NOT_TESTED_LABEL;
}

/** Listed for discovery. Hidden and internal ids still run when named. */
export function isCustomerMacLifecycle(l: MacLifecycle): boolean {
  return l === "recommended" || l === "available";
}

/** The tier a Mac with `gb` of memory plans against: the largest tier at or below it. */
export function macTierAtOrBelow(gb: number | null | undefined): MacMemoryTierGb | null {
  if (gb == null || !Number.isFinite(gb) || gb <= 0) return null;
  // A 16 GB Mac reports about 15.9 GB; round to the nearest whole GB first.
  const g = Math.round(gb);
  let best: MacMemoryTierGb | null = null;
  for (const t of MAC_MEMORY_TIERS_GB) if (t <= g) best = t;
  return best;
}

/** Weight bits from a published build label: "Q4_K_M" 4, "UD-IQ3_XXS" 3, "Q8_0" 8, "BF16" 16. null when unknown. */
export function buildBits(quant: string): number | null {
  const q = quant.toUpperCase();
  if (/(^|[^A-Z])(BF16|F16)($|[^0-9])/.test(q)) return 16;
  if (/MXFP4/.test(q)) return 4;
  const m = q.match(/(?:^|[^A-Z])I?Q(\d)(?:_|$)/) ?? q.match(/Q(\d)/);
  return m ? Number(m[1]) : null;
}

/** "17.7 GB" (decimal gigabytes, the unit macOS Finder uses). */
export function downloadSizeLabel(bytes: number | null | undefined): string | null {
  if (bytes == null || !Number.isFinite(bytes) || bytes <= 0) return null;
  const gb = bytes / 1e9;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

/** "4-bit, 17.7 GB download". Plain language only. */
export function buildText(build: Pick<MacGgufBuild, "quant" | "sizeBytes"> | null | undefined): string | null {
  if (!build) return null;
  const bits = buildBits(build.quant);
  const size = downloadSizeLabel(build.sizeBytes);
  const parts = [bits != null ? `${bits}-bit` : null, size ? `${size} download` : null].filter(Boolean);
  return parts.length ? parts.join(", ") : null;
}

/** "About 20-35 tokens/s". Always shown with an Estimate label. */
export function speedRangeText(range: readonly [number, number] | null | undefined): string | null {
  if (!range) return null;
  const [a, b] = range;
  if (!Number.isFinite(a) || !Number.isFinite(b) || a <= 0 || b <= 0) return null;
  const lo = Math.round(Math.min(a, b));
  const hi = Math.round(Math.max(a, b));
  return lo === hi ? `About ${lo} tokens/s` : `About ${lo}-${hi} tokens/s`;
}

/** "32K" style context label (1024 based, matches tokenCountLabel). */
export function contextShort(n: number | null | undefined): string | null {
  if (n == null || !Number.isFinite(n) || n <= 0) return null;
  if (n >= 1_048_576) return `${Math.round(n / 1_048_576)}M`;
  return `${Math.round(n / 1024)}K`;
}

export type MacTierView = {
  tierGb: MacMemoryTierGb;
  verdict: MacVerdict;
  /** Configured context on this tier (plan), in tokens. */
  ctx: number;
  /** Estimated decode speed range, tokens per second. Always an Estimate. */
  estDecodeTokS: [number, number] | null;
  /** Download size of the build used on this tier. */
  downloadBytes: number | null;
  /** "4-bit, 17.7 GB download". */
  buildText: string | null;
};

export type MacModelView = {
  id: string;
  displayName: string;
  family: string;
  developer: string;
  lifecycle: MacLifecycle;
  validation: MacValidation;
  /** "Tested on a Mac" or "Not yet tested on a Mac". */
  validationLabel: string;
  tested: boolean;
  categories: MacModelCategory[];
  primaryCategory: MacModelCategory;
  license: string;
  licenseNote: string | null;
  summary: string;
  limitations: string[];
  nativeContext: number;
  supportsTools: boolean;
  supportsReasoning: boolean;
  /** One row per catalog tier, smallest first. */
  tiers: MacTierView[];
  /** Smallest memory tier it runs on (Minimum or better), null when none. */
  minMemoryGb: MacMemoryTierGb | null;
  /** Smallest memory tier where it is Recommended, null when none. */
  recommendedMemoryGb: MacMemoryTierGb | null;
  /** Smallest download across its builds. */
  smallestDownloadBytes: number | null;
  /** `manthan run --model <id>` */
  runCommand: string;
};

export function macRunCommand(id: string): string {
  return `manthan run --model ${id}`;
}

export function macModelView(e: MacCatalogEntry): MacModelView {
  const buildBy = new Map(e.builds.map((b) => [b.quant, b] as const));
  const tiers: MacTierView[] = e.tiers
    .slice()
    .sort((a, b) => a.tierGb - b.tierGb)
    .map((t) => {
      const build = buildBy.get(t.quant) ?? null;
      return {
        tierGb: t.tierGb,
        verdict: t.verdict,
        ctx: t.ctx,
        estDecodeTokS: t.estDecodeTokS ? [t.estDecodeTokS[0], t.estDecodeTokS[1]] : null,
        downloadBytes: build?.sizeBytes ?? null,
        buildText: buildText(build),
      };
    });
  const sizes = e.builds.map((b) => b.sizeBytes).filter((n) => Number.isFinite(n) && n > 0);
  return {
    id: e.id,
    displayName: e.displayName,
    family: e.family,
    developer: e.developer,
    lifecycle: e.lifecycle,
    validation: e.validation,
    validationLabel: macValidationLabel(e.validation),
    tested: e.validation === "measured_on_mac",
    categories: [...e.categories],
    primaryCategory: e.primaryCategory,
    license: e.license,
    licenseNote: e.licenseNote,
    summary: e.summary,
    limitations: [...e.limitations],
    nativeContext: e.nativeContext,
    supportsTools: e.supportsTools,
    supportsReasoning: e.supportsReasoning,
    tiers,
    minMemoryGb: tiers.find((t) => t.verdict !== "not_suitable")?.tierGb ?? null,
    recommendedMemoryGb: tiers.find((t) => t.verdict === "recommended")?.tierGb ?? null,
    smallestDownloadBytes: sizes.length ? Math.min(...sizes) : null,
    runCommand: macRunCommand(e.id),
  };
}

/** Customer-listed views, in catalog order. */
export function customerMacViews(entries: readonly MacCatalogEntry[]): MacModelView[] {
  return entries.filter((e) => isCustomerMacLifecycle(e.lifecycle)).map(macModelView);
}

/** The plan for a Mac with `gb` of memory: the tier at or below it, or null under 8 GB / no plan. */
export function macFitAt(view: Pick<MacModelView, "tiers">, gb: number | null | undefined): MacTierView | null {
  const tier = macTierAtOrBelow(gb);
  if (tier == null) return null;
  // A tier the plan skips inherits the largest planned tier below it (more memory never fits worse).
  let best: MacTierView | null = null;
  for (const t of view.tiers) if (t.tierGb <= tier && (best == null || t.tierGb > best.tierGb)) best = t;
  return best;
}

/** Runs on a Mac with `gb` of memory (Recommended or Minimum). */
export function runsOnMac(view: Pick<MacModelView, "tiers">, gb: number | null | undefined): boolean {
  const fit = macFitAt(view, gb);
  return fit != null && fit.verdict !== "not_suitable";
}

const VERDICT_RANK: Record<MacVerdict, number> = { recommended: 0, minimum: 1, not_suitable: 2 };

/**
 * Models for a use case on a Mac with `gb` of memory, best first: Recommended before Minimum,
 * catalog-recommended before available, the use case as primary category first, tested on a
 * Mac first, then the higher estimated speed. Not-suitable models are left out.
 */
export function macPicksFor(views: readonly MacModelView[], gb: number | null | undefined, useCase: MacModelCategory | null): MacModelView[] {
  const scored = views
    .filter((v) => isCustomerMacLifecycle(v.lifecycle))
    .filter((v) => !useCase || v.categories.includes(useCase))
    .map((v) => ({ v, fit: macFitAt(v, gb) }))
    .filter((x): x is { v: MacModelView; fit: MacTierView } => x.fit != null && x.fit.verdict !== "not_suitable");
  return scored
    .sort(
      (a, b) =>
        VERDICT_RANK[a.fit.verdict] - VERDICT_RANK[b.fit.verdict] ||
        Number(b.v.lifecycle === "recommended") - Number(a.v.lifecycle === "recommended") ||
        Number(useCase != null && b.v.primaryCategory === useCase) - Number(useCase != null && a.v.primaryCategory === useCase) ||
        Number(b.v.tested) - Number(a.v.tested) ||
        (b.fit.estDecodeTokS?.[0] ?? 0) - (a.fit.estDecodeTokS?.[0] ?? 0) ||
        a.v.displayName.localeCompare(b.v.displayName, "en", { numeric: true }),
    )
    .map((x) => x.v);
}

/**
 * The catalog default for a use case on a Mac: among models whose primary use is `useCase`
 * and that run on this memory (Recommended or Minimum), catalog-recommended models first,
 * then the first one tested on a Mac (a recorded llama.cpp run), then catalog order (the
 * catalog sorts its default picks first).
 * An untested model is never the default while a tested one for the same use runs (same
 * rule as `pickMacDefault` in shared/mac-recommend.ts). Otherwise the best fit among models
 * listed for that use, or null (never a model for another use). Templates and Quick Deploy
 * both use this, so the same Mac and use case always propose the same model.
 */
export function macDefaultFor(views: readonly MacModelView[], gb: number | null | undefined, useCase: MacModelCategory | null): MacModelView | null {
  if (useCase) {
    const runs = views.filter((v) => isCustomerMacLifecycle(v.lifecycle) && v.primaryCategory === useCase && runsOnMac(v, gb));
    const featured = runs.filter((v) => v.lifecycle === "recommended");
    const pool = featured.length ? featured : runs;
    const first = pool.find((v) => v.tested) ?? pool[0];
    if (first) return first;
  }
  return macPicksFor(views, gb, useCase)[0] ?? null;
}

/** Display name for a Mac model id, or null when the catalog does not know it. */
export function macDisplayName(entries: readonly Pick<MacCatalogEntry, "id" | "displayName">[], id: string): string | null {
  return entries.find((e) => e.id === id)?.displayName ?? null;
}

// ---------------------------------------------------------------- connected Macs

/** Memory pressure in the customer's words. */
export type MacPressure = "normal" | "warn" | "critical";
export const MAC_PRESSURE_LABEL: Record<MacPressure, string> = { normal: "Normal", warn: "Elevated", critical: "High" };

/**
 * A connected Mac as the console shows it. Every detail beyond the name and memory is optional:
 * older binaries do not report chip, GPU budget, pressure or downloaded models.
 */
export type ConnectedMacView = {
  id: string;
  name: string;
  online: boolean;
  /** Model loaded now, null when none. */
  modelId: string | null;
  ramTotalGb: number | null;
  /** "Apple M2 Max". null when the binary did not report it. */
  chip: string | null;
  /** Memory the GPU may use, GB. null when not reported. */
  gpuBudgetGb: number | null;
  pressure: MacPressure | null;
  /** Catalog ids already downloaded on the Mac. null when not reported (older binary). */
  downloadedModelIds: string[] | null;
  owner: string | null;
};
