/**
 * Mac recommendation engine (pure, no I/O). One verdict per catalog model for
 * the Mac in front of us: recommended / minimum / not_suitable, the build
 * (quant) to download, the context it supports, and an estimated speed range.
 *
 * Method and constants: Manthan's Apple silicon memory study (26 Nov 2026): budgets, speed,
 * exclusion rules, draft models and the 36-64 GB tier. Every number here is either configured (catalog),
 * estimated (this formula) or measured (a real llama.cpp timing the agent
 * recorded on this Mac). The output keeps the three apart.
 *
 * Rules (section 5):
 *   1. Over the GPU budget minus 1 GiB fit margin: not suitable.
 *   2. Over RAM minus the minimum reserve: covered by the minimum budget.
 *   4. Estimated decode < 8 tok/s: not suitable; below the use-case speed bar caps at minimum.
 *   5. Coding: cold 20k-token prompt > 600 s not suitable, > 300 s caps at minimum.
 *   6. Context gates per use case.
 *   7. Live pressure / low available memory can only lower a verdict.
 *   8. 8 GB tier: no coding, chat at most ~3B.
 *   9. Quant floor: no build below 3-bit for 30B+ or below 4-bit for smaller models.
 *  10. Linear-attention hybrids cap at minimum until measured.
 *  11. Context is practical, not the model max: min(fits with the reserve, the tier
 *      ceiling in `MAC_PRACTICAL_CTX_BY_TIER`, native). See `practicalCtxFor`.
 *  12. Default pick per use: a model with a recorded llama.cpp Mac run beats an untested
 *      one, then catalog order (`pickMacDefault`). So Qwen3 Coder 30B-A3B is the coding
 *      default until Qwen3.6 35B-A3B records a Mac run.
 * Reserve policy (default): recommended reserve max(10, 0.4 x RAM).
 */
import type {
  MacCatalogEntry,
  MacGgufBuild,
  MacModelCategory,
  MacTierPlan,
} from "./mac-catalog-types";
import { MAC_MEMORY_TIERS_GB } from "./mac-catalog-types";
import {
  COMPUTE_GB,
  CTX_LADDER,
  DEV_DERATE,
  FIT_MARGIN_GB,
  MAC_CHIPS,
  MOE_FACTOR,
  PP_DECAY,
  macArchFacts,
  macPracticalCtxCap,
  reserveMinGb,
  reserveRecGb,
  wiredFraction,
  type MacArchFacts,
} from "./mac-memory-model";
import type {
  MacChipFamily,
  MacChipTier,
  MacMeasuredDecode,
  MacPressureLevel,
} from "./mac-hardware";

export type MacVerdict = MacTierPlan["verdict"];
export type MacUseCase = "chat" | "coding" | "reasoning" | "long" | "lightweight" | "structured";

/** Detected facts about this Mac. Everything except RAM is optional. */
export type MacFacts = {
  ramGb: number;
  chipFamily?: MacChipFamily | null;
  chipTier?: MacChipTier | null;
  gpuCores?: number | null;
  /** Measured Metal budget (MiB). Falls back to the RAM fraction estimate. */
  gpuBudgetMib?: number | null;
  /** Live, optional. */
  availableGb?: number | null;
  pressure?: MacPressureLevel | null;
  swapUsedMib?: number | null;
  /** Builds already in the model cache. */
  downloaded?: ReadonlyArray<{ modelId: string; quant: string }>;
  /** Real decode speeds recorded on this Mac. */
  measuredDecode?: readonly MacMeasuredDecode[];
};

/** Architecture facts per model (`MacCatalogEntry.memory`, Lane A memory model). */
export type { MacArchFacts };

export type MacArchLookup = (entry: MacCatalogEntry) => MacArchFacts | null;

export type MacRecommendation = {
  id: string;
  displayName: string;
  primaryCategory: MacModelCategory;
  lifecycle: MacCatalogEntry["lifecycle"];
  /** A Manthan llama.cpp run is recorded on a Mac (catalog validation measured_on_mac). */
  tested: boolean;
  /** Final verdict for this Mac now (static, then lowered by live state). */
  verdict: MacVerdict;
  /** Verdict from hardware alone (no live pressure). */
  staticVerdict: MacVerdict;
  /** Build to use, null when nothing in the catalog passes the floor. */
  build: MacGgufBuild | null;
  quant: string | null;
  /** Context the chosen build supports with the reserve that decided the verdict. */
  ctx: number;
  /** One line for customers; the first reason that decided the verdict. */
  reason: string;
  reasons: string[];
  downloaded: boolean;
  /** Values copied from the catalog (tier plan at or below this RAM). */
  configured: {
    tierGb: number | null;
    verdict: MacVerdict | null;
    quant: string | null;
    ctx: number | null;
    estDecodeTokS: [number, number] | null;
    nativeContext: number;
  };
  /** Values from the formula; null when an input is missing. */
  estimated: {
    decodeTokS: [number, number] | null;
    prefillTokS: number | null;
    /** Weights + KV(ctx) + compute, GiB. */
    needGib: number | null;
    gpuBudgetGib: number;
    gpuBudgetMeasured: boolean;
    recBudgetGib: number;
    minBudgetGib: number;
    basis: "formula" | "catalog";
  };
  /** Only real recorded data; null otherwise. */
  measured: {
    /** The agent records llama.cpp timings only (`predicted_per_second`); null when nothing is recorded. */
    runtime: "llamacpp" | null;
    decodeTokS: number | null;
    samples: number | null;
    at: number | null;
    quant: string | null;
  };
};

// ---------------------------------------------------------------- constants

// Constants and chip table are owned by the memory model (Lane A); reused here.
export {
  COMPUTE_GB,
  CTX_LADDER,
  DEV_DERATE,
  FIT_MARGIN_GB,
  MOE_FACTOR,
  PP_DECAY,
  reserveMinGb,
  reserveRecGb,
  wiredFraction,
};

const GIB = 1024 ** 3;
const GB_PER_GIB = GIB / 1e9;
/** Expected error of the decode formula (section 4.1: about +-25%). */
export const SPEED_ERROR = 0.25;

type ChipRow = { bw: number; eff: number; pp512: number };

/**
 * Chip row by family:tier[:gpuCores]. Ultra has no row in the table: it uses
 * the same family's Max row (conservative; an Ultra has twice the bandwidth).
 */
export function chipRow(
  family: MacChipFamily | null | undefined,
  tier: MacChipTier | null | undefined,
  gpuCores?: number | null,
): ChipRow | null {
  if (!family) return null;
  const t = tier === "ultra" ? "max" : tier || "base";
  const key = `${family}:${t}`;
  return (tier !== "ultra" && gpuCores != null && MAC_CHIPS[`${key}:${gpuCores}`]) || MAC_CHIPS[key] || null;
}

export type UseCaseGates = {
  recCtx: number;
  minCtx: number;
  /** Below this decode tok/s, recommended caps at minimum. */
  recSpeed: number;
  /** Cold 20k-token prefill gates apply. */
  prefillGate: boolean;
};

export function useCaseGates(u: MacUseCase): UseCaseGates {
  switch (u) {
    case "coding":
      return { recCtx: 32768, minCtx: 16384, recSpeed: 15, prefillGate: true };
    case "reasoning":
      return { recCtx: 16384, minCtx: 8192, recSpeed: 15, prefillGate: false };
    case "long":
      return { recCtx: 131072, minCtx: 65536, recSpeed: 10, prefillGate: false };
    default:
      return { recCtx: 8192, minCtx: 4096, recSpeed: 10, prefillGate: false };
  }
}

/** Catalog category -> engine use case. */
export function useCaseForCategory(c: MacModelCategory): MacUseCase {
  switch (c) {
    case "coding":
    case "tool_calling":
      return "coding";
    case "reasoning":
      return "reasoning";
    case "long_context":
      return "long";
    case "lightweight":
      return "lightweight";
    case "structured_output":
      return "structured";
    default:
      return "chat";
  }
}

/** Bits per weight from a published quant label. null when unknown. */
export function quantBits(quant: string): number | null {
  const q = quant.toUpperCase();
  if (/BF16|F16|FP16/.test(q)) return 16;
  if (/F32/.test(q)) return 32;
  if (/MXFP4|NVFP4/.test(q)) return 4;
  const m = q.match(/(?:^|[^A-Z0-9])(?:UD-)?(?:I?Q|TQ|PTQ)(\d)/) || q.match(/(?:I?Q|TQ|PTQ)(\d)/);
  if (m) return Number(m[1]);
  return null;
}

/** Quant floor (rule 9): 3-bit for 30B+ total params, 4-bit otherwise. */
export function quantFloorBits(totalParamsB: number | null | undefined): number {
  return (totalParamsB ?? 0) >= 30 ? 3 : 4;
}

const RANK: Record<MacVerdict, number> = { not_suitable: 0, minimum: 1, recommended: 2 };
export function verdictRank(v: MacVerdict): number {
  return RANK[v];
}
function lower(a: MacVerdict, b: MacVerdict): MacVerdict {
  return RANK[a] <= RANK[b] ? a : b;
}

function floorLadder(tokens: number, nativeCtx: number): number {
  let best = 0;
  for (const c of CTX_LADDER) if (c <= tokens && c <= nativeCtx) best = c;
  return best;
}

/** Largest catalog tier at or below this RAM (a 16 GB Mac reports ~15.9). */
export function tierAtOrBelow(ramGb: number): number | null {
  const gb = Math.round(ramGb);
  let best: number | null = null;
  for (const t of MAC_MEMORY_TIERS_GB) if (t <= gb) best = t;
  return best;
}

function round1(n: number): number {
  return Math.round(n * 10) / 10;
}

// ---------------------------------------------------------------- per build

type BuildEval = {
  build: MacGgufBuild;
  verdict: MacVerdict;
  ctx: number;
  reasons: string[];
  decode: number | null;
  prefill: number | null;
  needGib: number;
};

function evalBuild(opts: {
  build: MacGgufBuild;
  arch: MacArchFacts;
  nativeCtx: number;
  facts: MacFacts;
  useCase: MacUseCase;
  capRoom: number;
  minBudget: number;
  recBudget: number;
  gpuBudget: number;
}): BuildEval {
  const { build, arch, facts, useCase } = opts;
  const gates = useCaseGates(useCase);
  const reasons: string[] = [];
  const weightsGb = build.sizeBytes / 1e9;
  const weightsGib = weightsGb / GB_PER_GIB;
  const fixedGib = (arch.fixedStateGb ?? 0) / GB_PER_GIB;
  const kv = Math.max(1, arch.kvBytesPerToken);
  // Rule 11: fits memory with the reserve, capped at the practical ceiling for this memory.
  const ctxCeiling = Math.min(opts.nativeCtx, practicalCtxFor(facts.ramGb, useCase));
  const ctxFor = (budget: number) =>
    floorLadder((Math.max(0, budget - weightsGib - COMPUTE_GB - fixedGib) * GIB) / kv, ctxCeiling);
  const recCtx = ctxFor(opts.recBudget);
  const minCtx = ctxFor(opts.minBudget);

  const row = chipRow(facts.chipFamily, facts.chipTier, facts.gpuCores);
  const isMoe = arch.totalParamsB != null && arch.activeParamsB < arch.totalParamsB;
  const activeGb = isMoe ? (arch.activeParamsB / arch.totalParamsB!) * weightsGb : weightsGb;
  const decode = row
    ? round1(
        ((row.bw * row.eff * DEV_DERATE * (isMoe ? MOE_FACTOR : 1)) / (activeGb + (kv * 4096) / 1e9)) *
          // Per-model derate from the catalog (memory model), e.g. hybrid wide MoE.
          (arch.decodeDerate ?? 1),
      )
    : null;
  const prefill = row ? Math.round((row.pp512 * 6.74 * PP_DECAY) / Math.max(0.1, arch.activeParamsB)) : null;

  const baseNeed = weightsGib + COMPUTE_GB + fixedGib;
  if (baseNeed > opts.capRoom) {
    reasons.push(
      `needs ${baseNeed.toFixed(1)} GB of GPU memory; this Mac allows ${opts.gpuBudget.toFixed(1)} GB`,
    );
    return { build, verdict: "not_suitable", ctx: 0, reasons, decode, prefill, needGib: baseNeed };
  }

  let verdict: MacVerdict;
  let ctx: number;
  if (recCtx >= gates.recCtx) {
    verdict = "recommended";
    ctx = recCtx;
  } else if (minCtx >= gates.minCtx) {
    verdict = "minimum";
    ctx = minCtx;
    reasons.push(
      recCtx > 0
        ? `with your usual apps open only ${shortCtx(recCtx)} context fits; close heavy apps for ${shortCtx(minCtx)}`
        : `close heavy apps first; ${shortCtx(minCtx)} context fits with a light workload`,
    );
  } else {
    verdict = "not_suitable";
    ctx = minCtx;
    reasons.push(
      minCtx > 0
        ? `needs ${shortCtx(gates.minCtx)} context, only ${shortCtx(minCtx)} fits`
        : "not enough memory for the model and a working context",
    );
  }

  if (decode != null) {
    if (decode < 8) {
      verdict = "not_suitable";
      // The deciding rule leads the one-line reason.
      reasons.unshift(`about ${decode} tok/s (est.) is too slow`);
    } else if (decode < gates.recSpeed && verdict === "recommended") {
      verdict = "minimum";
      reasons.push(`about ${decode} tok/s (est.)`);
    }
  }
  if (gates.prefillGate && prefill != null && verdict !== "not_suitable") {
    const coldSec = 20000 / Math.max(1, prefill);
    if (coldSec > 600) {
      verdict = "not_suitable";
      reasons.unshift(`a 20k-token prompt takes about ${Math.round(coldSec / 60)} min (est.)`);
    } else if (coldSec > 300 && verdict === "recommended") {
      verdict = "minimum";
      reasons.push(`a 20k-token prompt takes about ${Math.round(coldSec / 60)} min (est.)`);
    }
  }
  if (arch.hybridLinear && verdict === "recommended") {
    verdict = "minimum";
    reasons.push("speed not yet measured on a Mac");
  }
  const needGib = baseNeed + (ctx * kv) / GIB;
  return { build, verdict, ctx, reasons, decode, prefill, needGib };
}

/**
 * Rule 11: the practical context ceiling for this Mac and use (shared/mac-memory-model.ts
 * `MAC_PRACTICAL_CTX_BY_TIER`): 32K on 16-18 GB, 64K on 24-36 GB, 128K on 48-64 GB; long
 * documents one step more (at most 128K). The recommended context is never the model max
 * just because the architecture supports it.
 */
export function practicalCtxFor(ramGb: number, useCase: MacUseCase): number {
  return macPracticalCtxCap(ramGb, useCase === "long" ? "long" : null);
}

export function shortCtx(n: number): string {
  if (n >= 1024 && n % 1024 === 0) return `${n / 1024}k`;
  return n.toLocaleString("en-US");
}

// ---------------------------------------------------------------- per model

function configuredFor(entry: MacCatalogEntry, ramGb: number): MacRecommendation["configured"] {
  const tier = tierAtOrBelow(ramGb);
  const plan = tier != null ? entry.tiers.find((t) => t.tierGb === tier) ?? null : null;
  return {
    tierGb: tier,
    verdict: plan?.verdict ?? (tier == null ? "not_suitable" : null),
    quant: plan?.quant ?? null,
    ctx: plan?.ctx ?? null,
    estDecodeTokS: plan?.estDecodeTokS ?? null,
    nativeContext: entry.nativeContext,
  };
}

function measuredFor(
  entry: MacCatalogEntry,
  facts: MacFacts,
  quant: string | null,
): MacRecommendation["measured"] {
  const rows = (facts.measuredDecode ?? []).filter((m) => m.modelId === entry.id);
  const exact = rows.filter((m) => quant != null && m.quant === quant);
  const pick = (exact.length ? exact : rows.filter((m) => m.quant == null)).sort((a, b) => b.at - a.at)[0];
  if (!pick) return { runtime: null, decodeTokS: null, samples: null, at: null, quant: null };
  return { runtime: "llamacpp", decodeTokS: pick.tokS, samples: pick.samples, at: pick.at, quant: pick.quant };
}

/** Recommend one catalog model for this Mac and use case. */
export function recommendMacModel(opts: {
  entry: MacCatalogEntry;
  facts: MacFacts;
  useCase?: MacUseCase;
  /** Omitted reads `entry.memory`; null forces the catalog tier plan. */
  arch?: MacArchFacts | null;
}): MacRecommendation {
  const { entry, facts } = opts;
  const useCase = opts.useCase ?? useCaseForCategory(entry.primaryCategory);
  const ramGb = facts.ramGb;
  const gpuBudgetMeasured = facts.gpuBudgetMib != null && facts.gpuBudgetMib > 0;
  const gpuBudget = gpuBudgetMeasured ? facts.gpuBudgetMib! / 1024 : ramGb * wiredFraction(ramGb);
  const capRoom = gpuBudget - FIT_MARGIN_GB;
  const minBudget = Math.min(capRoom, ramGb - reserveMinGb(ramGb));
  const recBudget = Math.min(capRoom, ramGb - reserveRecGb(ramGb));
  const configured = configuredFor(entry, ramGb);
  const downloadedQuants = new Set(
    (facts.downloaded ?? []).filter((d) => d.modelId === entry.id).map((d) => d.quant),
  );
  const arch = opts.arch === undefined ? macArchFacts(entry) : opts.arch;

  let staticVerdict: MacVerdict;
  let chosen: BuildEval | null = null;
  let reasons: string[] = [];
  let basis: "formula" | "catalog" = "formula";

  if (arch) {
    const floor = quantFloorBits(arch.totalParamsB ?? arch.activeParamsB);
    const eligible = entry.builds.filter((b) => {
      const bits = quantBits(b.quant);
      return bits == null || bits >= floor;
    });
    if (eligible.length === 0) {
      staticVerdict = "not_suitable";
      reasons.push("no build meets the quality floor");
    } else {
      const evals = eligible.map((b) =>
        evalBuild({
          build: b,
          // Rule 10 caps unmeasured linear-attention hybrids; a recorded Mac run
          // (entry validation measured_on_mac) lifts it, as the catalog tiers do.
          arch: { ...arch, hybridLinear: !!arch.hybridLinear && entry.validation !== "measured_on_mac" },
          nativeCtx: entry.nativeContext,
          facts,
          useCase,
          capRoom,
          minBudget,
          recBudget,
          gpuBudget,
        }),
      );
      // Best verdict first; then a build already on disk; then higher quality (bigger file).
      evals.sort(
        (a, b) =>
          RANK[b.verdict] - RANK[a.verdict] ||
          Number(downloadedQuants.has(b.build.quant)) - Number(downloadedQuants.has(a.build.quant)) ||
          b.build.sizeBytes - a.build.sizeBytes,
      );
      chosen = evals[0]!;
      // A not-suitable verdict names the smallest build's problem, the most forgiving one.
      if (chosen.verdict === "not_suitable") {
        const smallest = [...evals].sort((a, b) => a.build.sizeBytes - b.build.sizeBytes)[0]!;
        chosen = smallest;
      }
      staticVerdict = chosen.verdict;
      reasons = [...chosen.reasons];
    }
  } else {
    // No architecture facts: fall back to the catalog tier plan (configured estimate).
    basis = "catalog";
    staticVerdict = configured.verdict ?? "not_suitable";
    const b = configured.quant ? entry.builds.find((x) => x.quant === configured.quant) ?? null : null;
    if (b) {
      chosen = {
        build: b,
        verdict: staticVerdict,
        ctx: configured.ctx ?? 0,
        reasons: [],
        decode: null,
        prefill: null,
        needGib: b.sizeBytes / GIB,
      };
    }
    if (configured.tierGb == null) reasons.push("needs more memory than this Mac has");
    else if (!configured.verdict) reasons.push(`no plan for ${configured.tierGb} GB Macs`);
    else if (staticVerdict === "not_suitable") reasons.push("needs more memory than this Mac has");
  }

  // Rule 8: 8 GB Macs are chat-only, about 3B at most.
  if (ramGb <= 8.5) {
    const params = arch?.totalParamsB ?? arch?.activeParamsB ?? null;
    if (useCase === "coding" || useCase === "long") {
      staticVerdict = "not_suitable";
      reasons.unshift("8 GB Macs are for chat only");
    } else if (staticVerdict !== "not_suitable" && params != null && params > 4) {
      staticVerdict = "not_suitable";
      reasons.unshift("too large for an 8 GB Mac");
    }
  }

  // Live state may only lower the verdict (rule 7).
  let verdict = staticVerdict;
  if (facts.pressure === "critical") {
    const msg = "memory pressure is high right now; close apps first";
    if (verdict === "not_suitable") reasons.push(msg);
    else reasons.unshift(msg);
    verdict = "not_suitable";
  } else if (verdict !== "not_suitable" && chosen) {
    const short = facts.availableGb != null && facts.availableGb < chosen.needGib;
    if (facts.pressure === "warn" || short) {
      verdict = lower(verdict, verdict === "recommended" ? "minimum" : "not_suitable");
      reasons.unshift(
        short
          ? `would push about ${(chosen.needGib - facts.availableGb!).toFixed(1)} GB into compression or swap now`
          : "memory pressure is elevated right now",
      );
    }
  }
  verdict = lower(verdict, staticVerdict);

  const decode = chosen?.decode ?? null;
  const decodeRange: [number, number] | null =
    decode != null
      ? [round1(decode * (1 - SPEED_ERROR)), round1(decode * (1 + SPEED_ERROR))]
      : null;
  const quant = chosen?.build.quant ?? null;
  const reason =
    reasons[0] ??
    (verdict === "recommended"
      ? "runs well with your usual apps open"
      : verdict === "minimum"
        ? "runs with little else open"
        : "needs more memory than this Mac has");

  return {
    id: entry.id,
    displayName: entry.displayName,
    primaryCategory: entry.primaryCategory,
    lifecycle: entry.lifecycle,
    tested: entry.validation === "measured_on_mac",
    verdict,
    staticVerdict,
    build: chosen?.build ?? null,
    quant,
    ctx: chosen?.ctx ?? 0,
    reason,
    reasons,
    downloaded: quant != null && downloadedQuants.has(quant),
    configured,
    estimated: {
      decodeTokS: decodeRange,
      prefillTokS: chosen?.prefill ?? null,
      needGib: chosen ? round1(chosen.needGib) : null,
      gpuBudgetGib: round1(gpuBudget),
      gpuBudgetMeasured,
      recBudgetGib: round1(recBudget),
      minBudgetGib: round1(minBudget),
      basis,
    },
    measured: measuredFor(entry, facts, quant),
  };
}

/**
 * Recommend every given catalog entry. Order: verdict (recommended first),
 * then the catalog order within the same verdict (stable).
 */
export function recommendMacModels(opts: {
  entries: readonly MacCatalogEntry[];
  facts: MacFacts;
  useCase?: MacUseCase;
  arch?: MacArchLookup;
}): MacRecommendation[] {
  const rows = opts.entries.map((entry, i) => ({
    i,
    r: recommendMacModel({
      entry,
      facts: opts.facts,
      useCase: opts.useCase,
      arch: opts.arch ? opts.arch(entry) : macArchFacts(entry),
    }),
  }));
  rows.sort((a, b) => RANK[b.r.verdict] - RANK[a.r.verdict] || a.i - b.i);
  return rows.map((x) => x.r);
}

/**
 * Rule 12: the default model for a use case on this Mac. Among models that run here
 * (Recommended or Minimum) whose primary use is `useCase`: catalog-recommended models
 * first, then a model with a recorded llama.cpp Mac run, then catalog order (`order`,
 * default: the order of `rows`).
 * Falls back to the first runnable row for that use, else null. An untested model is
 * never the default while a tested one for the same use runs: Qwen3 Coder 30B-A3B stays
 * the coding default until Qwen3.6 35B-A3B is physically validated on a Mac.
 */
export function pickMacDefault<R extends Pick<MacRecommendation, "id" | "primaryCategory" | "verdict" | "tested"> & { lifecycle?: MacCatalogEntry["lifecycle"] }>(
  rows: readonly R[],
  useCase: MacModelCategory,
  order?: ReadonlyMap<string, number>,
): R | null {
  const idx = order ?? new Map(rows.map((r, i) => [r.id, i] as const));
  const runs = rows.filter((r) => r.verdict !== "not_suitable");
  const featured = (r: R) => Number(r.lifecycle == null || r.lifecycle === "recommended");
  const primary = runs
    .filter((r) => r.primaryCategory === useCase)
    .sort((a, b) => featured(b) - featured(a) || Number(b.tested) - Number(a.tested) || (idx.get(a.id) ?? 0) - (idx.get(b.id) ?? 0));
  return primary[0] ?? runs[0] ?? null;
}
