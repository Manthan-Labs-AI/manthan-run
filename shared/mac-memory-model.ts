/**
 * Mac memory and speed model for llama.cpp GGUF (pure functions, no I/O).
 *
 * Source: docs/mac-catalog/research-apple-silicon-memory-2026-11-26.md
 * sections 2 (budgets), 3 (KV), 4 (speed), 5 (exclusion rules), 7.3 (draft) and
 * 9 (36-64 GB). Every output is an ESTIMATE. Constants are policy or published
 * numbers, not measurements on the user's Mac.
 *
 * Ownership: Lane A (catalog). The recommendation engine (`shared/mac-recommend.ts`,
 * Lane B) consumes the per-model arch facts from `macArchFacts()`; the catalog uses
 * `estimateMacFit()` here to compute its static per-tier plans.
 */
import type { MacCatalogEntry, MacMemoryTierGb } from "./mac-catalog-types";

export type ChipFamily = "M1" | "M2" | "M3" | "M4" | "M5";
export type ChipTier = "base" | "pro" | "max";
export type MacFit = "recommended" | "minimum" | "not_suitable";
export type MacFitUseCase = "coding" | "chat" | "long";

/** Architecture facts the memory model needs per model (not per build). */
export type MacArchFacts = {
  /** KV bytes per token per sequence at q8_0, full-attention layers only. */
  kvBytesPerToken: number;
  /** SWA window + recurrent state, decimal GB, independent of context. */
  fixedStateGb?: number;
  /** Active parameters, billions. */
  activeParamsB: number;
  /** Total parameters, billions. Set and larger than active means MoE. */
  totalParamsB?: number;
  /**
   * Gated-DeltaNet / linear-attention hybrid whose Metal path is not proven by us.
   * Rule 10 caps the verdict at minimum. The catalog clears it when the llama.cpp
   * arch has a recorded Manthan Mac run on any checkpoint
   * (`macArchProvenOnLlamaCpp` in shared/mac-catalog.ts).
   */
  hybridLinear?: boolean;
  /**
   * Optional multiplier on the bandwidth decode estimate (<= 1) for architectures whose
   * llama.cpp Metal decode is known not to be bandwidth-bound (gated-DeltaNet kernels,
   * very wide expert routing). An ESTIMATE until a Mac run is recorded.
   */
  decodeDerate?: number;
  /**
   * llama.cpp KV cache type the local serve memory plan prefers on Metal when it keeps the same
   * context as the q8_0 plan (shared/local-serve-memory.ts `planLocalServeMemory`). Unset: q8_0.
   * Set for Gemma 4 in the public catalog only: q8_0 KV costs Gemma 4 23-32% decode in the
   * Metal flash-attention kernel (RC12 decode-gap cells, 8 Dec 2026).
   */
  metalKvType?: "f16";
  /**
   * `fixedStateGb` is sliding-window KV (it follows the KV cache type, so f16 doubles it), not
   * recurrent state. Read only when the plan's KV type is not q8_0.
   */
  fixedStateIsKv?: boolean;
  /**
   * Per-model compute buffer, replacing the generic compute estimate when set: this base (GiB)
   * plus `computeBytesPerSlotCtxToken` bytes per token of ONE slot's context (llama.cpp
   * `n_ctx_seq`, at the default n_ubatch 512). For graphs whose Metal compute buffer grows with the
   * per-slot context (Inkling 2: dense relative-position bias).
   */
  computeBaseGib?: number;
  computeBytesPerSlotCtxToken?: number;
};

export type MacFitInput = {
  chip: { family: ChipFamily; tier: ChipTier; gpuCores?: number };
  ramGb: number;
  wiredCapGb?: number;
  availableGb?: number;
  pressure?: "normal" | "warn" | "critical";
  useCase?: MacFitUseCase;
  model: MacArchFacts & {
    /** GGUF file size, decimal GB. */
    weightsGb: number;
    nativeCtx: number;
  };
};

export type MacFitResult = {
  fit: MacFit;
  practicalCtx: number;
  estTokPerSec: number;
  estPrefillTokPerSec: number;
  reasons: string[];
};

export const GIB = 1024 ** 3;
const GB_PER_GIB = GIB / 1e9;
export const CTX_LADDER = [4096, 8192, 16384, 32768, 65536, 131072, 262144] as const;
export const FIT_MARGIN_GB = 1.0;
export const COMPUTE_GB = 0.5;
export const DEV_DERATE = 0.78;
export const MOE_FACTOR = 0.8;
export const PP_DECAY = 0.81;
/** Expected error of the decode formula (doc 4.1: about +-25%). */
export const SPEED_ERROR = 0.25;
/** q8_0 KV bytes per element (34 B per 32). */
export const Q8_0_BYTES_PER_ELEM = 1.0625;

type ChipRow = { bw: number; eff: number; pp512: number };
/** Keyed by family:tier[:gpuCores]. llama.cpp discussion 4167 and Apple newsroom (doc 7.3). */
export const MAC_CHIPS: Readonly<Record<string, ChipRow>> = {
  "M1:base": { bw: 68, eff: 0.79, pp512: 118 },
  "M1:pro": { bw: 200, eff: 0.68, pp512: 233 },
  "M1:pro:16": { bw: 200, eff: 0.7, pp512: 266 },
  "M1:max": { bw: 400, eff: 0.45, pp512: 400 },
  "M1:max:32": { bw: 400, eff: 0.45, pp512: 530 },
  "M2:base": { bw: 100, eff: 0.84, pp512: 146 },
  "M2:base:10": { bw: 100, eff: 0.84, pp512: 180 },
  "M2:pro": { bw: 200, eff: 0.74, pp512: 294 },
  "M2:max": { bw: 400, eff: 0.63, pp512: 538 },
  "M3:base": { bw: 100, eff: 0.82, pp512: 187 },
  "M3:pro": { bw: 150, eff: 0.78, pp512: 269 },
  "M3:pro:18": { bw: 150, eff: 0.78, pp512: 342 },
  "M3:max": { bw: 300, eff: 0.72, pp512: 568 },
  "M3:max:40": { bw: 400, eff: 0.63, pp512: 760 },
  "M4:base": { bw: 120, eff: 0.77, pp512: 221 },
  "M4:pro": { bw: 273, eff: 0.71, pp512: 364 },
  "M4:pro:20": { bw: 273, eff: 0.71, pp512: 440 },
  "M4:max": { bw: 410, eff: 0.65, pp512: 714 },
  "M4:max:40": { bw: 546, eff: 0.58, pp512: 886 },
  "M5:base": { bw: 153, eff: 0.8, pp512: 723 },
  "M5:pro": { bw: 307, eff: 0.84, pp512: 1340 },
  "M5:max": { bw: 460, eff: 0.75, pp512: 1600 },
  "M5:max:40": { bw: 614, eff: 0.75, pp512: 3220 },
};

type Chip = MacFitInput["chip"];

function chipRow(c: Chip): ChipRow {
  const key = `${c.family}:${c.tier}`;
  return (c.gpuCores != null && MAC_CHIPS[`${key}:${c.gpuCores}`]) || MAC_CHIPS[key]!;
}

/** Estimated Metal working-set fraction of RAM (doc 7.2). Prefer a measured value. */
export function wiredFraction(ramGb: number): number {
  if (ramGb <= 8) return 0.67;
  if (ramGb <= 18) return 0.74;
  return 0.75;
}

export function reserveMinGb(ramGb: number): number {
  return ramGb <= 8 ? 4.5 : 7.0;
}

/** Default reserve: max(10, 0.4 x RAM); 5.5 GB on 8 GB Macs. */
export function reserveRecGb(ramGb: number): number {
  return ramGb <= 8 ? 5.5 : Math.max(10, 0.4 * ramGb);
}

/** Model budgets (weights + KV + compute), GiB, per doc 2.1. */
export function macBudgets(ramGb: number, wiredCapGb?: number): {
  wiredCap: number;
  minBudget: number;
  recBudget: number;
} {
  const wiredCap = wiredCapGb ?? ramGb * wiredFraction(ramGb);
  const capRoom = wiredCap - FIT_MARGIN_GB;
  return {
    wiredCap,
    minBudget: Math.min(capRoom, ramGb - reserveMinGb(ramGb)),
    recBudget: Math.min(capRoom, ramGb - reserveRecGb(ramGb)),
  };
}

/** KV bytes per token for `layers` full-attention layers at q8_0. */
export function kvBytesPerTokenQ8(layers: number, kvHeads: number, headDim: number): number {
  return Math.round(layers * 2 * kvHeads * headDim * Q8_0_BYTES_PER_ELEM);
}

/**
 * Practical context ceiling per memory tier (tokens). The configured / recommended
 * context is min(what fits memory with the reserve, this ceiling, native context).
 * A model that supports 256K does not get 256K on a 32 GB Mac: the KV cache, prefill
 * time and memory pressure make that unrealistic for daily use. A typed context still
 * wins at launch (`honorRequestedContext`); this only sets the default.
 */
export const MAC_PRACTICAL_CTX_BY_TIER: Readonly<Record<MacMemoryTierGb, number>> = {
  8: 8192,
  16: 32768,
  18: 32768,
  24: 65536,
  32: 65536,
  36: 65536,
  48: 131072,
  64: 131072,
};
/** Below the smallest tier (under 8 GB). */
export const MAC_PRACTICAL_CTX_FLOOR = 4096;
/** Long-document use gets one ladder step more, never past this. */
export const MAC_PRACTICAL_CTX_LONG_MAX = 131072;

/** Practical context ceiling for a Mac with `ramGb` (largest tier at or below it). */
export function macPracticalCtxCap(ramGb: number, useCase?: MacFitUseCase | "reasoning" | "lightweight" | "structured" | null): number {
  const gb = Math.round(ramGb);
  let cap = MAC_PRACTICAL_CTX_FLOOR;
  for (const [tier, c] of Object.entries(MAC_PRACTICAL_CTX_BY_TIER)) if (Number(tier) <= gb) cap = c;
  return useCase === "long" ? Math.max(cap, Math.min(cap * 2, MAC_PRACTICAL_CTX_LONG_MAX)) : cap;
}

function floorLadder(tokens: number, nativeCtx: number): number {
  let best = 0;
  for (const c of CTX_LADDER) if (c <= tokens && c <= nativeCtx) best = c;
  return best;
}

/** Decode estimate (tok/s) at a context fill, doc 4.1. */
export function estimateDecodeTokS(
  chip: Chip,
  model: MacArchFacts & { weightsGb: number },
  fill = 4096,
): number {
  const row = chipRow(chip);
  const isMoe = model.totalParamsB != null && model.activeParamsB < model.totalParamsB;
  const activeGb = isMoe
    ? (model.activeParamsB * ((model.weightsGb * 8) / model.totalParamsB!)) / 8
    : model.weightsGb;
  const v =
    (row.bw * row.eff * DEV_DERATE * (isMoe ? MOE_FACTOR : 1)) /
    (activeGb + (model.kvBytesPerToken * fill) / 1e9);
  return Math.round(v * (model.decodeDerate ?? 1) * 10) / 10;
}

/** Doc 7.3 draft, unchanged in behavior. Estimates only. */
export function estimateMacFit(input: MacFitInput): MacFitResult {
  const { ramGb, model } = input;
  const useCase = input.useCase ?? "coding";
  const reasons: string[] = [];
  const row = chipRow(input.chip);
  const { wiredCap, minBudget, recBudget } = macBudgets(ramGb, input.wiredCapGb);
  const capRoom = wiredCap - FIT_MARGIN_GB;

  const weightsGib = model.weightsGb / GB_PER_GIB;
  const fixedGib = (model.fixedStateGb ?? 0) / GB_PER_GIB;
  // Fits memory with the reserve, then the tier's practical ceiling (never the model max by default).
  const ctxCeiling = Math.min(model.nativeCtx, macPracticalCtxCap(ramGb, useCase));
  const ctxFor = (budget: number) =>
    floorLadder(
      (Math.max(0, budget - weightsGib - COMPUTE_GB - fixedGib) * GIB) /
        Math.max(1, model.kvBytesPerToken),
      ctxCeiling,
    );
  const recCtx = ctxFor(recBudget);
  const minCtx = ctxFor(minBudget);

  const estTokPerSec = estimateDecodeTokS(input.chip, model, 4096);
  const estPrefillTokPerSec = Math.round(
    (row.pp512 * 6.74 * PP_DECAY) / Math.max(0.1, model.activeParamsB),
  );

  const [recGate, minGate] =
    useCase === "coding" ? [32768, 16384] : useCase === "long" ? [131072, 65536] : [8192, 4096];
  const speedRec = useCase === "coding" ? 15 : 10;

  let fit: MacFit;
  let practicalCtx: number;
  if (weightsGib + COMPUTE_GB + fixedGib > capRoom) {
    reasons.push(
      `weights need ${(weightsGib + COMPUTE_GB + fixedGib).toFixed(1)}GB; Metal limit ${wiredCap.toFixed(1)}GB leaves ${capRoom.toFixed(1)}GB after the fit margin`,
    );
    return { fit: "not_suitable", practicalCtx: 0, estTokPerSec, estPrefillTokPerSec, reasons };
  }
  if (recCtx >= recGate) {
    fit = "recommended";
    practicalCtx = recCtx;
  } else if (minCtx >= minGate) {
    fit = "minimum";
    practicalCtx = minCtx;
    reasons.push(`with apps open only ${recCtx} ctx fits; ${minCtx} with a light workload`);
  } else {
    fit = "not_suitable";
    practicalCtx = minCtx;
    reasons.push(`needs ${minGate} ctx, only ${minCtx} fits`);
  }

  if (estTokPerSec < 8) {
    fit = "not_suitable";
    reasons.push(`about ${estTokPerSec} tok/s is too slow`);
  } else if (estTokPerSec < speedRec && fit === "recommended") {
    fit = "minimum";
    reasons.push(`about ${estTokPerSec} tok/s`);
  }
  if (useCase === "coding" && fit !== "not_suitable") {
    const coldSec = 20000 / estPrefillTokPerSec;
    if (coldSec > 600) {
      fit = "not_suitable";
      reasons.push(`a 20k-token prompt takes about ${Math.round(coldSec)}s`);
    } else if (coldSec > 300 && fit === "recommended") {
      fit = "minimum";
      reasons.push(`a 20k-token prompt takes about ${Math.round(coldSec)}s`);
    }
  }

  if (model.hybridLinear && fit === "recommended") {
    fit = "minimum";
    reasons.push("linear-attention hybrid: speed estimate unverified on Metal, re-measure");
  }

  // Live state may only lower the verdict.
  const needNowGib =
    weightsGib + COMPUTE_GB + fixedGib + (practicalCtx * model.kvBytesPerToken) / GIB;
  if (input.pressure === "critical") {
    fit = "not_suitable";
    reasons.push("memory pressure is critical now; close apps first");
  } else if (
    fit !== "not_suitable" &&
    (input.pressure === "warn" || (input.availableGb != null && input.availableGb < needNowGib))
  ) {
    fit = fit === "recommended" ? "minimum" : "not_suitable";
    reasons.push(
      input.availableGb != null && input.availableGb < needNowGib
        ? `would push ${(needNowGib - input.availableGb).toFixed(1)}GB into compression or swap now`
        : "memory pressure is elevated now",
    );
  }

  return { fit, practicalCtx, estTokPerSec, estPrefillTokPerSec, reasons };
}

// ------------------------------------------------------------ catalog tiers

/**
 * Chips that ship at each tier (doc 1.3, 9.2). Used for the estimated decode range.
 * Not exhaustive.
 */
export const MAC_TIER_CHIPS: Readonly<Record<MacMemoryTierGb, readonly Chip[]>> = {
  8: [{ family: "M1", tier: "base" }, { family: "M2", tier: "base" }, { family: "M3", tier: "base" }],
  16: [
    { family: "M1", tier: "base" },
    { family: "M2", tier: "base" },
    { family: "M3", tier: "base" },
    { family: "M4", tier: "base" },
    { family: "M5", tier: "base" },
    { family: "M1", tier: "pro" },
  ],
  18: [{ family: "M3", tier: "pro", gpuCores: 18 }],
  24: [
    { family: "M2", tier: "base" },
    { family: "M3", tier: "base" },
    { family: "M4", tier: "base" },
    { family: "M5", tier: "base" },
    { family: "M4", tier: "pro" },
  ],
  32: [
    { family: "M4", tier: "base" },
    { family: "M5", tier: "base" },
    { family: "M1", tier: "pro" },
    { family: "M2", tier: "pro" },
    { family: "M1", tier: "max" },
    { family: "M2", tier: "max" },
  ],
  36: [{ family: "M3", tier: "pro", gpuCores: 18 }, { family: "M3", tier: "max" }, { family: "M4", tier: "max" }],
  48: [{ family: "M4", tier: "pro", gpuCores: 20 }, { family: "M3", tier: "max", gpuCores: 40 }, { family: "M4", tier: "max", gpuCores: 40 }],
  64: [
    { family: "M1", tier: "max" },
    { family: "M2", tier: "max" },
    { family: "M3", tier: "max", gpuCores: 40 },
    { family: "M4", tier: "pro", gpuCores: 20 },
    { family: "M4", tier: "max", gpuCores: 40 },
    { family: "M5", tier: "pro" },
    { family: "M5", tier: "max", gpuCores: 40 },
  ],
};

/**
 * Reference chip that decides the static tier verdict: a slow, common chip at
 * that tier, so the catalog does not promise more than a typical buyer gets.
 * The per-Mac verdict (chip-aware) is Lane B's engine.
 */
export const MAC_TIER_REFERENCE_CHIP: Readonly<Record<MacMemoryTierGb, Chip>> = {
  8: { family: "M1", tier: "base" },
  16: { family: "M2", tier: "base" },
  18: { family: "M3", tier: "pro", gpuCores: 18 },
  24: { family: "M2", tier: "base" },
  32: { family: "M4", tier: "base" },
  36: { family: "M3", tier: "pro", gpuCores: 18 },
  48: { family: "M4", tier: "pro", gpuCores: 20 },
  64: { family: "M1", tier: "max" },
};

/** Arch facts for a catalog entry (Lane B's `MacArchLookup`). */
export function macArchFacts(entry: Pick<MacCatalogEntry, "memory">): MacArchFacts | null {
  return entry.memory ?? null;
}
