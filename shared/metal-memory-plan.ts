/**
 * Apple Silicon llama.cpp full-worker memory policy.
 *
 * Priority: requested context → full Metal weight offload → no swap/OOM →
 * lower KV precision → recommend a smaller context only when planning defaults
 * (never silently shrink an explicit override).
 */

import {
  RUNTIME_HEADROOM_GB,
  estimateKvGb,
  getModelNativeLimits,
} from "./model-limits";

export type KvCacheType = "q8_0" | "q4_0" | "f16";

export type KvCachePair = {
  k: KvCacheType;
  v: KvCacheType;
  /** Short label for logs (`q8_0`, `q4_0`, …). */
  label: string;
};

/**
 * Quality order: try highest fidelity first. f16 is offered only to recipes whose `kvCacheTypes` list it
 * (metalKvCandidatesForModel filters by the recipe); every other model keeps q8_0 as its first rung.
 */
export const METAL_KV_CANDIDATES: readonly KvCachePair[] = [
  { k: "f16", v: "f16", label: "f16" },
  { k: "q8_0", v: "q8_0", label: "q8_0" },
  { k: "q4_0", v: "q4_0", label: "q4_0" },
] as const;

const CTX_LADDER = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144] as const;

/** Element-size scale vs the recipe's Q8 `kvPer8kGb` baseline. */
export function kvTypeScale(cacheType: string): number {
  const t = cacheType.trim().toLowerCase();
  if (t === "q4_0" || t === "q4_1") return 0.5;
  if (t === "q5_0" || t === "q5_1") return 0.625;
  if (t === "q6_0") return 0.75;
  if (t === "f16" || t === "fp16") return 2;
  if (t === "bf16") return 2;
  if (t === "f32" || t === "fp32") return 4;
  // q8_0 and unknown → treat as Q8 baseline
  return 1;
}

/**
 * Metal working-set cap (research doc section 1.1 / rule 1). llama `--fit`
 * keeps a 1024 MiB margin per device; the compute buffer is about 0.5 GB.
 */
export const METAL_FIT_MARGIN_GB = 1.0;
export const METAL_COMPUTE_BUFFER_GB = 0.5;

/**
 * Real GPU budget (GiB) for a machine with `ramTotalGb`, or null when unknown.
 * Registered by the agent / CLI from a measured probe on this Mac only; shared
 * callers with hypothetical RAM shapes (API, tests) get null and keep the old
 * plan. The provider must return a value that is stable for the process so the
 * spawn ctx (and the prompt prefix cache) never moves within a session.
 */
export type MetalGpuBudgetProvider = (ramTotalGb: number) => number | null;
let gpuBudgetProvider: MetalGpuBudgetProvider | null = null;

export function setMetalGpuBudgetProvider(p: MetalGpuBudgetProvider | null): void {
  gpuBudgetProvider = p;
}

function resolveGpuBudgetGb(ramTotalGb: number, explicit: number | null | undefined): number | null {
  if (explicit != null) return explicit > 0 ? explicit : null;
  try {
    const v = gpuBudgetProvider?.(ramTotalGb) ?? null;
    return v != null && Number.isFinite(v) && v > 0 ? v : null;
  } catch {
    return null;
  }
}

export function osReserveGb(ramTotalGb: number): number {
  return Math.max(4, Math.min(8, ramTotalGb * 0.18));
}

/**
 * Architecture-aware KV GB for one slot at `ctx`.
 * Prefers `kvPer8kGb` (Q8 MLA/GQA rates from the recipe). Falls back to the
 * weight-based estimate (treated as fp16-class) when unset.
 */
export function kvGbForModel(opts: {
  modelId: string;
  ctx: number;
  cacheTypeK?: string;
  cacheTypeV?: string;
}): number {
  const limits = getModelNativeLimits(opts.modelId);
  const ctx = Math.max(512, Math.floor(opts.ctx));
  const scaleK = kvTypeScale(opts.cacheTypeK ?? "q8_0");
  const scaleV = kvTypeScale(opts.cacheTypeV ?? opts.cacheTypeK ?? "q8_0");
  // K and V are the same width for our spawn pairs; average if they differ.
  const scale = (scaleK + scaleV) / 2;
  if (limits.kvPer8kGb != null && Number.isFinite(limits.kvPer8kGb)) {
    return (ctx / 8_192) * limits.kvPer8kGb * scale;
  }
  const weight = Math.max(0.5, limits.weightGbApprox ?? 8);
  // Coarse weight-based rate (same as legacy recommendSpawnLimits). Only
  // recipes with kvPer8kGb participate in the Q4 step-down ladder.
  return estimateKvGb(weight, ctx) * scale;
}

/**
 * Per-recipe KV ladder ∩ global Metal candidates.
 * Recipes without `kvCacheTypes` stay on q8_0 only (no blind Q4).
 * Unknown / unsupported labels in the recipe list are skipped.
 */
export function metalKvCandidatesForModel(modelId: string): readonly KvCachePair[] {
  const limits = getModelNativeLimits(modelId);
  const allowed = new Set(
    (limits.kvCacheTypes?.length ? limits.kvCacheTypes : (["q8_0"] as const)).map(
      (t) => t.toLowerCase(),
    ),
  );
  const out = METAL_KV_CANDIDATES.filter((c) => allowed.has(c.k) && allowed.has(c.v));
  // Always keep at least q8_0 so planning cannot return an empty ladder.
  return out.length > 0 ? out : METAL_KV_CANDIDATES.filter((c) => c.k === "q8_0");
}

export function metalBudgetFits(opts: {
  modelId: string;
  ctx: number;
  ramTotalGb: number;
  cacheTypeK: string;
  cacheTypeV: string;
  /**
   * Metal working-set budget in GiB. Omitted: the registered provider (this
   * Mac's measured value) or no cap. 0 / null-like disables the cap.
   */
  gpuBudgetGb?: number | null;
  /**
   * Real weights size (GB) when a catalog build other than the preset's file
   * is loaded (e.g. Q8 on a 64 GB Mac). Omitted keeps the recipe estimate.
   */
  weightGbOverride?: number | null;
}): {
  fits: boolean;
  weightGb: number;
  kvGb: number;
  runtimeReserveGb: number;
  osReserveGb: number;
  totalGb: number;
  /** GPU budget used for the cap, or null when unknown. */
  gpuBudgetGb: number | null;
  /** Weights + KV + compute exceed the GPU budget minus the fit margin. */
  overGpuBudget: boolean;
} {
  const limits = getModelNativeLimits(opts.modelId);
  const weightGb =
    opts.weightGbOverride != null && opts.weightGbOverride > 0
      ? opts.weightGbOverride
      : Math.max(0.5, limits.weightGbApprox ?? 8);
  const kvGb = kvGbForModel(opts);
  const runtimeReserveGb = RUNTIME_HEADROOM_GB;
  const os = osReserveGb(opts.ramTotalGb);
  const totalGb = weightGb + kvGb + runtimeReserveGb + os;
  const gpuBudgetGb = resolveGpuBudgetGb(opts.ramTotalGb, opts.gpuBudgetGb);
  // Only a known budget caps the plan (fixes 24 GB over-allocation when the
  // Mac reported its real budget). Unknown keeps the RAM-only plan.
  const overGpuBudget =
    gpuBudgetGb != null &&
    weightGb + kvGb + METAL_COMPUTE_BUFFER_GB > gpuBudgetGb - METAL_FIT_MARGIN_GB + 1e-9;
  return {
    fits: totalGb <= opts.ramTotalGb + 1e-9 && !overGpuBudget,
    weightGb,
    kvGb,
    runtimeReserveGb,
    osReserveGb: os,
    totalGb,
    gpuBudgetGb,
    overGpuBudget,
  };
}

export type MetalMemoryPlan = {
  ctx: number;
  cacheTypeK: string;
  cacheTypeV: string;
  weightGb: number;
  kvGb: number;
  runtimeReserveGb: number;
  osReserveGb: number;
  ramTotalGb: number;
  /** Planner believes weights + KV + reserves fit in unified memory. */
  fullMetal: boolean;
  /** Pass `-ngl 99 --fit off` (or LLAMA_NGL) instead of default fit. */
  forceFullOffload: boolean;
  steppedDownFromQ8: boolean;
  warning: string | null;
  logLines: string[];
};

function parseEnvCache(
  raw: string | null | undefined,
): string | null {
  const t = (raw || "").trim();
  return t ? t : null;
}

/**
 * Plan KV type + whether to force full Metal offload for a fixed context.
 * Never changes `ctx`.
 */
export function planMetalMemory(opts: {
  modelId: string;
  ctx: number;
  ramTotalGb: number;
  envCacheTypeK?: string | null;
  envCacheTypeV?: string | null;
  /** When true, keep ctx even if no KV tier fits; warn instead of shrinking. */
  explicitContext?: boolean;
  /** See `metalBudgetFits`. */
  gpuBudgetGb?: number | null;
  /** See `metalBudgetFits`. */
  weightGbOverride?: number | null;
}): MetalMemoryPlan {
  const ctx = Math.max(512, Math.floor(opts.ctx));
  const envK = parseEnvCache(opts.envCacheTypeK);
  const envV = parseEnvCache(opts.envCacheTypeV);
  const envLocked = !!(envK || envV);

  const candidates: KvCachePair[] = envLocked
    ? [
        {
          k: (envK || envV || "q8_0") as KvCacheType,
          v: (envV || envK || "q8_0") as KvCacheType,
          label: envK || envV || "q8_0",
        },
      ]
    : [...metalKvCandidatesForModel(opts.modelId)];

  let chosen = candidates[candidates.length - 1]!;
  let budget = metalBudgetFits({
    modelId: opts.modelId,
    ctx,
    ramTotalGb: opts.ramTotalGb,
    cacheTypeK: chosen.k,
    cacheTypeV: chosen.v,
    gpuBudgetGb: opts.gpuBudgetGb,
      weightGbOverride: opts.weightGbOverride,
  });
  let fullMetal = false;
  let steppedDownFromQ8 = false;

  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i]!;
    const b = metalBudgetFits({
      modelId: opts.modelId,
      ctx,
      ramTotalGb: opts.ramTotalGb,
      cacheTypeK: cand.k,
      cacheTypeV: cand.v,
      gpuBudgetGb: opts.gpuBudgetGb,
      weightGbOverride: opts.weightGbOverride,
    });
    if (b.fits) {
      chosen = cand;
      budget = b;
      fullMetal = true;
      // f16 is above q8_0, never a step down from it.
      steppedDownFromQ8 =
        !envLocked && cand.label !== "q8_0" && cand.label !== "f16" && i > 0;
      break;
    }
    // Keep the last (lowest) candidate's budget for the failure path.
    chosen = cand;
    budget = b;
  }

  const forceFullOffload = fullMetal;
  let warning: string | null = null;
  const logLines: string[] = [];

  if (envLocked) {
    logLines.push(
      `[memory] KV type explicitly pinned by environment; automatic Metal-first KV selection disabled`,
    );
  }

  if (fullMetal && steppedDownFromQ8) {
    logLines.push(
      `[memory] Q8 KV would reduce Metal offload; using ${chosen.label} KV to preserve full Metal at ctx=${ctx}`,
    );
  }

  logLines.push(
    `[memory] weights=${budget.weightGb.toFixed(1)}GB kv=${budget.kvGb.toFixed(1)}GB` +
      ` runtime_reserve=${budget.runtimeReserveGb}GB os_reserve=${budget.osReserveGb.toFixed(1)}GB` +
      ` full_metal=${fullMetal ? "yes" : "no"} kv=${chosen.label}` +
      (budget.gpuBudgetGb != null
        ? ` gpu_budget=${budget.gpuBudgetGb.toFixed(1)}GB${budget.overGpuBudget ? " (over)" : ""}`
        : ""),
  );

  if (forceFullOffload) {
    logLines.push(`[metal] requested_layers=all expected_offload=full`);
  } else {
    warning =
      `Warning: ctx=${ctx} with available KV types exceeds the full-Metal budget` +
      ` on this ${opts.ramTotalGb.toFixed(0)}GB machine` +
      ` (need ~${budget.totalGb.toFixed(1)}GB).` +
      ` Launching without forced -ngl; llama --fit may place some weights on CPU.` +
      (opts.explicitContext
        ? " Explicit context override kept."
        : "");
    logLines.push(
      `[metal] requested_layers=all expected_offload=fit (full Metal not guaranteed)`,
    );
  }

  return {
    ctx,
    cacheTypeK: chosen.k,
    cacheTypeV: chosen.v,
    weightGb: budget.weightGb,
    kvGb: budget.kvGb,
    runtimeReserveGb: budget.runtimeReserveGb,
    osReserveGb: budget.osReserveGb,
    ramTotalGb: opts.ramTotalGb,
    fullMetal,
    forceFullOffload,
    steppedDownFromQ8,
    warning,
    logLines,
  };
}

/**
 * Highest ladder context that still fits with full Metal (trying Q8 then Q4).
 * Used for default recommendations only.
 */
export function highestFullMetalContext(opts: {
  modelId: string;
  ramTotalGb: number;
  /** See `metalBudgetFits`. */
  gpuBudgetGb?: number | null;
  /** See `metalBudgetFits`. */
  weightGbOverride?: number | null;
}): {
  ctx: number;
  cacheTypeK: string;
  cacheTypeV: string;
  kvGb: number;
  weightGb: number;
} {
  const limits = getModelNativeLimits(opts.modelId);
  const native = limits.nativeContext;
  let best = {
    ctx: CTX_LADDER[0] as number,
    cacheTypeK: "q8_0",
    cacheTypeV: "q8_0",
    kvGb: 0,
    weightGb:
      opts.weightGbOverride != null && opts.weightGbOverride > 0
        ? opts.weightGbOverride
        : Math.max(0.5, limits.weightGbApprox ?? 8),
  };

  const candidates = metalKvCandidatesForModel(opts.modelId);
  for (const c of CTX_LADDER) {
    if (c > native) break;
    for (const cand of candidates) {
      const b = metalBudgetFits({
        modelId: opts.modelId,
        ctx: c,
        ramTotalGb: opts.ramTotalGb,
        cacheTypeK: cand.k,
        cacheTypeV: cand.v,
        gpuBudgetGb: opts.gpuBudgetGb,
      weightGbOverride: opts.weightGbOverride,
      });
      if (b.fits) {
        best = {
          ctx: c,
          cacheTypeK: cand.k,
          cacheTypeV: cand.v,
          kvGb: b.kvGb,
          weightGb: b.weightGb,
        };
        break;
      }
    }
  }
  return best;
}

/**
 * Local Mac full-worker offload flags once the planner has chosen a safe plan.
 * RPC must not call this (it keeps its own `-ngl 99 --fit off`).
 */
export function metalOffloadArgv(
  plan: Pick<MetalMemoryPlan, "forceFullOffload"> | null,
  envNgl?: string | null,
): string[] {
  if (plan?.forceFullOffload) {
    const ngl = (envNgl || "99").trim() || "99";
    return ["-ngl", ngl, "--fit", "off"];
  }
  const ngl = (envNgl || "").trim();
  return ngl ? ["-ngl", ngl] : [];
}

/** Bytes for one slot; architecture-aware when `modelId` has kvPer8kGb. */
export function estimateKvBytesForSlot(opts: {
  modelId?: string | null;
  modelBytes: number;
  ctx: number;
  localWeightFraction?: number;
  cacheTypeK?: string;
  cacheTypeV?: string;
}): number {
  const modelId = (opts.modelId || "").trim();
  if (modelId) {
    const limits = getModelNativeLimits(modelId);
    if (limits.kvPer8kGb != null) {
      const gb = kvGbForModel({
        modelId,
        ctx: opts.ctx,
        cacheTypeK: opts.cacheTypeK,
        cacheTypeV: opts.cacheTypeV,
      });
      return Math.max(1, Math.floor(gb * 1024 ** 3));
    }
  }
  // Legacy weight×0.12 / 4k estimate (GQA-unknown / unlisted models).
  const frac = Math.min(1, Math.max(0.05, opts.localWeightFraction ?? 1));
  const kvPer4k = Math.max(
    64 * 1024 * 1024,
    Math.max(0, opts.modelBytes) * frac * 0.12,
  );
  return (kvPer4k * Math.max(512, opts.ctx)) / 4096;
}
