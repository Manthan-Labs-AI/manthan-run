/**
 * Local serve memory plan (pure functions, no I/O): one budget that sizes the context, the
 * parallel slots, the context checkpoints and the host prompt cache of a local `serve` together.
 *
 * Every number here is an ESTIMATE. The per-component formulas and their constants live in this
 * one module so a measurement (estimated vs peak wired / footprint per model) can adjust them:
 * change `LOCAL_MEMORY_CALIBRATION`, nothing else. `scripts/local-memory-plan.ts` prints the plan
 * of a model for that comparison.
 *
 * Calibration evidence (7 Dec 2026, M1 Pro 32 GB, desktop apps open, 64k context, 2-turn session;
 * actual = Metal allocation delta plus engine heap, GiB, estimate with the earlier constants):
 *   Qwen3.5 9B Q4_K_M (2 slots)    estimate 11.08-11.36, actual steady 8.96-9.15
 *   gpt-oss 20B MXFP4               estimate 12.95,       actual steady 12.62-12.63
 *   Gemma 4 26B-A4B QAT Q4_0        estimate 15.83,       actual steady 15.35
 *   Qwen3.6 35B-A3B UD-IQ3_XXS      estimate 13.97,       actual steady 13.60-13.73
 * The load peak never exceeded steady (0 transient, within 0.15 GiB at 0.5 s sampling), and KV plus
 * compute was 0.4-0.5 GiB under the estimate every time: hence `loadPeakShareOfWeights` 0.02,
 * `loadPeakMinGib` 0.25 and `computeBaseGib` 0.25 (release-candidate calibration). Weights, KV and state factors stay 1.0.
 * The Qwen3.5 9B gap is the prompt cache and checkpoints counted at their caps, which a short
 * session does not fill: the plan keeps counting them at their caps (a long session can fill
 * them), but the refusal decision (`localMemoryFit`) uses the minimum: no prompt cache and the
 * fewest checkpoints (2).
 *
 * Architecture comes from the catalog facts (`MacArchFacts`, shared/mac-catalog.ts), not from a
 * dense-attention guess: `kvBytesPerToken` counts only the layers whose KV grows with the context
 * (full attention; hybrid linear-attention and sliding-window layers are excluded), and
 * `fixedStateGb` is the context-independent part (recurrent state, sliding window) that each slot
 * holds and that each context checkpoint copies.
 *
 * The budget is the Mac fit model's (shared/mac-memory-model.ts `macBudgets`: the Metal working
 * set less the fit margin, and RAM less the reserve for macOS and apps), further capped by the
 * memory that is free right now less a live margin.
 *
 * A configuration fits when its peak fits: the steady estimate, or, while the model loads, the
 * steady estimate without the prompt cache (still empty) plus a transient load peak (weights mapped
 * while buffers are allocated and the warmup runs). `localMemoryFit` says whether the smallest
 * usable configuration fits now, fits after closing apps (memory occupied by other applications)
 * or does not fit this Mac at all (physical memory); `serve` refuses the last two by default.
 * `--allow-tight-memory` (`tight`) only lowers the safety margins; a hard floor for macOS stays.
 */
import type { MacArchFacts } from "./mac-memory-model";
import { CTX_LADDER, GIB, MAC_PRACTICAL_CTX_FLOOR, macBudgets } from "./mac-memory-model";

/** Calibration constants. Adjust from measured peaks; the tests pin the behaviour, not the values. */
export const LOCAL_MEMORY_CALIBRATION = {
  /** Resident weights per byte of GGUF file. */
  weightsFactor: 1.0,
  /** Fixed engine overhead beside the weights (Metal library, tokenizer, buffers), GiB. */
  engineOverheadGib: 0.25,
  /**
   * Compute buffers independent of the context, GiB. 0.25 since the release-candidate calibration: measured KV + compute
   * (untagged Metal buffers) was 0.4-0.5 GiB under the 0.5 estimate on all four models below.
   */
  computeBaseGib: 0.25,
  /** Compute buffers per million tokens of total context (context x slots), GiB. */
  computePerMTokGib: 1.0,
  /** Multiplier on the catalog KV rate. */
  kvFactor: 1.0,
  /** Multiplier on the catalog fixed state, per slot. */
  stateFactor: 1.0,
  /** One context checkpoint, as a share of the fixed state of one slot. */
  checkpointShareOfState: 1.0,
  /** The prompt cache is a cap (`--cache-ram`); counted at this share of it. */
  promptCacheShare: 1.0,
  /** Kept free beyond the live free memory: max(this, share x RAM), GiB. */
  liveMarginMinGib: 2.0,
  liveMarginRamShare: 0.1,
  /** Slot counts tried, most first. A local serve has one user: never more than 2 by default. */
  slotOptions: [2, 1] as readonly number[],
  /** Context checkpoints per slot tried, most first (llama.cpp `--ctx-checkpoints`). */
  checkpointSteps: [8, 4, 2] as readonly number[],
  /** Prompt cache: at most this, MiB; below the minimum it is turned off. */
  promptCacheMaxMib: 2048,
  promptCacheMinMib: 256,
  /**
   * Transient peak while the model loads (weights mapped while compute buffers are allocated and
   * the warmup runs), beyond the steady estimate less the prompt cache: max(share x weights, the
   * minimum), GiB. An earlier calibration used 0.10 and 0.5 GiB; the current one uses 0.02 and 0.25 GiB because no load
   * transient above steady was measured (calibration evidence in the module comment).
   */
  loadPeakShareOfWeights: 0.02,
  loadPeakMinGib: 0.25,
  /** Smallest context a model is usable at (tokens), unless its catalog entry sets a larger floor. */
  minUsableCtx: 8192,
  /** `--allow-tight-memory`: the smaller live margin, max(this, share x RAM), GiB. */
  tightLiveMarginMinGib: 1.0,
  tightLiveMarginRamShare: 0.03,
  /** Hard floor kept for macOS in every case, the override included: max(this, share x RAM), GiB. */
  hardFloorMinGib: 2.0,
  hardFloorRamShare: 0.08,
} as const;

/** The shape of the constants with plain numbers, so a calibration run can pass adjusted values. */
export type LocalMemoryCalibration = {
  readonly [K in keyof typeof LOCAL_MEMORY_CALIBRATION]: (typeof LOCAL_MEMORY_CALIBRATION)[K] extends readonly number[] ? readonly number[] : number;
};

/** llama.cpp KV bytes per element by cache type (q8_0: 34 bytes per 32). */
const KV_TYPE_BYTES: Readonly<Record<string, number>> = {
  f32: 4,
  f16: 2,
  bf16: 2,
  q8_0: 1.0625,
  q5_1: 0.75,
  q5_0: 0.6875,
  q4_1: 0.625,
  q4_0: 0.5625,
};

export type LocalServeMemoryInput = {
  /** Total RAM, GiB (the "32GB" of a 32 GB Mac). */
  ramGb: number;
  /** Measured Metal working-set limit, GiB, when known. */
  wiredCapGb?: number | null;
  /** Memory free for a new process right now, GiB (free + inactive + purgeable), when known. */
  availableGb?: number | null;
  /** GGUF file size, bytes. */
  weightsBytes: number;
  arch: LocalMemoryArch;
  nativeCtx: number;
  /** The context offered (catalog / recommendation) or typed. */
  ctx: number;
  /** The user typed the context: it is never lowered (and an over-budget plan is flagged). */
  ctxTyped?: boolean;
  /** LLAMA_PARALLEL when set: kept as is. */
  slots?: number | null;
  /** LLAMA_CACHE_RAM when set, MiB (0 = off): kept as is. */
  cacheRamMib?: number | null;
  /** KV cache type; the llama.cpp runtimes here default to q8_0. */
  kvType?: string;
  /**
   * llama.cpp only: a KV type to use instead of q8_0 when its plan keeps the same context (catalog
   * `metalKvType`, Gemma 4). Ignored when `kvType` is pinned to anything but q8_0.
   */
  preferredKvType?: string | null;
  /** Smallest usable context (`localMinUsableCtx`); the plan never goes below it. */
  minCtx?: number | null;
  /** `--allow-tight-memory`: the smaller margins (`localMemoryBudget` tight). Never the default. */
  tight?: boolean;
  calibration?: LocalMemoryCalibration;
};

/** The catalog facts the plan reads (shared/mac-memory-model.ts `MacArchFacts`). */
export type LocalMemoryArch = Pick<
  MacArchFacts,
  "kvBytesPerToken" | "fixedStateGb" | "fixedStateIsKv" | "computeBaseGib" | "computeBytesPerSlotCtxToken"
>;

/** Estimated memory by component, GiB. */
export type LocalMemoryComponents = {
  weights: number;
  kv: number;
  state: number;
  checkpoints: number;
  compute: number;
  promptCache: number;
};

export type LocalServeMemoryPlan = {
  ctx: number;
  slots: number;
  /** MiB, 0 = off. */
  cacheRamMib: number;
  /** `--ctx-checkpoints` per slot; null when the model keeps no fixed state. */
  ctxCheckpoints: number | null;
  /** KV cache type the plan budgeted (q8_0 unless pinned, or the model's preferred type fit). */
  kvType: string;
  components: LocalMemoryComponents;
  /** Sum of the components, GiB. */
  estimatedGb: number;
  /** What the model may use now, GiB. */
  budgetGb: number;
  /** recommended: macOS and apps keep their reserve. minimum: needs a light workload. */
  budget: "recommended" | "minimum";
  /** The live free memory, not the static budget, set the limit. */
  limitedByFreeMemory: boolean;
  /** The context offered before any step down. */
  offeredCtx: number;
  steppedDown: boolean;
  /** Even the smallest plan exceeds the budget (typed context, or not enough memory now). */
  overBudget: boolean;
  /** Transient extra while the model loads, GiB (`localLoadPeakGb`). */
  loadPeakGb: number;
  /** The peak the budget must hold: max(steady, steady less prompt cache plus load peak), GiB. */
  requiredGb: number;
  /** Planned with the `--allow-tight-memory` margins. */
  tight: boolean;
};

function sum(c: LocalMemoryComponents): number {
  return c.weights + c.kv + c.state + c.checkpoints + c.compute + c.promptCache;
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

/** Rounded up to 0.01 (a shortfall never shows as smaller than it is). */
function ceil2(n: number): number {
  return Math.ceil(n * 100 - 1e-9) / 100;
}

/**
 * The Metal working-set limit the local memory policy uses, GiB: the measured one when this Mac has
 * one cached, else a conservative default, macOS's recommended working set for that RAM size
 * (about 2/3 of RAM up to 36 GB, 3/4 above). The catalog's estimate (3/4 from 18 GB) let a fresh
 * HOME on a 32 GB Mac rate Qwen3.6 35B-A3B Q4_K_M "fits after closing apps" (24 GiB budget) where
 * the measured limit (21.3 GiB) makes it "does not fit this Mac" (a release-candidate run).
 */
export function localDefaultWiredCapGb(ramGb: number): number {
  return ramGb * (ramGb <= 36 ? 2 / 3 : 3 / 4);
}

export function localWiredCapGb(ramGb: number, measuredGb: number | null | undefined): number {
  return measuredGb != null && Number.isFinite(measuredGb) && measuredGb > 0 ? measuredGb : localDefaultWiredCapGb(ramGb);
}

/** The transient extra while a model with this GGUF size loads, GiB. */
export function localLoadPeakGb(weightsBytes: number, calibration: LocalMemoryCalibration = LOCAL_MEMORY_CALIBRATION): number {
  return Math.max(calibration.loadPeakMinGib, (Math.max(0, weightsBytes) / GIB) * calibration.loadPeakShareOfWeights);
}

/**
 * The peak of one configuration, GiB: the steady estimate, or the load-time state (prompt cache
 * still empty) plus the load peak, whichever is larger.
 */
export function localMemoryRequiredGb(components: LocalMemoryComponents, loadPeakGb: number): number {
  const steady = sum(components);
  return Math.max(steady, steady - components.promptCache + loadPeakGb);
}

/** The smallest context (tokens) a model is usable at: max(general floor, catalog floor), at most native. */
export function localMinUsableCtx(
  entry: { nativeContext: number; minUsableContext?: number | null },
  calibration: LocalMemoryCalibration = LOCAL_MEMORY_CALIBRATION,
): number {
  return Math.min(entry.nativeContext, Math.max(calibration.minUsableCtx, entry.minUsableContext ?? 0));
}

/** The hard floor kept for macOS in every case, GiB. */
export function localHardFloorGb(ramGb: number, calibration: LocalMemoryCalibration = LOCAL_MEMORY_CALIBRATION): number {
  return Math.max(calibration.hardFloorMinGib, calibration.hardFloorRamShare * ramGb);
}

/** The margin kept beyond the memory free now, GiB (smaller with `tight`). */
export function localLiveMarginGb(ramGb: number, tight = false, calibration: LocalMemoryCalibration = LOCAL_MEMORY_CALIBRATION): number {
  return tight
    ? Math.max(calibration.tightLiveMarginMinGib, calibration.tightLiveMarginRamShare * ramGb)
    : Math.max(calibration.liveMarginMinGib, calibration.liveMarginRamShare * ramGb);
}

/** The estimate of one configuration, by component (GiB). */
export function localMemoryComponents(opts: {
  weightsBytes: number;
  arch: LocalMemoryArch;
  ctx: number;
  slots: number;
  ctxCheckpoints: number | null;
  cacheRamMib: number;
  kvType?: string;
  calibration?: LocalMemoryCalibration;
}): LocalMemoryComponents {
  const k = opts.calibration ?? LOCAL_MEMORY_CALIBRATION;
  const kvRate = (KV_TYPE_BYTES[opts.kvType ?? "q8_0"] ?? KV_TYPE_BYTES.q8_0!) / KV_TYPE_BYTES.q8_0!;
  // Sliding-window state follows the KV type (f16 doubles it); recurrent state does not.
  const stateRate = opts.arch.fixedStateIsKv ? kvRate : 1;
  const stateGib = (((opts.arch.fixedStateGb ?? 0) * 1e9) / GIB) * k.stateFactor * stateRate;
  const totalTokens = opts.ctx * opts.slots;
  // A per-model compute fact (Inkling 2) replaces the generic estimate: it grows with the context of
  // one slot, not with the total.
  const perSlotCompute = opts.arch.computeBytesPerSlotCtxToken;
  const compute =
    perSlotCompute != null && perSlotCompute > 0
      ? (opts.arch.computeBaseGib ?? k.computeBaseGib) + (opts.ctx * perSlotCompute) / GIB
      : k.computeBaseGib + (totalTokens / 1e6) * k.computePerMTokGib;
  return {
    weights: (Math.max(0, opts.weightsBytes) / GIB) * k.weightsFactor + k.engineOverheadGib,
    kv: (totalTokens * Math.max(0, opts.arch.kvBytesPerToken) * kvRate * k.kvFactor) / GIB,
    state: opts.slots * stateGib,
    checkpoints: opts.slots * (opts.ctxCheckpoints ?? 0) * stateGib * k.checkpointShareOfState,
    compute,
    promptCache: (Math.max(0, opts.cacheRamMib) / 1024) * k.promptCacheShare,
  };
}

/**
 * The budget for a local serve now (GiB) and which limit set it. `tight` (`--allow-tight-memory`):
 * the static budget is the Metal working set (no fit margin) and RAM less the hard floor, and the
 * live margin is the smaller one.
 */
export function localMemoryBudget(input: Pick<LocalServeMemoryInput, "ramGb" | "wiredCapGb" | "availableGb" | "calibration" | "tight">): {
  recommended: number;
  minimum: number;
  live: number | null;
} {
  const k = input.calibration ?? LOCAL_MEMORY_CALIBRATION;
  const tight = input.tight === true;
  const { minBudget, recBudget } = tight ? tightStaticBudgets(input.ramGb, input.wiredCapGb, k) : macBudgets(input.ramGb, localWiredCapGb(input.ramGb, input.wiredCapGb));
  const live =
    input.availableGb != null && input.availableGb > 0
      ? Math.max(0, input.availableGb - localLiveMarginGb(input.ramGb, tight, k))
      : null;
  return {
    recommended: live != null ? Math.min(recBudget, live) : recBudget,
    minimum: live != null ? Math.min(minBudget, live) : minBudget,
    live,
  };
}

/** The hard limits that stay under `--allow-tight-memory`: the Metal working set, and RAM less the hard floor. */
function tightStaticBudgets(ramGb: number, wiredCapGb: number | null | undefined, k: LocalMemoryCalibration): { minBudget: number; recBudget: number } {
  const { wiredCap } = macBudgets(ramGb, localWiredCapGb(ramGb, wiredCapGb));
  const hard = Math.min(wiredCap, ramGb - localHardFloorGb(ramGb, k));
  return { minBudget: hard, recBudget: hard };
}

/**
 * The plan. Preference: keep the offered context; within it, 2 slots before 1, more context
 * checkpoints before fewer, and the prompt cache takes what is left (up to its cap); only then a
 * smaller context, with one slot and no prompt cache, never below the smallest usable context
 * (`minCtx`). When nothing fits the recommended budget the minimum one is used (a light workload).
 * Every configuration is judged by its peak (`localMemoryRequiredGb`: the load peak included). A
 * typed context is never lowered; if it does not fit, the plan is flagged (`serve` refuses before
 * it gets here: `localMemoryFit`).
 */
export function planLocalServeMemory(input: LocalServeMemoryInput): LocalServeMemoryPlan {
  const kvType = input.kvType ?? "q8_0";
  const base = planLocalServeMemoryAt(input, kvType);
  const preferred = (input.preferredKvType || "").trim().toLowerCase();
  // The preferred type (Gemma 4: f16, faster decode on Metal) only when it costs no context: the
  // context is what a coding client needs; slots and the prompt cache may shrink. Otherwise q8_0.
  if (!preferred || preferred === kvType || kvType !== "q8_0" || !(preferred in KV_TYPE_BYTES) || base.overBudget) return base;
  const alt = planLocalServeMemoryAt(input, preferred);
  return !alt.overBudget && alt.ctx >= base.ctx ? alt : base;
}

function planLocalServeMemoryAt(input: LocalServeMemoryInput, kvType: string): LocalServeMemoryPlan {
  const k = input.calibration ?? LOCAL_MEMORY_CALIBRATION;
  const tight = input.tight === true;
  const budgets = localMemoryBudget(input);
  const { recBudget, minBudget } = tight ? tightStaticBudgets(input.ramGb, input.wiredCapGb, k) : macBudgets(input.ramGb, localWiredCapGb(input.ramGb, input.wiredCapGb));
  const loadPeakGb = localLoadPeakGb(input.weightsBytes, k);
  const hasState = (input.arch.fixedStateGb ?? 0) > 0;
  const slotOptions = input.slots != null && input.slots >= 1 ? [Math.floor(input.slots)] : [...k.slotOptions];
  const ckptOptions: Array<number | null> = hasState ? [...k.checkpointSteps] : [null];
  const fixedCacheMib = input.cacheRamMib != null ? Math.max(0, Math.floor(input.cacheRamMib)) : null;
  const offered = Math.max(512, Math.min(input.ctx, input.nativeCtx));
  const floor = Math.min(offered, Math.max(MAC_PRACTICAL_CTX_FLOOR, input.minCtx ?? localMinUsableCtx({ nativeContext: input.nativeCtx }, k)));
  const ctxOptions = input.ctxTyped
    ? [offered]
    : [...new Set([offered, ...[...CTX_LADDER].reverse().filter((c) => c < offered && c > floor), floor])];

  const build = (
    ctx: number,
    slots: number,
    ckpt: number | null,
    cacheRamMib: number,
    budgetGb: number,
    budget: "recommended" | "minimum",
    overBudget: boolean,
  ): LocalServeMemoryPlan => {
    const components = localMemoryComponents({
      weightsBytes: input.weightsBytes,
      arch: input.arch,
      ctx,
      slots,
      ctxCheckpoints: ckpt,
      cacheRamMib,
      kvType,
      calibration: k,
    });
    const rounded = Object.fromEntries(Object.entries(components).map(([n, v]) => [n, round2(v)])) as LocalMemoryComponents;
    return {
      loadPeakGb: round2(loadPeakGb),
      requiredGb: round2(localMemoryRequiredGb(components, loadPeakGb)),
      tight,
      ctx,
      slots,
      cacheRamMib,
      ctxCheckpoints: ckpt,
      kvType,
      components: rounded,
      estimatedGb: round2(sum(components)),
      budgetGb: round2(budgetGb),
      budget,
      limitedByFreeMemory: budgets.live != null && budgets.live < (budget === "recommended" ? recBudget : minBudget),
      offeredCtx: offered,
      steppedDown: ctx < offered,
      overBudget,
    };
  };

  const fit = (budgetGb: number, budget: "recommended" | "minimum"): LocalServeMemoryPlan | null => {
    for (const ctx of ctxOptions) {
      // Slots and the prompt cache go before the context: a lowered context runs one slot, no cache.
      const lowered = ctx < offered;
      for (const slots of lowered ? slotOptions.slice(-1) : slotOptions) {
        for (const ckpt of ckptOptions) {
          const parts = localMemoryComponents({
            weightsBytes: input.weightsBytes,
            arch: input.arch,
            ctx,
            slots,
            ctxCheckpoints: ckpt,
            cacheRamMib: fixedCacheMib ?? 0,
            kvType,
            calibration: k,
          });
          if (localMemoryRequiredGb(parts, loadPeakGb) > budgetGb) continue;
          let cacheRamMib = fixedCacheMib ?? 0;
          if (fixedCacheMib == null && !lowered) {
            // The cache fills after the load: it may take what the steady state leaves.
            const room = Math.floor(((budgetGb - sum(parts)) * 1024) / Math.max(0.01, k.promptCacheShare));
            const mib = Math.min(k.promptCacheMaxMib, room);
            cacheRamMib = mib >= k.promptCacheMinMib ? mib : 0;
          }
          return build(ctx, slots, ckpt, cacheRamMib, budgetGb, budget, false);
        }
      }
    }
    return null;
  };

  const planned = fit(budgets.recommended, "recommended") ?? fit(budgets.minimum, "minimum");
  if (planned) return planned;
  // Nothing fits even at the smallest context: the weights are the problem, so a smaller context
  // would only cripple the model. Keep the offered context with the smallest everything else, and
  // flag it (the start line says so).
  return build(
    offered,
    slotOptions[slotOptions.length - 1]!,
    ckptOptions[ckptOptions.length - 1]!,
    fixedCacheMib ?? 0,
    budgets.minimum,
    "minimum",
    true,
  );
}

/** Decimal gigabytes of a GiB amount ("5.68 GB"), as the catalog and `pull` print sizes. */
function gb(gib: number): string {
  const v = (gib * GIB) / 1e9;
  return `${v >= 10 ? v.toFixed(1) : v.toFixed(2)} GB`;
}

/** The engine's context storage type in plain words (the start line avoids engine terms). */
export function contextPrecisionWords(kvType: string): string {
  const t = kvType.toLowerCase();
  if (t === "f16" || t === "bf16") return "16-bit";
  if (t.startsWith("q8")) return "8-bit";
  if (t.startsWith("q4")) return "4-bit";
  if (t === "f32") return "32-bit";
  return t;
}

/** Context a coding agent's first request needs (Claude Code sends about 16-30K tokens of tools and instructions). */
export const CODING_CLIENT_MIN_CTX = 32_768;

/** The one plain line `serve` prints before the engine starts. */
export function localMemoryPlanLine(plan: LocalServeMemoryPlan): string {
  const c = plan.components;
  const parts = [
    `weights ${gb(c.weights)}`,
    `context ${gb(c.kv)} stored at ${contextPrecisionWords(plan.kvType)}`,
    ...(c.state + c.checkpoints > 0 ? [`model state ${gb(c.state + c.checkpoints)}`] : []),
    `working memory ${gb(c.compute)}`,
    ...(c.promptCache > 0 ? [`prompt cache ${gb(c.promptCache)}`] : []),
  ];
  const head =
    `[manthan] Memory plan: context ${plan.ctx.toLocaleString("en-US")} tokens, ` +
    `${plan.slots === 1 ? "1 request" : `${plan.slots} requests`} at a time, ` +
    `about ${gb(plan.estimatedGb)} of the ${gb(plan.budgetGb)} the model may use now (${parts.join(", ")}; ` +
    `up to ${gb(plan.estimatedGb - c.promptCache + plan.loadPeakGb)} while it loads).`;
  const notes: string[] = [];
  if (plan.steppedDown) {
    notes.push(
      `Context lowered from ${plan.offeredCtx.toLocaleString("en-US")} to fit the memory ${plan.limitedByFreeMemory ? "free right now" : "of this Mac"}.`,
    );
    if (plan.ctx < CODING_CLIENT_MIN_CTX) {
      notes.push(
        `Coding clients such as Claude Code and OpenCode need about ${CODING_CLIENT_MIN_CTX.toLocaleString("en-US")} tokens of context; close other apps (or choose a smaller model) before using one.`,
      );
    }
  }
  if (plan.overBudget) {
    notes.push(
      plan.limitedByFreeMemory
        ? "This is more than is free right now: close other apps (or choose a smaller model), or the Mac may slow down."
        : "This is more than this Mac can give a model: choose a smaller build or model, or the Mac may slow down.",
    );
  } else if (plan.budget === "minimum" && !plan.tight) {
    notes.push("Close other large apps for the best speed.");
  }
  return notes.length ? `${head} ${notes.join(" ")}` : head;
}

/* ------------------------------------------------------------------ the memory policy of a local serve */

/** fits_now: start. close_apps: memory occupied by other applications. too_large: physical memory. */
export type LocalMemoryVerdict = "fits_now" | "close_apps" | "too_large";

/** The smallest usable configuration of a model and what it needs, GiB. */
export type LocalMinimumConfig = {
  ctx: number;
  slots: number;
  ctxCheckpoints: number | null;
  cacheRamMib: number;
  /** The context is the one the user typed (never lowered). */
  ctxTyped: boolean;
  /** Steady state: weights, minimum KV and state, compute (and a pinned prompt cache). */
  steadyGb: number;
  loadPeakGb: number;
  /** The peak: `localMemoryRequiredGb`. */
  requiredGb: number;
};

export type LocalMemoryFit = {
  verdict: LocalMemoryVerdict;
  minimum: LocalMinimumConfig;
  ramGb: number;
  /** What a model may use on this Mac with nothing else running (the fit model's minimum budget). */
  macBudgetGb: number;
  /** Memory free now, when known. */
  availableGb: number | null;
  /** Kept free beyond it (the live margin). */
  liveMarginGb: number;
  /** What the model may use now: free memory less the live margin; null when unknown. */
  freeBudgetGb: number | null;
  /** close_apps: memory to free (GiB) so it fits with the default margins (rounded up). */
  toFreeGb: number | null;
  /** The override refuses because memory is occupied: memory to free (GiB) so it would start (rounded up). */
  tightToFreeGb: number | null;
  /** The hard limit the override keeps: min(Metal working set, RAM less the hard floor), GiB. */
  hardLimitGb: number;
  hardFloorGb: number;
  /** `--allow-tight-memory` would start it now. Always false when it fits now. */
  tightAllowed: boolean;
  /** Why the override would still refuse it (null when it fits now or the override allows it). */
  tightRefusal: "physical" | "occupied" | null;
  /** The smaller live margin of `--allow-tight-memory`, GiB. */
  tightLiveMarginGb: number;
  /** What the model may use now under the override: free memory less the smaller margin; null when unknown. */
  tightFreeBudgetGb: number | null;
};

export type LocalMemoryFitInput = Omit<LocalServeMemoryInput, "ctx" | "tight"> & {
  /** The typed context, when `ctxTyped` (it is the minimum then); otherwise ignored. */
  ctx?: number | null;
};

/**
 * Does the smallest usable configuration fit? One slot (or the pinned count), the fewest context
 * checkpoints, no prompt cache (or the pinned one), and the smallest usable context (or the typed
 * one), judged by its peak (the load peak included):
 *
 * - more than the Mac can give a model with nothing else running (`macBudgets` minimum: the Metal
 *   working set less the fit margin, RAM less the macOS reserve): too_large (physical memory);
 * - more than is free now less the live margin: close_apps (occupied by other applications),
 *   `toFreeGb` says how much to free;
 * - otherwise fits_now.
 *
 * `tightAllowed`: the override's smaller margins would start it, which needs the steady state
 * within the Metal working set and within RAM less the hard floor (max(2 GB, 8%)), and the peak
 * within the memory free now less the smaller live margin.
 */
export function localMemoryFit(input: LocalMemoryFitInput): LocalMemoryFit {
  const k = input.calibration ?? LOCAL_MEMORY_CALIBRATION;
  const hasState = (input.arch.fixedStateGb ?? 0) > 0;
  const typed = input.ctxTyped === true && input.ctx != null && input.ctx > 0;
  const ctx = typed
    ? Math.max(512, Math.min(input.ctx!, input.nativeCtx))
    : Math.min(input.nativeCtx, Math.max(MAC_PRACTICAL_CTX_FLOOR, input.minCtx ?? localMinUsableCtx({ nativeContext: input.nativeCtx }, k)));
  const slots = input.slots != null && input.slots >= 1 ? Math.floor(input.slots) : Math.min(...k.slotOptions);
  const ctxCheckpoints = hasState ? Math.min(...k.checkpointSteps) : null;
  const cacheRamMib = input.cacheRamMib != null ? Math.max(0, Math.floor(input.cacheRamMib)) : 0;
  const components = localMemoryComponents({
    weightsBytes: input.weightsBytes,
    arch: input.arch,
    ctx,
    slots,
    ctxCheckpoints,
    cacheRamMib,
    kvType: input.kvType,
    calibration: k,
  });
  const loadPeakGb = localLoadPeakGb(input.weightsBytes, k);
  const steadyGb = sum(components);
  const requiredGb = localMemoryRequiredGb(components, loadPeakGb);
  const { minBudget, wiredCap } = macBudgets(input.ramGb, localWiredCapGb(input.ramGb, input.wiredCapGb));
  const available = input.availableGb != null && input.availableGb > 0 ? input.availableGb : null;
  const liveMarginGb = localLiveMarginGb(input.ramGb, false, k);
  const freeBudgetGb = available != null ? Math.max(0, available - liveMarginGb) : null;
  const verdict: LocalMemoryVerdict =
    requiredGb > minBudget ? "too_large" : freeBudgetGb != null && requiredGb > freeBudgetGb ? "close_apps" : "fits_now";
  const hardFloorGb = localHardFloorGb(input.ramGb, k);
  const hardLimitGb = Math.min(wiredCap, input.ramGb - hardFloorGb);
  const tightFree = available != null ? available - localLiveMarginGb(input.ramGb, true, k) : null;
  const tightRefusal: LocalMemoryFit["tightRefusal"] =
    verdict === "fits_now" ? null : steadyGb > hardLimitGb ? "physical" : tightFree != null && requiredGb > tightFree ? "occupied" : null;
  return {
    verdict,
    minimum: {
      ctx,
      slots,
      ctxCheckpoints,
      cacheRamMib,
      ctxTyped: typed,
      steadyGb: round2(steadyGb),
      loadPeakGb: round2(loadPeakGb),
      requiredGb: round2(requiredGb),
    },
    ramGb: input.ramGb,
    macBudgetGb: round2(minBudget),
    availableGb: available,
    liveMarginGb: round2(liveMarginGb),
    freeBudgetGb: freeBudgetGb != null ? round2(freeBudgetGb) : null,
    // Decided on the unrounded numbers above; the amount to free is rounded up, never down to 0.
    toFreeGb: verdict === "close_apps" ? Math.max(0.01, ceil2(requiredGb - freeBudgetGb!)) : null,
    tightToFreeGb: tightRefusal === "occupied" && tightFree != null ? Math.max(0.01, ceil2(requiredGb - tightFree)) : null,
    hardLimitGb: round2(hardLimitGb),
    hardFloorGb: round2(hardFloorGb),
    tightAllowed: verdict !== "fits_now" && tightRefusal == null,
    tightRefusal,
    tightLiveMarginGb: round2(localLiveMarginGb(input.ramGb, true, k)),
    tightFreeBudgetGb: tightFree != null ? round2(Math.max(0, tightFree)) : null,
  };
}

/**
 * The memory free for the load check after `serve` read the model file (download or sha256
 * re-verify), GiB. Reading a multi-GB file fills the file cache, and macOS may count those pages as
 * in use, so the same model would fail its own fit check moments later (Gemma 4 26B-A4B, 7 Dec 2026:
 * 19.0 GB free before the 14.4 GB re-verify, 14.3 GB after it). The engine maps those same file
 * pages for its weights, and the file cache is reclaimable, so the growth of the file cache while
 * the file was read is credited back: at most the file size, at most what the free memory dropped
 * meanwhile (never more than the earlier reading). An unknown reading gives no credit.
 */
export function localLoadAvailableGb(opts: {
  beforeAvailableGb: number | null | undefined;
  afterAvailableGb: number | null | undefined;
  beforeFileCacheGb: number | null | undefined;
  afterFileCacheGb: number | null | undefined;
  weightsBytes: number;
}): number | null {
  const after = opts.afterAvailableGb != null && opts.afterAvailableGb > 0 ? opts.afterAvailableGb : null;
  if (after == null) return null;
  if (opts.beforeAvailableGb == null || opts.beforeFileCacheGb == null || opts.afterFileCacheGb == null) return after;
  const growth = Math.max(0, opts.afterFileCacheGb - opts.beforeFileCacheGb);
  const drop = Math.max(0, opts.beforeAvailableGb - after);
  return after + Math.min(growth, drop, Math.max(0, opts.weightsBytes) / GIB);
}

/**
 * The model file's own cached pages that the free-memory reading did not count, GiB: a lower bound.
 *
 * The reading (`parseVmStatAvailableBytes`) counts free, inactive, speculative and purgeable pages.
 * Pages of the model file that an engine mapped earlier (Metal maps the GGUF for its weights) stay
 * active after it exits, so they are not counted, yet the next load of the same file reuses them
 * without allocating anything (15 Dec 2026, Gemma 4 26B-A4B on a 32 GB M1 Pro: 17.0 GB read as free
 * right after a raw llama-server run of the same file, refused, while the same configuration ran).
 * `residentGb` is measured per page (mincore on the model file). Some of those pages may be among the
 * counted ones (inactive, speculative, purgeable); vm_stat does not say which, so all counted
 * non-free pages are assumed to be the model's: credit = resident - counted, at least 0, at most the
 * file. It can never add memory that is not there: every credited page is a cached page of the file
 * the engine maps, which the reading left out. Unknown readings give no credit.
 */
export function localResidentModelCreditGb(opts: {
  residentGb: number | null | undefined;
  /** Inactive + speculative + purgeable pages, GiB (the counted part of the reading that is not free). */
  countedCacheGb: number | null | undefined;
  weightsBytes: number;
}): number {
  if (opts.residentGb == null || opts.countedCacheGb == null) return 0;
  if (!Number.isFinite(opts.residentGb) || !Number.isFinite(opts.countedCacheGb)) return 0;
  const resident = Math.min(Math.max(0, opts.residentGb), Math.max(0, opts.weightsBytes) / GIB);
  return Math.max(0, resident - Math.max(0, opts.countedCacheGb));
}

/**
 * A reading with the model's uncounted cached pages added (`localResidentModelCreditGb`), GiB. Both
 * this credit and the restart / re-verify credits estimate the same pages, so the larger of the two
 * readings is taken, never their sum. An unknown reading stays unknown.
 */
export function localAvailableWithResidentGb(opts: {
  /** The raw reading, before any credit. */
  rawAvailableGb: number | null | undefined;
  /** The reading after the restart or re-verify credit (equal to raw when none applied). */
  creditedAvailableGb: number | null | undefined;
  residentCreditGb: number;
}): number | null {
  const raw = opts.rawAvailableGb != null && opts.rawAvailableGb > 0 ? opts.rawAvailableGb : null;
  if (raw == null) return opts.creditedAvailableGb ?? null;
  const credited = opts.creditedAvailableGb != null && opts.creditedAvailableGb > 0 ? opts.creditedAvailableGb : raw;
  return Math.max(credited, raw + Math.max(0, opts.residentCreditGb));
}

/** A previous start of the same build this recent may have its file cache credited back, ms. */
export const LOCAL_RESTART_CREDIT_WINDOW_MS = 15 * 60_000;

/**
 * The memory free for the first check of a start shortly after the same build last started, GiB.
 * Right after a run macOS still holds that model's file in its file cache (and has compressed other
 * apps), so the same model read less free memory and was refused on its next start (a release-candidate run, Gemma 4
 * 26B-A4B: 11.9 GB free right after, 14.7-15.4 GB later). The engine maps those same file pages,
 * so the growth of the file cache since the previous start's reading is credited back, bounded as
 * `localLoadAvailableGb`: at most the file size, at most what the free memory dropped since then,
 * never above that earlier reading. A different build, an older start or an unknown reading: none.
 */
export function localRestartAvailableGb(opts: {
  previous: { file: string; at: number; availableGb: number | null; fileCacheGb: number | null } | null;
  file: string;
  now: number;
  availableGb: number | null | undefined;
  fileCacheGb: number | null | undefined;
  weightsBytes: number;
}): number | null {
  const now = opts.availableGb != null && opts.availableGb > 0 ? opts.availableGb : null;
  const p = opts.previous;
  if (now == null || !p || p.file !== opts.file || opts.now - p.at > LOCAL_RESTART_CREDIT_WINDOW_MS || opts.now < p.at) return now;
  return localLoadAvailableGb({
    beforeAvailableGb: p.availableGb,
    afterAvailableGb: now,
    beforeFileCacheGb: p.fileCacheGb,
    afterFileCacheGb: opts.fileCacheGb,
    weightsBytes: opts.weightsBytes,
  });
}

/**
 * The file-cache baseline for the before-load check and for the next start's record, GiB. When the
 * first check credited a previous start's file cache back, the baseline stays that start's reading:
 * measured from this start's own reading (which already holds the model's file) the before-load
 * check saw no growth and took the credit back, so a restart within the window was still refused
 * (a release-candidate run, Gemma 4 26B-A4B, 8 Dec 2026: credited 18.8 GiB, refused at 14.0).
 */
export function localStartFileCacheBaselineGb(opts: {
  previous: { fileCacheGb: number | null } | null;
  rawAvailableGb: number | null | undefined;
  creditedAvailableGb: number | null | undefined;
  fileCacheGb: number | null | undefined;
}): number | null {
  const credited =
    !!opts.previous &&
    opts.creditedAvailableGb != null &&
    opts.rawAvailableGb != null &&
    opts.creditedAvailableGb > opts.rawAvailableGb;
  return credited ? (opts.previous!.fileCacheGb ?? null) : (opts.fileCacheGb ?? null);
}

/**
 * The refusal would be "occupied by other applications" (the memory free now), not physical: the
 * only kind a short wait for memory to settle can change. Under `--allow-tight-memory` the override's
 * own reason decides.
 */
export function localRefusalIsOccupied(fit: LocalMemoryFit, allowTight: boolean): boolean {
  if (localMemoryDecision(fit, allowTight) !== "refuse") return false;
  return allowTight ? fit.tightRefusal === "occupied" : fit.verdict === "close_apps";
}

/** What `serve` does with a fit: start, start under the override with a warning, or refuse. */
export function localMemoryDecision(fit: LocalMemoryFit, allowTight: boolean): "start" | "start_tight" | "refuse" {
  if (fit.verdict === "fits_now") return "start";
  return allowTight && fit.tightAllowed ? "start_tight" : "refuse";
}

/** A catalog entry as the alternative search reads it. */
export type LocalMemoryCandidate = {
  id: string;
  displayName: string;
  family: string;
  developer: string;
  nativeContext: number;
  minUsableContext?: number;
  memory?: LocalMemoryArch;
  builds: ReadonlyArray<{ quant: string; sizeBytes: number }>;
};

export type LocalMemoryAlternative = {
  id: string;
  displayName: string;
  quant: string;
  /** A smaller build of the same model (else a smaller model of the same family or developer). */
  sameModel: boolean;
  verdict: LocalMemoryVerdict;
  requiredGb: number;
};

/**
 * A smaller choice that fits: first a smaller build of the same model, else a smaller model of the
 * same family, else of the same developer. Within each, one that fits now first; when the refusal is
 * physical, one that fits after closing apps comes next. Among models the largest that fits is taken.
 */
export function localMemoryAlternative(opts: {
  entry: LocalMemoryCandidate;
  build: { quant: string; sizeBytes: number };
  refusal: LocalMemoryVerdict;
  /** Entries this build offers (the caller filters hidden and undeclared ones). */
  candidates: readonly LocalMemoryCandidate[];
  fitFor: (entry: LocalMemoryCandidate, build: { quant: string; sizeBytes: number }) => LocalMemoryFit;
}): LocalMemoryAlternative | null {
  const accept: LocalMemoryVerdict[] = opts.refusal === "too_large" ? ["fits_now", "close_apps"] : ["fits_now"];
  const smaller = (bs: ReadonlyArray<{ quant: string; sizeBytes: number }>) =>
    [...bs].filter((b) => b.sizeBytes < opts.build.sizeBytes).sort((a, b) => b.sizeBytes - a.sizeBytes);
  const others = opts.candidates.filter((c) => c.id !== opts.entry.id && c.memory);
  const tiers: Array<{ entries: readonly LocalMemoryCandidate[]; sameModel: boolean }> = [
    { entries: opts.entry.memory ? [opts.entry] : [], sameModel: true },
    { entries: others.filter((c) => c.family === opts.entry.family), sameModel: false },
    { entries: others.filter((c) => c.family !== opts.entry.family && c.developer === opts.entry.developer), sameModel: false },
  ];
  for (const tier of tiers) {
    for (const want of accept) {
      // The largest build (of any entry in the tier) with this verdict.
      let best: LocalMemoryAlternative | null = null;
      let bestSize = -1;
      for (const c of tier.entries) {
        for (const b of smaller(c.builds)) {
          if (b.sizeBytes <= bestSize) break;
          const fit = opts.fitFor(c, b);
          if (fit.verdict !== want) continue;
          best = { id: c.id, displayName: c.displayName, quant: b.quant, sameModel: tier.sameModel, verdict: want, requiredGb: fit.minimum.requiredGb };
          bestSize = b.sizeBytes;
          break;
        }
      }
      if (best) return best;
    }
  }
  return null;
}

/**
 * One shell argument, copy-pasteable: plain when it holds only safe characters, else in single
 * quotes ("QAT Q4_0" -> 'QAT Q4_0'). Every suggested command quotes its arguments with this.
 */
export function shellArg(value: string): string {
  if (value !== "" && /^[A-Za-z0-9._\-\/:=@+,%]+$/.test(value)) return value;
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

/** `manthan serve <id> --quant <quant>`, with both arguments quoted for the shell when needed. */
export function localServeCommand(id: string, quant?: string | null): string {
  return `manthan serve ${shellArg(id)}${quant ? ` --quant ${shellArg(quant)}` : ""}`;
}

/**
 * "about 0.4 GB" / "about 12 GB" to free: decimal GB rounded up (to 0.1 GB below 10 GB, to a whole
 * GB from 10 GB), at least 0.1 GB. A refusal never says "free about 1 GB" for a 0.03 GB shortfall.
 */
export function localGbToFree(gib: number): string {
  const v = (Math.max(0, gib) * GIB) / 1e9;
  if (v >= 10) return `${Math.ceil(v - 1e-9)} GB`;
  const tenths = Math.max(1, Math.ceil(v * 10 - 1e-9));
  return `${tenths % 10 === 0 ? String(tenths / 10) : (tenths / 10).toFixed(1)} GB`;
}

/** Decimal GB at the precision of `gb` (0.01 below 10 GB, 0.1 from 10 GB), rounded up or down. */
function gbAt(gib: number, dir: "up" | "down"): number {
  const v = (gib * GIB) / 1e9;
  const unit = v >= 10 ? 0.1 : 0.01;
  const n = dir === "up" ? Math.ceil(v / unit - 1e-9) : Math.floor(v / unit + 1e-9);
  return n * unit;
}

function gbText(v: number): string {
  return `${v >= 10 ? v.toFixed(1) : v.toFixed(2)} GB`;
}

/**
 * A refusal's "needs" and "leaves" (or "at most") pair: the need rounded up, the room rounded down,
 * so the printed room is always below the printed need, as the unrounded numbers that refused it
 * are (a release-candidate build printed "leaves 14.3 GB" against "needs about 14.3 GB"). When both land on one display
 * step, the room shows one step lower.
 */
function refusalPair(needGib: number, roomGib: number): { need: string; room: string } {
  const need = gbAt(needGib, "up");
  let room = gbAt(Math.max(0, roomGib), "down");
  if (room >= need - 1e-9) room = Math.max(0, need - (need >= 10 ? 0.1 : 0.01));
  return { need: gbText(need), room: gbText(room) };
}

function minimumSetting(m: LocalMinimumConfig): string {
  const reqs = m.slots === 1 ? "1 request" : `${m.slots} requests`;
  const cache = m.cacheRamMib > 0 ? `a ${gb(m.cacheRamMib / 1024)} prompt cache` : "no prompt cache";
  return m.ctxTyped
    ? `With the context you asked for (${m.ctx.toLocaleString("en-US")} tokens, ${reqs} at a time, ${cache})`
    : `At its smallest usable setting (${m.ctx.toLocaleString("en-US")} tokens of context, ${reqs} at a time, ${cache})`;
}

/**
 * The refusal `serve` prints (exit 2), without the leading "[manthan] ". Says whether physical
 * memory or memory occupied by other applications is the limit, with the numbers, the smaller
 * choice that fits (exact command), and the advanced override only when it would start the model.
 */
export function localMemoryRefusal(opts: {
  displayName: string;
  quant: string;
  fit: LocalMemoryFit;
  alternative: LocalMemoryAlternative | null;
  /** A typed context that is the problem: leaving out --ctx would fit now. */
  smallerCtxFits?: boolean;
  stage: "before-download" | "before-load";
  /** The user passed `--allow-tight-memory` and it still refuses: show the smaller margin and say so. */
  allowTight?: boolean;
}): string {
  const { fit } = opts;
  const underTight = opts.allowTight === true;
  const m = fit.minimum;
  const name = `${opts.displayName} (${opts.quant})`;
  // The room the refusal compares against: the need is printed rounded up, the room rounded down.
  const room =
    fit.verdict === "too_large"
      ? underTight && fit.tightRefusal === "physical"
        ? fit.hardLimitGb
        : fit.macBudgetGb
      : underTight
        ? (fit.tightFreeBudgetGb ?? 0)
        : (fit.freeBudgetGb ?? 0);
  const pair = refusalPair(m.requiredGb, room);
  const needs = `${minimumSetting(m)} it needs about ${pair.need}, including about ${gb(m.loadPeakGb)} used only while it loads.`;
  const lines: string[] = [];
  if (fit.verdict === "too_large") {
    lines.push(`${name} does not fit in the memory of this Mac, even with nothing else running.`);
    lines.push(`  ${needs}`);
    lines.push(
      underTight && fit.tightRefusal === "physical"
        ? `  Even with --allow-tight-memory this Mac (${Math.round(fit.ramGb)} GB) can give a model at most about ${pair.room}; Manthan always keeps ${gb(fit.hardFloorGb)} for macOS. Closing apps will not help.`
        : `  This Mac (${Math.round(fit.ramGb)} GB) can give a model at most about ${pair.room}; the rest stays with macOS. Closing apps will not help.`,
    );
    if (underTight && fit.tightRefusal === "occupied") {
      const tight = refusalPair(m.requiredGb, fit.tightFreeBudgetGb ?? 0);
      lines.push(
        `  With --allow-tight-memory: free now ${gb(fit.availableGb ?? 0)}; Manthan keeps ${gb(fit.tightLiveMarginGb)} of that for macOS, which leaves ${tight.room}. --allow-tight-memory does not start it either.`,
      );
    }
  } else if (underTight) {
    lines.push(`${name} needs more memory than is free right now, even with --allow-tight-memory: other applications are using it.`);
    lines.push(`  ${needs}`);
    lines.push(
      `  Free now: ${gb(fit.availableGb ?? 0)}. With --allow-tight-memory Manthan keeps ${gb(fit.tightLiveMarginGb)} of that for macOS (normally ${gb(fit.liveMarginGb)}), which leaves ${pair.room} for the model.`,
    );
    lines.push(
      `  --allow-tight-memory does not start it either: close apps to free about ${localGbToFree(fit.tightToFreeGb ?? Math.max(0, m.requiredGb - (fit.tightFreeBudgetGb ?? 0)))}, then run the same command again.`,
    );
  } else {
    lines.push(`${name} needs more memory than is free right now: other applications are using it.`);
    lines.push(`  ${needs}`);
    lines.push(
      `  Free now: ${gb(fit.availableGb ?? 0)}. Manthan keeps ${gb(fit.liveMarginGb)} of that for macOS, which leaves ${pair.room} for the model.`,
    );
    lines.push(`  It fits this Mac with fewer apps open: close apps to free about ${localGbToFree(fit.toFreeGb ?? 0)}, then run the same command again.`);
  }
  if (opts.smallerCtxFits) lines.push("  A smaller context fits now: leave out --ctx and Manthan picks the largest context that fits.");
  const alt = opts.alternative;
  if (alt) {
    const what = alt.sameModel ? "A smaller build of the same model" : `A smaller model, ${alt.displayName}`;
    const when = alt.verdict === "fits_now" ? "fits now" : "fits after closing apps";
    lines.push(`  ${what} ${when} (about ${gb(alt.requiredGb)}): ${localServeCommand(alt.id, alt.quant)}`);
  }
  if (fit.tightAllowed) {
    lines.push(
      "  Advanced: if you know this estimate is too cautious for your Mac, add --allow-tight-memory. It keeps a smaller safety margin; the Mac may slow down or swap.",
    );
  }
  lines.push(opts.stage === "before-download" ? "  Nothing was downloaded or loaded." : "  The model was not loaded.");
  return lines.join("\n");
}

/** The warning `serve` prints when it starts a model under `--allow-tight-memory`. */
export function localMemoryTightWarning(opts: { displayName: string; quant: string; fit: LocalMemoryFit }): string {
  const { fit } = opts;
  const why =
    fit.verdict === "too_large"
      ? `more than this Mac (${Math.round(fit.ramGb)} GB) normally gives a model`
      : `more than the ${gb(fit.freeBudgetGb ?? 0)} Manthan normally leaves free now`;
  return (
    `[manthan] Warning: starting ${opts.displayName} (${opts.quant}) with --allow-tight-memory. It needs about ${gb(fit.minimum.requiredGb)}, ${why}. ` +
    "macOS may compress memory or swap, and this Mac and the model may become slow. Close other apps, or stop with Ctrl+C."
  );
}

/** Plain words for a verdict (`models`, `doctor`). */
export const LOCAL_MEMORY_VERDICT_TEXT: Readonly<Record<LocalMemoryVerdict, string>> = {
  fits_now: "fits now",
  close_apps: "fits after closing apps",
  too_large: "does not fit this Mac",
};
