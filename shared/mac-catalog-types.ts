/**
 * Mac catalog contract (llama.cpp GGUF only). Shared by recipes (Lane A),
 * the recommendation engine and CLI (Lane B) and the UI surfaces (Lane C).
 *
 * Data lives in `shared/mac-catalog.ts` (Lane A). This file only defines shapes.
 * Customer surfaces never name an engine: a user picks a model, Manthan picks the build.
 */

/** Mac memory tiers the catalog plans for (GB of unified memory). */
export const MAC_MEMORY_TIERS_GB = [8, 16, 18, 24, 32, 36, 48, 64] as const;
export type MacMemoryTierGb = (typeof MAC_MEMORY_TIERS_GB)[number];

export type MacModelCategory =
  | "chat"
  | "coding"
  | "reasoning"
  | "tool_calling"
  | "long_context"
  | "lightweight"
  | "structured_output";

/**
 * Lifecycle on Mac.
 * - recommended: listed and eligible for recommendations.
 * - available: listed, not proactively recommended.
 * - hidden: not listed; still runs when named explicitly (existing users).
 * - internal: not listed; maintainer testing only.
 */
export type MacLifecycle = "recommended" | "available" | "hidden" | "internal";

/**
 * Evidence level for Mac behaviour. Never upgrade without a recorded run.
 * - measured_on_mac: a real Mac run is recorded (cite it in `evidence`).
 * - static_checked: artifact, checksum, template and parser checks only.
 * - not_tested_on_mac: recipe exists; no Mac run recorded.
 */
export type MacValidation = "measured_on_mac" | "static_checked" | "not_tested_on_mac";

/**
 * Runtime a recorded Mac run used. Macs run llama.cpp; `mlx` records are historical (MLX is
 * not offered) and never count as "Tested on a Mac".
 */
export type MacRunRuntime = "llamacpp" | "mlx";

/**
 * One recorded run of a model on a Mac (speed or test evidence).
 *
 * Every record names its runtime, quantization, model revision, context and hardware.
 * `null` means the source did not record that value (said so in `note`); it is never
 * guessed. A record with `decodeTokS` must carry quant, context and hardware.
 * Only a Manthan `llamacpp` record (kind other than `published_third_party`) can make an
 * entry or build `measured_on_mac`.
 */
export type MacRunRecord = {
  runtime: MacRunRuntime;
  /**
   * - production_jobs: successful Manthan jobs on a customer or team Mac.
   * - benchmark: a Manthan measurement with a logged command.
   * - published_third_party: someone else's published number (context only, never a Manthan run).
   */
  kind: "production_jobs" | "benchmark" | "published_third_party";
  /** Quant label as published (matches MacGgufBuild.quant for llama.cpp), or the MLX pack's bits. */
  quant: string | null;
  /** Upstream commit of the weights used, or null when the source did not record it. */
  modelRevision: string | null;
  /** n_ctx of the run, or null when not recorded. */
  ctx: number | null;
  /** Chip and memory, e.g. "M1 Pro 14-core GPU, 32 GB", or null when not recorded. */
  hardware: string | null;
  /** Measured decode tok/s (median), when the record is a speed measurement. */
  decodeTokS?: number | null;
  /** Successful jobs, for production_jobs records. */
  jobs?: number | null;
  /** Date or period of the run (ISO date or "YYYY-MM-DD..YYYY-MM-DD"). */
  date: string | null;
  /** Where the record lives (doc path and section, log, results file). */
  source: string;
  note?: string;
};

/** One downloadable GGUF build of a model. */
export type MacGgufBuild = {
  /** Quant label as published, e.g. "Q4_K_M", "UD-IQ4_XS", "Q8_0". */
  quant: string;
  hfRepo: string;
  /** Exact upstream commit SHA. Never "main". */
  revision: string;
  /** File name in the repo (first shard when split). */
  file: string;
  /** Additional shard files, if split. */
  extraFiles?: string[];
  /** Total bytes of all files, from upstream LFS metadata. */
  sizeBytes: number;
  /** sha256 of `file` from upstream LFS metadata. */
  sha256: string;
  /**
   * Agent preset ids (MODEL_PRESETS keys, including legacy variant ids such as
   * `*-iq3`) that download exactly this build. Optional.
   */
  presetIds?: string[];
  /** Evidence level for this build alone (an entry run may cover only one build). */
  validation?: MacValidation;
};

/** Per-tier plan computed by research method (estimates unless marked). */
export type MacTierPlan = {
  tierGb: MacMemoryTierGb;
  /** Which build to use on this tier (matches MacGgufBuild.quant). */
  quant: string;
  verdict: "recommended" | "minimum" | "not_suitable";
  /**
   * Configured context: the largest ladder step whose KV cache fits with the reserve,
   * capped at the tier's practical ceiling (`macPracticalCtxCap`), never the model max
   * just because the architecture allows it.
   */
  ctx: number;
  /** Estimated decode tok/s range across chips at this tier, or null if unknown. */
  estDecodeTokS?: [number, number] | null;
};

export type MacCatalogEntry = {
  /** Stable model id (matches fleet catalog / agent preset id). */
  id: string;
  displayName: string;
  family: string;
  developer: string;
  /** SPDX id or short license name. */
  license: string;
  /** One line on commercial-use limits, or null when none. */
  licenseNote: string | null;
  categories: MacModelCategory[];
  /** Primary category used for grouping and default sort. */
  primaryCategory: MacModelCategory;
  lifecycle: MacLifecycle;
  validation: MacValidation;
  /** Where `validation` comes from (file path, log, report section). */
  evidence: string;
  /**
   * Recorded Mac runs (structured evidence). `validation` is `measured_on_mac` exactly when
   * one of these is a Manthan llama.cpp run. MLX-era and third-party records are kept,
   * labelled by `runtime` and `kind`, and never shown as llama.cpp measurements.
   */
  runs?: MacRunRecord[];
  /** llama.cpp architecture name, verified present at the pinned llama.cpp commit. */
  llamaArch: string;
  nativeContext: number;
  supportsTools: boolean;
  supportsReasoning: boolean;
  /** One plain-language line for customers. No engine names. */
  summary: string;
  /** Known limitations, plain language. */
  limitations: string[];
  builds: MacGgufBuild[];
  tiers: MacTierPlan[];
  /**
   * Optional fields (Lane A additions; never required by consumers).
   */
  /** Reason the entry is hidden/internal or not recommended for a use. */
  lifecycleReason?: string;
  /** Lower sorts first inside the catalog (default picks get small numbers). */
  rank?: number;
  /** Architecture facts for the memory model (`shared/mac-memory-model.ts`). */
  memory?: {
    kvBytesPerToken: number;
    fixedStateGb?: number;
    activeParamsB: number;
    totalParamsB?: number;
    hybridLinear?: boolean;
    /** Decode estimate multiplier (<= 1) for non-bandwidth-bound Metal kernels. Estimate. */
    decodeDerate?: number;
    /** Preferred llama.cpp KV type on Metal when it keeps the context (`MacArchFacts.metalKvType`). */
    metalKvType?: "f16";
    /** `fixedStateGb` is sliding-window KV and follows the KV type (`MacArchFacts.fixedStateIsKv`). */
    fixedStateIsKv?: boolean;
    /** Per-model compute buffer: base GiB plus bytes per token of one slot's context (`MacArchFacts`). */
    computeBaseGib?: number;
    computeBytesPerSlotCtxToken?: number;
  };
  /**
   * Bundled llama.cpp runtime id this model needs (a key of the agent llama-runtime manifest).
   * Omitted means the default runtime. The binary ships every runtime the catalog references;
   * the user never chooses or sees it.
   */
  llamaRuntime?: string;
  /** Use case the static tier plan was computed for. */
  tierUseCase?: "coding" | "chat" | "long";
  /**
   * Smallest context (tokens) the model is usable at, when it is larger than the general floor
   * (8,192, `LOCAL_MEMORY_CALIBRATION.minUsableCtx`). A local serve never plans a smaller context,
   * and refuses when even this does not fit the memory available (shared/local-serve-memory.ts).
   */
  minUsableContext?: number;
};
