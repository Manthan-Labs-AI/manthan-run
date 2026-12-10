/**
 * Product metadata for a model catalog entry (lifecycle, limits and their basis).
 *
 * A connected service may store and serve these fields. The local binary caches them and
 * merges with the Metal planner for machine-specific fit. Do not put
 * per-laptop recommended context or RAM fit here.
 */

export const MODEL_LIFECYCLES = [
  "stable",
  "experimental",
  "deprecated",
] as const;
export type ModelLifecycle = (typeof MODEL_LIFECYCLES)[number];

export const MODEL_ARCHITECTURE_TYPES = ["dense", "moe"] as const;
export type ModelArchitectureType = (typeof MODEL_ARCHITECTURE_TYPES)[number];

/** Product / capability fields managed in /admin/models. */
export type ModelProductMeta = {
  displayName?: string;
  family?: string;
  aliases?: string[];
  architectureType?: ModelArchitectureType;
  totalParamsB?: number;
  activeParamsB?: number;
  categories?: string[];
  claudeCompatible?: boolean;
  claudeTested?: boolean;
  nativeTools?: boolean;
  supportsThinking?: boolean;
  defaultThinking?: boolean;
  supportsVision?: boolean;
  lifecycle?: ModelLifecycle;
  /** Native / marketed max context (tokens). Not a per-machine recommendation. */
  maxContext?: number;
  featured?: boolean;
  recommendationPriority?: number;
  description?: string;
};

/** PATCH shape: `null` (or empty string / []) clears a previously set field. */
export type ModelProductPatch = {
  [K in keyof ModelProductMeta]?: ModelProductMeta[K] | null;
};

const PRODUCT_KEYS = [
  "displayName",
  "family",
  "aliases",
  "architectureType",
  "totalParamsB",
  "activeParamsB",
  "categories",
  "claudeCompatible",
  "claudeTested",
  "nativeTools",
  "supportsThinking",
  "defaultThinking",
  "supportsVision",
  "lifecycle",
  "maxContext",
  "featured",
  "recommendationPriority",
  "description",
] as const satisfies readonly (keyof ModelProductMeta)[];

/** True when a PATCH value means "remove this field". */
export function isProductClearValue(v: unknown): boolean {
  if (v === null) return true;
  if (typeof v === "string" && !v.trim()) return true;
  if (Array.isArray(v) && v.length === 0) return true;
  return false;
}

export type ModelCatalogWireModel = {
  id: string;
  label: string;
  sortOrder: number;
  machineClasses: Array<"g4" | "byo-mac" | "byo-phone">;
  runtimes: Array<"sglang" | "vllm" | "llamacpp" | "mlx">;
  product: ModelProductMeta;
  /**
   * CAT-07: the recipe's limits with their basis. `product.maxContext` is the native /
   * marketed window, never a certified one. Optional: older servers do not send it.
   */
  limits?: {
    nativeContextTokens: number | null;
    configuredContextTokens: number | null;
    configuredMaxOutputTokens: number | null;
    certifiedContextTokens: number | null;
    basis: "certified" | "configured" | "native" | "unknown";
    pendingCertification: boolean;
  };
  /** Input the model reads (shared/model-modalities.ts). Optional: older servers do not send it. */
  inputModalities?: Array<"text" | "image" | "file" | "audio" | "video">;
};

export type ModelCatalogWireResponse = {
  version: string;
  updatedAt: number;
  models: ModelCatalogWireModel[];
};

export const MODEL_CATALOG_CACHE_SCHEMA = 1 as const;

function asBool(v: unknown): boolean | undefined {
  if (typeof v === "boolean") return v;
  if (v === 1 || v === "1" || v === "true") return true;
  if (v === 0 || v === "0" || v === "false") return false;
  return undefined;
}

function asNum(v: unknown): number | undefined {
  if (typeof v === "number" && Number.isFinite(v)) return v;
  if (typeof v === "string" && v.trim()) {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return undefined;
}

function asStr(v: unknown): string | undefined {
  if (typeof v !== "string") return undefined;
  const t = v.trim();
  return t || undefined;
}

function asStrList(v: unknown): string[] | undefined {
  if (!Array.isArray(v)) return undefined;
  const out = v
    .map((x) => (typeof x === "string" ? x.trim() : ""))
    .filter(Boolean);
  return out.length ? out : undefined;
}

export function emptyModelProduct(): ModelProductMeta {
  return {};
}

/** Normalize unknown JSON into a typed product object (drops junk keys). */
export function normalizeModelProduct(raw: unknown): ModelProductMeta {
  if (!raw || typeof raw !== "object") return emptyModelProduct();
  const o = raw as Record<string, unknown>;
  const out: ModelProductMeta = {};

  const displayName = asStr(o.displayName);
  if (displayName) out.displayName = displayName;
  const family = asStr(o.family);
  if (family) out.family = family;

  const aliases = asStrList(o.aliases);
  if (aliases) out.aliases = aliases;

  const arch = asStr(o.architectureType)?.toLowerCase();
  if (arch === "dense" || arch === "moe") out.architectureType = arch;

  const totalParamsB = asNum(o.totalParamsB);
  if (totalParamsB != null) out.totalParamsB = totalParamsB;
  const activeParamsB = asNum(o.activeParamsB);
  if (activeParamsB != null) out.activeParamsB = activeParamsB;

  const categories = asStrList(o.categories);
  if (categories) out.categories = categories;

  for (const key of [
    "claudeCompatible",
    "claudeTested",
    "nativeTools",
    "supportsThinking",
    "defaultThinking",
    "supportsVision",
    "featured",
  ] as const) {
    const b = asBool(o[key]);
    if (b !== undefined) out[key] = b;
  }

  const lifecycle = asStr(o.lifecycle)?.toLowerCase();
  if (
    lifecycle === "stable" ||
    lifecycle === "experimental" ||
    lifecycle === "deprecated"
  ) {
    out.lifecycle = lifecycle;
  }

  const maxContext = asNum(o.maxContext);
  if (maxContext != null && maxContext > 0) {
    out.maxContext = Math.floor(maxContext);
  }

  const recommendationPriority = asNum(o.recommendationPriority);
  if (recommendationPriority != null) {
    out.recommendationPriority = recommendationPriority;
  }

  const description = asStr(o.description);
  if (description) out.description = description;

  return out;
}

/**
 * Merge patch onto base.
 * - Missing keys leave base unchanged.
 * - `null`, `""`, or `[]` clears that field.
 * - Other values are normalized and applied.
 */
export function mergeModelProduct(
  base: ModelProductMeta,
  patch: unknown,
): ModelProductMeta {
  if (!patch || typeof patch !== "object" || Array.isArray(patch)) {
    return normalizeModelProduct(base);
  }
  const raw = patch as Record<string, unknown>;
  const out: ModelProductMeta = { ...normalizeModelProduct(base) };
  for (const key of PRODUCT_KEYS) {
    if (!Object.prototype.hasOwnProperty.call(raw, key)) continue;
    const v = raw[key];
    if (isProductClearValue(v)) {
      delete out[key];
      continue;
    }
    const single = normalizeModelProduct({ [key]: v });
    if (Object.prototype.hasOwnProperty.call(single, key)) {
      (out as Record<string, unknown>)[key] =
        single[key as keyof ModelProductMeta];
    }
    // Invalid non-clear values (e.g. lifecycle: "nope") are ignored.
  }
  return normalizeModelProduct(out);
}

export function productDisplayName(
  product: ModelProductMeta | null | undefined,
  fallbackLabel: string,
): string {
  return product?.displayName?.trim() || fallbackLabel;
}

export function formatParamsLabel(product: ModelProductMeta): string | null {
  const total = product.totalParamsB;
  if (total == null || !Number.isFinite(total)) return null;
  const arch =
    product.architectureType === "moe"
      ? "MoE"
      : product.architectureType === "dense"
        ? "dense"
        : "";
  const totalTxt = Number.isInteger(total) ? `${total}B` : `${total}B`;
  const active =
    product.activeParamsB != null && Number.isFinite(product.activeParamsB)
      ? ` · ~${Number.isInteger(product.activeParamsB) ? product.activeParamsB : product.activeParamsB}B active`
      : "";
  if (arch) return `${totalTxt} ${arch}${active}`;
  return `${totalTxt}${active}`;
}

export function formatCtxTokens(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return "?";
  if (n >= 1024) {
    const k = n / 1024;
    return Number.isInteger(k) ? `${k}K` : `${k.toFixed(1)}K`;
  }
  return String(Math.floor(n));
}
