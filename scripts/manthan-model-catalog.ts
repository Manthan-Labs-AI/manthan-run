/**
 * Fetch / cache the cloud model product catalog and render `manthan models`.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import {
  MODEL_CATALOG_CACHE_SCHEMA,
  formatCtxTokens,
  formatParamsLabel,
  normalizeModelProduct,
  productDisplayName,
  type ModelCatalogWireModel,
  type ModelCatalogWireResponse,
  type ModelProductMeta,
} from "../shared/model-product";
import {
  fitRank,
  localViewsForModels,
  type MacModelLocalView,
} from "../shared/mac-model-local";
import { getFleetModelRecipe } from "../shared/model-recipes";
import { manthanStateDir } from "../shared/state-dir";

export const MODEL_CATALOG_CACHE_PATH =
  process.env.MANTHAN_MODEL_CATALOG_CACHE?.trim() ||
  join(manthanStateDir(), "model-catalog-cache.json");

type CacheFile = {
  schema: number;
  fetchedAt: number;
  version: string;
  updatedAt: number;
  models: ModelCatalogWireModel[];
};

export type CatalogFetchResult = {
  models: ModelCatalogWireModel[];
  version: string;
  updatedAt: number;
  source: "network" | "cache" | "none";
  stale: boolean;
};

function readCache(path = MODEL_CATALOG_CACHE_PATH): CacheFile | null {
  try {
    if (!existsSync(path)) return null;
    const raw = JSON.parse(readFileSync(path, "utf8")) as CacheFile;
    if (raw.schema !== MODEL_CATALOG_CACHE_SCHEMA) return null;
    if (!Array.isArray(raw.models)) return null;
    return raw;
  } catch {
    return null;
  }
}

function writeCache(file: CacheFile, path = MODEL_CATALOG_CACHE_PATH): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify(file, null, 2) + "\n", "utf8");
}

function normalizeWire(data: unknown): ModelCatalogWireResponse | null {
  if (!data || typeof data !== "object") return null;
  const o = data as Record<string, unknown>;
  if (!Array.isArray(o.models)) return null;
  const models: ModelCatalogWireModel[] = [];
  for (const m of o.models) {
    if (!m || typeof m !== "object") continue;
    const row = m as Record<string, unknown>;
    const id = typeof row.id === "string" ? row.id.trim() : "";
    if (!id) continue;
    const label =
      typeof row.label === "string" && row.label.trim()
        ? row.label.trim()
        : id;
    models.push({
      id,
      label,
      sortOrder:
        typeof row.sortOrder === "number" && Number.isFinite(row.sortOrder)
          ? row.sortOrder
          : 100,
      machineClasses: Array.isArray(row.machineClasses)
        ? (row.machineClasses as ModelCatalogWireModel["machineClasses"])
        : [],
      runtimes: Array.isArray(row.runtimes)
        ? (row.runtimes as ModelCatalogWireModel["runtimes"])
        : [],
      product: normalizeModelProduct(row.product),
    });
  }
  return {
    version: typeof o.version === "string" ? o.version : `v1-${Date.now()}`,
    updatedAt:
      typeof o.updatedAt === "number" && Number.isFinite(o.updatedAt)
        ? o.updatedAt
        : Date.now(),
    models,
  };
}

/**
 * Always try the API when reachable. Cache is offline fallback only
 * (and ETag/304 avoids re-downloading an unchanged body).
 */
export async function fetchModelCatalog(opts: {
  apiHost: string;
  cachePath?: string;
  fetchImpl?: typeof fetch;
}): Promise<CatalogFetchResult> {
  const cachePath = opts.cachePath || MODEL_CATALOG_CACHE_PATH;
  const cached = readCache(cachePath);
  const now = Date.now();

  const host = opts.apiHost
    .trim()
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "");
  const url = `https://${host}/v1/manthan/model-catalog`;
  const headers: Record<string, string> = { Accept: "application/json" };
  if (cached?.version) headers["If-None-Match"] = `"${cached.version}"`;

  try {
    const fetchFn = opts.fetchImpl || fetch;
    const res = await fetchFn(url, {
      headers,
      signal: AbortSignal.timeout(8_000),
    });
    if (res.status === 304 && cached) {
      const next = { ...cached, fetchedAt: now };
      writeCache(next, cachePath);
      return {
        models: cached.models,
        version: cached.version,
        updatedAt: cached.updatedAt,
        source: "network",
        stale: false,
      };
    }
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const wire = normalizeWire(await res.json());
    if (!wire) throw new Error("invalid catalog payload");
    writeCache(
      {
        schema: MODEL_CATALOG_CACHE_SCHEMA,
        fetchedAt: now,
        version: wire.version,
        updatedAt: wire.updatedAt,
        models: wire.models,
      },
      cachePath,
    );
    return {
      models: wire.models,
      version: wire.version,
      updatedAt: wire.updatedAt,
      source: "network",
      stale: false,
    };
  } catch {
    if (cached) {
      return {
        models: cached.models,
        version: cached.version,
        updatedAt: cached.updatedAt,
        source: "cache",
        stale: true,
      };
    }
    return {
      models: [],
      version: "",
      updatedAt: 0,
      source: "none",
      stale: true,
    };
  }
}

export type MergedModelCard = {
  id: string;
  local: MacModelLocalView;
  product: ModelProductMeta | null;
  label: string;
  cloudKnown: boolean;
};

export function mergeCatalogWithLocal(opts: {
  localModelIds: string[];
  cloudModels: ModelCatalogWireModel[];
  ramTotalGb: number;
  ramFreeGb?: number;
  /** When true, include unavailable fits. */
  all?: boolean;
}): MergedModelCard[] {
  const byId = new Map(opts.cloudModels.map((m) => [m.id, m] as const));
  const locals = localViewsForModels({
    modelIds: opts.localModelIds,
    ramTotalGb: opts.ramTotalGb,
    ramFreeGb: opts.ramFreeGb,
    includeUnavailable: opts.all === true,
    includeTight: true,
  });

  const cards: MergedModelCard[] = locals.map((local) => {
    const cloud = byId.get(local.id);
    const product = cloud ? cloud.product : null;
    const recipeLabel = getFleetModelRecipe(local.id)?.label || local.id;
    return {
      id: local.id,
      local,
      product,
      label: product
        ? productDisplayName(product, cloud?.label || recipeLabel)
        : recipeLabel,
      cloudKnown: !!cloud,
    };
  });

  cards.sort((a, b) => {
    const fr = fitRank(a.local.fit) - fitRank(b.local.fit);
    if (fr !== 0) return fr;
    const ap = a.product?.recommendationPriority;
    const bp = b.product?.recommendationPriority;
    const aPri = typeof ap === "number" ? ap : 500;
    const bPri = typeof bp === "number" ? bp : 500;
    if (a.product?.featured !== b.product?.featured) {
      return a.product?.featured ? -1 : 1;
    }
    if (aPri !== bPri) return aPri - bPri;
    return b.local.weightGb - a.local.weightGb;
  });

  return cards;
}

function padLine(inner: string, width: number): string {
  if (inner.length >= width) return inner.slice(0, width);
  return inner + " ".repeat(width - inner.length);
}

function boxCard(title: string, bodyLines: string[], width = 64): string {
  const innerW = width - 2;
  const titleBit = `─ ${title} `;
  const top =
    "╭" +
    titleBit +
    "─".repeat(Math.max(0, width - 1 - titleBit.length)) +
    "╮";
  const bottom = "╰" + "─".repeat(width - 2) + "╯";
  const mid = bodyLines.map((line) => `│${padLine(" " + line, innerW)}│`);
  return [top, ...mid, bottom].join("\n");
}

function badgeLines(product: ModelProductMeta | null): string[] {
  if (!product) return ["(cloud capability metadata unavailable)"];
  const lines: string[] = [];
  if (product.featured) lines.push("★ Recommended");
  if (product.claudeTested) lines.push("✓ Claude Code tested");
  else if (product.claudeCompatible) lines.push("✓ Claude Code compatible");
  if (product.nativeTools) lines.push("✓ Native tools");
  if (product.supportsThinking) lines.push("✓ Thinking");
  if (product.supportsVision) lines.push("✓ Vision");
  if (product.lifecycle === "stable") lines.push("● Stable");
  else if (product.lifecycle === "experimental") lines.push("● Experimental");
  else if (product.lifecycle === "deprecated") lines.push("● Deprecated");
  return lines.length ? lines : ["(no capability flags set)"];
}

function bestForLine(product: ModelProductMeta | null): string | null {
  if (!product?.categories?.length) return null;
  return product.categories.join(" · ");
}

export function formatMergedModelCatalog(opts: {
  ramTotalGb: number;
  cards: MergedModelCard[];
  catalogSource: CatalogFetchResult["source"];
  catalogStale: boolean;
  showAll: boolean;
}): string {
  const lines: string[] = [];
  lines.push(`This Mac  ${opts.ramTotalGb.toFixed(0)} GB`);
  if (opts.catalogSource === "network") {
    lines.push("Catalog  live");
  } else if (opts.catalogSource === "cache") {
    lines.push(
      opts.catalogStale
        ? "Catalog  cached (offline / unreachable)"
        : "Catalog  cached",
    );
  } else {
    lines.push("Catalog  unavailable (local fit only)");
  }
  if (!opts.showAll) {
    lines.push("Showing models that fit this laptop. Use --all for the full list.");
  }
  lines.push("");

  if (!opts.cards.length) {
    lines.push(
      "No models fit this Mac's memory right now. Free RAM or use `manthan models --all`.",
    );
    return lines.join("\n");
  }

  for (const card of opts.cards) {
    const body: string[] = [];
    body.push(card.id);
    body.push("");
    for (const b of badgeLines(card.product)) body.push(b);
    body.push("");

    const arch = card.product ? formatParamsLabel(card.product) : null;
    if (arch) body.push(`Architecture  ${arch}`);
    else if (card.local.weightGb > 0) {
      body.push(`Weights       ~${card.local.weightGb.toFixed(1)} GB`);
    }

    body.push(
      `Context       ${formatCtxTokens(card.local.recommendedCtx)} recommended for your laptop`,
    );
    body.push(`Memory fit    ${card.local.memoryFitLabel}`);
    body.push(`Runtime       ${card.local.runtimeLabel}`);
    if (card.local.fullMetal) {
      body.push(
        `KV            ${card.local.cacheTypeK}/${card.local.cacheTypeV}`,
      );
    }

    const best = bestForLine(card.product);
    if (best) {
      body.push("");
      body.push(`Best for      ${best}`);
    }

    lines.push(boxCard(card.label, body));
    lines.push("");
  }

  lines.push("manthan run");
  lines.push("manthan run --model <id>");
  return lines.join("\n");
}
