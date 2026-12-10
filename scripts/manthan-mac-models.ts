/**
 * `manthan models` and the `manthan run` picker: the customer-visible Mac
 * catalog, ranked for this Mac by the recommendation engine.
 *
 * Customer words only: a model, how well it fits, the download size, the
 * context and an estimated speed. Never an engine, a file format or a GPU API.
 * Configured, estimated and measured values stay labelled ("est.", "measured").
 * The public build lists no estimated speed (`estimates: false`): a formula range for a model
 * never run on this Mac reads like a measurement. Measured speeds are always shown.
 */
import { trustedApiOrigin } from "./manthan-account";
import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { getMacCatalogEntry, macPresetIdForBuild } from "../shared/mac-catalog";
import type { MacCatalogEntry, MacModelCategory } from "../shared/mac-catalog-types";
import type { MacHardwareFacts } from "../shared/mac-hardware";
import { MAC_CATEGORY_LABEL, MAC_CATEGORY_ORDER, isCustomerMacLifecycle } from "../shared/mac-catalog-view";
import type { LocalMemoryVerdict } from "../shared/local-serve-memory";
import { localGbToFree, shellArg } from "../shared/local-serve-memory";
import {
  recommendMacModels,
  shortCtx,
  useCaseForCategory,
  type MacFacts,
  type MacRecommendation,
  type MacVerdict,
} from "../shared/mac-recommend";

export const MAC_VERDICT_TEXT: Record<MacVerdict, string> = {
  recommended: "Recommended",
  minimum: "Minimum",
  not_suitable: "Not suitable",
};

export type MacModelListRow = {
  entry: MacCatalogEntry;
  rec: MacRecommendation;
  /** Picker number (1-based). null for rows that cannot run here. */
  number: number | null;
  /** A build of this model is already on disk (catalog build or an older file). */
  downloaded: boolean;
  /** Context `manthan run` will use by default. */
  runCtx: number;
  /** Local mode: does the build `serve <id>` picks fit the memory now (the policy `serve` enforces)? */
  memory?: MacModelMemoryStatus | null;
};

/**
 * The local memory policy's answer for the build the row shows (GiB): the build already downloaded
 * when there is one, else the build `serve <id>` would start.
 */
export type MacModelMemoryStatus = {
  verdict: LocalMemoryVerdict;
  quant: string;
  /** That build's download size, bytes (the row's size; never another build's). */
  sizeBytes?: number;
  /** A downloaded build other than the one a plain `serve <id>` starts: start it with `--quant <quant>`. */
  notDefault?: boolean;
  /** Peak of the smallest usable configuration, load peak included. */
  needGb: number;
  /** What a model may use now (free memory less the margin); null when unknown. */
  freeForModelGb: number | null;
  /** What a model may use on this Mac with nothing else running. */
  macBudgetGb: number;
  /** close_apps: memory to free first. */
  toFreeGb: number | null;
  /** A smaller build of the same model that fits better (the `--quant` a refusal suggests). */
  smallerBuild?: { quant: string; verdict: LocalMemoryVerdict } | null;
};

/** Doctor's words for a memory verdict. */
export const DOCTOR_MEMORY_TEXT: Readonly<Record<LocalMemoryVerdict, string>> = {
  fits_now: "fits_now",
  close_apps: "fits_after_closing_apps",
  too_large: "does_not_fit_this_mac",
};

/** Decimal GB of a GiB amount, rounded up to a whole GB (at least 1). */
function wholeGb(gib: number): number {
  return Math.max(1, Math.ceil((gib * 1024 ** 3) / 1e9));
}

/** The one-line reason a memory verdict gives in `models` (null when it fits now). */
export function memoryReasonText(m: MacModelMemoryStatus): string | null {
  const alt = m.smallerBuild
    ? `; --quant ${shellArg(m.smallerBuild.quant)} ${m.smallerBuild.verdict === "fits_now" ? "fits now" : "fits after closing apps"}`
    : "";
  if (m.verdict === "too_large") return `${m.quant} does not fit in this Mac's memory, even with nothing else running (needs about ${wholeGb(m.needGb)} GB)${alt}`;
  // A downloaded build that a plain `serve <id>` would not start: name it, and how to start it.
  const which = m.notDefault ? `${m.quant} (downloaded, start it with --quant ${shellArg(m.quant)}) ` : "";
  if (m.verdict === "close_apps") return `${which}fits after closing apps: free about ${localGbToFree(m.toFreeGb ?? 0)} first${alt}`;
  return null;
}

export type MacModelList = {
  groups: Array<{ category: MacModelCategory; label: string; rows: MacModelListRow[] }>;
  /** Picker order (numbered rows only). */
  choices: MacModelListRow[];
};

/**
 * Customer-visible entries. `enabledIds` is the org's enabled-model list
 * (null when offline or signed out: local catalog only). `isHidden` drops deferred ids.
 */
export function visibleMacEntries(opts: {
  catalog: readonly MacCatalogEntry[];
  enabledIds: ReadonlySet<string> | null;
  isHidden?: (id: string) => boolean;
}): MacCatalogEntry[] {
  return opts.catalog.filter(
    (e) =>
      isCustomerMacLifecycle(e.lifecycle) &&
      !(opts.isHidden?.(e.id) ?? false) &&
      (opts.enabledIds == null || opts.enabledIds.has(e.id)),
  );
}

export function buildMacModelList(opts: {
  entries: readonly MacCatalogEntry[];
  facts: MacFacts;
  /** Ids with any build (or older file) already on disk. */
  downloadedIds?: ReadonlySet<string>;
  /** Default run context per id (falls back to the engine context). */
  runCtxFor?: (entry: MacCatalogEntry, rec: MacRecommendation) => number;
  /**
   * Local mode: the memory policy `serve` enforces, per entry. When given, it (not the free-memory
   * rule of the recommendation) decides the live part of the verdict, so `models`, `doctor` and
   * `serve` agree: does not fit this Mac is "Not suitable", fits after closing apps is at most "Minimum".
   */
  memoryFor?: (entry: MacCatalogEntry, rec: MacRecommendation) => MacModelMemoryStatus | null;
}): MacModelList {
  const byCat = new Map<MacModelCategory, MacModelListRow[]>();
  // With the memory policy, the recommendation does not also judge the free memory.
  const recFacts: MacFacts = opts.memoryFor ? { ...opts.facts, availableGb: null } : opts.facts;
  for (const entry of opts.entries) {
    const [first] = recommendMacModels({
      entries: [entry],
      facts: recFacts,
      useCase: useCaseForCategory(entry.primaryCategory),
    });
    let rec = first!;
    const memory = opts.memoryFor?.(entry, rec) ?? null;
    const memoryReason = memory ? memoryReasonText(memory) : null;
    if (memory && memoryReason && rec.verdict !== "not_suitable") {
      const verdict: MacVerdict = memory.verdict === "too_large" ? "not_suitable" : "minimum";
      rec = { ...rec, verdict, reason: memoryReason, reasons: [memoryReason, ...rec.reasons] };
    }
    const row: MacModelListRow = {
      entry,
      rec,
      number: null,
      downloaded: rec.downloaded || !!opts.downloadedIds?.has(entry.id),
      runCtx: rec.verdict === "not_suitable" ? 0 : (opts.runCtxFor?.(entry, rec) ?? rec.ctx),
      ...(opts.memoryFor ? { memory } : {}),
    };
    const list = byCat.get(entry.primaryCategory) ?? [];
    list.push(row);
    byCat.set(entry.primaryCategory, list);
  }
  const rank: Record<MacVerdict, number> = { recommended: 2, minimum: 1, not_suitable: 0 };
  const groups: MacModelList["groups"] = [];
  const choices: MacModelListRow[] = [];
  for (const category of MAC_CATEGORY_ORDER) {
    const rows = byCat.get(category);
    if (!rows?.length) continue;
    // Verdict first, catalog order within a verdict (stable sort).
    rows.sort((a, b) => rank[b.rec.verdict] - rank[a.rec.verdict]);
    for (const r of rows) {
      if (r.rec.verdict === "not_suitable") continue;
      choices.push(r);
      r.number = choices.length;
    }
    groups.push({ category, label: MAC_CATEGORY_LABEL[category], rows });
  }
  return { groups, choices };
}

/**
 * `manthan doctor` model rows in the public build: every row of the list `manthan models` prints,
 * with the same verdict (and its reason when it is not "recommended"). Nothing else is listed, so
 * doctor never calls a model supported that `models` does not offer or rates differently.
 */
export type DoctorModelRow = {
  id: string;
  fit: MacVerdict;
  reason?: string;
  /** Local mode: the memory policy for the build `serve <id>` starts (GB are GiB, as the Mac reports RAM). */
  memory?: {
    now: string;
    quant: string;
    needGb: number;
    freeForModelGb: number | null;
    macBudgetGb: number;
    closeAppsToFreeGb?: number;
    smallerBuild?: string;
    smallerBuildNow?: string;
  };
};

export function doctorModelRows(list: MacModelList): DoctorModelRow[] {
  return list.groups.flatMap((g) =>
    g.rows.map((r) => {
      const row: DoctorModelRow = r.rec.verdict === "recommended" ? { id: r.entry.id, fit: r.rec.verdict } : { id: r.entry.id, fit: r.rec.verdict, reason: r.rec.reason };
      if (r.memory) {
        row.memory = {
          now: DOCTOR_MEMORY_TEXT[r.memory.verdict],
          quant: r.memory.quant,
          needGb: r.memory.needGb,
          freeForModelGb: r.memory.freeForModelGb,
          macBudgetGb: r.memory.macBudgetGb,
          ...(r.memory.toFreeGb != null ? { closeAppsToFreeGb: r.memory.toFreeGb } : {}),
          ...(r.memory.smallerBuild ? { smallerBuild: r.memory.smallerBuild.quant, smallerBuildNow: DOCTOR_MEMORY_TEXT[r.memory.smallerBuild.verdict] } : {}),
        };
      }
      return row;
    }),
  );
}

export function sizeText(bytes: number | null | undefined): string {
  if (!bytes || bytes <= 0) return "";
  const gb = bytes / 1e9;
  return `${gb >= 10 ? gb.toFixed(0) : gb.toFixed(1)} GB`;
}

/** "est. 15-26 tok/s" from the formula, else the catalog estimate; "" when unknown. */
export function speedText(rec: MacRecommendation): string {
  const r = rec.estimated.decodeTokS ?? rec.configured.estDecodeTokS;
  if (!r) return "";
  const lo = Math.round(r[0]);
  const hi = Math.round(r[1]);
  return lo === hi ? `est. ${lo} tok/s` : `est. ${lo}-${hi} tok/s`;
}

export function measuredText(rec: MacRecommendation): string {
  return rec.measured.decodeTokS != null ? `measured ${rec.measured.decodeTokS.toFixed(1)} tok/s` : "";
}

export function macHeaderLines(facts: MacFacts & { chipBrand?: string | null }): string[] {
  const chip = facts.chipBrand?.trim() ? `${facts.chipBrand.trim()}, ` : "";
  const lines = [`This Mac  ${chip}${Math.round(facts.ramGb)} GB`];
  if (facts.pressure === "critical") {
    lines.push("Memory pressure is high right now. Close apps before starting a model.");
  } else if (facts.pressure === "warn") {
    lines.push("Memory pressure is elevated right now. Fits below account for it.");
  }
  return lines;
}

/** The listing shared by `manthan models` and the `manthan run` picker. */
export function formatMacModelList(opts: {
  list: MacModelList;
  facts: MacFacts & { chipBrand?: string | null };
  /** One line, e.g. "Offline: showing the built-in catalog." */
  note?: string | null;
  footer?: boolean;
  /** Show the formula speed estimate ("est. 15-26 tok/s"). Off in the public build. Default on. */
  estimates?: boolean;
}): string {
  const lines = macHeaderLines(opts.facts);
  if (opts.note) lines.push(opts.note);
  const allRows = opts.list.groups.flatMap((g) => g.rows);
  const nameW = Math.max(12, ...allRows.map((r) => r.entry.displayName.length));
  const verdictW = Math.max(...Object.values(MAC_VERDICT_TEXT).map((v) => v.length));
  for (const g of opts.list.groups) {
    lines.push("");
    lines.push(g.label);
    for (const r of g.rows) {
      const num = r.number != null ? String(r.number).padStart(3) : "  -";
      const name = r.entry.displayName.padEnd(nameW);
      const verdict = MAC_VERDICT_TEXT[r.rec.verdict].padEnd(verdictW);
      if (r.rec.verdict === "not_suitable") {
        lines.push(`${num}  ${name}  ${verdict}  ${r.rec.reason}`);
        continue;
      }
      // The size and the memory verdict are of one build (local mode: the build the verdict judged).
      const parts = [
        sizeText(r.memory?.sizeBytes ?? r.rec.build?.sizeBytes).padStart(6),
        r.runCtx > 0 ? `${shortCtx(r.runCtx)} context` : "",
        opts.estimates === false ? "" : speedText(r.rec),
        measuredText(r.rec),
        r.downloaded ? (r.memory?.notDefault ? `Downloaded ${r.memory.quant}` : "Downloaded") : "",
      ].filter(Boolean);
      lines.push(`${num}  ${name}  ${verdict}  ${parts.join("  ")}`);
      if (r.rec.verdict === "minimum") lines.push(`     ${" ".repeat(nameW)}  ${r.rec.reason}`);
    }
  }
  if (opts.footer !== false) {
    lines.push("");
    lines.push("manthan run");
    lines.push("manthan run --model <id>");
  }
  return lines.join("\n");
}

/** Words a customer surface must never show (engines, formats, GPU APIs). */
export const ENGINE_WORDS = /\b(llama(\.cpp)?|mlx|metal|gguf|vllm|sglang|ollama)\b/i;

export type PickerAnswer =
  | { kind: "model"; id: string; notice?: string }
  | { kind: "error"; detail: string };

/**
 * Resolve a picker answer. Enter keeps the last model, even one no longer
 * offered (the default), with a one-line notice. A typed id runs any
 * known recipe (hidden and preset-only ids still run when named).
 */
export function resolvePickerAnswer(opts: {
  answer: string;
  choices: readonly MacModelListRow[];
  lastModel?: string | null;
  isKnownModel: (id: string) => boolean;
  labelFor: (id: string) => string;
  /** Catalog entry id for a preset id (a build of an offered model counts as offered). */
  entryIdFor?: (id: string) => string | null;
}): PickerAnswer {
  const answer = opts.answer.trim();
  const last = opts.lastModel?.trim() || "";
  if (!answer) {
    if (!last || !opts.isKnownModel(last)) return { kind: "error", detail: "Pick a number." };
    const lastEntry = opts.entryIdFor?.(last) ?? last;
    const offered = opts.choices.some((c) => c.entry.id === last || c.entry.id === lastEntry);
    return offered
      ? { kind: "model", id: last }
      : {
          kind: "model",
          id: last,
          notice: `${opts.labelFor(last)} is no longer offered for new setups; it keeps working on this Mac. See \`manthan models\` for current options.`,
        };
  }
  const n = Number(answer);
  if (Number.isInteger(n) && n >= 1 && n <= opts.choices.length) {
    return { kind: "model", id: opts.choices[n - 1]!.entry.id };
  }
  const key = answer.toLowerCase();
  if (opts.choices.some((c) => c.entry.id === key) || opts.isKnownModel(key)) {
    return { kind: "model", id: key };
  }
  return { kind: "error", detail: `Unknown model: ${answer}` };
}

/** Prompt suffix: "[Qwen3 14B]" for Enter, or "" when there is no usable last model. */
export function pickerEnterHint(opts: {
  lastModel?: string | null;
  isKnownModel: (id: string) => boolean;
  labelFor: (id: string) => string;
}): string {
  const last = opts.lastModel?.trim();
  return last && opts.isKnownModel(last) ? ` [${opts.labelFor(last)}]` : "";
}

/**
 * The org's Mac models (enabled-model list, deferred ids dropped server side)
 * from `GET /v1/enterprise/manthan-node/releases` (`byoCatalog`), authorised by
 * the member API key (org.mac.read / org.mac.run). null when signed out,
 * offline or refused: callers fall back to the local catalog with a note.
 */
export async function fetchOrgMacEnablement(opts: {
  apiHost: string;
  apiKey?: string | null;
  enterpriseId?: string | null;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}): Promise<Set<string> | null> {
  const key = opts.apiKey?.trim();
  if (!key) return null;
  // The key goes only to a trusted Manthan API host over HTTPS (the same check as `manthan connect`).
  let origin: string;
  try {
    origin = trustedApiOrigin(opts.apiHost);
  } catch {
    return null;
  }
  const url = `${origin}/v1/enterprise/manthan-node/releases`;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), opts.timeoutMs ?? 4000);
  try {
    const res = await (opts.fetchImpl ?? fetch)(url, {
      headers: {
        Accept: "application/json",
        Authorization: `Bearer ${key}`,
        ...(opts.enterpriseId?.trim() ? { "X-Enterprise-Id": opts.enterpriseId.trim() } : {}),
        "X-Manthan-Update": "signed-v1",
      },
      redirect: "error",
      signal: ctl.signal,
    });
    if (!res.ok) return null;
    const body = (await res.json()) as { byoCatalog?: unknown };
    if (!Array.isArray(body.byoCatalog)) return null;
    return new Set(body.byoCatalog.filter((x): x is string => typeof x === "string").map((x) => x.trim().toLowerCase()));
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

// ---------------------------------------------------------------- this Mac

/** Engine facts from the probed hardware block (or RAM only when probes are unavailable). */
export function macFactsFromHardware(ramTotalGb: number, hw: MacHardwareFacts | null | undefined): MacFacts & {
  chipBrand?: string | null;
} {
  return {
    ramGb: hw?.memBytes ? hw.memBytes / 1024 ** 3 : ramTotalGb,
    chipBrand: hw?.chipBrand ?? null,
    chipFamily: hw?.chipFamily ?? null,
    chipTier: hw?.chipTier ?? null,
    gpuCores: hw?.gpuCores ?? null,
    gpuBudgetMib: hw?.gpuBudgetMib ?? null,
    availableGb: hw?.availableGb ?? null,
    pressure: hw?.pressure ?? null,
    swapUsedMib: hw?.swapUsedMib ?? null,
    downloaded: (hw?.downloadedBuilds ?? []).map((b) => ({ modelId: b.modelId, quant: b.quant })),
    measuredDecode: hw?.measuredDecode ?? [],
  };
}

/**
 * Entry ids with a model file already on disk: a catalog build, or an older
 * preset file that downloads one of its builds (kept, never re-downloaded).
 */
export function downloadedEntryIds(opts: {
  entries: readonly MacCatalogEntry[];
  modelsDir: string;
  presetFilename: (presetId: string) => string | null | undefined;
  exists?: (p: string) => boolean;
}): Set<string> {
  const exists =
    opts.exists ??
    ((p: string) => {
      try {
        return existsSync(p) && statSync(p).size >= 1_000_000;
      } catch {
        return false;
      }
    });
  const out = new Set<string>();
  for (const e of opts.entries) {
    for (const b of e.builds) {
      const names = [b.file, ...(b.presetIds ?? []).map((pid) => opts.presetFilename(pid) || "")].filter(Boolean);
      if (names.some((n) => exists(join(opts.modelsDir, n)))) {
        out.add(e.id);
        break;
      }
    }
  }
  return out;
}

/**
 * The preset id `manthan run` starts for a picked model: the preset that
 * downloads the build chosen for this Mac, else the entry id itself.
 */
export function presetIdForPick(row: Pick<MacModelListRow, "entry" | "rec">, isKnownModel: (id: string) => boolean): string {
  const pid = row.rec.build ? macPresetIdForBuild(row.rec.build) : null;
  if (pid && isKnownModel(pid)) return pid;
  return row.entry.id;
}

/** Catalog entry id behind a model or preset id, or null. */
export function catalogEntryIdFor(id: string): string | null {
  return getMacCatalogEntry(id)?.id ?? null;
}
