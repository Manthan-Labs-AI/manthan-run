import { describe, expect, test } from "bun:test";
import type { MacCatalogEntry, MacGgufBuild, MacModelCategory } from "../shared/mac-catalog-types";
import type { MacFacts } from "../shared/mac-recommend";
import {
  ENGINE_WORDS,
  buildMacModelList,
  fetchOrgMacEnablement,
  formatMacModelList,
  pickerEnterHint,
  resolvePickerAnswer,
  visibleMacEntries,
} from "./manthan-mac-models";

const b = (quant: string, gb: number): MacGgufBuild => ({
  quant,
  hfRepo: "example/repo",
  revision: "0123456789abcdef0123456789abcdef01234567",
  file: `m-${quant}.gguf`,
  sizeBytes: Math.round(gb * 1e9),
  sha256: "a".repeat(64),
});

function entry(
  id: string,
  builds: MacGgufBuild[],
  memory: MacCatalogEntry["memory"],
  category: MacModelCategory = "chat",
  lifecycle: MacCatalogEntry["lifecycle"] = "recommended",
): MacCatalogEntry {
  return {
    id,
    displayName: id.toUpperCase(),
    family: "t",
    developer: "t",
    license: "Apache-2.0",
    licenseNote: null,
    categories: [category],
    primaryCategory: category,
    lifecycle,
    validation: "not_tested_on_mac",
    evidence: "t",
    llamaArch: "llama",
    nativeContext: 131072,
    supportsTools: true,
    supportsReasoning: false,
    summary: "t",
    limitations: [],
    builds,
    tiers: [],
    memory,
  };
}

const SMALL = entry("small-4b", [b("Q4_K_M", 2.5)], { kvBytesPerToken: 78336, activeParamsB: 4 });
const CODER = entry(
  "coder-30b",
  [b("Q4_K_M", 18.6), b("Q8_0", 32.5)],
  { kvBytesPerToken: 52224, activeParamsB: 3.3, totalParamsB: 30.5 },
  "coding",
);
const HUGE = entry("huge-106b", [b("Q2_K", 45)], { kvBytesPerToken: 100096, activeParamsB: 12, totalParamsB: 106 });
const HIDDEN = entry("secret", [b("Q4_K_M", 2.5)], { kvBytesPerToken: 78336, activeParamsB: 4 }, "chat", "hidden");
const CATALOG = [SMALL, CODER, HUGE, HIDDEN];

const M1PRO32: MacFacts & { chipBrand: string } = {
  ramGb: 32,
  chipFamily: "M1",
  chipTier: "pro",
  gpuCores: 16,
  chipBrand: "Apple M1 Pro",
};

describe("visibleMacEntries", () => {
  test("drops non-customer lifecycles, CAT-02 ids, and ids the org did not enable", () => {
    expect(visibleMacEntries({ catalog: CATALOG, enabledIds: null }).map((e) => e.id)).toEqual([
      "small-4b",
      "coder-30b",
      "huge-106b",
    ]);
    expect(
      visibleMacEntries({ catalog: CATALOG, enabledIds: null, isHidden: (id) => id === "coder-30b" }).map((e) => e.id),
    ).toEqual(["small-4b", "huge-106b"]);
    expect(
      visibleMacEntries({ catalog: CATALOG, enabledIds: new Set(["small-4b", "secret"]) }).map((e) => e.id),
    ).toEqual(["small-4b"]);
  });
});

describe("formatMacModelList", () => {
  const entries = visibleMacEntries({ catalog: CATALOG, enabledIds: null });
  const list = buildMacModelList({ entries, facts: M1PRO32, downloadedIds: new Set(["small-4b"]) });
  const text = formatMacModelList({ list, facts: M1PRO32, note: "Offline: showing the built-in catalog." });

  test("no engine, format or GPU API names", () => {
    expect(text).not.toMatch(ENGINE_WORDS);
  });

  test("grouped by category with verdict, size, context, est. speed, Downloaded", () => {
    expect(text).toContain("This Mac  Apple M1 Pro, 32 GB");
    expect(text).toContain("Offline: showing the built-in catalog.");
    expect(text).toMatch(/SMALL-4B\s+Recommended\s+2\.5 GB\s+\S+ context\s+est\. \d+-\d+ tok\/s\s+Downloaded/);
    expect(text).toContain("Not suitable");
    expect(text).not.toContain("SECRET");
    expect(text).not.toContain("measured");
  });

  test("not-suitable rows are not numbered; picker skips them", () => {
    const huge = list.groups.flatMap((g) => g.rows).find((r) => r.entry.id === "huge-106b")!;
    expect(huge.rec.verdict).toBe("not_suitable");
    expect(huge.number).toBeNull();
    expect(list.choices.map((c) => c.entry.id)).not.toContain("huge-106b");
    list.choices.forEach((c, i) => expect(c.number).toBe(i + 1));
  });

  test("estimates: false (public build) drops the formula speed and keeps everything else", () => {
    const pub = formatMacModelList({ list, facts: M1PRO32, estimates: false });
    expect(pub).not.toContain("est.");
    expect(pub).toMatch(/SMALL-4B\s+Recommended\s+2\.5 GB\s+\S+ context\s+Downloaded/);
    const withMeasured = buildMacModelList({
      entries: [SMALL],
      facts: { ...M1PRO32, measuredDecode: [{ modelId: "small-4b", quant: "Q4_K_M", tokS: 41.27, samples: 3, at: 1 }] },
    });
    expect(formatMacModelList({ list: withMeasured, facts: M1PRO32, estimates: false })).toContain("measured 41.3 tok/s");
  });

  test("measured speed only when recorded", () => {
    const withMeasured = buildMacModelList({
      entries: [SMALL],
      facts: { ...M1PRO32, measuredDecode: [{ modelId: "small-4b", quant: "Q4_K_M", tokS: 41.27, samples: 3, at: 1 }] },
    });
    const t = formatMacModelList({ list: withMeasured, facts: M1PRO32, footer: false });
    expect(t).toContain("measured 41.3 tok/s");
  });
});

describe("resolvePickerAnswer", () => {
  const list = buildMacModelList({ entries: [SMALL, CODER], facts: M1PRO32 });
  const known = new Set(["small-4b", "coder-30b", "secret", "devstral-small-2507"]);
  const base = {
    choices: list.choices,
    isKnownModel: (id: string) => known.has(id),
    labelFor: (id: string) => `L:${id}`,
  };

  test("Enter keeps an offered last model with no notice", () => {
    expect(resolvePickerAnswer({ ...base, answer: "", lastModel: "small-4b" })).toEqual({
      kind: "model",
      id: "small-4b",
    });
  });

  test("Enter on a hidden last model still starts it, with a one-line notice", () => {
    const r = resolvePickerAnswer({ ...base, answer: "", lastModel: "secret" });
    expect(r.kind).toBe("model");
    if (r.kind === "model") {
      expect(r.id).toBe("secret");
      expect(r.notice).toContain("no longer offered");
      expect(r.notice!.split("\n")).toHaveLength(1);
    }
  });

  test("numbers map to picker order; typed preset-only ids still run", () => {
    expect(resolvePickerAnswer({ ...base, answer: "1" })).toEqual({ kind: "model", id: list.choices[0]!.entry.id });
    expect(resolvePickerAnswer({ ...base, answer: "devstral-small-2507" })).toEqual({
      kind: "model",
      id: "devstral-small-2507",
    });
    expect(resolvePickerAnswer({ ...base, answer: "nope" }).kind).toBe("error");
    expect(resolvePickerAnswer({ ...base, answer: "" }).kind).toBe("error");
  });

  test("Enter hint names the last model only when known", () => {
    expect(pickerEnterHint({ ...base, lastModel: "secret" })).toBe(" [L:secret]");
    expect(pickerEnterHint({ ...base, lastModel: "gone" })).toBe("");
  });
});

describe("fetchOrgMacEnablement", () => {
  test("signed out: no request, null", async () => {
    let called = false;
    const r = await fetchOrgMacEnablement({
      apiHost: "api.example",
      apiKey: "",
      fetchImpl: (async () => {
        called = true;
        return new Response("{}");
      }) as unknown as typeof fetch,
    });
    expect(r).toBeNull();
    expect(called).toBe(false);
  });

  test("reads byoCatalog with the member key and org header", async () => {
    let seen: { url: string; headers: Record<string, string> } | null = null;
    const r = await fetchOrgMacEnablement({
      apiHost: "https://api.example/",
      apiKey: "k1",
      enterpriseId: "ent_1",
      fetchImpl: (async (url: string, init: RequestInit) => {
        seen = { url, headers: init.headers as Record<string, string> };
        return new Response(JSON.stringify({ byoCatalog: ["Small-4B", 3, "coder-30b"] }));
      }) as unknown as typeof fetch,
    });
    expect([...r!]).toEqual(["small-4b", "coder-30b"]);
    expect(seen!.url).toBe("https://api.example/v1/enterprise/manthan-node/releases");
    expect(seen!.headers.Authorization).toBe("Bearer k1");
    expect(seen!.headers["X-Enterprise-Id"]).toBe("ent_1");
  });

  test("release build: the key goes only to the trusted Manthan host, never redirected", async () => {
    const saved = process.env.MANTHAN_BUILD_KIND;
    process.env.MANTHAN_BUILD_KIND = "release";
    try {
      let calls = 0;
      const spy = (async () => {
        calls++;
        return Response.json({ byoCatalog: [] });
      }) as unknown as typeof fetch;
      expect(await fetchOrgMacEnablement({ apiHost: "api.example.com", apiKey: "k", fetchImpl: spy })).toBeNull();
      expect(calls).toBe(0);
      const { DEFAULT_API_HOST } = await import("../apps/agent/src/connect/defaults");
      let init: RequestInit | undefined;
      const ok = (async (_u: string, i: RequestInit) => {
        init = i;
        return Response.json({ byoCatalog: ["qwen3.5-9b"] });
      }) as unknown as typeof fetch;
      expect(await fetchOrgMacEnablement({ apiHost: DEFAULT_API_HOST, apiKey: "k", fetchImpl: ok })).toEqual(new Set(["qwen3.5-9b"]));
      expect(init?.redirect).toBe("error");
    } finally {
      if (saved === undefined) delete process.env.MANTHAN_BUILD_KIND;
      else process.env.MANTHAN_BUILD_KIND = saved;
    }
  });

  test("refused or offline: null (caller falls back)", async () => {
    const r403 = await fetchOrgMacEnablement({
      apiHost: "api.example",
      apiKey: "k",
      fetchImpl: (async () => new Response("no", { status: 403 })) as unknown as typeof fetch,
    });
    expect(r403).toBeNull();
    const off = await fetchOrgMacEnablement({
      apiHost: "api.example",
      apiKey: "k",
      fetchImpl: (async () => {
        throw new Error("ENOTFOUND");
      }) as unknown as typeof fetch,
    });
    expect(off).toBeNull();
  });
});

describe("picker with the real catalog", () => {
  test("a last model saved as a build preset id counts as offered (no notice)", async () => {
    const { MAC_CATALOG } = await import("../shared/mac-catalog");
    const { catalogEntryIdFor, presetIdForPick } = await import("./manthan-mac-models");
    const list = buildMacModelList({ entries: MAC_CATALOG.filter((e) => e.lifecycle === "recommended"), facts: M1PRO32 });
    const row = list.choices[0]!;
    const pid = presetIdForPick(row, () => true);
    const r = resolvePickerAnswer({
      answer: "",
      choices: list.choices,
      lastModel: pid,
      isKnownModel: () => true,
      labelFor: (id) => id,
      entryIdFor: catalogEntryIdFor,
    });
    expect(r).toEqual({ kind: "model", id: pid });
  });

  test("preset-only ids are not picker rows but still run when named", async () => {
    const { loadThisMacModelList, listMacModelRecipes } = await import("./manthan-node");
    const { MODEL_PRESETS } = await import("../apps/agent/src/runtime");
    const loaded = await loadThisMacModelList({ apiHost: "api.example", apiKey: "" });
    expect(loaded.text).toContain("Not signed in: showing the built-in catalog.");
    expect(loaded.text).not.toMatch(ENGINE_WORDS);
    const rowIds = loaded.list.groups.flatMap((g) => g.rows.map((r) => r.entry.id));
    for (const id of ["devstral-small-2507", "qwen2.5-coder-14b", "qwen2.5-coder-32b", "qwen3.6-35b-a3b-q3", "llama3.1-8b"]) {
      expect(rowIds).not.toContain(id);
    }
    for (const id of ["devstral-small-2507", "qwen3.6-35b-a3b-q3"]) {
      if (MODEL_PRESETS[id]) {
        expect(listMacModelRecipes()).toContain(id);
        expect(
          resolvePickerAnswer({ answer: id, choices: loaded.list.choices, isKnownModel: (x) => x in MODEL_PRESETS, labelFor: (x) => x }),
        ).toEqual({ kind: "model", id });
      }
    }
  });
});

describe("doctor and models agree (public build)", () => {
  const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  test("every catalog entry: listed by both or by neither, with the same verdict, at every memory size", async () => {
    const { MAC_CATALOG } = await import("../shared/mac-catalog");
    const { modelCuration } = await import("../apps/agent/src/extension-ports");
    const { notOfferedReason } = await import("./manthan-local-models");
    const { doctorModelRows, MAC_VERDICT_TEXT } = await import("./manthan-mac-models");
    // The offered-model filter `manthan models` uses (loadThisMacModelList), public build.
    const entries = visibleMacEntries({ catalog: MAC_CATALOG, enabledIds: null, isHidden: modelCuration().isCustomerHiddenModel }).filter(
      (e) => !notOfferedReason(e, "public"),
    );
    let compared = 0;
    for (const ramGb of [8, 16, 18, 24, 32, 36, 48, 64, 96, 128]) {
      for (const availableGb of [null, ramGb * 0.35]) {
        const facts = { ...M1PRO32, ramGb, availableGb };
        const list = buildMacModelList({ entries, facts });
        const text = formatMacModelList({ list, facts, estimates: false });
        const doctor = new Map(doctorModelRows(list).map((r) => [r.id, r]));
        for (const e of MAC_CATALOG) {
          const m = new RegExp(`^\\s+(?:\\d+|-)\\s+${esc(e.displayName)}\\s{2,}(Recommended|Minimum|Not suitable)\\b`, "m").exec(text);
          const row = doctor.get(e.id);
          expect(`${e.id}: ${row ? MAC_VERDICT_TEXT[row.fit] : "absent"}`).toBe(`${e.id}: ${m ? m[1] : "absent"}`);
          if (row && row.fit !== "recommended") expect(text).toContain(row.reason!);
          if (notOfferedReason(e, "public")) expect(row).toBeUndefined();
          compared++;
        }
      }
    }
    expect(compared).toBe(MAC_CATALOG.length * 20);
  });

  test("public doctor is built from the list `models` prints; the account build keeps its recipe rows", async () => {
    const { doctorModels, loadThisMacModelList, listMacModelsForThisMachine } = await import("./manthan-node");
    const { doctorModelRows } = await import("./manthan-mac-models");
    const { list } = await loadThisMacModelList({ apiHost: "", localOnly: true, footer: false });
    const pub = doctorModels("public", list);
    expect(pub).toEqual(doctorModelRows(list));
    expect(pub.map((r) => r.id).sort()).toEqual(list.groups.flatMap((g) => g.rows.map((r) => r.entry.id)).sort());
    // Ids the public build refuses (hidden, or no declared licence) are not listed.
    for (const id of ["qwen1.5b", "iquest-coder-v1-14b-thinking", "devstral-small-2", "qwen3.6-27b"]) {
      expect(pub.map((r) => r.id)).not.toContain(id);
    }
    // One memory snapshot for both sides: free RAM changes between two live reads on a loaded machine
    // (release:validate 18 Dec 2026 saw "supported" vs "tight" for the same models).
    const memory = { ramTotalGb: 32, ramFreeGb: 20 };
    expect(doctorModels("commercial", null, memory)).toEqual(
      listMacModelsForThisMachine({ includeUnavailable: true, includeHidden: true, ...memory }).map((r) => ({ id: r.id, fit: r.fit })),
    );
  });
});

describe("memory policy: doctor, models and serve agree (local mode)", () => {
  test("every offered model at several memory readings: same verdict in serve, the list and doctor", async () => {
    const { MAC_CATALOG } = await import("../shared/mac-catalog");
    const { enforceLocalMemoryPolicy, localMemoryStatusFor, localOfferedEntries } = await import("./manthan-node");
    const { findLocalModel, LocalModelError } = await import("./manthan-local-models");
    const { doctorModelRows, DOCTOR_MEMORY_TEXT, memoryReasonText } = await import("./manthan-mac-models");
    const entries = localOfferedEntries(MAC_CATALOG);
    const verdicts = new Set<string>();
    let compared = 0;
    for (const [ramGb, availableGb, wiredCapGb] of [
      [16, 6, null],
      [24, 10, 16],
      [32, 14.8, 21.33],
      [32, null, null],
      [48, 40, 36],
    ] as Array<[number, number | null, number | null]>) {
      const facts = { ramGb, availableGb, wiredCapGb, slots: null, cacheRamMib: null, kvType: "q8_0" };
      const list = buildMacModelList({
        entries,
        facts: { ...M1PRO32, ramGb, availableGb, gpuBudgetMib: wiredCapGb != null ? wiredCapGb * 1024 : null },
        memoryFor: (e) => localMemoryStatusFor(e, facts, ramGb),
      });
      const doctor = new Map(doctorModelRows(list).map((r) => [r.id, r]));
      for (const row of list.groups.flatMap((g) => g.rows)) {
        const e = row.entry;
        if (!e.memory) continue;
        const status = row.memory!;
        expect(status).toEqual(localMemoryStatusFor(e, facts, ramGb)!);
        verdicts.add(status.verdict);
        // serve <id>: the same build, the same verdict (refused exactly when it does not fit now).
        const { build } = findLocalModel({ catalog: MAC_CATALOG, id: e.id, ramGb });
        expect(build.quant).toBe(status.quant);
        let refusal: string | null = null;
        try {
          enforceLocalMemoryPolicy({ entry: e, build, facts, allowTight: false, stage: "before-download", candidates: entries });
        } catch (err) {
          expect(err).toBeInstanceOf(LocalModelError);
          expect((err as InstanceType<typeof LocalModelError>).exitCode).toBe(2);
          refusal = (err as Error).message;
        }
        const label = `${e.id} ram=${ramGb} free=${availableGb}`;
        expect(refusal == null, label).toBe(status.verdict === "fits_now");
        if (status.verdict === "too_large") expect(refusal, label).toContain("even with nothing else running");
        if (status.verdict === "close_apps") expect(refusal, label).toContain("other applications are using it");
        // doctor: the same verdict in its words; models: the same reason, never offered when it cannot fit.
        expect(doctor.get(e.id)!.memory!.now, label).toBe(DOCTOR_MEMORY_TEXT[status.verdict]);
        if (status.verdict === "too_large") expect(row.rec.verdict, label).toBe("not_suitable");
        if (status.verdict === "close_apps") expect(row.rec.verdict, label).not.toBe("recommended");
        const reason = memoryReasonText(status);
        if (reason && row.rec.verdict !== "not_suitable") expect(row.rec.reason, label).toBe(reason);
        compared++;
      }
    }
    expect(compared).toBeGreaterThan(40);
    expect([...verdicts].sort()).toEqual(["close_apps", "fits_now", "too_large"]);
  });

  test("without the memory policy (connected listing) rows carry no memory field and the verdicts are unchanged", () => {
    const e = entry("m", [b("Q4_K_M", 5)], { kvBytesPerToken: 50_000, activeParamsB: 8 });
    const plain = buildMacModelList({ entries: [e], facts: M1PRO32 });
    expect("memory" in plain.groups[0]!.rows[0]!).toBe(false);
  });
});

describe("default build: never one this Mac cannot run (pull and serve)", () => {
  test("Qwen3.6 35B-A3B on 32 GB defaults to a build that fits, not the 22.3 GB Q4_K_M (9 Dec 2026)", async () => {
    const { MAC_CATALOG, macBuildForTier } = await import("../shared/mac-catalog");
    const { findLocalModel } = await import("./manthan-local-models");
    const { localMemoryFit, localMinUsableCtx } = await import("../shared/local-serve-memory");
    const fitAt = (e: MacCatalogEntry, b: MacGgufBuild, ramGb: number) =>
      localMemoryFit({ ramGb, wiredCapGb: null, availableGb: null, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: localMinUsableCtx(e), ctx: null, ctxTyped: false }).verdict;
    const q36 = MAC_CATALOG.find((e) => e.id === "qwen3.6-35b-a3b")!;
    // The static tier table still plans Q4_K_M at 32 GB; the serve policy says it does not fit.
    expect(macBuildForTier(q36.id, 32)!.quant).toBe("Q4_K_M");
    expect(fitAt(q36, macBuildForTier(q36.id, 32)!, 32)).toBe("too_large");
    const pick = findLocalModel({ catalog: MAC_CATALOG, id: q36.id, ramGb: 32 }).build;
    expect(pick.quant).not.toBe("Q4_K_M");
    expect(fitAt(q36, pick, 32)).not.toBe("too_large");
    // An explicit --quant is never changed.
    expect(findLocalModel({ catalog: MAC_CATALOG, id: q36.id, quant: "Q4_K_M", ramGb: 32 }).build.quant).toBe("Q4_K_M");
    // Models whose planned build fits keep it.
    for (const id of ["gemma-4-26b-a4b", "gpt-oss-20b", "qwen3.5-9b"]) {
      expect(findLocalModel({ catalog: MAC_CATALOG, id, ramGb: 32 }).build.quant).toBe(macBuildForTier(id, 32)!.quant);
    }
  });

  test("a raised Metal limit keeps the tier build serve accepts (measured limit, not 2/3 of RAM)", async () => {
    const { MAC_CATALOG, macBuildForTier } = await import("../shared/mac-catalog");
    const { findLocalModel } = await import("./manthan-local-models");
    const { localMemoryFit, localMinUsableCtx } = await import("../shared/local-serve-memory");
    const q36 = MAC_CATALOG.find((e) => e.id === "qwen3.6-35b-a3b")!;
    const tier = macBuildForTier(q36.id, 32)!;
    const wired = 28000 / 1024; // iogpu.wired_limit_mb=28000
    const verdict = localMemoryFit({ ramGb: 32, wiredCapGb: wired, availableGb: null, weightsBytes: tier.sizeBytes, arch: q36.memory!, nativeCtx: q36.nativeContext, minCtx: localMinUsableCtx(q36), ctx: null, ctxTyped: false }).verdict;
    expect(verdict).not.toBe("too_large");
    expect(findLocalModel({ catalog: MAC_CATALOG, id: q36.id, ramGb: 32, wiredCapGb: wired }).build.quant).toBe(tier.quant);
    // Without the measured limit the default 2/3 applies and the smaller build is chosen.
    expect(findLocalModel({ catalog: MAC_CATALOG, id: q36.id, ramGb: 32 }).build.quant).not.toBe(tier.quant);
  });

  test("every offered model and RAM size: the default fits physically whenever any build does", async () => {
    const { MAC_CATALOG } = await import("../shared/mac-catalog");
    const { findLocalModel } = await import("./manthan-local-models");
    const { localMemoryFit, localMinUsableCtx } = await import("../shared/local-serve-memory");
    let checked = 0;
    for (const e of MAC_CATALOG) {
      if (!e.memory || e.builds.length === 0) continue;
      for (const ramGb of [16, 24, 32, 36, 48, 64]) {
        const v = (b: MacGgufBuild) =>
          localMemoryFit({ ramGb, wiredCapGb: null, availableGb: null, weightsBytes: b.sizeBytes, arch: e.memory!, nativeCtx: e.nativeContext, minCtx: localMinUsableCtx(e), ctx: null, ctxTyped: false }).verdict;
        const pick = findLocalModel({ catalog: MAC_CATALOG, id: e.id, ramGb }).build;
        if (e.builds.some((b) => b.sizeBytes <= pick.sizeBytes && v(b) !== "too_large")) expect(v(pick), `${e.id} @${ramGb}`).not.toBe("too_large");
        checked++;
      }
    }
    expect(checked).toBeGreaterThan(30);
  });
});

describe("models: a suggested build is copy-pasteable", () => {
  test("a build name with a space is quoted in the reason line", async () => {
    const { memoryReasonText } = await import("./manthan-mac-models");
    const reason = memoryReasonText({
      verdict: "close_apps",
      quant: "QAT Q4_0",
      needGb: 16,
      toFreeGb: 3,
      freeForModelGb: 13,
      macBudgetGb: 20.33,
      smallerBuild: { quant: "QAT Q4_0", verdict: "fits_now" },
    });
    expect(reason).toContain("--quant 'QAT Q4_0' fits now");
  });
});

describe("model download: a free-space floor before anything is fetched", () => {
  test("refuses when the file plus the floor does not fit, counts a partial file, and goes ahead otherwise", async () => {
    const { assertDiskRoomForDownload, MODEL_DOWNLOAD_FREE_FLOOR_BYTES } = await import("./manthan-local-models");
    const { mkdtempSync, writeFileSync: wf, rmSync: rm } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join: j } = await import("node:path");
    const dir = mkdtempSync(j(tmpdir(), "dlfloor-"));
    try {
      const build = { quant: "Q4_K_M", file: "m.gguf", sizeBytes: 18e9 };
      expect(() => assertDiskRoomForDownload("big", build, dir, () => 10e9)).toThrow(/Not enough disk space to download big \(Q4_K_M\)/);
      expect(() => assertDiskRoomForDownload("big", build, dir, () => 18e9 + MODEL_DOWNLOAD_FREE_FLOOR_BYTES)).not.toThrow();
      // Unreadable free space: the download goes ahead as before.
      expect(() => assertDiskRoomForDownload("big", build, dir, () => null)).not.toThrow();
      // A 1 MB partial counts as already downloaded.
      wf(j(dir, "m.gguf.partial"), Buffer.alloc(1_000_000));
      expect(() => assertDiskRoomForDownload("big", build, dir, () => 18e9 - 1_000_000 + MODEL_DOWNLOAD_FREE_FLOOR_BYTES)).not.toThrow();
    } finally {
      rm(dir, { recursive: true, force: true });
    }
  });
});

describe("single-serve lock", () => {
  test("a live holder is refused, a dead holder is taken over, release removes only our own lock", async () => {
    const { acquireServeLock, serveLockPath, serveLockRefusal } = await import("./manthan-local-models");
    const { mkdtempSync, writeFileSync: wf, existsSync: ex, rmSync: rm } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join: j } = await import("node:path");
    const dir = mkdtempSync(j(tmpdir(), "serve-lock-"));
    const env = { MANTHAN_STATE_DIR: dir } as NodeJS.ProcessEnv;
    const holder = Bun.spawn(["sleep", "30"], { stdout: "ignore", stderr: "ignore" });
    try {
      wf(serveLockPath(env), JSON.stringify({ pid: holder.pid, port: 8080, startedAt: "x" }));
      const refused = acquireServeLock(9090, env);
      expect(refused.ok).toBe(false);
      if (!refused.ok) expect(serveLockRefusal(refused.holder)).toContain(`already serving on port 8080 (pid ${holder.pid})`);
      holder.kill("SIGKILL");
      await holder.exited;
      const taken = acquireServeLock(9090, env);
      expect(taken.ok).toBe(true);
      if (taken.ok) {
        taken.release();
        expect(ex(serveLockPath(env))).toBe(false);
      }
    } finally {
      holder.kill("SIGKILL");
      rm(dir, { recursive: true, force: true });
    }
  });
});
