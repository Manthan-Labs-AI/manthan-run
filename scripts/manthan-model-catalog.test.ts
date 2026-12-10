import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  fetchModelCatalog,
  formatMergedModelCatalog,
  mergeCatalogWithLocal,
} from "./manthan-model-catalog";

/** A stand-in for `fetch` that ignores its arguments. `preconnect` is part of Bun's fetch type. */
function fakeFetch(respond: () => Promise<Response>): typeof fetch {
  return Object.assign(respond, { preconnect: () => {} });
}

describe("manthan-model-catalog", () => {
  const dirs: string[] = [];
  afterEach(() => {
    for (const d of dirs) rmSync(d, { recursive: true, force: true });
    dirs.length = 0;
  });

  test("fetch always hits the API; cache is offline fallback only", async () => {
    const dir = mkdtempSync(join(tmpdir(), "manthan-cat-"));
    dirs.push(dir);
    const cachePath = join(dir, "cache.json");
    let calls = 0;
    const okBody = {
      version: "v1-1",
      updatedAt: 1,
      models: [
        {
          id: "qwen3-coder-30b-a3b-iq3",
          label: "Qwen3-Coder 30B-A3B IQ3",
          sortOrder: 10,
          machineClasses: ["byo-mac"],
          runtimes: ["llamacpp"],
          product: {
            displayName: "Qwen3 Coder 30B-A3B",
            claudeTested: true,
            nativeTools: true,
            lifecycle: "stable",
            architectureType: "moe",
            totalParamsB: 30,
            activeParamsB: 3,
            categories: ["Coding", "Agents"],
            featured: true,
            recommendationPriority: 1,
          },
        },
      ],
    };
    const fetchImpl = fakeFetch(async () => {
      calls += 1;
      return new Response(JSON.stringify(okBody), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const first = await fetchModelCatalog({
      apiHost: "api.example.test",
      cachePath,
      fetchImpl,
    });
    expect(first.source).toBe("network");
    expect(calls).toBe(1);

    const second = await fetchModelCatalog({
      apiHost: "api.example.test",
      cachePath,
      fetchImpl,
    });
    expect(second.source).toBe("network");
    expect(calls).toBe(2);

    const offline = await fetchModelCatalog({
      apiHost: "api.example.test",
      cachePath,
      fetchImpl: fakeFetch(async () => {
        throw new Error("offline");
      }),
    });
    expect(offline.source).toBe("cache");
    expect(offline.stale).toBe(true);
    expect(offline.models[0]?.product.claudeTested).toBe(true);
  });

  test("merge prefers cloud product badges and local planner ctx", () => {
    const cards = mergeCatalogWithLocal({
      localModelIds: ["qwen3-coder-30b-a3b-iq3"],
      cloudModels: [
        {
          id: "qwen3-coder-30b-a3b-iq3",
          label: "Qwen3-Coder 30B-A3B IQ3",
          sortOrder: 10,
          machineClasses: ["byo-mac"],
          runtimes: ["llamacpp"],
          product: {
            displayName: "Qwen3 Coder 30B-A3B",
            claudeTested: true,
            nativeTools: true,
            lifecycle: "stable",
            architectureType: "moe",
            totalParamsB: 30,
            activeParamsB: 3,
            categories: ["Coding", "Agents", "Claude Code"],
            featured: true,
          },
        },
      ],
      ramTotalGb: 24,
      all: true,
    });
    expect(cards.length).toBe(1);
    expect(cards[0]!.label).toBe("Qwen3 Coder 30B-A3B");
    expect(cards[0]!.product?.claudeTested).toBe(true);
    expect(cards[0]!.local.recommendedCtx).toBeGreaterThan(0);

    const text = formatMergedModelCatalog({
      ramTotalGb: 24,
      cards,
      catalogSource: "network",
      catalogStale: false,
      showAll: true,
    });
    expect(text).toContain("Claude Code tested");
    expect(text).toContain("Native tools");
    expect(text).toContain("recommended for your laptop");
    expect(text).toContain("qwen3-coder-30b-a3b-iq3");
  });

  test("without cloud metadata does not invent Claude badges", () => {
    const cards = mergeCatalogWithLocal({
      localModelIds: ["qwen1.5b"],
      cloudModels: [],
      ramTotalGb: 24,
      all: true,
    });
    const text = formatMergedModelCatalog({
      ramTotalGb: 24,
      cards,
      catalogSource: "none",
      catalogStale: true,
      showAll: true,
    });
    expect(text).toContain("cloud capability metadata unavailable");
    expect(text).not.toContain("Claude Code tested");
  });
});
