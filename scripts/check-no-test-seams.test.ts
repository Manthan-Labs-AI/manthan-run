/**
 * Test-only seams never reach the release binary: the release define drops them in the bundle,
 * the pack check refuses a binary that still has one, and outside the release build they still work.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { testEngineUrl, testForceCaffeinate } from "../apps/agent/src/run-mode";
import { RELEASE_BUILD_KIND, TEST_SEAMS_ENABLED } from "../apps/agent/src/test-seams";
import { testSeamNamesIn } from "./check-no-test-seams";
import { MODEL_ORIGIN, localCatalog, modelOrigin, testMemoryReading } from "./manthan-local-models";

const ROOT = join(import.meta.dir, "..");
const SEAM_FILES = ["apps/agent/src/run-mode.ts", "scripts/manthan-local-models.ts", "apps/agent/src/model-download.ts"];
const RELEASE_DEFINE = { "process.env.MANTHAN_BUILD_KIND": JSON.stringify(RELEASE_BUILD_KIND) };
const SEAM_ENV = {
  MANTHAN_MODE: "local",
  NODE_ENV: "test",
  MANTHAN_TEST_ENGINE_URL: "http://127.0.0.1:4010",
  MANTHAN_TEST_FORCE_CAFFEINATE: "1",
  MANTHAN_TEST_MODEL_ORIGIN: "http://127.0.0.1:4011",
  MANTHAN_TEST_MEMORY: "32:14.8:21.33",
};

async function bundle(entry: string, define?: Record<string, string>): Promise<string> {
  const out = await Bun.build({ entrypoints: [join(ROOT, entry)], target: "bun", define });
  expect(out.success).toBe(true);
  return (await Promise.all(out.outputs.map((o) => o.text()))).join("\n");
}

describe("check-no-test-seams", () => {
  test("finds every MANTHAN_TEST_ name in the bytes, once each", () => {
    const bytes = new TextEncoder().encode("x\0MANTHAN_TEST_ENGINE_URL\0y MANTHAN_TEST_CATALOG MANTHAN_TEST_ENGINE_URL");
    expect(testSeamNamesIn(bytes)).toEqual(["MANTHAN_TEST_CATALOG", "MANTHAN_TEST_ENGINE_URL"]);
    expect(testSeamNamesIn(new TextEncoder().encode("MANTHAN_MODE MANTHAN_STATE_DIR"))).toEqual([]);
  });

  test("the pack script compiles with the release define and runs the check before signing", () => {
    const pack = readFileSync(join(ROOT, "scripts/pack-manthan-node.sh"), "utf8");
    expect(pack).toContain(`RELEASE_DEFINE=(--define 'process.env.MANTHAN_BUILD_KIND="release"')`);
    expect(pack).toContain('"${RELEASE_DEFINE[@]}" --outfile');
    const check = pack.indexOf('scripts/check-no-test-seams.ts" "$OUT_DIR/$name"');
    expect(check).toBeGreaterThan(0);
    expect(check).toBeLessThan(pack.indexOf("sign-release.sh\" sign"));
  });

  test("every seam body sits behind the literal release condition the bundler folds", () => {
    for (const f of SEAM_FILES) {
      const src = readFileSync(join(ROOT, f), "utf8");
      expect(src).toContain('if (process.env.MANTHAN_BUILD_KIND !== "release") {');
    }
  });
});

describe("release bundle drops the seams", () => {
  for (const entry of SEAM_FILES) {
    test(`${entry}: no MANTHAN_TEST_ name with the release define, the names are there without it`, async () => {
      expect(testSeamNamesIn(new TextEncoder().encode(await bundle(entry, RELEASE_DEFINE)))).toEqual([]);
      expect(testSeamNamesIn(new TextEncoder().encode(await bundle(entry))).length).toBeGreaterThan(0);
    });
  }
});

describe("seams outside the release build", () => {
  const saved = process.env.MANTHAN_BUILD_KIND;
  afterEach(() => {
    if (saved === undefined) delete process.env.MANTHAN_BUILD_KIND;
    else process.env.MANTHAN_BUILD_KIND = saved;
  });

  test("honoured under bun test (no define)", () => {
    expect(TEST_SEAMS_ENABLED).toBe(true);
    expect(testEngineUrl(SEAM_ENV)).toBe("http://127.0.0.1:4010");
    expect(testForceCaffeinate(SEAM_ENV)).toBe(true);
    expect(modelOrigin(SEAM_ENV)).toBe("http://127.0.0.1:4011");
    expect(testMemoryReading(SEAM_ENV)).toEqual({ ramGb: 32, availableGb: 14.8, wiredCapGb: 21.33 });
    expect(testMemoryReading({ ...SEAM_ENV, MANTHAN_TEST_MEMORY: "16:" })).toEqual({ ramGb: 16, availableGb: null, wiredCapGb: null });
    // Only under NODE_ENV=test, and never a malformed reading.
    expect(testMemoryReading({ ...SEAM_ENV, NODE_ENV: "production" })).toBeNull();
    expect(testMemoryReading({ ...SEAM_ENV, MANTHAN_TEST_MEMORY: "lots" })).toBeNull();
  });

  test("ignored when the build kind is release, even with every seam variable set", () => {
    process.env.MANTHAN_BUILD_KIND = "release";
    expect(testEngineUrl(SEAM_ENV)).toBeNull();
    expect(testForceCaffeinate(SEAM_ENV)).toBe(false);
    expect(modelOrigin(SEAM_ENV)).toBe(MODEL_ORIGIN);
    expect(testMemoryReading(SEAM_ENV)).toBeNull();
    expect(localCatalog({ ...SEAM_ENV, MANTHAN_TEST_CATALOG: "/nonexistent/catalog.json" }).length).toBeGreaterThan(0);
  });
});
