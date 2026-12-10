/**
 * The console lines of a local `serve` (public build text) up to the engine start, through the
 * real CLI. A fixture catalog entry stands in for Qwen3.6 35B-A3B (its UD-IQ3_XXS build maps to the
 * internal preset `qwen3.6-35b-a3b-iq3`) with a small file on disk; the fake memory reading
 * (`MANTHAN_TEST_MEMORY`, NODE_ENV=test only) makes the memory plan lower the context; the engine
 * never starts (local mode does not install one; the run ends there). No model, no GPU, no
 * download, nothing past loopback.
 *
 * Regressions (RC10, Qwen3.6 35B-A3B and Gemma 4 26B-A4B, 7 Dec 2026):
 * - the console printed the internal preset id (a bare "qwen3.6-35b-a3b-iq3" line, "Starting the
 *   inference engine for qwen3.6-35b-a3b-iq3...") while clients saw the catalog id;
 * - "Starting · context 65536 · replies up to 8,192" was printed before the memory plan, which then
 *   lowered the context to 16,384 (replies up to 4,096).
 */
import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { engineConsoleLabel } from "./run-mode";
import { freePort, isolatedHome, PUBLIC_BUILD_FLAGS, spawnCli, type CliChild, type IsolatedHome } from "./testing/local-cli";

const FILE = "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf";

let home: IsolatedHome | null = null;
let child: CliChild | null = null;

afterEach(async () => {
  child?.kill();
  if (child) await child.exited;
  child = null;
  home?.cleanup();
  home = null;
});

function fixture(h: IsolatedHome): string {
  const bytes = new Uint8Array(1_200_000);
  for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 7 + (i >> 9)) & 0xff;
  writeFileSync(join(h.modelsDir, FILE), bytes);
  const entry = {
    id: "qwen3.6-35b-a3b",
    displayName: "Qwen3.6 35B-A3B",
    family: "qwen3.6",
    developer: "Qwen",
    license: "Apache-2.0",
    licenseNote: null,
    categories: ["coding"],
    primaryCategory: "coding",
    lifecycle: "supported",
    validation: "estimated",
    evidence: "test fixture",
    llamaArch: "qwen35moe",
    nativeContext: 262_144,
    supportsTools: true,
    supportsReasoning: true,
    summary: "A fixture.",
    limitations: [],
    // Large KV per token: 1.8 GiB of room after the margin cannot hold the offered context.
    memory: { kvBytesPerToken: 60_000 },
    builds: [
      {
        quant: "UD-IQ3_XXS",
        hfRepo: "org/fixture-GGUF",
        revision: "0123456789abcdef0123456789abcdef01234567",
        file: FILE,
        sizeBytes: bytes.length,
        sha256: createHash("sha256").update(bytes).digest("hex"),
        presetIds: ["qwen3.6-35b-a3b-iq3"],
      },
    ],
    tiers: [],
  };
  const path = join(h.home, "catalog.json");
  writeFileSync(path, JSON.stringify([entry]));
  return path;
}

describe.if(process.platform === "darwin")("local serve console (public build)", () => {
  test("the catalog id everywhere, and the start line shows the context the memory plan chose", async () => {
    home = isolatedHome("manthan-serve-console-");
    const catalog = fixture(home);
    const port = await freePort();
    child = spawnCli(
      ["serve", "qwen3.6-35b-a3b", "--yes", "--port", String(port)],
      home,
      { MANTHAN_TEST_CATALOG: catalog, MANTHAN_TEST_MEMORY: "32:5:21.33", MANTHAN_VERBOSE: "0" },
      undefined,
      PUBLIC_BUILD_FLAGS,
    );
    await child.exited;
    const out = child.output();
    const plan = out.match(/\[manthan\] Memory plan: context ([\d,]+) tokens/);
    expect(plan).not.toBeNull();
    const planCtx = Number(plan![1]!.replace(/,/g, ""));
    expect(out).toContain("Context lowered from");
    const start = out.match(/Starting · context (\d+) · replies up to ([\d,]+)/g) ?? [];
    expect(start.length).toBe(1);
    expect(start[0]).toContain(`Starting · context ${planCtx} ·`);
    // The start line comes after the plan line.
    expect(out.indexOf(start[0]!)).toBeGreaterThan(out.indexOf(plan![0]!));
    // No internal preset id on the console.
    expect(out).not.toContain("qwen3.6-35b-a3b-iq3");
    expect(out).toMatch(/\nqwen3\.6-35b-a3b\n/);
    expect(out).toContain("[manthan] Model qwen3.6-35b-a3b (UD-IQ3_XXS), running on this Mac only.");
  }, 60_000);

  test("the engine progress lines name the catalog id in local mode; connected mode keeps the model id", () => {
    expect(engineConsoleLabel("qwen3.6-35b-a3b-iq3", { MANTHAN_MODE: "local", MANTHAN_LOCAL_MODEL_ID: "qwen3.6-35b-a3b" })).toBe("qwen3.6-35b-a3b");
    expect(engineConsoleLabel("qwen3.6-35b-a3b-iq3", { MANTHAN_MODE: "local" })).toBe("qwen3.6-35b-a3b-iq3");
    expect(engineConsoleLabel("qwen3.6-35b-a3b-iq3", { MANTHAN_LOCAL_MODEL_ID: "qwen3.6-35b-a3b" })).toBe("qwen3.6-35b-a3b-iq3");
  });
});
