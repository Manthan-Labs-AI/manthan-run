/**
 * The local memory policy through the real CLI (public build text), with a fake memory reading
 * (`MANTHAN_TEST_MEMORY`, honoured only under NODE_ENV=test and compiled out of the release
 * binary). Every case ends before a download or a model load: the refusals come first, and a start
 * that passes the memory check stops at the offline download refusal (no model is on disk).
 */
import { afterEach, describe, expect, test } from "bun:test";
import { closeSync, openSync, readdirSync, ftruncateSync } from "node:fs";
import { join } from "node:path";
import { getMacCatalogEntry } from "../../../shared/mac-catalog";
import { freePort, isolatedHome, PUBLIC_BUILD_FLAGS, spawnCli, type CliChild, type IsolatedHome } from "./testing/local-cli";

/** A 32 GB Mac with a measured Metal limit of 21.33 GiB and 14.8 GiB free (the GPU-run desktop). */
const BUSY_32 = "32:14.8:21.33";

let home: IsolatedHome | null = null;
const children: CliChild[] = [];

afterEach(async () => {
  for (const c of children.splice(0)) {
    c.kill();
    await c.exited;
  }
  home?.cleanup();
  home = null;
});

async function cli(
  args: string[],
  memory: string,
  extra: Record<string, string> = {},
  prepare?: (h: IsolatedHome) => void,
): Promise<{ code: number; out: string; h: IsolatedHome }> {
  const h = isolatedHome("manthan-memory-test-");
  prepare?.(h);
  home?.cleanup();
  home = h;
  const port = await freePort();
  const withPort = args[0] === "serve" ? [...args, "--port", String(port)] : args;
  const c = spawnCli(withPort, h, { MANTHAN_TEST_MEMORY: memory, MANTHAN_VERBOSE: "0", ...extra }, undefined, PUBLIC_BUILD_FLAGS);
  children.push(c);
  const code = await c.exited;
  return { code, out: c.output(), h };
}

const onMac = process.platform === "darwin";

describe.if(onMac)("local memory policy (CLI, fake memory reading)", () => {
  test("physical memory: refused before anything is downloaded, with the smaller build that fits", async () => {
    const { code, out, h } = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M"], BUSY_32);
    expect(code).toBe(2);
    expect(out).toContain("[manthan] Qwen3.6 35B-A3B (Q4_K_M) does not fit in the memory of this Mac, even with nothing else running.");
    expect(out).toContain("At its smallest usable setting (8,192 tokens of context, 1 request at a time, no prompt cache) it needs about ");
    expect(out).toContain("This Mac (32 GB) can give a model at most about ");
    expect(out).toContain("Closing apps will not help.");
    expect(out).toContain("manthan serve qwen3.6-35b-a3b --quant UD-IQ4_XS");
    expect(out).toContain("Nothing was downloaded or loaded.");
    // Beyond the Metal working set: the override would not help, so it is not offered.
    expect(out).not.toContain("--allow-tight-memory");
    expect(readdirSync(h.modelsDir)).toEqual([]);
  }, 60_000);

  test("memory occupied by other applications: how much to free, and the override only as advanced", async () => {
    const { code, out } = await cli(["serve", "gpt-oss-20b"], BUSY_32);
    expect(code).toBe(2);
    expect(out).toContain("[manthan] gpt-oss 20B (MXFP4) needs more memory than is free right now: other applications are using it.");
    expect(out).toContain("Free now: 15.9 GB. Manthan keeps 3.44 GB of that for macOS, which leaves 12.4 GB for the model.");
    expect(out).toMatch(/It fits this Mac with fewer apps open: close apps to free about \d+(\.\d)? GB, then run the same command again\./);
    expect(out).toContain("  Advanced: if you know this estimate is too cautious for your Mac, add --allow-tight-memory.");
    expect(out).toContain("Nothing was downloaded or loaded.");
  }, 60_000);

  test("--allow-tight-memory passes the memory check within the hard floor (then stops: offline, nothing on disk)", async () => {
    const { code, out } = await cli(["serve", "gpt-oss-20b", "--allow-tight-memory"], BUSY_32);
    expect(out).not.toContain("needs more memory than is free right now");
    expect(out).toContain("needs a download, and this run is offline");
    expect(code).not.toBe(0);
  }, 60_000);

  test("--allow-tight-memory never bypasses the hard limit", async () => {
    const { code, out } = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M", "--allow-tight-memory"], "24:20:18");
    expect(code).toBe(2);
    expect(out).toContain("does not fit in the memory of this Mac, even with nothing else running.");
    expect(out).toContain("Even with --allow-tight-memory this Mac (24 GB) can give a model at most about ");
    expect(out).not.toContain("Advanced:");
  }, 60_000);

  test("--allow-tight-memory refused by the memory free now: the smaller margin is shown and the override named", async () => {
    // RC9 printed the default 3.44 GB margin here and did not say the override refused too.
    const { code, out } = await cli(["serve", "gpt-oss-20b", "--allow-tight-memory"], "32:9:21.33");
    expect(code).toBe(2);
    expect(out).toContain("needs more memory than is free right now, even with --allow-tight-memory");
    expect(out).toContain("With --allow-tight-memory Manthan keeps 1.07 GB of that for macOS (normally 3.44 GB)");
    expect(out).toContain("--allow-tight-memory does not start it either");
    expect(out).not.toContain("Manthan keeps 3.44 GB of that for macOS, which leaves");
  }, 60_000);

  test("backend --model: an unknown id is refused, not saved; a known id is saved under its catalog id", async () => {
    const bad = await cli(["backend", "mlx", "--model", "no-such-model"], "32:28:21.33");
    expect(bad.code).toBe(2);
    expect(bad.out).toContain("no-such-model is not in the model catalog");
    const ok = await cli(["backend", "llamacpp", "--model", "gpt-oss-20b"], "32:28:21.33");
    expect(ok.code).toBe(0);
    expect(ok.out).toContain("Backend for gpt-oss-20b saved: llamacpp");
  }, 60_000);

  test("a --ctx outside the model's range is refused before the memory check and any download", async () => {
    // (Below 2048 is refused earlier, when the flags are parsed.)
    for (const [ctx, why] of [["200000", "above the native maximum"]] as const) {
      const { code, out } = await cli(["serve", "gpt-oss-20b", "--ctx", ctx], "32:28:21.33");
      expect(code).toBe(2);
      expect(out).toContain(`--ctx ${ctx} cannot be used: `);
      expect(out).toContain(why);
      expect(out).toContain("Nothing was downloaded or loaded.");
      expect(out).not.toContain("needs a download");
    }
  }, 60_000);

  test("RC11: an occupied refusal right after a run waits for memory to settle, reads again, and starts", async () => {
    // RC10, Gemma right after its own run: 11.9 GB free, 14.7-15.4 GB a little later; refused.
    const t0 = Date.now();
    const { code, out } = await cli(["serve", "gpt-oss-20b"], "32:12:21.33;32:17:21.33");
    expect(out).toContain("[manthan] Waiting for memory to settle (up to 20 s) before deciding whether gpt-oss-20b fits...");
    expect(out).not.toContain("needs more memory than is free right now");
    // Passed the memory check, then stopped at the offline download (nothing on disk).
    expect(out).toContain("needs a download, and this run is offline");
    expect(code).not.toBe(0);
    expect(Date.now() - t0).toBeLessThan(15_000);
  }, 60_000);

  test("RC11: the wait is bounded; memory that stays occupied is refused as before", async () => {
    const t0 = Date.now();
    const { code, out } = await cli(["serve", "gpt-oss-20b"], "32:12:21.33;32:12.3:21.33", { MANTHAN_TEST_MEMORY_SETTLE_MS: "800" });
    expect(code).toBe(2);
    expect(out).toContain("Waiting for memory to settle");
    expect(out).toContain("needs more memory than is free right now: other applications are using it.");
    expect(out).toContain("Free now: 13.2 GB.");
    expect(Date.now() - t0).toBeLessThan(15_000);
  }, 60_000);

  test("RC11: physical memory never waits, and the override never bypasses the hard limit while waiting", async () => {
    const phys = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M"], "32:14.8:21.33;32:30:21.33");
    expect(phys.code).toBe(2);
    expect(phys.out).not.toContain("Waiting for memory to settle");
    expect(phys.out).toContain("does not fit in the memory of this Mac, even with nothing else running.");
    const tight = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M", "--allow-tight-memory"], "24:20:18;24:23:18");
    expect(tight.code).toBe(2);
    expect(tight.out).not.toContain("Waiting for memory to settle");
  }, 60_000);

  test("RC11: no measured Metal limit (fresh HOME): Q8_0 suggests a smaller build than Q4_K_M, which does not fit this Mac", async () => {
    // RC10 n08 suggested `--quant Q4_K_M` "fits after closing apps" (RAM rule, 24 GiB).
    const q8 = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q8_0"], "32:24");
    expect(q8.code).toBe(2);
    expect(q8.out).toContain("does not fit in the memory of this Mac, even with nothing else running.");
    expect(q8.out).not.toContain("--quant Q4_K_M");
    expect(q8.out).toMatch(/A smaller build of the same model fits (now|after closing apps) \(about [\d.]+ GB\): manthan serve qwen3\.6-35b-a3b --quant UD-/);
    const q4 = await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M"], "32:24");
    expect(q4.code).toBe(2);
    expect(q4.out).toContain("does not fit in the memory of this Mac, even with nothing else running.");
    // The default build is never one this Mac cannot run (9 Dec 2026): doctor judges UD-IQ4_XS.
    const doctor = await cli(["doctor"], "32:24");
    const json = JSON.parse(doctor.out.slice(doctor.out.indexOf("{"), doctor.out.lastIndexOf("}") + 1)) as { models: Array<{ id: string; memory?: { now: string; quant: string } }> };
    const q36 = json.models.find((m) => m.id === "qwen3.6-35b-a3b")!.memory!;
    expect(q36.quant).toBe("UD-IQ4_XS");
    expect(q36.now).not.toBe("does_not_fit_this_mac");
  }, 60_000);

  test("RC11: models judges the build that is downloaded, not the default one (size, verdict and --quant agree)", async () => {
    // RC10: UD-IQ3_XXS downloaded showed "13 GB  Downloaded" beside the Q4_K_M verdict ("free about 12 GB first").
    const iq3 = getMacCatalogEntry("qwen3.6-35b-a3b")!.builds.find((b) => b.quant === "UD-IQ3_XXS")!;
    const placeIq3 = (h: IsolatedHome): void => {
      // A sparse file of the exact size: `models` only stats it.
      const fd = openSync(join(h.modelsDir, iq3.file), "w");
      ftruncateSync(fd, iq3.sizeBytes);
      closeSync(fd);
    };
    const models = await cli(["models"], "32:15:21.33", {}, placeIq3);
    expect(models.code).toBe(0);
    const row = models.out.split("\n").findIndex((l) => /Qwen3\.6 35B-A3B/.test(l));
    const lines = models.out.split("\n").slice(row, row + 2).join("\n");
    expect(lines).toMatch(/13 GB.*Downloaded UD-IQ3_XXS/);
    expect(lines).toContain("UD-IQ3_XXS (downloaded, start it with --quant UD-IQ3_XXS) fits after closing apps: free about ");
    expect(lines).not.toMatch(/free about 1\d GB/);
    const doctor = await cli(["doctor"], "32:15:21.33", {}, placeIq3);
    const json = JSON.parse(doctor.out.slice(doctor.out.indexOf("{"), doctor.out.lastIndexOf("}") + 1)) as { models: Array<{ id: string; memory?: { now: string; quant: string } }> };
    expect(json.models.find((m) => m.id === "qwen3.6-35b-a3b")!.memory).toMatchObject({ quant: "UD-IQ3_XXS", now: "fits_after_closing_apps" });
  }, 60_000);

  test("a typed context that is the problem: says so", async () => {
    // 12 GiB free: the smallest usable context fits, the typed 262,144 does not.
    const { code, out } = await cli(["serve", "qwen3.5-9b", "--ctx", "262144"], "32:12:21.33");
    expect(code).toBe(2);
    expect(out).toContain("With the context you asked for (262,144 tokens, 1 request at a time, no prompt cache)");
    expect(out).toContain("A smaller context fits now: leave out --ctx");
  }, 60_000);

  test("doctor, models and serve agree on the same reading", async () => {
    const doctor = await cli(["doctor"], BUSY_32);
    expect(doctor.code).toBe(0);
    const json = JSON.parse(doctor.out.slice(doctor.out.indexOf("{"), doctor.out.lastIndexOf("}") + 1)) as {
      models: Array<{ id: string; fit: string; memory?: { now: string; quant: string; smallerBuild?: string } }>;
    };
    const row = (id: string) => json.models.find((m) => m.id === id)!;
    expect(row("qwen3.5-9b").memory!.now).toBe("fits_now");
    expect(row("gpt-oss-20b").memory!.now).toBe("fits_after_closing_apps");
    // The default build is the largest one this Mac can run (9 Dec 2026), judged on the same reading.
    expect(row("qwen3.6-35b-a3b").memory).toMatchObject({ now: "fits_after_closing_apps", quant: "UD-IQ4_XS" });
    expect(row("qwen3.6-35b-a3b").fit).not.toBe("not_suitable");

    const models = await cli(["models"], BUSY_32);
    expect(models.code).toBe(0);
    expect(models.out).toMatch(/gpt-oss 20B\s+Minimum[^\n]*\n\s+fits after closing apps: free about \d+(\.\d)? GB first/);
    expect(models.out).not.toMatch(/Qwen3\.6 35B-A3B\s+Not suitable/);
    expect(models.out).toMatch(/Qwen3\.6 35B-A3B[^\n]*\n\s+fits after closing apps: free about \d+(\.\d)? GB first/);
    expect(models.out).toMatch(/\d+\s+Qwen3\.5 9B\s+Recommended/);

    // serve: fits now passes the memory check (and stops at the offline download); the others refuse.
    const fits = await cli(["serve", "qwen3.5-9b"], BUSY_32);
    expect(fits.out).not.toMatch(/needs more memory|does not fit in the memory/);
    expect(fits.out).toContain("needs a download, and this run is offline");
    expect((await cli(["serve", "gpt-oss-20b"], BUSY_32)).out).toContain("other applications are using it");
    expect((await cli(["serve", "qwen3.6-35b-a3b"], BUSY_32)).out).toContain("other applications are using it");
    expect((await cli(["serve", "qwen3.6-35b-a3b", "--quant", "Q4_K_M"], BUSY_32)).out).toContain("even with nothing else running");
  }, 120_000);
});
