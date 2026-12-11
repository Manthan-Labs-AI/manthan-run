import { afterAll, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { MacCatalogEntry } from "../../../shared/mac-catalog-types";
import {
  createMetalBudgetLogScanner,
  detectMacHardware,
  macHardwareWireFacts,
  readMacFileCacheGb,
  readMeasuredDecode,
  recordMeasuredDecode,
  recordMetalBudget,
  rememberSha256,
  resetMacHardwareCache,
  scanDownloadedBuilds,
  setActiveMacWeights,
  setMacBuildScanSource,
  type CommandRunner,
} from "./mac-hardware";
import { getMacHardwareFacts } from "./specs";
import { localRestartAvailableGb } from "../../../shared/local-serve-memory";

const OUT: Record<string, string> = {
  "sysctl -n machdep.cpu.brand_string": "Apple M1 Pro\n",
  "ioreg -rc AGXAccelerator -d1": '"gpu-core-count" = 16\n',
  "sysctl -n hw.memsize": "34359738368\n",
  "sw_vers -productVersion": "15.1.1\n",
  "sysctl -n iogpu.wired_limit_mb": "0\n",
  "sysctl -n kern.memorystatus_vm_pressure_level": "2\n",
  "sysctl -n vm.swapusage": "total = 2048.00M  used = 512.00M  free = 1536.00M\n",
  "vm_stat": "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1000.\nPages inactive: 1000.\nPages speculative: 0.\nPages purgeable: 0.\n",
};

function fakeRunner(over: Record<string, string> = {}): { run: CommandRunner; calls: string[] } {
  const calls: string[] = [];
  const all = { ...OUT, ...over };
  return {
    calls,
    run: (cmd, args) => {
      const k = [cmd, ...args].join(" ");
      calls.push(k);
      return all[k] ?? null;
    },
  };
}

let dir = "";
let prev: string | undefined;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "mac-hw-"));
  prev = process.env.MANTHAN_STATE_DIR;
  process.env.MANTHAN_STATE_DIR = join(dir, "state");
  mkdirSync(process.env.MANTHAN_STATE_DIR, { recursive: true });
});
afterAll(() => {
  if (prev == null) delete process.env.MANTHAN_STATE_DIR;
  else process.env.MANTHAN_STATE_DIR = prev;
  setMacBuildScanSource(null);
  rmSync(dir, { recursive: true, force: true });
});
beforeEach(() => resetMacHardwareCache());

describe("detectMacHardware", () => {
  test("off macOS: null and runs nothing (Linux vLLM agents unchanged)", () => {
    const f = fakeRunner();
    expect(detectMacHardware({ platform: "linux", runner: f.run })).toBeNull();
    expect(macHardwareWireFacts({ platform: "linux", runner: f.run })).toBeUndefined();
    expect(getMacHardwareFacts({ platform: "linux" })).toBeUndefined();
    expect(f.calls).toEqual([]);
    expect(JSON.stringify({ ramTotalGb: 1, macHardware: macHardwareWireFacts({ platform: "linux" }) })).toBe(
      '{"ramTotalGb":1}',
    );
  });

  test("macOS: parses chip, cores, memory, pressure, swap, available", () => {
    const f = fakeRunner();
    const facts = detectMacHardware({ platform: "darwin", runner: f.run, force: true })!;
    expect(facts.chipFamily).toBe("M1");
    expect(facts.chipTier).toBe("pro");
    expect(facts.gpuCores).toBe(16);
    expect(facts.memBytes).toBe(34359738368);
    expect(facts.pressure).toBe("warn");
    expect(facts.swapUsedMib).toBe(512);
    expect(facts.wiredLimitMb).toBe(0);
    expect(facts.gpuBudgetMib).toBeUndefined();
    expect(facts.macosVersion).toBe("15.1.1");
  });

  test("wire block carries the active catalog weights only after the runtime set them", () => {
    const f = fakeRunner();
    setActiveMacWeights(null);
    expect(macHardwareWireFacts({ platform: "darwin", runner: f.run })!.activeWeights).toBeUndefined();
    setActiveMacWeights({ modelId: "qwen3.5-4b", quant: "Q4_K_M", revision: "a".repeat(40), file: "x.gguf", sha256Verified: true });
    resetMacHardwareCache();
    expect(macHardwareWireFacts({ platform: "darwin", runner: f.run })!.activeWeights).toEqual({
      modelId: "qwen3.5-4b", quant: "Q4_K_M", revision: "a".repeat(40), file: "x.gguf", sha256Verified: true,
    });
    setActiveMacWeights(null);
    // Linux payloads stay unchanged even with weights set.
    setActiveMacWeights({ modelId: "m", quant: "q", revision: "b".repeat(40), file: "f", sha256Verified: null });
    expect(macHardwareWireFacts({ platform: "linux", runner: f.run })).toBeUndefined();
    setActiveMacWeights(null);
  });

  test("an unparseable macOS version is dropped", () => {
    const f = fakeRunner({ "sw_vers -productVersion": "garbage\n" });
    expect(detectMacHardware({ platform: "darwin", runner: f.run, force: true })!.macosVersion).toBeUndefined();
  });

  test("static facts probed once per process; live facts cached for 10 s", () => {
    const f = fakeRunner();
    detectMacHardware({ platform: "darwin", runner: f.run });
    detectMacHardware({ platform: "darwin", runner: f.run });
    expect(f.calls.filter((c) => c.includes("brand_string"))).toHaveLength(1);
    expect(f.calls.filter((c) => c === "vm_stat")).toHaveLength(1);
    detectMacHardware({ platform: "darwin", runner: f.run, force: true });
    expect(f.calls.filter((c) => c.includes("brand_string"))).toHaveLength(1);
    expect(f.calls.filter((c) => c === "vm_stat")).toHaveLength(2);
  });

  test("recorded Metal budget is used for the same Mac; wired limit overrides it", () => {
    const f = fakeRunner();
    recordMetalBudget(25559, "list_devices", f.run, "darwin");
    const facts = detectMacHardware({ platform: "darwin", runner: f.run, force: true })!;
    expect(facts.gpuBudgetMib).toBe(25559);
    expect(facts.gpuBudgetSource).toBe("list_devices");
    resetMacHardwareCache();
    const o = fakeRunner({ "sysctl -n iogpu.wired_limit_mb": "28000\n" });
    const over = detectMacHardware({ platform: "darwin", runner: o.run, force: true })!;
    expect(over.gpuBudgetMib).toBe(28000);
    expect(over.gpuBudgetSource).toBe("wired_limit_override");
    resetMacHardwareCache();
    const other = fakeRunner({ "sysctl -n hw.memsize": "17179869184\n" });
    expect(detectMacHardware({ platform: "darwin", runner: other.run, force: true })!.gpuBudgetMib).toBeUndefined();
  });

  test("log scanner records once, across chunk splits", () => {
    const seen: number[] = [];
    const s = createMetalBudgetLogScanner((m) => seen.push(m));
    s.push("ggml_metal_device_init: recommendedMaxWork");
    s.push("ingSetSize  = 26800.60 MB\n");
    s.push("recommendedMaxWorkingSetSize  = 1.00 MB\n");
    expect(seen).toEqual([25559]);
    expect(s.found()).toBe(25559);
  });
});

describe("measured decode", () => {
  test("darwin only, needs 32+ tokens, median of recent samples", () => {
    recordMeasuredDecode({ modelId: "m", quant: "Q4_K_M", tokS: 20, tokensOut: 100, platform: "linux" });
    recordMeasuredDecode({ modelId: "m", quant: "Q4_K_M", tokS: 99, tokensOut: 5, platform: "darwin" });
    expect(readMeasuredDecode()).toEqual([]);
    for (const t of [20, 22, 30]) recordMeasuredDecode({ modelId: "m", quant: "Q4_K_M", tokS: t, tokensOut: 64, platform: "darwin" });
    const [row] = readMeasuredDecode();
    expect(row).toMatchObject({ modelId: "m", quant: "Q4_K_M", tokS: 22, samples: 3 });
  });
});

describe("scanDownloadedBuilds", () => {
  const sha = "c".repeat(64);
  const catalog = [
    {
      id: "m",
      builds: [
        { quant: "Q4_K_M", hfRepo: "r", revision: "x", file: "m-q4.gguf", sizeBytes: 10_000, sha256: sha },
        { quant: "Q8_0", hfRepo: "r", revision: "x", file: "m-q8.gguf", sizeBytes: 50_000, sha256: sha },
        { quant: "Q2_K", hfRepo: "r", revision: "x", file: "Q2/a.gguf", extraFiles: ["Q2/b.gguf"], sizeBytes: 20_000, sha256: sha },
      ],
    },
  ] as unknown as MacCatalogEntry[];

  test("matches by name and size; verified only from a recorded hash; no re-hash", () => {
    const models = join(dir, "models");
    mkdirSync(join(models, "Q2"), { recursive: true });
    writeFileSync(join(models, "m-q4.gguf"), Buffer.alloc(10_000));
    writeFileSync(join(models, "m-q8.gguf"), Buffer.alloc(100)); // partial
    writeFileSync(join(models, "Q2/a.gguf"), Buffer.alloc(10_000));
    writeFileSync(join(models, "Q2/b.gguf"), Buffer.alloc(10_000));
    let rows = scanDownloadedBuilds({ modelsDir: models, catalog, force: true });
    expect(rows.map((r) => [r.quant, r.verified])).toEqual([
      ["Q4_K_M", null],
      ["Q2_K", null],
    ]);
    rememberSha256(join(models, "m-q4.gguf"), sha);
    // Cached for 60 s unless forced.
    expect(scanDownloadedBuilds({ modelsDir: models, catalog })).toBe(rows);
    rows = scanDownloadedBuilds({ modelsDir: models, catalog, force: true });
    expect(rows[0]!.verified).toBe(true);
  });

  test("wire facts include builds only once a scan source is set", () => {
    const f = fakeRunner();
    expect(macHardwareWireFacts({ platform: "darwin", runner: f.run })!.downloadedBuilds).toBeUndefined();
    setMacBuildScanSource({ catalog, modelsDir: join(dir, "models") });
    resetMacHardwareCache();
    const w = macHardwareWireFacts({ platform: "darwin", runner: f.run })!;
    expect(w.downloadedBuilds?.map((b) => b.quant)).toEqual(["Q4_K_M", "Q2_K"]);
    expect(w.measuredDecode?.[0]?.modelId).toBe("m");
  });
});

describe("readMacFileCacheGb (local restart credit)", () => {
  const vm = (p: { free: number; active: number; inactive: number; spec: number; purg: number; file: number }) =>
    `Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: ${p.free}.\nPages active: ${p.active}.\n` +
    `Pages inactive: ${p.inactive}.\nPages speculative: ${p.spec}.\nPages purgeable: ${p.purg}.\nFile-backed pages: ${p.file}.\n`;
  const read = (text: string) => readMacFileCacheGb({ platform: "darwin", runner: (cmd) => (cmd === "vm_stat" ? text : null) });

  test("RC12 regression: a restart of an already-cached model gets the pages its engine moved to active back", () => {
    // Qwen3.6 35B-A3B UD-IQ3_XXS (13.2 GB) on RC12, 8 Dec 2026, 32 GB M1 Pro. First start right after
    // `pull` (the sha256 check had cached the whole file, all inactive): available 21.1 GiB, file-backed
    // 16.8 GiB. 70 s after that run stopped: file-backed unchanged (16.7 GiB), active 5.8 -> 11.5 GiB,
    // available 15.8 GiB, and the restart was refused (needs about 14.3 GB, 13.7 GB left after the
    // 3.44 GB reserve). Crediting only file-cache GROWTH gave 0.
    const before = vm({ free: 219808, active: 383189, inactive: 1141965, spec: 16384, purg: 3867, file: 1101136 });
    const after = vm({ free: 281864, active: 753184, inactive: 732980, spec: 20433, purg: 3102, file: 1095916 });
    const prevFile = read(before)!;
    const nowFile = read(after)!;
    expect(prevFile).toBe(0); // the cached model was all inactive (counted as available)
    expect(nowFile).toBe(5.2); // (1095916 - 732980 - 20433 - 3102) pages, about 5.18 GiB now active (GiB to 0.1)
    const availNow = (281864 + 732980 + 20433 + 3102) / 65536; // about 15.84 GiB
    const credited = localRestartAvailableGb({
      previous: { file: "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf", at: 1_000_000, availableGb: 21.1, fileCacheGb: prevFile },
      file: "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
      now: 1_000_000 + 4 * 60_000,
      availableGb: availNow,
      fileCacheGb: nowFile,
      weightsBytes: 13211155424,
    })!;
    expect(credited).toBeGreaterThan(20.9);
    expect(credited).toBeLessThanOrEqual(21.1); // never above the earlier reading
  });

  test("pages that stayed inactive are not credited; anonymous inactive pages make it read low, never high", () => {
    expect(read(vm({ free: 1000, active: 50000, inactive: 400000, spec: 0, purg: 0, file: 300000 }))).toBe(0);
    expect(read(vm({ free: 1000, active: 500000, inactive: 100000, spec: 1000, purg: 1000, file: 300000 }))).toBe(3); // 198000 pages, about 3.02 GiB
    expect(read("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1.\nPages inactive: 1.\n")).toBeNull();
    expect(readMacFileCacheGb({ platform: "linux", runner: () => "x" })).toBeNull();
  });
});
