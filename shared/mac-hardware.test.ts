import { describe, expect, test } from "bun:test";
import {
  mergeMacHardwareFacts,
  parseChipBrand,
  parseIoregGpuCores,
  parseListDevicesMetalMib,
  parseLlamaLogWorkingSetMib,
  parseMemBytes,
  parsePressureLevel,
  parseSwapUsedMib,
  parseVmStatAvailableBytes,
  parseVmStatFileBackedBytes,
  parseVmStatUnavailableFileCacheBytes,
  parseVmStatCountedCacheBytes,
  parseWiredLimitMb,
  sanitizeMacHardwareFacts,
} from "./mac-hardware";

// Captured on the M1 Pro 32 GB dev Mac (read-only probes, 2026-11-26).
const IOREG = `+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X, id 0x1000003c1, registered, matched, active, busy 0 (0 ms), retain 51>
    {
      "IOClass" = "AGXAcceleratorG13X"
      "gpu-core-count" = 14
      "GPUConfigurationVariable" = {"num_gps"=8,"gpu_gen"=13,"num_cores"=16}
      "IOProbeScore" = 10000
    }`;
const VM_STAT = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                5298.
Pages active:                            496265.
Pages inactive:                          494537.
Pages speculative:                         1256.
Pages throttled:                              0.
Pages wired down:                        250247.
Pages purgeable:                           1725.
`;
const SWAP = "total = 19456.00M  used = 18643.19M  free = 812.81M  (encrypted)";
const LIST_DEVICES = `Available devices:
  MTL0: Apple M1 Pro (25559 MiB, 25558 MiB free)
  BLAS: Accelerate (0 MiB, 0 MiB free)`;

describe("macOS probe parsers", () => {
  test("chip brand", () => {
    expect(parseChipBrand("Apple M1 Pro")).toEqual({ family: "M1", tier: "pro" });
    expect(parseChipBrand("Apple M4")).toEqual({ family: "M4", tier: "base" });
    expect(parseChipBrand("Apple M3 Max")).toEqual({ family: "M3", tier: "max" });
    expect(parseChipBrand("Apple M2 Ultra")).toEqual({ family: "M2", tier: "ultra" });
    expect(parseChipBrand("Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz")).toBeNull();
    expect(parseChipBrand("")).toBeNull();
  });

  test("ioreg gpu-core-count", () => {
    expect(parseIoregGpuCores(IOREG)).toBe(14);
    expect(parseIoregGpuCores("no accelerator")).toBeNull();
  });

  test("vm_stat available = free + inactive + speculative + purgeable", () => {
    expect(parseVmStatAvailableBytes(VM_STAT)).toBe((5298 + 494537 + 1256 + 1725) * 16384);
    expect(parseVmStatAvailableBytes("")).toBeNull();
  });

  test("vm_stat file-backed pages (the file cache the local memory policy credits back after reading a model)", () => {
    expect(parseVmStatFileBackedBytes(`${VM_STAT}File-backed pages:                       381022.\n`)).toBe(381022 * 16384);
    expect(parseVmStatFileBackedBytes(VM_STAT)).toBeNull();
    expect(parseVmStatFileBackedBytes("")).toBeNull();
  });

  test("vm_stat file cache not counted as available = file-backed - inactive - speculative - purgeable, clamped at 0", () => {
    const fb = (n: number) => `${VM_STAT}File-backed pages:                       ${n}.\n`;
    expect(parseVmStatUnavailableFileCacheBytes(fb(600000))).toBe((600000 - 494537 - 1256 - 1725) * 16384);
    expect(parseVmStatUnavailableFileCacheBytes(fb(381022))).toBe(0);
    expect(parseVmStatUnavailableFileCacheBytes(VM_STAT)).toBeNull();
    expect(parseVmStatUnavailableFileCacheBytes("")).toBeNull();
  });

  test("vm_stat counted non-free pages = inactive + speculative + purgeable (the resident-credit subtrahend)", () => {
    expect(parseVmStatCountedCacheBytes(VM_STAT)).toBe((494537 + 1256 + 1725) * 16384);
    expect(parseVmStatCountedCacheBytes(VM_STAT)! + 5298 * 16384).toBe(parseVmStatAvailableBytes(VM_STAT)!);
    expect(parseVmStatCountedCacheBytes("")).toBeNull();
  });

  test("swap, pressure, wired limit, memsize", () => {
    expect(parseSwapUsedMib(SWAP)).toBe(18643.19);
    expect(parseSwapUsedMib("total = 2.00G  used = 1.50G  free = 0.50G")).toBe(1536);
    expect(parsePressureLevel("1\n")).toBe("normal");
    expect(parsePressureLevel("2")).toBe("warn");
    expect(parsePressureLevel("4")).toBe("critical");
    expect(parsePressureLevel("3")).toBeNull();
    expect(parseWiredLimitMb("0\n")).toBe(0);
    expect(parseWiredLimitMb("28000")).toBe(28000);
    expect(parseWiredLimitMb("sysctl: unknown oid")).toBeNull();
    expect(parseMemBytes("34359738368\n")).toBe(34359738368);
  });

  test("Metal budget from list-devices and from the llama init log", () => {
    expect(parseListDevicesMetalMib(LIST_DEVICES)).toBe(25559);
    expect(parseListDevicesMetalMib("  CUDA0: NVIDIA RTX PRO 6000 (97887 MiB, 97000 MiB free)")).toBeNull();
    expect(
      parseLlamaLogWorkingSetMib("ggml_metal_device_init: recommendedMaxWorkingSetSize  = 26800.60 MB"),
    ).toBe(25559);
  });
});

describe("sanitizeMacHardwareFacts (hello / heartbeat block)", () => {
  test("old agents: missing or junk block is undefined", () => {
    expect(sanitizeMacHardwareFacts(undefined)).toBeUndefined();
    expect(sanitizeMacHardwareFacts(null)).toBeUndefined();
    expect(sanitizeMacHardwareFacts("x")).toBeUndefined();
    expect(sanitizeMacHardwareFacts([1, 2])).toBeUndefined();
    expect(sanitizeMacHardwareFacts({ unknown: 1 })).toBeUndefined();
  });

  test("new agents: typed fields kept, wrong types dropped", () => {
    const out = sanitizeMacHardwareFacts({
      chipBrand: "Apple M1 Pro",
      chipFamily: "M1",
      chipTier: "pro",
      gpuCores: 14,
      memBytes: 34359738368,
      gpuBudgetMib: 25559,
      gpuBudgetSource: "list_devices",
      wiredLimitMb: 0,
      pressure: "warn",
      swapUsedMib: 18643.19,
      availableGb: 7.6,
      downloadedBuilds: [
        { modelId: "m", quant: "Q4_K_M", file: "m.gguf", sizeBytes: 100, verified: true },
        { modelId: "bad" },
      ],
      measuredDecode: [{ modelId: "m", quant: "Q4_K_M", tokS: 21.1, samples: 3, at: 5 }, { tokS: -1 }],
      chipFamilyX: "ignored",
    });
    expect(out).toEqual({
      chipBrand: "Apple M1 Pro",
      chipFamily: "M1",
      chipTier: "pro",
      gpuCores: 14,
      memBytes: 34359738368,
      gpuBudgetMib: 25559,
      gpuBudgetSource: "list_devices",
      wiredLimitMb: 0,
      pressure: "warn",
      swapUsedMib: 18643.19,
      availableGb: 7.6,
      downloadedBuilds: [{ modelId: "m", quant: "Q4_K_M", file: "m.gguf", sizeBytes: 100, verified: true }],
      measuredDecode: [{ modelId: "m", quant: "Q4_K_M", tokS: 21.1, samples: 3, at: 5 }],
    });
    expect(
      sanitizeMacHardwareFacts({ chipFamily: "M9", pressure: "panic", gpuCores: "14", memBytes: -1 }),
    ).toBeUndefined();
  });

  test("heartbeat merge keeps hello facts and updates live ones", () => {
    const hello = sanitizeMacHardwareFacts({ chipBrand: "Apple M4", pressure: "normal" });
    const hb = sanitizeMacHardwareFacts({ pressure: "critical" });
    expect(mergeMacHardwareFacts(hello, hb)).toEqual({ chipBrand: "Apple M4", pressure: "critical" });
    expect(mergeMacHardwareFacts(hello, undefined)).toEqual(hello);
  });
});
