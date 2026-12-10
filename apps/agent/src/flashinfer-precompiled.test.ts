import { describe, expect, test } from "bun:test";
import { ensureFlashinferPrecompiled, flashinferInstallArgv, flashinferPrecompiledPlan, hasProviderFor, jitCacheCudaTag, staleJitCache, type Runner } from "./flashinfer-precompiled";

describe("FlashInfer precompiled gate", () => {
  test("vLLM 0.34 venv on B300: flashinfer 0.7.3, torch CUDA 13.0, SM103 -> sm103a provider", () => {
    const p = flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: "13.0", computeCap: "10.3", env: {} });
    expect(p).toEqual({ install: true, mode: "provider", flashinferVersion: "0.7.3", cudaTag: "cu130", arch: "sm103a", smArg: "103", approxBytes: 340_787_226 });
    if (p.install) expect(flashinferInstallArgv(p)).toEqual(["-m", "flashinfer", "install-jit-cache-wheel", "--sm", "103"]);
  });
  test("SGLang 0.5.23 venv (flashinfer 0.7.2, cu130) on RTX PRO 6000: sm120f, size unknown", () => {
    const p = flashinferPrecompiledPlan({ flashinferVersion: "0.7.2", torchCuda: "13.0", computeCap: "12.0", env: {} });
    expect(p.install && p.arch).toBe("sm120f");
    expect(p.install && p.approxBytes).toBeNull();
  });
  test("unsupported CUDA tag: no wheels below 12.9 for 0.7.x, none guessed for 14", () => {
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: "12.8", computeCap: "9.0", env: {} }).install).toBe(false);
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: "14.0", computeCap: "9.0", env: {} }).install).toBe(false);
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: null, computeCap: "9.0", env: {} }).install).toBe(false);
    expect(jitCacheCudaTag("12.9", false)).toBe("cu129");
    expect(jitCacheCudaTag("13.1", false)).toBe("cu130");
  });
  test("unknown or uncovered arch is gated", () => {
    for (const cap of ["7.0", "11.0", "", null]) {
      expect(flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: "13.0", computeCap: cap, env: {} }).install).toBe(false);
    }
  });
  test("escape hatch MANTHAN_FLASHINFER_PRECOMPILED=0", () => {
    const p = flashinferPrecompiledPlan({ flashinferVersion: "0.7.3", torchCuda: "13.0", computeCap: "10.3", env: { MANTHAN_FLASHINFER_PRECOMPILED: "0" } });
    expect(p).toEqual({ install: false, reason: "disabled by MANTHAN_FLASHINFER_PRECOMPILED=0" });
  });
  test("fleet default 0.6.16.post4: monolithic wheel only on opt-in and only for a listed arch", () => {
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.6.16.post4", torchCuda: "13.0", computeCap: "12.0", env: {} }).install).toBe(false);
    const on = { MANTHAN_FLASHINFER_PRECOMPILED: "1" };
    const p = flashinferPrecompiledPlan({ flashinferVersion: "0.6.16.post4", torchCuda: "13.0", computeCap: "12.0", env: on });
    expect(p.install && p.mode).toBe("monolithic");
    if (p.install) expect(flashinferInstallArgv(p)).toEqual(["-m", "pip", "install", "--no-deps", "flashinfer-jit-cache==0.6.16.post4+cu130", "--index-url", "https://flashinfer.ai/whl/cu130"]);
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.6.16.post4", torchCuda: "12.8", computeCap: "10.3", env: on }).install).toBe(false); // cu128 list lacks 10.3a
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.6.16.post4", torchCuda: "13.0", computeCap: "8.6", env: on }).install).toBe(false);
    expect(flashinferPrecompiledPlan({ flashinferVersion: "0.6.15", torchCuda: "13.0", computeCap: "9.0", env: on }).install).toBe(false);
  });
});

const probe = (o: Record<string, unknown>) => `MANTHAN_PROBE ${JSON.stringify({ fi: "0.7.3", shim: null, providers: [], cuda: "13.0", cap: "10.3", ...o })}\n`;

describe("ensureFlashinferPrecompiled never fails a boot", () => {
  const rec = () => {
    const out: { message: string; level?: string; detail?: unknown }[] = [];
    return { out, report: (async (_p: string, message: string, e: { level?: string; detail?: unknown } = {}) => void out.push({ message, level: e.level, detail: e.detail })) as never };
  };
  test("installs, verifies and reports size and seconds", async () => {
    const calls: string[][] = [];
    let t = 0;
    const run: Runner = async (argv) => {
      calls.push(argv);
      if (argv[1] === "-c" && argv[2]!.includes("MANTHAN_PROBE")) return { code: 0, stdout: probe({}) };
      if (argv.includes("install-jit-cache-wheel")) {
        t += 31_000;
        return { code: 0, stdout: "" };
      }
      if (argv[1] === "-c") return { code: 0, stdout: 'MANTHAN_VERIFY {"bytes": 912000000}\n' };
      return { code: 0, stdout: "" };
    };
    const r = rec();
    const out = await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: r.report, now: () => t });
    expect(out).toEqual({ status: "installed", bytes: 912_000_000, seconds: 31 });
    expect(r.out[0]!.message).toBe("Installing precompiled GPU kernels for this GPU (about 0.3 GB)");
    expect(r.out[1]!.message).toBe("Installed precompiled GPU kernels for this GPU: 0.91 GB in 31 s");
    expect(r.out[1]!.detail).toEqual({ stage: "runtime_install", cache: { kind: "precompiled", bytes: 912_000_000, seconds: 31 } });
  });
  test("install failure removes partial kernels and warns", async () => {
    const calls: string[][] = [];
    const run: Runner = async (argv) => {
      calls.push(argv);
      if (argv[1] === "-c") return { code: 0, stdout: probe({}) };
      if (argv.includes("install-jit-cache-wheel")) return { code: 1, stdout: "" };
      return { code: 0, stdout: "" };
    };
    const r = rec();
    const out = await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: r.report });
    expect(out.status).toBe("failed");
    expect(calls.some((c) => c.includes("uninstall") && c.includes("flashinfer-jit-cache-sm103a"))).toBe(true);
    expect(r.out.at(-1)!.level).toBe("warn");
  });
  test("already installed for this version: nothing to do, nothing reported", async () => {
    const run: Runner = async () => ({ code: 0, stdout: probe({ shim: "0.7.3+cu130", providers: ["flashinfer-jit-cache-sm103a"] }) });
    const r = rec();
    expect(await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: r.report })).toEqual({ status: "present" });
    expect(r.out).toHaveLength(0);
  });
  test("unsupported venv, broken probe, or escape hatch: skipped silently", async () => {
    const r = rec();
    expect((await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run: async () => ({ code: 0, stdout: probe({ cuda: "12.4" }) }), report: r.report })).status).toBe("skipped");
    expect((await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run: async () => ({ code: 1, stdout: "" }), report: r.report })).status).toBe("skipped");
    let ran = false;
    expect((await ensureFlashinferPrecompiled("/v/bin/python", { env: { MANTHAN_FLASHINFER_PRECOMPILED: "0" }, run: async () => ((ran = true), { code: 0, stdout: "" }), report: r.report })).status).toBe("skipped");
    expect(ran).toBe(false);
    expect(r.out).toHaveLength(0);
  });
});

describe("existing model recipe unchanged (env-only change)", () => {
  test("DeepSeek V4 Flash 0731 on B300 keeps its vLLM flags and preset env", async () => {
    const { buildVllmServeArgs, resolveVllmPreset } = await import("./runtimes/vllm");
    const saved = process.env.VLLM_CUDAGRAPH_PROFILE;
    process.env.VLLM_CUDAGRAPH_PROFILE = "graphs";
    try {
      const p = resolveVllmPreset("deepseek-v4-flash-0731-selfhost");
      const argv = buildVllmServeArgs({
        hfRepo: p.vllm.hfRepo, port: 8080, host: "127.0.0.1", maxModelLen: 262_144, maxNumSeqs: 4,
        servedModelName: p.vllm.servedModelName, toolParser: p.vllm.toolParser, reasoningParser: p.vllm.reasoningParser,
        extraArgs: p.vllm.extraArgs, gpuCount: 1, serveSubcommand: true,
      });
      expect(argv).toContain("--no-enable-flashinfer-autotune");
      expect(argv).not.toContain("--enforce-eager");
      const env = p.vllm.env || {};
      for (const k of ["VLLM_CACHE_ROOT", "DG_JIT_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "TRITON_CACHE_DIR", "VLLM_DEEP_GEMM_WARMUP", "VLLM_ENFORCE_EAGER"]) expect(env[k]).toBeUndefined();
    } finally {
      if (saved === undefined) delete process.env.VLLM_CUDAGRAPH_PROFILE;
      else process.env.VLLM_CUDAGRAPH_PROFILE = saved;
    }
  });
});

describe("jit-cache compatibility", () => {
  test("a provider for another GPU arch is not 'present': the provider for this GPU is installed", async () => {
    const calls: string[][] = [];
    const run: Runner = async (argv) => {
      calls.push(argv);
      if (argv[1] === "-c" && argv[2]!.includes("MANTHAN_PROBE")) return { code: 0, stdout: probe({ shim: "0.7.3+cu130", providers: ["flashinfer-jit-cache-sm100a"] }) };
      if (argv[1] === "-c") return { code: 0, stdout: 'MANTHAN_VERIFY {"bytes": 1}\n' };
      return { code: 0, stdout: "" };
    };
    const out = await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: (async () => {}) as never });
    expect(out.status).toBe("installed");
    expect(calls.some((c) => c.includes("install-jit-cache-wheel") && c.includes("103"))).toBe(true);
    expect(hasProviderFor(["flashinfer-jit-cache-sm103a"], "sm103a")).toBe(true);
    expect(hasProviderFor(["flashinfer-jit-cache-sm100a"], "sm103a")).toBe(false);
  });

  test("a jit-cache of another FlashInfer version is removed even when nothing is installed", async () => {
    const calls: string[][] = [];
    const run: Runner = async (argv) => {
      calls.push(argv);
      if (argv[1] === "-c") return { code: 0, stdout: probe({ fi: "0.7.4", shim: "0.7.3+cu130", providers: ["flashinfer-jit-cache-sm103a"], cuda: "12.4" }) };
      return { code: 0, stdout: "" };
    };
    const out = await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: (async () => {}) as never });
    expect(out.status).toBe("skipped");
    expect(calls.some((c) => c.includes("uninstall") && c.includes("flashinfer-jit-cache") && c.includes("flashinfer-jit-cache-sm103a"))).toBe(true);
    expect(staleJitCache({ fi: "0.7.3", shim: "0.7.3+cu130" })).toBe(false);
    expect(staleJitCache({ fi: "0.7.3", shim: null })).toBe(false);
  });

  test("a matching jit-cache is left alone when the plan does not install", async () => {
    const calls: string[][] = [];
    const run: Runner = async (argv) => {
      calls.push(argv);
      return { code: 0, stdout: probe({ shim: "0.7.3+cu130", providers: ["flashinfer-jit-cache-sm103a"], cap: "7.0" }) };
    };
    expect((await ensureFlashinferPrecompiled("/v/bin/python", { env: {}, run, report: (async () => {}) as never })).status).toBe("skipped");
    expect(calls.some((c) => c.includes("uninstall"))).toBe(false);
  });
});
