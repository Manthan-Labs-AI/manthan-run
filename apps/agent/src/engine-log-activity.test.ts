import { describe, expect, test } from "bun:test";
import { activityFromEngineLine, engineLineWatcher, engineStdio } from "./engine-log-activity";

describe("runtime evidence from engine log lines", () => {
  test("vLLM lines map to stages with parsed numbers and fixed wording", () => {
    const load = activityFromEngineLine("vllm", "(EngineCore_DP0 pid=812) INFO 11-29 10:01:02 [gpu_model_runner.py:2100] Starting to load model /root/.cache/x/secret-path...");
    expect(load).toMatchObject({ phase: "model_load", detail: { stage: "model_load" } });
    expect(load!.message).not.toContain("/root");
    const done = activityFromEngineLine("vllm", "INFO [gpu_model_runner.py:2150] Model loading took 66.12 GiB and 88.3 seconds");
    expect(done!.detail.modelMemoryGb).toBe(71);
    expect(activityFromEngineLine("vllm", "INFO [kv_cache_utils.py:900] GPU KV cache size: 1,234,560 tokens")!.detail).toEqual({ stage: "kv_alloc", kvCacheTokens: 1234560 });
    expect(activityFromEngineLine("vllm", "INFO Maximum concurrency for 262,144 tokens per request: 4.71x")!.detail).toEqual({ stage: "kv_alloc", contextTokens: 262144, maxConcurrency: 4.7 });
    expect(activityFromEngineLine("vllm", "INFO:     Uvicorn running on http://0.0.0.0:8000")!.detail.stage).toBe("server_start");
    expect(activityFromEngineLine("vllm", "INFO random line")).toBeNull();
  });

  test("SGLang lines map to stages", () => {
    expect(activityFromEngineLine("sglang", "[TP0] Load weight begin. avail mem=94.10 GB")!.detail.stage).toBe("model_load");
    expect(activityFromEngineLine("sglang", "[TP0] Load weight end. type=Qwen3, dtype=torch.bfloat16, avail mem=20.1 GB, mem usage=72.35 GB.")!.detail.modelMemoryGb).toBe(72.4);
    expect(activityFromEngineLine("sglang", "[TP0] KV Cache is allocated. #tokens: 524288, K size: 6 GB")!.detail).toEqual({ stage: "kv_alloc", kvCacheTokens: 524288 });
  });

  test("the watcher joins split chunks and reports each kind once", () => {
    const w = engineLineWatcher("vllm");
    expect(w("INFO GPU KV cache si")).toEqual([]);
    const a = w("ze: 100 tokens\nINFO GPU KV cache size: 100 tokens\n");
    expect(a.length).toBe(1);
    expect(a[0]!.detail.kvCacheTokens).toBe(100);
  });

  test("escape hatch keeps inherited stdio", () => {
    expect(engineStdio({} as NodeJS.ProcessEnv)).toBe("pipe");
    expect(engineStdio({ MANTHAN_ENGINE_LOG_ACTIVITY: "0" } as NodeJS.ProcessEnv)).toBe("inherit");
  });

  test("a teed engine still writes its output and reports evidence", async () => {
    const sent: string[] = [];
    const child = Bun.spawn(["sh", "-c", "echo 'INFO GPU KV cache size: 42 tokens'; echo 'Uvicorn running on x' 1>&2"], { stdout: "pipe", stderr: "pipe" });
    const { teeEngineOutput } = await import("./engine-log-activity");
    teeEngineOutput(child, "vllm", async (phase) => void sent.push(phase));
    await child.exited;
    await Bun.sleep(50);
    expect(sent.sort()).toEqual(["kv", "server"]);
  });
});

// Startup phases after the weights load (30 Nov 2026). Lines follow vLLM v0.34.0 source formats.
describe("vLLM compile, warmup and graph capture lines", () => {
  const P = "(EngineCore pid=812) INFO 11-30 01:45:02 ";
  test("load, compile, profile and KV lines map to model_load / kv with parsed numbers", () => {
    expect(activityFromEngineLine("vllm", `${P}[gpu/model_runner.py:412] Loading model from scratch...`)!.key).toBe("load_start");
    expect(activityFromEngineLine("vllm", `${P}[default_loader.py:544] Loading weights took 312.45 seconds`)!.message).toBe("Engine read the model weights in 312 s");
    const done = activityFromEngineLine("vllm", `${P}[gpu/model_runner.py:442] Model loading took 158.20 GiB memory and 330.123456 seconds`)!;
    expect(done.message).toBe("Engine loaded the model weights: 158.2 GiB of GPU memory in 330 s");
    expect(done.detail.modelMemoryGb).toBe(169.9);
    const start = activityFromEngineLine("vllm", `${P}[monitor.py:40] Starting torch.compile`)!;
    expect(start).toMatchObject({ key: "compile_start", phase: "model_load", detail: { stage: "model_load", warmup: { step: "compile" } } });
    expect(activityFromEngineLine("vllm", `${P}[backends.py:422] Compiling a graph for compile range (1, 4096) takes 41.20 s`)!.key).toBe("compile_start");
    expect(activityFromEngineLine("vllm", `${P}[monitor.py:20] torch.compile took 96.31 s in total`)!.detail).toEqual({ stage: "model_load", warmup: { step: "compile", seconds: 96.3 } });
    const cached = activityFromEngineLine("vllm", `${P}[backends.py:315] Directly load the compiled graph(s) for compile range (1, 4096) from the cache, took 6.512 s`)!;
    expect(cached.detail).toEqual({ stage: "model_load", warmup: { step: "compile", cached: true, seconds: 6.5 } });
    expect(activityFromEngineLine("vllm", `${P}[monitor.py:92] Initial profiling/warmup run took 12.40 s`)!.detail.warmup).toEqual({ step: "profile", seconds: 12.4 });
    expect(activityFromEngineLine("vllm", `${P}[gpu_worker.py:796] Available KV cache memory: 84.12 GiB`)!).toMatchObject({ key: "kv_mem", phase: "kv" });
  });

  test("the v0.34 combined KV line carries tokens, context and concurrency together", () => {
    const a = activityFromEngineLine("vllm", `${P}[kv_cache_utils.py:1169] GPU KV cache size: 2,345,216 tokens, Maximum concurrency for 262,144 tokens per request: 8.95x`)!;
    expect(a.key).toBe("kv_size");
    expect(a.detail).toEqual({ stage: "kv_alloc", kvCacheTokens: 2345216, contextTokens: 262144, maxConcurrency: 9 });
  });

  test("JIT, DeepGEMM and graph capture progress bars report parsed counts", () => {
    expect(activityFromEngineLine("vllm", `${P}[kernel_warmup.py:294] JIT kernel warmup starting.`)!.detail).toEqual({ stage: "kv_alloc", warmup: { step: "jit" } });
    const jit = activityFromEngineLine("vllm", "JIT kernel warmup (42 compile keys):  50%|#####     | 3/6 [00:20<00:20,  6.70s/kernel, MoeKernel (8 keys)]")!;
    expect(jit).toMatchObject({ key: "jit_p50", detail: { warmup: { step: "jit", done: 3, total: 6 } } });
    expect(activityFromEngineLine("vllm", `${P}[kernel_warmup.py:305] JIT kernel warmup finished in 61.07s.`)!.detail.warmup).toEqual({ step: "jit", seconds: 61.1 });
    const dg = activityFromEngineLine("vllm", "DeepGEMM warmup:  37%|###7      | 123/333 [01:12<02:03,  1.70it/s]")!;
    expect(dg).toMatchObject({ key: "dg_p25", phase: "kv", detail: { stage: "kv_alloc", warmup: { step: "deepgemm", done: 123, total: 333 } } });
    expect(dg.message).toBe("Engine is warming up DeepGEMM kernels: 123 of 333 shapes");
    const g = activityFromEngineLine("vllm", "Capturing CUDA graphs (FULL): 100%|##########| 51/51 [00:09<00:00,  5.44it/s]")!;
    expect(g).toMatchObject({ key: "graphs_full_p100", detail: { warmup: { step: "graphs", done: 51, total: 51 } } });
    expect(activityFromEngineLine("vllm", `${P}[gpu/model_runner.py:1217] Graph capturing finished in 14 secs, took 2.31 GiB`)!.message).toBe("Engine captured GPU graphs in 14 s using 2.3 GiB");
    const eng = activityFromEngineLine("vllm", `${P}[core.py:452] init engine (profile, create kv cache, warmup model) took 402.18 s (compilation: 96.31 s)`)!;
    expect(eng.detail.warmup).toEqual({ step: "engine", seconds: 402.2 });
    expect(eng.message).toBe("Engine finished memory profiling, KV cache and warmup in 402 s (compilation 96 s)");
  });

  test("missing prebuilt FlashInfer kernels are a warning with fixed wording", () => {
    const a = activityFromEngineLine("vllm", "WARNING 11-30 01:44:00 [flashinfer.py:150] FlashInfer's precompiled kernels are missing or do not match flashinfer-python 0.7.3 (flashinfer-cubin 0.7.3, flashinfer-jit-cache not installed). FlashInfer then downloads ...")!;
    expect(a.level).toBe("warn");
    expect(a.message).not.toMatch(/flashinfer|0\.7\.3|download/i);
  });

  test("a progress bar is reported at most once per quarter, through \\r updates", () => {
    const w = engineLineWatcher("vllm");
    const bars = Array.from({ length: 11 }, (_, i) => `DeepGEMM warmup: ${i * 10}%|#| ${i * 10}/100 [00:01<00:01]`).join("\r");
    const out = w(bars + "\n");
    expect(out.map((a) => a.key)).toEqual(["dg_p0", "dg_p25", "dg_p50", "dg_p75", "dg_p100"]);
  });

  test("SGLang matching is unchanged by the vLLM phases", () => {
    expect(activityFromEngineLine("sglang", "DeepGEMM warmup:  37%|###7      | 123/333")).toBeNull();
    expect(activityFromEngineLine("sglang", "Starting torch.compile")).toBeNull();
    expect(activityFromEngineLine("sglang", "[TP0] Capture cuda graph begin. This can take up to several minutes.")!.key).toBe("graphs");
  });

  test("raw engine text never reaches the message: no paths, no ids", () => {
    for (const l of [
      `${P}[backends.py:315] Directly load the compiled graph(s) for compile range (1, 4096) from the cache, took 6.512 s`,
      `${P}[monitor.py:40] Starting torch.compile`,
      "Capturing CUDA graphs (PIECEWISE):  25%|##5       | 13/51 [00:02<00:07]",
    ]) {
      const a = activityFromEngineLine("vllm", l)!;
      expect(a.message).not.toContain("pid=");
      expect(a.message).not.toContain(".py");
    }
  });
});

describe("runtime gate", () => {
  test("only the vLLM and SGLang runtimes tee engine output or send boot events (llama.cpp / Mac untouched)", async () => {
    const { existsSync, readdirSync, readFileSync } = await import("node:fs");
    const { join } = await import("node:path");
    const dirs = [import.meta.dir, join(import.meta.dir, "runtimes")];
    // Boundary refactor (6 Dec 2026): runtime files reach these modules through the extension
    // ports (extension-ports.ts), and platform-extensions.ts registers the implementations. A file
    // counts as a user when it imports a module directly or imports one of its ports.
    const portImport = (src: string, names: string[]): boolean => {
      const m = /import\s*\{([^}]*)\}\s*from "\.\.?\/extension-ports"/.exec(src);
      return !!m && names.some((n) => new RegExp(`\\b${n}\\b`).test(m[1]!));
    };
    // The expected lists name every file of the full build. A build that ships a subset of
    // these modules must still use them from nowhere else: a file that exists must be a user,
    // and no other file may be one. platform-extensions.ts is the build's extension
    // registration, so it counts only where the modules it registers are present.
    const present = (f: string): boolean => dirs.some((d) => existsSync(join(d, f)));
    const expectUsers = (actual: string[], expected: string[]): void => {
      const required = expected.filter((f) => present(f) && (f !== "platform-extensions.ts" || present("fleet-boot-report.ts")));
      expect(actual.sort()).toEqual(required);
    };
    const users: string[] = [];
    for (const d of dirs) {
      for (const f of readdirSync(d)) {
        if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
        const src = readFileSync(join(d, f), "utf8");
        if (
          /from "\.\.?\/(?:\.\.\/)?(?:engine-log-activity|fleet-boot-report|deployment-activity-report)"/.test(src) ||
          portImport(src, ["reportFleetBootEvent", "reportVllmServerFacts", "reportSglangServerFacts", "startModelDownloadReporter"])
        ) users.push(f);
      }
    }
    // The GPU cache / precompiled-kernel / venv modules report runtime
    // preparation; they are themselves used only by the vLLM and SGLang runtimes (asserted below).
    // platform-extensions.ts (was index.ts): only the managed-machine self-stop reports a failed state
    // write (operator event); it is constructed only on a connected Linux GPU machine, never on a Mac.
    // index.ts no longer imports any of them.
    // gpu-artifact-cache.ts: shared kernel artifact restore/collect, called only from the vLLM and SGLang runtimes (asserted below).
    expectUsers(users, ["deployment-activity-report.ts", "engine-log-activity.ts", "flashinfer-precompiled.ts", "gpu-artifact-cache.ts", "gpu-local-cache.ts", "gpu-venv-cache.ts", "platform-extensions.ts", "sglang.ts", "vllm.ts"]);
    const cacheUsers: string[] = [];
    for (const d of dirs) {
      for (const f of readdirSync(d)) {
        if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
        const src = readFileSync(join(d, f), "utf8");
        if (
          /from "\.\.?\/(?:\.\.\/)?(?:gpu-local-cache|flashinfer-precompiled)"/.test(src) ||
          portImport(src, ["prepareGpuCache", "applyGpuCacheEnv", "markEngineReady", "gpuCacheDisabled"])
        ) cacheUsers.push(f);
      }
    }
    expectUsers(cacheUsers, ["gpu-venv-cache.ts", "platform-extensions.ts", "sglang.ts", "vllm.ts"]);
    // The shared artifact cache (restoreArtifacts / collectArtifacts) may be imported only by the vLLM and SGLang runtimes.
    const artifactUsers: string[] = [];
    for (const d of dirs) {
      for (const f of readdirSync(d)) {
        if (!f.endsWith(".ts") || f.endsWith(".test.ts")) continue;
        const src = readFileSync(join(d, f), "utf8");
        if (/from "\.\.?\/(?:\.\.\/)?gpu-artifact-cache"/.test(src) || portImport(src, ["restoreArtifacts", "collectAndReport", "probeCacheFacts"])) artifactUsers.push(f);
      }
    }
    expectUsers(artifactUsers, ["platform-extensions.ts", "sglang.ts", "vllm.ts"]);
  });
});
