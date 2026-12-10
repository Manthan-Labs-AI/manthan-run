import { describe, expect, test, afterEach } from "bun:test";
import {
  resolveSidecarPlacement,
  sidecarPlacementEnv,
  sidecarReasoningEnv,
} from "./sidecar-placement";

describe("sidecar GPU placement", () => {
  const prev: Record<string, string | undefined> = {};
  afterEach(() => {
    for (const k of [
      "SIDECAR_N_GPU_LAYERS",
      "SIDECAR_DEVICE",
      "SIDECAR_FORCE_CPU",
      "SIDECAR_ALLOW_SHARED_GPU",
      "LLAMA_DEVICE",
      "LLAMA_ARG_DEVICE",
      "SIDECAR_REASONING",
      "LLAMA_REASONING",
    ]) {
      // Only keys this test stashed. Deleting an unstashed key wiped LLAMA_REASONING=on from
      // .env for every later file in the run (mellum-swa-full then saw reasoning off).
      if (!(k in prev)) continue;
      if (prev[k] === undefined) delete process.env[k];
      else process.env[k] = prev[k]!;
      delete prev[k];
    }
  });

  function stash(k: string) {
    if (!(k in prev)) prev[k] = process.env[k];
  }

  test("defaults to GPU ngl=99", () => {
    stash("SIDECAR_N_GPU_LAYERS");
    delete process.env.SIDECAR_N_GPU_LAYERS;
    stash("SIDECAR_DEVICE");
    delete process.env.SIDECAR_DEVICE;
    const p = resolveSidecarPlacement();
    expect(p.ngl).toBe("99");
    expect(p.reason).not.toBe("explicit_cpu");
  });

  test("explicit CPU via SIDECAR_FORCE_CPU", () => {
    stash("SIDECAR_FORCE_CPU");
    process.env.SIDECAR_FORCE_CPU = "1";
    const p = resolveSidecarPlacement();
    expect(p.ngl).toBe("0");
    expect(p.reason).toBe("force_cpu");
  });

  test("vLLM single GPU defaults to CPU sidecar", () => {
    stash("SIDECAR_N_GPU_LAYERS");
    delete process.env.SIDECAR_N_GPU_LAYERS;
    const p = resolveSidecarPlacement({
      mainRuntimeKind: "vllm",
      gpuCount: 1,
    });
    expect(p.ngl).toBe("0");
    expect(p.reason).toBe("vllm_single_gpu_cpu");
  });

  test("Mac ignores shared .env ngl=0", () => {
    stash("SIDECAR_N_GPU_LAYERS");
    process.env.SIDECAR_N_GPU_LAYERS = "0";
    const p = resolveSidecarPlacement({ mainRuntimeKind: "llamacpp" });
    expect(p.ngl).toBe("99");
    expect(p.reason).not.toBe("explicit_cpu");
  });

  test("explicit device wins", () => {
    stash("SIDECAR_N_GPU_LAYERS");
    stash("SIDECAR_DEVICE");
    process.env.SIDECAR_N_GPU_LAYERS = "40";
    process.env.SIDECAR_DEVICE = "MTL1";
    const p = resolveSidecarPlacement();
    expect(p).toEqual({
      ngl: "40",
      device: "MTL1",
      reason: "explicit_device",
    });
  });

  test("placement env sets LLAMA_NGL", () => {
    const env = sidecarPlacementEnv({
      ngl: "99",
      device: "CUDA1",
      reason: "secondary_cuda",
    });
    expect(env.LLAMA_NGL).toBe("99");
    expect(env.LLAMA_ARG_DEVICE).toBe("CUDA1");
  });

  test("reasoning defaults off for compress", () => {
    stash("SIDECAR_REASONING");
    delete process.env.SIDECAR_REASONING;
    const env = sidecarReasoningEnv();
    expect(env.LLAMA_REASONING).toBe("off");
    expect(env.LLAMA_REASONING_BUDGET).toBe("0");
  });
});
