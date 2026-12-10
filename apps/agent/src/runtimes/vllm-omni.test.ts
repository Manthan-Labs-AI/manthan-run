import { describe, expect, test } from "bun:test";
import { writeFileSync, unlinkSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  applyOmniVllmBinEnv,
  buildQwen3OmniSingleGpuStageOverrides,
  QWEN3_OMNI_30B_VLLM,
  resolveQwen3OmniVllmPreset,
} from "./vllm-omni";
import {
  applyQwen3OmniContextCap,
  buildVllmServeArgs,
  QWEN3_OMNI_SINGLE_GPU_CTX_CAP,
  resolveVllmPreset,
} from "./vllm";
import type { WorkerContextResolution } from "../../../../shared/worker-context";

describe("Qwen3-Omni vLLM-Omni preset", () => {
  test("resolveQwen3OmniVllmPreset pins HF Instruct + --omni", () => {
    const p = resolveQwen3OmniVllmPreset("qwen3-omni-30b-a3b");
    expect(p?.modelId).toBe("qwen3-omni-30b-a3b");
    expect(p?.vllm.hfRepo).toBe("Qwen/Qwen3-Omni-30B-A3B-Instruct");
    expect(p?.vllm.extraArgs).toContain("--omni");
    expect(p?.vllm.extraArgs).toContain("triton");
    expect(p?.vllm.extraArgs).not.toContain("--trust-remote-code");
    expect(p?.vllm.extraArgs).not.toContain("--gpu-memory-utilization");
  });

  test("resolveVllmPreset routes Omni aliases", () => {
    const p = resolveVllmPreset("qwen3-omni");
    expect(p.modelId).toBe("qwen3-omni-30b-a3b");
    expect(p.vllm.extraArgs).toContain("--omni");
  });

  test("Omni --omni stays off MiniMax / Laguna recipes", () => {
    const mm = resolveVllmPreset("minimax-m2.7");
    expect(mm.vllm.extraArgs || []).not.toContain("--omni");
    const lag = resolveVllmPreset("laguna-s-2.1");
    expect(lag.vllm.extraArgs || []).not.toContain("--omni");
  });

  test("VLLM_OMNI_REALTIME adds --no-async-chunk", () => {
    process.env.VLLM_OMNI_REALTIME = "1";
    try {
      const p = resolveQwen3OmniVllmPreset("qwen3-omni-30b-a3b");
      expect(p?.vllm.extraArgs).toContain("--no-async-chunk");
    } finally {
      delete process.env.VLLM_OMNI_REALTIME;
    }
  });

  test("applyOmniVllmBinEnv ignores stock VLLM_BIN outside Omni home", () => {
    const prevBin = process.env.VLLM_BIN;
    const prevHome = process.env.VLLM_OMNI_HOME;
    const fakeStock = join(tmpdir(), `fake-stock-vllm-${process.pid}`);
    writeFileSync(fakeStock, "#!/bin/true\n", { mode: 0o755 });
    process.env.VLLM_OMNI_HOME = join(tmpdir(), "manthan-omni-home-missing");
    process.env.VLLM_BIN = fakeStock;
    try {
      expect(applyOmniVllmBinEnv()).toBeNull();
    } finally {
      try {
        unlinkSync(fakeStock);
      } catch {
        /* ignore */
      }
      if (prevBin === undefined) delete process.env.VLLM_BIN;
      else process.env.VLLM_BIN = prevBin;
      if (prevHome === undefined) delete process.env.VLLM_OMNI_HOME;
      else process.env.VLLM_OMNI_HOME = prevHome;
    }
  });

  test("Omni 1×GPU uses thinker-only deploy-config by default", () => {
    const prevOmniApc = process.env.VLLM_OMNI_ENABLE_PREFIX_CACHE;
    const prevFull = process.env.VLLM_OMNI_FULL;
    const prevRt = process.env.VLLM_OMNI_REALTIME;
    const prevStage = process.env.VLLM_OMNI_STAGE_OVERRIDES;
    delete process.env.VLLM_OMNI_ENABLE_PREFIX_CACHE;
    delete process.env.VLLM_OMNI_FULL;
    delete process.env.VLLM_OMNI_REALTIME;
    delete process.env.VLLM_OMNI_STAGE_OVERRIDES;
    try {
      const args = buildVllmServeArgs({
        hfRepo: QWEN3_OMNI_30B_VLLM.hfRepo,
        port: 8080,
        host: "127.0.0.1",
        maxModelLen: QWEN3_OMNI_SINGLE_GPU_CTX_CAP,
        maxNumSeqs: 1,
        servedModelName: "qwen3-omni-30b-a3b",
        serveSubcommand: true,
        gpuCount: 1,
        extraArgs: QWEN3_OMNI_30B_VLLM.extraArgs,
        toolParser: QWEN3_OMNI_30B_VLLM.toolParser,
      });
      expect(args).toContain("--omni");
      expect(args).toContain("--deploy-config");
      expect(args[args.indexOf("--deploy-config") + 1]).toContain(
        "qwen3-omni-g4-1gpu-thinker.yaml",
      );
      expect(args).toContain("--moe-backend");
      expect(args[args.indexOf("--moe-backend") + 1]).toBe("triton");
      expect(args).not.toContain("--enable-prefix-caching");
      const cfg = JSON.parse(args[args.indexOf("--compilation-config") + 1]!);
      expect(cfg.cudagraph_mode).toBe("NONE");
    } finally {
      if (prevOmniApc === undefined) delete process.env.VLLM_OMNI_ENABLE_PREFIX_CACHE;
      else process.env.VLLM_OMNI_ENABLE_PREFIX_CACHE = prevOmniApc;
      if (prevFull === undefined) delete process.env.VLLM_OMNI_FULL;
      else process.env.VLLM_OMNI_FULL = prevFull;
      if (prevRt === undefined) delete process.env.VLLM_OMNI_REALTIME;
      else process.env.VLLM_OMNI_REALTIME = prevRt;
      if (prevStage === undefined) delete process.env.VLLM_OMNI_STAGE_OVERRIDES;
      else process.env.VLLM_OMNI_STAGE_OVERRIDES = prevStage;
    }
  });

  test("Omni 1×GPU VLLM_OMNI_FULL uses full deploy-config", () => {
    const prev = process.env.VLLM_OMNI_FULL;
    process.env.VLLM_OMNI_FULL = "1";
    try {
      const args = buildVllmServeArgs({
        hfRepo: QWEN3_OMNI_30B_VLLM.hfRepo,
        port: 8080,
        host: "127.0.0.1",
        maxModelLen: QWEN3_OMNI_SINGLE_GPU_CTX_CAP,
        maxNumSeqs: 1,
        servedModelName: "qwen3-omni-30b-a3b",
        serveSubcommand: true,
        gpuCount: 1,
        extraArgs: QWEN3_OMNI_30B_VLLM.extraArgs,
        toolParser: QWEN3_OMNI_30B_VLLM.toolParser,
      });
      expect(args[args.indexOf("--deploy-config") + 1]).toContain(
        "qwen3-omni-g4-1gpu-full.yaml",
      );
    } finally {
      if (prev === undefined) delete process.env.VLLM_OMNI_FULL;
      else process.env.VLLM_OMNI_FULL = prev;
    }
  });

  test("Omni 1×GPU VLLM_OMNI_REALTIME implies full deploy-config", () => {
    const prevFull = process.env.VLLM_OMNI_FULL;
    const prevRt = process.env.VLLM_OMNI_REALTIME;
    delete process.env.VLLM_OMNI_FULL;
    process.env.VLLM_OMNI_REALTIME = "1";
    try {
      const args = buildVllmServeArgs({
        hfRepo: QWEN3_OMNI_30B_VLLM.hfRepo,
        port: 8080,
        host: "127.0.0.1",
        maxModelLen: QWEN3_OMNI_SINGLE_GPU_CTX_CAP,
        maxNumSeqs: 1,
        servedModelName: "qwen3-omni-30b-a3b",
        serveSubcommand: true,
        gpuCount: 1,
        extraArgs: QWEN3_OMNI_30B_VLLM.extraArgs,
        toolParser: QWEN3_OMNI_30B_VLLM.toolParser,
      });
      expect(args[args.indexOf("--deploy-config") + 1]).toContain(
        "qwen3-omni-g4-1gpu-full.yaml",
      );
    } finally {
      if (prevFull === undefined) delete process.env.VLLM_OMNI_FULL;
      else process.env.VLLM_OMNI_FULL = prevFull;
      if (prevRt === undefined) delete process.env.VLLM_OMNI_REALTIME;
      else process.env.VLLM_OMNI_REALTIME = prevRt;
    }
  });

  test("Omni 2×GPU does not inject 1×G4 deploy-config", () => {
    const args = buildVllmServeArgs({
      hfRepo: QWEN3_OMNI_30B_VLLM.hfRepo,
      port: 8080,
      host: "127.0.0.1",
      maxModelLen: QWEN3_OMNI_SINGLE_GPU_CTX_CAP,
      maxNumSeqs: 1,
      servedModelName: "qwen3-omni-30b-a3b",
      serveSubcommand: true,
      gpuCount: 2,
      extraArgs: QWEN3_OMNI_30B_VLLM.extraArgs,
      toolParser: QWEN3_OMNI_30B_VLLM.toolParser,
    });
    expect(args).not.toContain("--deploy-config");
    expect(args).not.toContain("--stage-overrides");
  });

  test("buildQwen3OmniSingleGpuStageOverrides honors VLLM_OMNI_STAGE_OVERRIDES", () => {
    const prev = process.env.VLLM_OMNI_STAGE_OVERRIDES;
    process.env.VLLM_OMNI_STAGE_OVERRIDES = '{"0":{"devices":"0"}}';
    try {
      expect(buildQwen3OmniSingleGpuStageOverrides()).toBe(
        '{"0":{"devices":"0"}}',
      );
    } finally {
      if (prev === undefined) delete process.env.VLLM_OMNI_STAGE_OVERRIDES;
      else process.env.VLLM_OMNI_STAGE_OVERRIDES = prev;
    }
  });

  test("applyQwen3OmniContextCap clamps to 8192 unless override", () => {
    const res: WorkerContextResolution = {
      requested: 32768,
      effective: 32768,
      ceiling: 262_144,
      source: "default",
      clamped: false,
    };
    const capped = applyQwen3OmniContextCap("qwen3-omni-30b-a3b", res, {});
    expect(capped.effective).toBe(8192);
    expect(capped.clamped).toBe(true);
    // Shared fleet VLLM_MAX_MODEL_LEN must not bypass Omni cap.
    expect(
      applyQwen3OmniContextCap("qwen3-omni-30b-a3b", res, {
        VLLM_MAX_MODEL_LEN: "65536",
      } as NodeJS.ProcessEnv).effective,
    ).toBe(8192);
    const raised = applyQwen3OmniContextCap("qwen3-omni-30b-a3b", res, {
      VLLM_OMNI_MAX_MODEL_LEN: "16384",
    } as NodeJS.ProcessEnv);
    expect(raised.effective).toBe(16384);
    expect(
      applyQwen3OmniContextCap("laguna-s-2.1", res, {}).effective,
    ).toBe(32768);
  });
});
