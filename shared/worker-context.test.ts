import { describe, expect, test } from "bun:test";
import {
  resolveWorkerContext,
  vramContextCeiling,
} from "./worker-context";

describe("vramContextCeiling", () => {
  test("tiers", () => {
    expect(vramContextCeiling(0)).toBe(65_536);
    expect(vramContextCeiling(15)).toBe(8_192);
    expect(vramContextCeiling(22.5)).toBe(16_384);
    expect(vramContextCeiling(39)).toBe(16_384);
    expect(vramContextCeiling(40)).toBe(32_768);
    expect(vramContextCeiling(47)).toBe(32_768);
    expect(vramContextCeiling(48)).toBe(65_536);
    expect(vramContextCeiling(79)).toBe(65_536);
    expect(vramContextCeiling(80)).toBe(131_072);
    expect(vramContextCeiling(94)).toBe(131_072);
    expect(vramContextCeiling(96)).toBe(262_144);
    // RTX PRO 6000 "96GB" measures 97,887 MiB = 95.6 GiB.
    expect(vramContextCeiling(95.6)).toBe(262_144);
  });
});

describe("resolveWorkerContext", () => {
  test("admin desired wins over env and default", () => {
    const r = resolveWorkerContext({
      desired: 65_536,
      env: { VLLM_MAX_MODEL_LEN: "32768", LLAMA_CTX: "16384" },
      vramMaxGb: 96,
      runtime: "vllm",
    });
    expect(r.source).toBe("admin");
    expect(r.requested).toBe(65_536);
    expect(r.effective).toBe(65_536);
    expect(r.clamped).toBe(false);
  });

  test("clamps admin 230k on mid G4 VRAM with clear reason", () => {
    const r = resolveWorkerContext({
      desired: 230_000,
      env: {},
      vramMaxGb: 48,
      runtime: "vllm",
    });
    expect(r.requested).toBe(230_000);
    expect(r.ceiling).toBe(65_536);
    expect(r.effective).toBe(65_536);
    expect(r.clamped).toBe(true);
    expect(r.clamp_reason).toMatch(/requested 230/);
    expect(r.clamp_reason).toMatch(/capped at 65/);
  });

  test("default 32768 when admin unset (high VRAM)", () => {
    const r = resolveWorkerContext({
      env: {},
      vramMaxGb: 96,
      runtime: "vllm",
    });
    expect(r.source).toBe("default");
    expect(r.effective).toBe(32_768);
  });

  test("VLLM_MAX_MODEL_LEN when admin unset", () => {
    const r = resolveWorkerContext({
      env: { VLLM_MAX_MODEL_LEN: "16384" },
      vramMaxGb: 96,
      runtime: "vllm",
    });
    expect(r.source).toBe("env_vllm");
    expect(r.effective).toBe(16_384);
  });

  test("Mac llama: admin raises n_ctx without NVIDIA ceiling", () => {
    const r = resolveWorkerContext({
      desired: 131_072,
      env: { LLAMA_CTX: "32768" },
      vramMaxGb: 0,
      runtime: "llamacpp",
      applyVramCeiling: false,
    });
    expect(r.source).toBe("admin");
    expect(r.effective).toBe(131_072);
    expect(r.clamped).toBe(false);
  });

  test("mid VRAM default caps at 16k", () => {
    const r = resolveWorkerContext({
      env: { LLAMA_CTX: "65536" },
      vramMaxGb: 22.5,
      runtime: "vllm",
    });
    expect(r.requested).toBe(65_536);
    expect(r.effective).toBe(16_384);
    expect(r.clamped).toBe(true);
  });

  test("modelRecommendedContext wins over blind 32k default", () => {
    const r = resolveWorkerContext({
      env: {},
      vramMaxGb: 0,
      runtime: "llamacpp",
      applyVramCeiling: false,
      modelRecommendedContext: 131_072,
    });
    expect(r.source).toBe("model_native");
    expect(r.effective).toBe(131_072);
  });

  test("env LLAMA_CTX still beats model recommendation", () => {
    const r = resolveWorkerContext({
      env: { LLAMA_CTX: "65536" },
      vramMaxGb: 0,
      runtime: "llamacpp",
      applyVramCeiling: false,
      modelRecommendedContext: 262_144,
    });
    expect(r.source).toBe("env_llama");
    expect(r.effective).toBe(65_536);
  });
});

describe("resolveWorkerContext measuredCeiling", () => {
  test("replaces the generic VRAM rung when set; null keeps it", () => {
    const env = { VLLM_MAX_MODEL_LEN: "32768" } as NodeJS.ProcessEnv;
    expect(resolveWorkerContext({ env, vramMaxGb: 22.5, runtime: "vllm", measuredCeiling: 32_768 }).effective).toBe(32_768);
    expect(resolveWorkerContext({ env, vramMaxGb: 22.5, runtime: "vllm", measuredCeiling: null }).effective).toBe(16_384);
    expect(resolveWorkerContext({ env, vramMaxGb: 22.5, runtime: "vllm" }).effective).toBe(16_384);
  });
  test("ignored when the VRAM ceiling is off (Mac llama.cpp)", () => {
    const env = { LLAMA_CTX: "131072" } as NodeJS.ProcessEnv;
    expect(resolveWorkerContext({ env, runtime: "llamacpp", applyVramCeiling: false, measuredCeiling: 32_768 }).effective).toBe(131_072);
  });
});
