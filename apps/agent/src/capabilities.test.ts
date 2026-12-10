import { describe, expect, test, beforeEach } from "bun:test";
import {
  detectMachineCapabilities,
  llamaSlotsApiSupported,
  probeGpuPartitioned,
  selectInferenceRuntime,
  setMachineCapabilitiesForTests,
  type MachineCapabilities,
} from "./capabilities";

const base = (
  over: Partial<MachineCapabilities> = {},
): MachineCapabilities => ({
  platform: "linux",
  arch: "x64",
  ramTotalGb: 64,
  ramFreeGb: 48,
  metalAvailable: false,
  nvidiaVisible: false,
  cudaAvailable: false,
  gpus: [],
  vramTotalGb: 0,
  vramMaxGb: 0,
  gpuPartitioned: false,
  ...over,
});

describe("capabilities / runtime selection", () => {
  beforeEach(() => {
    setMachineCapabilitiesForTests(null);
    delete process.env.MANTHAN_RUNTIME;
    delete process.env.INFERENCE_RUNTIME;
  });

  test("probeGpuPartitioned detects G4 fractional name", () => {
    expect(
      probeGpuPartitioned([
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell DC-2-48Q",
          memoryTotalMiB: 49152,
        },
      ]),
    ).toBe(true);
    expect(
      probeGpuPartitioned([
        { index: 0, name: "NVIDIA L4", memoryTotalMiB: 23034 },
      ]),
    ).toBe(false);
  });

  test("Mac-like caps → llamacpp", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    const sel = selectInferenceRuntime("laguna-xs-2.1", caps);
    expect(sel.kind).toBe("llamacpp");
  });

  test("NVIDIA + Laguna XS → vllm", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "Tesla T4", memoryTotalMiB: 15360 }],
      vramTotalGb: 15,
      vramMaxGb: 15,
    });
    const sel = selectInferenceRuntime("laguna-xs-2.1", caps);
    expect(sel.kind).toBe("vllm");
    expect(sel.reason).toMatch(/NVIDIA/i);
  });

  test("NVIDIA + Laguna S → sglang (opt-in)", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("laguna-s-2.1", caps);
    expect(sel.kind).toBe("sglang");
    expect(sel.reason).toMatch(/SGLang/i);
  });

  test("MANTHAN_RUNTIME=vllm forces Laguna S onto vLLM", () => {
    process.env.MANTHAN_RUNTIME = "vllm";
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    expect(selectInferenceRuntime("laguna-s-2.1", caps).kind).toBe("vllm");
  });

  test("NVIDIA + gpt-oss-120b → sglang (G4 default)", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("gpt-oss-120b", caps);
    expect(sel.kind).toBe("sglang");
    expect(sel.reason).toMatch(/SGLang/i);
  });

  test("NVIDIA + qwen3.5-122b-a10b → sglang", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("qwen3.5-122b-a10b", caps);
    expect(sel.kind).toBe("sglang");
    expect(sel.reason).toMatch(/Qwen3\.5-122B/i);
  });

  test("MANTHAN_RUNTIME=vllm forces gpt-oss onto vLLM", () => {
    process.env.MANTHAN_RUNTIME = "vllm";
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    expect(selectInferenceRuntime("gpt-oss-120b", caps).kind).toBe("vllm");
    expect(() => selectInferenceRuntime("pi05", caps)).toThrow(/no vLLM recipe/i);
  });

  test("MANTHAN_RUNTIME=sglang requires gpt-oss or Laguna recipe", () => {
    process.env.MANTHAN_RUNTIME = "sglang";
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    expect(selectInferenceRuntime("gpt-oss-120b", caps).kind).toBe("sglang");
    expect(selectInferenceRuntime("laguna-s-2.1", caps).kind).toBe("sglang");
    expect(selectInferenceRuntime("qwen3.5-122b-a10b", caps).kind).toBe(
      "sglang",
    );
    expect(selectInferenceRuntime("qwen3-coder-next", caps).kind).toBe(
      "sglang",
    );
    expect(selectInferenceRuntime("mistral-small-4", caps).kind).toBe(
      "sglang",
    );
    expect(selectInferenceRuntime("minimax-m2.7", caps).kind).toBe("sglang");
    expect(selectInferenceRuntime("pi05", caps).kind).toBe("sglang");
    expect(() => selectInferenceRuntime("puzzle-75b-a9b", caps)).toThrow(
      /SGLang recipe/i,
    );
  });

  test("NVIDIA + Puzzle → vllm", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("puzzle-75b-a9b", caps);
    expect(sel.kind).toBe("vllm");
    expect(sel.reason).toMatch(/Puzzle/i);
  });

  test("NVIDIA + Qwen3-Coder-Next → sglang", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("qwen3-coder-next", caps);
    expect(sel.kind).toBe("sglang");
    expect(sel.reason).toMatch(/Qwen3-Coder-Next/i);
  });

  test("NVIDIA + Qwen3-Next-Thinking → vllm", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [
        {
          index: 0,
          name: "NVIDIA RTX Pro 6000 Blackwell",
          memoryTotalMiB: 98304,
        },
      ],
      vramTotalGb: 96,
      vramMaxGb: 96,
    });
    const sel = selectInferenceRuntime("qwen3-next-80b-a3b-thinking", caps);
    expect(sel.kind).toBe("vllm");
    expect(sel.reason).toMatch(/Qwen3-Next-Thinking/i);
  });

  test("Mac + Puzzle throws (vLLM-only)", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(() => selectInferenceRuntime("nemotron-puzzle", caps)).toThrow(
      /NVIDIA/,
    );
  });

  test("Mac + Qwen3-Coder-Next uses the pinned GGUF on llama.cpp (Mac catalog 64 GB tier)", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(selectInferenceRuntime("qwen3-coder-next", caps).kind).toBe("llamacpp");
    // Other NVIDIA-only recipes still refuse a Mac.
    expect(() => selectInferenceRuntime("qwen3-next-80b-a3b-thinking", caps)).toThrow(/NVIDIA/);
  });

  test("Mac + Qwen3-Next-Thinking throws (vLLM-only)", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(() =>
      selectInferenceRuntime("qwen3-next-80b-a3b-thinking", caps),
    ).toThrow(/NVIDIA/);
  });

  test("Mac + gpt-oss-120b throws (vLLM-only)", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(() => selectInferenceRuntime("gpt-oss-120b", caps)).toThrow(/NVIDIA/);
  });

  test("Mac + Laguna S throws (GPU-server only); XS still llamacpp", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(() => selectInferenceRuntime("laguna-s-2.1", caps)).toThrow(/NVIDIA/);
    expect(selectInferenceRuntime("laguna-xs-2.1", caps).kind).toBe("llamacpp");
  });

  test("NVIDIA + non-Laguna model → llamacpp (sidecar path)", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "A100", memoryTotalMiB: 40960 }],
      vramMaxGb: 40,
      vramTotalGb: 40,
    });
    const sel = selectInferenceRuntime("qwen3.5-4b", caps);
    expect(sel.kind).toBe("llamacpp");
    expect(sel.reason).toMatch(/llama\.cpp/i);
  });

  test("MANTHAN_RUNTIME=vllm forces vllm when GPU present", () => {
    process.env.MANTHAN_RUNTIME = "vllm";
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "L4", memoryTotalMiB: 23034 }],
      vramMaxGb: 22.5,
      vramTotalGb: 22.5,
    });
    expect(selectInferenceRuntime("laguna-xs-2.1", caps).kind).toBe("vllm");
  });

  test("MANTHAN_RUNTIME=vllm without GPU throws", () => {
    process.env.MANTHAN_RUNTIME = "vllm";
    expect(() => selectInferenceRuntime("laguna-xs-2.1", base())).toThrow(
      /NVIDIA/,
    );
  });

  test("MANTHAN_RUNTIME=llamacpp wins over NVIDIA", () => {
    process.env.MANTHAN_RUNTIME = "llamacpp";
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "T4", memoryTotalMiB: 15360 }],
      vramMaxGb: 15,
      vramTotalGb: 15,
    });
    expect(selectInferenceRuntime("laguna-xs-2.1", caps).kind).toBe(
      "llamacpp",
    );
  });

  test("llamaSlotsApiSupported: vllm/sglang off, llamacpp on", () => {
    expect(llamaSlotsApiSupported("vllm")).toBe(false);
    expect(llamaSlotsApiSupported("vllm-omni")).toBe(false);
    expect(llamaSlotsApiSupported("sglang")).toBe(false);
    expect(llamaSlotsApiSupported("llamacpp")).toBe(true);
    expect(llamaSlotsApiSupported(undefined)).toBe(true);
  });

  test("NVIDIA + Qwen3-Omni → vllm-omni", () => {
    const caps = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "RTX PRO 6000", memoryTotalMiB: 97856 }],
      vramMaxGb: 96,
      vramTotalGb: 96,
    });
    const sel = selectInferenceRuntime("qwen3-omni-30b-a3b", caps);
    expect(sel.kind).toBe("vllm-omni");
    expect(sel.reason).toMatch(/Omni/i);
  });

  test("Mac + Qwen3-Omni → llamacpp (not vllm-omni)", () => {
    const caps = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(selectInferenceRuntime("qwen3-omni-30b-a3b", caps).kind).toBe(
      "llamacpp",
    );
  });

  test("Qwen3-Omni does not steal Laguna / MiniMax runtimes", () => {
    const nvidia = base({
      nvidiaVisible: true,
      cudaAvailable: true,
      gpus: [{ index: 0, name: "L4", memoryTotalMiB: 23034 }],
      vramMaxGb: 22.5,
      vramTotalGb: 22.5,
    });
    expect(selectInferenceRuntime("laguna-xs-2.1", nvidia).kind).toBe("vllm");
    expect(selectInferenceRuntime("minimax-m2.7", nvidia).kind).toBe("sglang");
    const mac = base({
      platform: "darwin",
      arch: "arm64",
      metalAvailable: true,
    });
    expect(selectInferenceRuntime("laguna-xs-2.1", mac).kind).toBe("llamacpp");
  });

  test("detectMachineCapabilities returns stable shape", () => {
    const caps = detectMachineCapabilities({ force: true });
    expect(caps.platform).toBeTruthy();
    expect(typeof caps.ramTotalGb).toBe("number");
    expect(Array.isArray(caps.gpus)).toBe(true);
  });
});
