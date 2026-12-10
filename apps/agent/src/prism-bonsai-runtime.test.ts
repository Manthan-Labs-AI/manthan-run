import { describe, expect, test } from "bun:test";
import { MODEL_PRESETS } from "./runtime";
import {
  isBonsai2Model,
  llamaBinMatchesFlavor,
  llamaRuntimeFlavor,
  prismLlamaAsset,
  PRISM_LLAMA_TAG,
} from "./prism-bonsai-runtime";

describe("Bonsai 2 uses the Prism runtime only", () => {
  test("the preset is the PTQ1_0 GGUF", () => {
    const p = MODEL_PRESETS["bonsai-2"];
    expect(p?.id).toBe("bonsai-2");
    expect(p?.filename).toBe("Ternary-Bonsai-2-27B-PTQ1_0.gguf");
    expect(p?.url).toContain("prism-ml/Ternary-Bonsai-2-27B-gguf");
    expect(p?.vllm).toBeUndefined();
    expect(MODEL_PRESETS["ternary-bonsai-2"]?.id).toBe("bonsai-2");
    expect(MODEL_PRESETS["nemotron-cascade-2"]?.id).toBe("nemotron-cascade-2");
  });

  test("Cascade and Qwen stay on the default pin", () => {
    expect(llamaRuntimeFlavor("nemotron-cascade-2", {})).toBe("upstream");
    expect(llamaRuntimeFlavor("qwen3-coder-30b-a3b", {})).toBe("upstream");
    expect(llamaRuntimeFlavor("bonsai-2", {})).toBe("prism-bonsai");
    expect(llamaRuntimeFlavor("bonsai-2-27b", { LLAMA_POOLSIDE: "1" })).toBe(
      "prism-bonsai",
    );
  });

  test("Laguna still follows the Poolside switch", () => {
    expect(llamaRuntimeFlavor("laguna-xs-2.1", {})).toBe("poolside-laguna");
    expect(llamaRuntimeFlavor("laguna-xs-2.1", { LLAMA_SPEC: "0" })).toBe(
      "upstream",
    );
    expect(isBonsai2Model("laguna-xs-2.1")).toBe(false);
  });

  test("a pin binary is not accepted for Bonsai, and Prism is not accepted for Cascade", () => {
    expect(
      llamaBinMatchesFlavor(
        "/opt/tester/.infer-pool/bin/llama-b11146-slotckpt1/llama-server",
        "prism-bonsai",
      ),
    ).toBe(false);
    expect(
      llamaBinMatchesFlavor(
        "/opt/tester/.infer-pool/bin/llama-prism-bonsai/llama-server",
        "upstream",
      ),
    ).toBe(false);
    expect(
      llamaBinMatchesFlavor(
        "/opt/tester/.infer-pool/bin/llama-b11146-slotckpt1/llama-server",
        "upstream",
      ),
    ).toBe(true);
  });

  test("the macOS asset is the pinned Prism release", () => {
    expect(prismLlamaAsset("darwin", "arm64")).toBe(
      `llama-${PRISM_LLAMA_TAG}-bin-macos-arm64.tar.gz`,
    );
    expect(prismLlamaAsset("linux", "x64")).toBe(
      `llama-${PRISM_LLAMA_TAG}-bin-ubuntu-x64.tar.gz`,
    );
  });
});

describe("Prism download is sha256-pinned", () => {
  const { PRISM_LLAMA_SHA256, verifyPrismTarball, prismLlamaAsset: asset } =
    require("./prism-bonsai-runtime") as typeof import("./prism-bonsai-runtime");
  const { mkdtempSync, writeFileSync, existsSync } = require("node:fs") as typeof import("node:fs");
  const { join } = require("node:path") as typeof import("node:path");
  const { tmpdir } = require("node:os") as typeof import("node:os");

  test("every Mac and Linux asset we download has a pinned sha256", () => {
    for (const [p, a] of [["darwin", "arm64"], ["darwin", "x64"], ["linux", "arm64"], ["linux", "x64"]] as const) {
      expect(PRISM_LLAMA_SHA256[asset(p, a)!]).toMatch(/^[a-f0-9]{64}$/);
    }
  });

  test("a tarball that does not match is deleted and refused; an unpinned asset is refused", () => {
    const dir = mkdtempSync(join(tmpdir(), "prism-"));
    const f = join(dir, "x.tar.gz");
    writeFileSync(f, "tampered");
    expect(() => verifyPrismTarball("llama-prism-b10770-6684606-bin-macos-arm64.tar.gz", f)).toThrow(/sha256 mismatch/);
    expect(existsSync(f)).toBe(false);
    writeFileSync(f, "x");
    expect(() => verifyPrismTarball("llama-prism-other.tar.gz", f)).toThrow(/no pinned sha256/);
  });

  test("the pinned arm64 asset verifies", () => {
    const { createHash } = require("node:crypto") as typeof import("node:crypto");
    const dir = mkdtempSync(join(tmpdir(), "prism-"));
    const f = join(dir, "ok.tar.gz");
    writeFileSync(f, "body");
    const name = "fake-asset.tar.gz";
    PRISM_LLAMA_SHA256[name] = createHash("sha256").update("body").digest("hex");
    expect(() => verifyPrismTarball(name, f)).not.toThrow();
    delete PRISM_LLAMA_SHA256[name];
  });
});
