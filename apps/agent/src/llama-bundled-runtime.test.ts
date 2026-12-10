import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DEFAULT_LLAMA_RUNTIME_ID,
  LATEST_LLAMA_RUNTIME_ID,
  llamaRuntimeAssetName,
  resolveLlamaRuntimeId,
} from "../../../shared/llama-runtimes";
import { getMacCatalogEntry } from "../../../shared/mac-catalog";
import {
  bundledRuntimeDir,
  ensureBundledLlamaRuntime,
  llamaRuntimeIdForModel,
  locateBundledRuntimeBins,
} from "./llama-bundled-runtime";
import { llamaBinMatchesFlavor, llamaRuntimeFlavor } from "./prism-bonsai-runtime";
import { MODEL_PRESETS, llamaRuntimeIdForActiveModel } from "./runtime";

const LATEST_BUILD = "v1.1.0-manthan1";

function fakeRuntimeTarball(dir: string, marker = "latest"): { path: string; sha: string } {
  const stage = mkdtempSync(join(tmpdir(), "llama-stage-"));
  const top = join(stage, `llama-${LATEST_BUILD}`);
  mkdirSync(top, { recursive: true });
  writeFileSync(join(top, "llama-server"), `#!/bin/sh\necho ${marker}\n`);
  writeFileSync(join(top, "ggml-rpc-server"), "#!/bin/sh\n");
  chmodSync(join(top, "llama-server"), 0o755);
  const path = join(dir, `src-${marker}.tar.gz`);
  const r = Bun.spawnSync(["tar", "-czf", path, "-C", stage, `llama-${LATEST_BUILD}`]);
  expect(r.exitCode).toBe(0);
  return { path, sha: createHash("sha256").update(readFileSync(path)).digest("hex") };
}

describe("runtime id per model", () => {
  test("an existing default-runtime model resolves to b11146-slotckpt1 (unchanged)", () => {
    expect(getMacCatalogEntry("qwen3-coder-30b-a3b")?.llamaRuntime ?? null).toBeNull();
    expect(llamaRuntimeIdForActiveModel("qwen3-coder-30b-a3b")).toBe(DEFAULT_LLAMA_RUNTIME_ID);
    expect(llamaRuntimeFlavor("qwen3-coder-30b-a3b", {}, llamaRuntimeIdForActiveModel("qwen3-coder-30b-a3b"))).toBe(
      "upstream",
    );
  });

  test("every preset without a catalog or preset override stays on the default", () => {
    for (const [id, preset] of Object.entries(MODEL_PRESETS)) {
      if (preset.llamaRuntime || getMacCatalogEntry(id)?.llamaRuntime) continue;
      expect(llamaRuntimeIdForActiveModel(id)).toBe(DEFAULT_LLAMA_RUNTIME_ID);
    }
  });

  test("a catalog entry with llamaRuntime set resolves to llama-latest", () => {
    const catalog = (m: string) => (m === "new-model" ? LATEST_LLAMA_RUNTIME_ID : null);
    expect(llamaRuntimeIdForModel("new-model", { catalogRuntime: catalog, env: {} })).toBe(LATEST_LLAMA_RUNTIME_ID);
    expect(llamaRuntimeIdForModel("other", { catalogRuntime: catalog, env: {} })).toBe(DEFAULT_LLAMA_RUNTIME_ID);
  });

  test("preset override beats the catalog; LLAMA_RUNTIME env beats both; unknown ids fall back", () => {
    const catalog = () => LATEST_LLAMA_RUNTIME_ID;
    expect(
      llamaRuntimeIdForModel("m", { catalogRuntime: catalog, presetRuntime: () => DEFAULT_LLAMA_RUNTIME_ID, env: {} }),
    ).toBe(DEFAULT_LLAMA_RUNTIME_ID);
    expect(
      llamaRuntimeIdForModel("m", { catalogRuntime: () => null, env: { LLAMA_RUNTIME: LATEST_LLAMA_RUNTIME_ID } }),
    ).toBe(LATEST_LLAMA_RUNTIME_ID);
    expect(resolveLlamaRuntimeId({ catalogRuntime: "llama-typo", env: {} })).toBe(DEFAULT_LLAMA_RUNTIME_ID);
  });

  test("flavor: llama-latest for the latest id; Prism and Poolside still win", () => {
    expect(llamaRuntimeFlavor("new-model", {}, LATEST_LLAMA_RUNTIME_ID)).toBe("llama-latest");
    expect(llamaRuntimeFlavor("bonsai-2", {}, LATEST_LLAMA_RUNTIME_ID)).toBe("prism-bonsai");
    expect(llamaRuntimeFlavor("laguna-xs-2.1", {}, LATEST_LLAMA_RUNTIME_ID)).toBe("poolside-laguna");
    expect(llamaRuntimeFlavor("laguna-xs-2.1", { LLAMA_SPEC: "0" }, LATEST_LLAMA_RUNTIME_ID)).toBe("llama-latest");
    expect(llamaRuntimeFlavor("laguna-xs-2.1", { LLAMA_SPEC: "0" })).toBe("upstream");
    expect(llamaRuntimeIdForActiveModel("bonsai-2")).toBe(DEFAULT_LLAMA_RUNTIME_ID);
  });

  test("a leftover binary from the other runtime is never accepted", () => {
    const latest = `/opt/tester/.infer-pool/bin/llama-${LATEST_BUILD}/llama-server`;
    const def = "/opt/tester/.infer-pool/bin/llama-b11146-slotckpt1/llama-server";
    expect(llamaBinMatchesFlavor(latest, "llama-latest")).toBe(true);
    expect(llamaBinMatchesFlavor(def, "llama-latest")).toBe(false);
    expect(llamaBinMatchesFlavor(latest, "upstream")).toBe(false);
    expect(llamaBinMatchesFlavor(def, "upstream")).toBe(true);
    expect(llamaBinMatchesFlavor(latest, "prism-bonsai")).toBe(false);
  });
});

describe("ensureBundledLlamaRuntime (spawn binary for llama-latest)", () => {
  const asset = llamaRuntimeAssetName(LATEST_LLAMA_RUNTIME_ID, process.arch === "x64" ? "x64" : "arm64");

  test("unpacks the embedded tarball, then reuses it; the binary is the llama-latest one", async () => {
    const binRoot = mkdtempSync(join(tmpdir(), "llama-bin-"));
    const tar = fakeRuntimeTarball(binRoot);
    const vendors = [{ id: LATEST_LLAMA_RUNTIME_ID, asset, sha256: tar.sha, path: tar.path }];
    const a = await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors });
    expect(a.source).toBe("embedded");
    expect(a.llamaServer).toBe(join(binRoot, `llama-${LATEST_BUILD}`, "llama-server"));
    expect(llamaBinMatchesFlavor(a.llamaServer, "llama-latest")).toBe(true);
    expect(readFileSync(join(bundledRuntimeDir(LATEST_LLAMA_RUNTIME_ID, binRoot), ".manthan-pin-sha"), "utf8").trim()).toBe(tar.sha);
    const b = await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors });
    expect(b.source).toBe("installed");
    // The default pin directory is untouched.
    expect(existsSync(join(binRoot, "llama-b11146-slotckpt1"))).toBe(false);
  });

  test("a new embedded sha replaces the installed tree", async () => {
    const binRoot = mkdtempSync(join(tmpdir(), "llama-bin-"));
    const one = fakeRuntimeTarball(binRoot, "one");
    await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [{ asset, sha256: one.sha, path: one.path }] });
    const two = fakeRuntimeTarball(binRoot, "two");
    const r = await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [{ asset, sha256: two.sha, path: two.path }] });
    expect(r.source).toBe("embedded");
    expect(readFileSync(r.llamaServer, "utf8")).toContain("two");
  });

  test("a damaged embedded tarball is refused", async () => {
    const binRoot = mkdtempSync(join(tmpdir(), "llama-bin-"));
    const tar = fakeRuntimeTarball(binRoot);
    await expect(
      ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [{ asset, sha256: "0".repeat(64), path: tar.path }] }),
    ).rejects.toThrow(/damaged/);
    expect(locateBundledRuntimeBins(LATEST_LLAMA_RUNTIME_ID, binRoot)).toBeNull();
  });

  test("download is accepted only with a matching published sha256", async () => {
    const binRoot = mkdtempSync(join(tmpdir(), "llama-bin-"));
    const tar = fakeRuntimeTarball(binRoot);
    const download = async (_a: string, dest: string) => {
      writeFileSync(dest, readFileSync(tar.path));
      return { ok: true, headerSha: null };
    };
    await expect(ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [], download })).rejects.toThrow(
      /no published sha256/,
    );
    await expect(
      ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [], download, expectedSha: async () => "f".repeat(64) }),
    ).rejects.toThrow(/sha256 mismatch/);
    const ok = await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, {
      binRoot,
      vendors: [],
      download,
      expectedSha: async () => tar.sha,
    });
    expect(ok.source).toBe("download");
  });

  test("never handles the default runtime and never falls back to it", async () => {
    const binRoot = mkdtempSync(join(tmpdir(), "llama-bin-"));
    await expect(ensureBundledLlamaRuntime(DEFAULT_LLAMA_RUNTIME_ID, { binRoot, vendors: [] })).rejects.toThrow();
    await expect(ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, { binRoot, vendors: [] })).rejects.toThrow(/not bundled/);
  });
});
