/**
 * Every Mac state path goes through shared/state-dir.ts; fleet paths stay exactly as they were;
 * local mode never uses an engine tarball without an embedded sha256. Temp folders only.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defaultRuntimeChoicePath } from "../../../shared/mac-mlx";
import { manthanStateDir, resetStateDirCacheForTests } from "../../../shared/state-dir";
import { cliStatePath } from "../../../scripts/manthan-self-update";
import { installIdentityStateDir } from "./install-identity";
import { localApiKeyPath, localServerStatePath, localStateDir } from "./run-mode";
import { embeddedLlamaExpectedSha, modelsCacheDir } from "./runtime";

let home = "";
beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "manthan-routing-"));
  resetStateDirCacheForTests();
});
afterEach(() => rmSync(home, { recursive: true, force: true }));

describe("Mac state paths use the resolver", () => {
  test("under test, every path is in the temp MANTHAN_HOME (never the real home)", () => {
    const root = manthanStateDir();
    expect(root).toContain("manthan-test-home-");
    expect(modelsCacheDir()).toBe(join(root, "models"));
    expect(localStateDir()).toBe(root);
    expect(installIdentityStateDir()).toBe(root);
  });

  test("an existing install keeps its folder: ~/.infer-pool paths are byte-identical to before", () => {
    mkdirSync(join(home, ".infer-pool"));
    const env = { HOME: home };
    if (process.platform !== "darwin") return;
    expect(localStateDir(env)).toBe(join(home, ".infer-pool"));
    expect(localServerStatePath(env)).toBe(join(home, ".infer-pool", "local-server.json"));
    expect(localApiKeyPath(env)).toBe(join(home, ".infer-pool", "local-api-key"));
    expect(installIdentityStateDir(env)).toBe(join(home, ".infer-pool"));
    expect(defaultRuntimeChoicePath(env)).toBe(join(home, ".infer-pool", "runtime.json"));
  });

  test("a fresh Mac gets ~/.manthan for all of them", () => {
    if (process.platform !== "darwin") return;
    const env = { HOME: home };
    expect(localStateDir(env)).toBe(join(home, ".manthan"));
    expect(defaultRuntimeChoicePath(env)).toBe(join(home, ".manthan", "runtime.json"));
  });

  test("MANTHAN_STATE_DIR keeps its old meaning where it was honoured; specific overrides still win", () => {
    expect(localStateDir({ HOME: home, MANTHAN_STATE_DIR: "/s" })).toBe("/s");
    expect(installIdentityStateDir({ HOME: home, MANTHAN_STATE_DIR: "/s" })).toBe("/s");
    const prev = process.env.MANTHAN_CLI_STATE;
    process.env.MANTHAN_CLI_STATE = join(home, "x.json");
    try {
      expect(cliStatePath()).toBe(join(home, "x.json"));
    } finally {
      if (prev === undefined) delete process.env.MANTHAN_CLI_STATE;
      else process.env.MANTHAN_CLI_STATE = prev;
    }
  });
});

describe("Linux GPU machine paths are unchanged", () => {
  const root = join(import.meta.dir, "..", "..", "..");
  const src = (p: string) => readFileSync(join(root, p), "utf8");

  test("Linux venvs and GPU caches keep their literal paths", () => {
    expect(src("apps/agent/src/runtimes/vllm.ts")).toContain('join(homedir(), ".infer-pool", "venv-vllm")');
    expect(src("apps/agent/src/runtimes/sglang.ts")).toContain('join(homedir(), ".infer-pool", "venv-sglang")');
    const local = join(root, "apps/agent/src/gpu-local-cache.ts");
    if (existsSync(local)) expect(readFileSync(local, "utf8")).toContain('join(env.HOME || "/root", ".infer-pool", "gpu-cache")');
    const cache = join(root, "shared/gpu-runtime-cache.ts");
    if (existsSync(cache)) expect(readFileSync(cache, "utf8")).toContain('"/root/.infer-pool/gpu-cache-work"');
  });

  test("the process sweep matches both folder names (a migrated Mac reports either)", () => {
    const s = src("shared/process-kill.ts");
    expect(s).toContain("\\\\.(infer-pool|manthan)/bin/.*/rpc-server");
  });
});

describe("local mode engine tarball needs an embedded sha256", () => {
  test("vendored runtime sha wins; source-checkout manifest is the fallback; otherwise none", () => {
    const sha = "a".repeat(64);
    expect(embeddedLlamaExpectedSha("x.tar.gz", [{ asset: "x.tar.gz", sha256: sha.toUpperCase(), path: "/v" }], "/nonexistent")).toBe(sha);
    const m = join(home, "manifest.json");
    writeFileSync(m, JSON.stringify({ runtimes: { a: { asset: "y.tar.gz", sha256: "b".repeat(64) } } }));
    expect(embeddedLlamaExpectedSha("y.tar.gz", [], m)).toBe("b".repeat(64));
    expect(embeddedLlamaExpectedSha("z.tar.gz", [], m)).toBeNull();
    expect(embeddedLlamaExpectedSha("z.tar.gz", [], "/nonexistent")).toBeNull();
  });

  test("the committed runtime manifest gives the checksum of the shipped tarballs", () => {
    const manifest = JSON.parse(readFileSync(join(import.meta.dir, "..", "llama-runtime", "manifest.json"), "utf8")) as {
      runtimes: Record<string, { asset: string; sha256: string }>;
    };
    for (const r of Object.values(manifest.runtimes)) {
      expect(embeddedLlamaExpectedSha(r.asset, [])).toBe(r.sha256);
      const tar = join(import.meta.dir, "..", "llama-runtime", r.asset);
      // Tarballs are build output and are not in the public tree; check them where they exist.
      if (existsSync(tar)) expect(createHash("sha256").update(readFileSync(tar)).digest("hex")).toBe(r.sha256);
    }
  });

  test("runtime.ts refuses a local-mode tarball without a checksum, and keeps connected mode as it was", () => {
    const s = readFileSync(join(import.meta.dir, "runtime.ts"), "utf8");
    expect(s).toContain("if (isLocalMode() && !expectedSha) throw new Error(LOCAL_ENGINE_NO_CHECKSUM_REFUSAL);");
    expect(s).toContain("const want = expectedSha || headerSha;");
  });
});
