/**
 * Local mode slot cache: one folder per model build under one root, bounded as a whole (a share of
 * the free disk with an absolute cap), least recently used files evicted first, folders of builds
 * no longer installed removed at serve start, and `manthan rm` removes the build's folder.
 *
 * Regression (RC10 testing, 7 Dec 2026): the slot cache in the state dir reached 6.3 GB in 51 files
 * (1.1 GB after two short runs), flat and unbounded below the 20 GB cap.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, rmSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { manthanStateDir } from "../../../shared/state-dir";
import {
  LOCAL_SLOT_CACHE_ROOT_ENV,
  localSlotCacheMaxBytes,
  noteSlotFileUsed,
  planLocalSlotCacheEvictions,
  pruneSlotCacheDir,
  removeStaleLocalSlotCaches,
} from "./slot-cache-prune";
import { localSlotCacheDir, removeModel, slotCacheKeyForBuild } from "../../../scripts/manthan-local-models";
import { applyLocalSlotCacheEnv } from "../../../scripts/manthan-node";
import { getMacCatalogEntry } from "../../../shared/mac-catalog";

const GIB = 1024 ** 3;
const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});
const tmp = (prefix: string): string => {
  const d = mkdtempSync(join(tmpdir(), prefix));
  dirs.push(d);
  return d;
};
const put = (path: string, bytes: number, mtimeMs: number): void => {
  mkdirSync(join(path, ".."), { recursive: true });
  writeFileSync(path, Buffer.alloc(bytes));
  const t = new Date(mtimeMs);
  utimesSync(path, t, t);
};

describe("local slot cache cap", () => {
  test("min(4 GiB, 10% of the free disk); SLOT_CACHE_MAX_GB still wins; unknown disk uses 4 GiB", () => {
    expect(localSlotCacheMaxBytes({}, 32e9)).toBe(Math.floor(3.2e9));
    expect(localSlotCacheMaxBytes({}, 500e9)).toBe(4 * GIB);
    expect(localSlotCacheMaxBytes({}, null)).toBe(4 * GIB);
    expect(localSlotCacheMaxBytes({ SLOT_CACHE_MAX_GB: "2" }, 500e9)).toBe(2 * GIB);
    expect(localSlotCacheMaxBytes({ SLOT_CACHE_MAX_GB: "0" }, 500e9)).toBeNull();
  });

  test("least recently used first, across every build folder; the running build's slot files are kept", () => {
    const drop = planLocalSlotCacheEvictions(
      [
        { path: "/r/a/main-slot-0.bin", size: 100, mtimeMs: 5, protected: false },
        { path: "/r/b/main-slot-0.bin", size: 100, mtimeMs: 1, protected: true },
        { path: "/r/a/shared-prefix-x.bin", size: 100, mtimeMs: 2, protected: false },
        { path: "/r/legacy.bin", size: 100, mtimeMs: 3, protected: false },
      ],
      250,
    );
    expect(drop).toEqual(["/r/a/shared-prefix-x.bin", "/r/legacy.bin"]);
  });

  test("RC10 shape (51 files, flat and per build): local mode prunes the whole root to the cap", () => {
    const root = tmp("manthan-slot-root-");
    const current = join(root, "Qwen3.6-35B-A3B-UD-IQ3_XXS");
    // Scaled down 1000x: 51 files of 132-198 KB (RC10: MB) and a running build's main slot.
    for (let i = 0; i < 44; i++) put(join(root, `shared-prefix-old${i}.bin`), 132_000 + i * 1500, 1_000 + i);
    for (let i = 0; i < 6; i++) put(join(current, `shared-prefix-new${i}.bin`), 150_000, 10_000 + i);
    put(join(current, "main-slot-0.bin"), 203_000, 500);
    const env = { MANTHAN_MODE: "local", [LOCAL_SLOT_CACHE_ROOT_ENV]: root } as NodeJS.ProcessEnv;
    const cap = 1_000_000;
    const res = pruneSlotCacheDir(current, { env, maxBytes: cap, keep: ["shared-prefix-new5.bin"] });
    expect(res.deleted.length).toBeGreaterThan(40);
    // The running build's main slot and the file just saved stay; the newest files survive first.
    expect(existsSync(join(current, "main-slot-0.bin"))).toBe(true);
    expect(existsSync(join(current, "shared-prefix-new5.bin"))).toBe(true);
    expect(existsSync(join(root, "shared-prefix-old0.bin"))).toBe(false);
    let total = 0;
    for (const f of ["main-slot-0.bin", ...Array.from({ length: 6 }, (_, i) => `shared-prefix-new${i}.bin`)]) {
      if (existsSync(join(current, f))) total += statSync(join(current, f)).size;
    }
    for (let i = 0; i < 44; i++) if (existsSync(join(root, `shared-prefix-old${i}.bin`))) total += statSync(join(root, `shared-prefix-old${i}.bin`)).size;
    expect(total).toBeLessThanOrEqual(cap);
  });

  test("connected mode keeps the old per-folder rule (20 GB default)", () => {
    const root = tmp("manthan-slot-conn-");
    put(join(root, "shared-prefix-a.bin"), 1000, 1);
    const res = pruneSlotCacheDir(root, { env: { [LOCAL_SLOT_CACHE_ROOT_ENV]: root } as NodeJS.ProcessEnv });
    expect(res.deleted).toEqual([]);
  });

  test("a restore refreshes the file's time in local mode only", () => {
    const root = tmp("manthan-slot-touch-");
    const f = join(root, "b", "shared-prefix-z.bin");
    put(f, 10, 1_000);
    noteSlotFileUsed(f, {} as NodeJS.ProcessEnv);
    expect(statSync(f).mtimeMs).toBe(1_000);
    noteSlotFileUsed(f, { MANTHAN_MODE: "local", [LOCAL_SLOT_CACHE_ROOT_ENV]: root } as NodeJS.ProcessEnv);
    expect(statSync(f).mtimeMs).toBeGreaterThan(Date.now() - 60_000);
  });

  test("folders of builds no longer installed are removed; unknown folders are left alone", () => {
    const root = tmp("manthan-slot-stale-");
    for (const d of ["gone-build", "kept-build", "something-else"]) put(join(root, d, "main-slot-0.bin"), 10, 1);
    const removed = removeStaleLocalSlotCaches(root, new Set(["gone-build", "kept-build"]), new Set(["kept-build"]));
    expect(removed).toEqual([join(root, "gone-build")]);
    expect(existsSync(join(root, "kept-build"))).toBe(true);
    expect(existsSync(join(root, "something-else"))).toBe(true);
  });
});

describe("serve and rm (local mode)", () => {
  const entry = getMacCatalogEntry("qwen3.5-2b")!;
  const build = entry.builds[0]!;

  test("serve points the engine at the build's own folder and drops folders of removed builds", () => {
    const home = tmp("manthan-slot-serve-");
    const env = { NODE_ENV: "test", MANTHAN_HOME: join(home, "state") } as NodeJS.ProcessEnv;
    const modelsDir = join(home, "models");
    mkdirSync(modelsDir, { recursive: true });
    const root = localSlotCacheDir(env);
    const other = getMacCatalogEntry("qwen3.5-4b")!.builds[0]!;
    put(join(root, slotCacheKeyForBuild(other), "main-slot-0.bin"), 10, 1);
    applyLocalSlotCacheEnv(build, modelsDir, env);
    expect(env.LLAMA_SLOT_SAVE_PATH).toBe(join(root, slotCacheKeyForBuild(build)));
    expect(env[LOCAL_SLOT_CACHE_ROOT_ENV]).toBe(root);
    // qwen3.5-4b is not installed: its slot files are gone.
    expect(existsSync(join(root, slotCacheKeyForBuild(other)))).toBe(false);
    // A slot-save path the user set is kept, and bounded the same way.
    const pinned = { NODE_ENV: "test", MANTHAN_HOME: join(home, "state"), LLAMA_SLOT_SAVE_PATH: join(home, "mine") } as NodeJS.ProcessEnv;
    applyLocalSlotCacheEnv(build, modelsDir, pinned);
    expect(pinned.LLAMA_SLOT_SAVE_PATH).toBe(join(home, "mine"));
    expect(pinned[LOCAL_SLOT_CACHE_ROOT_ENV]).toBe(join(home, "mine"));
  });

  test("manthan rm removes the build's slot files with the model", () => {
    const home = tmp("manthan-slot-rm-");
    const env = { NODE_ENV: "test", MANTHAN_HOME: join(home, "state") } as NodeJS.ProcessEnv;
    const modelsDir = join(home, "models");
    put(join(modelsDir, build.file), 2_000_000, 1);
    const slotDir = join(localSlotCacheDir(env), slotCacheKeyForBuild(build));
    put(join(slotDir, "main-slot-0.bin"), 10, 1);
    const { removed } = removeModel({ id: entry.id, modelsDir, env, loadedModel: null });
    expect(removed).toContain(slotDir);
    expect(existsSync(slotDir)).toBe(false);
    expect(existsSync(join(modelsDir, build.file))).toBe(false);
  });

  test("manthan rm also removes the model's MLX weights; with --quant only that GGUF build goes", () => {
    const home = tmp("manthan-mlx-rm-");
    const env = { NODE_ENV: "test", MANTHAN_HOME: join(home, "state") } as NodeJS.ProcessEnv;
    const modelsDir = join(home, "models");
    const mlxDir = join(manthanStateDir(env), "models", "mlx", entry.id);
    put(join(mlxDir, "model.safetensors"), 1_000, 1);
    put(join(modelsDir, build.file), 2_000_000, 1);
    // --quant names one GGUF build: the MLX weights stay.
    removeModel({ id: entry.id, quant: build.quant, modelsDir, env, loadedModel: null });
    expect(existsSync(mlxDir)).toBe(true);
    // No --quant: the MLX weights go too (before this fix they were left behind: "nothing to remove").
    const { removed } = removeModel({ id: entry.id, modelsDir, env, loadedModel: null });
    expect(removed).toContain(mlxDir);
    expect(existsSync(mlxDir)).toBe(false);
  });
});
