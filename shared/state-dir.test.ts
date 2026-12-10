/**
 * State directory resolver. Every case uses a temp HOME; the real home is never touched.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  manthanStateDir,
  markerBody,
  resetStateDirCacheForTests,
  resolveStateDir,
  STATE_DIR_MARKER,
  StateDirError,
  validateManthanHome,
} from "./state-dir";

let home = "";
const env = () => ({ HOME: home }) as NodeJS.ProcessEnv;
const darwin = (extra?: Partial<Parameters<typeof resolveStateDir>[0]>) => resolveStateDir({ env: env(), platform: "darwin", ...extra });

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "manthan-state-dir-"));
  resetStateDirCacheForTests();
});
afterEach(() => rmSync(home, { recursive: true, force: true }));

describe("state directory resolver", () => {
  test("fresh install on macOS: creates ~/.manthan (0700) with the marker (0600), never ~/.infer-pool", () => {
    const r = darwin();
    expect(r).toEqual({ dir: join(home, ".manthan"), source: "fresh" });
    expect(statSync(r.dir).mode & 0o777).toBe(0o700);
    const marker = join(r.dir, STATE_DIR_MARKER);
    expect(statSync(marker).mode & 0o777).toBe(0o600);
    const m = JSON.parse(readFileSync(marker, "utf8"));
    expect(m.schema).toBe(1);
    expect(typeof m.createdAt).toBe("string");
    expect(existsSync(join(home, ".infer-pool"))).toBe(false);
    // Second resolution: same folder, through the marker.
    expect(darwin()).toEqual({ dir: join(home, ".manthan"), source: "marker" });
  });

  test("create: false reports the fresh folder without creating it", () => {
    expect(darwin({ create: false })).toEqual({ dir: join(home, ".manthan"), source: "fresh" });
    expect(existsSync(join(home, ".manthan"))).toBe(false);
  });

  test("existing install: ~/.infer-pool is used where it is, nothing created or moved", () => {
    mkdirSync(join(home, ".infer-pool", "models"), { recursive: true });
    writeFileSync(join(home, ".infer-pool", "manthan.json"), "{}");
    const before = readdirSync(home).sort();
    expect(darwin()).toEqual({ dir: join(home, ".infer-pool"), source: "legacy" });
    expect(readdirSync(home).sort()).toEqual(before);
  });

  test("an existing ~/.infer-pool symlinked to another disk keeps working (followed as before)", () => {
    const ext = join(home, "external", "infer-pool");
    mkdirSync(ext, { recursive: true });
    symlinkSync(ext, join(home, ".infer-pool"));
    expect(darwin()).toEqual({ dir: join(home, ".infer-pool"), source: "legacy" });
  });

  test("a dangling ~/.infer-pool symlink does not count as an install", () => {
    symlinkSync(join(home, "gone"), join(home, ".infer-pool"));
    expect(darwin().source).toBe("fresh");
  });

  test("foreign ~/.manthan (no marker): never adopted or written; ~/.infer-pool is used", () => {
    mkdirSync(join(home, ".manthan"));
    writeFileSync(join(home, ".manthan", "operator-credentials.json"), "secret");
    expect(darwin()).toEqual({ dir: join(home, ".infer-pool"), source: "legacy-foreign-new" });
    expect(readdirSync(join(home, ".manthan"))).toEqual(["operator-credentials.json"]);
    mkdirSync(join(home, ".infer-pool"));
    expect(darwin()).toEqual({ dir: join(home, ".infer-pool"), source: "legacy" });
  });

  test("a marker that is a symlink, malformed, or the wrong schema is not ours", () => {
    mkdirSync(join(home, ".manthan"));
    writeFileSync(join(home, "elsewhere"), markerBody());
    symlinkSync(join(home, "elsewhere"), join(home, ".manthan", STATE_DIR_MARKER));
    expect(darwin().source).toBe("legacy-foreign-new");
    rmSync(join(home, ".manthan", STATE_DIR_MARKER));
    writeFileSync(join(home, ".manthan", STATE_DIR_MARKER), "{not json");
    expect(darwin().source).toBe("legacy-foreign-new");
    writeFileSync(join(home, ".manthan", STATE_DIR_MARKER), JSON.stringify({ schema: 9, createdAt: "x" }));
    expect(darwin().source).toBe("legacy-foreign-new");
  });

  test("~/.manthan itself a symlink is not ours", () => {
    const real = join(home, "real");
    mkdirSync(real);
    writeFileSync(join(real, STATE_DIR_MARKER), markerBody());
    symlinkSync(real, join(home, ".manthan"));
    expect(darwin().source).toBe("legacy-foreign-new");
  });

  test("marker wins over an existing ~/.infer-pool (new or migrated install)", () => {
    mkdirSync(join(home, ".infer-pool"));
    mkdirSync(join(home, ".manthan"));
    writeFileSync(join(home, ".manthan", STATE_DIR_MARKER), markerBody());
    expect(darwin()).toEqual({ dir: join(home, ".manthan"), source: "marker" });
  });

  test("migrated layout (~/.infer-pool -> .manthan with marker) resolves to ~/.manthan", () => {
    mkdirSync(join(home, ".manthan"));
    writeFileSync(join(home, ".manthan", STATE_DIR_MARKER), markerBody({ migratedFrom: join(home, ".infer-pool") }));
    symlinkSync(".manthan", join(home, ".infer-pool"));
    expect(darwin()).toEqual({ dir: join(home, ".manthan"), source: "marker" });
  });

  test("MANTHAN_HOME wins, is validated, and is never created by the resolver", () => {
    const custom = join(home, "custom-state");
    expect(resolveStateDir({ env: { HOME: home, MANTHAN_HOME: custom }, platform: "darwin" })).toEqual({ dir: custom, source: "env" });
    expect(existsSync(custom)).toBe(false);
    expect(resolveStateDir({ env: { HOME: home, MANTHAN_HOME: `${custom}/` }, platform: "linux" }).dir).toBe(custom);
    for (const bad of ["relative/dir", "/", "/tmp/../etc", "/tmp/./x"]) {
      expect(() => validateManthanHome(bad)).toThrow(StateDirError);
    }
    expect(() => resolveStateDir({ env: { HOME: home, MANTHAN_HOME: "rel" }, platform: "darwin" })).toThrow(StateDirError);
  });

  test("fleet and GPU machines (not macOS): $HOME/.infer-pool exactly as before, nothing created", () => {
    for (const platform of ["linux", "win32", "freebsd"] as NodeJS.Platform[]) {
      expect(resolveStateDir({ env: env(), platform })).toEqual({ dir: join(home, ".infer-pool"), source: "platform-legacy" });
    }
    // Even with a marked ~/.manthan present, Linux keeps the old folder.
    mkdirSync(join(home, ".manthan"));
    writeFileSync(join(home, ".manthan", STATE_DIR_MARKER), markerBody());
    expect(resolveStateDir({ env: { HOME: "/root" }, platform: "linux" }).dir).toBe("/root/.infer-pool");
    expect(readdirSync(home)).toEqual([".manthan"]);
  });

  test("a home that cannot be written keeps the old name", () => {
    const r = resolveStateDir({ env: { HOME: join(home, "does", "not", "exist") }, platform: "darwin" });
    expect(r).toEqual({ dir: join(home, "does", "not", "exist", ".infer-pool"), source: "legacy" });
  });

  test("race: a folder created by someone else between the checks is not adopted", () => {
    const fs = {
      ...require("./state-dir").realStateDirFs,
      mkdirPrivate: (p: string) => {
        mkdirSync(p);
        return "exists" as const;
      },
    };
    expect(resolveStateDir({ env: env(), platform: "darwin", fs }).source).toBe("legacy-foreign-new");
    expect(existsSync(join(home, ".manthan", STATE_DIR_MARKER))).toBe(false);
  });

  test("manthanStateDir caches per HOME and MANTHAN_HOME", () => {
    const a = manthanStateDir({ HOME: home, MANTHAN_HOME: join(home, "a") });
    const b = manthanStateDir({ HOME: home, MANTHAN_HOME: join(home, "b") });
    expect(a).not.toBe(b);
    expect(lstatSync(home).isDirectory()).toBe(true);
  });

  test("an env object without HOME or MANTHAN_HOME still honours the process MANTHAN_HOME", () => {
    expect(manthanStateDir({})).toBe(manthanStateDir());
    expect(resolveStateDir({ env: { MANTHAN_STATE_DIR: "/x" } }).source).toBe("env");
  });

  test("the test preload points this process at a temp folder, never the real home", () => {
    const dir = manthanStateDir();
    expect(dir.startsWith(tmpdir()) || dir.startsWith("/private" + tmpdir()) || dir.includes("manthan-test-home-")).toBe(true);
  });
});
