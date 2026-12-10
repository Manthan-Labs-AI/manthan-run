/**
 * `manthan migrate` / `manthan migrate --undo`. Every case uses a temp HOME. Process listing and
 * the volume check are injected; the real home and real processes are never looked at.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmodSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, readlinkSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ManthanUserError } from "../shared/manthan-cli-errors";
import { markerBody, resolveStateDir, STATE_DIR_MARKER } from "../shared/state-dir";
import { cmdMigrate, planMigration, realMigrateDeps, runningProcesses, type MigrateDeps } from "./manthan-migrate";

let home = "";
let old = "";
let next = "";
const logs: string[] = [];

function deps(over?: Partial<MigrateDeps>): MigrateDeps {
  return { ...realMigrateDeps({ HOME: home }), platform: "darwin", pgrep: () => [], ...over };
}
const run = (opts: { yes?: boolean; undo?: boolean }, over?: Partial<MigrateDeps>) =>
  cmdMigrate({ yes: !!opts.yes, undo: !!opts.undo }, deps(over), (s) => logs.push(s));

async function refusal(p: Promise<unknown>): Promise<string> {
  try {
    await p;
  } catch (err) {
    if (err instanceof ManthanUserError) return `${err.manthan.title}\n${err.manthan.action}`;
    throw err;
  }
  throw new Error("expected a refusal");
}

/** A typical existing install, with a large file standing in for a model. */
function existingInstall(): { modelsIno: number } {
  mkdirSync(join(old, "models"), { recursive: true, mode: 0o755 });
  chmodSync(old, 0o755);
  writeFileSync(join(old, "models", "model.gguf"), Buffer.alloc(1024 * 64, 1));
  writeFileSync(join(old, "manthan.json"), '{"apiKey":"test"}', { mode: 0o644 });
  writeFileSync(join(old, "install-id.json"), '{"id":"x"}', { mode: 0o600 });
  writeFileSync(join(old, "cli.json"), "{}", { mode: 0o640 });
  return { modelsIno: statSync(join(old, "models")).ino };
}

function snapshot(dir: string): string[] {
  const out: string[] = [];
  const walk = (d: string, rel: string) => {
    for (const n of readdirSync(d).sort()) {
      const p = join(d, n);
      const st = lstatSync(p);
      out.push(`${rel}${n}:${st.isDirectory() ? "d" : st.size}`);
      if (st.isDirectory() && !st.isSymbolicLink()) walk(p, `${rel}${n}/`);
    }
  };
  walk(dir, "");
  return out;
}

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "manthan-migrate-"));
  old = join(home, ".infer-pool");
  next = join(home, ".manthan");
  logs.length = 0;
});
afterEach(() => rmSync(home, { recursive: true, force: true }));

describe("manthan migrate", () => {
  test("dry run by default: prints the plan, changes nothing", async () => {
    existingInstall();
    const before = snapshot(home);
    const plan = await run({});
    expect(plan.kind).toBe("migrate");
    expect(snapshot(home)).toEqual(before);
    expect(logs.join("\n")).toContain("Dry run");
    expect(logs.join("\n")).toContain(`rename ${old} -> ${next}`);
  });

  test("--yes: one rename (same inode, nothing copied), marker, relative symlink, modes tightened", async () => {
    const { modelsIno } = existingInstall();
    const before = snapshot(old);
    await run({ yes: true });
    expect(lstatSync(old).isSymbolicLink()).toBe(true);
    expect(readlinkSync(old)).toBe(".manthan");
    expect(statSync(join(next, "models")).ino).toBe(modelsIno);
    expect(snapshot(next).filter((x) => !x.startsWith(STATE_DIR_MARKER))).toEqual(before);
    const marker = JSON.parse(readFileSync(join(next, STATE_DIR_MARKER), "utf8"));
    expect(marker.migratedFrom).toBe(old);
    expect(statSync(join(next, STATE_DIR_MARKER)).mode & 0o777).toBe(0o600);
    expect(statSync(next).mode & 0o777).toBe(0o700);
    expect(statSync(join(next, "manthan.json")).mode & 0o777).toBe(0o600);
    expect(statSync(join(next, "cli.json")).mode & 0o777).toBe(0o600);
    // Credential bytes untouched; old paths still resolve through the symlink.
    expect(readFileSync(join(old, "manthan.json"), "utf8")).toBe('{"apiKey":"test"}');
    expect(resolveStateDir({ env: { HOME: home }, platform: "darwin" })).toEqual({ dir: next, source: "marker" });
  });

  test("idempotent: a second --yes is a no-op", async () => {
    existingInstall();
    await run({ yes: true });
    const after = snapshot(home);
    const plan = await run({ yes: true });
    expect(plan.kind).toBe("nothing");
    expect(snapshot(home)).toEqual(after);
  });

  test("--undo reverses exactly (layout and inode), and is itself idempotent", async () => {
    const { modelsIno } = existingInstall();
    const before = snapshot(old);
    await run({ yes: true });
    await run({ undo: true, yes: true });
    expect(lstatSync(old).isDirectory()).toBe(true);
    expect(lstatSync(old).isSymbolicLink()).toBe(false);
    expect(existsSync(next)).toBe(false);
    expect(statSync(join(old, "models")).ino).toBe(modelsIno);
    expect(snapshot(old)).toEqual(before);
    expect((await run({ undo: true, yes: true })).kind).toBe("nothing");
  });

  test("--undo refuses a fresh install (not created by migrate) and a changed symlink", async () => {
    mkdirSync(next, { mode: 0o700 });
    writeFileSync(join(next, STATE_DIR_MARKER), markerBody());
    expect(await refusal(run({ undo: true, yes: true }))).toContain("not the symlink");
    rmSync(next, { recursive: true });
    existingInstall();
    await run({ yes: true });
    rmSync(old);
    symlinkSync(join(home, "elsewhere"), old);
    expect(await refusal(run({ undo: true, yes: true }))).toContain("changed since the migration");
  });

  test("fresh install (no ~/.infer-pool): nothing to migrate", async () => {
    expect((await run({ yes: true })).kind).toBe("nothing");
    expect(readdirSync(home)).toEqual([]);
  });

  test("foreign ~/.manthan (no marker): refused, never read, listed or touched", async () => {
    existingInstall();
    mkdirSync(next);
    writeFileSync(join(next, "operator-secret.json"), "do-not-read");
    let readdirCalls = 0;
    const real = realMigrateDeps({ HOME: home });
    const msg = await refusal(
      run({ yes: true }, { readdir: (p) => { readdirCalls++; return real.readdir(p); } }),
    );
    expect(msg).toContain("does not belong to Manthan");
    expect(msg).not.toContain("operator-secret");
    expect(readdirCalls).toBe(0);
    expect(readdirSync(next)).toEqual(["operator-secret.json"]);
    expect(lstatSync(old).isDirectory()).toBe(true);
  });

  test("~/.manthan holding only our marker (empty new install): migrated into", async () => {
    existingInstall();
    mkdirSync(next, { mode: 0o700 });
    writeFileSync(join(next, STATE_DIR_MARKER), markerBody(), { mode: 0o600 });
    await run({ yes: true });
    expect(readlinkSync(old)).toBe(".manthan");
    expect(existsSync(join(next, "models", "model.gguf"))).toBe(true);
  });

  test("~/.manthan with our marker AND data: refused (never merges)", async () => {
    existingInstall();
    mkdirSync(next, { mode: 0o700 });
    writeFileSync(join(next, STATE_DIR_MARKER), markerBody());
    writeFileSync(join(next, "manthan.json"), "{}");
    expect(await refusal(run({ yes: true }))).toContain("never merges");
  });

  test("running Manthan (live pid in local-server.json, or a matching process): refused", async () => {
    existingInstall();
    writeFileSync(join(old, "local-server.json"), JSON.stringify({ pid: 424242, port: 11500, model: "m" }));
    expect(await refusal(run({ yes: true }, { pidAlive: (p) => p === 424242 }))).toContain("is running");
    expect(await refusal(run({ yes: true }, { pidAlive: () => false, pgrep: (p) => (p.includes("infer") ? [999] : []) }))).toContain("process 999");
    expect(lstatSync(old).isSymbolicLink()).toBe(false);
    // A stale pid file does not block.
    expect((await run({}, { pidAlive: () => false })).kind).toBe("migrate");
  });

  test("the process probe never matches itself and builds its patterns from parts", () => {
    const seen: string[] = [];
    const d = deps({ selfPid: 7, pgrep: (p) => { seen.push(p); return [7]; } });
    expect(runningProcesses(d, [old, next])).toEqual([]);
    expect(seen.length).toBe(3);
  });

  test("cross-volume: refused (no copy, ever)", async () => {
    existingInstall();
    const real = realMigrateDeps({ HOME: home });
    const msg = await refusal(
      run({ yes: true }, { stat: (p) => { const st = real.stat(p); return st && p === old ? ({ ...st, dev: st.dev + 1 } as typeof st) : st; } }),
    );
    expect(msg).toContain("different volume");
  });

  test("~/.infer-pool is a symlink to elsewhere: refused", async () => {
    const ext = join(home, "ext");
    mkdirSync(ext);
    symlinkSync(ext, old);
    expect(await refusal(run({ yes: true }))).toContain("is a symlink");
  });

  test("ownership: a folder or credential file owned by someone else is refused", async () => {
    existingInstall();
    expect(await refusal(run({ yes: true }, { uid: () => 12345 }))).toContain("not owned by you");
  });

  test("a credential path that is a symlink is refused (never followed)", async () => {
    existingInstall();
    rmSync(join(old, "cli.json"));
    symlinkSync(join(home, "elsewhere.json"), join(old, "cli.json"));
    expect(await refusal(run({ yes: true }))).toContain("not a regular file");
  });

  test("MANTHAN_HOME set, or not macOS (fleet): refused, nothing touched", async () => {
    existingInstall();
    expect(await refusal(cmdMigrate({ yes: true, undo: false }, { ...deps(), env: { HOME: home, MANTHAN_HOME: join(home, "x") } }, () => {}))).toContain("MANTHAN_HOME is set");
    expect(await refusal(run({ yes: true }, { platform: "linux" }))).toContain("macOS only");
    expect(lstatSync(old).isDirectory()).toBe(true);
    expect(existsSync(next)).toBe(false);
  });

  test("a failure while creating the symlink renames the folder back", async () => {
    existingInstall();
    const before = snapshot(old);
    expect(await refusal(run({ yes: true }, { symlink: () => { throw new Error("EPERM"); } }))).toContain("renamed back");
    expect(lstatSync(old).isDirectory()).toBe(true);
    expect(existsSync(next)).toBe(false);
    expect(snapshot(old)).toEqual(before);
  });

  test("planMigration never needs to read credential contents", () => {
    existingInstall();
    const reads: string[] = [];
    const real = realMigrateDeps({ HOME: home });
    planMigration(deps({ readPidFile: (p) => { reads.push(p); return real.readPidFile(p); } }));
    expect(reads.every((p) => /local-server|keep-llama/.test(p))).toBe(true);
  });
});
