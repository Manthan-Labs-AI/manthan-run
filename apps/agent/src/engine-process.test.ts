/**
 * The engine record and the wrapper's reaping (engine-process.ts), with `sleep` standing in for
 * the engine. No model, no process listing.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readEngineRecord, reapRecordedEngines } from "./engine-process";

const dirs: string[] = [];
const procs: Array<ReturnType<typeof Bun.spawn>> = [];

afterEach(() => {
  for (const p of procs.splice(0)) {
    try {
      p.kill("SIGKILL");
    } catch {
      // gone
    }
  }
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

function localEnv(): Record<string, string> {
  const dir = mkdtempSync(join(tmpdir(), "manthan-engine-record-"));
  dirs.push(dir);
  return { MANTHAN_MODE: "local", MANTHAN_STATE_DIR: dir };
}

function writeRecord(env: Record<string, string>, agentPid: number, pid: number): string {
  const path = join(env.MANTHAN_STATE_DIR!, "engine.json");
  writeFileSync(path, JSON.stringify({ agentPid, engines: [{ pid, pgid: pid, port: 1, startedAt: "x" }] }), { mode: 0o600 });
  return path;
}

describe("engine record", () => {
  test("a damaged or foreign record reads as none, or is left alone", async () => {
    const env = localEnv();
    const path = join(env.MANTHAN_STATE_DIR!, "engine.json");
    writeFileSync(path, "{not json");
    expect(readEngineRecord(env)).toBeNull();
    const engine = Bun.spawn(["sleep", "30"], { detached: true, stdout: "ignore", stderr: "ignore" });
    procs.push(engine);
    writeRecord(env, 424242, engine.pid);
    // Another agent's record: nothing is signalled and the record stays.
    expect(await reapRecordedEngines(999_999, { env, graceMs: 200 })).toEqual([]);
    expect(engine.exitCode).toBeNull();
    expect(existsSync(path)).toBe(true);
  });

  test("the owner's record: the engine group is stopped and the record removed", async () => {
    const env = localEnv();
    const engine = Bun.spawn(["sleep", "30"], { detached: true, stdout: "ignore", stderr: "ignore" });
    procs.push(engine);
    const path = writeRecord(env, 424242, engine.pid);
    expect(await reapRecordedEngines(424242, { env, graceMs: 1_000 })).toEqual([engine.pid]);
    await engine.exited;
    expect(engine.signalCode === "SIGTERM" || engine.signalCode === "SIGKILL").toBe(true);
    expect(existsSync(path)).toBe(false);
  });

  test("connected mode reaps nothing", async () => {
    const env = { ...localEnv(), MANTHAN_MODE: "" };
    const engine = Bun.spawn(["sleep", "30"], { detached: true, stdout: "ignore", stderr: "ignore" });
    procs.push(engine);
    writeRecord(env, 424242, engine.pid);
    expect(await reapRecordedEngines(424242, { env, graceMs: 200 })).toEqual([]);
    expect(engine.exitCode).toBeNull();
  });
});

describe("MLX server lifecycle (spawnMlxServer)", () => {
  test("local mode: the server leads its own group, is recorded, and stop removes it from the record", async () => {
    const { spawnMlxServer } = await import("./mlx-runtime");
    const { ownedEngineCount } = await import("./engine-process");
    const env = localEnv();
    const saved = { mode: process.env.MANTHAN_MODE, dir: process.env.MANTHAN_STATE_DIR };
    process.env.MANTHAN_MODE = env.MANTHAN_MODE;
    process.env.MANTHAN_STATE_DIR = env.MANTHAN_STATE_DIR;
    try {
      const before = ownedEngineCount();
      const { child, stop } = spawnMlxServer(["sleep", "30"], { stdout: "ignore", stderr: "ignore", env: { ...process.env }, port: 1 });
      procs.push(child);
      expect(ownedEngineCount()).toBe(before + 1);
      const rec = readEngineRecord({ ...process.env } as Record<string, string>);
      expect(rec?.engines.some((e: { pid: number }) => e.pid === child.pid)).toBe(true);
      stop();
      await child.exited;
      expect(child.signalCode === "SIGTERM" || child.signalCode === "SIGKILL").toBe(true);
      await Bun.sleep(20);
      expect(ownedEngineCount()).toBe(before);
    } finally {
      if (saved.mode === undefined) delete process.env.MANTHAN_MODE;
      else process.env.MANTHAN_MODE = saved.mode;
      if (saved.dir === undefined) delete process.env.MANTHAN_STATE_DIR;
      else process.env.MANTHAN_STATE_DIR = saved.dir;
    }
  });

  test("connected mode: a plain child, not recorded", async () => {
    const { spawnMlxServer } = await import("./mlx-runtime");
    const { ownedEngineCount } = await import("./engine-process");
    const saved = process.env.MANTHAN_MODE;
    delete process.env.MANTHAN_MODE;
    try {
      const before = ownedEngineCount();
      const { child, stop } = spawnMlxServer(["sleep", "30"], { stdout: "ignore", stderr: "ignore", env: { ...process.env }, port: 1 });
      procs.push(child);
      expect(ownedEngineCount()).toBe(before);
      stop();
      await child.exited;
    } finally {
      if (saved !== undefined) process.env.MANTHAN_MODE = saved;
    }
  });
});
