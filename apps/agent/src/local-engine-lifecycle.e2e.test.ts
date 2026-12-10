/**
 * Local mode: the engine the agent starts never outlives it, and stopping it needs no process
 * listing. The real CLI in a child, which starts the mock engine EXECUTABLE (testing/
 * mock-engine-bin.ts) through the normal engine spawn and lifecycle (run-mode.ts `testEngineBin`),
 * so the agent owns a real child engine process. No model, no GPU, loopback only.
 *
 * Every child runs with a PATH that has no `ps`, `pgrep` or `pkill` (as in a sandbox that refuses
 * them), so nothing below can rely on discovering the process tree.
 *
 *   1. SIGTERM to the launched pid: the engine is gone within the bound, ports free, state removed.
 *   2. The same when the engine ignores SIGTERM (the agent escalates to SIGKILL).
 *   3. macOS, through the caffeinate re-exec: SIGTERM to the launched pid stops everything.
 *   4. macOS, through the caffeinate re-exec: the inner agent is SIGKILLed (it can clean up
 *      nothing); the wrapper still stops the engine from the agent's record.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { chmodSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  freePort,
  isolatedHome,
  pidAlive,
  portListening,
  spawnCli,
  waitForLocalServer,
  type CliChild,
  type IsolatedHome,
} from "./testing/local-cli";

const MODEL = "test-model";
const MOCK_ENGINE = join(import.meta.dir, "testing", "mock-engine-bin.ts");
/** Everything must be gone this long after the signal (agent grace 3 s + kill wait 1 s, plus slack). */
const GONE_WITHIN_MS = 8_000;

/** A bin folder with every tool of /usr/bin and /bin except the process listers. */
function pathWithoutProcessListers(root: string): string {
  const dir = join(root, "nops-bin");
  mkdirSync(dir, { recursive: true });
  const banned = new Set(["ps", "pgrep", "pkill"]);
  for (const src of ["/usr/bin", "/bin"]) {
    for (const name of readdirSync(src)) {
      if (banned.has(name) || existsSync(join(dir, name))) continue;
      try {
        symlinkSync(join(src, name), join(dir, name));
      } catch {
        // skip
      }
    }
  }
  return dir;
}

/** `#!/bin/sh` launcher for the mock engine: exec keeps one pid, as a real engine binary has. */
function engineLauncher(root: string): string {
  const path = join(root, "mock-engine");
  writeFileSync(path, `#!/bin/sh\nexec "${process.execPath}" "${MOCK_ENGINE}" "$@"\n`);
  chmodSync(path, 0o755);
  return path;
}

type Started = {
  home: IsolatedHome;
  child: CliChild;
  port: number;
  enginePort: number;
  enginePid: number;
  pidFile: string;
};

const started: Started[] = [];

async function startServe(extra: Record<string, string> = {}): Promise<Started> {
  const home = isolatedHome("manthan-engine-life-");
  const port = await freePort();
  const enginePort = await freePort();
  const pidFile = join(home.home, "engine.pid");
  const child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, {
    PATH: pathWithoutProcessListers(home.home),
    MANTHAN_TEST_ENGINE_URL: `http://127.0.0.1:${enginePort}`,
    MANTHAN_TEST_ENGINE_BIN: engineLauncher(home.home),
    MOCK_ENGINE_PID_FILE: pidFile,
    ...extra,
  });
  const s: Started = { home, child, port, enginePort, enginePid: 0, pidFile };
  started.push(s);
  await waitForLocalServer(child, port);
  s.enginePid = Number(readFileSync(pidFile, "utf8").trim());
  return s;
}

function stateFile(s: Started): string {
  return join(s.home.stateDir, "local-server.json");
}

function engineRecord(s: Started): string {
  return join(s.home.stateDir, "engine.json");
}

async function waitGone(s: Started, alsoPids: number[] = []): Promise<void> {
  const deadline = Date.now() + GONE_WITHIN_MS;
  while (Date.now() < deadline) {
    const busy =
      pidAlive(s.enginePid) ||
      alsoPids.some(pidAlive) ||
      (await portListening(s.enginePort)) ||
      (await portListening(s.port));
    if (!busy) return;
    await Bun.sleep(100);
  }
}

afterAll(async () => {
  for (const s of started) {
    for (const pid of [s.enginePid]) {
      try {
        if (pid > 1) process.kill(pid, "SIGKILL");
      } catch {
        // already gone
      }
    }
    s.child.kill();
    await s.child.exited;
    s.home.cleanup();
  }
});

describe("local mode: the engine never outlives the agent (no ps or pgrep available)", () => {
  test("SIGTERM to the launched pid stops the engine it owns, frees both ports and removes state", async () => {
    const s = await startServe();
    expect(pidAlive(s.enginePid)).toBe(true);
    // The agent recorded the engine it owns, readable by the owner only.
    const rec = JSON.parse(readFileSync(engineRecord(s), "utf8")) as {
      agentPid: number;
      engines: Array<{ pid: number; pgid: number | null }>;
    };
    expect(rec.engines.map((e) => e.pid)).toEqual([s.enginePid]);
    expect(rec.engines[0]!.pgid).toBe(s.enginePid);
    expect(statSync(engineRecord(s)).mode & 0o777).toBe(0o600);

    process.kill(s.child.proc.pid, "SIGTERM");
    await waitGone(s);
    expect(pidAlive(s.enginePid)).toBe(false);
    expect(await portListening(s.enginePort)).toBe(false);
    expect(await portListening(s.port)).toBe(false);
    expect(await s.child.exited).toBe(143);
    expect(existsSync(stateFile(s))).toBe(false);
    expect(existsSync(engineRecord(s))).toBe(false);
  }, 40_000);

  test("an engine that ignores SIGTERM is SIGKILLed within the bound", async () => {
    const s = await startServe({ MOCK_ENGINE_IGNORE_TERM: "1" });
    const t0 = Date.now();
    process.kill(s.child.proc.pid, "SIGTERM");
    await waitGone(s);
    expect(pidAlive(s.enginePid)).toBe(false);
    expect(Date.now() - t0).toBeLessThan(GONE_WITHIN_MS);
    expect(await s.child.exited).toBe(143);
    expect(existsSync(engineRecord(s))).toBe(false);
  }, 40_000);

  test.if(process.platform === "darwin")(
    "through the caffeinate re-exec: SIGTERM to the launched pid stops the inner agent and its engine",
    async () => {
      const s = await startServe({ MANTHAN_TEST_FORCE_CAFFEINATE: "1", NO_CAFFEINATE: "0" });
      const inner = (JSON.parse(readFileSync(stateFile(s), "utf8")) as { pid: number }).pid;
      expect(inner).not.toBe(s.child.proc.pid);
      process.kill(s.child.proc.pid, "SIGTERM");
      await waitGone(s, [inner]);
      expect(pidAlive(s.enginePid)).toBe(false);
      expect(pidAlive(inner)).toBe(false);
      expect(await portListening(s.port)).toBe(false);
      expect(await s.child.exited).toBe(143);
      expect(existsSync(stateFile(s))).toBe(false);
      expect(existsSync(engineRecord(s))).toBe(false);
    },
    40_000,
  );

  test.if(process.platform === "darwin")(
    "through the caffeinate re-exec: the inner agent SIGKILLed, the wrapper still stops the engine",
    async () => {
      const s = await startServe({ MANTHAN_TEST_FORCE_CAFFEINATE: "1", NO_CAFFEINATE: "0" });
      const inner = (JSON.parse(readFileSync(stateFile(s), "utf8")) as { pid: number }).pid;
      expect(inner).not.toBe(s.child.proc.pid);
      // What a harness that signals the wrong pid and then kills the listener does.
      process.kill(inner, "SIGKILL");
      await waitGone(s, [inner, s.child.proc.pid]);
      expect(pidAlive(s.enginePid)).toBe(false);
      expect(await portListening(s.enginePort)).toBe(false);
      expect(await portListening(s.port)).toBe(false);
      expect(pidAlive(s.child.proc.pid)).toBe(false);
      await s.child.exited;
      expect(existsSync(engineRecord(s))).toBe(false);
      expect(existsSync(stateFile(s))).toBe(false);
    },
    40_000,
  );
});
