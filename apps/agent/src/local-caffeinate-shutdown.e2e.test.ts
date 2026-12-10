/**
 * Local mode shutdown through the macOS caffeinate re-exec. The real CLI, the mock engine, and on
 * macOS the real `/usr/bin/caffeinate` (it only holds a power assertion; no model, no GPU).
 *
 * On macOS, `caffeinate -dims -- <agent>` execs the agent in its own pid and forks a helper that
 * holds the assertion, so the tree is: launched pid -> inner agent (the listener) -> caffeinate
 * helper. A SIGTERM to the launched pid must stop all of it, and the inner agent's own shutdown
 * must run (state file removed). On other platforms there is no re-exec and the same checks hold
 * for the single process.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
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

/** Every descendant of `pid` (children first is not needed here; order is irrelevant). */
function descendants(pid: number): number[] {
  const out: number[] = [];
  const r = spawnSync("pgrep", ["-P", String(pid)], { encoding: "utf8" });
  for (const line of (r.stdout || "").trim().split("\n")) {
    const kid = Number(line.trim());
    if (kid > 1) out.push(kid, ...descendants(kid));
  }
  return out;
}

/**
 * Command line of `pid` ("" when it is gone). pgrep, not ps: /bin/ps is setuid and a sandboxed run
 * (oss/verify.ts runs the public tests under sandbox-exec) is refused it, which made every command
 * read as empty.
 */
function commandOf(pid: number): string {
  const out = spawnSync("pgrep", ["-lf", "."], { encoding: "utf8" }).stdout || "";
  const line = out.split("\n").find((l) => l.startsWith(`${pid} `));
  return line ? line.slice(String(pid).length + 1).trim() : "";
}

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let port: number;
let tree: number[] = [];

beforeAll(async () => {
  home = isolatedHome("manthan-caffeinate-test-");
  mock = await startMockLlama({ modelId: MODEL, slotSavePath: home.slotCacheDir });
  port = await freePort();
  child = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, {
    MANTHAN_TEST_ENGINE_URL: mock.url,
    MANTHAN_TEST_FORCE_CAFFEINATE: "1",
    NO_CAFFEINATE: "0",
  });
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  // Leave nothing behind, whatever the outcome.
  for (const pid of [...tree, ...descendants(child?.proc.pid ?? 0)]) {
    try {
      process.kill(pid, "SIGKILL");
    } catch {
      // already gone
    }
  }
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

describe("local mode: SIGTERM to the launched pid through the caffeinate re-exec", () => {
  test("stops the whole tree, runs the server's own shutdown, and frees the port", async () => {
    const launched = child.proc.pid;
    const statePath = join(home.stateDir, "local-server.json");
    expect(existsSync(statePath)).toBe(true);
    const listenerPid = (JSON.parse(readFileSync(statePath, "utf8")) as { pid: number }).pid;
    tree = [launched, ...descendants(launched)];

    if (process.platform === "darwin") {
      // The re-exec really ran: the listener is a different process, and caffeinate is in the tree.
      expect(listenerPid).not.toBe(launched);
      expect(tree).toContain(listenerPid);
      expect(tree.some((pid) => /\bcaffeinate\b/.test(commandOf(pid)))).toBe(true);
    } else {
      expect(listenerPid).toBe(launched);
    }

    process.kill(launched, "SIGTERM");
    const deadline = Date.now() + 15_000;
    let settled = false;
    while (Date.now() < deadline) {
      const alive = tree.filter(pidAlive);
      if (alive.length === 0 && !existsSync(statePath) && !(await portListening(port))) {
        settled = true;
        break;
      }
      await Bun.sleep(100);
    }
    const leftovers = tree.filter(pidAlive).map((pid) => `${pid} ${commandOf(pid)}`);
    expect(leftovers).toEqual([]);
    expect(await portListening(port)).toBe(false);
    expect(existsSync(statePath)).toBe(false);
    expect(settled).toBe(true);
    expect(await child.exited).toBe(143);
    // The inner agent's graceful path ran (it removed the state file itself).
    expect(child.output()).not.toContain("Unknown command");
  }, 40_000);
});
