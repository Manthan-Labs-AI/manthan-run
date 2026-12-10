/**
 * Local mode never runs sudo. A user runtime asks for no password and takes no privilege.
 *
 * Regression (RC8 and RC10, verbose serve, 7 Dec 2026): `manthan serve <model>` with
 * MANTHAN_VERBOSE=1 ran `sudo -v` before `sudo -n purge` ("[agent] reclaiming purgeable RAM (sudo
 * purge)", then "sudo: a password is required"). Non-verbose runs only skipped it because the CLI
 * set NO_PURGE=1.
 *
 * The real CLI in a child with the mock engine; a preload replaces every process spawn so a sudo
 * attempt is recorded and never executed. No model, no GPU, nothing past loopback.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { purgeAllowed } from "./purge-mac";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import { freePort, isolatedHome, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";

let mock: MockLlama;
let home: IsolatedHome;
let child: CliChild;
let record: string;

/** Bun preload: every spawn whose argv names sudo or purge is written to `record` and never run. */
function denySudoPreload(recordPath: string): string {
  return `
import { appendFileSync } from "node:fs";
import * as cp from "node:child_process";
const RECORD = ${JSON.stringify(recordPath)};
const privileged = (argv) => argv.some((a) => /(^|\\/)(sudo|purge|doas)$/.test(String(a)));
const note = (argv) => appendFileSync(RECORD, JSON.stringify(argv) + "\\n");
const realSpawn = Bun.spawn;
Bun.spawn = (cmd, opts) => {
  const argv = Array.isArray(cmd) ? cmd : cmd.cmd;
  if (privileged(argv)) { note(argv); return realSpawn(["/usr/bin/false"], { stdin: "ignore", stdout: "ignore", stderr: "ignore" }); }
  return realSpawn(cmd, opts);
};
const realSpawnSync = Bun.spawnSync;
Bun.spawnSync = (cmd, opts) => {
  const argv = Array.isArray(cmd) ? cmd : cmd.cmd;
  if (privileged(argv)) { note(argv); return realSpawnSync(["/usr/bin/false"]); }
  return realSpawnSync(cmd, opts);
};
for (const name of ["spawn", "spawnSync", "execFile", "execFileSync"]) {
  const real = cp[name];
  try {
    Object.defineProperty(cp, name, { value: (file, args, ...rest) => {
      const argv = [file, ...(Array.isArray(args) ? args : [])];
      if (privileged(argv)) { note(argv); return real("/usr/bin/false", [], ...rest); }
      return real(file, args, ...rest);
    } });
  } catch {}
}
`;
}

beforeAll(async () => {
  home = isolatedHome("manthan-no-sudo-test-");
  record = join(home.home, "privileged-spawns.log");
  const preload = join(home.home, "deny-sudo-preload.ts");
  writeFileSync(preload, denySudoPreload(record));
  mock = await startMockLlama({ modelId: MODEL, slotSavePath: home.slotCacheDir });
  const port = await freePort();
  // Verbose, and NO_PURGE not set: the conditions under which RC10 tried sudo.
  child = spawnCli(
    ["serve", MODEL, "--port", String(port), "--ctx", "8192", "--verbose"],
    home,
    { MANTHAN_TEST_ENGINE_URL: mock.url, MANTHAN_TEST_FORCE_CAFFEINATE: "1", NO_PURGE: "", MANTHAN_VERBOSE: "1" },
    preload,
  );
  await waitForLocalServer(child, port);
}, 60_000);

afterAll(async () => {
  child?.kill();
  await child?.exited;
  await mock?.stop();
  home?.cleanup();
});

describe("local mode: no sudo", () => {
  test("a verbose serve spawns no sudo or purge and prints no purge line", async () => {
    await child.stop();
    expect(existsSync(record) ? readFileSync(record, "utf8") : "").toBe("");
    expect(child.output()).not.toMatch(/sudo|purge/i);
  }, 30_000);

  test("the agent refuses to purge in local mode, whatever NO_PURGE says; a connected agent still may", () => {
    expect(purgeAllowed({ MANTHAN_MODE: "local" } as NodeJS.ProcessEnv)).toBe(false);
    expect(purgeAllowed({ MANTHAN_MODE: "local", NO_PURGE: "0" } as NodeJS.ProcessEnv)).toBe(false);
    expect(purgeAllowed({} as NodeJS.ProcessEnv)).toBe(true);
  });
});
