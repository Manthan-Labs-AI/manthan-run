/**
 * One `manthan serve` per state folder (9 Dec 2026). A second serve shared the engine record and
 * its shutdown cleanup stopped the first one's model; it is now refused before anything starts.
 * Stand-in engine (mock llama), isolated HOME, no model.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import { freePort, isolatedHome, spawnCli, waitForLocalServer, type CliChild, type IsolatedHome } from "./testing/local-cli";

const MODEL = "test-model";
let mock: MockLlama;
let home: IsolatedHome;
let first: CliChild;
let port: number;

beforeAll(async () => {
  home = isolatedHome();
  mock = await startMockLlama({ modelId: MODEL, slotSavePath: home.slotCacheDir });
  port = await freePort();
  first = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "8192"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
  await waitForLocalServer(first, port);
}, 60_000);

afterAll(async () => {
  first?.kill();
  await first?.exited;
  await mock?.stop();
  home?.cleanup();
});

describe("single serve per state folder", () => {
  test("a second serve on another port is refused with exit 2 and the first keeps serving", async () => {
    const other = await freePort();
    const second = spawnCli(["serve", MODEL, "--port", String(other), "--ctx", "8192"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
    const code = await second.exited;
    expect(code).toBe(2);
    expect(second.output()).toContain(`Manthan is already serving on port ${port} (pid `);
    expect(second.output()).toContain("Only one `manthan serve` runs at a time");
    const res = await fetch(`http://127.0.0.1:${port}/health`);
    expect(res.status).toBe(200);
    expect(((await res.json()) as { ready: boolean }).ready).toBe(true);
  }, 60_000);

  test("a clean stop removes the lock; after a kill -9 the stale lock is taken over", async () => {
    await first.stop();
    expect(existsSync(join(home.stateDir, "serve.lock"))).toBe(false);
    const again = await freePort();
    first = spawnCli(["serve", MODEL, "--port", String(again), "--ctx", "8192"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
    await waitForLocalServer(first, again);
    first.kill(); // SIGKILL: no exit hook, the lock stays behind with a dead pid
    await first.exited;
    expect(existsSync(join(home.stateDir, "serve.lock"))).toBe(true);
    const third = await freePort();
    first = spawnCli(["serve", MODEL, "--port", String(third), "--ctx", "8192"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
    await waitForLocalServer(first, third);
  }, 90_000);
});
