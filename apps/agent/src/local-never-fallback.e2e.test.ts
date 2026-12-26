/**
 * The two modes never turn into each other. A connected start that cannot reach or is refused by
 * the API stops with its own exit code and serves nothing locally; a local start with a connected
 * configuration on disk never dials it. Real CLI child, loopback only, no engine.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import {
  freePort,
  isolatedHome,
  portListening,
  spawnCli,
  waitForLocalServer,
  writeConnectedConfig,
  type CliChild,
  type IsolatedHome,
} from "./testing/local-cli";

/**
 * `manthan run` in connected mode is macOS only: its preflight refuses any other system before the
 * API is dialled. The tests that need the connected start to reach the API run on a Mac.
 */
const MAC_ONLY = process.platform === "darwin";

/** A catalog model, so the connected command line passes its own checks. Never loaded here. */
const CATALOG_MODEL = "gemma-4-e4b";
const LOCAL_SERVE_PORT_ENV = "MANTHAN_SERVE_PORT";

let home: IsolatedHome | null = null;
let child: CliChild | null = null;
let mock: MockLlama | null = null;
const closers: Array<() => void | Promise<void>> = [];

afterEach(async () => {
  child?.kill();
  await child?.exited;
  child = null;
  for (const close of closers.splice(0)) await close();
  await mock?.stop();
  mock = null;
  home?.cleanup();
  home = null;
});

/** A loopback TCP listener that only counts who connects. */
async function countingListener(): Promise<{ port: number; connections: () => number }> {
  let n = 0;
  const srv: Server = createServer((sock) => {
    n++;
    sock.destroy();
  });
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
  closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
  const addr = srv.address();
  return { port: typeof addr === "object" && addr ? addr.port : 0, connections: () => n };
}

/** A stand-in Manthan API on loopback: accepts the agent socket, records `hello`, then refuses. */
function refusingApi(): { port: number; hellos: Array<Record<string, unknown>>; upgrades: () => number } {
  const hellos: Array<Record<string, unknown>> = [];
  let upgrades = 0;
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(req, srv) {
      if (new URL(req.url).pathname === "/agent/connect" && srv.upgrade(req)) {
        upgrades++;
        return undefined;
      }
      return new Response("not found", { status: 404 });
    },
    websocket: {
      message(ws, raw) {
        const msg = JSON.parse(String(raw)) as Record<string, unknown>;
        if (msg.type !== "hello") return;
        hellos.push(msg);
        ws.send(JSON.stringify({ type: "error", error: "invalid machine token" }));
        ws.close(1008, "invalid machine token");
      },
    },
  });
  closers.push(() => {
    void server.stop(true);
  });
  return { port: server.port ?? 0, hellos, upgrades: () => upgrades };
}

describe("connected mode never falls back to local", () => {
  test.if(MAC_ONLY)("API unreachable: exit 69, a clear message, nothing served locally, no engine touched", async () => {
    home = isolatedHome();
    writeConnectedConfig(home);
    mock = await startMockLlama({ modelId: CATALOG_MODEL });
    const deadApiPort = await freePort();
    const servePort = await freePort();
    child = spawnCli(["run", CATALOG_MODEL, "--yes", "--ctx", "8192"], home, {
      // A fixed 32 GB Mac (test seam): these tests are about connected mode, not memory; on a smaller runner
      // (GitHub's 8 GB Macs) the memory preflight would refuse the model before the connected path runs.
      MANTHAN_TEST_MEMORY: "32:24:21.33",
      PORT: String(deadApiPort),
      [LOCAL_SERVE_PORT_ENV]: String(servePort),
      // Present in the environment, and ignored: the seam is local mode only.
      MANTHAN_TEST_ENGINE_URL: mock.url,
    });

    let sawLocalPort = false;
    let done = false;
    const watch = (async () => {
      while (!done) {
        if (await portListening(servePort)) sawLocalPort = true;
        await Bun.sleep(50);
      }
    })();
    const code = await child.exited;
    done = true;
    await watch;

    const out = child.output();
    expect(code).toBe(69);
    expect(out).toContain("Cannot reach the Manthan API");
    expect(out).toContain("not falling back to local mode");
    expect(out).not.toContain("Local mode:");
    expect(sawLocalPort).toBe(false);
    expect(await portListening(11500)).toBe(false);
    expect(existsSync(join(home.stateDir, "local-server.json"))).toBe(false);
    expect(mock.calls).toHaveLength(0);
  }, 90_000);

  test.if(MAC_ONLY)("credential refused before the first accept: exit 77, no retry loop, nothing served locally", async () => {
    home = isolatedHome();
    writeConnectedConfig(home);
    const api = refusingApi();
    const servePort = await freePort();
    child = spawnCli(["run", CATALOG_MODEL, "--yes", "--ctx", "8192"], home, {
      // A fixed 32 GB Mac (test seam): these tests are about connected mode, not memory; on a smaller runner
      // (GitHub's 8 GB Macs) the memory preflight would refuse the model before the connected path runs.
      MANTHAN_TEST_MEMORY: "32:24:21.33",
      PORT: String(api.port),
      MOCK_INFERENCE: "1",
      [LOCAL_SERVE_PORT_ENV]: String(servePort),
    });
    const code = await child.exited;
    const out = child.output();
    expect(code).toBe(77);
    expect(out).toContain("not falling back to local mode");
    expect(out).not.toContain("Local mode:");
    expect(api.hellos).toHaveLength(1);
    expect(api.upgrades()).toBe(1);
    expect(await portListening(servePort)).toBe(false);
    expect(existsSync(join(home.stateDir, "local-server.json"))).toBe(false);
    // The credential itself is never printed.
    expect(out).not.toContain("mk_test_key_for_local_tests");
  }, 90_000);

  test("--connected with no configuration: exit 2 before anything starts", async () => {
    home = isolatedHome();
    child = spawnCli(["run", CATALOG_MODEL, "--connected", "--yes"], home);
    expect(await child.exited).toBe(2);
    expect(child.output()).toContain("No connected configuration. Run `manthan connect`.");
    expect(existsSync(join(home.stateDir, "local-server.json"))).toBe(false);
  }, 30_000);

  test("a damaged configuration is an error, not a local run", async () => {
    home = isolatedHome();
    await Bun.write(home.configPath, "{not json");
    child = spawnCli(["run", CATALOG_MODEL, "--yes"], home);
    expect(await child.exited).toBe(2);
    expect(child.output()).toContain("cannot be used");
    expect(child.output()).not.toContain("running locally");
  }, 30_000);

  test("--local and --connected together: exit 2", async () => {
    home = isolatedHome();
    child = spawnCli(["run", CATALOG_MODEL, "--local", "--connected"], home);
    expect(await child.exited).toBe(2);
    expect(child.output()).toContain("Use either --local or --connected, not both.");
  }, 30_000);
});

describe("local mode never dials the configured API", () => {
  test("a connected configuration plus --local serves locally with zero connections to the API", async () => {
    home = isolatedHome();
    writeConnectedConfig(home);
    const api = await countingListener();
    mock = await startMockLlama({ modelId: "test-model", slotSavePath: home.slotCacheDir });
    const servePort = await freePort();
    child = spawnCli(["run", "test-model", "--local", "--port", String(servePort), "--ctx", "8192"], home, {
      PORT: String(api.port),
      MANTHAN_TEST_ENGINE_URL: mock.url,
    });
    await waitForLocalServer(child, servePort);
    expect(child.output()).toContain("[manthan] Local mode (explicit): the connected account is not used.");

    const res = await fetch(`http://127.0.0.1:${servePort}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "test-model", messages: [{ role: "user", content: "hi" }] }),
    });
    expect(res.status).toBe(200);
    expect(await child.stop(8000)).toBe(143);
    expect(api.connections()).toBe(0);
    const out = child.output();
    expect(out).not.toContain("probing API");
    expect(out).not.toContain("mk_test_key_for_local_tests");
  }, 60_000);

  test("no configuration: `run` is local, with the notice", async () => {
    home = isolatedHome();
    mock = await startMockLlama({ modelId: "test-model", slotSavePath: home.slotCacheDir });
    const servePort = await freePort();
    child = spawnCli(["run", "test-model", "--port", String(servePort), "--ctx", "8192"], home, {
      MANTHAN_TEST_ENGINE_URL: mock.url,
    });
    await waitForLocalServer(child, servePort);
    expect(child.output()).toContain("[manthan] No account configured: running locally. The model runs on this Mac.");
    expect(await child.stop(8000)).toBe(143);
  }, 60_000);
});
