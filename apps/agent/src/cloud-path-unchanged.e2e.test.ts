/**
 * The connected path after the transport seam: the agent still dials `/agent/connect`, sends the
 * same `hello`, reports a job's frames over the socket, and keeps its reconnect loop once the API has
 * accepted it. Real CLI child against a stand-in API on loopback; MOCK_INFERENCE, so no engine.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { getAgentTransport, sendAgentFrame, setAgentTransport, type AgentOutboundFrame, type AgentTransport } from "./job-transport";
import { freePort, isolatedHome, portListening, spawnCli, writeConnectedConfig, type CliChild, type IsolatedHome } from "./testing/local-cli";

/** Every key the Mac CLI agent has always sent in `hello`. */
const HELLO_KEYS = [
  "activeJobs",
  "contextN",
  "enterpriseId",
  "enterpriseShared",
  "gpu",
  "installId",
  "installSecret",
  "llamaCpp",
  "llamaPreset",
  "machineId",
  "maxOutputTokens",
  "maxSlots",
  "modelFamily",
  "modelId",
  "modelPresets",
  "name",
  "ramFreeGb",
  "ramTotalGb",
  "runtimeKind",
  "shardReady",
  "shardRole",
  "slotMetrics",
  "slotOwners",
  "token",
  "type",
];
/** Present on some hosts or builds only (Mac hardware facts, a build extension's task list). */
const HELLO_OPTIONAL_KEYS = ["macHardware", "privacyTasks"];

const TERMINAL = new Set(["job_result", "job_failed"]);

let home: IsolatedHome | null = null;
let child: CliChild | null = null;
let stopApi: (() => void) | null = null;

afterEach(async () => {
  child?.kill();
  await child?.exited;
  child = null;
  stopApi?.();
  stopApi = null;
  home?.cleanup();
  home = null;
});

describe("connected path over the transport seam", () => {
  // `manthan run` in connected mode is macOS only (its preflight refuses other systems before the
  // API is dialled), so the real connected start runs on a Mac.
  test.if(process.platform === "darwin")("hello key set, job frames on the socket, reconnect after an accepted socket drops", async () => {
    home = isolatedHome();
    writeConnectedConfig(home);
    const hellos: Array<Record<string, unknown>> = [];
    const frames: Array<Record<string, unknown>> = [];
    let dropNext = true;
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch(req, srv) {
        if (new URL(req.url).pathname === "/agent/connect" && srv.upgrade(req)) return undefined;
        return new Response("not found", { status: 404 });
      },
      websocket: {
        message(ws, raw) {
          const msg = JSON.parse(String(raw)) as Record<string, unknown>;
          frames.push(msg);
          if (msg.type === "hello") {
            hellos.push(msg);
            ws.send(JSON.stringify({ type: "ok" }));
            ws.send(
              JSON.stringify({
                type: "job",
                job: { id: `job-${hellos.length}`, messages: [{ role: "user", content: "ping" }], session_id: "s1" },
              }),
            );
            return;
          }
          // First accepted socket: drop it once its job has reported, to see the reconnect.
          if (TERMINAL.has(String(msg.type)) && dropNext) {
            dropNext = false;
            ws.close(1011, "restart");
          }
        },
      },
    });
    stopApi = () => {
      void server.stop(true);
    };
    const servePort = await freePort();
    child = spawnCli(["run", "gemma-4-e4b", "--yes", "--ctx", "8192"], home, {
      // A fixed 32 GB Mac (test seam): these tests are about connected mode, not memory; on a smaller runner
      // (GitHub's 8 GB Macs) the memory preflight would refuse the model before the connected path runs.
      MANTHAN_TEST_MEMORY: "32:24:21.33",
      PORT: String(server.port),
      MOCK_INFERENCE: "1",
      HEARTBEAT_MS: "200",
      MANTHAN_SERVE_PORT: String(servePort),
    });

    const deadline = Date.now() + 15_000;
    const terminal = (): Array<Record<string, unknown>> => frames.filter((f) => TERMINAL.has(String(f.type)));
    while ((hellos.length < 2 || terminal().length < 2) && Date.now() < deadline) await Bun.sleep(50);

    // The same hello as before the seam.
    expect(hellos.length).toBeGreaterThanOrEqual(2);
    const keys = Object.keys(hellos[0]!).filter((k) => !HELLO_OPTIONAL_KEYS.includes(k)).sort();
    expect(keys).toEqual(HELLO_KEYS);
    expect(hellos[0]).toMatchObject({ type: "hello", enterpriseId: "ent_test", shardRole: "full", runtimeKind: "llamacpp", modelId: "mock" });
    expect(hellos[0]!.token).toBe("mk_test_key_for_local_tests");
    expect(Object.keys(hellos[0]!)).not.toContain("mode");
    // A source checkout has no compiled version, so the v0.1.10 field is absent.
    expect(Object.keys(hellos[0]!)).not.toContain("agentVersion");

    // Each job reported over the socket it arrived on: progress, then exactly one terminal frame.
    // (No engine runs here, so the terminal frame is the agent's own failure report.)
    expect(terminal().map((f) => f.jobId)).toEqual(["job-1", "job-2"]);
    expect(frames.some((f) => f.type === "job_progress" && f.jobId === "job-1")).toBe(true);
    expect(frames.some((f) => f.type === "heartbeat")).toBe(true);

    // An accepted machine reconnects; it does not exit, and it serves nothing locally.
    expect(await portListening(servePort)).toBe(false);
    expect(existsSync(join(home.stateDir, "local-server.json"))).toBe(false);
    expect(child.output()).not.toContain("Local mode");
    expect(child.output()).not.toContain("not falling back");
    let exited = false;
    void child.exited.then(() => {
      exited = true;
    });
    await Bun.sleep(200);
    expect(exited).toBe(false);
  }, 60_000);

  // v0.1.10: a released binary (version compiled in) adds `agentVersion` and changes nothing else.
  test.if(process.platform === "darwin")("a released build adds its version to the same hello", async () => {
    home = isolatedHome();
    writeConnectedConfig(home);
    const hellos: Array<Record<string, unknown>> = [];
    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch(req, srv) {
        if (new URL(req.url).pathname === "/agent/connect" && srv.upgrade(req)) return undefined;
        return new Response("not found", { status: 404 });
      },
      websocket: {
        message(ws, raw) {
          const msg = JSON.parse(String(raw)) as Record<string, unknown>;
          if (msg.type === "hello") {
            hellos.push(msg);
            ws.send(JSON.stringify({ type: "ok" }));
          }
        },
      },
    });
    stopApi = () => {
      void server.stop(true);
    };
    const servePort = await freePort();
    child = spawnCli(
      ["run", "gemma-4-e4b", "--yes", "--ctx", "8192"],
      home,
      { MANTHAN_TEST_MEMORY: "32:24:21.33", PORT: String(server.port), MOCK_INFERENCE: "1", HEARTBEAT_MS: "200", MANTHAN_SERVE_PORT: String(servePort) },
      undefined,
      ["--define", 'MANTHAN_VERSION="0.1.10"'],
    );
    const deadline = Date.now() + 15_000;
    while (hellos.length < 1 && Date.now() < deadline) await Bun.sleep(50);
    expect(hellos.length).toBeGreaterThanOrEqual(1);
    expect(hellos[0]!.agentVersion).toBe("0.1.10");
    const keys = Object.keys(hellos[0]!).filter((k) => !HELLO_OPTIONAL_KEYS.includes(k) && k !== "agentVersion").sort();
    expect(keys).toEqual(HELLO_KEYS);
  }, 60_000);
});

describe("agent transport", () => {
  test("frames go to the installed sender, and replacing the transport reroutes them", () => {
    const saved = getAgentTransport();
    try {
      const cloud: AgentOutboundFrame[] = [];
      const local: AgentOutboundFrame[] = [];
      const make = (kind: "cloud" | "local", sink: AgentOutboundFrame[]): AgentTransport => ({
        kind,
        send: (m) => {
          sink.push(m);
        },
        isLive: () => true,
      });
      setAgentTransport(make("cloud", cloud));
      sendAgentFrame({ type: "heartbeat", activeJobs: 0 });
      sendAgentFrame({ type: "job_failed", jobId: "j1", error: "x" });
      expect(cloud.map((m) => m.type)).toEqual(["heartbeat", "job_failed"]);
      expect(getAgentTransport()?.kind).toBe("cloud");

      setAgentTransport(make("local", local));
      sendAgentFrame({ type: "job_failed", jobId: "j2", error: "y" });
      expect(local).toHaveLength(1);
      expect(cloud).toHaveLength(2);
    } finally {
      if (saved) setAgentTransport(saved);
    }
  });
});
