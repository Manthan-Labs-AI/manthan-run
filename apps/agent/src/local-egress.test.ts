/**
 * Local mode reaches nothing but loopback. The real CLI runs in a child with a preload that
 * records every fetch, WebSocket, socket connect, name lookup and child program; the test then
 * reads the record. `pull` is the one command that downloads, and here its origin is a stand-in
 * on loopback, so the download path (resume, sha256, consent, offline) is exercised too.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, readFileSync, statSync, utimesSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:net";
import { join } from "node:path";
import {
  assertOfferedInBuild,
  downloadFailedMessage,
  formatLicenseTable,
  licenseUndeclared,
  LocalModelError,
  notOfferedReason,
  pullModel,
} from "../../../scripts/manthan-local-models";
import { MAC_CATALOG } from "../../../shared/mac-catalog";
import { isLoopbackHost } from "./local-http-guard";
import type { EgressEvent } from "./testing/egress-recorder";
import { startMockLlama, type MockLlama } from "./testing/mock-llama";
import {
  freePort,
  isolatedHome,
  PUBLIC_BUILD_FLAGS,
  REPO_ROOT,
  spawnCli,
  waitForLocalServer,
  type CliChild,
  type IsolatedHome,
} from "./testing/local-cli";

const RECORDER = join(REPO_ROOT, "apps/agent/src/testing/egress-recorder.ts");
/** Programs local mode may start: facts about this machine, and the downloader for `pull`. */
const LOCAL_PROGRAMS = new Set(["sysctl", "vm_stat", "sw_vers", "ioreg", "system_profiler", "nvidia-smi", "df", "uname", "curl"]);

let home: IsolatedHome | null = null;
let mock: MockLlama | null = null;
const children: CliChild[] = [];
const closers: Array<() => void> = [];

afterEach(async () => {
  for (const c of children.splice(0)) {
    c.kill();
    await c.exited;
  }
  for (const close of closers.splice(0)) close();
  await mock?.stop();
  mock = null;
  home?.cleanup();
  home = null;
});

function run(h: IsolatedHome, args: string[], env: Record<string, string> = {}, bunFlags: string[] = []): CliChild {
  const c = spawnCli(args, h, { MANTHAN_EGRESS_LOG: join(h.home, "egress.jsonl"), ...env }, RECORDER, bunFlags);
  children.push(c);
  return c;
}

function events(h: IsolatedHome): EgressEvent[] {
  const path = join(h.home, "egress.jsonl");
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((l) => JSON.parse(l) as EgressEvent);
}

/** Every recorded destination is loopback, and every program is a local one with loopback URLs only. */
function expectLoopbackOnly(evs: EgressEvent[]): void {
  for (const ev of evs) {
    if (ev.kind === "spawn") {
      const program = (ev.argv[0] ?? "").split("/").pop() ?? "";
      expect(LOCAL_PROGRAMS.has(program) ? "local program" : `unexpected program: ${ev.argv.join(" ")}`).toBe("local program");
      for (const arg of ev.argv) {
        if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(arg)) continue;
        const host = new URL(arg).hostname.replace(/^\[|\]$/g, "");
        expect(isLoopbackHost(host) ? "loopback" : `${program} was given ${arg}`).toBe("loopback");
      }
      continue;
    }
    expect(isLoopbackHost(ev.host) ? "loopback" : `${ev.kind} via ${ev.via} to ${ev.host}`).toBe("loopback");
  }
}

describe("local mode egress", () => {
  test("serve, every request kind, models, ps and doctor reach loopback only", async () => {
    home = isolatedHome();
    mock = await startMockLlama({ modelId: "test-model", slotSavePath: home.slotCacheDir });
    const port = await freePort();
    const base = `http://127.0.0.1:${port}`;
    const server = run(home, ["serve", "test-model", "--port", String(port), "--ctx", "8192"], {
      MANTHAN_TEST_ENGINE_URL: mock.url,
    });
    await waitForLocalServer(server, port);

    const post = (path: string, body: unknown): Promise<Response> =>
      fetch(`${base}${path}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
    const user = (content: string) => [{ role: "user", content }];
    const tool = { name: "Read", description: "Read a file", input_schema: { type: "object", properties: { file_path: { type: "string" } } } };
    const statuses = [
      (await fetch(`${base}/health`)).status,
      (await fetch(`${base}/v1/models`)).status,
      (await fetch(`${base}/api/hello`)).status,
      (await post("/v1/chat/completions", { model: "m", messages: user("plain") })).status,
      (await post("/v1/chat/completions", { model: "m", stream: true, messages: user("stream [[mock:reasoning]]") })).status,
      (await post("/v1/chat/completions", {
        model: "m",
        tools: [{ type: "function", function: { name: "Read", parameters: { type: "object", properties: {} } } }],
        messages: user("tool [[mock:tool]]"),
      })).status,
      (await post("/v1/messages", { model: "m", max_tokens: 64, messages: user("anthropic plain") })).status,
      (await post("/v1/messages", { model: "m", max_tokens: 64, stream: true, tools: [tool], messages: user("anthropic tool [[mock:tool]]") })).status,
      (await post("/v1/messages/count_tokens", { model: "m", messages: user("count") })).status,
    ];
    expect(statuses).toEqual([200, 200, 200, 200, 200, 200, 200, 200, 200]);

    for (const args of [["ps"], ["models"], ["doctor"]]) {
      const c = run(home, args);
      expect(await c.exited).toBe(0);
    }
    expect(await server.stop(8000)).toBe(143);

    const evs = events(home);
    expectLoopbackOnly(evs);
    // The record is real: the engine and the health check of `ps` are in it.
    const engine = new URL(mock.url);
    const fetched = evs.filter((e) => e.kind === "fetch");
    expect(fetched.some((e) => e.kind === "fetch" && e.port === Number(engine.port))).toBe(true);
    expect(fetched.some((e) => e.kind === "fetch" && e.port === port)).toBe(true);
    // Nothing opened a WebSocket, looked up a name or started a downloader.
    expect(evs.filter((e) => e.kind === "websocket")).toEqual([]);
    expect(evs.filter((e) => e.kind === "dns" && !isLoopbackHost(e.host))).toEqual([]);
    expect(evs.filter((e) => e.kind === "spawn" && /curl$/.test(e.argv[0] ?? ""))).toEqual([]);
  }, 90_000);
});

/* ------------------------------------------------------------------ pull against a stand-in origin */

const REVISION = "0123456789abcdef0123456789abcdef01234567";
const FILE = "tiny-model-Q4_K_M.gguf";

type Bytes = Uint8Array<ArrayBuffer>;

function modelBytes(): Bytes {
  const bytes = new Uint8Array(new ArrayBuffer(1_200_000));
  for (let i = 0; i < bytes.length; i++) bytes[i] = (i * 31 + (i >> 8)) & 0xff;
  return bytes;
}

type Origin = { url: string; requests: Array<{ method: string; path: string; range: string | null }> };

function startOrigin(bytes: Bytes): Origin {
  const requests: Origin["requests"] = [];
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(req) {
      const path = new URL(req.url).pathname;
      const range = req.headers.get("range");
      requests.push({ method: req.method, path, range });
      if (path !== `/org/tiny-GGUF/resolve/${REVISION}/${FILE}`) return new Response("not found", { status: 404 });
      const common = { "accept-ranges": "bytes", "content-type": "application/octet-stream" };
      if (req.method === "HEAD") return new Response(null, { headers: { ...common, "content-length": String(bytes.length) } });
      const m = range ? /^bytes=(\d+)-(\d*)$/.exec(range) : null;
      if (m) {
        const from = Number(m[1]);
        const to = m[2] ? Number(m[2]) : bytes.length - 1;
        if (from >= bytes.length) return new Response(null, { status: 416, headers: { "content-range": `bytes */${bytes.length}` } });
        return new Response(bytes.slice(from, to + 1), {
          status: 206,
          headers: { ...common, "content-range": `bytes ${from}-${to}/${bytes.length}` },
        });
      }
      return new Response(bytes, { headers: common });
    },
  });
  closers.push(() => {
    void server.stop(true);
  });
  return { url: `http://127.0.0.1:${server.port}`, requests };
}

function writeCatalog(h: IsolatedHome, sha256: string, sizeBytes: number): string {
  const path = join(h.home, "catalog.json");
  const entry = {
    id: "tiny-model",
    displayName: "Tiny Model",
    family: "tiny",
    developer: "Example Lab",
    license: "Apache-2.0",
    licenseNote: null,
    categories: ["general"],
    primaryCategory: "general",
    lifecycle: "supported",
    validation: "estimated",
    evidence: "test fixture",
    llamaArch: "llama",
    nativeContext: 8192,
    supportsTools: true,
    supportsReasoning: false,
    summary: "A fixture.",
    limitations: [],
    builds: [{ quant: "Q4_K_M", hfRepo: "org/tiny-GGUF", revision: REVISION, file: FILE, sizeBytes, sha256 }],
    tiers: [],
  };
  writeFileSync(path, JSON.stringify([entry]));
  return path;
}

describe("pull", () => {
  const sha = (b: Uint8Array): string => createHash("sha256").update(b).digest("hex");

  function setup(wrongHash = false): { h: IsolatedHome; origin: Origin; bytes: Bytes; env: Record<string, string>; dest: string } {
    const h = isolatedHome();
    home = h;
    const bytes = modelBytes();
    const origin = startOrigin(bytes);
    const env = {
      MANTHAN_OFFLINE: "0",
      MANTHAN_TEST_CATALOG: writeCatalog(h, wrongHash ? "0".repeat(64) : sha(bytes), bytes.length),
      MANTHAN_TEST_MODEL_ORIGIN: origin.url,
    };
    return { h, origin, bytes, env, dest: join(h.modelsDir, FILE) };
  }

  test("downloads from the origin, verifies sha256, records the licence answer, loopback only", async () => {
    const { h, origin, bytes, env, dest } = setup();
    const c = run(h, ["pull", "tiny-model", "--yes"], env);
    const code = await c.exited;
    const out = c.output();
    expect(code).toBe(0);
    expect(out).toContain("Licence:    Apache-2.0");
    expect(out).toContain("Developer:  Example Lab");
    expect(out).toContain("tiny-model (Q4_K_M) is ready");
    expect(statSync(dest).size).toBe(bytes.length);
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
    expect(existsSync(`${dest}.partial`)).toBe(false);
    const accepted = join(h.stateDir, "licenses-accepted.json");
    expect(statSync(accepted).mode & 0o777).toBe(0o600);
    expect(JSON.parse(readFileSync(accepted, "utf8"))["tiny-model"].license).toBe("Apache-2.0");
    expect(origin.requests.some((r) => r.method === "GET")).toBe(true);
    const evs = events(h);
    expectLoopbackOnly(evs);
    // The record saw the downloader, and its URL is the stand-in origin.
    expect(evs.some((e) => e.kind === "spawn" && e.argv.some((a) => a.startsWith(`${origin.url}/org/tiny-GGUF/resolve/`)))).toBe(true);

    // A second pull finds the file and asks the origin for nothing.
    const before = origin.requests.length;
    const again = run(h, ["pull", "tiny-model"], env);
    expect(await again.exited).toBe(0);
    expect(again.output()).toContain("is already downloaded");
    expect(origin.requests.length).toBe(before);
  }, 60_000);

  test("a partial download resumes with a Range request and still verifies", async () => {
    const { h, origin, bytes, env, dest } = setup();
    writeFileSync(`${dest}.partial`, bytes.slice(0, 400_000));
    // Consent already on record: no prompt, no --yes.
    writeFileSync(join(h.stateDir, "licenses-accepted.json"), JSON.stringify({ "tiny-model": { license: "Apache-2.0", acceptedAt: "2026-01-01T00:00:00.000Z" } }));
    const c = run(h, ["pull", "tiny-model"], env);
    expect(await c.exited).toBe(0);
    expect(c.output()).toContain("resuming partial download");
    expect(origin.requests.some((r) => r.method === "GET" && r.range === "bytes=400000-")).toBe(true);
    expect(origin.requests.some((r) => r.method === "GET" && !r.range)).toBe(false);
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
  }, 60_000);

  test("a sha256 mismatch removes the file and fails", async () => {
    const { h, env, dest } = setup(true);
    const c = run(h, ["pull", "tiny-model", "--yes"], env);
    expect(await c.exited).not.toBe(0);
    expect(c.output()).toContain("sha256 mismatch");
    expect(existsSync(dest)).toBe(false);
  }, 60_000);

  test("no yes, no download: the licence is shown and the origin is never asked", async () => {
    const { h, origin, env, dest } = setup();
    const c = run(h, ["pull", "tiny-model"], env);
    expect(await c.exited).toBe(1);
    expect(c.output()).toContain("Licence:    Apache-2.0");
    expect(c.output()).toContain("needs a yes to its licence");
    expect(origin.requests).toEqual([]);
    expect(existsSync(dest)).toBe(false);
    expect(existsSync(join(h.stateDir, "licenses-accepted.json"))).toBe(false);
  }, 60_000);

  test("--offline refuses the download and names the fix", async () => {
    const { h, origin, env, dest } = setup();
    const c = run(h, ["pull", "tiny-model", "--yes", "--offline"], env);
    expect(await c.exited).toBe(1);
    expect(c.output()).toContain("this run is offline");
    expect(origin.requests).toEqual([]);
    expect(existsSync(dest)).toBe(false);
  }, 60_000);

  const acceptLicense = (h: IsolatedHome): void =>
    writeFileSync(join(h.stateDir, "licenses-accepted.json"), JSON.stringify({ "tiny-model": { license: "Apache-2.0", acceptedAt: "2026-01-01T00:00:00.000Z" } }));
  const gets = (o: Origin): number => o.requests.filter((r) => r.method === "GET").length;

  test("a file already verified is reported present at once from its record, without hashing or asking the origin", async () => {
    const { h, origin, env, dest } = setup();
    expect(await run(h, ["pull", "tiny-model", "--yes"], env).exited).toBe(0);
    const verify = join(h.stateDir, "model-verify.json");
    expect(statSync(verify).mode & 0o777).toBe(0o600);
    expect(JSON.parse(readFileSync(verify, "utf8"))[dest].size).toBe(statSync(dest).size);
    const before = origin.requests.length;
    const again = run(h, ["pull", "tiny-model"], env);
    expect(await again.exited).toBe(0);
    expect(again.output()).toContain("is already downloaded and verified");
    expect(again.output()).not.toContain("checking");
    expect(origin.requests.length).toBe(before);
  }, 60_000);

  test("one corrupted byte: refused, kept as .corrupt, downloaded again only with a yes", async () => {
    const { h, origin, bytes, env, dest } = setup();
    expect(await run(h, ["pull", "tiny-model", "--yes"], env).exited).toBe(0);
    const bad = bytes.slice();
    bad[600_000] = (bad[600_000]! + 1) & 0xff;
    writeFileSync(dest, bad);
    const getsBefore = gets(origin);

    const refused = run(h, ["pull", "tiny-model"], env);
    expect(await refused.exited).toBe(1);
    expect(refused.output()).toContain("does not match the catalog build");
    expect(refused.output()).toContain(`got ${sha(bad)}`);
    expect(refused.output()).toContain(`Kept as ${dest}.corrupt`);
    expect(refused.output()).toContain("pass --yes, to download it again");
    expect(existsSync(dest)).toBe(false);
    expect(sha(new Uint8Array(readFileSync(`${dest}.corrupt`)))).toBe(sha(bad));
    expect(gets(origin)).toBe(getsBefore);

    const fixed = run(h, ["pull", "tiny-model", "--yes"], env);
    expect(await fixed.exited).toBe(0);
    expect(fixed.output()).toContain("tiny-model (Q4_K_M) is ready");
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
    expect(gets(origin)).toBeGreaterThan(getsBefore);
    // The bad copy is still there for the user to inspect or delete.
    expect(existsSync(`${dest}.corrupt`)).toBe(true);
  }, 60_000);

  test("a truncated file is refused before hashing and kept", async () => {
    const { h, origin, bytes, env, dest } = setup();
    acceptLicense(h);
    writeFileSync(dest, bytes.slice(0, 1_100_000));
    const c = run(h, ["pull", "tiny-model"], env);
    expect(await c.exited).toBe(1);
    expect(c.output()).toContain(`size 1100000 bytes, expected ${bytes.length}`);
    expect(c.output()).not.toContain("checking");
    expect(statSync(`${dest}.corrupt`).size).toBe(1_100_000);
    expect(existsSync(dest)).toBe(false);
    expect(origin.requests).toEqual([]);
  }, 60_000);

  test("the record is ignored once the file's mtime or size changes", async () => {
    const { h, env, dest } = setup();
    expect(await run(h, ["pull", "tiny-model", "--yes"], env).exited).toBe(0);
    // Same bytes, new mtime: hashed again, still good.
    utimesSync(dest, new Date("2026-01-02T00:00:00Z"), new Date("2026-01-02T00:00:00Z"));
    const touched = run(h, ["pull", "tiny-model"], env);
    expect(await touched.exited).toBe(0);
    expect(touched.output()).toContain("checking");
    expect(touched.output()).toContain("sha256 verified");
    // One byte longer (inside the size tolerance): the old matching record must not vouch for it.
    appendFileSync(dest, new Uint8Array([0]));
    const grown = run(h, ["pull", "tiny-model"], env);
    expect(await grown.exited).toBe(1);
    expect(grown.output()).toContain("checking");
    expect(grown.output()).toContain("does not match the catalog build");
    expect(existsSync(`${dest}.corrupt`)).toBe(true);
  }, 60_000);

  test("serve's model step (pullModel as the local run calls it) verifies before loading and refuses a mismatching file", async () => {
    const { h, bytes, env, dest } = setup();
    acceptLicense(h);
    const prevState = process.env.MANTHAN_STATE_DIR;
    process.env.MANTHAN_STATE_DIR = h.stateDir;
    try {
      const childEnv = { NODE_ENV: "test", MANTHAN_STATE_DIR: h.stateDir, ...env };
      const lines: string[] = [];
      let downloads = 0;
      let asked = 0;
      const step = () =>
        pullModel({
          id: "tiny-model",
          yes: false,
          modelsDir: h.modelsDir,
          env: childEnv,
          // No terminal: the local run's prompt answers no.
          confirm: async () => {
            asked++;
            return false;
          },
          download: async () => {
            downloads++;
          },
          log: (l) => lines.push(l),
        });

      // A good file with no record: hashed now, then used.
      writeFileSync(dest, bytes);
      const ok = await step();
      expect(ok.downloaded).toBe(false);
      expect(lines.join("\n")).toContain("checking");
      expect(lines.join("\n")).toContain("sha256 verified");

      // Same size, different bytes, no record that vouches for it: refused, never loaded.
      const bad = bytes.slice();
      bad[0] = (bad[0]! + 1) & 0xff;
      writeFileSync(dest, bad);
      utimesSync(dest, new Date("2026-01-03T00:00:00Z"), new Date("2026-01-03T00:00:00Z"));
      lines.length = 0;
      const err = await step().then(
        () => null,
        (e: unknown) => e,
      );
      expect(err).toBeInstanceOf(LocalModelError);
      expect(String((err as Error).message)).toContain("failed verification");
      expect(asked).toBe(1);
      expect(downloads).toBe(0);
      expect(existsSync(dest)).toBe(false);
      expect(existsSync(`${dest}.corrupt`)).toBe(true);
    } finally {
      if (prevState === undefined) delete process.env.MANTHAN_STATE_DIR;
      else process.env.MANTHAN_STATE_DIR = prevState;
    }
  }, 60_000);

  test("rm deletes the file, its partial and its hash record; an unknown id is exit 2", async () => {
    const { h, env, dest } = setup();
    expect(await run(h, ["pull", "tiny-model", "--yes"], env).exited).toBe(0);
    writeFileSync(`${dest}.partial`, "leftover");
    const rm = run(h, ["rm", "tiny-model"], env);
    expect(await rm.exited).toBe(0);
    expect(rm.output()).toContain(`removed ${dest}`);
    expect(existsSync(dest)).toBe(false);
    expect(existsSync(`${dest}.partial`)).toBe(false);
    const verify = join(h.stateDir, "model-verify.json");
    if (existsSync(verify)) expect(Object.keys(JSON.parse(readFileSync(verify, "utf8")))).not.toContain(dest);
    const unknown = run(h, ["rm", "no-such-model"], env);
    expect(await unknown.exited).toBe(2);
    expectLoopbackOnly(events(h));
  }, 60_000);
});

/* ------------------------------------------------------------------ first-run refusals (UX review 7 Dec 2026) */

describe("first-run refusals: clear message, next step, nothing wasted", () => {
  const sha = (b: Uint8Array): string => createHash("sha256").update(b).digest("hex");

  /** An origin that sends the headers and part of the body, then drops the connection (a real interruption). */
  function startDroppingOrigin(bytes: Bytes, dropAfter: number): { url: string; ranges: string[]; close(): void } {
    const ranges: string[] = [];
    let dropped = false;
    const srv: Server = createServer((sock) => {
      let buf = "";
      sock.on("data", (d) => {
        buf += d.toString("latin1");
        if (!buf.includes("\r\n\r\n")) return;
        const head = buf.split("\r\n\r\n")[0]!;
        buf = "";
        const method = head.split(" ")[0]!;
        const m = /\r\nrange: *bytes=(\d+)-/i.exec(head);
        const from = m ? Number(m[1]) : 0;
        ranges.push(`${method} ${m ? `bytes=${from}-` : "-"}`);
        const body = Buffer.from(bytes.slice(from));
        const hdr =
          `HTTP/1.1 ${m ? "206 Partial Content" : "200 OK"}\r\naccept-ranges: bytes\r\ncontent-type: application/octet-stream\r\n` +
          `content-length: ${body.length}\r\n${m ? `content-range: bytes ${from}-${bytes.length - 1}/${bytes.length}\r\n` : ""}connection: close\r\n\r\n`;
        if (method === "HEAD") return void sock.end(hdr);
        if (!dropped) {
          dropped = true;
          sock.write(hdr);
          sock.write(body.subarray(0, dropAfter), () => sock.destroy());
          return;
        }
        sock.end(Buffer.concat([Buffer.from(hdr, "latin1"), body]));
      });
    });
    srv.listen(0, "127.0.0.1");
    const port = () => (srv.address() as { port: number }).port;
    closers.push(() => srv.close());
    return { get url() { return `http://127.0.0.1:${port()}`; }, ranges, close: () => srv.close() };
  }

  function tinySetup(origin: string): { h: IsolatedHome; env: Record<string, string>; dest: string; bytes: Bytes } {
    const h = isolatedHome();
    home = h;
    const bytes = modelBytes();
    const env = { MANTHAN_OFFLINE: "0", MANTHAN_TEST_CATALOG: writeCatalog(h, sha(bytes), bytes.length), MANTHAN_TEST_MODEL_ORIGIN: origin };
    return { h, env, dest: join(h.modelsDir, FILE), bytes };
  }

  test("an interrupted download names the model, keeps the partial, says how to resume; the next pull resumes", async () => {
    const origin = startDroppingOrigin(modelBytes(), 500_000);
    await new Promise((r) => setTimeout(r, 50));
    const { h, env, dest, bytes } = tinySetup(origin.url);
    const first = run(h, ["pull", "tiny-model", "--yes"], env);
    expect(await first.exited).toBe(1);
    const out = first.output();
    expect(out).toContain("[manthan] Could not download tiny-model (Q4_K_M):");
    expect(out).toContain("run `manthan pull tiny-model` again");
    expect(out).not.toContain("Something went wrong starting Manthan");
    expect(statSync(`${dest}.partial`).size).toBe(500_000);
    const second = run(h, ["pull", "tiny-model"], env);
    expect(await second.exited).toBe(0);
    expect(origin.ranges).toContain("GET bytes=500000-");
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
    expectLoopbackOnly(events(h));
  }, 60_000);

  test("an unreachable origin is a download error with the next step, not a start-up error", async () => {
    const dead = await freePort();
    const { h, env } = tinySetup(`http://127.0.0.1:${dead}`);
    const c = run(h, ["pull", "tiny-model", "--yes"], env);
    expect(await c.exited).toBe(1);
    expect(c.output()).toContain("[manthan] Could not download tiny-model (Q4_K_M):");
    expect(c.output()).not.toContain("Something went wrong starting Manthan");
  }, 60_000);

  test("downloadFailedMessage: reason without a doubled full stop, then the next step", () => {
    const m = downloadFailedMessage("qwen3.5-4b", "Q4_K_M", new Error("curl download failed (exit 18). Partial kept at /x.partial - re-run to resume."));
    expect(m).toBe(
      "Could not download qwen3.5-4b (Q4_K_M): curl download failed (exit 18). Partial kept at /x.partial - re-run to resume. " +
        "Check the network connection and free disk space, then run `manthan pull qwen3.5-4b` again (an interrupted download resumes where it stopped).",
    );
    // A build the user asked for stays in the command, quoted so it can be pasted.
    expect(downloadFailedMessage("gemma-4-12b", "QAT Q4_0", new Error("x"), true)).toContain("then run `manthan pull gemma-4-12b --quant 'QAT Q4_0'` again");
  });

  test("serve on a port that is taken stops at once with the port, `manthan ps` and --port; nothing is loaded", async () => {
    const h = isolatedHome();
    home = h;
    const port = await freePort();
    const blocker: Server = createServer(() => {});
    await new Promise<void>((r) => blocker.listen(port, "127.0.0.1", () => r()));
    closers.push(() => blocker.close());
    const engine = await freePort(); // nothing listens there: the run must stop before it is asked
    const t0 = Date.now();
    const c = run(h, ["serve", "test-model", "--port", String(port)], { MANTHAN_TEST_ENGINE_URL: `http://127.0.0.1:${engine}` });
    expect(await c.exited).toBe(2);
    expect(Date.now() - t0).toBeLessThan(20_000);
    const out = c.output();
    expect(out).toContain(`[manthan] Port ${port} on 127.0.0.1 is already in use.`);
    expect(out).toContain("manthan ps");
    expect(out).toContain("--port <n>");
    expect(out).not.toContain("Free memory");
    expect(events(h).filter((e) => e.kind === "fetch" && e.port === engine)).toEqual([]);
  }, 60_000);

  test("an unknown flag prints the error and one pointer to the help, not the whole help", async () => {
    const h = isolatedHome();
    home = h;
    const c = run(h, ["models", "--json"]);
    expect(await c.exited).toBe(2);
    const out = c.output();
    expect(out).toContain("[manthan] Unknown flag: --json");
    expect(out).toContain("Run `manthan help` for commands and flags.");
    expect(out).not.toContain("Flags (serve, run)");
  }, 30_000);

  // The memory policy is macOS only (serve skips it on other systems), so this runs on a Mac.
  test.if(process.platform === "darwin")("serve refuses a model too big for this Mac before any download (offline, real catalog)", async () => {
    const h = isolatedHome();
    home = h;
    // A fixed 32 GB reading (test seam): the memory policy refuses it as physical memory, exit 2.
    const c = run(h, ["serve", "qwen3-coder-next", "--offline", "--yes"], { MANTHAN_TEST_MEMORY: "32:20" });
    const code = await c.exited;
    const out = c.output();
    expect(code).toBe(2);
    expect(out).toContain("does not fit in the memory of this Mac, even with nothing else running.");
    expect(out).toContain("Nothing was downloaded or loaded.");
    expect(out).not.toContain("needs a download");
    expect(events(h).filter((e) => e.kind === "spawn" && /curl$/.test(e.argv[0] ?? ""))).toEqual([]);
  }, 60_000);

  test("`models --all` marks entries kept only for older setups, with the reason", () => {
    const h = isolatedHome();
    home = h;
    const base = JSON.parse(readFileSync(writeCatalog(h, "0".repeat(64), 10), "utf8"))[0];
    const text = formatLicenseTable(
      [
        { ...base, lifecycle: "available" },
        { ...base, id: "old-model", lifecycle: "hidden", lifecycleReason: "Replaced by tiny-model." },
      ],
      h.modelsDir,
    );
    expect(text).toMatch(/old-model\s+Apache-2\.0\s+-\s+Not offered for new setups: Replaced by tiny-model\./);
    expect(text).toMatch(/tiny-model\s+Apache-2\.0\s+-\s*\n/);
  });

  test("public build: hidden ids and undeclared licences are refused by pull and serve, and listed as Not offered", async () => {
    const h = isolatedHome();
    home = h;
    const base = JSON.parse(readFileSync(writeCatalog(h, "0".repeat(64), 10), "utf8"))[0];
    const hidden = { ...base, id: "old-model", lifecycle: "hidden", lifecycleReason: "Replaced by tiny-model." };
    const noLicence = { ...base, id: "nolic-model", license: "none declared", lifecycle: "available" };
    const offered = { ...base, lifecycle: "available" };
    expect(notOfferedReason(hidden, "public")).toBe("Replaced by tiny-model");
    expect(notOfferedReason(noLicence, "public")).toBe("its licence is not declared");
    expect(notOfferedReason(offered, "public")).toBeNull();
    expect(() => assertOfferedInBuild(hidden, "public")).toThrow(
      "old-model is not offered in this build: Replaced by tiny-model. `manthan models` lists the models you can download.",
    );
    const text = formatLicenseTable([offered, hidden, noLicence], h.modelsDir, "public");
    expect(text).toMatch(/old-model\s+Apache-2\.0\s+-\s+Not offered: Replaced by tiny-model\./);
    expect(text).toMatch(/nolic-model\s+none declared\s+-\s+Not offered: its licence is not declared\./);
    expect(text).toMatch(/tiny-model\s+Apache-2\.0\s+-\s*\n/);

    // pull (and serve, which loads only through pullModel and checks the same entry first) refuse
    // before any check, licence prompt or download; exit code 2.
    let asked = 0;
    let fetched = 0;
    for (const id of ["iquest-coder-v1-14b-thinking", "qwen1.5b", "devstral-small-2"]) {
      const err = await pullModel({
        id, yes: false, modelsDir: h.modelsDir, env: { MANTHAN_OFFLINE: "0" }, distribution: "public",
        confirm: async () => { asked++; return true; }, download: async () => { fetched++; }, log: () => {},
      }).catch((e: unknown) => e);
      expect(err).toBeInstanceOf(LocalModelError);
      expect((err as LocalModelError).exitCode).toBe(2);
      expect((err as LocalModelError).message).toContain(`${id} is not offered in this build:`);
    }
    const iq = await pullModel({
      id: "iquest-coder-v1-14b-thinking", modelsDir: h.modelsDir, env: { MANTHAN_OFFLINE: "0" }, distribution: "public",
      confirm: async () => true, download: async () => {}, log: () => {},
    }).catch((e: unknown) => (e as Error).message);
    expect(iq).toBe(
      "iquest-coder-v1-14b-thinking is not offered in this build: its licence is not declared. `manthan models` lists the models you can download.",
    );
    expect(asked).toBe(0);
    expect(fetched).toBe(0);
    // Every customer-visible entry with a declared licence is still offered by the public build.
    for (const e of MAC_CATALOG) {
      expect(notOfferedReason(e, "public") === null).toBe(e.lifecycle !== "hidden" && !licenseUndeclared(e));
    }
  });
});

/* ------------------------------------------------------------------ slow connections, Ctrl-C, public wording */

describe("pull: stall recovery, interrupt, plain words", () => {
  const sha = (b: Uint8Array): string => createHash("sha256").update(b).digest("hex");

  /**
   * A loopback origin that sends the body slowly (16 KB every 100 ms) on the connections `slow`
   * says, and at once on the others. Records each request's method, range and time.
   */
  function startThrottledOrigin(bytes: Bytes, slow: (getIndex: number) => boolean) {
    const reqs: Array<{ method: string; from: number | null; at: number }> = [];
    let gets = 0;
    const srv: Server = createServer((sock) => {
      let buf = "";
      sock.on("error", () => {});
      sock.on("data", (d) => {
        buf += d.toString("latin1");
        if (!buf.includes("\r\n\r\n")) return;
        const head = buf.split("\r\n\r\n")[0]!;
        buf = "";
        const method = head.split(" ")[0]!;
        const m = /\r\nrange: *bytes=(\d+)-/i.exec(head);
        const from = m ? Number(m[1]) : 0;
        reqs.push({ method, from: m ? from : null, at: Date.now() });
        const body = Buffer.from(bytes.slice(from));
        const hdr =
          `HTTP/1.1 ${m ? "206 Partial Content" : "200 OK"}\r\naccept-ranges: bytes\r\ncontent-type: application/octet-stream\r\n` +
          `content-length: ${body.length}\r\n${m ? `content-range: bytes ${from}-${bytes.length - 1}/${bytes.length}\r\n` : ""}connection: close\r\n\r\n`;
        if (method === "HEAD") return void sock.end(hdr);
        if (!slow(gets++)) return void sock.end(Buffer.concat([Buffer.from(hdr, "latin1"), body]));
        sock.write(hdr);
        let off = 0;
        const timer = setInterval(() => {
          if (sock.destroyed) return clearInterval(timer);
          const chunk = body.subarray(off, off + 16_384);
          off += chunk.length;
          if (off >= body.length) {
            clearInterval(timer);
            sock.end(chunk);
          } else sock.write(chunk);
        }, 100);
        sock.on("close", () => clearInterval(timer));
      });
    });
    srv.listen(0, "127.0.0.1");
    closers.push(() => srv.close());
    return {
      get url() {
        return `http://127.0.0.1:${(srv.address() as { port: number }).port}`;
      },
      gets: () => reqs.filter((r) => r.method === "GET"),
    };
  }

  function tinyHome(origin: string, extra: Record<string, string> = {}): { h: IsolatedHome; env: Record<string, string>; dest: string; bytes: Bytes } {
    const h = isolatedHome();
    home = h;
    const bytes = modelBytes();
    const env = { MANTHAN_OFFLINE: "0", MANTHAN_TEST_CATALOG: writeCatalog(h, sha(bytes), bytes.length), MANTHAN_TEST_MODEL_ORIGIN: origin, ...extra };
    writeFileSync(join(h.stateDir, "licenses-accepted.json"), JSON.stringify({ "tiny-model": { license: "Apache-2.0", acceptedAt: "2026-01-01T00:00:00.000Z" } }));
    return { h, env, dest: join(h.modelsDir, FILE), bytes };
  }

  test("a slow first connection is replaced by a fresh one that resumes; sha256 still verified", async () => {
    const origin = startThrottledOrigin(modelBytes(), (i) => i === 0);
    await new Promise((r) => setTimeout(r, 50));
    // Test policy: judged over 1.5 s, floor 1 MB/s, 3 reconnects, 100 ms pause.
    const { h, env, dest, bytes } = tinyHome(origin.url, { MANTHAN_TEST_DOWNLOAD_STALL: "1500:1000000:3:100" });
    const c = run(h, ["pull", "tiny-model"], env);
    expect(await c.exited).toBe(0);
    const out = c.output();
    const gets = origin.gets();
    expect(gets.length).toBe(2);
    expect(gets[0]!.from).toBeNull();
    expect(gets[1]!.from).toBeGreaterThan(0);
    expect(gets[1]!.at - gets[0]!.at).toBeGreaterThanOrEqual(1500);
    expect(out.match(/\[manthan\] The download slowed to \S+ \S+\. Reconnecting and resuming from .+ \(try 2 of 4\)\./g)?.length).toBe(1);
    expect(out).toContain("tiny-model (Q4_K_M) is ready");
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
    expectLoopbackOnly(events(h));
  }, 60_000);

  test("a host that is always slow: bounded reconnects, never in a tight loop, then the current connection finishes", async () => {
    const origin = startThrottledOrigin(modelBytes(), () => true);
    await new Promise((r) => setTimeout(r, 50));
    const { h, env, dest, bytes } = tinyHome(origin.url, { MANTHAN_TEST_DOWNLOAD_STALL: "1500:1000000:2:100" });
    const c = run(h, ["pull", "tiny-model"], env);
    expect(await c.exited).toBe(0);
    const out = c.output();
    const gets = origin.gets();
    expect(gets.length).toBe(3);
    for (let i = 1; i < gets.length; i++) {
      expect(gets[i]!.from).toBeGreaterThan(gets[i - 1]!.from ?? 0);
      expect(gets[i]!.at - gets[i - 1]!.at).toBeGreaterThanOrEqual(1500);
    }
    expect(out.match(/Reconnecting and resuming/g)?.length).toBe(2);
    expect(out).toContain("[manthan] Still slow after 2 reconnects; continuing on the current connection.");
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
  }, 60_000);

  async function waitForPartial(path: string, atLeast: number, c: CliChild): Promise<void> {
    const deadline = Date.now() + 20_000;
    while (Date.now() < deadline) {
      if (existsSync(path) && statSync(path).size >= atLeast) return;
      await new Promise((r) => setTimeout(r, 50));
    }
    throw new Error(`no partial download:\n${c.output()}`);
  }

  test("Ctrl-C (SIGINT) and SIGTERM: one line, the partial is kept, exit 130 / 143; the same pull resumes", async () => {
    let slow = true;
    const origin = startThrottledOrigin(modelBytes(), () => slow);
    await new Promise((r) => setTimeout(r, 50));
    const { h, env, dest, bytes } = tinyHome(origin.url);
    const partial = `${dest}.partial`;

    const first = run(h, ["pull", "tiny-model"], env);
    await waitForPartial(partial, 50_000, first);
    first.proc.kill("SIGINT");
    expect(await first.exited).toBe(130);
    const kept = statSync(partial).size;
    expect(kept).toBeGreaterThan(0);
    expect(first.output()).toContain("[manthan] Download stopped. The partial file (");
    expect(first.output()).toContain("is kept: run `manthan pull tiny-model` again to resume where it stopped.");
    expect(first.output()).not.toContain("Could not download");
    // The transfer stopped with the CLI: the partial does not grow afterwards.
    await new Promise((r) => setTimeout(r, 600));
    expect(statSync(partial).size).toBe(kept);

    const second = run(h, ["pull", "tiny-model"], env);
    await waitForPartial(partial, kept + 30_000, second);
    second.proc.kill("SIGTERM");
    expect(await second.exited).toBe(143);
    expect(second.output()).toContain("again to resume where it stopped.");
    const kept2 = statSync(partial).size;
    expect(kept2).toBeGreaterThan(kept);

    slow = false;
    const third = run(h, ["pull", "tiny-model"], env);
    expect(await third.exited).toBe(0);
    expect(origin.gets().map((g) => g.from)).toEqual([null, kept, kept2]);
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));
    expectLoopbackOnly(events(h));
  }, 60_000);

  test("public build: plain words, decimal sizes, no tool names or internal variables", async () => {
    const bytes = modelBytes();
    const origin = startOrigin(bytes);
    const { h, env, dest } = tinyHome(origin.url, { MANTHAN_VERBOSE: "0" });
    writeFileSync(`${dest}.partial`, bytes.slice(0, 400_000));
    const c = run(h, ["pull", "tiny-model"], env, PUBLIC_BUILD_FLAGS);
    expect(await c.exited).toBe(0);
    const out = c.output();
    expect(out).toContain(`[manthan] Downloading ${FILE} from 127.0.0.1`);
    expect(out).toContain(`[manthan] Saving to ${dest} (kept across restarts; MANTHAN_HOME chooses another folder)`);
    expect(out).toContain("[manthan] Resuming partial download from 400 KB of 1.2 MB");
    expect(out).toContain("[manthan] Download complete: 1.2 MB");
    for (const word of ["curl", "single stream", "aria2", "Xet", "MODELS_DIR", "disk cache", "GiB", "\u2192", "#"]) {
      expect(`${word}: ${out.includes(word)}`).toBe(`${word}: false`);
    }
    expect(sha(new Uint8Array(readFileSync(dest)))).toBe(sha(bytes));

    // The account build keeps its wording.
    const h2 = tinyHome(origin.url, { MANTHAN_VERBOSE: "0" });
    const com = run(h2.h, ["pull", "tiny-model"], h2.env);
    expect(await com.exited).toBe(0);
    expect(com.output()).toContain(`downloading model \u2192 ${h2.dest}`);
    expect(com.output()).toContain("set MODELS_DIR to change");
  }, 60_000);

  test.if(process.platform === "darwin")("public build: doctor lists exactly the models `models` lists", async () => {
    const h = isolatedHome();
    home = h;
    const doc = run(h, ["doctor"], {}, PUBLIC_BUILD_FLAGS);
    expect(await doc.exited).toBe(0);
    const json = doc.output().slice(doc.output().indexOf("{\n"));
    const rows = (JSON.parse(json) as { models: Array<{ id: string; fit: string }> }).models;
    const models = run(h, ["models"], {}, PUBLIC_BUILD_FLAGS);
    expect(await models.exited).toBe(0);
    const text = models.output();
    const esc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const shown = MAC_CATALOG.filter((e) => new RegExp(`^\\s+(?:\\d+|-)\\s+${esc(e.displayName)}\\s{2,}(Recommended|Minimum|Not suitable)\\b`, "m").test(text)).map((e) => e.id);
    expect(rows.map((r) => r.id).sort()).toEqual(shown.sort());
    expect(rows.length).toBeGreaterThan(5);
    for (const r of rows) expect(["recommended", "minimum", "not_suitable"]).toContain(r.fit);
    for (const id of ["qwen1.5b", "iquest-coder-v1-14b-thinking", "laguna-xs-2.1-q8"]) expect(rows.map((r) => r.id)).not.toContain(id);
  }, 60_000);
});
