/**
 * Unified runtime journeys without a model (U2-U4): connect (env key, install code, stdin key),
 * refused key, unreachable API, disconnect, saved mode, status, and the platform installer's
 * `configure --api-key-stdin`. Public build (the unified artifact), isolated HOME, a loopback mock of
 * the Manthan Cloud API, no Keychain (NODE_ENV=test), no network.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync, statSync, truncateSync, writeFileSync, mkdirSync } from "node:fs";
import { createServer } from "node:net";
import { dirname, join } from "node:path";
import { CLI_PATH, PUBLIC_BUILD_FLAGS, cliEnv, isolatedHome, type IsolatedHome } from "./testing/local-cli";

const GOOD_KEY = "mk_test_key_for_unified_flow";
let server: ReturnType<typeof Bun.serve>;
let origin = "";
/** code -> the idempotency key that consumed it (the server's replay record). */
const redeemed = new Map<string, string>();
let releasesFailOnce = false;

beforeAll(() => {
  server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/v1/enterprise/manthan-node/releases") {
        if (releasesFailOnce) {
          releasesFailOnce = false;
          return new Response("{}", { status: 503 });
        }
        const auth = req.headers.get("authorization");
        const ok = auth === `Bearer ${GOOD_KEY}` && req.headers.get("x-enterprise-id") === "ent-1";
        return new Response(JSON.stringify(ok ? { artifacts: [] } : { error: "unauthorized" }), { status: ok ? 200 : 401 });
      }
      if (url.pathname === "/v1/enterprise/manthan-node/install-codes/redeem" && req.method === "POST") {
        const b = (await req.json()) as { code: string };
        const idem = req.headers.get("idempotency-key") || "";
        if (!["GOOD-CODE-1234", "FLAKY-CODE-5678"].includes(b.code)) return new Response("{}", { status: 404 });
        const prior = redeemed.get(b.code);
        if (prior !== undefined && prior !== idem) return new Response("{}", { status: 410 });
        redeemed.set(b.code, idem);
        if (b.code === "FLAKY-CODE-5678" && prior === undefined) releasesFailOnce = true;
        return Response.json({ apiKey: GOOD_KEY, enterpriseId: "ent-1" });
      }
      return new Response("not found", { status: 404 });
    },
  });
  origin = `http://127.0.0.1:${server.port}`;
});
afterAll(() => server.stop(true));

/** `stdin`: text (a Blob: a pipe on macOS, a memory file on Linux) or a file on disk (`< file`). */
async function cli(h: IsolatedHome, args: string[], extra: Record<string, string> = {}, stdin?: string | { file: string }): Promise<{ code: number; out: string }> {
  const proc = Bun.spawn([process.execPath, ...PUBLIC_BUILD_FLAGS, CLI_PATH, ...args], {
    cwd: h.cwd,
    env: cliEnv(h, { MANTHAN_TEST_API_ORIGIN: origin, MANTHAN_API_HOST: "api.example.test", MANTHAN_OFFLINE: "0", ...extra }),
    stdin: stdin === undefined ? "ignore" : typeof stdin === "string" ? new Blob([stdin]) : Bun.file(stdin.file),
    stdout: "pipe",
    stderr: "pipe",
  });
  const [out, err, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited]);
  return { code, out: `${out}${err}` };
}
const cfg = (h: IsolatedHome) => JSON.parse(readFileSync(h.configPath, "utf8")) as Record<string, unknown>;

describe("connect, disconnect, mode, status", () => {
  test("connect with MANTHAN_API_KEY (unattended): verified, saved 0600, mode connected, key never printed", async () => {
    const h = isolatedHome();
    try {
      const r = await cli(h, ["connect"], { MANTHAN_API_KEY: GOOD_KEY, MANTHAN_ENTERPRISE_ID: "ent-1" });
      expect(r.code).toBe(0);
      expect(r.out).toContain("Connected to Manthan Cloud (workspace ent-1)");
      // Onboarding: the next step is printed (serve to the workspace, or a coding tool).
      expect(r.out).toContain("Next: `manthan run`");
      expect(r.out).toContain("manthan launch claude");
      expect(r.out).not.toContain(GOOD_KEY);
      expect(r.out).not.toContain(GOOD_KEY.slice(0, 4) + "…");
      expect(cfg(h)).toMatchObject({ enterpriseId: "ent-1", mode: "connected", apiKeyStorage: "file" });
      expect(statSync(h.configPath).mode & 0o777).toBe(0o600);
      const st = await cli(h, ["status"]);
      expect(st.out).toContain("connected to Manthan Cloud");
      expect(st.out).toContain("ent-1");
      expect(st.out).not.toContain(GOOD_KEY);
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("a refused key is exit 77 and nothing is saved; an unreachable API is exit 69 and nothing is saved", async () => {
    const h = isolatedHome();
    try {
      const bad = await cli(h, ["connect"], { MANTHAN_API_KEY: "mk_wrong", MANTHAN_ENTERPRISE_ID: "ent-1" });
      expect(bad.code).toBe(77);
      expect(bad.out).toContain("did not accept this key");
      expect(existsSync(h.configPath)).toBe(false);
      const down = await cli(h, ["connect"], { MANTHAN_API_KEY: GOOD_KEY, MANTHAN_ENTERPRISE_ID: "ent-1", MANTHAN_TEST_API_ORIGIN: "http://127.0.0.1:9" });
      expect(down.code).toBe(69);
      expect(existsSync(h.configPath)).toBe(false);
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("install code: works once, sets the workspace from the code, a second use is refused", async () => {
    const h = isolatedHome();
    try {
      const r = await cli(h, ["connect", "--code", "GOOD-CODE-1234"]);
      expect(r.code).toBe(0);
      expect(cfg(h)).toMatchObject({ enterpriseId: "ent-1", mode: "connected", apiKey: GOOD_KEY }); // file storage under test
      expect(existsSync(join(dirname(h.configPath), "install-code-pending.json"))).toBe(false);
      expect(r.out).not.toContain(GOOD_KEY);
      const h2 = isolatedHome();
      try {
        const again = await cli(h2, ["connect", "--code", "GOOD-CODE-1234"]);
        expect(again.code).toBe(77);
        expect(again.out).toContain("already used or expired");
        expect(existsSync(h2.configPath)).toBe(false);
      } finally {
        h2.cleanup();
      }
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("a failure after redemption but before saving keeps the retry record; the same command recovers the same key", async () => {
    const h = isolatedHome();
    try {
      const first = await cli(h, ["connect", "--code", "FLAKY-CODE-5678"]);
      expect(first.code).toBe(69); // redeemed, then the connection check failed: nothing saved
      expect(existsSync(h.configPath)).toBe(false);
      expect(existsSync(join(dirname(h.configPath), "install-code-pending.json"))).toBe(true);
      const again = await cli(h, ["connect", "--code", "FLAKY-CODE-5678"]);
      expect(again.code).toBe(0); // same idempotency key and device: the server replays the answer
      expect(cfg(h)).toMatchObject({ enterpriseId: "ent-1", apiKey: GOOD_KEY });
      expect(existsSync(join(dirname(h.configPath), "install-code-pending.json"))).toBe(false);
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("--key-stdin: the key arrives on stdin, never as an argument", async () => {
    const h = isolatedHome();
    try {
      const r = await cli(h, ["connect", "--key-stdin", "--enterprise-id", "ent-1"], {}, `${GOOD_KEY}\n`);
      expect(r.code).toBe(0);
      expect(cfg(h).apiKey).toBe(GOOD_KEY); // file storage under test (no Keychain)
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("--key-stdin with stdin redirected from a file (`< keyfile`): the key is read", async () => {
    const h = isolatedHome();
    try {
      const keyFile = join(h.home, "key.txt");
      writeFileSync(keyFile, `${GOOD_KEY}\n`, { mode: 0o600 });
      const r = await cli(h, ["connect", "--key-stdin", "--enterprise-id", "ent-1"], {}, { file: keyFile });
      expect(r.code).toBe(0);
      expect(cfg(h).apiKey).toBe(GOOD_KEY);
      expect(r.out).not.toContain(GOOD_KEY);
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("disconnect removes the key, keeps models and settings, and switches to local; mode connected needs a connection", async () => {
    const h = isolatedHome();
    try {
      mkdirSync(h.modelsDir, { recursive: true });
      writeFileSync(join(h.modelsDir, "kept.gguf"), "x");
      await cli(h, ["connect"], { MANTHAN_API_KEY: GOOD_KEY, MANTHAN_ENTERPRISE_ID: "ent-1" });
      const d = await cli(h, ["disconnect"]);
      expect(d.code).toBe(0);
      expect(d.out).toContain("Models and settings are kept");
      // Disconnect is local only: the user is told the key stays valid until revoked in the console.
      expect(d.out).toContain("still works until you revoke it under API keys");
      expect(cfg(h).apiKey).toBeUndefined();
      expect(cfg(h).mode).toBe("local");
      expect(existsSync(join(h.modelsDir, "kept.gguf"))).toBe(true);
      const m = await cli(h, ["mode", "connected"]);
      expect(m.code).toBe(2);
      expect(m.out).toContain("Run `manthan connect` first");
      const again = await cli(h, ["disconnect"]);
      expect(again.out).toContain("not connected");
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("mode local keeps the connection; run --connected without one is refused; setup without a terminal says what to do", async () => {
    const h = isolatedHome();
    try {
      const l = await cli(h, ["mode", "local"]);
      expect(l.code).toBe(0);
      expect(cfg(h)).toEqual({ mode: "local" });
      const rc = await cli(h, ["run", "--connected"]);
      expect(rc.code).toBe(2);
      expect(rc.out).toContain("No Manthan Cloud connection is saved");
      const s = await cli(h, ["setup"]);
      expect(s.code).toBe(2);
      expect(s.out).toContain("manthan mode local");
    } finally {
      h.cleanup();
    }
  }, 60_000);
});

describe("models and doctor follow the saved mode", () => {
  /** Outbound traffic is blocked: a proxy on loopback records each address asked for and refuses it. */
  async function blocked(run: (env: Record<string, string>, asked: string[]) => Promise<void>): Promise<void> {
    const asked: string[] = [];
    const proxy = createServer((sock) => {
      sock.on("error", () => {});
      sock.once("data", (d) => {
        asked.push(d.toString().split(" ")[1] ?? "");
        sock.end("HTTP/1.1 403 Forbidden\r\n\r\n");
      });
    });
    await new Promise<void>((done) => proxy.listen(0, "127.0.0.1", () => done()));
    const url = `http://127.0.0.1:${(proxy.address() as { port: number }).port}`;
    try {
      await run({ HTTPS_PROXY: url, HTTP_PROXY: url, NO_PROXY: "", MANTHAN_TEST_API_ORIGIN: "" }, asked);
    } finally {
      proxy.close();
    }
  }

  for (const command of ["models", "doctor"]) {
    test.if(process.platform === "darwin")(`${command}: local after \`mode local\` and with --local, the workspace in connected mode; settings unchanged`, async () => {
      const h = isolatedHome();
      try {
        await blocked(async (env, asked) => {
          const save = (mode?: string) => writeFileSync(h.configPath, `${JSON.stringify({ enterpriseId: "ent-1", apiHost: "api.example.test", apiKey: GOOD_KEY, ...(mode ? { mode } : {}) }, null, 2)}\n`, { mode: 0o600 });
          for (const [mode, args, contacts] of [
            ["local", [command], false],
            ["local", [command, "--local"], false],
            ["connected", [command, "--local"], false],
            ["connected", [command], true],
            [undefined, [command], true],
          ] as const) {
            save(mode);
            const before = readFileSync(h.configPath, "utf8");
            asked.length = 0;
            const r = await cli(h, [...args], env);
            expect(r.code).toBe(0);
            expect([mode, args.join(" "), [...new Set(asked)]]).toEqual([mode, args.join(" "), contacts ? ["api.example.test:443"] : []]);
            expect(readFileSync(h.configPath, "utf8")).toBe(before);
            expect(r.out).not.toContain(GOOD_KEY);
          }
        });
      } finally {
        h.cleanup();
      }
    }, 120_000);
  }
});

describe("bare manthan", () => {
  test("without a terminal (scripts, CI) a bare `manthan` prints help and writes nothing", async () => {
    const h = isolatedHome();
    try {
      const r = await cli(h, []);
      expect(r.code).toBe(0);
      expect(r.out).toContain("manthan setup");
      expect(r.out).toContain("manthan connect");
      expect(existsSync(h.configPath)).toBe(false);
    } finally {
      h.cleanup();
    }
  }, 60_000);
});

describe("platform installation stays compatible", () => {
  test("configure --api-key-stdin (non-interactive) saves the connection with MANTHAN_API_HOST and prints no key characters", async () => {
    const h = isolatedHome();
    try {
      const r = await cli(h, ["configure", "--api-key-stdin", "--enterprise-id", "ent-1"], { MANTHAN_API_HOST: "platform.example.test" }, `${GOOD_KEY}\n`);
      expect(r.code).toBe(0);
      expect(cfg(h)).toMatchObject({ enterpriseId: "ent-1", apiHost: "platform.example.test", apiKey: GOOD_KEY });
      expect(r.out).not.toContain(GOOD_KEY.slice(0, 4));
    } finally {
      h.cleanup();
    }
  }, 60_000);

  test("an existing configuration file from an older install (plaintext key, no mode) still reads as connected", async () => {
    const h = isolatedHome();
    try {
      mkdirSync(join(h.configPath, ".."), { recursive: true });
      writeFileSync(h.configPath, JSON.stringify({ enterpriseId: "ent-1", apiHost: "api.example.test", apiKey: GOOD_KEY, lastModel: "qwen3.5-9b" }), { mode: 0o600 });
      const st = await cli(h, ["status"]);
      expect(st.out).toContain("connected to Manthan Cloud");
      expect(st.out).toContain("configuration file (0600)");
      expect(cfg(h).lastModel).toBe("qwen3.5-9b");
    } finally {
      h.cleanup();
    }
  }, 60_000);
});

describe("existing customer migration (unified 0.1.0)", () => {
  test("old settings (retired host, plaintext key, extra fields) and downloaded models carry over; mode switch and reconnect work; nothing is downloaded", async () => {
    const { MAC_CATALOG } = await import("../../../shared/mac-catalog");
    const entry = MAC_CATALOG.find((e) => e.id === "qwen3.5-2b")!;
    const build = entry.builds[0]!;
    const h = isolatedHome();
    try {
      mkdirSync(join(h.configPath, ".."), { recursive: true });
      const old = { enterpriseId: "ent-1", apiHost: ["api", "manthan", "cloud"].join("."), apiKey: GOOD_KEY, lastModel: entry.id, customerSetting: { keep: true } };
      writeFileSync(h.configPath, JSON.stringify(old), { mode: 0o600 });
      // A downloaded model (sparse: the right size without using disk).
      const modelFile = join(h.modelsDir, build.file);
      writeFileSync(modelFile, "");
      truncateSync(modelFile, build.sizeBytes);
      const before = statSync(modelFile);
      const st = await cli(h, ["status", "--check"]);
      expect(st.code).toBe(0);
      expect(st.out).toContain("connected to Manthan Cloud");
      expect(st.out).not.toContain(GOOD_KEY);
      // Settings the unified binary does not know are kept, and the key is unchanged.
      expect(cfg(h)).toMatchObject({ enterpriseId: "ent-1", apiKey: GOOD_KEY, lastModel: entry.id, customerSetting: { keep: true } });
      // Switching modes and back keeps the connection and the model file.
      expect((await cli(h, ["mode", "local"])).code).toBe(0);
      expect((await cli(h, ["mode", "connected"])).code).toBe(0);
      expect(cfg(h)).toMatchObject({ apiKey: GOOD_KEY, mode: "connected" });
      // Disconnect, then reconnect with the same key on stdin (the rollback path within the unified binary).
      expect((await cli(h, ["disconnect"])).code).toBe(0);
      expect(cfg(h).apiKey).toBeUndefined();
      expect((await cli(h, ["connect", "--key-stdin"], { MANTHAN_ENTERPRISE_ID: "ent-1" }, `${GOOD_KEY}\n`)).code).toBe(0);
      expect(cfg(h)).toMatchObject({ apiKey: GOOD_KEY, mode: "connected", customerSetting: { keep: true } });
      const after = statSync(modelFile);
      expect(after.size).toBe(before.size);
      expect(after.mtimeMs).toBe(before.mtimeMs);
    } finally {
      h.cleanup();
    }
  }, 120_000);
});
