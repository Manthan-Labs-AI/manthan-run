/**
 * Manual check: the real OpenCode and Claude Code clients against the local server, with the mock
 * engine playing the model. Not a bun test (it needs the client binaries); run it by hand:
 *
 *   bun apps/agent/src/testing/real-client-lifecycle.ts [outdir]
 *
 * Env: OPENCODE_BIN, CLAUDE_BIN (default: found on PATH), OPENCODE_XDG_SEED (an OpenCode XDG tree
 * to copy, e.g. one that already holds the provider package), CLIENTS=opencode,claude.
 *
 * No model, no engine binary, no GPU. Every client runs with a temporary HOME, XDG folders and
 * CLAUDE_CONFIG_DIR, and on macOS inside sandbox-exec with every non-loopback connection denied.
 *
 * Per client:
 *   a. exit:     the task completes and the client exits 0 by itself (a client that had to be
 *                killed is a FAIL, whatever it wrote)
 *   b. cancel:   SIGINT mid-stream (then SIGTERM after 3 s): the engine sees the connection close,
 *                the server logs "Generation stopped.", no slot stays busy, the next request is served
 *   d. shutdown: SIGTERM to the server during the client's stream (engine owned by the agent,
 *                MANTHAN_TEST_ENGINE_BIN): the client ends within the bound, the server exits 143,
 *                the engine process is gone and both ports are free
 * Results go to <outdir>/results.txt; the exit code is 0 only when every check passed.
 */
import { chmodSync, cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { INFERENCE_CONTINUATION_QUERY } from "../../../../shared/ensure-inference-user-query";
import { startMockLlama, type MockReply } from "./mock-llama";
import { freePort, isolatedHome, pidAlive, portListening, spawnCli, waitForLocalServer, type CliChild } from "./local-cli";

const MODEL = "qwen3.5-4b";
const OUT = process.argv[2] || join(tmpdir(), `manthan-real-clients-${Date.now()}`);
mkdirSync(OUT, { recursive: true });
const RESULTS = join(OUT, "results.txt");
writeFileSync(RESULTS, "");
let failed = 0;
const record = (ok: boolean | "skip", what: string): void => {
  const line = `${ok === "skip" ? "SKIP" : ok ? "PASS" : "FAIL"}  ${what}`;
  if (ok === false) failed += 1;
  console.log(line);
  writeFileSync(RESULTS, `${readFileSync(RESULTS, "utf8")}${line}\n`);
};

const TASK = "In the current working directory, create calc.py with a function add(a, b) that returns a + b, and a main block that prints add(2, 3). Run it with python3.";
const CALC = 'def add(a, b):\n    return a + b\n\nif __name__ == "__main__":\n    print(add(2, 3))\n';

type Msg = { role: string; content?: unknown; tool_calls?: Array<{ function: { name: string } }> };
const textOf = (c: unknown): string =>
  typeof c === "string" ? c : Array.isArray(c) ? c.map((p) => (p as { text?: string })?.text ?? "").join("") : "";

/** The project folder of the client run in progress (runs are sequential); Claude's Write takes an absolute path. */
let currentProject = "";

/** The model: write the file, run it, then a final answer. Either client's tool names. */
function respond(body: Record<string, unknown>): MockReply | null {
  const msgs = (body.messages as Msg[]) || [];
  const tools = ((body.tools as Array<{ function: { name: string } }>) || []).map((t) => t.function.name);
  const lastUser = [...msgs].reverse().find((m) => m.role === "user");
  if (/\[\[mock:/.test(textOf(lastUser?.content))) return null; // marker scenarios (slow) win
  if (!tools.length) return { content: "Calc helper" };
  let last = msgs.at(-1);
  if (last?.role === "user" && textOf(last.content) === INFERENCE_CONTINUATION_QUERY) last = msgs.at(-2);
  const claude = tools.includes("Write");
  const write = claude ? "Write" : "write";
  const shell = claude ? "Bash" : tools.includes("shell") ? "shell" : "bash";
  if (last?.role !== "tool") {
    if (!currentProject) return { content: "No project folder." };
    const args = claude ? { file_path: join(currentProject, "calc.py"), content: CALC } : { path: "calc.py", content: CALC };
    return { content: "Creating calc.py.", toolCalls: [{ name: write, arguments: JSON.stringify(args) }] };
  }
  const prev = [...msgs].reverse().find((m) => m.role === "assistant" && m.tool_calls?.length);
  if (prev?.tool_calls?.[0]?.function.name === write) {
    return { toolCalls: [{ name: shell, arguments: JSON.stringify({ command: "python3 calc.py" }) }] };
  }
  return { content: "Done. calc.py prints 5." };
}

const SANDBOX = process.platform === "darwin" && existsSync("/usr/bin/sandbox-exec");
function sandboxProfile(dir: string): string {
  const p = join(dir, "offline.sb");
  writeFileSync(
    p,
    '(version 1)\n(allow default)\n(deny network-outbound)\n(allow network-outbound (remote ip "localhost:*"))\n(allow network-outbound (remote unix-socket))\n',
  );
  return p;
}

type ClientRun = { proc: ReturnType<typeof Bun.spawn>; exited: Promise<number> };

function startClient(kind: "opencode" | "claude", bin: string, baseUrl: string, dir: string, prompt: string, tag: string): ClientRun {
  const proj = join(dir, `project-${tag}`);
  const home = join(dir, `home-${tag}`);
  mkdirSync(proj, { recursive: true });
  mkdirSync(home, { recursive: true });
  currentProject = proj;
  const env: Record<string, string> = { PATH: "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin", HOME: home, TMPDIR: tmpdir() };
  let argv: string[];
  if (kind === "opencode") {
    const x = join(dir, `xdg-${tag}`);
    if (process.env.OPENCODE_XDG_SEED && existsSync(process.env.OPENCODE_XDG_SEED)) cpSync(process.env.OPENCODE_XDG_SEED, x, { recursive: true });
    for (const d of ["config", "data", "state", "cache"]) mkdirSync(join(x, d), { recursive: true });
    Object.assign(env, { XDG_CONFIG_HOME: join(x, "config"), XDG_DATA_HOME: join(x, "data"), XDG_STATE_HOME: join(x, "state"), XDG_CACHE_HOME: join(x, "cache") });
    writeFileSync(
      join(proj, "opencode.json"),
      JSON.stringify({
        provider: {
          "manthan-local": {
            npm: "@ai-sdk/openai-compatible",
            options: { baseURL: `${baseUrl}/v1`, apiKey: "local", includeUsage: true },
            models: { [MODEL]: { name: MODEL } },
          },
        },
        model: `manthan-local/${MODEL}`,
      }),
    );
    argv = [bin, "run", "--auto", "--model", `manthan-local/${MODEL}`, "--format", "json", prompt];
  } else {
    Object.assign(env, {
      CLAUDE_CONFIG_DIR: join(dir, `claude-config-${tag}`),
      ANTHROPIC_BASE_URL: baseUrl,
      ANTHROPIC_AUTH_TOKEN: "local",
      ANTHROPIC_API_KEY: "",
      ANTHROPIC_MODEL: MODEL,
      ANTHROPIC_DEFAULT_OPUS_MODEL: MODEL,
      ANTHROPIC_DEFAULT_SONNET_MODEL: MODEL,
      ANTHROPIC_DEFAULT_HAIKU_MODEL: MODEL,
      ANTHROPIC_SMALL_FAST_MODEL: MODEL,
      CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    });
    argv = [bin, "-p", prompt, "--dangerously-skip-permissions", "--max-turns", "8", "--output-format", "stream-json", "--verbose"];
  }
  if (SANDBOX) argv = ["/usr/bin/sandbox-exec", "-f", sandboxProfile(dir), ...argv];
  const proc = Bun.spawn(argv, {
    cwd: proj,
    env,
    stdin: "ignore",
    stdout: Bun.file(join(dir, `${tag}.out`)),
    stderr: Bun.file(join(dir, `${tag}.err`)),
  });
  return { proc, exited: proc.exited };
}

async function within<T>(p: Promise<T>, ms: number): Promise<T | "timeout"> {
  return Promise.race([p, Bun.sleep(ms).then(() => "timeout" as const)]);
}

async function waitFor(cond: () => boolean | Promise<boolean>, ms: number): Promise<boolean> {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline) {
    if (await cond()) return true;
    await Bun.sleep(100);
  }
  return cond();
}

function killHard(run: ClientRun): void {
  try {
    run.proc.kill("SIGKILL");
  } catch {
    // gone
  }
}

async function checkClient(kind: "opencode" | "claude", bin: string): Promise<void> {
  const dir = join(OUT, kind);
  mkdirSync(dir, { recursive: true });

  // a + b: one server, the engine played in process.
  {
    const home = isolatedHome(`real-${kind}-`);
    const mock = await startMockLlama({ modelId: MODEL, slotSavePath: home.slotCacheDir, responder: respond, slowIntervalMs: 50, slowTokens: 2000 });
    const port = await freePort();
    const base = `http://127.0.0.1:${port}`;
    const server = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "65536"], home, { MANTHAN_TEST_ENGINE_URL: mock.url });
    try {
      await waitForLocalServer(server, port);

      const t0 = Date.now();
      const run = startClient(kind, bin, base, dir, TASK, "exit");
      const code = await within(run.exited, 120_000);
      if (code === "timeout") killHard(run);
      const calc = join(dir, "project-exit", "calc.py");
      record(code === 0, `${kind} a. exits by itself after the task (exit ${code === "timeout" ? "none, killed after 120 s" : code}, ${Date.now() - t0} ms)`);
      record(existsSync(calc) && readFileSync(calc, "utf8") === CALC, `${kind} a. calc.py written by the tool call`);

      const closedBefore = mock.closed.length;
      const outBefore = server.output().length;
      const run2 = startClient(kind, bin, base, dir, "Write a long essay about parsing. [[mock:slow]]", "cancel");
      const streaming = await waitFor(() => mock.requests.some((r) => r.scenario === "slow") && mock.slots.some((s) => s.is_processing), 60_000);
      record(streaming, `${kind} b. client is mid-stream`);
      run2.proc.kill("SIGINT");
      let c2 = await within(run2.exited, 3_000);
      let signals = "SIGINT";
      if (c2 === "timeout") {
        run2.proc.kill("SIGTERM");
        signals += "+SIGTERM";
        c2 = await within(run2.exited, 5_000);
      }
      if (c2 === "timeout") {
        killHard(run2);
        signals += "+SIGKILL";
      }
      record(c2 !== "timeout", `${kind} b. client stopped by ${signals} (exit ${c2})`);
      record(await waitFor(() => mock.closed.length > closedBefore, 15_000), `${kind} b. engine saw the connection close`);
      record(await waitFor(() => server.output().slice(outBefore).includes("Generation stopped."), 15_000), `${kind} b. server logged "Generation stopped."`);
      const idle = await waitFor(async () => {
        const h = (await (await fetch(`${base}/health`)).json()) as { slots: { active: number; queued: number } };
        return h.slots.active === 0 && h.slots.queued === 0;
      }, 20_000);
      record(idle, `${kind} b. no slot left busy`);
      const next = await fetch(`${base}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: MODEL, messages: [{ role: "user", content: "after the cancel" }] }),
      });
      record(next.status === 200, `${kind} b. next request served (${next.status})`);
    } finally {
      const sc = await server.stop(8000);
      record(sc === 143 || sc === 0, `${kind} server (a, b) stopped cleanly (exit ${sc})`);
      writeFileSync(join(dir, "server-ab.log"), server.output());
      await mock.stop();
      home.cleanup();
    }
  }

  // d: the agent owns a mock engine process; SIGTERM to the server mid-stream.
  {
    const home = isolatedHome(`real-${kind}-term-`);
    const port = await freePort();
    const enginePort = await freePort();
    const pidFile = join(home.home, "engine.pid");
    const launcher = join(home.home, "mock-engine");
    writeFileSync(launcher, `#!/bin/sh\nexec "${process.execPath}" "${join(import.meta.dir, "mock-engine-bin.ts")}" "$@"\n`);
    chmodSync(launcher, 0o755);
    const server: CliChild = spawnCli(["serve", MODEL, "--port", String(port), "--ctx", "65536"], home, {
      MANTHAN_TEST_ENGINE_URL: `http://127.0.0.1:${enginePort}`,
      MANTHAN_TEST_ENGINE_BIN: launcher,
      MOCK_ENGINE_PID_FILE: pidFile,
    });
    let enginePid = 0;
    let run: ClientRun | null = null;
    try {
      await waitForLocalServer(server, port);
      enginePid = Number(readFileSync(pidFile, "utf8").trim());
      run = startClient(kind, bin, `http://127.0.0.1:${port}`, dir, "Write a long essay about parsing. [[mock:slow]]", "shutdown");
      const busy = await waitFor(async () => {
        const h = (await (await fetch(`http://127.0.0.1:${port}/health`)).json()) as { slots: { active: number } };
        return h.slots.active > 0;
      }, 60_000);
      record(busy, `${kind} d. client is mid-stream`);
      await Bun.sleep(500);
      const t0 = Date.now();
      server.proc.kill("SIGTERM");
      const sc = await within(server.exited, 10_000);
      record(sc === 143, `${kind} d. server exited on SIGTERM (exit ${sc}, ${Date.now() - t0} ms)`);
      record(await waitFor(() => !pidAlive(enginePid), 8_000), `${kind} d. engine process gone`);
      record(!(await portListening(port)) && !(await portListening(enginePort)), `${kind} d. both ports free`);
      // Both clients retry a lost server with backoff (OpenCode about 80 s, Claude Code 9 retries,
      // about 2.5 min); the bound covers that, and a client that had to be killed is a FAIL.
      const cc = await within(run.exited, 240_000);
      if (cc === "timeout") killHard(run);
      record(cc !== "timeout" && cc !== 0, `${kind} d. client ended with an error by itself (exit ${cc === "timeout" ? "none, killed after 240 s" : cc}, ${Date.now() - t0} ms)`);
    } finally {
      if (run) killHard(run);
      server.kill();
      await server.exited;
      writeFileSync(join(dir, "server-d.log"), server.output());
      if (enginePid > 1 && pidAlive(enginePid)) process.kill(enginePid, "SIGKILL");
      home.cleanup();
    }
  }
}

const clients = (process.env.CLIENTS || "opencode,claude").split(",").map((c) => c.trim()) as Array<"opencode" | "claude">;
for (const kind of clients) {
  const bin = (kind === "opencode" ? process.env.OPENCODE_BIN : process.env.CLAUDE_BIN) || Bun.which(kind) || "";
  if (!bin) {
    record("skip", `${kind}: binary not found`);
    continue;
  }
  await checkClient(kind, bin);
}
console.log(`results: ${RESULTS}`);
process.exit(failed ? 1 : 0);
