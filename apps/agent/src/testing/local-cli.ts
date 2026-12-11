/**
 * Test helpers for running the CLI as a child process against the mock engine.
 *
 * The agent entry point runs at import and keeps its state at module level, so a test cannot
 * import it twice: each case starts the real CLI in a child, with its own HOME, on loopback.
 * Nothing here starts a model or reaches past 127.0.0.1.
 */
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

export const REPO_ROOT = resolve(import.meta.dir, "../../../..");
export const CLI_PATH = join(REPO_ROOT, "scripts/manthan-node.ts");

/** A port that was free a moment ago, on loopback. */
export function freePort(): Promise<number> {
  return new Promise((done, fail) => {
    const srv = createServer();
    srv.once("error", fail);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => done(port));
    });
  });
}

export type IsolatedHome = {
  home: string;
  stateDir: string;
  modelsDir: string;
  configPath: string;
  /** Where the engine keeps saved slot state (give it to the mock engine as `slotSavePath`). */
  slotCacheDir: string;
  /** A directory that holds no `.env`, used as the child's working directory. */
  cwd: string;
  cleanup(): void;
};

export function isolatedHome(prefix = "manthan-local-test-"): IsolatedHome {
  const home = mkdtempSync(join(tmpdir(), prefix));
  const stateDir = join(home, ".infer-pool");
  const modelsDir = join(stateDir, "models");
  const cwd = join(home, "cwd");
  mkdirSync(modelsDir, { recursive: true });
  mkdirSync(cwd, { recursive: true });
  return {
    home,
    stateDir,
    modelsDir,
    configPath: join(stateDir, "manthan.json"),
    slotCacheDir: join(stateDir, "slot-cache"),
    cwd,
    cleanup: () => rmSync(home, { recursive: true, force: true }),
  };
}

/** A connected configuration file pointing at a loopback API. */
export function writeConnectedConfig(h: IsolatedHome, apiHost = "127.0.0.1"): void {
  writeFileSync(
    h.configPath,
    `${JSON.stringify({ enterpriseId: "ent_test", apiHost, apiKey: "mk_test_key_for_local_tests" }, null, 2)}\n`,
    { mode: 0o600 },
  );
}

/**
 * The child's environment: explicit, never inherited, so a developer's shell or a repo `.env`
 * cannot point a test at a real service. Every value that names a host is loopback.
 */
export function cliEnv(h: IsolatedHome, extra: Record<string, string> = {}): Record<string, string> {
  return {
    PATH: "/usr/bin:/bin",
    HOME: h.home,
    TMPDIR: tmpdir(),
    NODE_ENV: "test",
    MANTHAN_CONFIG: h.configPath,
    MANTHAN_STATE_DIR: h.stateDir,
    MODELS_DIR: h.modelsDir,
    LLAMA_BIN_DIR: join(h.stateDir, "bin"),
    LLAMA_SLOT_SAVE_PATH: h.slotCacheDir,
    NO_PURGE: "1",
    NO_CAFFEINATE: "1",
    MANTHAN_AUTO_BREW_LLAMA: "0",
    MANTHAN_OFFLINE: "1",
    MANTHAN_VERBOSE: "1",
    // The download tests exercise the curl path (resume, stall recovery, interrupt wording); aria2c
    // in /usr/bin (GitHub's Ubuntu image) must not switch them to aria2.
    MANTHAN_TEST_DOWNLOADER: "curl",
    LLAMA_PARALLEL: "1",
    // A repo `.env` read by a build extension must not override these.
    API_TLS: "0",
    API_HOST: "127.0.0.1",
    PORT: "9",
    SIDECAR_ENABLED: "0",
    SHARD_ROLE: "full",
    RPC_MODE: "relay",
    ...extra,
  };
}

export type CliChild = {
  proc: ReturnType<typeof Bun.spawn>;
  /** Everything the child wrote so far (stdout and stderr interleaved by arrival). */
  output(): string;
  exited: Promise<number>;
  /** SIGTERM, then SIGKILL after `graceMs`. Resolves with the exit code. */
  stop(graceMs?: number): Promise<number>;
  kill(): void;
};

/** Bun flags that make the source CLI behave as the public build (its text and model offer). */
export const PUBLIC_BUILD_FLAGS = ["--define", 'MANTHAN_DISTRIBUTION="public"'];

export function spawnCli(
  args: string[],
  h: IsolatedHome,
  extraEnv: Record<string, string> = {},
  preload?: string,
  bunFlags: string[] = [],
): CliChild {
  const argv = [process.execPath, ...bunFlags, ...(preload ? ["--preload", preload] : []), CLI_PATH, ...args];
  const proc = Bun.spawn(argv, {
    cwd: h.cwd,
    env: cliEnv(h, extraEnv),
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
  });
  let text = "";
  const drain = async (stream: ReadableStream<Uint8Array> | null | undefined): Promise<void> => {
    if (!stream) return;
    const decoder = new TextDecoder();
    for await (const chunk of stream) text += decoder.decode(chunk, { stream: true });
  };
  const drained = Promise.all([
    drain(proc.stdout as ReadableStream<Uint8Array>),
    drain(proc.stderr as ReadableStream<Uint8Array>),
  ]);
  const exited = proc.exited.then(async (code) => {
    await drained.catch(() => {});
    return code;
  });
  return {
    proc,
    output: () => text,
    exited,
    kill: () => {
      try {
        proc.kill("SIGKILL");
      } catch {
        // already gone
      }
    },
    stop: async (graceMs = 5000) => {
      try {
        proc.kill("SIGTERM");
      } catch {
        // already gone
      }
      const timer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // already gone
        }
      }, graceMs);
      const code = await exited;
      clearTimeout(timer);
      return code;
    },
  };
}

/** True when `pid` names a live process. */
export function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** True when something accepts TCP connections on the loopback port. */
export function portListening(port: number): Promise<boolean> {
  return new Promise((done) => {
    const { connect } = require("node:net") as typeof import("node:net");
    const sock = connect({ host: "127.0.0.1", port });
    const finish = (ok: boolean): void => {
      sock.destroy();
      done(ok);
    };
    sock.setTimeout(500, () => finish(false));
    sock.once("connect", () => finish(true));
    sock.once("error", () => finish(false));
  });
}

/** Poll `/health` until the local server says ready, the child exits, or time runs out. */
export async function waitForLocalServer(child: CliChild, port: number, timeoutMs = 30_000, headers: Record<string, string> = {}): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  let exitCode: number | null = null;
  void child.exited.then((c) => {
    exitCode = c;
  });
  while (Date.now() < deadline) {
    if (exitCode !== null) {
      throw new Error(`the CLI exited with ${exitCode} before the local server was ready:\n${child.output()}`);
    }
    try {
      const res = await fetch(`http://127.0.0.1:${port}/health`, { headers, signal: AbortSignal.timeout(1000) });
      if (res.ok) {
        const body = (await res.json()) as { ready?: boolean };
        if (body.ready) return;
      }
    } catch {
      // not up yet
    }
    await Bun.sleep(100);
  }
  throw new Error(`the local server did not become ready in ${timeoutMs} ms:\n${child.output()}`);
}

/** Read an SSE response to its end: `{event, data}` per frame (comment lines are kept as `comment`). */
export async function readSse(res: Response): Promise<Array<{ event: string | null; data: string; comment?: string }>> {
  const text = await res.text();
  const frames: Array<{ event: string | null; data: string; comment?: string }> = [];
  for (const block of text.split(/\n\n/)) {
    if (!block.trim()) continue;
    let event: string | null = null;
    const data: string[] = [];
    let comment: string | undefined;
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      else if (line.startsWith(":")) comment = line.slice(1).trim();
    }
    frames.push({ event, data: data.join("\n"), ...(comment !== undefined ? { comment } : {}) });
  }
  return frames;
}
