/**
 * Parts of the one model downloader (runtime.ts `downloadFile`), kept here so they can be tested
 * without the agent runtime:
 *
 * - the curl transfer with stall recovery: a connection that stays slow is replaced by a fresh one
 *   that resumes the partial file (`curl -C -`), a bounded number of times, with a pause between
 *   tries. A slow host is never restarted in a tight loop: a try is judged only after a full window.
 * - the progress line of the public build (decimal units, like the catalog): downloaded and total
 *   size, percent, speed and time left. One updating line on a terminal, a line every few seconds
 *   otherwise.
 * - what an interrupted `pull` says: the partial file is kept and the same `pull` resumes it.
 *
 * The sha256 check stays where it was (mac-catalog-build.ts `ensureCatalogBuild`), after the file
 * is complete.
 */
import { existsSync, statSync } from "node:fs";
import { distributionForBuild, type Distribution } from "../../../shared/release-channels";
import { shellArg } from "../../../shared/local-serve-memory";

/* ------------------------------------------------------------------ units (decimal, as the catalog) */

/** "5.68 GB", "289 MB", "512 KB": decimal units, the convention of the catalog sizes. */
export function formatBytes(bytes: number): string {
  const n = Math.max(0, bytes);
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)} MB`;
  return `${Math.round(n / 1e3)} KB`;
}

/** `serve` with the model already on disk (public build): the path and its decimal size. */
export function cachedModelLine(path: string, bytes: number): string {
  return `[manthan] Using the downloaded model ${path}${bytes > 0 ? ` (${formatBytes(bytes)})` : ""}`;
}

/** "17.9 MB/s". */
export function formatRate(bytesPerSec: number): string {
  const n = Math.max(0, bytesPerSec);
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} MB/s`;
  return `${Math.round(n / 1e3)} KB/s`;
}

/** "38s", "4m 12s", "1h 03m". */
export function formatEta(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
}

/** One progress line: "1.03 GB of 5.68 GB  18.2%  17.9 MB/s  4m 20s left". */
export function progressLine(p: { bytes: number; total: number; bytesPerSec: number | null }): string {
  const rate = p.bytesPerSec != null && p.bytesPerSec > 0 ? formatRate(p.bytesPerSec) : "";
  if (p.total > 0) {
    const pct = Math.min(100, (p.bytes / p.total) * 100);
    const left =
      p.bytesPerSec != null && p.bytesPerSec > 0 && p.bytes < p.total
        ? `${formatEta((p.total - p.bytes) / p.bytesPerSec)} left`
        : "";
    return ["", `${formatBytes(p.bytes)} of ${formatBytes(p.total)}`, `${pct.toFixed(1)}%`, rate, left]
      .filter((s, i) => i === 0 || s)
      .join("  ");
  }
  return ["", `${formatBytes(p.bytes)} downloaded`, rate].filter((s, i) => i === 0 || s).join("  ");
}

/** Where a model file comes from, in the user's words. */
export function downloadSourceName(url: string): string {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === "huggingface.co" || host.endsWith(".huggingface.co") || host.endsWith(".hf.co") || host === "hf.co"
      ? "Hugging Face"
      : host;
  } catch {
    return "the model host";
  }
}

/**
 * Prints the progress line. On a terminal it rewrites one line (at most every `ttyMs`); otherwise
 * it prints a full line every `plainMs`, so a log file gets a readable history, not a bar.
 */
export class DownloadProgress {
  private open = false;
  private lastAt = -Infinity;
  private readonly write: (s: string) => void;
  private readonly tty: boolean;
  private readonly now: () => number;
  private readonly ttyMs: number;
  private readonly plainMs: number;

  constructor(opts: { write?: (s: string) => void; tty?: boolean; now?: () => number; ttyMs?: number; plainMs?: number } = {}) {
    this.write = opts.write ?? ((s) => void process.stdout.write(s));
    this.tty = opts.tty ?? !!process.stdout.isTTY;
    this.now = opts.now ?? Date.now;
    this.ttyMs = opts.ttyMs ?? 250;
    this.plainMs = opts.plainMs ?? 10_000;
  }

  update(p: { bytes: number; total: number; bytesPerSec: number | null }, force = false): void {
    const t = this.now();
    if (!force && t - this.lastAt < (this.tty ? this.ttyMs : this.plainMs)) return;
    this.lastAt = t;
    const line = progressLine(p);
    if (this.tty) {
      this.write(`\r${line}\x1b[K`);
      this.open = true;
    } else {
      this.write(`${line}\n`);
    }
  }

  /** End the updating line (before any other output). */
  end(): void {
    if (this.open) this.write("\n");
    this.open = false;
  }
}

/* ------------------------------------------------------------------ stall recovery */

export type StallPolicy = {
  /** A try is judged on its average speed over this window (never sooner). */
  windowMs: number;
  /** Below this average over the window, the connection counts as stalled. */
  minBytesPerSec: number;
  /** ... or below this share of the best window average seen in this download. */
  bestFraction: number;
  /** Fresh connections at most; after that the current one is kept. */
  maxRestarts: number;
  /** Pause before each fresh connection (the last value repeats). */
  backoffMs: number[];
};

export const DEFAULT_STALL_POLICY: StallPolicy = {
  windowMs: 30_000,
  minBytesPerSec: 2_000_000,
  bestFraction: 0.2,
  maxRestarts: 5,
  backoffMs: [2_000, 5_000, 10_000, 20_000, 30_000],
};

type Env = Record<string, string | undefined>;

/**
 * The stall policy. Under `NODE_ENV=test` only, `MANTHAN_TEST_DOWNLOAD_STALL`
 * ("windowMs:minBytesPerSec:maxRestarts:backoffMs") shortens it so a test can run in seconds.
 * Test seam: not compiled into the release binary (apps/agent/src/test-seams.ts), so the
 * condition below must stay spelled out here.
 */
export function stallPolicy(env: Env = process.env): StallPolicy {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const raw = env.NODE_ENV === "test" ? (env.MANTHAN_TEST_DOWNLOAD_STALL || "").trim() : "";
    const parts = raw ? raw.split(":").map(Number) : [];
    if (parts.length === 4 && parts.every((n) => Number.isFinite(n) && n >= 0)) {
      const [windowMs, minBytesPerSec, maxRestarts, backoffMs] = parts as [number, number, number, number];
      return { ...DEFAULT_STALL_POLICY, windowMs, minBytesPerSec, maxRestarts, backoffMs: [backoffMs] };
    }
  }
  return DEFAULT_STALL_POLICY;
}

/**
 * The aria2c program `downloadFile` uses for non-Hugging Face hosts when it is on PATH, else null
 * (curl). Under `NODE_ENV=test` only, `MANTHAN_TEST_DOWNLOADER=curl` hides aria2c, so the download
 * tests run the curl path whether or not the machine has aria2c (GitHub's Ubuntu runner image
 * does; the test PATH on a Mac does not).
 * Test seam: not compiled into the release binary (apps/agent/src/test-seams.ts), so the
 * condition below must stay spelled out here.
 */
export function aria2Program(env: Env = process.env): string | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    if (env.NODE_ENV === "test" && (env.MANTHAN_TEST_DOWNLOADER || "").trim() === "curl") return null;
  }
  return Bun.which("aria2c");
}

/**
 * Judges one connection at a time from (time, bytes on disk) samples. A connection is stalled when
 * its average over the last full window is under the floor, or under `bestFraction` of the best
 * window average seen in this download (the best carries over to the next connection).
 */
export class StallMonitor {
  private samples: Array<{ t: number; bytes: number }> = [];
  best = 0;

  constructor(readonly policy: StallPolicy) {}

  startAttempt(t: number, bytes: number): void {
    this.samples = [{ t, bytes }];
  }

  /** Average bytes/s over the last `spanMs`, or null until this connection has run that long. */
  rateOver(spanMs: number): number | null {
    const last = this.samples[this.samples.length - 1];
    const first = this.samples[0];
    if (!last || !first || last.t - first.t < spanMs) return null;
    const cutoff = last.t - spanMs;
    let i = 0;
    while (i + 1 < this.samples.length && this.samples[i + 1]!.t <= cutoff) i++;
    const a = this.samples[i]!;
    const dt = (last.t - a.t) / 1000;
    return dt > 0 ? Math.max(0, last.bytes - a.bytes) / dt : null;
  }

  /** Speed for the progress line: the last few seconds, or since the connection started. */
  displayRate(): number | null {
    const recent = this.rateOver(Math.min(5_000, this.policy.windowMs));
    if (recent != null) return recent;
    const first = this.samples[0];
    const last = this.samples[this.samples.length - 1];
    if (!first || !last || last.t - first.t < 1_000) return null;
    return Math.max(0, last.bytes - first.bytes) / ((last.t - first.t) / 1000);
  }

  sample(t: number, bytes: number): { stalled: boolean; rate: number | null } {
    this.samples.push({ t, bytes });
    // Keep one sample at or before the window start; drop older ones.
    while (this.samples.length > 2 && this.samples[1]!.t <= t - this.policy.windowMs) this.samples.shift();
    const rate = this.rateOver(this.policy.windowMs);
    if (rate == null) return { stalled: false, rate: null };
    if (rate > this.best) this.best = rate;
    const stalled = rate < this.policy.minBytesPerSec || rate < this.policy.bestFraction * this.best;
    return { stalled, rate };
  }
}

/* ------------------------------------------------------------------ interrupt (Ctrl-C) */

/** The transfer was stopped by Ctrl-C or a termination signal; the partial file is kept. */
export class DownloadInterrupted extends Error {
  readonly exitCode: number;
  constructor(
    readonly signal: "SIGINT" | "SIGTERM",
    readonly partialBytes: number,
  ) {
    super(`download interrupted (${signal})`);
    this.name = "DownloadInterrupted";
    this.exitCode = signal === "SIGINT" ? 130 : 143;
  }
}

type DownloadChild = { exited: Promise<number>; kill(signal?: number | NodeJS.Signals): void; readonly signalCode?: string | number | null };

let activeChild: DownloadChild | null = null;
let activeTmp: string | null = null;
let activeProgress: DownloadProgress | null = null;
let interruptedBy: "SIGINT" | "SIGTERM" | null = null;

function sizeOf(path: string | null): number {
  if (!path) return 0;
  try {
    return existsSync(path) ? statSync(path).size : 0;
  } catch {
    return 0;
  }
}

/**
 * Stop the transfer in progress (signal handler of `pull`). Returns the partial file's size, or
 * null when no transfer was running. The partial file is never deleted.
 */
export function stopModelDownload(signal: "SIGINT" | "SIGTERM"): number | null {
  activeProgress?.end();
  if (!activeTmp) return null;
  interruptedBy = signal;
  try {
    activeChild?.kill("SIGTERM");
  } catch {
    // already gone
  }
  return sizeOf(activeTmp);
}

/** `manthan pull <id> [--quant <q>]`, each argument quoted for the shell when needed (copy-pasteable). */
export function pullCommand(id: string, quant?: string | null): string {
  return `manthan pull${id ? ` ${shellArg(id)}` : ""}${quant ? ` --quant ${shellArg(quant)}` : ""}`;
}

/** What an interrupted `pull` (or the download step of `serve`) prints. `quant`: the build the user asked for. */
export function interruptedMessage(id: string, partialBytes: number | null, quant?: string | null): string {
  if (partialBytes == null) return "[manthan] Stopped.";
  const cmd = pullCommand(id, quant);
  return partialBytes > 0
    ? `[manthan] Download stopped. The partial file (${formatBytes(partialBytes)}) is kept: run \`${cmd}\` again to resume where it stopped.`
    : `[manthan] Download stopped before any data arrived. Run \`${cmd}\` again to start it.`;
}

/**
 * Ctrl-C (SIGINT) or SIGTERM while a model is fetched: stop the transfer, keep the partial file,
 * say how to resume, exit 130 or 143. Returns the function that removes the handlers.
 */
export function installDownloadInterruptHandlers(
  id: string,
  opts: { print?: (line: string) => void; exit?: (code: number) => void; quant?: string | null } = {},
): () => void {
  const print = opts.print ?? ((l: string) => console.error(l));
  const exit = opts.exit ?? ((c: number) => process.exit(c));
  const onSignal = (signal: "SIGINT" | "SIGTERM") => {
    print(interruptedMessage(id, stopModelDownload(signal), opts.quant));
    exit(signal === "SIGINT" ? 130 : 143);
  };
  const onInt = () => onSignal("SIGINT");
  const onTerm = () => onSignal("SIGTERM");
  process.on("SIGINT", onInt);
  process.on("SIGTERM", onTerm);
  return () => {
    process.off("SIGINT", onInt);
    process.off("SIGTERM", onTerm);
  };
}

/* ------------------------------------------------------------------ the curl transfer */

/**
 * Run curl until the file is complete. Each try is watched: a try that stays slow for a full
 * window is stopped and a fresh connection resumes the partial file (`-C -`), at most
 * `maxRestarts` times, with a pause before each. A try that fails on its own returns its exit code
 * (the caller reports it, as before). When the expected size is known and reached, curl is stopped
 * (a host that keeps the connection open after the body) and the result is 0.
 */
export async function curlDownload(opts: {
  curl: string;
  /** curl arguments for one try; `resume` adds `-C -`. */
  argsFor: (resume: boolean) => string[];
  tmp: string;
  /** Resume on the first try (a partial file from an earlier run). */
  resumeFirst: boolean;
  expectedBytes: number;
  stdio: { stdout: "inherit" | "ignore"; stderr: "inherit" | "ignore" };
  progress?: DownloadProgress | null;
  /** Called with the partial file's size at every check (the account build's status panel). */
  onSize?: (bytes: number) => void;
  log?: (line: string) => void;
  policy?: StallPolicy;
  pollMs?: number;
  spawn?: (argv: string[]) => DownloadChild;
  now?: () => number;
  sleep?: (ms: number) => Promise<void>;
}): Promise<number> {
  const policy = opts.policy ?? stallPolicy();
  const pollMs = opts.pollMs ?? 500;
  const now = opts.now ?? Date.now;
  const sleep = opts.sleep ?? ((ms: number) => Bun.sleep(ms));
  const log = opts.log ?? ((l: string) => console.log(l));
  const spawn = opts.spawn ?? ((argv: string[]) => Bun.spawn(argv, opts.stdio));
  const expected = opts.expectedBytes;
  const monitor = new StallMonitor(policy);
  const progress = opts.progress ?? null;
  let restarts = 0;
  let resume = opts.resumeFirst;
  let keptSlowConnection = false;
  interruptedBy = null;
  activeTmp = opts.tmp;
  activeProgress = progress;
  try {
    for (;;) {
      const child = spawn([opts.curl, ...opts.argsFor(resume)]);
      activeChild = child;
      let exited = false;
      const exitP = child.exited.then((c) => {
        exited = true;
        return c;
      });
      let stoppedSlow = false;
      let stoppedDone = false;
      monitor.startAttempt(now(), sizeOf(opts.tmp));
      while (!exited) {
        await Promise.race([exitP, sleep(pollMs)]);
        if (exited || interruptedBy) break;
        const size = sizeOf(opts.tmp);
        const verdict = monitor.sample(now(), size);
        opts.onSize?.(size);
        progress?.update({ bytes: size, total: expected, bytesPerSec: monitor.displayRate() });
        if (expected > 0 && size >= expected) {
          stoppedDone = true;
          child.kill("SIGTERM");
          break;
        }
        if (!verdict.stalled) {
          // A full window at a healthy speed on this connection: the stall is recovered, so the
          // reconnect budget counts consecutive slow tries only (a long download may recover from
          // more than maxRestarts separate stalls).
          if (verdict.rate != null && restarts > 0) {
            restarts = 0;
            keptSlowConnection = false;
          }
          continue;
        }
        if (restarts < policy.maxRestarts) {
          stoppedSlow = true;
          progress?.end();
          log(
            `[manthan] The download slowed to ${formatRate(verdict.rate ?? 0)}. Reconnecting and resuming from ` +
              `${formatBytes(size)} (try ${restarts + 2} of ${policy.maxRestarts + 1}).`,
          );
          child.kill("SIGTERM");
          break;
        }
        if (!keptSlowConnection) {
          keptSlowConnection = true;
          progress?.end();
          log(`[manthan] Still slow after ${policy.maxRestarts} reconnects; continuing on the current connection.`);
        }
      }
      const code = await exitP;
      activeChild = null;
      const size = sizeOf(opts.tmp);
      const bySignal = child.signalCode === "SIGINT" || child.signalCode === "SIGTERM" ? child.signalCode : null;
      if (interruptedBy || (bySignal && !stoppedSlow && !stoppedDone)) {
        progress?.end();
        throw new DownloadInterrupted((interruptedBy ?? bySignal) as "SIGINT" | "SIGTERM", size);
      }
      if (expected > 0 && size >= expected) {
        progress?.update({ bytes: size, total: expected, bytesPerSec: monitor.displayRate() }, true);
        progress?.end();
        return 0;
      }
      if (stoppedSlow) {
        const pause = policy.backoffMs[Math.min(restarts, policy.backoffMs.length - 1)] ?? 0;
        restarts++;
        await sleep(pause);
        resume = sizeOf(opts.tmp) > 0;
        continue;
      }
      progress?.end();
      return code;
    }
  } finally {
    activeChild = null;
    activeTmp = null;
    activeProgress = null;
  }
}

/* ------------------------------------------------------------------ wording */

/**
 * The public build says what happens in plain words (decimal sizes, no tool names, no internal
 * variables) and draws its own progress line; internal detail goes to the debug log only. The
 * account build keeps its wording byte for byte.
 */
export function plainDownloadWording(distribution: Distribution = distributionForBuild()): boolean {
  return distribution === "public";
}

/** Internal download detail: printed only with MANTHAN_DEBUG=1 or MANTHAN_VERBOSE=1. */
export function downloadDebug(line: string, env: Env = process.env): void {
  if (/^(1|true|yes|on)$/i.test((env.MANTHAN_DEBUG || "").trim()) || /^(1|true|yes|on)$/i.test((env.MANTHAN_VERBOSE || "").trim())) {
    console.log(`[debug] ${line}`);
  }
}
