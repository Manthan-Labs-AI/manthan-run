import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, statSync, writeFileSync, appendFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  aria2Program,
  cachedModelLine,
  curlDownload,
  DEFAULT_STALL_POLICY,
  DownloadInterrupted,
  DownloadProgress,
  downloadSourceName,
  formatBytes,
  formatEta,
  interruptedMessage,
  plainDownloadWording,
  progressLine,
  pullCommand,
  StallMonitor,
  stallPolicy,
  stopModelDownload,
} from "./model-download";

describe("units: decimal, like the catalog", () => {
  test("bytes, speed and time left", () => {
    expect(formatBytes(5_680_000_000)).toBe("5.68 GB");
    expect(formatBytes(289_255_424)).toBe("289 MB");
    expect(formatBytes(1_200_000)).toBe("1.2 MB");
    expect(formatBytes(400_000)).toBe("400 KB");
    expect(formatEta(38)).toBe("38s");
    expect(formatEta(252)).toBe("4m 12s");
    expect(formatEta(3780)).toBe("1h 03m");
  });

  test("serve with the model on disk: the decimal size of pull and the catalog, not GiB", () => {
    // RC7 printed "(5.29 GB)" for this file: 5,682,000,000 bytes is 5.29 GiB, 5.68 GB.
    expect(cachedModelLine("/m/Qwen3.5-9B-Q4_K_M.gguf", 5_682_000_000)).toBe(
      "[manthan] Using the downloaded model /m/Qwen3.5-9B-Q4_K_M.gguf (5.68 GB)",
    );
    expect(cachedModelLine("/m/x.gguf", 0)).toBe("[manthan] Using the downloaded model /m/x.gguf");
  });

  test("progress line: downloaded of total, percent, speed, time left", () => {
    expect(progressLine({ bytes: 1_030_000_000, total: 5_680_000_000, bytesPerSec: 17_900_000 })).toBe(
      "  1.03 GB of 5.68 GB  18.1%  17.9 MB/s  4m 20s left",
    );
    expect(progressLine({ bytes: 10_000_000, total: 0, bytesPerSec: null })).toBe("  10.0 MB downloaded");
    expect(progressLine({ bytes: 5_680_000_000, total: 5_680_000_000, bytesPerSec: 20e6 })).toBe("  5.68 GB of 5.68 GB  100.0%  20.0 MB/s");
  });

  test("terminal: one updating line; otherwise a full line every interval", () => {
    let t = 0;
    const tty: string[] = [];
    const p = new DownloadProgress({ write: (s) => tty.push(s), tty: true, now: () => t });
    p.update({ bytes: 1e6, total: 4e6, bytesPerSec: 1e6 });
    t = 100;
    p.update({ bytes: 2e6, total: 4e6, bytesPerSec: 1e6 }); // under 250 ms: skipped
    t = 300;
    p.update({ bytes: 3e6, total: 4e6, bytesPerSec: 1e6 });
    p.end();
    expect(tty).toEqual([
      "\r  1.0 MB of 4.0 MB  25.0%  1.0 MB/s  3s left\x1b[K",
      "\r  3.0 MB of 4.0 MB  75.0%  1.0 MB/s  1s left\x1b[K",
      "\n",
    ]);
    const plain: string[] = [];
    t = 0;
    const q = new DownloadProgress({ write: (s) => plain.push(s), tty: false, now: () => t });
    for (t = 0; t <= 25_000; t += 500) q.update({ bytes: t * 1000, total: 4e7, bytesPerSec: 1e6 });
    q.end();
    expect(plain.length).toBe(3);
    expect(plain.every((l) => l.endsWith("\n") && !l.includes("\r"))).toBe(true);
  });

  test("plain words only in the public build; the source is named, not the tool", () => {
    expect(plainDownloadWording("public")).toBe(true);
    expect(plainDownloadWording("commercial")).toBe(false);
    expect(downloadSourceName("https://huggingface.co/unsloth/x/resolve/abc/f.gguf")).toBe("Hugging Face");
    expect(downloadSourceName("http://127.0.0.1:4011/x")).toBe("127.0.0.1");
  });
});

describe("stall detection", () => {
  const policy = { ...DEFAULT_STALL_POLICY };

  test("never judges a connection before a full window; a slow one is stalled after it", () => {
    const m = new StallMonitor(policy);
    m.startAttempt(0, 0);
    for (let t = 500; t < 30_000; t += 500) expect(m.sample(t, t * 1000).stalled).toBe(false); // 1 MB/s
    const v = m.sample(30_000, 30_000_000);
    expect(v.rate).toBeCloseTo(1e6, -3);
    expect(v.stalled).toBe(true); // under the 2 MB/s floor for 30 s
  });

  test("a fast connection is fine; one that falls under 20% of the best window is stalled", () => {
    const m = new StallMonitor(policy);
    m.startAttempt(0, 0);
    let bytes = 0;
    let t = 0;
    for (; t < 60_000; t += 500) expect(m.sample(t, (bytes += 20e6 * 0.5)).stalled).toBe(false); // 20 MB/s
    let stalled = false;
    for (; t < 100_000 && !stalled; t += 500) stalled = m.sample(t, (bytes += 3e6 * 0.5)).stalled; // 3 MB/s
    expect(stalled).toBe(true);
    expect(m.best).toBeGreaterThan(19e6);
  });

  test("the policy is the default outside tests; the test seam shortens it only under NODE_ENV=test", () => {
    expect(stallPolicy({})).toEqual(DEFAULT_STALL_POLICY);
    expect(stallPolicy({ MANTHAN_TEST_DOWNLOAD_STALL: "1500:1000000:2:100" })).toEqual(DEFAULT_STALL_POLICY);
    expect(stallPolicy({ NODE_ENV: "test", MANTHAN_TEST_DOWNLOAD_STALL: "1500:1000000:2:100" })).toEqual({
      ...DEFAULT_STALL_POLICY,
      windowMs: 1500,
      minBytesPerSec: 1_000_000,
      maxRestarts: 2,
      backoffMs: [100],
    });
    expect(stallPolicy({ NODE_ENV: "test", MANTHAN_TEST_DOWNLOAD_STALL: "bad" })).toEqual(DEFAULT_STALL_POLICY);
  });

  test("aria2c is used when on PATH; the test seam hides it only under NODE_ENV=test", () => {
    const onPath = Bun.which("aria2c");
    expect(aria2Program({})).toBe(onPath);
    expect(aria2Program({ MANTHAN_TEST_DOWNLOADER: "curl" })).toBe(onPath);
    expect(aria2Program({ NODE_ENV: "test" })).toBe(onPath);
    expect(aria2Program({ NODE_ENV: "test", MANTHAN_TEST_DOWNLOADER: "aria2" })).toBe(onPath);
    expect(aria2Program({ NODE_ENV: "test", MANTHAN_TEST_DOWNLOADER: "curl" })).toBeNull();
  });
});

describe("curlDownload with a stand-in transfer", () => {
  let dir = "";
  afterEach(() => {
    if (dir) rmSync(dir, { recursive: true, force: true });
    dir = "";
  });

  /** A fake curl: appends `bytesPerTick` to the file every tick until `total`, then exits 0. */
  function fakeTransfer(tmp: string, total: number, speeds: number[], argvs: string[][]) {
    let n = 0;
    return (argv: string[]) => {
      argvs.push(argv);
      const speed = speeds[Math.min(n++, speeds.length - 1)]!;
      let killed: string | null = null;
      let done: (c: number) => void = () => {};
      const exited = new Promise<number>((r) => (done = r));
      const timer = setInterval(() => {
        const have = (() => {
          try {
            return statSync(tmp).size;
          } catch {
            return 0;
          }
        })();
        const add = Math.min(speed, total - have);
        if (add > 0) appendFileSync(tmp, Buffer.alloc(add, 7));
        if (have + add >= total) {
          clearInterval(timer);
          done(0);
        }
      }, 10);
      return {
        exited,
        get signalCode() {
          return killed;
        },
        kill(sig?: number | NodeJS.Signals) {
          clearInterval(timer);
          killed = String(sig ?? "SIGTERM");
          done(143);
        },
      };
    };
  }

  test("a slow first connection is replaced by a resuming one; bounded, with a pause before each", async () => {
    dir = mkdtempSync(join(tmpdir(), "manthan-dl-"));
    const tmp = join(dir, "m.partial");
    const argvs: string[][] = [];
    const logs: string[] = [];
    const pauses: number[] = [];
    const code = await curlDownload({
      curl: "curl",
      argsFor: (resume) => [...(resume ? ["-C", "-"] : []), "URL"],
      tmp,
      resumeFirst: false,
      expectedBytes: 2_000_000,
      stdio: { stdout: "ignore", stderr: "ignore" },
      policy: { ...DEFAULT_STALL_POLICY, windowMs: 200, minBytesPerSec: 5_000_000, maxRestarts: 3 },
      pollMs: 20,
      log: (l) => logs.push(l),
      sleep: (ms) => {
        if (ms > 20) pauses.push(ms);
        return Bun.sleep(Math.min(ms, 20));
      },
      spawn: fakeTransfer(tmp, 2_000_000, [1_000, 200_000], argvs),
    });
    expect(code).toBe(0);
    expect(statSync(tmp).size).toBe(2_000_000);
    expect(argvs.length).toBe(2);
    expect(argvs[0]).toEqual(["curl", "URL"]);
    expect(argvs[1]).toEqual(["curl", "-C", "-", "URL"]);
    expect(pauses).toEqual([2_000]);
    expect(logs.filter((l) => l.includes("Reconnecting and resuming from")).length).toBe(1);
  });

  test("always slow: at most maxRestarts fresh connections, then the current one is kept to the end", async () => {
    dir = mkdtempSync(join(tmpdir(), "manthan-dl-"));
    const tmp = join(dir, "m.partial");
    writeFileSync(tmp, Buffer.alloc(1000, 1));
    const argvs: string[][] = [];
    const logs: string[] = [];
    const code = await curlDownload({
      curl: "curl",
      argsFor: (resume) => [...(resume ? ["-C", "-"] : []), "URL"],
      tmp,
      resumeFirst: true,
      expectedBytes: 120_000,
      stdio: { stdout: "ignore", stderr: "ignore" },
      policy: { ...DEFAULT_STALL_POLICY, windowMs: 100, minBytesPerSec: 50_000_000, maxRestarts: 2, backoffMs: [1] },
      pollMs: 20,
      log: (l) => logs.push(l),
      spawn: fakeTransfer(tmp, 120_000, [1_000], argvs),
    });
    expect(code).toBe(0);
    expect(argvs.length).toBe(3);
    expect(argvs.every((a) => a.includes("-C"))).toBe(true);
    expect(logs.filter((l) => l.includes("Reconnecting")).length).toBe(2);
    expect(logs.filter((l) => l.includes("Still slow after 2 reconnects; continuing on the current connection.")).length).toBe(1);
  });

  test("a recovered stall resets the reconnect budget: four separate stalls, each one 'try 2', never given up", async () => {
    // RC8 Qwen3.6 pull: five recovered stalls counted up to "try 5 of 6" over one long download.
    dir = mkdtempSync(join(tmpdir(), "manthan-dl-"));
    const tmp = join(dir, "m.partial");
    const total = 3_000_000;
    const argvs: string[][] = [];
    const logs: string[] = [];
    let conn = 0;
    const spawn = (argv: string[]) => {
      argvs.push(argv);
      const me = conn++;
      let tick = 0;
      let done: (c: number) => void = () => {};
      let killed: string | null = null;
      const exited = new Promise<number>((r) => (done = r));
      const timer = setInterval(() => {
        tick++;
        // Connection 0 is slow; 1-4 are fast for 30 ticks (300 ms, three windows) and then slow;
        // connection 5 stays fast to the end.
        const fast = me === 5 || (me > 0 && tick <= 30);
        const have = (() => {
          try {
            return statSync(tmp).size;
          } catch {
            return 0;
          }
        })();
        const add = Math.min(fast ? 20_000 : 10, total - have);
        if (add > 0) appendFileSync(tmp, Buffer.alloc(add, 7));
        if (have + add >= total) {
          clearInterval(timer);
          done(0);
        }
      }, 10);
      return {
        exited,
        get signalCode() {
          return killed;
        },
        kill(sig?: number | NodeJS.Signals) {
          clearInterval(timer);
          killed = String(sig ?? "SIGTERM");
          done(143);
        },
      };
    };
    const code = await curlDownload({
      curl: "curl",
      argsFor: (resume) => [...(resume ? ["-C", "-"] : []), "URL"],
      tmp,
      resumeFirst: false,
      expectedBytes: total,
      stdio: { stdout: "ignore", stderr: "ignore" },
      policy: { ...DEFAULT_STALL_POLICY, windowMs: 100, minBytesPerSec: 200_000, bestFraction: 0, maxRestarts: 2, backoffMs: [1] },
      pollMs: 20,
      log: (l) => logs.push(l),
      spawn,
    });
    expect(code).toBe(0);
    expect(statSync(tmp).size).toBe(total);
    const reconnects = logs.filter((l) => l.includes("Reconnecting and resuming from"));
    expect(reconnects.length).toBe(5);
    // Connection 0 had never been healthy; every later stall followed a recovered window.
    expect(reconnects.every((l) => l.includes("(try 2 of 3)"))).toBe(true);
    expect(logs.some((l) => l.includes("Still slow after"))).toBe(false);
    expect(argvs.length).toBe(6);
  });

  test("an interrupt stops the transfer, keeps the partial and reports it", async () => {
    dir = mkdtempSync(join(tmpdir(), "manthan-dl-"));
    const tmp = join(dir, "m.partial");
    const argvs: string[][] = [];
    const run = curlDownload({
      curl: "curl",
      argsFor: () => ["URL"],
      tmp,
      resumeFirst: false,
      expectedBytes: 10_000_000,
      stdio: { stdout: "ignore", stderr: "ignore" },
      pollMs: 20,
      spawn: fakeTransfer(tmp, 10_000_000, [1_000], argvs),
    });
    await Bun.sleep(100);
    const kept = stopModelDownload("SIGINT");
    expect(kept).toBeGreaterThan(0);
    const err = await run.catch((e: unknown) => e);
    expect(err).toBeInstanceOf(DownloadInterrupted);
    expect((err as DownloadInterrupted).exitCode).toBe(130);
    expect(statSync(tmp).size).toBeGreaterThan(0);
    expect(stopModelDownload("SIGINT")).toBeNull(); // nothing running any more
  });

  test("the interrupt line says the partial is kept and the same pull resumes it", () => {
    expect(interruptedMessage("qwen3.5-9b", 289_255_424)).toBe(
      "[manthan] Download stopped. The partial file (289 MB) is kept: run `manthan pull qwen3.5-9b` again to resume where it stopped.",
    );
    expect(interruptedMessage("qwen3.5-9b", 0)).toBe(
      "[manthan] Download stopped before any data arrived. Run `manthan pull qwen3.5-9b` again to start it.",
    );
    expect(interruptedMessage("qwen3.5-9b", null)).toBe("[manthan] Stopped.");
    // The build the user asked for is part of the resume command, quoted so it can be pasted.
    expect(interruptedMessage("gemma-4-12b", 1_000_000, "QAT Q4_0")).toBe(
      "[manthan] Download stopped. The partial file (1.0 MB) is kept: run `manthan pull gemma-4-12b --quant 'QAT Q4_0'` again to resume where it stopped.",
    );
    expect(pullCommand("qwen3.6-35b-a3b", "UD-IQ3_XXS")).toBe("manthan pull qwen3.6-35b-a3b --quant UD-IQ3_XXS");
    expect(new DownloadInterrupted("SIGTERM", 1).exitCode).toBe(143);
  });
});
