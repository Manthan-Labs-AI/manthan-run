import { describe, expect, test } from "bun:test";
import {
  EngineStartProgress,
  engineDebug,
  engineLoadedLine,
  engineMemoryWarningLine,
  engineOffloadWarningLine,
  engineRetryLine,
  engineStartLine,
  engineStopLine,
  plainEngineWording,
  shouldPrintQuiet,
} from "./quiet-console";

describe("shouldPrintQuiet", () => {
  test("hides pipeline steps banner", () => {
    expect(
      shouldPrintQuiet(
        "steps: install llama.cpp (if needed) → download model → free port → start server → connect API",
      ),
    ).toBe(false);
  });

  test("keeps download + load progress", () => {
    expect(shouldPrintQuiet("resuming partial download from 0.03 GB…")).toBe(
      true,
    );
    expect(shouldPrintQuiet("downloading model → /tmp/x.gguf")).toBe(true);
    expect(shouldPrintQuiet("[llama] loading model… 12s")).toBe(true);
    expect(shouldPrintQuiet("[llama] model ready in 40s · /tmp/x.gguf")).toBe(
      true,
    );
  });

  test("keeps READY, drops slot JSON", () => {
    expect(shouldPrintQuiet("[full] status: authenticated · READY")).toBe(
      true,
    );
    expect(
      shouldPrintQuiet(
        JSON.stringify({ event: "slot_timeline", slot_id: 0 }),
      ),
    ).toBe(false);
    expect(shouldPrintQuiet("presets: qwen3.5-4b, qwen3.5-27b")).toBe(false);
  });
});

describe("serve startup and shutdown wording (public build)", () => {
  test("plain only in the public build", () => {
    expect(plainEngineWording("public")).toBe(true);
    expect(plainEngineWording("commercial")).toBe(false);
  });

  test("progress lines name the model, never the engine, address or port", () => {
    const lines = [
      engineStartLine("qwen3.5-9b", "starting"),
      engineStartLine("qwen3.5-9b", "loading", 30),
      engineLoadedLine("qwen3.5-9b", 31),
      engineRetryLine(2, 5),
      engineMemoryWarningLine(65536),
      engineOffloadWarningLine(),
      engineStopLine(),
    ];
    expect(lines[0]).toBe("[manthan] Starting the inference engine for qwen3.5-9b…");
    expect(lines[1]).toBe("[manthan] Loading qwen3.5-9b into memory… 30s");
    expect(lines[2]).toBe("[manthan] qwen3.5-9b is loaded (31s). Checking that it answers…");
    for (const l of lines) {
      expect(l.startsWith("[manthan] ")).toBe(true);
      expect(l).not.toMatch(/llama|127\.0\.0\.1|localhost|:\d{2,5}\b|ngl|--fit|metal|rpc|slot|sweep/i);
      // The quiet console keeps every one of them.
      expect(shouldPrintQuiet(l)).toBe(true);
    }
  });

  test("one line per phase, then the elapsed time every 10 s", () => {
    let t = 0;
    const out: string[] = [];
    const p = new EngineStartProgress("m", { write: (s) => out.push(s), now: () => t });
    p.update("starting", 0);
    t = 2_000;
    p.update("starting", 2);
    t = 10_000;
    p.update("starting", 10);
    t = 12_000;
    p.update("loading", 12);
    t = 14_000;
    p.update("loading", 14);
    t = 22_000;
    p.update("loading", 22);
    expect(out).toEqual([
      "[manthan] Starting the inference engine for m…",
      "[manthan] Starting the inference engine for m… 10s",
      "[manthan] Loading m into memory…",
      "[manthan] Loading m into memory… 22s",
    ]);
  });

  test("internal lines only with MANTHAN_DEBUG=1 or MANTHAN_VERBOSE=1", () => {
    const out: string[] = [];
    engineDebug("x", {}, (s) => out.push(s));
    engineDebug("y", { MANTHAN_DEBUG: "1" }, (s) => out.push(s));
    engineDebug("z", { MANTHAN_VERBOSE: "true" }, (s) => out.push(s));
    expect(out).toEqual(["[debug] y", "[debug] z"]);
  });
});

/**
 * The engine-readiness wait of `serve` (runtime.ts waitForOurLlama) against a stand-in engine on
 * loopback: refused at first, then 503 while it loads, then ready, then the smoke reply.
 */
async function runWait(distribution: "public" | "commercial", env: Record<string, string | undefined>): Promise<string[]> {
  const { waitForOurLlama } = await import("./runtime");
  const modelPath = "/models/Qwen3.5-9B-Q4_K_M.gguf";
  const probe = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("") });
  const port = probe.port;
  probe.stop(true);
  const url = `http://127.0.0.1:${port}`;
  const t0 = Date.now();
  let server: ReturnType<typeof Bun.serve> | null = null;
  const startTimer = setTimeout(() => {
    server = Bun.serve({
      hostname: "127.0.0.1",
      port,
      fetch: (req) => {
        const path = new URL(req.url).pathname;
        if (path === "/v1/chat/completions") {
          return Response.json({ choices: [{ message: { content: "OK" } }] });
        }
        if (Date.now() - t0 < 2_600) return new Response("loading", { status: 503 });
        // The engine names the same file under several keys (RC7 printed it three times).
        return Response.json({ data: [{ id: modelPath }], models: [{ id: modelPath, name: modelPath, model: modelPath }] });
      },
    });
  }, 700);
  const child = Bun.spawn(["sleep", "30"], { stdout: "ignore", stderr: "ignore" });
  const out: string[] = [];
  const origLog = console.log;
  const origWarn = console.warn;
  const saved: Record<string, string | undefined> = {};
  for (const k of ["MANTHAN_DEBUG", "MANTHAN_VERBOSE", "MANTHAN_SMOKE_TEST"]) {
    saved[k] = process.env[k];
    if (env[k] == null) delete process.env[k];
    else process.env[k] = env[k];
  }
  console.log = (...a: unknown[]) => void out.push(a.map(String).join(" "));
  console.warn = (...a: unknown[]) => void out.push(a.map(String).join(" "));
  try {
    await waitForOurLlama(url, modelPath, child, 20_000, {
      requireRelayBytes: false,
      effectiveSlots: 1,
      modelLabel: "qwen3.5-9b",
      distribution,
    });
  } finally {
    console.log = origLog;
    console.warn = origWarn;
    for (const [k, v] of Object.entries(saved)) {
      if (v == null) delete process.env[k];
      else process.env[k] = v;
    }
    clearTimeout(startTimer);
    (server as ReturnType<typeof Bun.serve> | null)?.stop(true);
    child.kill();
  }
  return out.map((l) => l.replaceAll(String(port), "PORT"));
}

describe("serve: engine start lines", () => {
  test("public build: plain progress, no engine name or internal address", async () => {
    const out = await runWait("public", {});
    expect(out[0]).toBe("[manthan] Starting the inference engine for qwen3.5-9b…");
    expect(out).toContain("[manthan] Loading qwen3.5-9b into memory…");
    expect(out.some((l) => /^\[manthan\] qwen3\.5-9b is loaded \(\d+s\)\. Checking that it answers…$/.test(l))).toBe(true);
    // Structured event lines go to the debug log; the quiet console drops them.
    const shown = out.filter((l) => !(l.startsWith("{") && /"event"\s*:/.test(l)));
    for (const l of shown) expect(l).not.toMatch(/llama|127\.0\.0\.1|PORT|smoke|slot/i);
  }, 30_000);

  test("public build with MANTHAN_VERBOSE=1: the internal lines too, marked debug", async () => {
    const out = await runWait("public", { MANTHAN_VERBOSE: "1" });
    expect(out[0]).toBe("[manthan] Starting the inference engine for qwen3.5-9b…");
    expect(out).toContain("[debug] [llama] waiting for llama at http://127.0.0.1:PORT… 0s");
    expect(out.some((l) => l.startsWith("[debug] [llama] model ready in "))).toBe(true);
  }, 30_000);

  test("account build: wording unchanged", async () => {
    const out = await runWait("commercial", {});
    expect(out[0]).toBe("[llama] waiting for llama at http://127.0.0.1:PORT… 0s");
    expect(out.some((l) => /^\[llama\] loading model… \d+s$/.test(l))).toBe(true);
    expect(out.some((l) => /^\[llama\] model ready in \d+s · \/models\/Qwen3\.5-9B-Q4_K_M\.gguf$/.test(l))).toBe(true);
    expect(out.some((l) => l.startsWith('[llama] smoke test ok (slot 0) · "OK"'))).toBe(true);
    expect(out.some((l) => l.startsWith("[manthan]"))).toBe(false);
  }, 30_000);
});
