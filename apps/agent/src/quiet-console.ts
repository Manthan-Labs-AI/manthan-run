/**
 * Mac binary: quieter console (MANTHAN_QUIET=1).
 * Full ops logs: MANTHAN_VERBOSE=1 / manthan run --verbose
 *
 * Read env at call time - manthan-node may set QUIET after this module is imported.
 */

import { isEnterpriseUxActive } from "./enterprise-ux";
import { distributionForBuild, type Distribution } from "../../../shared/release-channels";

export function agentQuietMode(): boolean {
  return /^(1|true|yes|on)$/i.test(
    (process.env.MANTHAN_QUIET || "").trim(),
  );
}

/** stdio for llama-server / heavy children when quiet. */
export function agentChildStdio(): {
  stdout: "inherit" | "ignore";
  stderr: "inherit" | "ignore";
} {
  return agentQuietMode()
    ? { stdout: "ignore", stderr: "ignore" }
    : { stdout: "inherit", stderr: "inherit" };
}

/** Allowlist: progress + READY + failures. Drop slot JSON / presets / capabilities noise. */
export function shouldPrintQuiet(line: string): boolean {
  if (!line.trim()) return false;
  // Branded panel owns the terminal when active
  if (isEnterpriseUxActive()) return false;
  if (line.startsWith("{") && /"event"\s*:/.test(line)) return false;
  // Pipeline banner / step list - never for end users
  if (/^steps:\s/i.test(line)) return false;
  if (/^\[manthan\]/.test(line)) return true;
  if (/^\[full\] status:/.test(line)) return true;
  if (
    /llama-server ready|model ready|loading model|waiting for llama|using cached model|downloading model|resuming partial download|download complete|connecting to |API reachable|authenticated|READY|unauthorized|ECONNREFUSED|Permission denied/i.test(
      line,
    )
  ) {
    return true;
  }
  if (/error|failed|fail:|refused/i.test(line)) return true;
  if (/^\[agent\] (failed|error)/i.test(line)) return true;
  return false;
}

let installed = false;

/** Soften console.log / warn for end-user Mac binary. Errors always print. */
export function installQuietConsole(): void {
  if (!agentQuietMode() || installed) return;
  installed = true;
  const origLog = console.log.bind(console);
  const origWarn = console.warn.bind(console);
  console.log = (...args: unknown[]) => {
    const line = args.map(String).join(" ");
    if (shouldPrintQuiet(line)) origLog(...args);
  };
  console.warn = (...args: unknown[]) => {
    const line = args.map(String).join(" ");
    if (shouldPrintQuiet(line) || /error|fail|warn/i.test(line)) {
      origWarn(...args);
    }
  };
}

/* ------------------------------------------------------------------ engine wording (public build) */

type Env = Record<string, string | undefined>;

/**
 * The public build says what `serve` does while the engine starts and stops in plain words: no
 * engine name, address, port or process detail. The account build keeps its wording byte for byte.
 */
export function plainEngineWording(distribution: Distribution = distributionForBuild()): boolean {
  return distribution === "public";
}

/** Internal detail is shown with MANTHAN_DEBUG=1 or MANTHAN_VERBOSE=1. */
export function internalDetailOn(env: Env = process.env): boolean {
  return /^(1|true|yes|on)$/i.test((env.MANTHAN_DEBUG || "").trim()) || /^(1|true|yes|on)$/i.test((env.MANTHAN_VERBOSE || "").trim());
}

/** An internal engine line: printed only with MANTHAN_DEBUG=1 or MANTHAN_VERBOSE=1. */
export function engineDebug(line: string, env: Env = process.env, write: (s: string) => void = (s) => console.log(s)): void {
  if (internalDetailOn(env)) write(`[debug] ${line}`);
}

export type EngineStartPhase = "starting" | "loading";

/** "[manthan] Starting the inference engine for qwen3.5-9b…" / "[manthan] Loading qwen3.5-9b into memory…". */
export function engineStartLine(model: string, phase: EngineStartPhase, elapsedSec?: number): string {
  const text = phase === "starting" ? `Starting the inference engine for ${model}…` : `Loading ${model} into memory…`;
  return `[manthan] ${text}${elapsedSec != null && elapsedSec > 0 ? ` ${elapsedSec}s` : ""}`;
}

/** "[manthan] qwen3.5-9b is loaded (31s). Checking that it answers…". */
export function engineLoadedLine(model: string, elapsedSec: number): string {
  return `[manthan] ${model} is loaded (${elapsedSec}s). Checking that it answers…`;
}

/** The engine did not start on one try; another follows. */
export function engineRetryLine(attempt: number, attempts: number): string {
  return `[manthan] The inference engine did not start (try ${attempt} of ${attempts}). Trying again…`;
}

/** The context asked for does not fit fully in GPU memory: part of the model runs on the CPU. */
export function engineMemoryWarningLine(ctx: number): string {
  return (
    `[manthan] Context ${ctx.toLocaleString("en-US")} does not fit fully in GPU memory on this Mac, ` +
    "so part of the model may run on the CPU and replies will be slower. A smaller --ctx avoids this."
  );
}

/** The engine reported that not all of the model is in GPU memory. */
export function engineOffloadWarningLine(): string {
  return "[manthan] Not all of the model fits in GPU memory on this Mac, so replies will be slower. A smaller --ctx can help.";
}

/** Ctrl-C / SIGTERM while serving. */
export function engineStopLine(): string {
  return "[manthan] Stopping: closing the server and unloading the model…";
}

/**
 * Public build: the progress lines while the engine starts. One line when the phase changes,
 * then the same line with the elapsed time every `everyMs`. Never the engine's name or address.
 */
export class EngineStartProgress {
  private phase: EngineStartPhase | null = null;
  private lastAt = -Infinity;
  private readonly write: (s: string) => void;
  private readonly now: () => number;
  private readonly everyMs: number;

  constructor(
    private readonly model: string,
    opts: { write?: (s: string) => void; now?: () => number; everyMs?: number } = {},
  ) {
    this.write = opts.write ?? ((s) => console.log(s));
    this.now = opts.now ?? Date.now;
    this.everyMs = opts.everyMs ?? 10_000;
  }

  update(phase: EngineStartPhase, elapsedSec: number): void {
    const t = this.now();
    if (phase !== this.phase) {
      this.phase = phase;
      this.lastAt = t;
      this.write(engineStartLine(this.model, phase));
      return;
    }
    if (t - this.lastAt < this.everyMs) return;
    this.lastAt = t;
    this.write(engineStartLine(this.model, phase, elapsedSec));
  }
}
