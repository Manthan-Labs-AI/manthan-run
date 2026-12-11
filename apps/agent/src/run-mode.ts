/**
 * Which way this process runs, decided once by the CLI before any network or engine work and
 * exported as `MANTHAN_MODE`:
 *
 *   local      - the model serves an API on this machine only. Nothing is dialled.
 *   connected  - the machine registers with the configured Manthan API (the default when the
 *                variable is unset, so every existing agent start is unchanged).
 *
 * The agent never changes the mode. `MANTHAN_STANDALONE` is a different, older variable (the Mac
 * CLI's terminal panel and runtime install defaults); it says nothing about the mode.
 */
import { homedir } from "node:os";
import { isAbsolute, join } from "node:path";
import { isLoopbackHost } from "./local-http-guard";
import { manthanStateDir } from "../../../shared/state-dir";

export type RunMode = "local" | "connected";

type Env = Record<string, string | undefined>;

export const MODE_ENV = "MANTHAN_MODE";
export const OFFLINE_ENV = "MANTHAN_OFFLINE";
export const STATE_DIR_ENV = "MANTHAN_STATE_DIR";

/** sysexits EX_UNAVAILABLE: the configured API cannot be reached. */
export const EXIT_API_UNREACHABLE = 69;
/** sysexits EX_NOPERM: the API refused this machine before it was ever accepted. */
export const EXIT_CREDENTIAL_REJECTED = 77;

const TRUE = /^(1|true|yes|on)$/i;

export function runMode(env: Env = process.env): RunMode {
  return (env[MODE_ENV] || "").trim().toLowerCase() === "local" ? "local" : "connected";
}

export function isLocalMode(env: Env = process.env): boolean {
  return runMode(env) === "local";
}

/**
 * The model name the console shows for an engine start: in local mode the catalog id the user
 * chose (`MANTHAN_LOCAL_MODEL_ID`, set by `serve`), never an internal preset id (a release-candidate build printed
 * "Starting the inference engine for qwen3.6-35b-a3b-iq3"). Connected mode keeps the model id.
 */
export function engineConsoleLabel(modelId: string, env: Env = process.env): string {
  return (isLocalMode(env) && (env.MANTHAN_LOCAL_MODEL_ID || "").trim()) || modelId;
}

/** No download of any kind (`--offline`). Local mode sets it once the model is on disk. */
export function isOffline(env: Env = process.env): boolean {
  return TRUE.test((env[OFFLINE_ENV] || "").trim());
}

/** Guard for code that dials the Manthan API: it must never run in local mode. */
export function assertConnectedMode(what: string, env: Env = process.env): void {
  if (isLocalMode(env)) {
    throw new Error(`${what} is not available in local mode: local mode never contacts the Manthan API.`);
  }
}

/** Guard for the local API server: it must never start in connected mode. */
export function assertLocalMode(what: string, env: Env = process.env): void {
  if (!isLocalMode(env)) {
    throw new Error(`${what} only runs in local mode (MANTHAN_MODE=local). Connected mode never serves locally.`);
  }
}

/**
 * Connected start on the Mac CLI path (`MANTHAN_STANDALONE=1`): a machine the API cannot be
 * reached from, or refuses, stops with a clear message instead of retrying forever, and never
 * falls back to local serving. Linux GPU agents do not set the variable and keep their loop.
 */
export function connectedFailFastEnabled(env: Env = process.env): boolean {
  return !isLocalMode(env) && (env.MANTHAN_STANDALONE || "").trim() === "1";
}

/**
 * Test seam: the URL of a stand-in engine (`MANTHAN_TEST_ENGINE_URL`). Honoured only in local
 * mode under `NODE_ENV=test`, and only for a loopback http URL; in every other combination the
 * variable is ignored and the real engine start runs. Not compiled into the release binary
 * (test-seams.ts): the condition below must stay spelled out here.
 */
export function testEngineUrl(env: Env = process.env): string | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    if (!isLocalMode(env) || env.NODE_ENV !== "test") return null;
    const raw = (env.MANTHAN_TEST_ENGINE_URL || "").trim();
    if (!raw) return null;
    try {
      const u = new URL(raw);
      if (u.protocol !== "http:" || !isLoopbackHost(u.hostname)) return null;
      return raw.replace(/\/+$/, "");
    } catch {
      return null;
    }
  }
  return null;
}

/**
 * Test seam (`MANTHAN_TEST_FORCE_CAFFEINATE`): run the macOS caffeinate re-exec even though a
 * stand-in engine is in use, so a test can check that a signal to the launched pid stops the
 * whole tree. Honoured only when the stand-in engine seam itself is honoured (local mode,
 * `NODE_ENV=test`, loopback engine URL). Not compiled into the release binary (test-seams.ts).
 */
export function testForceCaffeinate(env: Env = process.env): boolean {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    return testEngineUrl(env) !== null && (env.MANTHAN_TEST_FORCE_CAFFEINATE || "").trim() === "1";
  }
  return false;
}

/**
 * Test seam (`MANTHAN_TEST_ENGINE_BIN`): an absolute path to a stand-in engine executable. The
 * agent starts it through the normal engine spawn and lifecycle (own process group, recorded pid)
 * at the stand-in engine URL, so a test can check that every exit path stops a child engine the
 * agent really owns. Honoured only when the stand-in engine seam itself is honoured. Not compiled
 * into the release binary (test-seams.ts).
 */
export function testEngineBin(env: Env = process.env): string | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    if (testEngineUrl(env) === null) return null;
    const raw = (env.MANTHAN_TEST_ENGINE_BIN || "").trim();
    return raw && isAbsolute(raw) ? raw : null;
  }
  return null;
}

/** Where local state lives (shared/state-dir.ts: `~/.manthan` or `~/.infer-pool`, or the override). */
export function localStateDir(env: Env = process.env): string {
  return (env[STATE_DIR_ENV] || "").trim() || manthanStateDir(env);
}

export function localServerStatePath(env: Env = process.env): string {
  return join(localStateDir(env), "local-server.json");
}

export function localApiKeyPath(env: Env = process.env): string {
  return join(localStateDir(env), "local-api-key");
}

export function licensesAcceptedPath(env: Env = process.env): string {
  return join(localStateDir(env), "licenses-accepted.json");
}

/** The message for a download refused because the run is offline. */
export function offlineRefusal(what: string): string {
  return `${what} needs a download, and this run is offline (--offline or MANTHAN_OFFLINE=1). Run \`manthan pull <model>\` while online, then start again.`;
}
