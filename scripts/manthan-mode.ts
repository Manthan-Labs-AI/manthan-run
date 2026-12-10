/**
 * Which mode `manthan run` / `manthan serve` starts in. Pure: decided once from the command, its
 * flags and the state of the configuration file, before any network or engine work. The result is
 * exported as `MANTHAN_MODE` and never changes for the life of the process.
 *
 *   command                     config file            result
 *   run                         absent                 local (with a notice)
 *   run                         valid                  connected, never local whatever fails
 *   run --local, serve          any                    local (a notice when a config exists)
 *   run --connected             absent                 error, exit 2
 *   run, run --connected        present but unusable   error, exit 2
 *
 * Unified runtime (U2): the file may also hold a saved choice, `mode: "local" | "connected"`.
 *   run                         local choice only      local (no connection saved)
 *   run                         valid, mode "local"    local (the saved choice; a notice says how to switch)
 *   run --connected             local choice only      error, exit 2 (nothing to connect with)
 * A file with only `mode: "local"` is a valid choice, never "unusable".
 */
import { existsSync, readFileSync } from "node:fs";

export type ConfigFileState = "absent" | "valid" | "invalid" | "local-only";
export type SavedMode = "local" | "connected";

export type RunModeInput = {
  /** `serve` is `run --local`. */
  command: "run" | "serve";
  /** `--local`. */
  local?: boolean;
  /** `--connected`. */
  connected?: boolean;
  config: ConfigFileState;
  /** The saved choice (`manthan setup`, `manthan mode`), when the file has one. */
  savedMode?: SavedMode;
  /** Shown in messages. */
  configPath?: string;
};

export type RunModeResult =
  | { mode: "local" | "connected"; notice?: string }
  | { error: string; exitCode: 2 };

export const NOTICE_NO_ACCOUNT = "[manthan] No account configured: running locally. Nothing leaves this Mac.";
export const NOTICE_EXPLICIT_LOCAL = "[manthan] Local mode (explicit): the connected account is not used.";
export const ERROR_NO_CONNECTED_CONFIG = "No connected configuration. Run `manthan configure`.";
export const ERROR_BOTH_FLAGS = "Use either --local or --connected, not both.";
export const NOTICE_SAVED_LOCAL = "[manthan] Local mode (your saved choice). `manthan mode connected` switches to Manthan Cloud.";
export const ERROR_NO_CONNECTION_SAVED = "No Manthan Cloud connection is saved on this Mac. Run `manthan connect`.";
export const ERROR_SERVE_CONNECTED = "`manthan serve` always runs locally. Use `manthan run --connected` to connect to Manthan.";

export function invalidConfigError(configPath?: string): string {
  const where = configPath ? ` at ${configPath}` : "";
  return (
    `The configuration file${where} cannot be used (unreadable, not valid JSON, or missing the API host or key). ` +
    "Run `manthan configure` to write it again, or `manthan run --local` to serve on this machine only."
  );
}

export function resolveRunMode(input: RunModeInput): RunModeResult {
  const local = input.command === "serve" || input.local === true;
  const connected = input.connected === true;
  if (input.command === "serve" && connected) return { error: ERROR_SERVE_CONNECTED, exitCode: 2 };
  if (local && connected) return { error: ERROR_BOTH_FLAGS, exitCode: 2 };

  if (local) {
    return input.config === "absent" ? { mode: "local" } : { mode: "local", notice: NOTICE_EXPLICIT_LOCAL };
  }
  if (input.config === "invalid") return { error: invalidConfigError(input.configPath), exitCode: 2 };
  if (connected) {
    if (input.config === "local-only") return { error: ERROR_NO_CONNECTION_SAVED, exitCode: 2 };
    return input.config === "valid" ? { mode: "connected" } : { error: ERROR_NO_CONNECTED_CONFIG, exitCode: 2 };
  }
  if (input.config === "local-only") return { mode: "local" };
  if (input.config === "valid") return input.savedMode === "local" ? { mode: "local", notice: NOTICE_SAVED_LOCAL } : { mode: "connected" };
  return { mode: "local", notice: NOTICE_NO_ACCOUNT };
}

/**
 * The configuration file as the mode decision sees it. "invalid" covers everything that exists
 * but cannot register a machine: unreadable, not JSON, not an object, or no API host or key.
 * It is kept apart from the "absent" state so a damaged file never reads as "no account" and silently
 * starts a local run.
 */
export function configFileState(
  path: string,
  io: { exists: (p: string) => boolean; read: (p: string) => string; keychainKey?: () => string | null } = {
    exists: existsSync,
    read: (p) => readFileSync(p, "utf8"),
  },
): ConfigFileState {
  if (!io.exists(path)) return "absent";
  try {
    const raw = JSON.parse(io.read(path)) as unknown;
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return "invalid";
    const rec = raw as Record<string, unknown>;
    const host = typeof rec.apiHost === "string" ? rec.apiHost.trim() : "";
    const keychain = rec.apiKeyStorage === "keychain";
    const key = keychain ? (io.keychainKey?.() ?? "").trim() : String(rec.apiKey || rec.machineToken || "").trim();
    if (key && host) return "valid";
    // A saved local choice with no connection is a valid state, not a damaged file.
    if (rec.mode === "local" && !host && !keychain && !String(rec.apiKey || rec.machineToken || "").trim()) return "local-only";
    return "invalid";
  } catch {
    return "invalid";
  }
}

/** The saved choice in the configuration file, when there is one. */
export function savedModeOf(path: string, read: (p: string) => string = (p) => readFileSync(p, "utf8")): SavedMode | undefined {
  try {
    const m = (JSON.parse(read(path)) as Record<string, unknown>).mode;
    return m === "local" || m === "connected" ? m : undefined;
  } catch {
    return undefined;
  }
}
