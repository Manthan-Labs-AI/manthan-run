/**
 * The Manthan Cloud key of a connected Mac, read where it is stored (unified runtime): the macOS
 * Keychain item named by the settings file, or the 0600 settings file itself. The CLI no longer
 * copies the key into the environment of the agent or any child process; it sets
 * MANTHAN_CREDENTIAL_FROM=config (no secret) and the agent reads the key here when it needs it.
 * Cached in this process only.
 */
import { existsSync, readFileSync } from "node:fs";
import { keychainStore, keychainUsable } from "./manthan-credentials";

export const CREDENTIAL_FROM_ENV = "MANTHAN_CREDENTIAL_FROM";

let cache: { path: string; key: string } | null = null;

export function readStoredApiKey(configPath: string, env: Record<string, string | undefined> = process.env): string {
  if (cache?.path === configPath) return cache.key;
  if (!configPath || !existsSync(configPath)) return "";
  let rec: Record<string, unknown>;
  try {
    rec = JSON.parse(readFileSync(configPath, "utf8")) as Record<string, unknown>;
  } catch {
    return "";
  }
  let key = "";
  if (rec.apiKeyStorage === "keychain") {
    key = keychainUsable(env as NodeJS.ProcessEnv) ? (keychainStore(configPath).read() ?? "") : "";
  } else {
    key = String(rec.apiKey || rec.machineToken || "").trim();
  }
  if (key) cache = { path: configPath, key };
  return key;
}

/** Tests only: forget the cached key. */
export function resetStoredCredentialCache(): void {
  cache = null;
}
