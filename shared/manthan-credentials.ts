/**
 * Where the Manthan Cloud API key lives (unified runtime, U3).
 *
 * macOS: the login Keychain, through `/usr/bin/security` in interactive command mode (`security -i`):
 * the whole command, secret included, is written on stdin, never as a command-line argument, so the
 * secret never appears in the process list or in shell history, and no password prompt appears. Elsewhere, or when the Keychain cannot be used, the key stays in the 0600
 * configuration file as before, and `manthan status` says so.
 *
 * One item per state folder: the account name carries a hash of the state folder, so two installs
 * with different MANTHAN_HOME never share or overwrite each other's key.
 */
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";

export const KEYCHAIN_SERVICE = "Manthan Cloud API key";
const SECURITY = "/usr/bin/security";
/**
 * What a key may contain to travel inside a quoted `security -i` command: issued keys are base64url, so this
 * set excludes only what could break the quoting (quotes, backslashes, whitespace). Anything else stays in
 * the 0600 file.
 */
const KEYCHAIN_SAFE_KEY = /^[A-Za-z0-9._~+/=:@-]+$/;

export type SecurityRunner = (args: string[], stdin?: string) => { status: number | null; stdout: string };

const realRunner: SecurityRunner = (args, stdin) => {
  const r = spawnSync(SECURITY, args, { input: stdin ?? "", encoding: "utf8", timeout: 15_000 });
  return { status: r.status, stdout: String(r.stdout ?? "") };
};

export type CredentialStore = {
  kind: "keychain" | "file";
  /** Saves the key; false when the store refused it (the caller falls back to the file). */
  save(key: string): boolean;
  /** The key, or null when there is none. */
  read(): string | null;
  /** Removes the key; true when nothing is left. */
  remove(): boolean;
};

export function keychainAccount(stateDir: string): string {
  return `api-key:${createHash("sha256").update(stateDir).digest("hex").slice(0, 16)}`;
}

/** The Keychain can be used: macOS, the tool exists, and not turned off (tests, CI: MANTHAN_NO_KEYCHAIN=1). */
export function keychainUsable(env: NodeJS.ProcessEnv = process.env, platform = process.platform, exists = existsSync): boolean {
  if (platform !== "darwin") return false;
  if (/^(1|true|yes)$/i.test((env.MANTHAN_NO_KEYCHAIN || "").trim())) return false;
  // Tests never touch the real login Keychain (they inject a fake runner and opt in explicitly).
  // Test seam: dropped from the release binary (apps/agent/src/test-seams.ts).
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    if (env.NODE_ENV === "test" && env.MANTHAN_TEST_KEYCHAIN !== "1") return false;
  }
  return exists(SECURITY);
}

export function keychainStore(stateDir: string, run: SecurityRunner = realRunner): CredentialStore {
  const account = keychainAccount(stateDir);
  return {
    kind: "keychain",
    save(key) {
      const k = key.trim();
      if (!KEYCHAIN_SAFE_KEY.test(k)) return false;
      // Not `add-generic-password ... -w` with the secret on stdin: with no value after -w the tool reads the
      // secret through readpassphrase, which uses the controlling terminal when there is one and ignores
      // stdin, so a person at a terminal was asked for a password (11 Dec 2026). Interactive command mode
      // reads the command itself from stdin: no prompt, and the key is still never an argument. -U updates.
      const r = run(["-i"], `add-generic-password -U -s "${KEYCHAIN_SERVICE}" -a "${account}" -w "${k}"\n`);
      if (r.status === 0 && this.read() === k) return true;
      // Leave no item behind that does not hold this key (an earlier prompt may have stored typed text).
      run(["delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account]);
      return false;
    },
    read() {
      const r = run(["find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account, "-w"]);
      if (r.status !== 0) return null;
      const v = r.stdout.replace(/\r?\n$/, "");
      return v.trim() ? v : null;
    },
    remove() {
      const r = run(["delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account]);
      // 44: no such item (already gone).
      return r.status === 0 || r.status === 44;
    },
  };
}
