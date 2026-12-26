/**
 * Manthan Cloud connection and the saved mode (unified runtime, U2-U4). One binary, two modes:
 * local (no account) and connected (this Mac works for a Manthan workspace). The same code runs
 * whether Manthan was installed from GitHub or from the platform.
 *
 * Rules:
 * - The API key never appears on a command line, in a log line or in output (not even a prefix).
 *   It comes from an install code, stdin, the environment (unattended installs) or a hidden prompt.
 * - A connection is saved only after the API accepted the key. A refused key is exit 77 and
 *   nothing is saved; an unreachable API is exit 69 and nothing is saved.
 * - Disconnecting removes the key (Keychain item and file copy) and keeps models and settings.
 * - Never a silent fallback: connected mode with a refused key stops; it does not start locally.
 */
import { createHash, randomUUID } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { hostname } from "node:os";
import { dirname, join } from "node:path";
import { stdin as input, stdout as output } from "node:process";
import { emitKeypressEvents } from "node:readline";
import { isTrustedApiHost, legacyApiHostReplacement, TRUSTED_API_HOSTS } from "../apps/agent/src/connect/defaults";
import { keychainStore, keychainUsable, type CredentialStore, type SecurityRunner } from "../shared/manthan-credentials";

export type SavedModeValue = "local" | "connected";
export type ConfigRecord = Record<string, unknown> & {
  enterpriseId?: string;
  apiHost?: string;
  apiKey?: string;
  apiKeyStorage?: "keychain" | "file";
  mode?: SavedModeValue;
};

export const EXIT_AUTH_REFUSED = 77;
export const EXIT_API_UNREACHABLE = 69;

export class AccountError extends Error {
  constructor(message: string, readonly exitCode: number) {
    super(message);
  }
}

/* ------------------------------------------------------------------ file */

export function readConfigRecord(path: string): ConfigRecord | null {
  if (!existsSync(path)) return null;
  try {
    const raw = JSON.parse(readFileSync(path, "utf8")) as unknown;
    return raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as ConfigRecord) : null;
  } catch {
    return null;
  }
}

export function writeConfigRecord(path: string, rec: ConfigRecord): void {
  mkdirSync(dirname(path), { recursive: true });
  const out: ConfigRecord = {};
  for (const [k, v] of Object.entries(rec)) if (v !== undefined && v !== null && v !== "") out[k] = v;
  writeFileSync(path, `${JSON.stringify(out, null, 2)}\n`, { mode: 0o600 });
  chmodSync(path, 0o600);
}

/* ------------------------------------------------------------------ key storage */

export type KeyStorageDeps = { env?: NodeJS.ProcessEnv; platform?: NodeJS.Platform; run?: SecurityRunner; exists?: (p: import("node:fs").PathLike) => boolean };

export function keychainFor(path: string, deps: KeyStorageDeps = {}): CredentialStore | null {
  return keychainUsable(deps.env, deps.platform, deps.exists) ? keychainStore(path, deps.run) : null;
}

/** The key the record points at: the Keychain item, or the file copy (older installs, non-macOS). */
export function apiKeyOf(path: string, rec: ConfigRecord | null, deps: KeyStorageDeps = {}): string | null {
  if (!rec) return null;
  if (rec.apiKeyStorage === "keychain") return keychainFor(path, deps)?.read() ?? null;
  const k = String(rec.apiKey || (rec as { machineToken?: string }).machineToken || "").trim();
  return k || null;
}

/**
 * Store the key and return the record to write: in the Keychain when it can be used (the file then
 * holds no key), otherwise in the 0600 file as before.
 */
export function withStoredKey(path: string, rec: ConfigRecord, key: string, deps: KeyStorageDeps = {}): ConfigRecord {
  const kc = keychainFor(path, deps);
  if (kc?.save(key)) {
    const { apiKey: _drop, machineToken: _drop2, ...rest } = rec as ConfigRecord & { machineToken?: string };
    return { ...rest, apiKeyStorage: "keychain" };
  }
  return { ...rec, apiKey: key.trim(), apiKeyStorage: "file" };
}

/** Move a plaintext key from an older file into the Keychain. True when the file changed. */
export function migrateKeyToKeychain(path: string, deps: KeyStorageDeps = {}): boolean {
  const rec = readConfigRecord(path);
  if (!rec || rec.apiKeyStorage === "keychain") return false;
  const key = apiKeyOf(path, rec, deps);
  if (!key) return false;
  const next = withStoredKey(path, rec, key, deps);
  if (next.apiKeyStorage !== "keychain") return false;
  writeConfigRecord(path, next);
  return true;
}

export function removeStoredKey(path: string, deps: KeyStorageDeps = {}): void {
  keychainFor(path, deps)?.remove();
  const rec = readConfigRecord(path);
  if (!rec) return;
  const { apiKey: _a, machineToken: _m, apiKeyStorage: _s, ...rest } = rec as ConfigRecord & { machineToken?: string };
  writeConfigRecord(path, rest);
}

/* ------------------------------------------------------------------ API */

type Fetch = typeof fetch;

/**
 * The canonical API host before any credential is sent (U2-U4 hardening): a DNS name with a dot and
 * letters in the last label, lower case, no trailing dot, no scheme other than https, no user info,
 * no port, no path. IP literals, localhost and private names are refused in release builds; a
 * development build (`bun scripts/...`, tests) may use a local API.
 */
export function canonicalApiHost(raw: string): string {
  let t = raw.trim();
  if (/^http:\/\//i.test(t) && !devBuild()) throw new AccountError("Manthan Cloud is reached over HTTPS only; an http:// address is refused.", 2);
  t = t.replace(/^https?:\/\//i, "");
  if (/[@\s\\]/.test(t)) throw new AccountError("The Manthan Cloud address is not a plain host name.", 2);
  const host = t.split("/")[0]!.replace(/\.$/, "").toLowerCase();
  const port = /:(\d+)$/.exec(host);
  const bare = port ? host.slice(0, -port[0].length) : host;
  const dns = /^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]$/;
  const local = bare === "localhost" || /^[\d.]+$/.test(bare) || bare.includes(":") || bare.endsWith(".local");
  if (devBuild() && local) return host;
  if (port) throw new AccountError("The Manthan Cloud address must not carry a port.", 2);
  if (local || !dns.test(bare)) throw new AccountError(`"${bare}" is not a valid Manthan Cloud host name.`, 2);
  const canonical = legacyApiHostReplacement(bare) ?? bare;
  // Release builds send credentials only to Manthan's own API hosts.
  if (!devBuild() && !isTrustedApiHost(canonical)) {
    throw new AccountError(`"${bare}" is not a Manthan Cloud address. Credentials are sent only to ${TRUSTED_API_HOSTS.join(", ")}.`, 2);
  }
  return canonical;
}

function devBuild(): boolean {
  return process.env.MANTHAN_BUILD_KIND !== "release";
}

/** The API origin for a host: https, after the trusted-host check (throws AccountError otherwise). */
export function trustedApiOrigin(h: string): string {
  return normalizeHost(h);
}

function normalizeHost(h: string): string {
  // Test seam (NODE_ENV=test only; dropped from the release binary): a loopback mock API.
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const o = process.env.NODE_ENV === "test" ? (process.env.MANTHAN_TEST_API_ORIGIN || "").trim() : "";
    if (o) return o.replace(/\/+$/, "");
  }
  const host = canonicalApiHost(h);
  const local = devBuild() && (/^(localhost|[\d.]+)(:\d+)?$/.test(host) || host.endsWith(".local"));
  return `${local ? "http" : "https"}://${host}`;
}

/** Ask the API whether this key may register a Mac for this workspace. */
export async function verifyConnection(opts: { apiHost: string; enterpriseId: string; apiKey: string; fetchImpl?: Fetch; timeoutMs?: number }): Promise<void> {
  const url = `${normalizeHost(opts.apiHost)}/v1/enterprise/manthan-node/releases`;
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(url, {
      headers: { authorization: `Bearer ${opts.apiKey}`, "x-enterprise-id": opts.enterpriseId, "x-manthan-update": "signed-v1" },
      // A redirect would carry the key to another address: refused.
      redirect: "error",
      signal: AbortSignal.timeout(opts.timeoutMs ?? 15_000),
    });
  } catch {
    throw new AccountError(`Manthan Cloud (${normalizeHost(opts.apiHost)}) could not be reached. Nothing was saved; check the network and run the same command again.`, EXIT_API_UNREACHABLE);
  }
  if (res.status === 401 || res.status === 403) {
    throw new AccountError("Manthan Cloud did not accept this key for this workspace. Nothing was saved. Create a new key or install code in the console and try again.", EXIT_AUTH_REFUSED);
  }
  if (!res.ok) {
    throw new AccountError(`Manthan Cloud answered ${res.status}. Nothing was saved; try again in a minute.`, EXIT_API_UNREACHABLE);
  }
}

/** The label this Mac shows in Fleet (`node-<hostname>`, as the agent). A label only, never proof. */
export function machineLabel(host: string = hostname()): { machineId: string; machineName: string; os: string; arch: string } {
  const slug = host.trim().toLowerCase().replace(/\.local$/, "").replace(/[^a-z0-9-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
  return { machineId: slug ? `node-${slug}` : "node-mac", machineName: host, os: process.platform, arch: process.arch };
}

/**
 * How long a redemption's idempotency key is kept. The server replays the same answer for the same
 * code and key for the same 15 minutes after it consumed the code (which happens after the client's
 * first send), so the client never retries with a key the server has already forgotten.
 */
export const INSTALL_CODE_RETRY_WINDOW_MS = 15 * 60_000;

/**
 * The retry record (0600, keyed by a hash of the code, never the code). It is removed only after the
 * caller has saved the key and the connection settings (clearInstallCodePending), or when the
 * server says the code is unknown, used or expired; a crash between redemption and saving leaves it,
 * so running the same command again recovers the same credential.
 */
function pendingPath(statePath: string): string {
  return join(dirname(statePath), "install-code-pending.json");
}
function idempotencyKeyFor(code: string, statePath: string | null, now: number): string {
  const tag = createHash("sha256").update(code).digest("hex").slice(0, 24);
  if (statePath) {
    try {
      const p = JSON.parse(readFileSync(pendingPath(statePath), "utf8")) as { tag?: string; key?: string; at?: number };
      if (p.tag === tag && p.key && typeof p.at === "number" && now - p.at < INSTALL_CODE_RETRY_WINDOW_MS) return p.key;
    } catch {
      // no pending redemption
    }
  }
  const key = randomUUID();
  if (statePath) {
    try {
      mkdirSync(dirname(statePath), { recursive: true });
      writeFileSync(pendingPath(statePath), JSON.stringify({ tag, key, at: now }), { mode: 0o600 });
    } catch {
      // best effort: without it a retry simply uses a new key
    }
  }
  return key;
}
export function clearInstallCodePending(statePath: string | null): void {
  if (!statePath) return;
  try {
    rmSync(pendingPath(statePath), { force: true });
  } catch {
    // ignore
  }
}

/**
 * Exchange a single-use install code for the workspace's existing API key (U4). An install code is a
 * one-time way to deliver the same member API key `manthan configure` uses today, without the key
 * appearing in a shell command, history or the console page. Authentication, RBAC and registration
 * are unchanged. The key arrives over HTTPS from a trusted Manthan host (no redirects) and goes
 * straight to storage.
 * Contract (platform API):
 *   POST /v1/enterprise/manthan-node/install-codes/redeem
 *   headers: Idempotency-Key: <uuid>
 *   body: { code, machineId, machineName, os, arch }   (machineId is the Fleet label, not proof)
 *   200 { apiKey, enterpriseId, apiHost? }  (same answer for the same code and Idempotency-Key for
 *        15 minutes)
 *   404 unknown, 410 used or expired, 429 too many attempts.
 * If no answer arrives the request may still have reached the server: the message never says the
 * code is unused, and running the same command again reuses the idempotency key.
 */
export async function redeemInstallCode(opts: {
  apiHost: string;
  code: string;
  fetchImpl?: Fetch;
  timeoutMs?: number;
  statePath?: string | null;
  now?: number;
}): Promise<{ apiKey: string; enterpriseId: string; apiHost: string }> {
  const code = opts.code.trim();
  if (!/^[A-Za-z0-9-]{8,64}$/.test(code)) throw new AccountError("That install code is not valid. Copy it again from the console.", 2);
  const host = normalizeHost(opts.apiHost);
  const statePath = opts.statePath ?? null;
  const idem = idempotencyKeyFor(code, statePath, opts.now ?? Date.now());
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(`${host}/v1/enterprise/manthan-node/install-codes/redeem`, {
      method: "POST",
      headers: { "content-type": "application/json", "idempotency-key": idem, "x-manthan-update": "signed-v1" },
      body: JSON.stringify({ code, ...machineLabel() }),
      redirect: "error",
      signal: AbortSignal.timeout(opts.timeoutMs ?? 20_000),
    });
  } catch {
    throw new AccountError(
      `No answer from Manthan Cloud (${host}). The install code may or may not have been used. Run the same command again within 15 minutes (it is safe to repeat); if it then says the code was used, create a new one in the console.`,
      EXIT_API_UNREACHABLE,
    );
  }
  if (res.status === 404 || res.status === 410) {
    clearInstallCodePending(statePath);
    throw new AccountError("This install code is unknown, already used or expired. Create a new one in the console.", EXIT_AUTH_REFUSED);
  }
  if (res.status === 429) throw new AccountError("Too many install-code attempts. Wait a minute, then run the same command again.", EXIT_API_UNREACHABLE);
  if (!res.ok) throw new AccountError(`Manthan Cloud answered ${res.status} for the install code. Run the same command again in a minute (it is safe to repeat).`, EXIT_API_UNREACHABLE);
  const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
  const apiKey = String(body.apiKey || "").trim();
  const enterpriseId = String(body.enterpriseId || "").trim();
  if (!apiKey || !enterpriseId) throw new AccountError("Manthan Cloud returned an incomplete answer for the install code. Nothing was saved; run the same command again (it is safe to repeat).", EXIT_API_UNREACHABLE);
  // The answer may name the workspace's canonical host; it must pass the same trusted-host check.
  const answered = typeof body.apiHost === "string" && body.apiHost.trim() ? normalizeHost(body.apiHost) : host;
  return { apiKey, enterpriseId, apiHost: answered };
}

/* ------------------------------------------------------------------ terminal */

export type SelectorChoice = "local" | "connect";

export const SELECTOR_OPTIONS: { value: SelectorChoice; label: string; hint: string }[] = [
  { value: "local", label: "Run locally", hint: "The model runs on this Mac. No account needed." },
  { value: "connect", label: "Connect to Manthan Cloud", hint: "Use this Mac with your Manthan workspace." },
];

/** The selector screen for a highlighted row (pure; tested). */
export function renderSelector(selected: number, color = true): string {
  const bold = (s: string) => (color ? `\x1b[1m${s}\x1b[22m` : s);
  const dim = (s: string) => (color ? `\x1b[2m${s}\x1b[22m` : s);
  const rows = SELECTOR_OPTIONS.map((o, i) => {
    const mark = i === selected ? "›" : " ";
    const label = i === selected ? bold(o.label.padEnd(26)) : o.label.padEnd(26);
    return `  ${mark} ${label}${dim(o.hint)}`;
  });
  return [`${bold("Manthan")} ${dim("· private AI on this Mac")}`, "", "  How do you want to run models?", "", ...rows, "", dim("  ↑/↓ to choose, Enter to confirm. Change later with `manthan setup`.")].join("\n");
}

/** Key handling of the selector (pure; tested): returns the new row, or the choice on Enter. */
export function selectorStep(selected: number, key: { name?: string; sequence?: string; ctrl?: boolean }): { selected: number; done?: SelectorChoice | null } {
  const n = SELECTOR_OPTIONS.length;
  if (key.ctrl && key.name === "c") return { selected, done: null };
  if (key.name === "escape" || key.name === "q") return { selected, done: null };
  if (key.name === "up" || key.name === "k") return { selected: (selected + n - 1) % n };
  if (key.name === "down" || key.name === "j" || key.name === "tab") return { selected: (selected + 1) % n };
  if (key.sequence === "1") return { selected: 0, done: SELECTOR_OPTIONS[0]!.value };
  if (key.sequence === "2") return { selected: 1, done: SELECTOR_OPTIONS[1]!.value };
  if (key.name === "return" || key.name === "enter") return { selected, done: SELECTOR_OPTIONS[selected]!.value };
  return { selected };
}

/** True when an interactive question may be asked (both ends are a terminal, not CI, not --yes). */
export function interactiveTerminal(env: NodeJS.ProcessEnv = process.env, yes = false): boolean {
  if (yes || /^(1|true|yes)$/i.test((env.MANTHAN_ASSUME_YES || "").trim()) || (env.CI || "").trim()) return false;
  return Boolean(input.isTTY && output.isTTY);
}

/** The first-run selector. Resolves null when the user cancels (Esc, q, Ctrl-C). */
export function runSelector(): Promise<SelectorChoice | null> {
  return new Promise((resolve) => {
    let selected = 0;
    const lines = renderSelector(0).split("\n").length;
    const draw = (first: boolean) => {
      if (!first) output.write(`\x1b[${lines}F`);
      output.write(`${renderSelector(selected).split("\n").map((l) => `\x1b[2K${l}`).join("\n")}\n`);
    };
    emitKeypressEvents(input);
    const wasRaw = input.isRaw;
    input.setRawMode?.(true);
    input.resume();
    output.write("\x1b[?25l");
    draw(true);
    const onKey = (_: string, key: { name?: string; sequence?: string; ctrl?: boolean }) => {
      const r = selectorStep(selected, key ?? {});
      if (r.selected !== selected) {
        selected = r.selected;
        draw(false);
      }
      if (r.done !== undefined) {
        input.off("keypress", onKey);
        input.setRawMode?.(Boolean(wasRaw));
        input.pause();
        output.write("\x1b[?25h");
        resolve(r.done);
      }
    };
    input.on("keypress", onKey);
  });
}

/** Read a secret from the terminal without echoing it. */
export function readHidden(prompt: string): Promise<string> {
  return new Promise((resolve, reject) => {
    output.write(prompt);
    emitKeypressEvents(input);
    const wasRaw = input.isRaw;
    input.setRawMode?.(true);
    input.resume();
    let value = "";
    const done = (err?: Error) => {
      input.off("keypress", onKey);
      input.setRawMode?.(Boolean(wasRaw));
      input.pause();
      output.write("\n");
      if (err) reject(err);
      else resolve(value);
    };
    const onKey = (ch: string, key: { name?: string; ctrl?: boolean }) => {
      if (key?.ctrl && key.name === "c") return done(new AccountError("Cancelled. Nothing was saved.", 130));
      if (key?.name === "return" || key?.name === "enter") return done();
      if (key?.name === "backspace") value = value.slice(0, -1);
      else if (ch && !key?.ctrl && ch >= " ") value += ch;
    };
    input.on("keypress", onKey);
  });
}

/**
 * Read all of stdin (for `--key-stdin` and unattended installers). `Bun.stdin` reads a pipe and a
 * regular file alike; iterating `process.stdin` read nothing when stdin was a file
 * (`manthan connect --key-stdin < keyfile`, and Bun's Blob stdin on Linux).
 */
export async function readStdinSecret(): Promise<string> {
  return (await Bun.stdin.text()).trim();
}

/* ------------------------------------------------------------------ status */

export type StatusFacts = {
  mode: "local" | "connected";
  savedMode?: SavedModeValue;
  apiHost?: string;
  enterpriseId?: string;
  keyStorage: "keychain" | "file" | "none" | "missing";
  reachable?: "ok" | "refused" | "unreachable";
  version: string;
  updateChannel: string;
  configPath: string;
};

export function formatStatus(f: StatusFacts): string {
  const storage = { keychain: "macOS Keychain", file: "configuration file (0600)", none: "none", missing: "missing (the Keychain item is gone; run `manthan connect`)" }[f.keyStorage];
  const lines = [
    `Mode           ${f.mode === "connected" ? "connected to Manthan Cloud" : "local (the model runs on this Mac)"}${f.savedMode ? "" : f.mode === "local" ? " (default: no choice saved yet)" : ""}`,
  ];
  if (f.apiHost) {
    lines.push(`Workspace      ${f.enterpriseId || "(not set)"} at ${f.apiHost}`);
    lines.push(`Key            ${storage}`);
    if (f.reachable) lines.push(`Connection     ${{ ok: "accepted by Manthan Cloud", refused: "refused (create a new key or install code)", unreachable: "Manthan Cloud not reachable" }[f.reachable]}`);
  } else {
    lines.push("Workspace      not connected (`manthan connect` to connect)");
  }
  lines.push(`Version        ${f.version}`, `Updates        ${f.updateChannel}`, `Settings       ${f.configPath}`);
  return lines.join("\n");
}

/* ------------------------------------------------------------------ next steps (onboarding copy) */

/** Printed after a successful `manthan connect`: what to do next. Pure; tested. */
export function connectedNextSteps(): string {
  return [
    "[manthan] Next: `manthan run` serves a model from this Mac to your workspace (add --no-share to keep it for you),",
    "  or `manthan launch claude` / `manthan launch opencode` starts a coding tool on your workspace models.",
  ].join("\n");
}

/**
 * Printed when a connected `manthan run` starts: how to reach this Mac from another computer, and
 * who it serves. `apiOrigin` is the trusted https origin of the workspace API. Pure; tested.
 */
export function remoteUseLines(opts: { apiOrigin: string; model: string; shared: boolean }): string {
  const who = opts.shared
    ? "[manthan] Shared with your workspace: members whose role allows chat can use this Mac with their own keys (--no-share keeps it for you)."
    : "[manthan] Private: only you can use this Mac (started with --no-share).";
  return [
    who,
    `[manthan] From any computer: ${opts.apiOrigin.replace(/\/+$/, "")}/v1 with a workspace API key, model "${opts.model}@byoc" (keeps the request on your own machines).`,
  ].join("\n");
}

/** Printed by `manthan disconnect`. The key is removed from this Mac only; it stays valid until revoked. */
export const DISCONNECTED_MESSAGE =
  "[manthan] Disconnected: the Manthan Cloud key was removed from this Mac. Models and settings are kept; `manthan connect` connects again.\n" +
  "  The key itself still works until you revoke it under API keys in the Manthan console.";
