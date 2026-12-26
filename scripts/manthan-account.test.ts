/**
 * Unified runtime: credential storage, connection checks, install codes, the first-run selector and
 * `manthan status` (U2-U4). The macOS Keychain is replaced by a fake `security` runner; the real login
 * Keychain is never touched (keychainUsable is false under NODE_ENV=test without MANTHAN_TEST_KEYCHAIN=1).
 */
import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { KEYCHAIN_SERVICE, keychainAccount, keychainStore, keychainUsable, type SecurityRunner } from "../shared/manthan-credentials";
import {
  AccountError,
  apiKeyOf,
  connectedNextSteps,
  DISCONNECTED_MESSAGE,
  formatStatus,
  migrateKeyToKeychain,
  readConfigRecord,
  redeemInstallCode,
  remoteUseLines,
  removeStoredKey,
  renderSelector,
  selectorStep,
  verifyConnection,
  withStoredKey,
  writeConfigRecord,
} from "./manthan-account";

const dirs: string[] = [];
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});
function tmpConfig(): string {
  const d = mkdtempSync(join(tmpdir(), "manthan-account-"));
  dirs.push(d);
  return join(d, "manthan.json");
}

/**
 * A fake `security` tool: one in-memory keychain; records every call (args and stdin). Saves arrive as
 * `security -i` with one `add-generic-password` command on stdin (the real tool's interactive mode).
 */
function fakeSecurity(opts: { storeAs?: (key: string) => string } = {}) {
  const items = new Map<string, string>();
  const calls: { args: string[]; stdin?: string }[] = [];
  const run: SecurityRunner = (args, stdin) => {
    calls.push({ args, stdin });
    if (args[0] === "-i") {
      const m = /^add-generic-password -U -s "([^"]+)" -a "([^"]+)" -w "([^"]+)"\n$/.exec(stdin ?? "");
      if (!m || m[1] !== KEYCHAIN_SERVICE) return { status: 0, stdout: "" }; // interactive mode reports errors in its output, not its status
      items.set(m[2]!, opts.storeAs ? opts.storeAs(m[3]!) : m[3]!);
      return { status: 0, stdout: "" };
    }
    const acct = args[args.indexOf("-a") + 1]!;
    if (args[0] === "find-generic-password") return items.has(acct) ? { status: 0, stdout: `${items.get(acct)}\n` } : { status: 44, stdout: "" };
    if (args[0] === "delete-generic-password") return items.delete(acct) ? { status: 0, stdout: "" } : { status: 44, stdout: "" };
    return { status: 1, stdout: "" };
  };
  return { items, calls, run };
}
const KC = (run: SecurityRunner) => ({ env: { MANTHAN_TEST_KEYCHAIN: "1", NODE_ENV: "test" } as NodeJS.ProcessEnv, platform: "darwin" as NodeJS.Platform, run, exists: () => true });


describe("credential store (Keychain through /usr/bin/security)", () => {
  test("the key travels only on stdin of `security -i` (no password prompt at a terminal); read, update and remove work", () => {
    const f = fakeSecurity();
    const kc = keychainStore("/x/manthan.json", f.run);
    const key = "fake_test-key.0001";
    expect(kc.save(key)).toBe(true);
    expect(kc.read()).toBe(key);
    for (const c of f.calls) expect(c.args.join(" ")).not.toContain(key);
    expect(f.calls[0]!.args).toEqual(["-i"]);
    expect(f.calls[0]!.stdin).toBe(`add-generic-password -U -s "${KEYCHAIN_SERVICE}" -a "${keychainAccount("/x/manthan.json")}" -w "${key}"\n`);
    // Never the old form: `add-generic-password ... -w` reading the secret, which prompts on a terminal.
    expect(f.calls.some((c) => c.args[0] === "add-generic-password")).toBe(false);
    expect(kc.save("sk-secret-2")).toBe(true);
    expect(kc.read()).toBe("sk-secret-2");
    expect(kc.remove()).toBe(true);
    expect(kc.read()).toBeNull();
    expect(kc.remove()).toBe(true); // 44: already gone
  });

  test("a key that could break the command quoting never reaches the tool; it stays in the file", () => {
    for (const bad of ["", "bad\nkey", 'quo"te', "back\\slash", "has space", "tab\tkey", "dollar$(x)"]) {
      const f = fakeSecurity();
      expect({ bad, saved: keychainStore("/x/manthan.json", f.run).save(bad) }).toEqual({ bad, saved: false });
      expect(f.calls).toEqual([]);
    }
  });

  test("a save that does not read back the key removes the item (no typed text left behind) and reports failure", () => {
    const f = fakeSecurity({ storeAs: () => "typed-at-a-prompt" });
    const kc = keychainStore("/x/manthan.json", f.run);
    expect(kc.save("sk-secret-3")).toBe(false);
    expect(f.items.size).toBe(0);
    expect(f.calls.map((c) => c.args[0])).toEqual(["-i", "find-generic-password", "delete-generic-password"]);
  });

  test("one item per settings file; usable only on macOS, not in tests or with MANTHAN_NO_KEYCHAIN", () => {
    expect(keychainAccount("/a/manthan.json")).not.toBe(keychainAccount("/b/manthan.json"));
    expect(keychainUsable({} as NodeJS.ProcessEnv, "linux", () => true)).toBe(false);
    expect(keychainUsable({ MANTHAN_NO_KEYCHAIN: "1" } as NodeJS.ProcessEnv, "darwin", () => true)).toBe(false);
    expect(keychainUsable({ NODE_ENV: "test" } as NodeJS.ProcessEnv, "darwin", () => true)).toBe(false);
    expect(keychainUsable({ NODE_ENV: "test", MANTHAN_TEST_KEYCHAIN: "1" } as NodeJS.ProcessEnv, "darwin", () => true)).toBe(true);
    expect(keychainUsable({} as NodeJS.ProcessEnv, "darwin", () => false)).toBe(false);
  });
});

describe("settings file and key storage", () => {
  test("Keychain available: the file holds no key; unavailable: the 0600 file holds it", () => {
    const f = fakeSecurity();
    const p = tmpConfig();
    const rec = withStoredKey(p, { enterpriseId: "e1", apiHost: "https://api.example", mode: "connected" }, "sk-k1", KC(f.run));
    writeConfigRecord(p, rec);
    const onDisk = readFileSync(p, "utf8");
    expect(onDisk).not.toContain("sk-k1");
    expect(rec.apiKeyStorage).toBe("keychain");
    expect(apiKeyOf(p, readConfigRecord(p), KC(f.run))).toBe("sk-k1");
    expect(statSync(p).mode & 0o777).toBe(0o600);
    const p2 = tmpConfig();
    const rec2 = withStoredKey(p2, { enterpriseId: "e1", apiHost: "h" }, "sk-k2", {});
    expect(rec2.apiKeyStorage).toBe("file");
    expect(rec2.apiKey).toBe("sk-k2");
  });

  test("an older file with a plaintext key moves into the Keychain; nothing else changes", () => {
    const f = fakeSecurity();
    const p = tmpConfig();
    writeFileSync(p, JSON.stringify({ enterpriseId: "e1", apiHost: "https://api.example", apiKey: "sk-old", lastModel: "qwen3.5-9b" }));
    expect(migrateKeyToKeychain(p, KC(f.run))).toBe(true);
    const rec = readConfigRecord(p)!;
    expect(rec.apiKey).toBeUndefined();
    expect(rec.apiKeyStorage).toBe("keychain");
    expect(rec.lastModel).toBe("qwen3.5-9b");
    expect(apiKeyOf(p, rec, KC(f.run))).toBe("sk-old");
    expect(migrateKeyToKeychain(p, KC(f.run))).toBe(false); // already there
  });

  test("removing the key clears the Keychain item and the file copy, keeps the rest", () => {
    const f = fakeSecurity();
    const p = tmpConfig();
    writeConfigRecord(p, withStoredKey(p, { enterpriseId: "e1", apiHost: "api.example.com", lastModel: "m" }, "sk-x", KC(f.run)));
    removeStoredKey(p, KC(f.run));
    const rec = readConfigRecord(p)!;
    expect(rec.apiKeyStorage).toBeUndefined();
    expect(rec.lastModel).toBe("m");
    expect(f.items.size).toBe(0);
  });
});

describe("Manthan Cloud checks", () => {
  const ok = (status: number, body: unknown = {}) => (async () => new Response(JSON.stringify(body), { status })) as unknown as typeof fetch;
  test("verifyConnection: 200 passes, 401/403 is exit 77, network failure is exit 69; the key goes in a header only", async () => {
    let seen: Request | undefined;
    const f = (async (url: string, init: RequestInit) => {
      seen = new Request(url, init);
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;
    await verifyConnection({ apiHost: "api.example", enterpriseId: "e1", apiKey: "sk-1", fetchImpl: f });
    expect(seen!.url).toBe("https://api.example/v1/enterprise/manthan-node/releases");
    expect(seen!.headers.get("authorization")).toBe("Bearer sk-1");
    await expect(verifyConnection({ apiHost: "api.example.com", enterpriseId: "e", apiKey: "k", fetchImpl: ok(401) })).rejects.toMatchObject({ exitCode: 77 });
    await expect(verifyConnection({ apiHost: "api.example.com", enterpriseId: "e", apiKey: "k", fetchImpl: ok(403) })).rejects.toMatchObject({ exitCode: 77 });
    const down = (async () => {
      throw new Error("ECONNREFUSED");
    }) as unknown as typeof fetch;
    await expect(verifyConnection({ apiHost: "api.example.com", enterpriseId: "e", apiKey: "k", fetchImpl: down })).rejects.toMatchObject({ exitCode: 69 });
  });

  test("redeemInstallCode: a valid code returns the key; used/expired is exit 77; a malformed code never leaves the Mac", async () => {
    const r = await redeemInstallCode({ apiHost: "api.example", code: "ABCD-EFGH-1234", fetchImpl: ok(200, { apiKey: "sk-9", enterpriseId: "e9" }) });
    expect(r).toEqual({ apiKey: "sk-9", enterpriseId: "e9", apiHost: "https://api.example" });
    await expect(redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-1234", fetchImpl: ok(410) })).rejects.toMatchObject({ exitCode: 77 });
    let called = false;
    const spy = (async () => {
      called = true;
      return new Response("{}");
    }) as unknown as typeof fetch;
    await expect(redeemInstallCode({ apiHost: "api.example.com", code: "x y", fetchImpl: spy })).rejects.toBeInstanceOf(AccountError);
    expect(called).toBe(false);
    await expect(redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-1234", fetchImpl: ok(200, { apiKey: "" }) })).rejects.toMatchObject({ exitCode: 69 });
  });
});

describe("first-run selector and status", () => {
  test("arrows move, Enter chooses, 1/2 choose directly, Esc and Ctrl-C cancel", () => {
    expect(selectorStep(0, { name: "down" })).toEqual({ selected: 1 });
    expect(selectorStep(1, { name: "down" })).toEqual({ selected: 0 });
    expect(selectorStep(0, { name: "up" })).toEqual({ selected: 1 });
    expect(selectorStep(1, { name: "return" })).toEqual({ selected: 1, done: "connect" });
    expect(selectorStep(1, { sequence: "1" })).toEqual({ selected: 0, done: "local" });
    expect(selectorStep(0, { name: "escape" }).done).toBeNull();
    expect(selectorStep(0, { name: "c", ctrl: true }).done).toBeNull();
    const screen = renderSelector(0, false);
    expect(screen).toContain("› Run locally");
    expect(screen).toContain("Connect to Manthan Cloud");
    expect(screen).toContain("No account needed.");
  });

  test("status names the mode, workspace and where the key is, never the key", () => {
    const s = formatStatus({ mode: "connected", savedMode: "connected", apiHost: "https://api.example", enterpriseId: "e1", keyStorage: "keychain", reachable: "ok", version: "0.2.0", updateChannel: "signed releases", configPath: "/x/manthan.json" });
    expect(s).toContain("connected to Manthan Cloud");
    expect(s).toContain("e1 at https://api.example");
    expect(s).toContain("macOS Keychain");
    const l = formatStatus({ mode: "local", keyStorage: "none", version: "0.2.0", updateChannel: "signed releases", configPath: "/x" });
    expect(l).toContain("local (the model runs on this Mac) (default: no choice saved yet)");
    expect(l).toContain("not connected");
  });
});

describe("hardening: hosts, redirects, interrupted redemption, machine binding", () => {
  test("canonicalApiHost: release builds accept only an https DNS name; development builds may use a local API", async () => {
    const { canonicalApiHost } = await import("./manthan-account");
    const saved = process.env.MANTHAN_BUILD_KIND;
    try {
      process.env.MANTHAN_BUILD_KIND = "release";
      const { DEFAULT_API_HOST } = await import("../apps/agent/src/connect/defaults");
      expect(canonicalApiHost(`${DEFAULT_API_HOST.toUpperCase()}.`)).toBe(DEFAULT_API_HOST);
      expect(canonicalApiHost(`https://${DEFAULT_API_HOST}/v1`)).toBe(DEFAULT_API_HOST);
      expect(canonicalApiHost(["api", "manthan", "cloud"].join("."))).toBe(DEFAULT_API_HOST); // retired host, older settings
      // HTTPS and a valid DNS name are not enough: only Manthan's own API hosts get a credential.
      for (const bad of ["api.example.com", "https://api.example.com/v1", `${DEFAULT_API_HOST}.example.com`, `evil-${DEFAULT_API_HOST}`, `http://${DEFAULT_API_HOST}`, `${DEFAULT_API_HOST}:8443`, `user@${DEFAULT_API_HOST}`, "127.0.0.1", "localhost", "203.0.113.5", "intranet", "[::1]"]) {
        expect(() => canonicalApiHost(bad), bad).toThrow();
      }
      delete process.env.MANTHAN_BUILD_KIND;
      expect(canonicalApiHost("127.0.0.1:3000")).toBe("127.0.0.1:3000");
      expect(canonicalApiHost("http://localhost")).toBe("localhost");
    } finally {
      if (saved === undefined) delete process.env.MANTHAN_BUILD_KIND;
      else process.env.MANTHAN_BUILD_KIND = saved;
    }
  });

  test("credentialed requests refuse redirects; redemption sends the code, the Fleet label and an idempotency key", async () => {
    const { redeemInstallCode, verifyConnection, machineLabel } = await import("./manthan-account");
    const inits: RequestInit[] = [];
    const f = (async (_u: string, init: RequestInit) => {
      inits.push(init);
      return Response.json({ apiKey: "k", enterpriseId: "e" });
    }) as unknown as typeof fetch;
    await verifyConnection({ apiHost: "api.example.com", enterpriseId: "e", apiKey: "k", fetchImpl: f });
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: f });
    expect(inits.every((i) => i.redirect === "error")).toBe(true);
    expect((inits[0]!.headers as Record<string, string>)["x-manthan-update"]).toBe("signed-v1");
    const body = JSON.parse(String(inits[1]!.body));
    expect(body).toEqual({ code: "ABCD-EFGH-JKLM", ...machineLabel() });
    expect((inits[1]!.headers as Record<string, string>)["idempotency-key"]).toMatch(/^[0-9a-f-]{36}$/);
  });

  test("no answer: the message never claims the code is unused, and the same command reuses the idempotency key", async () => {
    const { redeemInstallCode } = await import("./manthan-account");
    const p = tmpConfig();
    const keys: string[] = [];
    const lost = (async (_u: string, init: RequestInit) => {
      keys.push((init.headers as Record<string, string>)["idempotency-key"]!);
      throw new Error("socket hang up");
    }) as unknown as typeof fetch;
    const err = await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: lost, statePath: p, now: 1_000 }).catch((e) => e);
    expect(err).toBeInstanceOf(AccountError);
    expect(err.exitCode).toBe(69);
    expect(err.message).toContain("may or may not have been used");
    expect(err.message).not.toMatch(/was not used|still unused/);
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: lost, statePath: p, now: 60_000 }).catch(() => {});
    expect(keys[1]).toBe(keys[0]); // same key on the retry
    const ok = (async (_u: string, init: RequestInit) => {
      keys.push((init.headers as Record<string, string>)["idempotency-key"]!);
      return Response.json({ apiKey: "k2", enterpriseId: "e2" });
    }) as unknown as typeof fetch;
    const r = await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: ok, statePath: p, now: 120_000 });
    expect(r.apiKey).toBe("k2");
    expect(keys[2]).toBe(keys[0]);
    // Success alone does not drop the retry record (the settings may not be saved yet): a crash here
    // and the same command again still sends the same key.
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: ok, statePath: p, now: 130_000 });
    expect(keys[3]).toBe(keys[0]);
    // Only after the caller saved everything (clearInstallCodePending) does a new attempt get a new key.
    const { clearInstallCodePending, INSTALL_CODE_RETRY_WINDOW_MS } = await import("./manthan-account");
    clearInstallCodePending(p);
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: ok, statePath: p, now: 140_000 });
    expect(keys[4]).not.toBe(keys[0]);
    // The window: the same key until 15 minutes after the first send, a new one after.
    expect(INSTALL_CODE_RETRY_WINDOW_MS).toBe(15 * 60_000);
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: ok, statePath: p, now: 140_000 + INSTALL_CODE_RETRY_WINDOW_MS - 1 });
    expect(keys[5]).toBe(keys[4]);
    await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: ok, statePath: p, now: 140_000 + INSTALL_CODE_RETRY_WINDOW_MS });
    expect(keys[6]).not.toBe(keys[4]);
    const r429 = await redeemInstallCode({ apiHost: "api.example.com", code: "ABCD-EFGH-JKLM", fetchImpl: (async () => new Response("", { status: 429 })) as unknown as typeof fetch }).catch((e) => e);
    expect(r429.message).toContain("Too many");
  });
});

describe("connected start: the key is not in the environment children inherit", () => {
  test("applyConfigToEnv sets the credential marker and removes any key from process.env", async () => {
    const { applyConfigToEnv, CONFIG_PATH } = await import("./manthan-node");
    const keep = { ...process.env };
    try {
      process.env.MACHINE_TOKEN = "stale-token";
      process.env.MANTHAN_API_KEY = "stale-key";
      applyConfigToEnv({ enterpriseId: "e1", apiHost: "api.example.com", apiKey: "mk_secret_live" }, "gemma-4-e4b", false);
      expect(process.env.MACHINE_TOKEN).toBeUndefined();
      expect(process.env.MANTHAN_API_KEY).toBeUndefined();
      expect(process.env.MANTHAN_CREDENTIAL_FROM).toBe("config");
      expect(process.env.MANTHAN_CONFIG).toBe(CONFIG_PATH);
      expect(Object.values(process.env)).not.toContain("mk_secret_live");
    } finally {
      for (const k of Object.keys(process.env)) if (!(k in keep)) delete process.env[k];
      Object.assign(process.env, keep);
    }
  });
});

describe("onboarding lines (personal AI cloud)", () => {
  test("after connect: the next steps name run, --no-share and launch", () => {
    const t = connectedNextSteps();
    expect(t).toContain("`manthan run`");
    expect(t).toContain("--no-share");
    expect(t).toContain("manthan launch claude");
    expect(t).not.toMatch(/\u2014|\u2013/);
  });

  test("a connected run says who it serves and how to call it from another computer", () => {
    const shared = remoteUseLines({ apiOrigin: "https://api.example.test/", model: "qwen3.5-9b", shared: true });
    expect(shared).toContain("Shared with your workspace");
    expect(shared).toContain("--no-share keeps it for you");
    expect(shared).toContain("https://api.example.test/v1 with a workspace API key");
    expect(shared).toContain('model "qwen3.5-9b@byoc"');
    const priv = remoteUseLines({ apiOrigin: "https://api.example.test", model: "qwen3.5-9b", shared: false });
    expect(priv).toContain("Private: only you can use this Mac");
    expect(priv).not.toContain("Shared with your workspace");
    for (const s of [shared, priv]) {
      expect(s).not.toMatch(/\u2014|\u2013/);
      // No internal word for the organisation in customer output.
      expect(s).not.toMatch(/enterprise/i);
    }
  });

  test("disconnect says the key stays valid until revoked in the console", () => {
    expect(DISCONNECTED_MESSAGE).toContain("Models and settings are kept");
    expect(DISCONNECTED_MESSAGE).toContain("still works until you revoke it under API keys");
  });
});
