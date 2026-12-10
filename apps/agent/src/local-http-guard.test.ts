import { afterAll, describe, expect, test } from "bun:test";
import { chmodSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  LOCAL_DEFAULT_PORT,
  LOCAL_MAX_BODY_BYTES,
  checkLocalRequest,
  constantTimeEqual,
  ensureLocalApiKeyFile,
  isLoopbackHost,
  presentedApiKey,
  resolveBind,
  type LocalGuardConfig,
} from "./local-http-guard";

const PORT = 11500;
const loopback: LocalGuardConfig = { port: PORT };
const json = { "content-type": "application/json" };

type Row = {
  name: string;
  method?: string;
  headers: Record<string, string | string[] | undefined>;
  cfg?: LocalGuardConfig;
  /** 200 means accepted. */
  status: number;
  code?: string;
};

const rows: Row[] = [
  // Host allowlist (DNS rebinding)
  { name: "127.0.0.1 with port", headers: { host: `127.0.0.1:${PORT}` }, status: 200 },
  { name: "localhost with port", headers: { host: `localhost:${PORT}` }, status: 200 },
  { name: "IPv6 loopback in brackets", headers: { host: `[::1]:${PORT}` }, status: 200 },
  { name: "uppercase host", headers: { host: `LOCALHOST:${PORT}` }, status: 200 },
  { name: "header name in another case", headers: { Host: `127.0.0.1:${PORT}` }, status: 200 },
  { name: "missing Host", headers: {}, status: 403, code: "host_not_allowed" },
  { name: "empty Host", headers: { host: "" }, status: 403, code: "host_not_allowed" },
  { name: "right name, no port", headers: { host: "127.0.0.1" }, status: 403, code: "host_not_allowed" },
  { name: "right name, wrong port", headers: { host: "127.0.0.1:8080" }, status: 403, code: "host_not_allowed" },
  { name: "rebinding hostname", headers: { host: `evil.example.com:${PORT}` }, status: 403, code: "host_not_allowed" },
  { name: "rebinding hostname that embeds a loopback name", headers: { host: `127.0.0.1.evil.example.com:${PORT}` }, status: 403, code: "host_not_allowed" },
  { name: "userinfo trick", headers: { host: `127.0.0.1:${PORT}@evil.example.com` }, status: 403, code: "host_not_allowed" },
  { name: "unbracketed IPv6", headers: { host: `::1:${PORT}` }, status: 403, code: "host_not_allowed" },
  { name: "LAN address (documentation range) when bound to loopback", headers: { host: `192.0.2.20:${PORT}` }, status: 403, code: "host_not_allowed" },
  {
    name: "configured remote host with key",
    headers: { host: `192.0.2.20:${PORT}`, authorization: "Bearer k1" },
    cfg: { port: PORT, host: "192.0.2.20", apiKey: "k1" },
    status: 200,
  },
  {
    name: "loopback name still works on a remote bind",
    headers: { host: `127.0.0.1:${PORT}`, "x-api-key": "k1" },
    cfg: { port: PORT, host: "0.0.0.0", apiKey: "k1" },
    status: 200,
  },
  {
    name: "wildcard bind does not make every Host acceptable",
    headers: { host: `evil.example.com:${PORT}`, "x-api-key": "k1" },
    cfg: { port: PORT, host: "0.0.0.0", apiKey: "k1" },
    status: 403,
    code: "host_not_allowed",
  },

  // Browser requests
  { name: "Origin from a web page", headers: { host: `127.0.0.1:${PORT}`, origin: "https://evil.example.com" }, status: 403, code: "origin_not_allowed" },
  { name: "Origin null", headers: { host: `127.0.0.1:${PORT}`, origin: "null" }, status: 403, code: "origin_not_allowed" },
  { name: "Origin of the server itself is still a browser", headers: { host: `127.0.0.1:${PORT}`, origin: `http://127.0.0.1:${PORT}` }, status: 403, code: "origin_not_allowed" },
  {
    name: "allowlisted Origin",
    headers: { host: `127.0.0.1:${PORT}`, origin: "http://localhost:5173" },
    cfg: { port: PORT, corsOrigins: ["http://localhost:5173/"] },
    status: 200,
  },
  {
    name: "allowlisted Origin, cross-site",
    headers: { host: `127.0.0.1:${PORT}`, origin: "HTTP://LOCALHOST:5173", "sec-fetch-site": "cross-site" },
    cfg: { port: PORT, corsOrigins: ["http://localhost:5173"] },
    status: 200,
  },
  {
    name: "Origin not on a non-empty allowlist",
    headers: { host: `127.0.0.1:${PORT}`, origin: "http://localhost:9999" },
    cfg: { port: PORT, corsOrigins: ["http://localhost:5173"] },
    status: 403,
    code: "origin_not_allowed",
  },
  { name: "Sec-Fetch-Site cross-site without Origin", headers: { host: `127.0.0.1:${PORT}`, "sec-fetch-site": "cross-site" }, status: 403, code: "cross_site_request" },
  { name: "Sec-Fetch-Site none (typed address, curl)", headers: { host: `127.0.0.1:${PORT}`, "sec-fetch-site": "none" }, status: 200 },
  { name: "OPTIONS preflight", method: "OPTIONS", headers: { host: `127.0.0.1:${PORT}`, origin: "http://localhost:5173", "access-control-request-method": "POST" }, status: 403, code: "method_not_allowed" },
  { name: "OPTIONS even from an allowlisted origin", method: "OPTIONS", headers: { host: `127.0.0.1:${PORT}`, origin: "http://localhost:5173" }, cfg: { port: PORT, corsOrigins: ["http://localhost:5173"] }, status: 403, code: "method_not_allowed" },

  // Content type on POST
  { name: "POST json", method: "POST", headers: { host: `127.0.0.1:${PORT}`, ...json }, status: 200 },
  { name: "POST json with charset", method: "POST", headers: { host: `127.0.0.1:${PORT}`, "content-type": "Application/JSON; charset=utf-8" }, status: 200 },
  { name: "POST text/plain (simple request)", method: "POST", headers: { host: `127.0.0.1:${PORT}`, "content-type": "text/plain" }, status: 415, code: "unsupported_media_type" },
  { name: "POST form", method: "POST", headers: { host: `127.0.0.1:${PORT}`, "content-type": "application/x-www-form-urlencoded" }, status: 415, code: "unsupported_media_type" },
  { name: "POST without content type", method: "POST", headers: { host: `127.0.0.1:${PORT}` }, status: 415, code: "unsupported_media_type" },
  { name: "HEAD needs no content type", method: "HEAD", headers: { host: `127.0.0.1:${PORT}` }, status: 200 },

  // Body size
  { name: "POST at the cap", method: "POST", headers: { host: `127.0.0.1:${PORT}`, ...json, "content-length": String(LOCAL_MAX_BODY_BYTES) }, status: 200 },
  { name: "POST over the cap", method: "POST", headers: { host: `127.0.0.1:${PORT}`, ...json, "content-length": String(LOCAL_MAX_BODY_BYTES + 1) }, status: 413, code: "request_too_large" },
  { name: "POST with a junk length", method: "POST", headers: { host: `127.0.0.1:${PORT}`, ...json, "content-length": "lots" }, status: 413, code: "request_too_large" },

  // Key
  { name: "no key configured: no credential", headers: { host: `127.0.0.1:${PORT}` }, status: 200 },
  { name: "no key configured: placeholder bearer", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer local" }, status: 200 },
  { name: "no key configured: placeholder x-api-key", headers: { host: `127.0.0.1:${PORT}`, "x-api-key": "anything" }, status: 200 },
  { name: "key configured: bearer match", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 200 },
  { name: "key configured: lowercase scheme", headers: { host: `127.0.0.1:${PORT}`, authorization: "bearer s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 200 },
  { name: "key configured: x-api-key match", headers: { host: `127.0.0.1:${PORT}`, "x-api-key": "s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 200 },
  { name: "key configured: mismatch", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer s3creT" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 401, code: "invalid_api_key" },
  { name: "key configured: prefix of the key", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer s3c" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 401, code: "invalid_api_key" },
  { name: "key configured: missing", headers: { host: `127.0.0.1:${PORT}` }, cfg: { port: PORT, apiKey: "s3cret" }, status: 401, code: "invalid_api_key" },
  { name: "key configured: wrong scheme", headers: { host: `127.0.0.1:${PORT}`, authorization: "Basic s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 401, code: "invalid_api_key" },
  { name: "key configured: bad bearer is not rescued by a good x-api-key", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer nope", "x-api-key": "s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 401, code: "invalid_api_key" },
  { name: "remote bind with no key refuses everything", headers: { host: `127.0.0.1:${PORT}` }, cfg: { port: PORT, host: "0.0.0.0" }, status: 403, code: "server_misconfigured" },
  // Order: a browser request is refused before its key is looked at.
  { name: "bad origin with a valid key", headers: { host: `127.0.0.1:${PORT}`, origin: "https://evil.example.com", authorization: "Bearer s3cret" }, cfg: { port: PORT, apiKey: "s3cret" }, status: 403, code: "origin_not_allowed" },
];

describe("checkLocalRequest", () => {
  for (const row of rows) {
    test(row.name, () => {
      const res = checkLocalRequest({ method: row.method ?? "GET", headers: row.headers }, row.cfg ?? loopback);
      if (row.status === 200) {
        expect(res).toEqual({ ok: true });
        return;
      }
      expect(res.ok).toBe(false);
      if (res.ok) return;
      expect(res.status).toBe(row.status);
      expect(res.code).toBe(row.code as typeof res.code);
      expect(res.body.error.code).toBe(res.code);
      expect(res.body.error.message.length).toBeGreaterThan(0);
    });
  }

  test("accepts a Fetch Request", () => {
    const ok = new Request(`http://127.0.0.1:${PORT}/v1/models`, { headers: { host: `127.0.0.1:${PORT}` } });
    expect(checkLocalRequest(ok, loopback)).toEqual({ ok: true });
    const bad = new Request(`http://127.0.0.1:${PORT}/v1/models`, {
      headers: { host: `127.0.0.1:${PORT}`, origin: "https://evil.example.com" },
    });
    expect(checkLocalRequest(bad, loopback).ok).toBe(false);
  });

  test("a refusal never echoes the configured key or the presented one", () => {
    const res = checkLocalRequest(
      { method: "GET", headers: { host: `127.0.0.1:${PORT}`, authorization: "Bearer presented-value" } },
      { port: PORT, apiKey: "configured-value" },
    );
    const text = JSON.stringify(res);
    expect(text).not.toContain("configured-value");
    expect(text).not.toContain("presented-value");
  });
});

describe("helpers", () => {
  test("isLoopbackHost", () => {
    for (const h of ["127.0.0.1", "127.1.2.3", "localhost", "LOCALHOST", "::1", "[::1]"]) {
      expect(isLoopbackHost(h)).toBe(true);
    }
    for (const h of ["0.0.0.0", "::", "192.0.2.2", "198.51.100.1", "example.com", "127.0.0.1.example.com", "127.0.0.256", ""]) {
      expect(isLoopbackHost(h)).toBe(false);
    }
  });

  test("constantTimeEqual", () => {
    expect(constantTimeEqual("abc", "abc")).toBe(true);
    expect(constantTimeEqual("abc", "abd")).toBe(false);
    expect(constantTimeEqual("abc", "abcd")).toBe(false);
    expect(constantTimeEqual("", "")).toBe(true);
  });

  test("presentedApiKey prefers the bearer token", () => {
    expect(presentedApiKey({ method: "GET", headers: { authorization: "Bearer a", "x-api-key": "b" } })).toBe("a");
    expect(presentedApiKey({ method: "GET", headers: { "X-Api-Key": ["b", "c"] } })).toBe("b");
    expect(presentedApiKey({ method: "GET", headers: {} })).toBeNull();
  });
});

describe("resolveBind", () => {
  test("defaults to loopback on the default port", () => {
    expect(resolveBind()).toEqual({ ok: true, hostname: "127.0.0.1", port: LOCAL_DEFAULT_PORT, remote: false });
  });

  test("loopback names are accepted without a flag or a key", () => {
    expect(resolveBind({ host: "localhost", port: 9000 })).toEqual({ ok: true, hostname: "127.0.0.1", port: 9000, remote: false });
    expect(resolveBind({ host: "[::1]" })).toEqual({ ok: true, hostname: "::1", port: LOCAL_DEFAULT_PORT, remote: false });
    expect(resolveBind({ host: "127.0.0.1", allowRemote: true })).toMatchObject({ ok: true, remote: false });
  });

  const refused: Array<[string, Parameters<typeof resolveBind>[0]]> = [
    ["wildcard, no flag", { host: "0.0.0.0" }],
    ["wildcard, key but no flag", { host: "0.0.0.0", apiKey: "k" }],
    ["wildcard, flag but no key", { host: "0.0.0.0", allowRemote: true }],
    ["wildcard, flag and a blank key", { host: "0.0.0.0", allowRemote: true, apiKey: "  " }],
    ["LAN address, no flag", { host: "192.0.2.20" }],
    ["IPv6 wildcard, no flag", { host: "::" }],
    ["port out of range", { port: 70000 }],
    ["port zero", { port: 0 }],
    ["port not a number", { port: Number.NaN }],
  ];
  for (const [name, opts] of refused) {
    test(`refused with exit code 2: ${name}`, () => {
      const res = resolveBind(opts);
      expect(res.ok).toBe(false);
      if (res.ok) return;
      expect(res.exitCode).toBe(2);
      expect(res.message.length).toBeGreaterThan(0);
    });
  }

  test("a remote host needs the flag AND a key", () => {
    expect(resolveBind({ host: "0.0.0.0", allowRemote: true, apiKey: "k" })).toEqual({
      ok: true,
      hostname: "0.0.0.0",
      port: LOCAL_DEFAULT_PORT,
      remote: true,
    });
  });
});

describe("ensureLocalApiKeyFile", () => {
  const dir = mkdtempSync(join(tmpdir(), "manthan-local-key-"));
  afterAll(() => rmSync(dir, { recursive: true, force: true }));
  const mode = (p: string) => statSync(p).mode & 0o777;

  test("creates a random key readable by the owner only", () => {
    const path = join(dir, "nested", "local-api-key");
    const made = ensureLocalApiKeyFile(path);
    expect(made.created).toBe(true);
    expect(made.path).toBe(path);
    expect(made.key.length).toBeGreaterThanOrEqual(40);
    expect(mode(path)).toBe(0o600);
    expect(readFileSync(path, "utf8").trim()).toBe(made.key);

    const again = ensureLocalApiKeyFile(path);
    expect(again.created).toBe(false);
    expect(again.key).toBe(made.key);

    const other = ensureLocalApiKeyFile(join(dir, "other-key"));
    expect(other.key).not.toBe(made.key);
  });

  test("tightens an existing file and keeps its key", () => {
    const path = join(dir, "loose-key");
    writeFileSync(path, "existing-key\n");
    chmodSync(path, 0o644);
    const res = ensureLocalApiKeyFile(path);
    expect(res).toEqual({ key: "existing-key", created: false, path });
    expect(mode(path)).toBe(0o600);
  });

  test("an empty file gets a new key, still 0600", () => {
    const path = join(dir, "empty-key");
    writeFileSync(path, "\n");
    chmodSync(path, 0o666);
    const res = ensureLocalApiKeyFile(path);
    expect(res.created).toBe(true);
    expect(res.key.length).toBeGreaterThanOrEqual(40);
    expect(mode(path)).toBe(0o600);
  });
});
