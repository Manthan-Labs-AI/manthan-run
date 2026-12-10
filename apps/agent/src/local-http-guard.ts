/**
 * Request guard for the local API server. Pure: no sockets, no global state.
 *
 * The local server speaks to coding clients on this machine. A web page open in a browser on the
 * same machine can also reach 127.0.0.1, so every request is checked before it is routed:
 *
 * 1. Bind: loopback only, unless remote access was asked for explicitly and a key exists
 *    (`resolveBind`).
 * 2. Key: when a key is configured, `Authorization: Bearer` or `x-api-key` must match it,
 *    compared in constant time. On loopback with no key configured any credential, or none, is
 *    accepted (clients insist on sending a placeholder).
 * 3. Host: the Host header must name this server (`127.0.0.1:<port>`, `localhost:<port>`,
 *    `[::1]:<port>`, plus the configured host when remote). A page that rebinds its own DNS name
 *    to 127.0.0.1 still sends its own name in Host, and is refused.
 * 4. Browsers: any request with an `Origin` header is refused unless the origin is on the
 *    configured allowlist; `OPTIONS` is refused, so no preflight ever succeeds;
 *    `Sec-Fetch-Site: cross-site` is refused; POST must be `application/json`, which a
 *    cross-site form or a no-preflight fetch cannot send.
 * 5. Size: a declared body over the cap (16 MiB) is refused with 413. The server also sets the
 *    same cap as its `maxRequestBodySize`, which covers bodies sent without a length.
 */
import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

export const LOCAL_DEFAULT_HOST = "127.0.0.1";
export const LOCAL_DEFAULT_PORT = 11500;
/** Same cap as the connected service's request body limit. */
export const LOCAL_MAX_BODY_BYTES = 16 * 1024 * 1024;

export interface LocalGuardConfig {
  /** The port the server listens on. */
  port: number;
  /** The host the server is bound to. Default 127.0.0.1. */
  host?: string;
  /** The API key, when one is required. */
  apiKey?: string | null;
  /** Origins a browser page may call from, e.g. "http://localhost:5173". Default: none. */
  corsOrigins?: string[];
  /** Body cap in bytes. Default 16 MiB. */
  maxBodyBytes?: number;
}

/** The request fields the guard reads. A Fetch `Request` fits, and so does a plain object. */
export interface LocalGuardRequest {
  method: string;
  headers: Headers | Record<string, string | string[] | undefined>;
}

export type LocalGuardCode =
  | "method_not_allowed"
  | "host_not_allowed"
  | "origin_not_allowed"
  | "cross_site_request"
  | "invalid_api_key"
  | "unsupported_media_type"
  | "request_too_large"
  | "server_misconfigured";

export type LocalGuardRefusal = {
  ok: false;
  status: number;
  code: LocalGuardCode;
  /** OpenAI-shaped error body. The Anthropic routes re-wrap `error.message` in their own shape. */
  body: { error: { message: string; type: string; code: LocalGuardCode } };
};

export type LocalGuardResult = { ok: true } | LocalGuardRefusal;

function refuse(status: number, code: LocalGuardCode, message: string): LocalGuardRefusal {
  const type =
    status === 401 ? "authentication_error" : status === 403 ? "permission_error" : "invalid_request_error";
  return { ok: false, status, code, body: { error: { message, type, code } } };
}

function header(req: LocalGuardRequest, name: string): string | undefined {
  const h = req.headers;
  if (typeof (h as Headers).get === "function") {
    const v = (h as Headers).get(name);
    return v == null ? undefined : v;
  }
  const rec = h as Record<string, string | string[] | undefined>;
  const lower = name.toLowerCase();
  for (const key of Object.keys(rec)) {
    if (key.toLowerCase() !== lower) continue;
    const v = rec[key];
    if (Array.isArray(v)) return v.length ? v[0] : undefined;
    return v;
  }
  return undefined;
}

/** True for a name or address that only this machine can reach. */
export function isLoopbackHost(host: string): boolean {
  const h = host.trim().toLowerCase().replace(/^\[|\]$/g, "");
  if (h === "localhost" || h === "::1" || h === "0:0:0:0:0:0:0:1") return true;
  const m = /^127\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
  return !!m && m.slice(1).every((o) => Number(o) <= 255);
}

/** `host:port` with an IPv6 literal in brackets, lowercased. */
function hostPort(host: string, port: number): string {
  const h = host.trim().toLowerCase().replace(/^\[|\]$/g, "");
  return `${h.includes(":") ? `[${h}]` : h}:${port}`;
}

/** The Host header values this server answers to. */
export function allowedHostHeaders(cfg: LocalGuardConfig): Set<string> {
  const out = new Set<string>();
  for (const h of ["127.0.0.1", "localhost", "::1"]) out.add(hostPort(h, cfg.port));
  const bound = (cfg.host || LOCAL_DEFAULT_HOST).trim();
  // A wildcard bind is not a name a client can address; it adds nothing.
  if (bound && bound !== "0.0.0.0" && bound !== "::" && bound !== "[::]") {
    out.add(hostPort(bound, cfg.port));
  }
  return out;
}

function normalizeOrigin(origin: string): string {
  return origin.trim().toLowerCase().replace(/\/+$/, "");
}

/** Constant-time string equality. Hashing first makes the comparison length independent. */
export function constantTimeEqual(a: string, b: string): boolean {
  const ha = createHash("sha256").update(a, "utf8").digest();
  const hb = createHash("sha256").update(b, "utf8").digest();
  return timingSafeEqual(ha, hb);
}

/** The credential a client presented: `Authorization: Bearer <key>` first, then `x-api-key`. */
export function presentedApiKey(req: LocalGuardRequest): string | null {
  const auth = header(req, "authorization");
  if (auth) {
    const m = /^bearer\s+(.+)$/i.exec(auth.trim());
    if (m && m[1]!.trim()) return m[1]!.trim();
  }
  const key = header(req, "x-api-key");
  return key && key.trim() ? key.trim() : null;
}

export function checkLocalRequest(req: LocalGuardRequest, cfg: LocalGuardConfig): LocalGuardResult {
  const method = (req.method || "").toUpperCase();
  const boundHost = (cfg.host || LOCAL_DEFAULT_HOST).trim();
  const apiKey = cfg.apiKey && cfg.apiKey.trim() ? cfg.apiKey.trim() : null;

  // A server reachable from other machines with no key must not answer at all.
  if (!isLoopbackHost(boundHost) && !apiKey) {
    return refuse(403, "server_misconfigured", "This server is reachable from other machines but has no API key.");
  }

  if (method === "OPTIONS") {
    return refuse(403, "method_not_allowed", "Cross-origin preflight requests are not accepted.");
  }

  const host = header(req, "host");
  if (!host || !allowedHostHeaders(cfg).has(host.trim().toLowerCase())) {
    return refuse(403, "host_not_allowed", "The Host header does not name this local server.");
  }

  const origin = header(req, "origin");
  const allowedOrigins = new Set((cfg.corsOrigins || []).map(normalizeOrigin).filter(Boolean));
  const originAllowed = origin != null && allowedOrigins.has(normalizeOrigin(origin));
  if (origin != null && !originAllowed) {
    return refuse(403, "origin_not_allowed", "Requests from a web page are not accepted from this origin.");
  }
  const fetchSite = (header(req, "sec-fetch-site") || "").trim().toLowerCase();
  if (fetchSite === "cross-site" && !originAllowed) {
    return refuse(403, "cross_site_request", "Cross-site requests are not accepted.");
  }

  if (apiKey) {
    const presented = presentedApiKey(req);
    if (!presented || !constantTimeEqual(presented, apiKey)) {
      return refuse(401, "invalid_api_key", "Invalid or missing API key.");
    }
  }

  if (method === "POST") {
    const type = (header(req, "content-type") || "").split(";")[0]!.trim().toLowerCase();
    if (type !== "application/json") {
      return refuse(415, "unsupported_media_type", "POST requests must use Content-Type: application/json.");
    }
    const declared = header(req, "content-length");
    const cap = cfg.maxBodyBytes ?? LOCAL_MAX_BODY_BYTES;
    if (declared != null && declared.trim() !== "") {
      const n = Number(declared);
      if (!Number.isFinite(n) || n < 0 || n > cap) {
        return refuse(413, "request_too_large", `The request body exceeds ${cap} bytes.`);
      }
    }
  }

  return { ok: true };
}

export interface ResolveBindOptions {
  /** `--host`. Default 127.0.0.1. */
  host?: string | null;
  /** `--port`. Default 11500. */
  port?: number | null;
  /** `--allow-remote`. */
  allowRemote?: boolean;
  /** The API key that will be required, if any. */
  apiKey?: string | null;
}

export type ResolveBindResult =
  | { ok: true; hostname: string; port: number; remote: boolean }
  | { ok: false; exitCode: 2; message: string };

/**
 * Where the local server may listen. A host other than loopback is refused unless remote access
 * was asked for AND a key exists; the caller prints `message` and exits with `exitCode`.
 */
export function resolveBind(opts: ResolveBindOptions = {}): ResolveBindResult {
  const port = opts.port == null ? LOCAL_DEFAULT_PORT : Number(opts.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { ok: false, exitCode: 2, message: `Invalid port: ${String(opts.port)}. Use a number from 1 to 65535.` };
  }
  const raw = (opts.host || LOCAL_DEFAULT_HOST).trim();
  const host = raw.replace(/^\[|\]$/g, "");
  if (isLoopbackHost(host)) {
    // "localhost" can resolve to either family; listen on the IPv4 loopback address itself.
    return { ok: true, hostname: host.toLowerCase() === "localhost" ? LOCAL_DEFAULT_HOST : host, port, remote: false };
  }
  if (!opts.allowRemote) {
    return {
      ok: false,
      exitCode: 2,
      message:
        `Refusing to listen on ${raw}: the local server only listens on this machine. ` +
        `To accept connections from other machines, pass --allow-remote (an API key is then required).`,
    };
  }
  if (!opts.apiKey || !opts.apiKey.trim()) {
    return {
      ok: false,
      exitCode: 2,
      message: `Refusing to listen on ${raw}: --allow-remote needs an API key and none is configured.`,
    };
  }
  return { ok: true, hostname: host, port, remote: true };
}

export interface LocalApiKeyFile {
  key: string;
  /** True when this call generated the key. */
  created: boolean;
  path: string;
}

/**
 * The local API key, read from `path` or generated there on first use. The file is always left
 * readable by its owner only (0600): a new file is created that way, and an existing file with
 * wider permissions is tightened. An existing empty file gets a new key.
 */
export function ensureLocalApiKeyFile(path: string): LocalApiKeyFile {
  if (existsSync(path)) {
    if ((statSync(path).mode & 0o777) !== 0o600) chmodSync(path, 0o600);
    const key = readFileSync(path, "utf8").trim();
    if (key) return { key, created: false, path };
  } else {
    mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  }
  const key = randomBytes(32).toString("base64url");
  writeFileSync(path, `${key}\n`, { mode: 0o600 });
  // writeFileSync applies the mode only when it creates the file, and the umask can narrow it.
  chmodSync(path, 0o600);
  return { key, created: true, path };
}
