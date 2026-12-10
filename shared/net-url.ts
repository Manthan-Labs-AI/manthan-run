/**
 * API URL helpers shared by the agent and the scripts. No file access and no secrets: only the
 * API_HOST / API_URL / API_TLS / PORT environment variables are read.
 * `scripts/env.ts` re-exports these, so existing imports keep working.
 */

/** Strip scheme/path → host[:port] left as host only (no port). */
export function apiHostFromEnv(): string | undefined {
  const raw =
    process.env.API_HOST?.trim() ||
    process.env.TAILSCALE_API_HOST?.trim() ||
    undefined;
  if (!raw) return undefined;
  return raw
    .replace(/^https?:\/\//, "")
    .replace(/^wss?:\/\//, "")
    .split("/")[0]!
    .split(":")[0]!;
}

function isLoopbackApiHost(host: string): boolean {
  const h = host.replace(/^\[|\]$/g, "");
  return h === "localhost" || h === "::1" || h === "0.0.0.0" || /^127\.\d+\.\d+\.\d+$/.test(h);
}

/**
 * TLS unless the host is loopback (security audit S-10). The agent hello carries the member key
 * and the install secret, so a LAN IP, Tailscale 100.x or `.local` name no longer drops to
 * plaintext on its own. An explicit API_TLS=0 / API_HTTPS=0 (existing, used by a laptop API in
 * `.env.local`) still selects plaintext; API_TLS=1 forces TLS.
 */
export function apiUsesTls(host?: string): boolean {
  const h = (host || apiHostFromEnv() || "").toLowerCase();
  if (!h) return false;
  if (process.env.API_TLS === "1" || process.env.API_HTTPS === "1") return true;
  if (process.env.API_TLS === "0" || process.env.API_HTTPS === "0") return false;
  return !isLoopbackApiHost(h);
}

/**
 * Worker WebSocket URL.
 * Prefer API_HOST from .env over a stale shell API_URL (common footgun).
 */
export function resolveApiWsUrl(): string {
  const host = apiHostFromEnv();
  if (host) {
    if (apiUsesTls(host)) return `wss://${host}/agent/connect`;
    const port = process.env.PORT?.trim() || "3000";
    return `ws://${host}:${port}/agent/connect`;
  }
  const explicit = process.env.API_URL?.trim();
  if (explicit) return explicit;
  return "ws://127.0.0.1:3000/agent/connect";
}

/** Browser → API HTTP base (for Vite / docs). */
export function resolveApiHttpUrl(): string {
  const explicit = process.env.VITE_API_URL?.trim();
  if (explicit) return explicit.replace(/\/$/, "");
  const host = apiHostFromEnv();
  if (!host) return "http://127.0.0.1:3000";
  if (apiUsesTls(host)) return `https://${host}`;
  const port = process.env.PORT?.trim() || "3000";
  return `http://${host}:${port}`;
}
