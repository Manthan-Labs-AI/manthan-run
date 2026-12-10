/**
 * Local TCP probes used before connecting to a host or reusing a port. No sharding logic here.
 */
import { spawnSync } from "node:child_process";

export function isLocalhostHost(host: string): boolean {
  const h = host.replace(/^https?:\/\//, "").split(":")[0]!.toLowerCase();
  return (
    h === "localhost" ||
    h === "127.0.0.1" ||
    h === "::1" ||
    h === "0.0.0.0"
  );
}

export async function tcpReachable(
  host: string,
  port: number,
  timeoutSec = 2,
): Promise<boolean> {
  // Prefer Node connect - `nc -z` is flaky on macOS and races ggml-rpc's
  // single-client Accept (connect+close can look like "unreachable").
  const { connect } = await import("node:net");
  return await new Promise<boolean>((resolve) => {
    const sock = connect({ host, port });
    const timer = setTimeout(() => {
      try {
        sock.destroy();
      } catch {
        // ignore
      }
      resolve(false);
    }, Math.max(250, timeoutSec * 1000));
    sock.once("connect", () => {
      clearTimeout(timer);
      try {
        sock.destroy();
      } catch {
        // ignore
      }
      resolve(true);
    });
    sock.once("error", () => {
      clearTimeout(timer);
      resolve(false);
    });
  });
}

/**
 * True if something is LISTENing on TCP `port` - does NOT connect.
 * Safe for single-client ggml-rpc (tcpReachable Accept+Close wedges the slot).
 */
export function tcpPortListening(port: number): boolean {
  if (!Number.isFinite(port) || port <= 0) return false;
  try {
    const r = spawnSync(
      "lsof",
      ["-nP", `-iTCP:${port}`, "-sTCP:LISTEN"],
      { encoding: "utf8", timeout: 2500 },
    );
    if (r.status !== 0) return false;
    const out = `${r.stdout || ""}${r.stderr || ""}`;
    return out.includes(`:${port}`) && /LISTEN/i.test(out);
  } catch {
    return false;
  }
}
