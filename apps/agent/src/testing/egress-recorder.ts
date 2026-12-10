/**
 * Test preload: records every way the process can reach another host or start another program.
 * Loaded with `bun --preload` before the CLI; each event is one JSON line appended to the file
 * named by `MANTHAN_EGRESS_LOG`. The calls themselves go through unchanged.
 *
 * Recorded: global fetch, WebSocket, Bun.connect, node:net and node:tls connects, node:dns
 * lookups, Bun.spawn / Bun.spawnSync and node:child_process spawn / spawnSync / execFileSync.
 */
import { appendFileSync } from "node:fs";
import childProcess from "node:child_process";
import dns from "node:dns";
import net from "node:net";
import tls from "node:tls";

export type EgressEvent =
  | { kind: "fetch" | "websocket" | "connect" | "dns"; host: string; port?: number; url?: string; via: string }
  | { kind: "spawn"; argv: string[]; via: string };

const logPath = process.env.MANTHAN_EGRESS_LOG || "";

function record(ev: EgressEvent): void {
  if (!logPath) return;
  try {
    appendFileSync(logPath, `${JSON.stringify(ev)}\n`);
  } catch {
    // the log is best effort; never change what the process does
  }
}

function hostOfUrl(raw: string): { host: string; port?: number } {
  try {
    const u = new URL(raw);
    return { host: u.hostname.replace(/^\[|\]$/g, ""), ...(u.port ? { port: Number(u.port) } : {}) };
  } catch {
    return { host: `unparsed:${raw.slice(0, 80)}` };
  }
}

type Patchable = Record<string, unknown>;

function wrap(target: object, name: string, before: (args: unknown[]) => void): void {
  const obj = target as Patchable;
  const original = obj[name];
  if (typeof original !== "function") return;
  const fn = original as (...a: unknown[]) => unknown;
  obj[name] = function patched(this: unknown, ...args: unknown[]): unknown {
    try {
      before(args);
    } catch {
      // recording never throws into the caller
    }
    return fn.apply(this, args);
  };
}

if (logPath) {
  // fetch
  const realFetch = globalThis.fetch;
  const patchedFetch = ((input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    record({ kind: "fetch", ...hostOfUrl(url), url, via: "fetch" });
    return realFetch(input, init);
  }) as typeof fetch;
  Object.assign(patchedFetch, realFetch);
  globalThis.fetch = patchedFetch;

  // WebSocket
  const RealWebSocket = globalThis.WebSocket;
  globalThis.WebSocket = new Proxy(RealWebSocket, {
    construct(target, args: ConstructorParameters<typeof WebSocket>) {
      const url = String(args[0]);
      record({ kind: "websocket", ...hostOfUrl(url), url, via: "WebSocket" });
      return Reflect.construct(target, args) as WebSocket;
    },
  });

  // Raw sockets
  wrap(net.Socket.prototype, "connect", (args) => {
    const first = args[0];
    if (first && typeof first === "object") {
      const o = first as { host?: string; port?: number; path?: string };
      record({ kind: "connect", host: o.path ? `unix:${o.path}` : String(o.host ?? "localhost"), ...(o.port != null ? { port: Number(o.port) } : {}), via: "net" });
    } else if (typeof first === "number") {
      record({ kind: "connect", host: typeof args[1] === "string" ? args[1] : "localhost", port: first, via: "net" });
    } else if (typeof first === "string") {
      record({ kind: "connect", host: `unix:${first}`, via: "net" });
    }
  });
  wrap(tls, "connect", (args) => {
    const first = args[0];
    if (first && typeof first === "object") {
      const o = first as { host?: string; port?: number };
      record({ kind: "connect", host: String(o.host ?? "localhost"), ...(o.port != null ? { port: Number(o.port) } : {}), via: "tls" });
    } else if (typeof first === "number") {
      record({ kind: "connect", host: typeof args[1] === "string" ? args[1] : "localhost", port: first, via: "tls" });
    }
  });
  wrap(Bun, "connect", (args) => {
    const o = (args[0] ?? {}) as { hostname?: string; port?: number; unix?: string };
    record({ kind: "connect", host: o.unix ? `unix:${o.unix}` : String(o.hostname ?? ""), ...(o.port != null ? { port: o.port } : {}), via: "Bun.connect" });
  });

  // Name lookups
  for (const name of ["lookup", "resolve", "resolve4", "resolve6"]) {
    wrap(dns, name, (args) => record({ kind: "dns", host: String(args[0]), via: `dns.${name}` }));
    wrap(dns.promises, name, (args) => record({ kind: "dns", host: String(args[0]), via: `dns.promises.${name}` }));
  }

  // Other programs
  const argvOf = (args: unknown[]): string[] => {
    const first = args[0];
    if (Array.isArray(first)) return first.map(String);
    if (first && typeof first === "object" && Array.isArray((first as { cmd?: unknown }).cmd)) {
      return ((first as { cmd: unknown[] }).cmd).map(String);
    }
    const rest = Array.isArray(args[1]) ? (args[1] as unknown[]).map(String) : [];
    return [String(first), ...rest];
  };
  for (const name of ["spawn", "spawnSync"]) {
    wrap(Bun, name, (args) => record({ kind: "spawn", argv: argvOf(args), via: `Bun.${name}` }));
  }
  for (const name of ["spawn", "spawnSync", "execFile", "execFileSync", "exec", "execSync", "fork"]) {
    wrap(childProcess, name, (args) => record({ kind: "spawn", argv: argvOf(args), via: `child_process.${name}` }));
  }
}
