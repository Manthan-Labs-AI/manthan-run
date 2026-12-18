/** Minimal JSON-RPC 2.0 over newline-delimited stdio (client side), as ACP uses. No dependencies. */

import { appendFileSync } from "node:fs";
import { endStdin, readLines, writeLine, type ProcessSet } from "./proc";
import { obj, parseJson, str } from "./types";

export type RpcPeer = {
  request(method: string, params?: unknown, timeoutMs?: number): Promise<unknown>;
  notify(method: string, params?: unknown): void;
  onRequest(handler: (method: string, params: unknown) => Promise<unknown> | unknown): void;
  onNotification(handler: (method: string, params: unknown) => void): void;
  proc: ReturnType<typeof Bun.spawn>;
  close(): void;
};

export class RpcError extends Error {
  constructor(message: string, readonly code: number) {
    super(message);
  }
}

export function spawnRpc(argv: string[], opts: { cwd: string; env: Record<string, string | undefined>; procs: ProcessSet; transcript?: string }): RpcPeer {
  const proc = opts.procs.track(Bun.spawn(argv, { cwd: opts.cwd, env: opts.env, stdin: "pipe", stdout: "pipe", stderr: "pipe" }));
  let nextId = 1;
  const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> | null }>();
  let reqHandler: (method: string, params: unknown) => Promise<unknown> | unknown = () => {
    throw new RpcError("method not found", -32601);
  };
  let notifHandler: (method: string, params: unknown) => void = () => {};
  const rec = (dir: string, msg: unknown) => {
    if (opts.transcript) appendFileSync(opts.transcript, JSON.stringify({ t: new Date().toISOString(), dir, msg }) + "\n");
  };
  const write = (msg: unknown) => {
    rec("->", msg);
    writeLine(proc, JSON.stringify(msg));
  };
  void readLines(proc.stdout as ReadableStream<Uint8Array>, (line) => {
    const msg = parseJson(line);
    if (!msg) return;
    rec("<-", msg);
    const method = str(msg.method);
    if (msg.id !== undefined && (msg.result !== undefined || msg.error !== undefined) && !method) {
      const p = pending.get(Number(msg.id));
      if (!p) return;
      pending.delete(Number(msg.id));
      if (p.timer) clearTimeout(p.timer);
      if (msg.error !== undefined) p.reject(new RpcError(str(obj(msg.error).message) || "rpc error", Number(obj(msg.error).code) || -32603));
      else p.resolve(msg.result);
    } else if (method && msg.id !== undefined) {
      Promise.resolve()
        .then(() => reqHandler(method, msg.params))
        .then((result) => write({ jsonrpc: "2.0", id: msg.id, result }))
        .catch((e: unknown) => write({ jsonrpc: "2.0", id: msg.id, error: { code: e instanceof RpcError ? e.code : -32603, message: e instanceof Error ? e.message : String(e) } }));
    } else if (method) {
      notifHandler(method, msg.params);
    }
  });
  void readLines(proc.stderr as ReadableStream<Uint8Array>, () => {});
  void proc.exited.then(() => {
    for (const [, p] of pending) {
      if (p.timer) clearTimeout(p.timer);
      p.reject(new Error("agent process exited"));
    }
    pending.clear();
  });
  return {
    proc,
    request(method, params, timeoutMs = 60_000) {
      const id = nextId++;
      return new Promise((resolve, reject) => {
        const timer = timeoutMs > 0
          ? setTimeout(() => {
              pending.delete(id);
              reject(new Error(`timeout: ${method}`));
            }, timeoutMs)
          : null;
        pending.set(id, { resolve, reject, timer });
        write({ jsonrpc: "2.0", id, method, params });
      });
    },
    notify(method, params) {
      write({ jsonrpc: "2.0", method, params });
    },
    onRequest(h) {
      reqHandler = h;
    },
    onNotification(h) {
      notifHandler = h;
    },
    close() {
      endStdin(proc);
      proc.kill();
    },
  };
}
