/** Child-process helpers for Manthan Remote: one set per bridge, so stop() kills exactly what it started. */

type Sub = ReturnType<typeof Bun.spawn>;

export class ProcessSet {
  private children = new Set<Sub>();
  track<T extends Sub>(p: T): T {
    this.children.add(p);
    void p.exited.then(() => this.children.delete(p));
    return p;
  }
  pids(): number[] {
    return [...this.children].map((p) => p.pid);
  }
  killAll(signal: NodeJS.Signals = "SIGTERM"): void {
    for (const p of this.children) {
      try {
        p.kill(signal);
      } catch {
        /* gone */
      }
    }
  }
  async waitAll(ms: number): Promise<void> {
    const all = Promise.all([...this.children].map((p) => p.exited));
    await Promise.race([all, sleep(ms)]);
  }
}

export const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

/** Calls onLine for each non-empty line of a byte stream. */
export async function readLines(stream: ReadableStream<Uint8Array> | null | undefined, onLine: (line: string) => void): Promise<void> {
  if (!stream) return;
  const dec = new TextDecoder();
  let buf = "";
  try {
    for await (const chunk of stream as unknown as AsyncIterable<Uint8Array>) {
      buf += dec.decode(chunk, { stream: true });
      let i: number;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 1);
        if (line.trim()) onLine(line);
      }
    }
  } catch {
    /* stream closed */
  }
  if (buf.trim()) onLine(buf);
}

/** Writes one line to a spawned process's stdin (Bun FileSink). */
export function writeLine(proc: Sub, line: string): boolean {
  const sink = proc.stdin as unknown as { write(s: string): unknown; flush?(): unknown } | undefined;
  if (!sink || typeof sink.write !== "function") return false;
  try {
    sink.write(line + "\n");
    sink.flush?.();
    return true;
  } catch {
    return false;
  }
}

export function endStdin(proc: Sub): void {
  const sink = proc.stdin as unknown as { end?(): unknown } | undefined;
  try {
    sink?.end?.();
  } catch {
    /* closed */
  }
}

/** A free TCP port on 127.0.0.1 (for a child server that needs a fixed --port). */
export function freeLoopbackPort(): number {
  const s = Bun.listen({ hostname: "127.0.0.1", port: 0, socket: { data() {} } });
  const port = s.port;
  s.stop(true);
  return port;
}

export function randomToken(bytes = 32): string {
  const b = new Uint8Array(bytes);
  crypto.getRandomValues(b);
  return Buffer.from(b).toString("base64url");
}
