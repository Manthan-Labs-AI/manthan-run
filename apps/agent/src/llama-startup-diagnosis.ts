/**
 * Read why a local llama-server died before it answered, from what it printed.
 *
 * dyld aborts the process (exit 134, like a crash) when a linked library is missing.
 * That is a broken runtime install, not memory pressure, and retrying on another
 * port cannot fix it.
 */

/** The library dyld could not load, or null. */
export function missingDylibFromOutput(output: string): string | null {
  const m = output.match(/Library not loaded:\s*(\S+)/);
  return m ? m[1]! : null;
}

export const RUNTIME_LIBRARY_MISSING = "RUNTIME_LIBRARY_MISSING";

export function runtimeLibraryMissingMessage(lib: string): string {
  return (
    `${RUNTIME_LIBRARY_MISSING}: inference runtime needs ${lib}, which this Mac does not have. ` +
    `Not a memory problem. The next ./manthan run replaces the runtime when a fixed one is published.`
  );
}

export function isRuntimeLibraryMissing(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return msg.startsWith(RUNTIME_LIBRARY_MISSING);
}

/** Keeps the last `max` characters of a process's output. */
export function createOutputTail(max = 8192): { push: (s: string) => void; text: () => string } {
  let buf = "";
  return {
    push(s: string) {
      buf += s;
      if (buf.length > max) buf = buf.slice(buf.length - max);
    },
    text: () => buf,
  };
}
