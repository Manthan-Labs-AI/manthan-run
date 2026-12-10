/** Helpers that read an engine's argv. */

/** The pinned `--revision` in an engine's argv, or null (the engine then follows `main`). */
export function revisionFromArgs(args: readonly string[]): string | null {
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a === "--revision" && args[i + 1]) return args[i + 1]!.trim() || null;
    if (a.startsWith("--revision=")) return a.slice("--revision=".length).trim() || null;
  }
  return null;
}
