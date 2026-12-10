/** Import specifiers of a source file, from string literals only. Comments are not stripped. */
const IMPORT_RES = [
  /\bfrom\s*["']([^"'\n]+)["']/g,
  /\bimport\s*["']([^"'\n]+)["']/g,
  /\bimport\s*\(\s*["'`]([^"'`\n]+)["'`]/g,
  /\brequire\s*\(\s*["'`]([^"'`\n]+)["'`]/g,
];

export type ImportRef = { specifier: string; line: number };

export function importRefs(src: string): ImportRef[] {
  const out: ImportRef[] = [];
  const lines = src.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const text = lines[i]!;
    if (!/\b(from|import|require)\b/.test(text)) continue;
    for (const re of IMPORT_RES) {
      re.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = re.exec(text))) out.push({ specifier: m[1]!, line: i + 1 });
    }
  }
  return out;
}

export const SOURCE_EXT_RE = /\.(ts|tsx|mts|cts|js|mjs|cjs)$/;

/** `@scope/name/sub` -> `@scope/name`, `name/sub` -> `name`. */
export function packageNameOf(specifier: string): string {
  const parts = specifier.split("/");
  return specifier.startsWith("@") ? parts.slice(0, 2).join("/") : parts[0]!;
}
