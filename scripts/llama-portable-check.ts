#!/usr/bin/env bun
/**
 * Refuse to ship a llama.cpp pin that links a library only the build Mac has.
 *
 * Every Mach-O file in the pin may link only:
 *   - macOS system paths (/usr/lib, /System/Library),
 *   - its own siblings (@rpath, @loader_path, @executable_path).
 * Anything else (Homebrew /opt/homebrew, /usr/local, a home directory) works on the
 * build Mac and makes dyld abort with "Library not loaded" on a customer Mac.
 * That is what happened when llama.cpp's LLAMA_OPENSSL (default ON) picked up
 * Homebrew openssl@3.
 *
 *   bun scripts/llama-portable-check.ts <pin dir>
 */
import { readdirSync, statSync } from "node:fs";
import { join } from "node:path";

const ALLOWED = [/^\/usr\/lib\//, /^\/System\/Library\//, /^@rpath\//, /^@loader_path\//, /^@executable_path\//];

/** Pure: the non-portable library paths in `otool -L` output (header line skipped). */
export function nonPortableLibs(otoolOutput: string): string[] {
  const out: string[] = [];
  for (const raw of otoolOutput.split("\n").slice(1)) {
    const lib = raw.trim().replace(/\s+\(compatibility version.*$/, "");
    if (!lib) continue;
    if (!ALLOWED.some((re) => re.test(lib))) out.push(lib);
  }
  return out;
}

function isMachO(path: string): boolean {
  const res = Bun.spawnSync(["file", "-b", path]);
  return res.exitCode === 0 && /Mach-O/.test(res.stdout.toString());
}

/** Every non-portable link in the pin, as "file: lib". Empty when portable. Darwin only. */
export function checkPinPortable(dir: string): string[] {
  if (process.platform !== "darwin") return [];
  const problems: string[] = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (!statSync(path).isFile() || !isMachO(path)) continue;
    const res = Bun.spawnSync(["otool", "-L", path]);
    if (res.exitCode !== 0) {
      problems.push(`${name}: otool -L failed`);
      continue;
    }
    for (const lib of nonPortableLibs(res.stdout.toString())) problems.push(`${name}: ${lib}`);
  }
  return problems;
}

if (import.meta.main) {
  const dir = process.argv[2];
  if (!dir) {
    console.error("usage: bun scripts/llama-portable-check.ts <pin dir>");
    process.exit(2);
  }
  const problems = checkPinPortable(dir);
  if (problems.length) {
    console.error(`[llama] NOT PORTABLE: ${dir} links libraries a customer Mac may not have:`);
    for (const p of problems) console.error(`  ${p}`);
    console.error("[llama] rebuild with bun run llama:slot-ckpt (configures -DLLAMA_OPENSSL=OFF). Not packing.");
    process.exit(1);
  }
  console.log(`[llama] portable: ${dir} links only macOS system libraries and its own files`);
}
