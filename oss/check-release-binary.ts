#!/usr/bin/env bun
/**
 * Checks a compiled release binary before it is archived:
 *
 *   bun oss/check-release-binary.ts dist/manthan [--root .]
 *
 *   1. every llama runtime in apps/agent/llama-runtime/manifest.json is embedded: the tarball's
 *      exact bytes are inside the binary, so the binary runs offline and never downloads an engine
 *   2. the third-party notices are embedded (`manthan licenses` prints them): the llama.cpp
 *      copyright line and the licence-text separators are inside the binary
 *
 * Exit 0 when both hold, 1 otherwise. Reads files only; never runs the binary.
 */
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { LLAMA_LICENSE, readLlamaLicense } from "./licenses";

export type BinaryCheck = { runtimes: { asset: string; embedded: boolean }[]; notices: boolean; problems: string[] };

export function checkReleaseBinary(binary: string, root: string): BinaryCheck {
  const problems: string[] = [];
  const runtimes: BinaryCheck["runtimes"] = [];
  if (!existsSync(binary)) return { runtimes, notices: false, problems: [`${binary} does not exist`] };
  const bin = readFileSync(binary);
  const manifestPath = join(root, "apps", "agent", "llama-runtime", "manifest.json");
  const manifest = existsSync(manifestPath) ? (JSON.parse(readFileSync(manifestPath, "utf8")) as { runtimes?: Record<string, { asset?: string }> }) : null;
  const assets = [...new Set(Object.values(manifest?.runtimes ?? {}).map((r) => r.asset).filter((a): a is string => typeof a === "string"))].sort();
  if (!assets.length) problems.push("apps/agent/llama-runtime/manifest.json names no runtime");
  for (const asset of assets) {
    const tar = join(root, "apps", "agent", "llama-runtime", asset);
    if (!existsSync(tar)) {
      problems.push(`${asset} is not built (run bun scripts/llama-runtime-release.ts first)`);
      runtimes.push({ asset, embedded: false });
      continue;
    }
    const embedded = bin.indexOf(readFileSync(tar)) >= 0;
    if (!embedded) problems.push(`${asset} is not embedded in the binary (run bun scripts/llama-runtime-release.ts --write-vendor apps/agent/src/llama-vendor-bundle.ts before the compile)`);
    runtimes.push({ asset, embedded });
  }
  const copyright = readLlamaLicense(root).copyright;
  const notices = !!copyright && bin.indexOf(Buffer.from(copyright)) >= 0 && bin.indexOf(Buffer.from(`==== LICENSES/${LLAMA_LICENSE.file}`)) >= 0;
  if (!notices) problems.push("the third-party notices are not embedded (run bun oss/licenses.ts --root . --write-bundle scripts/manthan-notices-bundle.ts before the compile)");
  return { runtimes, notices, problems };
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  const rootAt = argv.indexOf("--root");
  const root = resolve(rootAt >= 0 ? (argv[rootAt + 1] ?? ".") : ".");
  const binary = argv.find((a, i) => !a.startsWith("--") && argv[i - 1] !== "--root");
  if (!binary) {
    console.error("usage: bun oss/check-release-binary.ts <binary> [--root <dir>]");
    process.exit(2);
  }
  const res = checkReleaseBinary(resolve(binary), root);
  for (const r of res.runtimes) console.log(`check-release-binary: runtime ${r.asset} ${r.embedded ? "embedded" : "MISSING"}`);
  console.log(`check-release-binary: notices ${res.notices ? "embedded" : "MISSING"}`);
  for (const p of res.problems) console.error(`check-release-binary: ${p}`);
  if (res.problems.length) process.exit(1);
}
