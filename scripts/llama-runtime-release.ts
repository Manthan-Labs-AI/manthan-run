#!/usr/bin/env bun
/**
 * Keep the committed Mac llama runtimes (apps/agent/llama-runtime/) in step with their source.
 * Every runtime in shared/llama-runtimes.ts is built, committed and embedded; the default
 * (`b11146-slotckpt1`) is unchanged by the others.
 *
 *   bun run llama:release                build on this Mac every runtime whose inputs changed,
 *                                        then refresh apps/agent/llama-runtime/ (tarballs + manifest)
 *   bun run llama:release -- --check     exit 0 when every committed runtime matches the source,
 *                                        1 when one must be rebuilt (any OS; used by the deploy)
 *   bun run llama:release -- --dry-run   print each runtime's status and the build it would run
 *   bun run llama:release -- --runtime <id>   only that runtime
 *   bun run llama:release -- --write-vendor <file>   write the binary's llama vendor bundle
 *                                        (every committed runtime; used by pack-manthan-node.sh)
 *
 * The pre-commit hook (scripts/git-hooks/pre-commit) runs this and stages the result, so a commit
 * that changes a runtime's inputs carries the matching runtime and `git pull` on the API
 * host is all a deploy needs.
 */
import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DEFAULT_LLAMA_RUNTIME_ID, LLAMA_RUNTIME_IDS, llamaRuntimeSpec } from "../shared/llama-runtimes";
import {
  LLAMA_RUNTIME_DIR,
  ROOT,
  checkAllLlamaRuntimes,
  llamaRuntimeAsset,
  llamaRuntimeInputsHash,
  llamaVendorBundleSource,
  manifestRuntimeEntry,
  readLlamaRuntimeManifest,
  sha256File,
  type LlamaRuntimeEntry,
  type LlamaRuntimeManifest,
} from "./llama-runtime-inputs";

function arg(name: string): string | null {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] || null : null;
}

/** Build command for one runtime (the default keeps its own script). */
function buildCommandFor(id: string): string[] {
  if (id === DEFAULT_LLAMA_RUNTIME_ID) return ["bun", join(ROOT, "scripts", "build-llama-slot-ckpt.ts"), "--pack"];
  return ["bun", join(ROOT, "scripts", "build-llama-runtime.ts"), "--runtime", id, "--pack"];
}

const only = arg("--runtime");
if (only && !llamaRuntimeSpec(only)) {
  console.error(`[llama:release] unknown runtime ${only}. Known: ${LLAMA_RUNTIME_IDS.join(", ")}`);
  process.exit(2);
}
const ids = only ? [only] : LLAMA_RUNTIME_IDS;
const { ok, results } = checkAllLlamaRuntimes({ ids });

const vendorOut = arg("--write-vendor");
if (vendorOut) {
  if (!ok) {
    for (const [id, r] of Object.entries(results)) if (!r.ok) console.error(`[llama:release] STALE ${id}: ${r.reason}`);
    process.exit(1);
  }
  const entries = Object.values(results).map((r) => (r as { manifest: LlamaRuntimeEntry }).manifest);
  writeFileSync(vendorOut, llamaVendorBundleSource(entries));
  for (const e of entries) console.log(`[manthan:pack] embedding llama runtime ${e.id} ${e.asset} sha256=${e.sha256}`);
  process.exit(0);
}

if (process.argv.includes("--check") || process.argv.includes("--dry-run")) {
  const dry = process.argv.includes("--dry-run");
  for (const id of ids) {
    const r = results[id]!;
    if (r.ok) console.log(`[llama:release] ${id}: current ${r.manifest.asset} sha256=${r.manifest.sha256}`);
    else console[dry ? "log" : "error"](`[llama:release] ${id}: STALE (${r.reason})${dry ? ` -> would run: ${buildCommandFor(id).join(" ")}` : ""}`);
  }
  if (dry) process.exit(0);
  if (!ok) console.error("[llama:release] On a Mac: bun run llama:release, then commit.");
  process.exit(ok ? 0 : 1);
}

if (ok) {
  console.log(`[llama:release] up to date: ${ids.join(", ")}`);
  process.exit(0);
}

if (process.platform !== "darwin" || process.arch !== "arm64") {
  console.error("[llama:release] the runtimes are Apple Silicon native code: run this on an Apple Silicon Mac.");
  process.exit(1);
}

mkdirSync(LLAMA_RUNTIME_DIR, { recursive: true });
const prev = readLlamaRuntimeManifest(LLAMA_RUNTIME_DIR);
const entries: Record<string, LlamaRuntimeEntry> = {};
for (const id of LLAMA_RUNTIME_IDS) {
  const keep = manifestRuntimeEntry(prev, id);
  if (keep) entries[id] = keep;
}

for (const id of ids) {
  const r = results[id]!;
  if (r.ok) continue;
  console.log(`[llama:release] rebuilding ${id}: ${r.reason}`);
  const build = Bun.spawnSync(buildCommandFor(id), { cwd: ROOT, stdout: "inherit", stderr: "inherit" });
  if (build.exitCode !== 0) {
    console.error(`[llama:release] ${id} build failed; nothing changed in apps/agent/llama-runtime/.`);
    process.exit(1);
  }
  const asset = llamaRuntimeAsset(id);
  const packed = join(ROOT, "var", "manthan-llama", asset);
  if (!existsSync(packed)) {
    console.error(`[llama:release] build finished but ${packed} is missing.`);
    process.exit(1);
  }
  copyFileSync(packed, join(LLAMA_RUNTIME_DIR, asset));
  const sha256 = sha256File(join(LLAMA_RUNTIME_DIR, asset));
  writeFileSync(join(LLAMA_RUNTIME_DIR, `${asset}.sha256`), `${sha256}\n`);
  const spec = llamaRuntimeSpec(id)!;
  entries[id] = {
    id,
    build: spec.build,
    asset,
    sha256,
    inputsHash: llamaRuntimeInputsHash(ROOT, id),
    builtAt: new Date().toISOString(),
    upstreamTag: spec.upstreamTag,
    commit: spec.commit,
    patches: spec.patches,
    ...(spec.upstreamed?.length ? { upstreamed: spec.upstreamed } : {}),
    bytes: statSync(join(LLAMA_RUNTIME_DIR, asset)).size,
  };
  console.log(`[llama:release] ${id}: ${asset} sha256=${sha256}`);
}

// Drop tarballs no runtime references any more (earlier pins).
const keepAssets = new Set(Object.values(entries).map((e) => e.asset));
for (const name of readdirSync(LLAMA_RUNTIME_DIR)) {
  const base = name.replace(/\.sha256$/, "");
  if (base.endsWith(".tar.gz") && !keepAssets.has(base)) rmSync(join(LLAMA_RUNTIME_DIR, name));
}

const def = entries[DEFAULT_LLAMA_RUNTIME_ID];
if (!def) {
  console.error(`[llama:release] default runtime ${DEFAULT_LLAMA_RUNTIME_ID} missing from the manifest.`);
  process.exit(1);
}
const manifest: LlamaRuntimeManifest = {
  build: def.build,
  asset: def.asset,
  sha256: def.sha256,
  inputsHash: def.inputsHash,
  builtAt: def.builtAt,
  default: DEFAULT_LLAMA_RUNTIME_ID,
  runtimes: entries,
};
writeFileSync(join(LLAMA_RUNTIME_DIR, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
console.log(`[llama:release] refreshed apps/agent/llama-runtime/ (${Object.keys(entries).join(", ")})`);
