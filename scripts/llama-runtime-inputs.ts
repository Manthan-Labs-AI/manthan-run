/**
 * The committed Mac llama runtimes (apps/agent/llama-runtime/) and what each is built from.
 *
 * Runtimes are native Mac code (Metal), so only a Mac can build them. The pre-commit hook
 * builds a runtime there when its inputs change and commits the tarball; the API host packs
 * every committed tarball into the `manthan` binary on deploy. The manifest records a hash of
 * each runtime's inputs, so anyone can tell whether a committed tarball matches the source.
 *
 * Manifest shape: the top-level `build/asset/sha256/inputsHash/builtAt` fields stay the default
 * runtime (older deploy scripts and binaries read only those); `runtimes` holds every runtime
 * keyed by id, the default included.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { LLAMA_CPP_BASELINE } from "../shared/llama-cpp-baseline";
import {
  DEFAULT_LLAMA_RUNTIME_ID,
  LLAMA_RUNTIME_IDS,
  llamaRuntimeAssetName,
  llamaRuntimeSpec,
} from "../shared/llama-runtimes";

export const ROOT = join(import.meta.dir, "..");
export const LLAMA_RUNTIME_DIR = join(ROOT, "apps", "agent", "llama-runtime");
export const LLAMA_RUNTIME_MANIFEST = join(LLAMA_RUNTIME_DIR, "manifest.json");

/** Apple Silicon tarball of a runtime. Intel Macs keep downloading. */
export function llamaRuntimeAsset(id: string = DEFAULT_LLAMA_RUNTIME_ID): string {
  return llamaRuntimeAssetName(id);
}

/** Repo files that change what a runtime build produces. */
export function llamaRuntimeInputFiles(root = ROOT, id: string = DEFAULT_LLAMA_RUNTIME_ID): string[] {
  const spec = llamaRuntimeSpec(id);
  if (!spec) throw new Error(`unknown llama runtime id: ${id}`);
  // The default hashes its builder and the baseline pin; other runtimes hash their builder and
  // the registry.
  const files =
    id === DEFAULT_LLAMA_RUNTIME_ID
      ? ["scripts/build-llama-slot-ckpt.ts", "scripts/llama-portable-check.ts", "shared/llama-cpp-baseline.ts"]
      : [spec.builder, "scripts/llama-portable-check.ts", "shared/llama-runtimes.ts"];
  // Fetch directory, compiler path mapping, rpaths, notices and the tar layout: both runtimes.
  files.push("scripts/llama-neutral-build.ts");
  const want = new Set(spec.patches.map((p) => `${p}.patch`));
  const patches = join(root, "patches", "llama.cpp");
  const present = existsSync(patches) ? readdirSync(patches) : [];
  for (const name of [...want].filter((n) => !present.includes(n))) {
    files.push(relative(root, join(patches, name))); // hashed as "(missing)" -> stale
  }
  for (const name of present.sort()) {
    if (want.has(name)) files.push(relative(root, join(patches, name)));
  }
  return files;
}

/** Hash of the inputs' paths and contents (line endings normalized). */
export function llamaRuntimeInputsHash(root = ROOT, id: string = DEFAULT_LLAMA_RUNTIME_ID): string {
  const h = createHash("sha256");
  for (const file of llamaRuntimeInputFiles(root, id)) {
    const path = join(root, file);
    const body = existsSync(path) ? readFileSync(path, "utf8").replace(/\r\n/g, "\n") : "(missing)";
    h.update(`${file}\0${body}\0`);
  }
  return h.digest("hex");
}

export type LlamaRuntimeEntry = {
  id: string;
  build: string;
  asset: string;
  sha256: string;
  inputsHash: string;
  builtAt: string;
  upstreamTag?: string;
  commit?: string;
  patches?: string[];
  upstreamed?: string[];
  bytes?: number;
};

export type LlamaRuntimeManifest = {
  /** Default runtime, kept at top level for older readers. */
  build: string;
  asset: string;
  sha256: string;
  inputsHash: string;
  builtAt: string;
  default?: string;
  runtimes?: Record<string, LlamaRuntimeEntry>;
};

export function readLlamaRuntimeManifest(dir = LLAMA_RUNTIME_DIR): LlamaRuntimeManifest | null {
  try {
    return JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8")) as LlamaRuntimeManifest;
  } catch {
    return null;
  }
}

/** One runtime's entry; a manifest from before `runtimes` existed still yields the default. */
export function manifestRuntimeEntry(m: LlamaRuntimeManifest | null, id: string): LlamaRuntimeEntry | null {
  if (!m) return null;
  const keyed = m.runtimes?.[id];
  if (keyed) return keyed;
  if (id === DEFAULT_LLAMA_RUNTIME_ID && m.build && m.asset) {
    return { id, build: m.build, asset: m.asset, sha256: m.sha256, inputsHash: m.inputsHash, builtAt: m.builtAt };
  }
  return null;
}

export function sha256File(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

type CheckResult =
  | { ok: true; manifest: LlamaRuntimeEntry; reason?: undefined }
  | { ok: false; reason: string; manifest?: undefined };

/** Is one committed runtime present, intact and built from the current inputs? */
export function checkLlamaRuntime(opts?: { root?: string; dir?: string; id?: string }): CheckResult {
  const root = opts?.root ?? ROOT;
  const dir = opts?.dir ?? join(root, "apps", "agent", "llama-runtime");
  const id = opts?.id ?? DEFAULT_LLAMA_RUNTIME_ID;
  const spec = llamaRuntimeSpec(id);
  if (!spec) return { ok: false, reason: `unknown llama runtime id ${id}` };
  const raw = readLlamaRuntimeManifest(dir);
  if (!raw) return { ok: false, reason: "no committed runtime (apps/agent/llama-runtime/manifest.json missing)" };
  const m = manifestRuntimeEntry(raw, id);
  if (!m) return { ok: false, reason: `${id}: not in the committed manifest` };
  if (m.build !== spec.build || m.asset !== llamaRuntimeAsset(id)) {
    return { ok: false, reason: `${id}: committed runtime is ${m.build}, source pins ${spec.build}` };
  }
  if (id === DEFAULT_LLAMA_RUNTIME_ID && spec.build !== LLAMA_CPP_BASELINE.build) {
    return { ok: false, reason: `${id}: registry and baseline disagree` };
  }
  if (m.inputsHash !== llamaRuntimeInputsHash(root, id)) {
    return { ok: false, reason: `${id}: runtime build inputs changed since the committed runtime was built` };
  }
  const tar = join(dir, m.asset);
  if (!existsSync(tar)) return { ok: false, reason: `${id}: ${m.asset} missing next to the manifest` };
  if (sha256File(tar) !== m.sha256) return { ok: false, reason: `${id}: ${m.asset} does not match the manifest sha256` };
  return { ok: true, manifest: m };
}

/** Every runtime in the registry. ok only when all of them are current. */
export function checkAllLlamaRuntimes(opts?: { root?: string; dir?: string; ids?: string[] }): {
  ok: boolean;
  results: Record<string, CheckResult>;
} {
  const results: Record<string, CheckResult> = {};
  for (const id of opts?.ids ?? LLAMA_RUNTIME_IDS) results[id] = checkLlamaRuntime({ root: opts?.root, dir: opts?.dir, id });
  return { ok: Object.values(results).every((r) => r.ok), results };
}

/**
 * Source of apps/agent/src/llama-vendor-bundle.ts for the arm64 binary: every committed
 * runtime embedded as a file, `LLAMA_VENDOR` kept as the default for older call sites.
 */
export function llamaVendorBundleSource(entries: LlamaRuntimeEntry[], defaultId = DEFAULT_LLAMA_RUNTIME_ID): string {
  const lines = ["/** Written by the release build for the Apple Silicon binary (llama-runtime-release.ts --write-vendor). Empty in dev. */"];
  entries.forEach((e, i) => lines.push(`import llamaTar${i} from "../llama-runtime/${e.asset}" with { type: "file" };`));
  lines.push("export type LlamaVendor = { asset: string; sha256: string; path: string; id?: string };");
  lines.push("export const LLAMA_VENDORS: LlamaVendor[] = [");
  entries.forEach((e, i) =>
    lines.push(`  { id: ${JSON.stringify(e.id)}, asset: ${JSON.stringify(e.asset)}, sha256: ${JSON.stringify(e.sha256)}, path: llamaTar${i} },`),
  );
  lines.push("];");
  lines.push(`export const LLAMA_VENDOR: LlamaVendor | null = LLAMA_VENDORS.find((v) => v.id === ${JSON.stringify(defaultId)}) ?? null;`);
  return `${lines.join("\n")}\n`;
}
