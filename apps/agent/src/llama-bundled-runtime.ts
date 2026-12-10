/**
 * Bundled llama.cpp runtimes other than the default pin (shared/llama-runtimes.ts).
 *
 * The default `b11146-slotckpt1` keeps its own path in runtime.ts (syncManthanLlamaPin), so
 * models without a runtime override start exactly as before. A model whose Mac catalog entry
 * (or preset) names another runtime gets that runtime's binaries from:
 *   1. the extracted tree under ~/.infer-pool/bin/llama-<build>/ when its recorded sha matches,
 *   2. the tarball embedded in this `manthan` binary (sha256 checked),
 *   3. the API release endpoint, sha256 checked against /releases or X-Content-Sha256.
 * It never falls back to another runtime: a model that needs a newer llama.cpp would fail to
 * load on the default one.
 */
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  DEFAULT_LLAMA_RUNTIME_ID,
  llamaRuntimeAssetName,
  llamaRuntimeSpec,
  resolveLlamaRuntimeId,
} from "../../../shared/llama-runtimes";
import type { LlamaVendor } from "./llama-vendor-bundle";

const PIN_SHA_NAME = ".manthan-pin-sha";

export type CatalogRuntimeLookup = (model: string) => string | null | undefined;

let catalogLookupCache: CatalogRuntimeLookup | null = null;

/**
 * `MacCatalogEntry.llamaRuntime` by model or preset id. Loaded lazily so a catalog problem
 * can never stop the agent from starting a default-runtime model.
 */
export function macCatalogRuntimeLookup(): CatalogRuntimeLookup {
  if (catalogLookupCache) return catalogLookupCache;
  try {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const mod = require("../../../shared/mac-catalog") as {
      getMacCatalogEntry?: (id: string) => { llamaRuntime?: string } | undefined;
    };
    const get = mod.getMacCatalogEntry;
    catalogLookupCache = get ? (model) => get(model)?.llamaRuntime ?? null : () => null;
  } catch {
    catalogLookupCache = () => null;
  }
  return catalogLookupCache;
}

/** Runtime id a model starts on: LLAMA_RUNTIME env, preset override, Mac catalog, default. */
export function llamaRuntimeIdForModel(
  model: string | null | undefined,
  opts: {
    presetRuntime?: (model: string) => string | null | undefined;
    catalogRuntime?: CatalogRuntimeLookup;
    env?: NodeJS.ProcessEnv;
  } = {},
): string {
  const id = String(model || "").trim().toLowerCase().replace(/-sharded$/i, "");
  if (!id) return resolveLlamaRuntimeId({ env: opts.env });
  const catalog = opts.catalogRuntime ?? macCatalogRuntimeLookup();
  return resolveLlamaRuntimeId({
    presetRuntime: opts.presetRuntime?.(id) ?? null,
    catalogRuntime: catalog(id) ?? null,
    env: opts.env,
  });
}

export function bundledRuntimeDir(id: string, binRoot: string): string {
  const spec = llamaRuntimeSpec(id);
  if (!spec) throw new Error(`unknown llama runtime id: ${id}`);
  return join(binRoot, `llama-${spec.build}`);
}

export function locateBundledRuntimeBins(
  id: string,
  binRoot: string,
): { llamaServer: string; rpcServer: string } | null {
  const dir = bundledRuntimeDir(id, binRoot);
  const llamaServer = join(dir, "llama-server");
  if (!existsSync(llamaServer)) return null;
  const rpc = ["ggml-rpc-server", "rpc-server"].map((n) => join(dir, n)).find((p) => existsSync(p));
  return { llamaServer, rpcServer: rpc || llamaServer };
}

function installedSha(dir: string): string | null {
  try {
    const sha = readFileSync(join(dir, PIN_SHA_NAME), "utf8").trim().split(/\s+/)[0] || "";
    return /^[a-f0-9]{64}$/i.test(sha) ? sha.toLowerCase() : null;
  } catch {
    return null;
  }
}

function sha256Hex(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex").toLowerCase();
}

export type BundledRuntimeDeps = {
  binRoot: string;
  vendors: LlamaVendor[];
  /** Published sha for an asset (API /releases). */
  expectedSha?: (asset: string) => Promise<string | null>;
  /** Download an asset to `dest`; returns the X-Content-Sha256 header when present. */
  download?: (asset: string, dest: string) => Promise<{ ok: boolean; headerSha?: string | null; error?: string }>;
  log?: (msg: string) => void;
};

/** Extract a verified tarball and swap it in for the runtime dir (old tree restored on failure). */
async function installTarball(id: string, tarPath: string, sha: string, binRoot: string): Promise<void> {
  const dir = bundledRuntimeDir(id, binRoot);
  const tmp = join(binRoot, `.extract-${id}-${process.pid}`);
  rmSync(tmp, { recursive: true, force: true });
  mkdirSync(tmp, { recursive: true });
  try {
    const p = Bun.spawn(["tar", "-xzf", tarPath, "-C", tmp], { stdout: "ignore", stderr: "pipe" });
    if ((await p.exited) !== 0) {
      throw new Error(`failed to unpack ${tarPath}: ${(await new Response(p.stderr).text()).trim()}`);
    }
    const top = join(tmp, `llama-${llamaRuntimeSpec(id)!.build}`);
    if (!existsSync(join(top, "llama-server"))) throw new Error(`${tarPath} has no llama-${llamaRuntimeSpec(id)!.build}/llama-server`);
    for (const name of ["llama-server", "ggml-rpc-server", "rpc-server"]) {
      if (existsSync(join(top, name))) chmodSync(join(top, name), 0o755);
    }
    writeFileSync(join(top, PIN_SHA_NAME), `${sha.toLowerCase()}\n`);
    const bak = `${dir}.bak`;
    rmSync(bak, { recursive: true, force: true });
    if (existsSync(dir)) renameSync(dir, bak);
    try {
      renameSync(top, dir);
      rmSync(bak, { recursive: true, force: true });
    } catch (err) {
      if (existsSync(bak) && !existsSync(dir)) renameSync(bak, dir);
      throw err;
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
}

/** Make sure a non-default bundled runtime is installed and current; return its binaries. */
export async function ensureBundledLlamaRuntime(
  id: string,
  deps: BundledRuntimeDeps,
): Promise<{ llamaServer: string; rpcServer: string; source: "installed" | "embedded" | "download" }> {
  if (id === DEFAULT_LLAMA_RUNTIME_ID) throw new Error("the default runtime uses syncManthanLlamaPin");
  const spec = llamaRuntimeSpec(id);
  if (!spec) throw new Error(`unknown llama runtime id: ${id}`);
  const arch = process.arch === "x64" ? "x64" : "arm64";
  const asset = llamaRuntimeAssetName(id, arch);
  const dir = bundledRuntimeDir(id, deps.binRoot);
  const log = deps.log ?? (() => {});
  const vendor = deps.vendors.find((v) => v.asset === asset && /^[a-f0-9]{64}$/i.test(v.sha256)) ?? null;
  const want = vendor ? vendor.sha256.toLowerCase() : ((await deps.expectedSha?.(asset)) ?? null)?.toLowerCase() ?? null;

  const have = locateBundledRuntimeBins(id, deps.binRoot);
  if (have && (want ? installedSha(dir) === want : true)) return { ...have, source: "installed" };

  mkdirSync(deps.binRoot, { recursive: true });
  const tarPath = join(deps.binRoot, asset);

  if (vendor) {
    log(`[llama] unpacking bundled ${id} (${spec.build})`);
    await Bun.write(tarPath, Bun.file(vendor.path));
    const got = sha256Hex(tarPath);
    if (got !== want) {
      rmSync(tarPath, { force: true });
      throw new Error(`bundled llama runtime ${id} is damaged (sha256 ${got}, expected ${want})`);
    }
    await installTarball(id, tarPath, got, deps.binRoot);
    rmSync(tarPath, { force: true });
    const bins = locateBundledRuntimeBins(id, deps.binRoot);
    if (!bins) throw new Error(`bundled ${id} unpacked but llama-server is missing under ${dir}`);
    return { ...bins, source: "embedded" };
  }

  if (!deps.download) throw new Error(`llama runtime ${id} is not bundled in this binary and no download is configured`);
  log(`[llama] downloading ${asset}`);
  const dl = await deps.download(asset, tarPath);
  if (!dl.ok || !existsSync(tarPath)) {
    rmSync(tarPath, { force: true });
    throw new Error(`llama runtime ${id} (${asset}) is not available: ${dl.error || "download failed"}`);
  }
  const expect = want || dl.headerSha?.toLowerCase() || null;
  const got = sha256Hex(tarPath);
  if (!expect || got !== expect) {
    rmSync(tarPath, { force: true });
    throw new Error(
      expect
        ? `sha256 mismatch for ${asset} (expected ${expect}, got ${got})`
        : `refusing ${asset}: no published sha256 to verify it against`,
    );
  }
  await installTarball(id, tarPath, got, deps.binRoot);
  rmSync(tarPath, { force: true });
  const bins = locateBundledRuntimeBins(id, deps.binRoot);
  if (!bins) throw new Error(`${asset} unpacked but llama-server is missing under ${dir}`);
  return { ...bins, source: "download" };
}
