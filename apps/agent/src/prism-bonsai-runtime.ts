/**
 * Ternary Bonsai 2 uses Prism's llama.cpp (PTQ1_0). Stock b11146 refuses
 * that file. This runtime lives beside the slot-checkpoint pin and is
 * started only when the model id is Bonsai 2.
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { LATEST_LLAMA_RUNTIME_ID, LLAMA_RUNTIMES } from "../../../shared/llama-runtimes";
import { manthanStateDir } from "../../../shared/state-dir";

export const PRISM_LLAMA_TAG = "prism-b10770-6684606";
export const PRISM_BONSAI_DIR_NAME = "llama-prism-bonsai";

/**
 * sha256 of each Prism asset we download (GitHub release asset digests for
 * prism-b10770-6684606, checked against a local download 2026-11-27). A download that does
 * not match is deleted and refused.
 */
export const PRISM_LLAMA_SHA256: Record<string, string> = {
  "llama-prism-b10770-6684606-bin-macos-arm64.tar.gz": "3857dd6334583d559e483d57661022159767e3da6b0e605fd85ab3d7b739badb",
  "llama-prism-b10770-6684606-bin-macos-x64.tar.gz": "7ff5d955685a6d780dfb5f05ae9085892ca11a6ed90532cf688e52541ad8152e",
  "llama-prism-b10770-6684606-bin-ubuntu-arm64.tar.gz": "a81696dc1a5f92db4e45ab50e3c26b874e56187c9b582b78efbff30df9305216",
  "llama-prism-b10770-6684606-bin-ubuntu-x64.tar.gz": "6bab40c1778b0bdf64c729dd7f0bbdeda5a4e22b9e2613574c2d342b03ae1e50",
};

/** Throws (and deletes the file) unless `tarPath` is the pinned Prism asset. */
export function verifyPrismTarball(asset: string, tarPath: string): void {
  const want = PRISM_LLAMA_SHA256[asset];
  if (!want) {
    rmSync(tarPath, { force: true });
    throw new Error(`no pinned sha256 for ${asset}; refusing an unverified Prism llama.cpp`);
  }
  const got = createHash("sha256").update(readFileSync(tarPath)).digest("hex");
  if (got !== want) {
    rmSync(tarPath, { force: true });
    throw new Error(`sha256 mismatch for ${asset} (expected ${want}, got ${got})`);
  }
}

export type LlamaRuntimeFlavor = "upstream" | "poolside-laguna" | "prism-bonsai" | "llama-latest";

/** Directory name prefix of the bundled `llama-latest` runtime (<state dir>/bin/llama-<build>/). */
export const LLAMA_LATEST_DIR_PREFIX = `llama-${LLAMA_RUNTIMES[LATEST_LLAMA_RUNTIME_ID]!.build}`;

export function isBonsai2Model(model: string | null | undefined): boolean {
  const id = String(model || "")
    .trim()
    .toLowerCase()
    .replace(/-sharded$/i, "");
  return (
    id === "bonsai-2" ||
    id.startsWith("bonsai-2-") ||
    id === "ternary-bonsai-2" ||
    id.startsWith("ternary-bonsai-2-")
  );
}

/** Which llama.cpp tree this model is allowed to load on. */
export function llamaRuntimeFlavor(
  model: string | null | undefined,
  env: NodeJS.ProcessEnv = process.env,
  /** Catalog runtime id (shared/llama-runtimes.ts). Prism and Poolside still win. */
  runtimeId?: string | null,
): LlamaRuntimeFlavor {
  if (isBonsai2Model(model)) return "prism-bonsai";
  const base: LlamaRuntimeFlavor = runtimeId === LATEST_LLAMA_RUNTIME_ID ? "llama-latest" : "upstream";
  const poolside = (env.LLAMA_POOLSIDE || "").trim();
  if (/^(0|false|off|no)$/i.test(poolside)) return base;
  if (/^(1|true|on|yes)$/i.test(poolside)) return "poolside-laguna";
  const id = String(model || "").toLowerCase();
  if (!id.includes("laguna")) return base;
  const spec = (env.LLAMA_SPEC || "").trim();
  if (/^(0|false|off|no)$/i.test(spec)) return base;
  const type = (env.LLAMA_SPEC_TYPE || "").trim();
  if (type && !/dflash/i.test(type) && !/^(1|true|on|yes)$/i.test(type)) {
    return base;
  }
  return "poolside-laguna";
}

/** A leftover LLAMA_SERVER_BIN from another flavor must not load this model. */
export function llamaBinMatchesFlavor(
  binPath: string,
  flavor: LlamaRuntimeFlavor,
): boolean {
  const n = binPath.replace(/\\/g, "/");
  const prism = n.includes(`/${PRISM_BONSAI_DIR_NAME}/`);
  const pool = n.includes("/llama-poolside-laguna/");
  if (flavor === "prism-bonsai") return prism;
  const latest = n.includes(`/${LLAMA_LATEST_DIR_PREFIX}/`);
  if (flavor === "poolside-laguna") return pool;
  if (flavor === "llama-latest") return latest;
  return !prism && !pool && !latest;
}

export function prismLlamaAsset(
  platform = process.platform,
  arch = process.arch,
): string | null {
  const a = arch === "x64" ? "x64" : arch === "arm64" ? "arm64" : "";
  if (!a) return null;
  if (platform === "darwin") {
    return `llama-${PRISM_LLAMA_TAG}-bin-macos-${a}.tar.gz`;
  }
  if (platform === "linux") {
    return `llama-${PRISM_LLAMA_TAG}-bin-ubuntu-${a}.tar.gz`;
  }
  return null;
}

export function prismLlamaDownloadUrl(
  platform = process.platform,
  arch = process.arch,
): string | null {
  const asset = prismLlamaAsset(platform, arch);
  if (!asset) return null;
  return `https://github.com/PrismML-Eng/llama.cpp/releases/download/${PRISM_LLAMA_TAG}/${asset}`;
}

export function prismBonsaiDir(binRoot?: string): string {
  const root = binRoot || join(manthanStateDir(), "bin");
  return join(root, PRISM_BONSAI_DIR_NAME);
}

function findNamed(dir: string, name: string): string | null {
  const direct = join(dir, name);
  if (existsSync(direct)) return direct;
  let names: string[] = [];
  try {
    names = readdirSync(dir);
  } catch {
    return null;
  }
  for (const child of names) {
    const p = join(dir, child);
    try {
      if (!statSync(p).isDirectory()) continue;
    } catch {
      continue;
    }
    const nested = join(p, name);
    if (existsSync(nested)) return nested;
  }
  return null;
}

export async function ensurePrismBonsaiBins(binRoot?: string): Promise<{
  llamaServer: string;
  rpcServer: string;
}> {
  const dir = prismBonsaiDir(binRoot);
  mkdirSync(dir, { recursive: true });
  const have = findNamed(dir, "llama-server");
  if (have) {
    const rpc =
      findNamed(dir, "ggml-rpc-server") ||
      findNamed(dir, "rpc-server") ||
      have;
    return { llamaServer: have, rpcServer: rpc };
  }

  const url = prismLlamaDownloadUrl();
  const asset = prismLlamaAsset();
  if (!url || !asset) {
    throw new Error(
      `No Prism llama.cpp build for ${process.platform}/${process.arch}. ` +
        `Bonsai 2 is not started on the default pin.`,
    );
  }
  const root = dirname(dir);
  const tarPath = join(root, asset);
  const curl = Bun.which("curl");
  if (!curl) throw new Error("curl not found - needed to download Prism llama.cpp");
  console.log(`[llama] downloading Prism ${PRISM_LLAMA_TAG} → ${dir}`);
  const dl = spawnSync(curl, ["-fL", "--retry", "2", "-o", tarPath, url], {
    stdio: "inherit",
  });
  if (dl.status !== 0 || !existsSync(tarPath)) {
    throw new Error(`failed to download ${url}`);
  }
  verifyPrismTarball(asset, tarPath);
  const tmp = join(root, `.prism-extract-${Date.now()}`);
  mkdirSync(tmp, { recursive: true });
  try {
    const extract = spawnSync("tar", ["-xzf", tarPath, "-C", tmp], {
      stdio: "inherit",
    });
    if (extract.status !== 0) throw new Error("failed to extract Prism llama.cpp");
    const server = findNamed(tmp, "llama-server");
    if (!server) throw new Error("Prism tarball has no llama-server");
    const srcDir = dirname(server);
    for (const name of readdirSync(srcDir)) {
      cpSync(join(srcDir, name), join(dir, name), { recursive: true });
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
  const server = findNamed(dir, "llama-server");
  if (!server) throw new Error(`Prism llama-server missing under ${dir}`);
  const rpc =
    findNamed(dir, "ggml-rpc-server") || findNamed(dir, "rpc-server") || server;
  return { llamaServer: server, rpcServer: rpc };
}
