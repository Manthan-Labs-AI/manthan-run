/**
 * Apple Silicon MLX process. Weights, venv, prompt-cache flags, and spawn
 * argv only. The agent posts the same body it posts to llama-server.
 */
// The `*.py` text-import declaration travels with this file, so a program that reaches it through
// the extension registry (not only apps/agent's own tsconfig) still typechecks.
/// <reference path="./text-imports.d.ts" />
import { spawn, spawnSync } from "node:child_process";
import { killProcessTree } from "../../../shared/process-kill";
import { createServer } from "node:net";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import serverPy from "../mlx/manthan_mlx_server.py" with { type: "text" };
import contractPy from "../mlx/manthan_mlx_contract.py" with { type: "text" };
import { homedir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { MLX_VENDOR_FILES } from "../mlx/vendor-bundle";
import { isMlxPack, MLX_CHAT_TEMPLATE_FILE, mlxDeclForCanonicalId, mlxPinProblem, mlxQualificationFor, planMlxContext, type MlxPack } from "../../../shared/mac-mlx";
import { getModelNativeLimits } from "../../../shared/model-limits";
import {
  appendManthanDebugServerLine,
  manthanDebugEnabled,
  setManthanDebugRuntimeMeta,
} from "./debug-dump";
import { agentChildStdio, agentQuietMode } from "./quiet-console";
import { engineOwnsGroup, killEngineNow, trackEngine } from "./engine-process";
import {
  isEnterpriseUxActive,
  setUxDownloadProgress,
  setUxStage,
} from "./enterprise-ux";
import { manthanStateDir } from "../../../shared/state-dir";
import { isLocalMode } from "./run-mode";

/** Checked on Python 3.11+. Bump these on purpose. Do not float. */
export const MLX_PIP_PINS = {
  mlx: "0.32.3",
  "mlx-metal": "0.32.3",
  "mlx-lm": "0.32.0",
  "mlx-vlm": "0.7.6",
  huggingface_hub: "2.2.0",
} as const;

function pinSpec(name: keyof typeof MLX_PIP_PINS): string {
  return `${name}==${MLX_PIP_PINS[name]}`;
}

function pinsMatch(python: string, names: (keyof typeof MLX_PIP_PINS)[]): boolean {
  const need = Object.fromEntries(names.map((name) => [name, MLX_PIP_PINS[name]]));
  const script = `import importlib.metadata as m
need = ${JSON.stringify(need)}
for name, ver in need.items():
    if m.version(name) != ver:
        raise SystemExit(1)
`;
  return spawnSync(python, ["-c", script], { encoding: "utf8", env: isolatedPythonEnv() }).status === 0;
}

/**
 * Environment for the Manthan MLX Python: the user's own Python and pip settings (PYTHONHOME,
 * PYTHONPATH, PYTHONSTARTUP, PIP_USER, PIP_TARGET, PIP_CONFIG_FILE, ...) never reach it, and user
 * site-packages stay out. `extra` is applied last (the server sets its own PYTHONPATH).
 */
export function isolatedPythonEnv(base: NodeJS.ProcessEnv = process.env, extra: Record<string, string> = {}): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(base)) {
    if (v === undefined || k.startsWith("PYTHON") || k.startsWith("PIP_")) continue;
    out[k] = v;
  }
  return { ...out, PYTHONNOUSERSITE: "1", PIP_CONFIG_FILE: "/dev/null", ...extra };
}

export function mlxHome(env: NodeJS.ProcessEnv = process.env): string {
  return env.HOME?.trim() || env.USERPROFILE?.trim() || homedir();
}

export function mlxVenvPython(env: NodeJS.ProcessEnv = process.env): string {
  return join(manthanStateDir(env), "mlx-venv", "bin", "python");
}

/** Interpreter shipped for MLX. The Mac's system Python is not used. */
export const MLX_PYTHON = {
  version: "3.12.15",
  tag: "20261009",
} as const;

export function mlxPythonAsset(arch: "arm64" | "x64"): string {
  const cpu = arch === "arm64" ? "aarch64" : "x86_64";
  return `cpython-${MLX_PYTHON.version}+${MLX_PYTHON.tag}-${cpu}-apple-darwin-install_only.tar.gz`;
}

export function mlxPythonUrl(arch: "arm64" | "x64"): string {
  return `https://github.com/astral-sh/python-build-standalone/releases/download/${MLX_PYTHON.tag}/${mlxPythonAsset(arch)}`;
}

function mlxManagedPython(env: NodeJS.ProcessEnv): string {
  return join(manthanStateDir(env), "python", "bin", "python3");
}

async function copyBundled(file: { name: string; path: string }, dest: string): Promise<void> {
  const src = Bun.file(file.path);
  const size = src.size;
  if (size <= 0) throw new Error(`bundled MLX file is empty: ${file.name}`);
  if (existsSync(dest) && statSync(dest).size === size) return;
  mkdirSync(dirname(dest), { recursive: true });
  await Bun.write(dest, src);
  if (!existsSync(dest) || statSync(dest).size !== size) {
    rmSync(dest, { force: true });
    throw new Error(`failed to unpack bundled MLX file: ${file.name}`);
  }
}

async function bundledPythonTar(env: NodeJS.ProcessEnv): Promise<string | null> {
  const file = MLX_VENDOR_FILES.find((item) => item.name === "python.tar.gz");
  if (!file) return null;
  const dest = join(manthanStateDir(env), "python.tar.gz");
  await copyBundled(file, dest);
  return dest;
}

async function bundledWheelDir(env: NodeJS.ProcessEnv): Promise<string | null> {
  const wheels = MLX_VENDOR_FILES.filter((item) => item.name.startsWith("wheels/"));
  if (wheels.length === 0) return null;
  const dir = join(manthanStateDir(env), "mlx-wheels");
  for (const file of wheels) {
    await copyBundled(file, join(dir, file.name.slice("wheels/".length)));
  }
  return dir;
}

export async function installBundledPackages(
  python: string,
  packages: string[],
  env: NodeJS.ProcessEnv = process.env,
  opts?: { quiet?: boolean },
): Promise<void> {
  const pip = await pipInstall(python, packages, env, opts);
  if (pip.status !== 0) {
    throw new Error(`pip install failed (exit ${pip.status ?? pip.signal})`);
  }
}

async function pipInstall(
  python: string,
  packages: string[],
  env: NodeJS.ProcessEnv,
  opts?: { quiet?: boolean },
): Promise<{ status: number | null; signal: NodeJS.Signals | null }> {
  const wheels = await bundledWheelDir(env);
  const args = ["-m", "pip", "install"];
  if (wheels) args.push("--no-index", "--find-links", wheels);
  args.push(...packages);
  return runVisible(python, args, { quiet: opts?.quiet });
}

function bundledRuntime(): boolean {
  return MLX_VENDOR_FILES.some((item) => item.name === "python.tar.gz");
}

/** Standalone CPython 3.12. Does not create or modify <state dir>/mlx-venv. */
export async function ensureManagedPython(env: NodeJS.ProcessEnv = process.env): Promise<string> {
  const python = mlxManagedPython(env);
  if (existsSync(python)) {
    if (pythonMinor(python) === 12) return python;
    rmSync(join(manthanStateDir(env), "python"), { recursive: true, force: true });
  }
  const arch = process.arch === "arm64" ? "arm64" : "x64";
  const root = manthanStateDir(env);
  mkdirSync(root, { recursive: true });
  const bundled = await bundledPythonTar(env);
  const tarPath = bundled || join(root, mlxPythonAsset(arch));
  if (!bundled) {
    let haveTar = false;
    try {
      haveTar = statSync(tarPath).size > 20_000_000;
    } catch {
      haveTar = false;
    }
    if (!haveTar) {
      console.log("Downloading Python for MLX…");
      const curl = await runVisible("curl", ["-fL", "--retry", "3", "-o", tarPath, mlxPythonUrl(arch)]);
      if (curl.status !== 0) {
        throw new Error(`Python download failed (exit ${curl.status ?? curl.signal})`);
      }
    }
  } else {
    console.log("Installing bundled Python for MLX…");
  }
  console.log("Extracting Python for MLX…");
  rmSync(join(root, "python"), { recursive: true, force: true });
  const extracted = await runVisible("tar", ["-xzf", tarPath, "-C", root]);
  rmSync(tarPath, { force: true });
  if (extracted.status !== 0 || !existsSync(python)) {
    throw new Error(`Python extract failed (exit ${extracted.status ?? extracted.signal})`);
  }
  return python;
}

function pythonMinor(python: string): number | null {
  const r = spawnSync(python, ["-c", "import sys; print(sys.version_info[1])"], {
    encoding: "utf8",
  });
  const n = Number((r.stdout || "").trim());
  return r.status === 0 && Number.isFinite(n) ? n : null;
}

export function mlxModelDir(modelId: string, env: NodeJS.ProcessEnv = process.env): string {
  return join(manthanStateDir(env), "models", "mlx", modelId);
}

export function mlxCacheDir(env: NodeJS.ProcessEnv = process.env): string {
  return (
    env.INFER_POOL_MLX_CACHE_DIR?.trim() ||
    join(manthanStateDir(env), "mlx-cache")
  );
}

const MLX_PY_FILES: Record<string, string> = {
  "manthan_mlx_server.py": serverPy,
  "manthan_mlx_contract.py": contractPy,
};

export function mlxScriptDir(env: NodeJS.ProcessEnv = process.env): string {
  return join(manthanStateDir(env), "mlx");
}

/** Copy the embedded server out of the binary. Python cannot open /$bunfs paths. */
export function ensureMlxScripts(env: NodeJS.ProcessEnv = process.env): string {
  const dir = mlxScriptDir(env);
  mkdirSync(dir, { recursive: true });
  for (const [name, body] of Object.entries(MLX_PY_FILES)) {
    const path = join(dir, name);
    const next = body.endsWith("\n") ? body : `${body}\n`;
    if (!existsSync(path) || readFileSync(path, "utf8") !== next) {
      writeFileSync(path, next);
    }
  }
  return dir;
}

export function mlxServerScriptPath(env: NodeJS.ProcessEnv = process.env): string {
  return join(mlxScriptDir(env), "manthan_mlx_server.py");
}

export function mlxPackForModel(modelId: string): MlxPack {
  // A local-serve qualification with a valid pin (shared/mac-mlx.ts) names the pinned commit.
  const q = mlxQualificationFor(modelId);
  if (q.status !== "unavailable" && !mlxPinProblem(q) && q.hfRepo && q.revision) {
    return { hfRepo: q.hfRepo, revision: q.revision };
  }
  const decl = mlxDeclForCanonicalId(modelId.trim().toLowerCase());
  if (!isMlxPack(decl)) {
    throw new Error(
      decl
        ? `MLX is not available for ${modelId}: ${decl.unavailable}`
        : `MLX is not available for ${modelId}.`,
    );
  }
  return decl;
}

/**
 * In-RAM LRU, same idea as llama --cache-ram 8192. `budgetBytes` is the
 * machine-sized default from planMlxContext; MLX_PROMPT_CACHE_BYTES overrides.
 */
export function mlxPromptCacheArgs(
  env: NodeJS.ProcessEnv = process.env,
  budgetBytes?: number,
): string[] {
  const bytesRaw = (env.MLX_PROMPT_CACHE_BYTES || "").trim();
  const bytes =
    bytesRaw ||
    String(
      budgetBytes && Number.isFinite(budgetBytes) && budgetBytes > 0
        ? Math.floor(budgetBytes)
        : 8192 * 1024 * 1024,
    );
  const size = (env.MLX_PROMPT_CACHE_SIZE || "").trim() || "10";
  return ["--prompt-cache-size", size, "--prompt-cache-bytes", bytes];
}

/**
 * Default on-disk snapshot budget across every conversation (one Qwen3.5 9B snapshot is ~630 MB).
 * 2 GiB and a 16 GiB free-disk floor (decided 9 Dec 2026).
 */
export const MLX_DISK_CACHE_DEFAULT_BYTES = 2 * 1024 ** 3;
/**
 * Default free space a snapshot write must leave on the cache volume; below it the write is skipped.
 * The server counts the temporary file of its atomic write next to the snapshot it replaces.
 */
export const MLX_DISK_FREE_FLOOR_DEFAULT_BYTES = 16 * 1024 ** 3;

/**
 * On-disk prompt-cache bound (`--disk-cache-bytes`, least recently used conversation evicted
 * first) and free-disk guard (`--disk-free-floor-bytes`). The RAM budget does not bound disk.
 * MLX_DISK_CACHE_BYTES / MLX_DISK_FREE_FLOOR_BYTES override; 0 disables either.
 */
export function mlxDiskCacheArgs(env: NodeJS.ProcessEnv = process.env): string[] {
  const pick = (raw: string | undefined, fallback: number): string => {
    const n = Number((raw || "").trim());
    return (raw || "").trim() !== "" && Number.isFinite(n) && n >= 0 ? String(Math.floor(n)) : String(fallback);
  };
  return [
    "--disk-cache-bytes",
    pick(env.MLX_DISK_CACHE_BYTES, MLX_DISK_CACHE_DEFAULT_BYTES),
    "--disk-free-floor-bytes",
    pick(env.MLX_DISK_FREE_FLOOR_BYTES, MLX_DISK_FREE_FLOOR_DEFAULT_BYTES),
  ];
}

export function mlxWeightDownloadArgv(
  python: string,
  pack: MlxPack,
  dir: string,
): string[] {
  return [
    python,
    "-c",
    "from huggingface_hub import snapshot_download; snapshot_download(repo_id=__import__('sys').argv[1], revision=__import__('sys').argv[2], local_dir=__import__('sys').argv[3])",
    pack.hfRepo,
    pack.revision,
    dir,
  ];
}

/** Bytes already on disk for an MLX download, including the Hugging Face partial file. */
export function mlxDownloadBytes(dir: string): { bytes: number; total: number | null } {
  let bytes = 0;
  const cache = join(dir, ".cache", "huggingface", "download");
  try {
    for (const name of readdirSync(cache)) {
      if (!name.endsWith(".incomplete")) continue;
      bytes += statSync(join(cache, name)).size;
    }
  } catch {
    // download cache not created yet
  }
  try {
    for (const name of readdirSync(dir)) {
      if (!name.endsWith(".safetensors")) continue;
      bytes += statSync(join(dir, name)).size;
    }
  } catch {
    // dir not created yet
  }
  let total: number | null = null;
  try {
    const index = JSON.parse(readFileSync(join(dir, "model.safetensors.index.json"), "utf8")) as {
      metadata?: { total_size?: number };
    };
    const n = Number(index.metadata?.total_size);
    if (n > 0) total = n;
  } catch {
    total = null;
  }
  return { bytes, total };
}

export function mlxWeightsReady(dir: string): boolean {
  if (!existsSync(join(dir, "config.json"))) return false;
  const indexPath = join(dir, "model.safetensors.index.json");
  if (existsSync(indexPath)) {
    try {
      const index = JSON.parse(readFileSync(indexPath, "utf8")) as {
        weight_map?: Record<string, string>;
      };
      const shards = new Set(Object.values(index.weight_map || {}));
      if (!shards.size) return false;
      for (const name of shards) {
        if (!name || !existsSync(join(dir, name))) return false;
      }
      return true;
    } catch {
      return false;
    }
  }
  if (existsSync(join(dir, "model.safetensors"))) return true;
  try {
    return readdirSync(dir).some((name) => name.endsWith(".safetensors"));
  } catch {
    return false;
  }
}

/** Terminal keeps every byte; the debug archive gets each complete line. */
async function mirrorServerStderr(
  stream: ReadableStream<Uint8Array>,
  echo: boolean,
): Promise<void> {
  const decoder = new TextDecoder();
  let pending = "";
  const reader = stream.getReader();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (value) {
        if (echo) process.stderr.write(value);
        pending += decoder.decode(value, { stream: true });
        const lines = pending.split("\n");
        pending = lines.pop() ?? "";
        for (const line of lines) {
          if (line.trim()) appendManthanDebugServerLine(line);
        }
      }
      if (done) break;
    }
    if (pending.trim()) appendManthanDebugServerLine(pending);
  } catch {
    // server exited; nothing more to copy
  }
}

function runVisible(
  command: string,
  args: string[],
  opts?: { quiet?: boolean },
): Promise<{ status: number | null; signal: NodeJS.Signals | null }> {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      stdio: opts?.quiet ? "ignore" : "inherit",
      env: isolatedPythonEnv(process.env, {
        PYTHONUNBUFFERED: "1",
        ...(opts?.quiet ? { HF_HUB_DISABLE_PROGRESS_BARS: "1" } : {}),
      }),
    });
    const stop = () => {
      if (child.pid && child.pid > 1) killProcessTree(child.pid, "SIGKILL");
    };
    const clear = () => {
      process.removeListener("SIGINT", stop);
      process.removeListener("SIGTERM", stop);
    };
    // Manthan's own SIGINT handler exits without killing this child. Run first.
    process.prependListener("SIGINT", stop);
    process.prependListener("SIGTERM", stop);
    child.once("error", (err) => {
      clear();
      reject(err);
    });
    child.once("exit", (code, signal) => {
      clear();
      resolve({ status: code, signal });
    });
  });
}

export function mlxServeArgv(opts: {
  python: string;
  modelId: string;
  modelPath: string;
  host: string;
  port: number;
  ctx: number;
  pack: MlxPack;
  env?: NodeJS.ProcessEnv;
  promptCacheBytes?: number;
}): string[] {
  return [
    opts.python,
    mlxServerScriptPath(opts.env),
    "--model",
    opts.modelPath,
    "--model-id",
    opts.modelId,
    "--revision",
    opts.pack.revision,
    ...(opts.pack.loader ? ["--loader", opts.pack.loader] : []),
    "--host",
    opts.host,
    "--port",
    String(opts.port),
    "--ctx",
    String(opts.ctx),
    "--cache-dir",
    mlxCacheDir(opts.env),
    ...mlxPromptCacheArgs(opts.env, opts.promptCacheBytes),
    ...mlxDiskCacheArgs(opts.env),
    ...mlxCacheLimitArgs(opts.env),
    ...mlxChatTemplateArgs(opts.modelId, opts.modelPath),
  ];
}

/**
 * `--chat-template-file` only for a model whose MLX pin names a chat template (Gemma 4 26B-A4B:
 * Google's, the template llama.cpp renders from the GGUF). The file was downloaded and checked with
 * the weights (scripts/manthan-mlx-install.ts); the server checks the sha256 again before use.
 * Every other model keeps its conversion's template and gets no flag.
 */
export function mlxChatTemplateArgs(modelId: string, modelPath: string): string[] {
  const t = mlxQualificationFor(modelId).chatTemplate;
  if (!t) return [];
  return ["--chat-template-file", join(modelPath, MLX_CHAT_TEMPLATE_FILE), "--chat-template-sha256", t.sha256];
}

/** Env of a local serve whose MLX memory plan capped the allocator cache (shared/mlx-memory-plan.ts). */
export const MLX_CACHE_LIMIT_ENV = "MANTHAN_MLX_CACHE_LIMIT_BYTES";
/** A local serve downloaded and checked the weights itself: load them from here, never download. */
export const MLX_VERIFIED_MODEL_DIR_ENV = "MANTHAN_MLX_MODEL_DIR";
/** A local serve installed the locked runtime: use it as is, never install anything. */
export const MLX_LOCKED_RUNTIME_ENV = "MANTHAN_MLX_LOCKED_RUNTIME";

/** `--cache-limit-bytes` only when the plan set one; otherwise no flag (the server keeps MLX's default). */
export function mlxCacheLimitArgs(env: NodeJS.ProcessEnv = process.env): string[] {
  const n = Number((env[MLX_CACHE_LIMIT_ENV] || "").trim());
  return Number.isFinite(n) && n > 0 ? ["--cache-limit-bytes", String(Math.floor(n))] : [];
}

function freePort(start: number): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.once("error", () => {
      if (start >= 8100) {
        reject(new Error(`no free port from ${start - 20} to 8100`));
        return;
      }
      resolve(freePort(start + 1));
    });
    server.listen(start, "127.0.0.1", () => {
      const addr = server.address();
      const port = typeof addr === "object" && addr ? addr.port : start;
      server.close(() => resolve(port));
    });
  });
}

export async function ensureMlxVenv(env: NodeJS.ProcessEnv = process.env): Promise<string> {
  const python = mlxVenvPython(env);
  const venv = join(manthanStateDir(env), "mlx-venv");
  const minor = existsSync(python) ? pythonMinor(python) : null;
  const usableMinor = bundledRuntime() ? minor === 12 : minor != null && minor >= 11;
  if (existsSync(python) && usableMinor) {
    const hub = spawnSync(python, ["-c", "import huggingface_hub"], { encoding: "utf8" });
    if (hub.status !== 0) {
      console.log("Installing huggingface_hub for MLX weight download…");
      const pip = await pipInstall(python, [pinSpec("huggingface_hub")], env);
      if (pip.status !== 0) {
        throw new Error(`pip install huggingface_hub failed (exit ${pip.status ?? pip.signal})`);
      }
    }
    await ensureMlxLm(python, env);
    return python;
  }
  const base = await ensureManagedPython(env);
  if (existsSync(python)) {
    console.log(
      `Replacing the MLX environment. Python 3.${minor ?? "?"} cannot install current MLX. Using ${base}.`,
    );
    rmSync(venv, { recursive: true, force: true });
  }
  mkdirSync(manthanStateDir(env), { recursive: true });
  const created = spawnSync(base, ["-m", "venv", venv], { encoding: "utf8" });
  if (created.status !== 0) {
    throw new Error(
      `${base} -m venv failed: ${created.stderr || created.stdout || created.status}`,
    );
  }
  console.log(
    bundledRuntime()
      ? "Installing bundled MLX (mlx, mlx-lm)…"
      : "Installing MLX (mlx, mlx-lm). This is the first run and can take several minutes…",
  );
  const pip = await pipInstall(
    python,
    [pinSpec("mlx"), pinSpec("mlx-lm"), pinSpec("huggingface_hub")],
    env,
  );
  if (pip.status !== 0) {
    throw new Error(`pip install mlx mlx-lm failed (exit ${pip.status ?? pip.signal})`);
  }
  await ensureMlxLm(python, env);
  return python;
}

/** Install the pinned mlx and mlx-lm. An older venv stays on its versions until this runs. */
async function ensureMlxLm(python: string, env: NodeJS.ProcessEnv): Promise<void> {
  if (pinsMatch(python, ["mlx", "mlx-lm"])) return;
  console.log(`Installing mlx ${MLX_PIP_PINS.mlx} and mlx-lm ${MLX_PIP_PINS["mlx-lm"]}…`);
  const pip = await pipInstall(python, [pinSpec("mlx"), pinSpec("mlx-lm")], env);
  if (pip.status !== 0) {
    throw new Error(`pip install mlx mlx-lm failed (exit ${pip.status ?? pip.signal})`);
  }
}

async function ensureMlxVlm(python: string): Promise<void> {
  if (pinsMatch(python, ["mlx-vlm"])) return;
  console.log(`Installing mlx-vlm ${MLX_PIP_PINS["mlx-vlm"]}…`);
  const pip = await runVisible(python, ["-m", "pip", "install", pinSpec("mlx-vlm")]);
  if (pip.status !== 0) {
    throw new Error(`pip install mlx-vlm failed (exit ${pip.status ?? pip.signal})`);
  }
}

async function ensureMlxWeights(python: string, dir: string, pack: MlxPack): Promise<void> {
  if (mlxWeightsReady(dir)) return;
  mkdirSync(dir, { recursive: true });
  console.log(`Downloading MLX weights ${pack.hfRepo}…`);
  setUxStage("weights", "active", "downloading weights");
  let stopWatch = false;
  const watch = (async () => {
    while (!stopWatch) {
      const { bytes, total } = mlxDownloadBytes(dir);
      setUxDownloadProgress({
        bytes,
        totalBytes: total,
        resuming: bytes > 0,
      });
      await Bun.sleep(400);
    }
  })();
  const argv = mlxWeightDownloadArgv(python, pack, dir);
  const downloaded = await runVisible(argv[0]!, argv.slice(1), {
    quiet: isEnterpriseUxActive(),
  });
  stopWatch = true;
  await watch;
  if (downloaded.status !== 0 || !mlxWeightsReady(dir)) {
    throw new Error(
      `MLX weight download failed for ${pack.hfRepo} (exit ${downloaded.status ?? downloaded.signal})`,
    );
  }
}

export async function ensureMlxFullRuntime(modelId: string): Promise<{
  modelId: string;
  modelFamily: string;
  llamaUrl: string;
  modelPath: string;
  port: number;
  shardRole: "full";
  parallelSlots: number;
  safeParallelSlots: number;
  runtimeKind: "mlx";
  contextN: number;
  stop: (opts?: { force?: boolean }) => void;
  alive: () => boolean;
}> {
  if (process.platform !== "darwin" || process.arch !== "arm64") {
    throw new Error("MLX requires Apple Silicon.");
  }
  const id = modelId.trim().toLowerCase();
  const pack = mlxPackForModel(id);
  if (pack.loader === "video") {
    throw new Error(`${id} uses the video runtime, not the text MLX server`);
  }
  const lockedRuntime = /^(1|true|yes|on)$/i.test((process.env[MLX_LOCKED_RUNTIME_ENV] || "").trim());
  const verifiedDir = (process.env[MLX_VERIFIED_MODEL_DIR_ENV] || "").trim();
  let python: string;
  if (lockedRuntime) {
    // The CLI installed and checked the locked runtime: install nothing here (no unpinned pip).
    python = mlxVenvPython();
    if (!existsSync(python) || !pinsMatch(python, ["mlx", "mlx-lm"])) {
      throw new Error("The MLX runtime is missing or not the pinned version. Run `manthan serve` again with the network on.");
    }
    if (pack.loader === "vlm" && !pinsMatch(python, ["mlx-vlm"])) {
      throw new Error(`${id} needs mlx-vlm, which the locked MLX runtime does not include.`);
    }
  } else {
    python = await ensureMlxVenv();
    if (pack.loader === "vlm") await ensureMlxVlm(python);
  }
  const modelPath = verifiedDir || mlxModelDir(id);
  if (verifiedDir) {
    // Checked by sha256 before this process started: never download or replace them here.
    if (!mlxWeightsReady(modelPath)) throw new Error(`MLX weights are not complete in ${modelPath}.`);
  } else {
    await ensureMlxWeights(python, modelPath, pack);
  }
  mkdirSync(mlxCacheDir(), { recursive: true });
  const requested = Number(process.env.LLAMA_CTX || process.env.MANTHAN_CONTEXT_LIMIT || 32768);
  const ramTotalGb = totalmem() / 1024 ** 3;
  const weightGb = getModelNativeLimits(id).weightGbApprox ?? 0;
  const planned = planMlxContext({
    ramTotalGb,
    weightGb,
    requestedCtx: Number.isFinite(requested) ? requested : 32768,
    // Local serve planned this context (memory plan) and told the client: use it as given.
    exact: isLocalMode() && (process.env.MANTHAN_LOCAL_MEMORY_PLAN || "").trim() === "1",
  });
  console.log(planned.note);
  const host = process.env.LLAMA_HOST?.trim() || "127.0.0.1";
  const port = process.env.LLAMA_PORT?.trim()
    ? Number(process.env.LLAMA_PORT)
    : await freePort(8080);
  if (mlxQualificationFor(id).chatTemplate && !existsSync(join(modelPath, MLX_CHAT_TEMPLATE_FILE))) {
    // Never render with the conversion's template in its place.
    throw new Error(`The pinned chat template for ${id} is missing from ${modelPath}. Run \`manthan serve\` again with the network on.`);
  }
  const scriptDir = ensureMlxScripts();
  const argv = mlxServeArgv({
    python,
    modelId: id,
    modelPath,
    host,
    port,
    ctx: planned.ctx,
    pack,
    promptCacheBytes: planned.promptCacheBytes,
  });
  // Same stdio rule as llama-server: quiet mode (the status panel) swallows
  // the server's output, since any stray line breaks the panel redraw. With
  // --debug the stderr (cache hits, saves, failures) is copied into the job
  // archive instead, and echoed to the terminal only when not quiet.
  const debug = manthanDebugEnabled();
  const stdio = agentChildStdio();
  const { child, stop, forget } = spawnMlxServer(argv, {
    stdout: stdio.stdout,
    stderr: debug ? "pipe" : stdio.stderr,
    env: isolatedPythonEnv(process.env, { PYTHONPATH: scriptDir }),
    port,
  });
  if (debug && child.stderr instanceof ReadableStream) {
    void mirrorServerStderr(child.stderr, !agentQuietMode());
  }
  const llamaUrl = `http://${host}:${port}`;
  const deadline = Date.now() + 30 * 60_000;
  let ready = false;
  while (Date.now() < deadline) {
    if (child.exitCode != null) {
      forget();
      throw new Error(`mlx server exited (${child.exitCode}) before /health`);
    }
    try {
      const res = await fetch(`${llamaUrl}/health`, { signal: AbortSignal.timeout(2000) });
      if (res.ok) {
        ready = true;
        break;
      }
    } catch {
      // still loading weights
    }
    await Bun.sleep(1000);
  }
  if (!ready) {
    stop();
    throw new Error(`mlx server did not become ready at ${llamaUrl}`);
  }
  setManthanDebugRuntimeMeta({
    runtimeKind: "mlx",
    mlx: {
      modelId: id,
      hfRepo: pack.hfRepo,
      revision: pack.revision,
      loader: pack.loader,
      pins: MLX_PIP_PINS,
      ctx: planned.ctx,
      port,
    },
  });
  return {
    modelId: id,
    modelFamily: id,
    llamaUrl,
    modelPath,
    port,
    shardRole: "full",
    parallelSlots: 1,
    safeParallelSlots: 1,
    runtimeKind: "mlx",
    contextN: planned.ctx,
    stop,
    alive: () => child.exitCode == null,
  };
}

/**
 * Start the MLX server process. Local mode: like llama-server it leads its own process group and is
 * recorded (engine-process.ts), so the agent's shutdown and the wrapper's reap stop it even when the
 * agent is interrupted during the weight load, before the start function returns; an exit hook
 * covers process.exit. Connected mode keeps the plain child.
 */
export function spawnMlxServer(
  argv: string[],
  opts: { stdout: "inherit" | "ignore" | "pipe"; stderr: "inherit" | "ignore" | "pipe"; env: Record<string, string | undefined>; port: number },
): { child: ReturnType<typeof Bun.spawn>; stop: () => void; forget: () => void } {
  const ownGroup = engineOwnsGroup();
  const child = Bun.spawn(argv, {
    stdout: opts.stdout,
    stderr: opts.stderr,
    env: opts.env,
    ...(ownGroup ? { detached: true } : {}),
  });
  const onExit = () => killEngineNow(child, true);
  if (ownGroup) {
    trackEngine(child, { group: true, port: opts.port });
    process.on("exit", onExit);
  }
  const forget = () => {
    if (ownGroup) process.off("exit", onExit);
  };
  const stop = () => {
    if (ownGroup) {
      killEngineNow(child, true);
      forget();
      return;
    }
    try {
      child.kill();
    } catch {
      // already gone
    }
  };
  return { child, stop, forget };
}

export function mlxContextForModel(opts: {
  modelId: string;
  requestedCtx: number;
  ramTotalGb: number;
  weightGb: number;
}): { ctx: number; note: string } {
  return planMlxContext({
    ramTotalGb: opts.ramTotalGb,
    weightGb: opts.weightGb,
    requestedCtx: opts.requestedCtx,
  });
}
