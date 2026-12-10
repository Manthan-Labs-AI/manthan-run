/**
 * MLX runtime and MLX weights for a local `serve` (open-source Manthan Run): what is downloaded,
 * from where, and how each byte is checked. Nothing here runs at build time; the binary carries
 * only this lock (text), so the reproducible build stays offline and its identity is unchanged.
 *
 * Runtime: the standalone CPython 3.12 the account build uses (apps/agent/src/mlx-runtime.ts
 * MLX_PYTHON) and the closed wheel set of mlx, mlx-metal, mlx-lm and huggingface_hub for Python 3.12
 * on macOS arm64, each pinned by size and sha256. The wheels are downloaded by Manthan's own
 * downloader, checked, then installed with `pip --no-index --require-hashes --no-deps` from that
 * folder only, so pip never resolves or fetches anything itself. The agent's ensureMlxVenv then
 * finds the pinned versions and installs nothing.
 *
 * Weights: every file of the pinned conversion (shared/mac-mlx.ts MLX_QUALIFICATION_BY_ID) from the
 * pinned commit, each checked by size and sha256 before it is used; a model without a valid pin is
 * never downloaded. The agent is pointed at the checked folder and never downloads weights itself.
 */
import { existsSync, mkdirSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { join } from "node:path";
import { MLX_CHAT_TEMPLATE_FILE, mlxPinProblem, type MlxChatTemplatePin, type MlxQualification } from "../shared/mac-mlx";
import { manthanStateDir } from "../shared/state-dir";
import { sha256FileStream } from "../apps/agent/src/mac-hardware";
import { isOffline, offlineRefusal } from "../apps/agent/src/run-mode";
import { isolatedPythonEnv, MLX_PIP_PINS, MLX_PYTHON, mlxModelDir, mlxPythonAsset, mlxPythonUrl, mlxVenvPython } from "../apps/agent/src/mlx-runtime";

export type LockedFile = { file: string; sizeBytes: number; sha256: string };

/**
 * The pinned runtime. Hashes were taken from the files of the account build's MLX payload
 * (`MANTHAN_PACK_MLX=1`, 26 Nov 2026), which `pip download` resolved for these exact pins.
 */
export const MLX_RUNTIME_LOCK = {
  python: {
    file: mlxPythonAsset("arm64"),
    url: mlxPythonUrl("arm64"),
    version: MLX_PYTHON.version,
    sizeBytes: 25_165_569,
    sha256: "83dcb04777c798bd95f3687acf9ae84b09860272ee6bdfb05be8bcf9447f75b8",
  },
  pins: MLX_PIP_PINS,
  wheels: [
    { file: "annotated_doc-0.0.7-py3-none-any.whl", sizeBytes: 5286, sha256: "6bc31bbbec6dfaaedc1676dbc11dbda96fe22a2b5c400e9ebad113fec44a9dc6" },
    { file: "annotated_types-0.8.0-py3-none-any.whl", sizeBytes: 13427, sha256: "f072f4d804ea359e4eaf198b1af7a8b0943881a87f31bb764f8bf219bb9419e0" },
    { file: "anyio-4.16.0-py3-none-any.whl", sizeBytes: 134521, sha256: "c66ae634e0b8228396b801741beb3294326d4b6102f7bba4041c0dfb58c29026" },
    { file: "click-8.5.1-py3-none-any.whl", sizeBytes: 126163, sha256: "8bb5376d2006950386f8c6427613334a2acadc5f559cb80e638d00b4df957e37" },
    { file: "filelock-4.3.1-py3-none-any.whl", sizeBytes: 244559, sha256: "79e43df8e9fe509cd83a3899a7c186c8077cbbe4d200a1ed3705c2f3bb6bc487" },
    { file: "fsspec-2026.9.0-py3-none-any.whl", sizeBytes: 221738, sha256: "8dd6e646e99ea382bd85f97a45e6b526a442d79423a7dc673f1e2756d05fcb5f" },
    { file: "h11-0.16.0-py3-none-any.whl", sizeBytes: 37515, sha256: "63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86" },
    { file: "hf_xet-1.8.0-cp38-abi3-macosx_11_0_arm64.whl", sizeBytes: 3600947, sha256: "3e8934784425781f0f779b91044df441f3a7af4dab47375d7e3aeaecbb8eecb4" },
    { file: "httpcore2-2.16.2-py3-none-any.whl", sizeBytes: 85551, sha256: "16051ae2a42f776007543f32de9349a317b23d2cbb4e1456b4bac0e88b87419a" },
    { file: "httpx2-2.16.2-py3-none-any.whl", sizeBytes: 97893, sha256: "f05c13aade4c45dbf1c9060647a1058f0acad62398fad96e741269edb33d46f5" },
    { file: "huggingface_hub-2.2.0-py3-none-any.whl", sizeBytes: 839884, sha256: "1667f145dc56dc210d60966069397df9ecfca9607a5d43db88b308c89dae56b3" },
    { file: "idna-3.20-py3-none-any.whl", sizeBytes: 69583, sha256: "ab7ae7122974553370f0bdb919e1a960b2cd1bc1ef0276416d896db81c14582c" },
    { file: "jinja2-3.1.6-py3-none-any.whl", sizeBytes: 134899, sha256: "85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67" },
    { file: "markdown_it_py-4.3.0-py3-none-any.whl", sizeBytes: 96951, sha256: "7aa1511a46c39138de78d9eba92ce47e63124d8003fc98b3a351909e04239efa" },
    { file: "markupsafe-3.0.4-cp312-cp312-macosx_11_0_arm64.whl", sizeBytes: 12050, sha256: "0930db9bdc62d22944e10b066448bb65dc9abe9112880c7cab8da54db4284d5f" },
    { file: "mdurl-0.1.2-py3-none-any.whl", sizeBytes: 9979, sha256: "84008a41e51615a49fc9966191ff91509e3c40b939176e643fd50a5c2196b8f8" },
    { file: "mlx_lm-0.32.0-py3-none-any.whl", sizeBytes: 513667, sha256: "9a0f3843135fd88d36ad791f0d82210cdc4130c5c1cb5416f5f0c4b56a135778" },
    { file: "mlx_metal-0.32.3-py3-none-macosx_14_0_arm64.whl", sizeBytes: 42205858, sha256: "fdba88ed9131448cf163be2c7ad6374746d8818205f28657aa91b6c69050f691" },
    { file: "mlx-0.32.3-cp312-cp312-macosx_14_0_arm64.whl", sizeBytes: 651041, sha256: "7aecc3d4a904279492dae58e28378a3c4bec4533e7066e64ae5c78c7a5511f22" },
    { file: "numpy-2.5.5-cp312-cp312-macosx_14_0_arm64.whl", sizeBytes: 5513680, sha256: "a3856a97e48ed8371c680fb04120b99fbcc29f2076ebe6dc3deb34f77947c5ca" },
    { file: "packaging-26.4-py3-none-any.whl", sizeBytes: 140049, sha256: "81383611a09c1bc0b08b76e0fd5829d7c6824c65b27a6aee339da133f4233ea2" },
    { file: "protobuf-7.36.2-cp310-abi3-macosx_10_9_universal2.whl", sizeBytes: 456039, sha256: "cbc70b17ee27e28894c7fee8bb04be1abead49e936bc70eb60052531eee2079e" },
    { file: "pydantic_core-2.50.5-cp312-cp312-macosx_11_0_arm64.whl", sizeBytes: 2111013, sha256: "a9bcf23628860d5a90cacdc188ee3b7d0547a38eb985214f03e7002a6ca0e558" },
    { file: "pydantic-2.14.4-py3-none-any.whl", sizeBytes: 494865, sha256: "653a2ad9f6d8858529c77c72717d0ea991d6c6837fe683246b2f4b2bbfc3fadc" },
    { file: "pygments-2.21.0-py3-none-any.whl", sizeBytes: 1250147, sha256: "2363c69b61c4a97c838da3b130dcd6468f4848992b21a82f2a63ec34377137d9" },
    { file: "pyyaml-6.0.4-cp312-cp312-macosx_11_0_arm64.whl", sizeBytes: 179510, sha256: "4d30c2f186612bd2f9f07c08a4c96721af59cfc8da3ec7cb27dfa2834e8bb019" },
    { file: "regex-2026.11.25-cp312-cp312-macosx_11_0_arm64.whl", sizeBytes: 297320, sha256: "544c87eb49bdef2069561c678ad7ed81998a4f026f9349db9e1cd09dfbb2968f" },
    { file: "rich-15.0.0-py3-none-any.whl", sizeBytes: 310654, sha256: "33bd4ef74232fb73fe9279a257718407f169c09b78a87ad3d296f548e27de0bb" },
    { file: "safetensors-0.8.0-cp310-abi3-macosx_11_0_arm64.whl", sizeBytes: 484562, sha256: "c80201d22cbf405b80647a60ada77bba06c8fba2da2743ba1e89cdcc39a81f25" },
    { file: "sentencepiece-0.2.3-cp312-cp312-macosx_11_0_arm64.whl", sizeBytes: 1426879, sha256: "9b39b16b889c9d3be4f00f1a0a4283ee81ad8af745d48023e5ab18c724019c08" },
    { file: "shellingham-1.5.4-py2.py3-none-any.whl", sizeBytes: 9755, sha256: "7ecfff8f2fd72616f7481040475a65b2bf8af90a56c89140852d1120324e8686" },
    { file: "tokenizers-0.23.3-cp310-abi3-macosx_11_0_arm64.whl", sizeBytes: 3101381, sha256: "68649e97d5b43c44c031d8d848874a6eecae8f8fe40ea989aa777a5a83aca716" },
    { file: "tqdm-4.70.1-py3-none-any.whl", sizeBytes: 80199, sha256: "c293e525e6fef9c20e8728fd4612df02a0aa31bb5fe91ecd93e123b1b7bffa73" },
    { file: "transformers-5.24.1-py3-none-any.whl", sizeBytes: 13556588, sha256: "505b39d3e45a3715f3acb81b858eb245ce1a462373b7f99e26f0dcd41ed4cd0f" },
    { file: "truststore-0.10.5-py3-none-any.whl", sizeBytes: 19017, sha256: "9aaaedaefaf06d8b206278cf8b5012bc897f485a874503501e12d776df78951c" },
    { file: "typer-0.29.3-py3-none-any.whl", sizeBytes: 121082, sha256: "1fd37275046faecc86caa2e0e313978c10db71533fc0fe1a48f4e03a60efc23c" },
    { file: "typing_extensions-4.16.0-py3-none-any.whl", sizeBytes: 45571, sha256: "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8" },
    { file: "typing_inspection-0.4.5-py3-none-any.whl", sizeBytes: 14874, sha256: "bc210535442b39e1bf2805e0c7a17dfd6a4ace760c84c7f7d16245d23a6b1c39" },
  ] as readonly LockedFile[],
} as const;

/** Name and version of a wheel file name (PEP 427): `mlx_lm-0.32.0-py3-none-any.whl` -> mlx_lm, 0.32.0. */
export function wheelNameVersion(file: string): { name: string; version: string; pythonTag: string } {
  const parts = file.replace(/\.whl$/, "").split("-");
  if (parts.length < 5) throw new Error(`not a wheel file name: ${file}`);
  return { name: parts[0]!, version: parts[1]!, pythonTag: parts[parts.length - 3]! };
}

/**
 * Where a locked wheel is downloaded from: PyPI's file host by python tag, first letter and
 * project name. The sha256 is checked either way, so a wrong address fails, never installs.
 */
export function wheelUrl(file: string, origin = "https://files.pythonhosted.org"): string {
  const { name, pythonTag } = wheelNameVersion(file);
  const project = name.toLowerCase().replace(/_/g, "-");
  return `${origin}/packages/${pythonTag}/${project[0]}/${project}/${file}`;
}

/** The pip requirements file: every locked wheel, pinned, with its hash (pip --require-hashes). */
export function mlxRequirementsText(wheels: readonly LockedFile[] = MLX_RUNTIME_LOCK.wheels): string {
  return (
    wheels
      .map((w) => {
        const { name, version } = wheelNameVersion(w.file);
        return `${name.toLowerCase().replace(/_/g, "-")}==${version} --hash=sha256:${w.sha256}`;
      })
      .join("\n") + "\n"
  );
}

/** The pip command that installs only the checked wheels in `wheelDir` (no index, no resolver). */
export function mlxPipInstallArgv(python: string, wheelDir: string, requirementsPath: string): string[] {
  return [python, "-m", "pip", "install", "--no-index", "--find-links", wheelDir, "--require-hashes", "--no-deps", "--only-binary", ":all:", "-r", requirementsPath];
}

/** Total download of a fresh runtime install, bytes. */
export function mlxRuntimeDownloadBytes(): number {
  return MLX_RUNTIME_LOCK.python.sizeBytes + MLX_RUNTIME_LOCK.wheels.reduce((n, w) => n + w.sizeBytes, 0);
}

/**
 * A file is the pinned one: its size and sha256 match. A null sha256 (a small git file of a pinned
 * commit whose sha256 is not recorded yet; never a weight or tokenizer, see mlxPinProblem) is
 * checked by size only.
 */
export async function fileMatches(path: string, want: { sizeBytes: number; sha256: string | null }): Promise<boolean> {
  try {
    if (statSync(path).size !== want.sizeBytes) return false;
  } catch {
    return false;
  }
  return want.sha256 == null ? true : (await sha256FileStream(path)) === want.sha256;
}

type Downloader = (url: string, dest: string) => Promise<void>;

/** Download one file to `<dest>.partial`, check it, then move it into place. A mismatch keeps nothing. */
export async function downloadChecked(url: string, dest: string, want: { sizeBytes: number; sha256: string | null }, download: Downloader): Promise<void> {
  if (await fileMatches(dest, want)) return;
  const partial = `${dest}.partial`;
  rmSync(partial, { force: true });
  await download(url, partial);
  if (!(await fileMatches(partial, want))) {
    rmSync(partial, { force: true });
    throw new Error(`${url} did not match its pinned size and sha256; nothing was installed`);
  }
  renameSync(partial, dest);
}

/** The pinned mlx and mlx-lm import in the Manthan MLX environment. */
export function mlxRuntimeInstalled(env: NodeJS.ProcessEnv = process.env): boolean {
  const python = mlxVenvPython(env);
  if (!existsSync(python)) return false;
  const need = { mlx: MLX_PIP_PINS.mlx, "mlx-lm": MLX_PIP_PINS["mlx-lm"], huggingface_hub: MLX_PIP_PINS.huggingface_hub };
  const script = `import importlib.metadata as m\nneed = ${JSON.stringify(need)}\nfor n, v in need.items():\n    if m.version(n) != v:\n        raise SystemExit(1)\n`;
  return spawnSync(python, ["-c", script], { encoding: "utf8", env: isolatedPythonEnv(env) }).status === 0;
}

/**
 * Install the locked runtime under the state dir (only with the network on). Python is extracted to
 * `<state>/python` and the venv is `<state>/mlx-venv`, the paths the agent's MLX runtime reads.
 */
export async function installMlxRuntime(opts: { download: Downloader; env?: NodeJS.ProcessEnv; log?: (line: string) => void }): Promise<string> {
  const env = opts.env ?? process.env;
  const log = opts.log ?? ((l: string) => console.log(l));
  if (mlxRuntimeInstalled(env)) return mlxVenvPython(env);
  if (isOffline(env)) throw new Error(offlineRefusal("the MLX runtime"));
  const root = manthanStateDir(env);
  mkdirSync(root, { recursive: true });
  const lock = MLX_RUNTIME_LOCK;
  log(`[manthan] Installing the MLX runtime (Python ${lock.python.version}, mlx ${lock.pins.mlx}, mlx-lm ${lock.pins["mlx-lm"]}; about ${Math.round(mlxRuntimeDownloadBytes() / 1e6)} MB, each file checked by sha256)...`);
  const tar = join(root, lock.python.file);
  await downloadChecked(lock.python.url, tar, lock.python, opts.download);
  rmSync(join(root, "python"), { recursive: true, force: true });
  const x = spawnSync("tar", ["-xzf", tar, "-C", root], { stdio: "ignore" });
  rmSync(tar, { force: true });
  const base = join(root, "python", "bin", "python3");
  if (x.status !== 0 || !existsSync(base)) throw new Error("Could not extract the MLX Python runtime.");
  const venv = join(root, "mlx-venv");
  rmSync(venv, { recursive: true, force: true });
  if (spawnSync(base, ["-m", "venv", venv], { stdio: "ignore", env: isolatedPythonEnv(env) }).status !== 0) throw new Error("Could not create the MLX Python environment.");
  const wheelDir = join(root, "mlx-wheels");
  mkdirSync(wheelDir, { recursive: true });
  for (const w of lock.wheels) await downloadChecked(wheelUrl(w.file), join(wheelDir, w.file), w, opts.download);
  const req = join(wheelDir, "requirements.lock.txt");
  writeFileSync(req, mlxRequirementsText(lock.wheels));
  const argv = mlxPipInstallArgv(mlxVenvPython(env), wheelDir, req);
  if (spawnSync(argv[0]!, argv.slice(1), { stdio: "ignore", env: isolatedPythonEnv(env, { PIP_DISABLE_PIP_VERSION_CHECK: "1" }) }).status !== 0) {
    throw new Error("Could not install the checked MLX wheels.");
  }
  if (!mlxRuntimeInstalled(env)) throw new Error("The MLX runtime did not install the pinned versions.");
  log("[manthan] MLX runtime installed and checked.");
  return mlxVenvPython(env);
}

/* ------------------------------------------------------------------ weights */

export function mlxFileUrl(q: MlxQualification, path: string, origin = "https://huggingface.co"): string {
  return `${origin}/${q.hfRepo}/resolve/${q.revision}/${path.split("/").map(encodeURIComponent).join("/")}`;
}

/** The pinned chat template's address: its own repository and commit, not the conversion's. */
export function mlxChatTemplateUrl(t: MlxChatTemplatePin, origin = "https://huggingface.co"): string {
  return `${origin}/${t.hfRepo}/resolve/${t.revision}/${t.path.split("/").map(encodeURIComponent).join("/")}`;
}

/** Every pinned file present with its size and sha256 (a multi-GB re-hash; the CLI caches nothing here). */
export async function mlxWeightsVerified(dir: string, q: MlxQualification): Promise<{ ok: true } | { ok: false; reason: string }> {
  const pin = mlxPinProblem(q);
  if (pin) return { ok: false, reason: pin };
  for (const f of q.files) {
    if (!(await fileMatches(join(dir, f.path), f))) return { ok: false, reason: `${f.path} is missing or does not match its pinned sha256` };
  }
  if (q.chatTemplate && !(await fileMatches(join(dir, MLX_CHAT_TEMPLATE_FILE), q.chatTemplate))) {
    return { ok: false, reason: `${MLX_CHAT_TEMPLATE_FILE} is missing or does not match its pinned sha256` };
  }
  return { ok: true };
}

/**
 * Make the pinned MLX conversion present and checked in `<state>/models/mlx/<id>` (the folder the
 * agent's MLX runtime loads). Refuses a model without a valid pin, and any download while offline.
 */
export async function pullMlxWeights(opts: {
  id: string;
  qualification: MlxQualification;
  download: Downloader;
  origin?: string;
  env?: NodeJS.ProcessEnv;
  log?: (line: string) => void;
}): Promise<string> {
  const env = opts.env ?? process.env;
  const log = opts.log ?? ((l: string) => console.log(l));
  const q = opts.qualification;
  const pin = mlxPinProblem(q);
  if (pin) throw new Error(`MLX weights for ${opts.id} cannot be downloaded: ${pin}.`);
  const dir = mlxModelDir(opts.id, env);
  mkdirSync(dir, { recursive: true });
  for (const f of q.files) {
    const dest = join(dir, f.path);
    if (await fileMatches(dest, f)) continue;
    if (isOffline(env)) {
      throw new Error(
        existsSync(dest)
          ? `${opts.id} (MLX): ${f.path} does not match its pinned size and sha256, so it was not used. This run is offline (--offline or MANTHAN_OFFLINE=1): start once with the network on to download it again.`
          : offlineRefusal(`${opts.id} (MLX)`),
      );
    }
    mkdirSync(join(dest, ".."), { recursive: true });
    log(`[manthan] Downloading ${q.hfRepo}@${q.revision!.slice(0, 12)} ${f.path} (${(f.sizeBytes / 1e9).toFixed(2)} GB)...`);
    await downloadChecked(mlxFileUrl(q, f.path, opts.origin), dest, f, opts.download);
  }
  const t = q.chatTemplate;
  if (t) {
    const dest = join(dir, MLX_CHAT_TEMPLATE_FILE);
    if (!(await fileMatches(dest, t))) {
      if (isOffline(env)) throw new Error(offlineRefusal(`${opts.id} (MLX)`));
      log(`[manthan] Downloading the chat template ${t.hfRepo}@${t.revision.slice(0, 12)} ${t.path}...`);
      await downloadChecked(mlxChatTemplateUrl(t, opts.origin), dest, t, opts.download);
    }
  }
  log(`[manthan] ${opts.id} (MLX) is ready and checked: ${dir}`);
  return dir;
}
