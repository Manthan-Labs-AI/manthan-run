/**
 * Qwen3-Omni 30B-A3B Instruct - G4 via parallel vLLM-Omni install (not stock vLLM).
 * Mac uses llama.cpp GGUF from MODEL_PRESETS; this module is NVIDIA-only.
 *
 * Opt-in: MODEL=qwen3-omni-30b-a3b. Does not change Laguna/MiniMax stock vLLM.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import {
  detectMachineCapabilities,
  isQwen3OmniModel,
} from "../capabilities";
import type { ManagedRuntime } from "../runtime";
import type { VllmPresetConfig } from "./vllm";

/** HF Instruct weights for vLLM-Omni `--omni` serve (official recipe). */
export const QWEN3_OMNI_30B_VLLM: VllmPresetConfig = {
  hfRepo: "Qwen/Qwen3-Omni-30B-A3B-Instruct",
  servedModelName: "qwen3-omni-30b-a3b",
  // vLLM-Omni line (separate install); stock MiniMax/Laguna vLLM is not this path.
  // Recipe: vllm serve … --omni  (min vllm-omni 0.18).
  minVllm: "0.18.0",
  // Qwen-family tools; Omni chat examples are modality-focused (no official parser pin).
  toolParser: "hermes",
  env: {
    CUDA_DEVICE_ORDER: "PCI_BUS_ID",
    // Bundled qwen3_omni_moe.yaml defaults VLLM_USE_FLASHINFER_MOE_FP16=0.
  },
  extraArgs: [
    "--omni",
    // Do not add --trust-remote-code here - buildVllmServeArgs already does (avoids duplicate warning).
    // Official recipe uses Triton MoE for Thinker/Talker (avoid unstable FlashInfer CUTLASS).
    "--moe-backend",
    "triton",
    // Realtime: add --no-async-chunk via VLLM_OMNI_REALTIME=1 (required by vLLM-Omni).
    // Single-GPU stage layout is injected in buildVllmServeArgs (--stage-overrides).
  ],
};

/**
 * Bundled `qwen3_omni_moe.yaml` is verified on 2×H100 (thinker on cuda:0, talker+code2wav on cuda:1).
 * On 1×G4 default to thinker-only deploy YAML (text). Full 3-stage: VLLM_OMNI_FULL=1.
 * Override JSON: VLLM_OMNI_STAGE_OVERRIDES='{"0":{...},...}'.
 */
export function omniG4DeployConfigPath(
  kind: "thinker" | "full" = "thinker",
): string {
  const name =
    kind === "full"
      ? "qwen3-omni-g4-1gpu-full.yaml"
      : "qwen3-omni-g4-1gpu-thinker.yaml";
  return join(import.meta.dir, `../../deploy/${name}`);
}

export function omniWantsFullPipeline(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  const full = ["1", "true", "yes", "on"].includes(
    (env.VLLM_OMNI_FULL ?? "").trim().toLowerCase(),
  );
  if (full) return true;
  // Voice playground needs talker+code2wav; Realtime on 1×G4 implies full.
  return ["1", "true", "yes", "on"].includes(
    (env.VLLM_OMNI_REALTIME ?? "").trim().toLowerCase(),
  );
}

export function buildQwen3OmniSingleGpuStageOverrides(
  maxModelLen: number = 8192,
): string {
  const envRaw = process.env.VLLM_OMNI_STAGE_OVERRIDES?.trim();
  if (envRaw) return envRaw;
  const ctx = Math.max(2048, Math.min(maxModelLen, 16_384));
  return JSON.stringify({
    "0": {
      devices: "0",
      tensor_parallel_size: 1,
      gpu_memory_utilization: 0.78,
      max_num_seqs: 1,
      max_num_batched_tokens: ctx,
      max_model_len: ctx,
      enable_prefix_caching: false,
    },
    "1": {
      devices: "0",
      gpu_memory_utilization: 0.14,
      max_num_seqs: 1,
      max_num_batched_tokens: ctx,
      enable_prefix_caching: false,
    },
    "2": {
      devices: "0",
      gpu_memory_utilization: 0.06,
      max_num_seqs: 1,
      enable_prefix_caching: false,
    },
  });
}

export function resolveQwen3OmniVllmPreset(modelInput: string): {
  modelId: string;
  vllm: VllmPresetConfig;
} | null {
  if (!isQwen3OmniModel(modelInput)) return null;
  let extra = [...(QWEN3_OMNI_30B_VLLM.extraArgs || [])];
  const envExtra = process.env.VLLM_OMNI_EXTRA_ARGS?.trim();
  if (envExtra) {
    extra = [...extra, ...envExtra.split(/\s+/).filter(Boolean)];
  }
  if (process.env.VLLM_OMNI_REALTIME === "1") {
    if (!extra.includes("--no-async-chunk")) {
      extra.push("--no-async-chunk");
    }
  }
  return {
    modelId: "qwen3-omni-30b-a3b",
    vllm: { ...QWEN3_OMNI_30B_VLLM, extraArgs: extra },
  };
}

export function omniVllmHome(): string {
  return (
    process.env.VLLM_OMNI_HOME?.trim() || "/opt/manthan/vllm-omni"
  ).replace(/\/$/, "");
}

/**
 * Prefer binaries under VLLM_OMNI_HOME. Ignore stock VLLM_BIN (venv-vllm) —
 * `vllm serve --omni` fails without the vllm-omni package.
 * Also reject Python <3.11 trees (upstream imports enum.StrEnum).
 */
export function applyOmniVllmBinEnv(): string | null {
  const home = omniVllmHome();
  const override = process.env.VLLM_BIN?.trim();
  if (override && existsSync(override)) {
    const underHome =
      override === home ||
      override.startsWith(`${home}/`) ||
      process.env.VLLM_OMNI_ALLOW_ANY_BIN === "1";
    if (underHome && omniBinUsable(override, home)) {
      process.env.VLLM_OMNI_HOME = home;
      return override;
    }
    if (underHome) {
      console.warn(
        `[vllm-omni] ignoring VLLM_BIN=${override} (Python <3.11 or broken Omni import; will reinstall)`,
      );
    } else {
      console.warn(
        `[vllm-omni] ignoring VLLM_BIN=${override} (not under ${home}); stock vLLM cannot --omni`,
      );
    }
  }
  const candidates = [
    join(home, "bin", "vllm"),
    join(home, "bin", "vllm-omni"),
    join(home, ".venv", "bin", "vllm"),
    join(home, "venv", "bin", "vllm"),
  ];
  for (const p of candidates) {
    if (existsSync(p) && omniBinUsable(p, home)) {
      process.env.VLLM_BIN = p;
      process.env.VLLM_OMNI_HOME = home;
      return p;
    }
  }
  return null;
}

/** True if Omni venv python is ≥3.11 and vllm_omni is installed (no heavy import). */
function omniBinUsable(vllmBin: string, home: string): boolean {
  const pyCandidates = [
    join(home, ".venv", "bin", "python"),
    join(home, "venv", "bin", "python"),
    join(dirname(vllmBin), "python"),
  ];
  const py = pyCandidates.find((p) => existsSync(p));
  if (!py) return false;
  // Do NOT import vllm_omni.entrypoints (pulls torch/CUDA; looks like a hang).
  const r = Bun.spawnSync(
    [
      py,
      "-c",
      "import sys, importlib.util; assert sys.version_info >= (3, 11); assert importlib.util.find_spec('vllm_omni')",
    ],
    { stdout: "ignore", stderr: "ignore" },
  );
  return r.exitCode === 0;
}

const INT_MAX_SHIM_MARKER = "MANTHAN_INT_MAX_SHIM";
const INT_MAX_SHIM = `# ${INT_MAX_SHIM_MARKER} — GCE python3.11.0rc1 lacks sys.get_int_max_str_digits
import sys as _manthan_sys
if not hasattr(_manthan_sys, "get_int_max_str_digits"):
    _manthan_sys.get_int_max_str_digits = lambda: 4300  # type: ignore[attr-defined]
    _manthan_sys.set_int_max_str_digits = lambda _n=0: None  # type: ignore[attr-defined]
`;

/** Patch pip console scripts so torch import works on python3.11.0rc1. */
export function patchOmniVllmEntryPoints(home = omniVllmHome()): void {
  for (const rel of ["bin/vllm", ".venv/bin/vllm", "venv/bin/vllm"]) {
    const f = join(home, rel);
    if (!existsSync(f)) continue;
    let text: string;
    try {
      text = readFileSync(f, "utf8");
    } catch {
      continue;
    }
    if (text.includes(INT_MAX_SHIM_MARKER)) continue;
    if (text.startsWith("#!") && /bash|\/sh\b/.test(text.split("\n", 1)[0] || "")) {
      continue;
    }
    const nl = text.indexOf("\n");
    if (nl < 0) continue;
    const patched = text.slice(0, nl + 1) + INT_MAX_SHIM + text.slice(nl + 1);
    try {
      writeFileSync(f, patched, { mode: 0o755 });
      console.log(`[vllm-omni] patched ${f} (${INT_MAX_SHIM_MARKER})`);
    } catch (e) {
      console.warn(`[vllm-omni] could not patch ${f}:`, e);
    }
  }
}

/**
 * FlashInfer JIT needs g++ (cc1plus) + ninja. Omni often skips stock vLLM apt,
 * so host deps can be missing even when VLLM_BIN already exists.
 */
export async function ensureOmniHostDeps(): Promise<void> {
  const gpp = Bun.which("g++");
  const ninja = Bun.which("ninja");
  if (gpp && ninja) return;

  console.log(
    `[vllm-omni] ensuring host deps for FlashInfer JIT (g++=${gpp ?? "missing"}, ninja=${ninja ?? "missing"})…`,
  );
  // Do not `source install-vllm-omni.sh` — that script runs the full install at top level.
  const proc = Bun.spawn(
    [
      "bash",
      "-c",
      `set -e
command -v apt-get >/dev/null 2>&1 || exit 0
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq || true
apt-get install -y -qq --no-install-recommends g++ ninja-build libgl1 libglib2.0-0 2>/dev/null \\
  || apt-get install -y -qq --no-install-recommends g++ ninja-build libgl1-mesa-glx libglib2.0-0 2>/dev/null \\
  || apt-get install -y -qq --no-install-recommends build-essential ninja-build 2>/dev/null \\
  || true
command -v g++ >/dev/null 2>&1 && echo "[vllm-omni] g++=$(command -v g++)" || echo "[vllm-omni] WARNING: g++ still missing" >&2
`,
    ],
    { stdout: "inherit", stderr: "inherit", env: process.env },
  );
  const code = await proc.exited;
  if (code !== 0) {
    console.warn(`[vllm-omni] host-deps apt exited ${code}`);
  }
}

/**
 * Install parallel vLLM-Omni (does not touch stock venv-vllm).
 * Stock `vllm serve --omni` fails with: requires a valid instance of vllm-omni.
 */
export async function ensureVllmOmniInstalled(): Promise<string> {
  console.log("[vllm-omni] resolving binary / install…");
  await ensureOmniHostDeps();
  const existing = applyOmniVllmBinEnv();
  if (existing) {
    patchOmniVllmEntryPoints();
    console.log(`[vllm-omni] using existing VLLM_BIN=${existing}`);
    return existing;
  }

  const home = omniVllmHome();
  const vllmVer =
    process.env.VLLM_OMNI_VLLM_VERSION?.trim() ||
    process.env.MANTHAN_VLLM_PIP_SPEC?.replace(/^vllm==/, "").trim() ||
    "0.28.0";
  mkdirSync(join(home, "bin"), { recursive: true });

  console.log(
    `[vllm-omni] installing parallel tree at ${home} (vllm==${vllmVer} + vllm-omni)…`,
  );

  const scriptCandidates = [
    join(process.cwd(), "scripts", "install-vllm-omni.sh"),
    join(import.meta.dir, "..", "..", "..", "..", "scripts", "install-vllm-omni.sh"),
    "/opt/manthan/app/scripts/install-vllm-omni.sh",
    "/opt/manthan/scripts/install-vllm-omni.sh",
  ];
  const script = scriptCandidates.find((p) => existsSync(p));

  const env = {
    ...process.env,
    VLLM_OMNI_HOME: home,
    VLLM_OMNI_VLLM_VERSION: vllmVer,
  };

  let proc: ReturnType<typeof Bun.spawn>;
  if (script) {
    proc = Bun.spawn(["bash", script], {
      cwd: home,
      env,
      stdout: "inherit",
      stderr: "inherit",
    });
  } else {
    // Inline fallback when the repo script is not on the image yet.
    // Prefer cloning stock venv (same version) so we only pip install vllm-omni.
    const py = process.env.VLLM_OMNI_PYTHON?.trim() || "python3";
    const stock =
      process.env.INFER_POOL_VLLM_VENV?.trim() ||
      `${process.env.HOME || "/root"}/.infer-pool/venv-vllm`;
    const stockQ = JSON.stringify(stock);
    const verQ = JSON.stringify(vllmVer);
    const sh = `
set -euo pipefail
cd "$VLLM_OMNI_HOME"
STOCK=${stockQ}
VLLM_VER=${verQ}
if [[ -x "\$STOCK/bin/python" ]] && \\
  "\$STOCK/bin/python" -c "import vllm; assert getattr(vllm,'__version__','') == \\"\$VLLM_VER\\"" 2>/dev/null; then
  echo "[vllm-omni] fast path: clone \$STOCK → .venv"
  rm -rf .venv
  cp -a "\$STOCK" .venv
  for f in .venv/bin/*; do
    [[ -f "\$f" ]] || continue
    if head -c 2 "\$f" 2>/dev/null | grep -q '#!' && grep -qI '' "\$f" 2>/dev/null; then
      sed -i "s|\$STOCK|$VLLM_OMNI_HOME/.venv|g" "\$f" || true
    fi
  done
else
  [ -d .venv ] || ${py} -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -U pip wheel
python -c "import vllm" 2>/dev/null || pip install "vllm==\$VLLM_VER"
pip install "vllm-omni"
mkdir -p bin
ln -sfn "$VLLM_OMNI_HOME/.venv/bin/vllm" bin/vllm
`;
    proc = Bun.spawn(["bash", "-lc", sh], {
      cwd: home,
      env,
      stdout: "inherit",
      stderr: "inherit",
    });
  }

  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(
      `[vllm-omni] install failed (exit ${code}). ` +
        `On the host run: VLLM_OMNI_HOME=${home} ./scripts/install-vllm-omni.sh ` +
        `(see docs/qwen3-omni.md). Do not use stock venv-vllm with --omni.`,
    );
  }

  const bin = applyOmniVllmBinEnv();
  if (!bin) {
    throw new Error(
      `[vllm-omni] install finished but no vllm binary under ${home}. ` +
        `Check ${home}/.venv/bin/vllm`,
    );
  }
  console.log(`[vllm-omni] ready: VLLM_BIN=${bin}`);
  patchOmniVllmEntryPoints();
  return bin;
}

export async function ensureVllmOmniFullRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  if (!isQwen3OmniModel(modelInput)) {
    throw new Error(
      `ensureVllmOmniFullRuntime only serves Qwen3-Omni (got MODEL=${modelInput})`,
    );
  }
  const caps = detectMachineCapabilities();
  if (!caps.nvidiaVisible || !caps.cudaAvailable) {
    throw new Error(
      "ensureVllmOmniFullRuntime requires NVIDIA GPU. On Mac use llama.cpp (MODEL=qwen3-omni-30b-a3b).",
    );
  }

  // Never fall back to stock MiniMax/Laguna vLLM - --omni needs vllm-omni package.
  const bin = await ensureVllmOmniInstalled();
  patchOmniVllmEntryPoints();
  console.log(`[vllm-omni] using VLLM_BIN=${bin}`);

  const { ensureVllmFullRuntime } = await import("./vllm");
  const rt = await ensureVllmFullRuntime(modelInput);
  return { ...rt, runtimeKind: "vllm-omni" };
}
