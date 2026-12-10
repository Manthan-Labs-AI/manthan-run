/**
 * Precompiled FlashInfer kernels (30 Nov 2026).
 *
 * Without the `flashinfer-jit-cache` wheels FlashInfer downloads and JIT-compiles its kernels at
 * engine startup (vLLM 0.34 `vllm/utils/flashinfer.py`: "which can take several minutes"). The
 * startup scripts already install `flashinfer-cubin`; this adds the matching jit-cache, only when
 * the published wheels match the venv exactly. Sources checked 30 Nov 2026:
 *
 *   FlashInfer 0.7.x (vLLM 0.34 pin 0.7.3; SGLang 0.5.23 pin 0.7.2): `flashinfer-jit-cache` is a
 *   4 KB shim whose METADATA requires one provider wheel per GPU arch. 0.7.3+cu130 / +cu129 shim:
 *   sm80, sm89, sm90a, sm100a, sm103a (B300), sm120f. `python -m flashinfer install-jit-cache-wheel
 *   --sm <arch>` installs the shim plus the one compatible provider (`--no-deps`, minimal mode) and
 *   exits non-zero when no published provider fits. Wheels exist for cu129 and cu130 only (vLLM's
 *   own `has_flashinfer_jit_cache_wheels`: torch CUDA >= 12.9).
 *   FlashInfer 0.6.16.post4 (fleet default vLLM 0.28 venv): one monolithic wheel per CUDA tag,
 *   1.27 GB (cu128), 1.93 GB (cu129), 1.51 GB (cu130); arch list from its release.yml:
 *   cu128 `7.5 8.0 8.9 9.0a 10.0a 12.0a`, cu129/cu130 `7.5 8.0 8.9 9.0a 10.0a 10.3a 12.0f`.
 *   Opt-in only (MANTHAN_FLASHINFER_PRECOMPILED=1): no per-arch selection, and those venvs live on
 *   persistent disks where FlashInfer's own JIT cache already survives a restart.
 *
 * Never fails a boot: any probe, download or import failure leaves FlashInfer on its JIT path and
 * removes what was half-installed (a jit-cache of another FlashInfer version stops FlashInfer
 * importing). Escape hatch: MANTHAN_FLASHINFER_PRECOMPILED=0. Does not touch engine args.
 *
 * Compatibility (30 Nov 2026): kernels count as present only when the
 * shim matches FlashInfer's version and CUDA tag AND the provider for this GPU's arch is installed
 * (a venv restored onto another GPU keeps the old arch's provider). A jit-cache left from another
 * FlashInfer version is removed even when nothing new is installed, so FlashInfer still imports.
 */
import { reportFleetBootEvent, type FleetBootDetail } from "./extension-ports";

type Env = Record<string, string | undefined>;

/** Published 0.7.3 provider wheel sizes (bytes, x86_64, HTTP Content-Length 30 Nov 2026). Estimates only. */
const PROVIDER_BYTES_073: Record<string, Record<string, number>> = {
  cu130: { sm80: 160_683_696, sm89: 158_904_108, sm90a: 343_727_460, sm100a: 336_737_632, sm103a: 340_787_226, sm120f: 247_141_262 },
  cu129: { sm80: 161_016_816, sm89: 159_189_156, sm90a: 342_531_601, sm100a: 336_264_649, sm103a: 340_339_837, sm120f: 245_856_823 },
};
const MONOLITHIC_BYTES_0616P4: Record<string, number> = { cu128: 1_270_268_125, cu129: 1_926_898_959, cu130: 1_505_320_223 };

/** Device compute capability -> the 0.7.x provider FlashInfer selects for it (0.7.3 shim metadata). */
const PROVIDER_FOR_CAP: Record<string, string> = {
  "8.0": "sm80",
  "8.6": "sm80", // SM86 runs SM80 SASS; FlashInfer's select_compatible_cuda_architecture picks sm80
  "8.9": "sm89",
  "9.0": "sm90a",
  "10.0": "sm100a",
  "10.3": "sm103a",
  "12.0": "sm120f",
  "12.1": "sm120f",
};
/** 0.6.16.post4 monolithic arch coverage per CUDA tag (release.yml at that tag). Exact caps only. */
const MONOLITHIC_CAPS_0616: Record<string, readonly string[]> = {
  cu128: ["7.5", "8.0", "8.9", "9.0", "10.0", "12.0"],
  cu129: ["7.5", "8.0", "8.9", "9.0", "10.0", "10.3", "12.0", "12.1"],
  cu130: ["7.5", "8.0", "8.9", "9.0", "10.0", "10.3", "12.0", "12.1"],
};

export type FlashinferPrecompiledPlan =
  | {
      install: true;
      mode: "provider" | "monolithic";
      flashinferVersion: string;
      cudaTag: string;
      /** Provider tag (0.7.x) or the device cap (0.6.x). */
      arch: string;
      /** The `--sm` value handed to FlashInfer's CLI (device tag, FlashInfer picks the provider). */
      smArg: string | null;
      approxBytes: number | null;
    }
  | { install: false; reason: string };

function parseVer(v: string | null | undefined): { major: number; minor: number; patch: number; public: string } | null {
  const m = /^(\d+)\.(\d+)(?:\.(\d+))?/.exec(String(v || "").trim());
  if (!m) return null;
  const pub = String(v).trim().split("+")[0]!;
  return { major: Number(m[1]), minor: Number(m[2]), patch: Number(m[3] || 0), public: pub };
}

/** CUDA tag of the jit-cache index for a torch CUDA version, or null when none is published. */
export function jitCacheCudaTag(torchCuda: string | null | undefined, legacy: boolean): string | null {
  const c = parseVer(torchCuda);
  if (!c) return null;
  if (c.major >= 14) return null; // not published yet; never guess
  if (c.major === 13) return "cu130";
  if (c.major === 12 && c.minor >= 9) return "cu129";
  if (legacy && c.major === 12 && c.minor === 8) return "cu128";
  return null;
}

/** Pure gate. `computeCap` like "10.3". */
export function flashinferPrecompiledPlan(input: {
  flashinferVersion: string | null;
  torchCuda: string | null;
  computeCap: string | null;
  env?: Env;
}): FlashinferPrecompiledPlan {
  const env = input.env ?? process.env;
  const flag = (env.MANTHAN_FLASHINFER_PRECOMPILED || "").trim().toLowerCase();
  if (flag === "0" || flag === "false" || flag === "off") return { install: false, reason: "disabled by MANTHAN_FLASHINFER_PRECOMPILED=0" };
  const fi = parseVer(input.flashinferVersion);
  if (!fi) return { install: false, reason: "flashinfer-python not installed in this venv" };
  const cap = String(input.computeCap || "").trim();
  if (!/^\d+\.\d+$/.test(cap)) return { install: false, reason: "GPU compute capability unknown" };
  const provider = fi.major > 0 || fi.minor >= 7;
  if (provider) {
    const tag = jitCacheCudaTag(input.torchCuda, false);
    if (!tag) return { install: false, reason: `no flashinfer-jit-cache wheels for torch CUDA ${input.torchCuda || "none"}` };
    const arch = PROVIDER_FOR_CAP[cap];
    if (!arch) return { install: false, reason: `GPU arch ${cap} not covered by a verified jit-cache provider` };
    const est = fi.public === "0.7.3" ? PROVIDER_BYTES_073[tag]?.[arch] ?? null : null;
    return { install: true, mode: "provider", flashinferVersion: fi.public, cudaTag: tag, arch, smArg: cap.replace(".", ""), approxBytes: est };
  }
  // 0.6.x: monolithic wheel, verified only for 0.6.16.post4 and only on explicit opt-in.
  if (flag !== "1") return { install: false, reason: `flashinfer ${fi.public} ships one all-arch jit-cache wheel (1.3 to 1.9 GB); opt in with MANTHAN_FLASHINFER_PRECOMPILED=1` };
  if (fi.public !== "0.6.16.post4") return { install: false, reason: `no verified jit-cache arch list for flashinfer ${fi.public}` };
  const tag = jitCacheCudaTag(input.torchCuda, true);
  if (!tag) return { install: false, reason: `no flashinfer-jit-cache wheels for torch CUDA ${input.torchCuda || "none"}` };
  if (!MONOLITHIC_CAPS_0616[tag]!.includes(cap)) return { install: false, reason: `GPU arch ${cap} not in the ${fi.public}+${tag} arch list` };
  return { install: true, mode: "monolithic", flashinferVersion: fi.public, cudaTag: tag, arch: cap, smArg: null, approxBytes: MONOLITHIC_BYTES_0616P4[tag] ?? null };
}

/** pip / CLI argv for a plan (after `<venvPython>`). */
export function flashinferInstallArgv(plan: Extract<FlashinferPrecompiledPlan, { install: true }>): string[] {
  if (plan.mode === "provider") return ["-m", "flashinfer", "install-jit-cache-wheel", "--sm", plan.smArg!];
  return ["-m", "pip", "install", "--no-deps", `flashinfer-jit-cache==${plan.flashinferVersion}+${plan.cudaTag}`, "--index-url", `https://flashinfer.ai/whl/${plan.cudaTag}`];
}

const PROBE_PY = `
import json, importlib.metadata as m
out = {"fi": None, "shim": None, "providers": [], "cuda": None, "cap": None}
for n in ("flashinfer-python", "flashinfer"):
    try:
        out["fi"] = m.version(n); break
    except Exception:
        pass
try:
    out["shim"] = m.version("flashinfer-jit-cache")
except Exception:
    pass
for d in m.distributions():
    n = (d.metadata.get("Name") or "").lower().replace("_", "-")
    if n.startswith("flashinfer-jit-cache-"):
        out["providers"].append(n)
try:
    import torch
    out["cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        out["cap"] = "%d.%d" % torch.cuda.get_device_capability(0)
except Exception:
    pass
print("MANTHAN_PROBE " + json.dumps(out))
`;

const VERIFY_PY = `
import json, importlib.metadata as m
import flashinfer  # raises when a jit-cache of another FlashInfer version is installed
total = 0
for d in m.distributions():
    n = (d.metadata.get("Name") or "").lower().replace("_", "-")
    if n == "flashinfer-jit-cache" or n.startswith("flashinfer-jit-cache-"):
        for f in d.files or []:
            try:
                total += f.locate().stat().st_size
            except Exception:
                pass
print("MANTHAN_VERIFY " + json.dumps({"bytes": total}))
`;

export type ProbeResult = { fi: string | null; shim: string | null; providers: string[]; cuda: string | null; cap: string | null };

type RunResult = { code: number; stdout: string };
export type Runner = (argv: string[], opts: { env: Env; timeoutMs: number }) => Promise<RunResult>;

const defaultRunner: Runner = async (argv, opts) => {
  try {
    const p = Bun.spawn(argv, { stdout: "pipe", stderr: "pipe", env: opts.env as Record<string, string> });
    const timer = setTimeout(() => {
      try {
        p.kill();
      } catch {
        /* gone */
      }
    }, opts.timeoutMs);
    const [stdout, stderr] = await Promise.all([new Response(p.stdout).text(), new Response(p.stderr).text()]);
    const code = await p.exited;
    clearTimeout(timer);
    // pip / FlashInfer CLI output stays in the agent log; nothing of it is reported.
    const tail = (stdout + stderr).trim().split("\n").slice(-6).join("\n");
    if (tail) console.log(`[flashinfer-precompiled] ${argv.slice(1, 4).join(" ")}:\n${tail}`);
    return { code, stdout };
  } catch {
    return { code: -1, stdout: "" };
  }
};

/** True when an installed provider dist name is the one for `arch` (e.g. flashinfer-jit-cache-sm103a). */
export function hasProviderFor(providers: readonly string[], arch: string): boolean {
  const want = `flashinfer-jit-cache-${arch.toLowerCase()}`;
  return providers.some((p) => p === want || p.startsWith(`${want}-`));
}

/** An installed jit-cache shim whose FlashInfer version differs from the installed FlashInfer. */
export function staleJitCache(probe: Pick<ProbeResult, "fi" | "shim">): boolean {
  if (!probe.shim) return false;
  const fi = String(probe.fi || "").trim().split("+")[0];
  return !fi || String(probe.shim).trim().split("+")[0] !== fi;
}

function parseTagged<T>(stdout: string, tag: string): T | null {
  const line = stdout.split("\n").find((l) => l.startsWith(`${tag} `));
  if (!line) return null;
  try {
    return JSON.parse(line.slice(tag.length + 1)) as T;
  } catch {
    return null;
  }
}

export type PrecompiledOutcome =
  | { status: "skipped"; reason: string }
  | { status: "present" }
  | { status: "installed"; bytes: number; seconds: number }
  | { status: "failed"; reason: string };

/**
 * Install the matching jit-cache into `venvPython`'s venv when the plan allows it. Idempotent:
 * an installed shim of the same FlashInfer version and CUDA tag with a provider is left alone.
 */
export async function ensureFlashinferPrecompiled(
  venvPython: string,
  opts: { env?: Env; run?: Runner; report?: typeof reportFleetBootEvent; now?: () => number } = {},
): Promise<PrecompiledOutcome> {
  const env = opts.env ?? process.env;
  const run = opts.run ?? defaultRunner;
  const report = opts.report ?? reportFleetBootEvent;
  const now = opts.now ?? Date.now;
  const flag = (env.MANTHAN_FLASHINFER_PRECOMPILED || "").trim().toLowerCase();
  if (flag === "0" || flag === "false" || flag === "off") return { status: "skipped", reason: "disabled by MANTHAN_FLASHINFER_PRECOMPILED=0" };
  try {
    const probe = parseTagged<ProbeResult>((await run([venvPython, "-c", PROBE_PY], { env, timeoutMs: 120_000 })).stdout, "MANTHAN_PROBE");
    if (!probe) return { status: "skipped", reason: "venv probe failed" };
    const plan = flashinferPrecompiledPlan({ flashinferVersion: probe.fi, torchCuda: probe.cuda, computeCap: probe.cap, env });
    if (!plan.install) {
      if (staleJitCache(probe)) {
        // Kernels of another FlashInfer version stop FlashInfer importing; JIT is the safe fallback.
        await run([venvPython, "-m", "pip", "uninstall", "-y", "flashinfer-jit-cache", ...probe.providers], { env, timeoutMs: 300_000 });
        console.log(`[flashinfer-precompiled] removed flashinfer-jit-cache ${probe.shim} (does not match flashinfer ${probe.fi || "none"})`);
      }
      console.log(`[flashinfer-precompiled] not installing: ${plan.reason}`);
      return { status: "skipped", reason: plan.reason };
    }
    const want = `${plan.flashinferVersion}+${plan.cudaTag}`;
    if (probe.shim === want && (plan.mode === "monolithic" || hasProviderFor(probe.providers, plan.arch))) {
      console.log(`[flashinfer-precompiled] flashinfer-jit-cache ${want} already installed`);
      return { status: "present" };
    }
    const about = plan.approxBytes ? ` (about ${(plan.approxBytes / 1e9).toFixed(1)} GB)` : "";
    void report("runtime", `Installing precompiled GPU kernels for this GPU${about}`, { detail: { stage: "runtime_install", cache: { kind: "precompiled" } } });
    const t0 = now();
    // FlashInfer refuses to import while kernels of another version are installed, which would
    // stop its own CLI from replacing them (same env vLLM's `download-kernels` passes).
    const installEnv = { ...env, FLASHINFER_DISABLE_VERSION_CHECK: "1" };
    const inst = await run([venvPython, ...flashinferInstallArgv(plan)], { env: installEnv, timeoutMs: 900_000 });
    const seconds = Math.max(0, Math.round((now() - t0) / 1000));
    const verify = inst.code === 0 ? parseTagged<{ bytes: number }>((await run([venvPython, "-c", VERIFY_PY], { env, timeoutMs: 180_000 })).stdout, "MANTHAN_VERIFY") : null;
    if (!verify) {
      // Half-installed or mismatched kernels must not stay: they can stop FlashInfer importing.
      await run([venvPython, "-m", "pip", "uninstall", "-y", "flashinfer-jit-cache", `flashinfer-jit-cache-${plan.arch}`], { env, timeoutMs: 300_000 });
      const reason = inst.code === 0 ? "installed kernels did not import" : `install exited ${inst.code}`;
      void report("runtime", "Precompiled GPU kernels could not be installed; the engine compiles them during startup", {
        level: "warn",
        detail: { stage: "runtime_install", cache: { kind: "precompiled", seconds } },
      });
      return { status: "failed", reason };
    }
    const bytes = Math.max(0, Math.floor(Number(verify.bytes) || 0));
    const detail: FleetBootDetail = { stage: "runtime_install", cache: { kind: "precompiled", bytes, seconds } };
    void report("runtime", `Installed precompiled GPU kernels for this GPU: ${(bytes / 1e9).toFixed(2)} GB in ${seconds} s`, { detail });
    return { status: "installed", bytes, seconds };
  } catch (e) {
    return { status: "failed", reason: e instanceof Error ? e.message : String(e) };
  }
}
