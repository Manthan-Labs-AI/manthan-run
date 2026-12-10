/**
 * The backend step of a local `serve` (open-source Manthan Run): which engine runs the model, the
 * MLX memory policy, and releasing the other engine's memory before a start. The rules are in
 * shared/mlx-backend.ts; this module joins them to the catalog entry, the memory facts and the
 * machine. llama.cpp keeps its own path untouched: when the backend is llama.cpp, nothing here
 * changes an environment variable, a file or an engine argument.
 */
import { spawnSync } from "node:child_process";
import { release } from "node:os";
import { mlxQualificationFor, mlxWeightsBytes, type MacRuntimeChoice, type MlxQualification } from "../shared/mac-mlx";
import {
  localMemoryDecision,
  localMemoryRefusal,
  localMinUsableCtx,
  type LocalMemoryFit,
} from "../shared/local-serve-memory";
import type { MacArchFacts } from "../shared/mac-memory-model";
import { mlxMemoryFit } from "../shared/mlx-memory-plan";
import {
  mlxStatusNote,
  selectLocalBackend,
  type BackendChoice,
  type MlxHardware,
  type MlxRuntimeState,
} from "../shared/mlx-backend";
import { manthanStateDir } from "../shared/state-dir";

export type BackendEntry = {
  id: string;
  displayName: string;
  nativeContext: number;
  minUsableContext?: number | null;
  memory?: Pick<MacArchFacts, "kvBytesPerToken" | "fixedStateGb"> | null;
};

export type BackendMemoryFacts = { ramGb: number; wiredCapGb?: number | null; availableGb?: number | null };

/** macOS major version from the Darwin kernel release (Darwin 23 = macOS 14, 24 = 15, 25 = 26). */
export function macosMajorFromDarwin(darwinRelease: string): number | null {
  const d = Number.parseInt(darwinRelease, 10);
  if (!Number.isFinite(d) || d < 20) return null;
  return d >= 25 ? d + 1 : d - 9;
}

export function thisMacMlxHardware(): MlxHardware {
  return {
    appleSilicon: process.platform === "darwin" && process.arch === "arm64",
    macosMajor: process.platform === "darwin" ? macosMajorFromDarwin(release()) : null,
  };
}

/** The MLX memory fit of an entry (null without catalog facts or a pinned weight size). */
export function mlxFitFor(entry: BackendEntry, q: MlxQualification, facts: BackendMemoryFacts, typedCtx?: number | null): LocalMemoryFit | null {
  const bytes = mlxWeightsBytes(q);
  if (!entry.memory || bytes <= 0) return null;
  return mlxMemoryFit({
    ramGb: facts.ramGb,
    wiredCapGb: facts.wiredCapGb ?? null,
    availableGb: facts.availableGb ?? null,
    safetensorsBytes: bytes,
    arch: entry.memory,
    nativeCtx: entry.nativeContext,
    minCtx: localMinUsableCtx(entry),
    ctx: typedCtx ?? null,
    ctxTyped: typedCtx != null,
  });
}

export type LocalBackendDecision =
  | { backend: "llamacpp"; reason: string; warning?: string }
  | { backend: "mlx"; reason: string; warning?: string; qualification: MlxQualification; fit: LocalMemoryFit; tight: boolean }
  | { refusal: string; exitCode: 2 };

/**
 * The backend for this serve. A memory refusal of an explicit MLX choice uses the llama.cpp
 * refusal text (same verdicts and numbers), naming the MLX conversion.
 */
export function decideLocalBackend(opts: {
  entry: BackendEntry;
  choice: BackendChoice;
  hardware: MlxHardware;
  runtime: MlxRuntimeState;
  facts: BackendMemoryFacts;
  typedCtx?: number | null;
  allowTight?: boolean;
  stage?: "before-download" | "before-load";
  qualification?: MlxQualification;
}): LocalBackendDecision {
  const q = opts.qualification ?? mlxQualificationFor(opts.entry.id);
  if (opts.choice === "llamacpp") return { backend: "llamacpp", reason: "llama.cpp was chosen" };
  // The memory fit only matters once MLX could be used at all (pinned and not unavailable).
  const fit = q.status === "unavailable" ? null : mlxFitFor(opts.entry, q, opts.facts, opts.typedCtx);
  const sel = selectLocalBackend({
    modelId: opts.entry.id,
    displayName: opts.entry.displayName,
    choice: opts.choice,
    qualification: q,
    hardware: opts.hardware,
    runtime: opts.runtime,
    mlxMemory: fit?.verdict ?? null,
  });
  if ("refusal" in sel) return { refusal: sel.refusal, exitCode: 2 };
  if (sel.backend === "llamacpp") return { backend: "llamacpp", reason: sel.reason };
  if (!fit) return { refusal: `MLX is not available for ${opts.entry.displayName}: its memory plan cannot be computed. Use --backend llamacpp.`, exitCode: 2 };
  const decision = localMemoryDecision(fit, opts.allowTight === true);
  if (decision === "refuse") {
    return {
      refusal: localMemoryRefusal({
        displayName: opts.entry.displayName,
        quant: "MLX",
        fit,
        alternative: null,
        stage: opts.stage ?? "before-download",
        allowTight: opts.allowTight === true,
      }),
      exitCode: 2,
    };
  }
  return { backend: "mlx", reason: sel.reason, ...(sel.warning ? { warning: sel.warning } : {}), qualification: q, fit, tight: decision === "start_tight" };
}

/**
 * Engine processes a previous Manthan serve left behind (its state dir in the command line). The
 * caller runs this only when no local server is running, so it never stops a live serve.
 */
export function manthanEnginePatterns(stateDir: string): Record<MacRuntimeChoice, string> {
  const dir = stateDir.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return {
    llamacpp: `${dir}/bin/.*/llama-server`,
    mlx: `${dir}/mlx/manthan_mlx_server\\.py`,
  };
}

/**
 * Before an engine starts: stop the other backend's Manthan engine if an earlier serve left it
 * running, so its memory is released (switching from llama.cpp to MLX or back must not hold two
 * models). TERM, a short grace, then KILL. Only the other backend's pattern: a llama.cpp start
 * touches nothing of its own path.
 */
export function stopOtherBackendEngine(
  starting: MacRuntimeChoice,
  env: NodeJS.ProcessEnv = process.env,
  run: (cmd: string, args: string[]) => void = (cmd, args) => {
    spawnSync(cmd, args, { stdio: "ignore" });
  },
): string {
  const other: MacRuntimeChoice = starting === "mlx" ? "llamacpp" : "mlx";
  const pattern = manthanEnginePatterns(manthanStateDir(env))[other];
  run("pkill", ["-TERM", "-f", pattern]);
  run("sleep", ["0.5"]);
  run("pkill", ["-9", "-f", pattern]);
  return pattern;
}

/** The licence notice before the first MLX download of a model (same facts as the GGUF notice). */
export function mlxLicenseNotice(
  entry: BackendEntry & { developer: string; license: string; licenseNote?: string | null },
  q: MlxQualification,
  origin = "https://huggingface.co",
): string {
  const gb = (mlxWeightsBytes(q) / 1e9).toFixed(1);
  return [
    `${entry.displayName} (${entry.id}), MLX, ${gb} GB`,
    `  Developer:  ${entry.developer}`,
    `  Licence:    ${entry.license}`,
    ...(entry.licenseNote ? [`  Note:       ${entry.licenseNote}`] : []),
    `  Source:     ${origin}/${q.hfRepo} (revision ${(q.revision ?? "").slice(0, 12)})`,
    "You are responsible for following the model's licence.",
  ].join("\n");
}

/** One row per model for `manthan models` and `doctor`: the MLX status and what auto runs. */
export function backendRows(
  entries: readonly BackendEntry[],
  choice: BackendChoice,
): Array<{ id: string; llamacpp: "supported"; mlx: MlxQualification["status"]; auto: MacRuntimeChoice; note: string }> {
  return entries.map((e) => {
    const q = mlxQualificationFor(e.id);
    // Without live memory facts auto is judged by qualification alone (serve re-checks memory).
    const auto: MacRuntimeChoice = choice === "llamacpp" || q.status !== "qualified" || q.preferred !== "mlx" || !q.toolCallQualified ? "llamacpp" : "mlx";
    return { id: e.id, llamacpp: "supported", mlx: q.status, auto, note: mlxStatusNote(q.status) };
  });
}

export function formatBackendTable(rows: ReturnType<typeof backendRows>, choice: BackendChoice): string {
  const head = `Backends (choice: ${choice}; change with --backend or \`manthan backend <auto|mlx|llamacpp>\`)`;
  const lines = rows.map((r) => `  ${r.id.padEnd(24)} llama.cpp ${r.llamacpp.padEnd(10)} MLX ${r.mlx.padEnd(13)} auto runs ${r.auto === "mlx" ? "MLX" : "llama.cpp"}`);
  return [head, ...lines].join("\n");
}
