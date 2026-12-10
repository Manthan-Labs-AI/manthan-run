/**
 * Backend selection for a local `serve` on a Mac: llama.cpp or MLX (open-source Manthan Run).
 *
 * The user's choice is `auto`, `mlx` or `llamacpp`, from (first wins) `--backend`, the
 * `MANTHAN_BACKEND` environment variable, the saved choice for the model, the saved default
 * (`manthan backend <choice>`, `<state dir>/backend.json`), else `auto`.
 *
 * `auto` picks MLX only when every gate passes: the model's MLX status is "qualified" with a valid
 * pin, its preferred backend is MLX, this Mac can run MLX, the MLX runtime can be installed, the
 * MLX memory plan fits now, and (the local server answers coding clients) the MLX path passed the
 * tool-call qualification. Otherwise llama.cpp. Apple Silicon alone never selects MLX.
 *
 * An explicit `mlx` on an "experimental" model warns and runs; on an "unavailable" model, a model
 * without a valid pin, a Mac that cannot run MLX, or a memory refusal it refuses with the reason.
 * Pure apart from the small config file helpers at the end.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { manthanStateDir } from "./state-dir";
import { mlxPinProblem, type MacRuntimeChoice, type MlxQualification } from "./mac-mlx";

export type BackendChoice = "auto" | MacRuntimeChoice;

export const BACKEND_ENV = "MANTHAN_BACKEND";
export const BACKEND_CHOICES: readonly BackendChoice[] = ["auto", "mlx", "llamacpp"];

/** Lower-case words people type for a backend; null when it is not one. */
export function parseBackendChoice(raw: string | null | undefined): BackendChoice | null {
  const v = (raw ?? "").trim().toLowerCase().replace(/[\s_.-]/g, "");
  if (v === "auto") return "auto";
  if (v === "mlx") return "mlx";
  if (v === "llamacpp" || v === "llama") return "llamacpp";
  return null;
}

export const BACKEND_CHOICE_ERROR = "--backend must be auto, mlx or llamacpp";

/** The name a user reads. */
export function backendLabel(b: MacRuntimeChoice): string {
  return b === "mlx" ? "MLX" : "llama.cpp";
}

/* ------------------------------------------------------------------ the saved choice */

export type BackendConfig = { backend?: BackendChoice; models?: Record<string, BackendChoice> };

export function backendConfigPath(env: NodeJS.ProcessEnv = process.env): string {
  return join(manthanStateDir(env), "backend.json");
}

/** The saved choices; unknown values are dropped (an unreadable file reads as empty). */
export function parseBackendConfig(text: string): BackendConfig {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return {};
  }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const r = raw as Record<string, unknown>;
  const out: BackendConfig = {};
  const def = typeof r.backend === "string" ? parseBackendChoice(r.backend) : null;
  if (def) out.backend = def;
  if (r.models && typeof r.models === "object" && !Array.isArray(r.models)) {
    const models: Record<string, BackendChoice> = {};
    for (const [id, v] of Object.entries(r.models as Record<string, unknown>)) {
      const c = typeof v === "string" ? parseBackendChoice(v) : null;
      if (c && id.trim()) models[id.trim().toLowerCase()] = c;
    }
    if (Object.keys(models).length) out.models = models;
  }
  return out;
}

export function readBackendConfig(path: string = backendConfigPath()): BackendConfig {
  try {
    return existsSync(path) ? parseBackendConfig(readFileSync(path, "utf8")) : {};
  } catch {
    return {};
  }
}

/** Save the default (no model) or one model's choice. */
export function writeBackendConfig(choice: BackendChoice, opts: { model?: string | null; path?: string } = {}): BackendConfig {
  const path = opts.path ?? backendConfigPath();
  const cfg = readBackendConfig(path);
  const model = opts.model?.trim().toLowerCase();
  if (model) cfg.models = { ...(cfg.models ?? {}), [model]: choice };
  else cfg.backend = choice;
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(cfg, null, 2)}\n`, { mode: 0o600 });
  return cfg;
}

export type BackendChoiceSource = "flag" | "env" | "model-config" | "config" | "default";

/** The choice in force and where it came from. A bad flag throws; a bad env value is ignored with a notice. */
export function resolveBackendChoice(opts: {
  flag?: string | null;
  env?: NodeJS.ProcessEnv;
  config?: BackendConfig;
  modelId?: string | null;
}): { choice: BackendChoice; source: BackendChoiceSource; notice?: string } {
  if (opts.flag != null && opts.flag !== "") {
    const c = parseBackendChoice(opts.flag);
    if (!c) throw new Error(BACKEND_CHOICE_ERROR);
    return { choice: c, source: "flag" };
  }
  const envRaw = (opts.env ?? process.env)[BACKEND_ENV];
  let notice: string | undefined;
  if (envRaw != null && envRaw.trim() !== "") {
    const c = parseBackendChoice(envRaw);
    if (c) return { choice: c, source: "env" };
    notice = `${BACKEND_ENV}=${envRaw.trim()} is not auto, mlx or llamacpp; ignored.`;
  }
  const model = opts.modelId?.trim().toLowerCase();
  const perModel = model ? opts.config?.models?.[model] : undefined;
  if (perModel) return { choice: perModel, source: "model-config", ...(notice ? { notice } : {}) };
  if (opts.config?.backend) return { choice: opts.config.backend, source: "config", ...(notice ? { notice } : {}) };
  return { choice: "auto", source: "default", ...(notice ? { notice } : {}) };
}

/* ------------------------------------------------------------------ selection */

export type MlxHardware = {
  /** darwin and arm64. */
  appleSilicon: boolean;
  /** macOS major version when known (the pinned mlx wheels need macOS 14 or later). */
  macosMajor?: number | null;
};

/** The MLX runtime on this Mac: present, installable (download allowed), or neither. */
export type MlxRuntimeState = "installed" | "installable" | "missing";

export const MLX_MIN_MACOS_MAJOR = 14;

export type BackendSelectionInput = {
  modelId: string;
  displayName: string;
  choice: BackendChoice;
  qualification: MlxQualification;
  hardware: MlxHardware;
  runtime: MlxRuntimeState;
  /** The MLX memory verdict (null when it cannot be computed, which counts as not fitting). */
  mlxMemory: "fits_now" | "close_apps" | "too_large" | null;
  /** The server answers coding clients (Claude Code, OpenCode). True for every local serve today. */
  codingClients?: boolean;
};

export type BackendSelection =
  | { backend: MacRuntimeChoice; reason: string; warning?: string }
  | { refusal: string };

function hardwareProblem(hw: MlxHardware): string | null {
  if (!hw.appleSilicon) return "MLX needs a Mac with Apple Silicon";
  if (hw.macosMajor != null && hw.macosMajor < MLX_MIN_MACOS_MAJOR) return `MLX needs macOS ${MLX_MIN_MACOS_MAJOR} or later`;
  return null;
}

/**
 * The plain text users see for a model's MLX status (refusals, the models table, `doctor --json`).
 * The qualification's own `note` is an internal engineering reason and is never printed.
 */
export function mlxStatusNote(status: MlxQualification["status"]): string {
  if (status === "qualified") return "MLX is ready for this model.";
  if (status === "experimental") return "MLX is experimental for this model; not every check has passed yet. llama.cpp is recommended.";
  return "MLX is not available for this model yet; llama.cpp runs it.";
}

const MEMORY_WORDS = { close_apps: "the MLX memory plan does not fit the memory free right now", too_large: "the MLX memory plan does not fit this Mac" } as const;

/** Why `auto` keeps llama.cpp (null when every gate passes). */
export function mlxAutoBlocker(input: BackendSelectionInput): string | null {
  const q = input.qualification;
  if (q.status !== "qualified") return `MLX is ${q.status} for this model`;
  const pin = mlxPinProblem(q);
  if (pin) return pin;
  if (q.preferred !== "mlx") return "llama.cpp is the recommended backend for this model";
  const hw = hardwareProblem(input.hardware);
  if (hw) return hw;
  if (input.runtime === "missing") return "the MLX runtime is not installed and cannot be downloaded now";
  if ((input.codingClients ?? true) && !q.toolCallQualified) return "MLX has not passed the coding-client checks for this model";
  if (input.mlxMemory == null) return "the MLX memory plan is unknown";
  if (input.mlxMemory !== "fits_now") return MEMORY_WORDS[input.mlxMemory];
  return null;
}

export function selectLocalBackend(input: BackendSelectionInput): BackendSelection {
  const name = input.displayName;
  if (input.choice === "llamacpp") return { backend: "llamacpp", reason: "llama.cpp was chosen" };
  if (input.choice === "auto") {
    const blocker = mlxAutoBlocker(input);
    return blocker ? { backend: "llamacpp", reason: `auto: ${blocker}` } : { backend: "mlx", reason: "auto: MLX is ready for this model and fits now" };
  }
  // Explicit MLX.
  const q = input.qualification;
  if (q.status === "unavailable") {
    // Plain text only: the internal reason (q.note) stays in shared/mac-mlx.ts.
    return { refusal: `MLX is not available for ${name} yet; llama.cpp runs it. Use --backend llamacpp, or --backend auto.` };
  }
  const pin = mlxPinProblem(q);
  if (pin) return { refusal: `MLX is not available for ${name}: ${pin}. Use --backend llamacpp, or --backend auto.` };
  const hw = hardwareProblem(input.hardware);
  if (hw) return { refusal: `${hw}. Use --backend llamacpp.` };
  if (input.runtime === "missing") {
    return { refusal: "The MLX runtime is not installed, and it cannot be downloaded now (offline). Run once with the network on, or use --backend llamacpp." };
  }
  const warnings: string[] = [];
  if (q.status === "experimental") warnings.push(`MLX is experimental for ${name}; not every check has passed yet.`);
  if ((input.codingClients ?? true) && !q.toolCallQualified) warnings.push("Coding clients (Claude Code, OpenCode) have not passed their checks on MLX for this model; llama.cpp is recommended for them.");
  return warnings.length
    ? { backend: "mlx", reason: "MLX was chosen", warning: `Warning: ${warnings.join(" ")}` }
    : { backend: "mlx", reason: "MLX was chosen" };
}

/** The one line `serve` prints with the backend in force. */
export function backendStartLine(backend: MacRuntimeChoice, reason: string): string {
  return `[manthan] Backend: ${backendLabel(backend)} (${reason}).`;
}
