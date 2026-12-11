/**
 * `manthan launch [claude|opencode]`: start Claude Code or OpenCode in the current folder, pointed at
 * the Manthan workspace this computer is connected to (launcher spec, 10 Dec 2026).
 *
 *   manthan launch                                     menu: Claude Code or OpenCode
 *   manthan launch claude   [--model ID] [--yes] [--local] [--debug] [-- <args for claude>]
 *   manthan launch opencode [--model ID] [--yes] [--local] [--config] [--debug] [-- <args for opencode>]
 *
 * Local mode (--local, or automatic in local mode with no saved account key): the client uses the model that
 * `manthan serve` / `manthan run --local` is serving on this Mac, like `ollama launch` uses the running Ollama.
 * It never starts a server or a model: with none running it says how to start one.
 *
 * Rules (each has a test in manthan-launch.test.ts):
 * - Authentication is the member API key `manthan connect` saved (Keychain or the 0600 file). No new
 *   credential. With none saved, the existing connect flow runs (install code or hidden key prompt).
 * - The models come from GET /v1/models with that key: the list the console's Coding setup shows.
 *   A hosted model is "included in your plan" only when the list says so (manthan_usage_weight, set
 *   for a license's plan models); every other hosted model is "pay-as-you-go (charged per use)".
 *   A pay-as-you-go model is never chosen without an explicit act: picked in the menu (confirmed when
 *   the person has a plan), or `--model` plus a confirmation (`--yes` accepts).
 * - Configuration is the child's environment only. Claude Code: the ANTHROPIC_* variables. OpenCode:
 *   its inline config variable (OPENCODE_CONFIG_CONTENT). No file of the person's is written or read.
 * - The key is set only in the child's environment: never in argv, never printed (`--config` and
 *   `--debug` show a placeholder), never in a shell line for the person to copy.
 * - The client runs in the current folder with the terminal; its exit code is passed through.
 * - A missing client is reported with the official install command for this OS. Nothing is installed.
 */
import { spawn, spawnSync } from "node:child_process";
import { readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, join } from "node:path";

export type LaunchClient = "claude" | "opencode";
export const LAUNCH_CLIENTS: LaunchClient[] = ["claude", "opencode"];
export const CLIENT_LABEL: Record<LaunchClient, string> = { claude: "Claude Code", opencode: "OpenCode" };

/** The variable the OpenCode config reads the key from ({env:...}), set only in the child's environment. */
export const OPENCODE_KEY_ENV = "MANTHAN_API_KEY";
export const OPENCODE_CONFIG_ENV = "OPENCODE_CONFIG_CONTENT";
const REDACTED = "<hidden>";

export type LaunchArgs = {
  client?: LaunchClient;
  model?: string;
  yes: boolean;
  /** --local: the model `manthan serve` is serving on this Mac, not Manthan Cloud. */
  local: boolean;
  config: boolean;
  debug: boolean;
  passthrough: string[];
};

export class LaunchError extends Error {
  constructor(message: string, readonly exitCode = 2) {
    super(message);
    this.name = "LaunchError";
  }
}

export const LAUNCH_USAGE = "Use: manthan launch [claude|opencode] [--model <id>] [--yes] [--local] [--config] [--debug] [-- <client args>]";

/** Arguments after `manthan launch`. Everything after `--` goes to the client unchanged. */
export function parseLaunchArgs(argv: string[]): LaunchArgs {
  const out: LaunchArgs = { yes: false, local: false, config: false, debug: false, passthrough: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--") {
      out.passthrough = argv.slice(i + 1);
      break;
    }
    if (a === "-m" || a === "--model") {
      const v = argv[++i];
      if (!v || v.startsWith("-")) throw new LaunchError(`Missing value after ${a}. ${LAUNCH_USAGE}`);
      out.model = v.trim();
      continue;
    }
    if (a.startsWith("--model=")) {
      out.model = a.slice("--model=".length).trim();
      if (!out.model) throw new LaunchError(`Missing value after --model. ${LAUNCH_USAGE}`);
      continue;
    }
    if (a === "-y" || a === "--yes") {
      out.yes = true;
      continue;
    }
    if (a === "--config") {
      out.config = true;
      continue;
    }
    if (a === "--local") {
      out.local = true;
      continue;
    }
    if (a === "--debug") {
      out.debug = true;
      continue;
    }
    if (!a.startsWith("-") && !out.client) {
      const c = a.toLowerCase();
      if (c === "claude" || c === "claude-code") out.client = "claude";
      else if (c === "opencode") out.client = "opencode";
      else throw new LaunchError(`Unknown client "${a}". ${LAUNCH_USAGE}`);
      continue;
    }
    // A key must never travel in argv: refuse the account flags here instead of ignoring them.
    if (/^(-k|--api-key|--token|--key)(=|$)/.test(a)) {
      throw new LaunchError("`manthan launch` uses the key saved by `manthan connect`. It never takes a key on the command line.");
    }
    throw new LaunchError(`Unknown argument "${a}". ${LAUNCH_USAGE}`);
  }
  if (out.config && out.client === "claude") {
    throw new LaunchError("--config prints the OpenCode configuration: use `manthan launch opencode --config`.");
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Models
// ---------------------------------------------------------------------------------------------

/**
 * How the person's access to a model works, as they see it.
 *   plan  hosted, included in the person's plan
 *   payg  hosted, charged per use
 *   own   runs on the organization's own machines (customer-owned or Manthan-managed GPU)
 *   byok  the organization's own provider key
 *   local the model `manthan serve` is serving on this Mac
 */
export type ModelAccess = "plan" | "payg" | "own" | "byok" | "local";

export type LaunchModel = {
  id: string;
  access: ModelAccess;
  available: boolean;
  isDefault: boolean;
  contextTokens: number | null;
  maxOutputTokens: number | null;
  inputModalities: string[] | null;
};

export const ACCESS_LABEL: Record<ModelAccess, string> = {
  plan: "included in your plan",
  payg: "pay-as-you-go (charged per use)",
  own: "your organization's machines",
  byok: "your organization's provider key",
  local: "on this Mac",
};

const positiveInt = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) && v > 0 ? Math.floor(v) : null);

/** The OpenAI-shaped GET /v1/models rows (apps/api keyModelList) as launch models. */
export function classifyModels(body: unknown): LaunchModel[] {
  const rows = Array.isArray((body as { data?: unknown })?.data) ? ((body as { data: unknown[] }).data) : [];
  const out: LaunchModel[] = [];
  const seen = new Set<string>();
  for (const raw of rows) {
    const r = (raw ?? {}) as Record<string, unknown>;
    const id = typeof r.id === "string" ? r.id.trim() : "";
    if (!id || seen.has(id.toLowerCase())) continue;
    seen.add(id.toLowerCase());
    const hosted = r.execution_mode === "managed_inference" || r.manthan_destination === "hosted";
    const access: ModelAccess = r.owned_by === "local"
      ? "local"
      : r.owned_by === "manthan-hybrid"
      ? "byok"
      : hosted
        ? (typeof r.manthan_usage_weight === "number" ? "plan" : "payg")
        : "own";
    const modalities = Array.isArray(r.input_modalities) && r.input_modalities.every((m) => typeof m === "string") ? (r.input_modalities as string[]) : null;
    out.push({
      id,
      access,
      available: r.available !== false,
      isDefault: r.default === true,
      contextTokens: positiveInt(r.context_length) ?? positiveInt(r.context_window) ?? positiveInt(r.max_input_tokens),
      maxOutputTokens: positiveInt(r.max_tokens),
      inputModalities: modalities,
    });
  }
  return out;
}

export const hasPlan = (models: LaunchModel[]): boolean => models.some((m) => m.access === "plan");

/**
 * The model chosen when the person does not name one. Never a pay-as-you-go model: with a plan,
 * the plan's default (else its first model); otherwise a ready model of the organization's own
 * machines, then its provider key. null: the person must choose (every model is pay-as-you-go).
 */
export function defaultModel(models: LaunchModel[]): LaunchModel | null {
  const ready = models.filter((m) => m.available);
  const plan = ready.filter((m) => m.access === "plan");
  if (plan.length) return plan.find((m) => m.isDefault) ?? plan[0]!;
  return ready.find((m) => m.access === "own") ?? ready.find((m) => m.access === "byok") ?? ready.find((m) => m.access === "local") ?? null;
}

/** The order the menu shows: the default first, then plan, own, provider key, pay-as-you-go. */
export function menuOrder(models: LaunchModel[]): LaunchModel[] {
  const rank: Record<ModelAccess, number> = { plan: 0, own: 1, byok: 2, local: 3, payg: 4 };
  const def = defaultModel(models);
  return [...models].sort((a, b) => {
    if (a === def) return -1;
    if (b === def) return 1;
    if (a.available !== b.available) return a.available ? -1 : 1;
    return rank[a.access] - rank[b.access];
  });
}

/** The menu line for one model. */
export function modelLine(m: LaunchModel, index: number, isDefault: boolean): string {
  const ctx = m.contextTokens ? `, ${Math.round(m.contextTokens / 1024)}K context` : "";
  const state = m.available ? "" : " (starting)";
  return `  ${String(index + 1).padStart(2)}. ${m.id}${state}  [${ACCESS_LABEL[m.access]}${ctx}]${isDefault ? "  (default)" : ""}`;
}

/** `--model ID`: the listed model with that id (case-insensitive), or a refusal naming the list. */
export function findModel(models: LaunchModel[], wanted: string): LaunchModel {
  const w = wanted.trim().replace(/^manthan\//i, "").replace(/^anthropic\.manthan\./i, "");
  const hit = models.find((m) => m.id.toLowerCase() === w.toLowerCase());
  if (hit) return hit;
  const list = models.length ? models.map((m) => `  ${m.id}  [${ACCESS_LABEL[m.access]}]`).join("\n") : "  (none)";
  throw new LaunchError(`"${wanted}" is not one of the models your key can use. Available:\n${list}`);
}

/**
 * GET /v1/models with the saved key: the OpenAI-shaped list (no anthropic-version header, a non-Claude
 * user agent) so each row carries its access facts. HTTPS host only (checked by the caller); a
 * redirect would carry the key elsewhere and is refused.
 */
export async function fetchLaunchModels(opts: {
  apiBase: string;
  apiKey: string;
  enterpriseId?: string;
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
}): Promise<LaunchModel[]> {
  const headers: Record<string, string> = { authorization: `Bearer ${opts.apiKey}`, "user-agent": "manthan-launch", accept: "application/json" };
  if (opts.enterpriseId) headers["x-enterprise-id"] = opts.enterpriseId;
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(`${opts.apiBase}/v1/models`, {
      headers,
      redirect: "error",
      signal: AbortSignal.timeout(opts.timeoutMs ?? 15_000),
    });
  } catch {
    throw new LaunchError(`Manthan (${opts.apiBase}) could not be reached to list your models. Check the network and try again.`, 69);
  }
  if (res.status === 401 || res.status === 403) {
    throw new LaunchError("Manthan did not accept the saved key. Run `manthan connect` with a new install code or key, then try again.", 77);
  }
  if (!res.ok) throw new LaunchError(`Manthan answered ${res.status} when listing your models. Try again in a minute.`, 69);
  return classifyModels(await res.json().catch(() => null));
}

// ---------------------------------------------------------------------------------------------
// Client environment
// ---------------------------------------------------------------------------------------------

/** The id Claude Code uses for a Manthan model (same rule as the console's claudeModelId). */
export function claudeModelId(id: string): string {
  const t = id.trim();
  if (!t || /claude|anthropic/i.test(t)) return t;
  return `anthropic.manthan.${t}`;
}

/**
 * Claude Code's environment: Anthropic Messages at the Manthan API base (no /v1), the saved key as the
 * bearer token, the chosen model in every model slot (main, Opus, Sonnet, Haiku and the background
 * model under its older name), gateway model discovery for /model, experimental betas off, and the
 * model's context window. The same lines the console's Coding setup shows.
 */
export function claudeEnv(opts: { apiBase: string; apiKey: string; model: LaunchModel; enterpriseId?: string }): Record<string, string> {
  const id = claudeModelId(opts.model.id);
  const env: Record<string, string> = {
    ANTHROPIC_BASE_URL: opts.apiBase,
    ANTHROPIC_AUTH_TOKEN: opts.apiKey,
    // Empty, so a key already exported in the person's shell is not sent to Manthan instead.
    ANTHROPIC_API_KEY: "",
    // The launcher owns the routing: Claude Code then ignores ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY and
    // CLAUDE_CODE_USE_* in the person's settings files (code.claude.com/docs/en/env-vars), so a saved
    // setup for another provider cannot send this session elsewhere. Their files are not changed.
    CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST: "1",
    CLAUDE_CODE_USE_BEDROCK: "",
    CLAUDE_CODE_USE_VERTEX: "",
    CLAUDE_CODE_USE_FOUNDRY: "",
    CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "1",
    CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
    ANTHROPIC_MODEL: id,
    ANTHROPIC_DEFAULT_OPUS_MODEL: id,
    ANTHROPIC_DEFAULT_SONNET_MODEL: id,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: id,
    // Older name of the background model, still read by older Claude Code versions (console parity).
    ANTHROPIC_SMALL_FAST_MODEL: id,
    CLAUDE_CODE_SUBAGENT_MODEL: id,
  };
  if (opts.model.contextTokens) env.CLAUDE_CODE_MAX_CONTEXT_TOKENS = String(opts.model.contextTokens);
  if (opts.enterpriseId) env.ANTHROPIC_CUSTOM_HEADERS = `X-Enterprise-Id: ${opts.enterpriseId}`;
  return env;
}

/** OpenCode compacts by each model's limit: the served context, and output capped as the console does. */
function openCodeModelEntry(m: LaunchModel): Record<string, unknown> {
  // Every model is selectable in OpenCode's /models; a pay-as-you-go one says so in its name.
  const entry: Record<string, unknown> = { name: m.access === "payg" ? `${m.id} (pay-as-you-go)` : m.id };
  if (m.contextTokens) {
    const out = Math.min(m.contextTokens, m.maxOutputTokens ?? Math.min(32_768, Math.floor(m.contextTokens / 4)));
    entry.limit = { context: m.contextTokens, output: out };
  }
  if (m.inputModalities) entry.modalities = { input: m.inputModalities, output: ["text"] };
  return entry;
}

/**
 * The OpenCode configuration: provider `manthan` (OpenAI-compatible at `${apiBase}/v1`), every model the
 * key can use with its own limits, and the chosen model as the starting model. The key is read from
 * MANTHAN_API_KEY ({env:...}), so the configuration itself never holds it and `--config` can print it.
 */
export function openCodeConfig(opts: { apiBase: string; models: LaunchModel[]; start: LaunchModel; enterpriseId?: string }): Record<string, unknown> {
  const models: Record<string, unknown> = {};
  for (const m of [opts.start, ...opts.models]) if (!(m.id in models)) models[m.id] = openCodeModelEntry(m);
  const headers: Record<string, string> = { "X-Manthan-Client": "opencode" };
  if (opts.enterpriseId) headers["X-Enterprise-Id"] = opts.enterpriseId;
  return {
    $schema: "https://opencode.ai/config.json",
    model: `manthan/${opts.start.id}`,
    provider: {
      manthan: {
        name: "Manthan",
        npm: "@ai-sdk/openai-compatible",
        options: { baseURL: `${opts.apiBase}/v1`, apiKey: `{env:${OPENCODE_KEY_ENV}}`, includeUsage: true, headers },
        models,
      },
    },
  };
}

/**
 * OpenCode 2's native shape (opencode.ai/docs/providers): `providers`, `package`, `settings`, and the
 * input modalities under `capabilities`. Same content as the OpenCode 1 shape above (the conversion
 * Ollama's launcher makes, cmd/launch/opencode.go openCodeConfigForVersion).
 */
export function openCodeConfigV2(v1: Record<string, unknown>): Record<string, unknown> {
  const p = ((v1.provider as Record<string, Record<string, unknown>>).manthan)!;
  const models: Record<string, unknown> = {};
  for (const [id, raw] of Object.entries(p.models as Record<string, Record<string, unknown>>)) {
    const { modalities, ...rest } = raw;
    models[id] = modalities ? { ...rest, capabilities: modalities } : rest;
  }
  return {
    $schema: v1.$schema,
    model: v1.model,
    providers: { manthan: { name: p.name, package: "@opencode/ai/providers/openai-compatible", settings: p.options, models } },
  };
}

/** The installed OpenCode's major version (1 or 2), from `opencode --version`; null when unknown. */
export function openCodeMajor(versionOutput: string): 1 | 2 | null {
  const m = versionOutput.trim().split(/\s+/).pop()?.replace(/^v/, "").match(/^(\d+)\./);
  const major = m ? Number(m[1]) : NaN;
  return major === 1 || major === 2 ? major : null;
}

export function readOpenCodeMajor(exe: string): 1 | 2 | null {
  try {
    const plan = spawnPlan(exe, ["--version"]);
    const r = spawnSync(plan.command, plan.args, { encoding: "utf8", timeout: 5_000, windowsVerbatimArguments: plan.windowsVerbatimArguments });
    return r.status === 0 ? openCodeMajor(String(r.stdout || "")) : null;
  } catch {
    return null;
  }
}

export function openCodeEnv(opts: { apiBase: string; apiKey: string; models: LaunchModel[]; start: LaunchModel; enterpriseId?: string; major?: 1 | 2 | null }): Record<string, string> {
  const v1 = openCodeConfig(opts);
  return {
    [OPENCODE_CONFIG_ENV]: JSON.stringify(opts.major === 2 ? openCodeConfigV2(v1) : v1),
    [OPENCODE_KEY_ENV]: opts.apiKey,
  };
}

/**
 * The arguments OpenCode starts with. With none given: OpenCode 2 runs its own server (`--standalone`),
 * because its shared background server does not see this launch's inline configuration; OpenCode 1 is
 * told the model, so an agent's own model setting does not override the choice. Given arguments are
 * passed unchanged.
 */
export function openCodeArgs(passthrough: string[], major: 1 | 2 | null, model: LaunchModel): string[] {
  if (passthrough.length) return passthrough;
  if (major === 2) return ["--standalone"];
  if (major === 1) return ["--model", `manthan/${model.id}`];
  return [];
}

/** The variables shown by `--debug`, with the key replaced. */
export function redactEnv(env: Record<string, string>, apiKey: string): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(env)) out[k] = apiKey && v.includes(apiKey) ? v.split(apiKey).join(REDACTED) : v;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Local mode: the model `manthan serve` is serving on this Mac
// ---------------------------------------------------------------------------------------------

export type LocalServerState = { pid: number; port: number; host: string; model: string; ctx: number | null };

/** How to find the local server; the CLI passes the real state file and helpers (tests pass fakes). */
export type LocalDeps = {
  statePath: string;
  keyPath: string;
  readState: (path: string) => LocalServerState | null;
  baseUrl: (host: string, port: number) => string;
  pidAlive?: (pid: number) => boolean;
  readKey?: (path: string) => string | null;
};

export const NO_LOCAL_SERVER = "No local model is running on this Mac. Start one in another terminal with `manthan serve <model>` (`manthan models` lists them), then run the same `manthan launch` command again. `manthan launch` never starts a model itself.";

const defaultPidAlive = (pid: number): boolean => {
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return (err as NodeJS.ErrnoException).code === "EPERM";
  }
};

const defaultReadKey = (path: string): string | null => {
  try {
    const k = readFileSync(path, "utf8").trim();
    return k || null;
  } catch {
    return null;
  }
};

/**
 * The running local server: its address and the token clients send. The token is the key file's content
 * when one exists (`manthan serve --allow-remote` requires it), otherwise "local", the value the serve banner
 * tells clients to use. null state, or a recorded process that is gone: not running.
 */
export function findLocalServer(d: LocalDeps): { baseUrl: string; token: string; state: LocalServerState } {
  const state = d.readState(d.statePath);
  if (!state || !(d.pidAlive ?? defaultPidAlive)(state.pid)) throw new LaunchError(NO_LOCAL_SERVER);
  const token = (d.readKey ?? defaultReadKey)(d.keyPath) ?? "local";
  return { baseUrl: d.baseUrl(state.host, state.port), token, state };
}

/** GET /v1/models on the local server (loopback only). */
export async function fetchLocalModels(opts: { baseUrl: string; token: string; fetchImpl?: typeof fetch }): Promise<LaunchModel[]> {
  let res: Response;
  try {
    res = await (opts.fetchImpl ?? fetch)(`${opts.baseUrl}/v1/models`, {
      headers: { authorization: `Bearer ${opts.token}`, accept: "application/json" },
      redirect: "error",
      signal: AbortSignal.timeout(5_000),
    });
  } catch {
    throw new LaunchError(NO_LOCAL_SERVER);
  }
  if (res.status === 401 || res.status === 403) {
    throw new LaunchError("The local server refused the local key. Restart `manthan serve`, then try again.");
  }
  if (!res.ok) throw new LaunchError(`The local server answered ${res.status}. Restart \`manthan serve\`, then try again.`);
  return classifyModels(await res.json().catch(() => null)).map((m) => ({ ...m, access: "local" as const }));
}

/**
 * Claude Code on the local server: the same lines the `manthan serve` banner prints, set only in the child's
 * environment. The model id is the local one, as the server lists it.
 */
export function claudeLocalEnv(opts: { baseUrl: string; token: string; model: LaunchModel }): Record<string, string> {
  const id = opts.model.id;
  const env: Record<string, string> = {
    ANTHROPIC_BASE_URL: opts.baseUrl,
    ANTHROPIC_AUTH_TOKEN: opts.token,
    ANTHROPIC_API_KEY: "",
    CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST: "1",
    CLAUDE_CODE_USE_BEDROCK: "",
    CLAUDE_CODE_USE_VERTEX: "",
    CLAUDE_CODE_USE_FOUNDRY: "",
    CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
    ANTHROPIC_MODEL: id,
    ANTHROPIC_DEFAULT_OPUS_MODEL: id,
    ANTHROPIC_DEFAULT_SONNET_MODEL: id,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: id,
    ANTHROPIC_SMALL_FAST_MODEL: id,
    CLAUDE_CODE_SUBAGENT_MODEL: id,
  };
  if (opts.model.contextTokens) env.CLAUDE_CODE_MAX_CONTEXT_TOKENS = String(opts.model.contextTokens);
  return env;
}

// ---------------------------------------------------------------------------------------------
// Finding and starting the client
// ---------------------------------------------------------------------------------------------

export type ResolveDeps = { platform?: NodeJS.Platform; env?: NodeJS.ProcessEnv; home?: string; isFile?: (p: string) => boolean };

const defaultIsFile = (p: string): boolean => {
  try {
    return statSync(p).isFile();
  } catch {
    return false;
  }
};

/** Where each client's official installer puts it when that folder is not yet on PATH. */
function knownLocations(client: LaunchClient, platform: NodeJS.Platform, home: string): string[] {
  if (platform === "win32") {
    return client === "claude" ? [join(home, ".local", "bin", "claude.exe")] : [join(home, ".opencode", "bin", "opencode.exe")];
  }
  return client === "claude"
    ? [join(home, ".local", "bin", "claude"), join(home, ".claude", "local", "claude")]
    : [join(home, ".opencode", "bin", "opencode")];
}

/**
 * The client's executable: PATH first (on Windows each PATHEXT form, `.exe` before `.cmd`), then the
 * official installers' own folders. null when it is not installed.
 */
export function resolveClient(client: LaunchClient, deps: ResolveDeps = {}): string | null {
  const platform = deps.platform ?? process.platform;
  const env = deps.env ?? process.env;
  const isFile = deps.isFile ?? defaultIsFile;
  const home = deps.home ?? homedir();
  const sepChar = platform === "win32" ? ";" : platform === process.platform ? delimiter : ":";
  const dirs = String(env.PATH ?? env.Path ?? "").split(sepChar).filter(Boolean);
  const names = platform === "win32"
    ? [".exe", ".cmd", ".bat", ...String(env.PATHEXT ?? "").split(";").map((e) => e.toLowerCase())]
        .filter((e, i, a) => e && a.indexOf(e) === i)
        .map((ext) => `${client}${ext}`)
    : [client];
  const join2 = (d: string, n: string) => (platform === "win32" ? `${d.replace(/[\\/]+$/, "")}\\${n}` : join(d, n));
  for (const d of dirs) for (const n of names) if (isFile(join2(d, n))) return join2(d, n);
  for (const p of knownLocations(client, platform, home)) if (isFile(p)) return p;
  return null;
}

/** The official install command for this OS, shown when the client is missing. */
export function installGuidance(client: LaunchClient, platform: NodeJS.Platform = process.platform): string {
  const label = CLIENT_LABEL[client];
  let lines: string[];
  if (client === "claude") {
    lines = platform === "win32"
      ? ["  PowerShell:  irm https://claude.ai/install.ps1 | iex", "  (or:  winget install Anthropic.ClaudeCode)"]
      : platform === "darwin"
        ? ["  curl -fsSL https://claude.ai/install.sh | bash", "  (or:  brew install --cask claude-code)"]
        : ["  curl -fsSL https://claude.ai/install.sh | bash"];
  } else {
    lines = platform === "win32"
      ? ["  Download the Windows build linked from https://opencode.ai/docs", "  (or OpenCode 1:  npm install -g opencode-ai)"]
      : platform === "darwin"
        ? ["  brew install opencode", "  (or:  curl -fsSL https://opencode.ai/v2/install | bash)"]
        : ["  curl -fsSL https://opencode.ai/v2/install | bash", "  (or:  npm install -g @opencode/cli)"];
  }
  return `${label} is not installed on this computer. Install it with:\n${lines.join("\n")}\nthen open a new terminal and run the same \`manthan launch\` command again.`;
}

/**
 * A Windows `.cmd`/`.bat` shim runs through cmd.exe, which re-parses its command line. Arguments that
 * cmd.exe would treat specially are refused rather than quoted (no shell string building). The key is
 * never on that line: it is in the environment.
 */
export function cmdShimArgsProblem(args: string[]): string | null {
  const bad = args.find((a) => /["%^&|<>!\r\n]/.test(a));
  return bad === undefined ? null : `This argument cannot be passed safely to a .cmd launcher on Windows: ${JSON.stringify(bad)}. Install the client's native .exe, or leave the argument out.`;
}

/** The command and arguments that start the client, without a shell. */
export function spawnPlan(exe: string, args: string[], platform: NodeJS.Platform = process.platform): { command: string; args: string[]; windowsVerbatimArguments?: boolean } {
  if (platform === "win32" && /\.(cmd|bat)$/i.test(exe)) {
    const problem = cmdShimArgsProblem(args);
    if (problem) throw new LaunchError(problem);
    const quoted = [exe, ...args].map((a) => `"${a}"`).join(" ");
    return { command: process.env.ComSpec || "cmd.exe", args: ["/d", "/s", "/c", `"${quoted}"`], windowsVerbatimArguments: true };
  }
  return { command: exe, args };
}

/**
 * Start the client in the current folder with the terminal, its environment extended by `extra`, and
 * resolve with its exit code. While it runs, Ctrl-C belongs to the client (the terminal sends it to
 * both processes; this one ignores it and waits).
 */
export function runClient(exe: string, args: string[], extra: Record<string, string>): Promise<number> {
  const plan = spawnPlan(exe, args);
  const env = { ...process.env, ...extra };
  return new Promise((resolve, reject) => {
    const ignore = () => {};
    process.on("SIGINT", ignore);
    const child = spawn(plan.command, plan.args, { cwd: process.cwd(), env, stdio: "inherit", windowsVerbatimArguments: plan.windowsVerbatimArguments });
    const forward = (sig: NodeJS.Signals) => () => child.kill(sig);
    const onTerm = forward("SIGTERM");
    const onHup = forward("SIGHUP");
    process.on("SIGTERM", onTerm);
    process.on("SIGHUP", onHup);
    const done = () => {
      process.off("SIGINT", ignore);
      process.off("SIGTERM", onTerm);
      process.off("SIGHUP", onHup);
    };
    child.on("error", (err) => {
      done();
      reject(new LaunchError(`${exe} could not be started: ${err.message}`, 127));
    });
    child.on("exit", (code, signal) => {
      done();
      resolve(code ?? (signal ? 128 + (signalNumber(signal) ?? 1) : 1));
    });
  });
}

function signalNumber(sig: NodeJS.Signals): number | null {
  const table: Partial<Record<NodeJS.Signals, number>> = { SIGHUP: 1, SIGINT: 2, SIGQUIT: 3, SIGKILL: 9, SIGTERM: 15 };
  return table[sig] ?? null;
}

// ---------------------------------------------------------------------------------------------
// The command
// ---------------------------------------------------------------------------------------------

export type LaunchIO = {
  /** A numbered choice: the index picked, or null when the person cancels. */
  choose(title: string, lines: string[], defaultIndex: number): Promise<number | null>;
  confirm(question: string): Promise<boolean>;
  interactive: boolean;
  log(line: string): void;
};

export type LaunchContext = {
  /** Manthan Cloud (unused with --local). */
  apiBase: string;
  apiKey: string;
  enterpriseId?: string;
  /** The local server (--local). */
  local?: LocalDeps;
  fetchImpl?: typeof fetch;
  resolve?: (client: LaunchClient) => string | null;
  run?: (exe: string, args: string[], env: Record<string, string>) => Promise<number>;
  platform?: NodeJS.Platform;
  /** The installed OpenCode's major version (default: `opencode --version`). */
  openCodeMajor?: (exe: string) => 1 | 2 | null;
};

/** Pick the model: `--model`, else the menu (interactive), else the default; pay-as-you-go needs an explicit act. */
export async function pickModel(args: LaunchArgs, models: LaunchModel[], io: LaunchIO): Promise<LaunchModel> {
  if (models.length === 0) {
    throw new LaunchError("Your key cannot use any model yet. In the console, choose a plan, add credit, connect a computer or add a provider key, then try again.");
  }
  const plan = hasPlan(models);
  const confirmPayg = async (m: LaunchModel, why: string): Promise<void> => {
    if (m.access !== "payg" || args.yes) return;
    if (!io.interactive) {
      throw new LaunchError(`${m.id} is pay-as-you-go (charged per use)${why}. Add --yes to use it anyway, or choose a model included in your plan with --model.`);
    }
    if (!(await io.confirm(`${m.id} is pay-as-you-go (charged per use)${why}. Use it?`))) throw new LaunchError("Cancelled. Nothing was started.", 1);
  };
  if (args.model) {
    const m = findModel(models, args.model);
    await confirmPayg(m, plan ? ", not part of your plan" : "");
    return m;
  }
  const def = defaultModel(models);
  if (io.interactive) {
    const ordered = menuOrder(models);
    const defIndex = def ? ordered.indexOf(def) : -1;
    const idx = await io.choose("Choose a model:", ordered.map((m, i) => modelLine(m, i, i === defIndex)), defIndex);
    if (idx === null) throw new LaunchError("Cancelled. Nothing was started.", 1);
    const m = ordered[idx]!;
    // With a plan, a pay-as-you-go pick is confirmed; without one the menu label is the choice.
    if (plan) await confirmPayg(m, ", not part of your plan");
    return m;
  }
  if (def) return def;
  throw new LaunchError(`Every model your key can use is pay-as-you-go (charged per use). Choose one with --model <id> --yes. Available:\n${models.map((m) => `  ${m.id}`).join("\n")}`);
}

/** `manthan launch ... --local`: the running local server; never starts one. */
async function launchLocal(args: LaunchArgs, client: LaunchClient, exe: string | null, ctx: LaunchContext, io: LaunchIO): Promise<number> {
  if (!ctx.local) throw new LaunchError(NO_LOCAL_SERVER);
  const server = findLocalServer(ctx.local);
  const models = await fetchLocalModels({ baseUrl: server.baseUrl, token: server.token, fetchImpl: ctx.fetchImpl });
  if (models.length === 0) throw new LaunchError(NO_LOCAL_SERVER);
  // Never a substitute: --model must be a model the local server lists; otherwise the one it serves.
  const model = args.model ? findModel(models, args.model) : models[0]!;
  const tokenShown = server.token === "local" ? "local" : REDACTED;
  if (client === "opencode" && args.config) {
    io.log(JSON.stringify(openCodeConfig({ apiBase: server.baseUrl, models, start: model }), null, 2));
    io.log(`\nThis configuration reads the local token from ${OPENCODE_KEY_ENV} (${tokenShown}). Nothing was written.`);
    return 0;
  }
  const major = client === "opencode" ? (ctx.openCodeMajor ?? readOpenCodeMajor)(exe!) : null;
  const env = client === "claude"
    ? claudeLocalEnv({ baseUrl: server.baseUrl, token: server.token, model })
    : openCodeEnv({ apiBase: server.baseUrl, apiKey: server.token, models, start: model, major });
  const childArgs = client === "opencode" ? openCodeArgs(args.passthrough, major, model) : args.passthrough;
  if (args.debug) {
    io.log(`[manthan] ${CLIENT_LABEL[client]}: ${exe}${major ? ` (OpenCode ${major})` : ""} ${childArgs.join(" ")}`.trimEnd());
    for (const [k, v] of Object.entries(server.token === "local" ? env : redactEnv(env, server.token))) io.log(`[manthan]   ${k}=${v}`);
  }
  io.log(`[manthan] Starting ${CLIENT_LABEL[client]} with ${model.id} (on this Mac, ${server.baseUrl}) in ${process.cwd()}`);
  return (ctx.run ?? runClient)(exe!, childArgs, env);
}

/** `manthan launch ...` after the key is known. Resolves with the client's exit code (0 for --config). */
export async function launch(args: LaunchArgs, ctx: LaunchContext, io: LaunchIO): Promise<number> {
  let client = args.client;
  if (!client) {
    if (!io.interactive) throw new LaunchError(`Name the client: manthan launch claude, or manthan launch opencode.`);
    const idx = await io.choose("Start which coding tool?", LAUNCH_CLIENTS.map((c, i) => `  ${i + 1}. ${CLIENT_LABEL[c]}`), 0);
    if (idx === null) throw new LaunchError("Cancelled. Nothing was started.", 1);
    client = LAUNCH_CLIENTS[idx]!;
  }
  const exe = args.config ? null : (ctx.resolve ?? ((c) => resolveClient(c)))(client);
  if (!args.config && !exe) throw new LaunchError(installGuidance(client, ctx.platform ?? process.platform), 127);

  if (args.local) return launchLocal(args, client, exe, ctx, io);
  const models = await fetchLaunchModels({ apiBase: ctx.apiBase, apiKey: ctx.apiKey, enterpriseId: ctx.enterpriseId, fetchImpl: ctx.fetchImpl });
  const model = await pickModel(args, models, io);

  if (client === "opencode" && args.config) {
    io.log(JSON.stringify(openCodeConfig({ apiBase: ctx.apiBase, models, start: model, enterpriseId: ctx.enterpriseId }), null, 2));
    io.log(`\nThis configuration reads your key from ${OPENCODE_KEY_ENV}. Nothing was written; paste it into opencode.json yourself if you want it permanently.`);
    return 0;
  }

  const major = client === "opencode" ? (ctx.openCodeMajor ?? readOpenCodeMajor)(exe!) : null;
  const env = client === "claude"
    ? claudeEnv({ apiBase: ctx.apiBase, apiKey: ctx.apiKey, model, enterpriseId: ctx.enterpriseId })
    : openCodeEnv({ apiBase: ctx.apiBase, apiKey: ctx.apiKey, models, start: model, enterpriseId: ctx.enterpriseId, major });
  const childArgs = client === "opencode" ? openCodeArgs(args.passthrough, major, model) : args.passthrough;
  if (args.debug) {
    io.log(`[manthan] ${CLIENT_LABEL[client]}: ${exe}${major ? ` (OpenCode ${major})` : ""} ${childArgs.join(" ")}`.trimEnd());
    for (const [k, v] of Object.entries(redactEnv(env, ctx.apiKey))) io.log(`[manthan]   ${k}=${v}`);
  }
  io.log(`[manthan] Starting ${CLIENT_LABEL[client]} with ${model.id} (${ACCESS_LABEL[model.access]}) in ${process.cwd()}`);
  return (ctx.run ?? runClient)(exe!, childArgs, env);
}
