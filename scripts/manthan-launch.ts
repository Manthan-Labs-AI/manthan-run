/**
 * `manthan launch [claude|opencode]`: start Claude Code or OpenCode in the current folder, pointed at
 * the Manthan workspace this computer is connected to (launcher spec, 10 Dec 2026).
 *
 *   manthan launch                                     menu: Claude Code or OpenCode
 *   manthan launch claude   [--model ID] [--yes] [--debug] [-- <args for claude>]
 *   manthan launch opencode [--model ID] [--yes] [--config] [--debug] [-- <args for opencode>]
 *   manthan launch opencode --remote                   join the running Manthan Remote bridge (see below)
 *   manthan launch claude --remote                     EXPERIMENTAL, needs the bridge's Claude Code option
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
 * - `--remote` (Manthan Remote, scripts/remote/): only when given. OpenCode starts with `--server` at the
 *   bridge's OpenCode server instead of `--standalone`, so the session is visible and approvable on the
 *   bridge page. Claude Code (experimental) starts with `--permission-mode manual` and `--settings` http
 *   hooks to the bridge. Both are per launch (argv and the child's environment); no file of the person's
 *   is written. Flags that would defeat remote approval (bypass modes, auto-approve, another server)
 *   are refused. Without `--remote` nothing changes.
 */
import { spawn, spawnSync } from "node:child_process";
import { statSync } from "node:fs";
import { homedir } from "node:os";
import { delimiter, join } from "node:path";
import { claudeRemoteArgs, HOOK_TOKEN_ENV, OPENCODE_SERVER_PASSWORD_ENV, openCodeRemoteArgs } from "./remote/launch-remote";
import { refusedRemoteClientArg } from "./remote/policy";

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
  config: boolean;
  debug: boolean;
  /** `--remote`: join the running Manthan Remote bridge (scripts/remote/). */
  remote: boolean;
  passthrough: string[];
};

export class LaunchError extends Error {
  constructor(message: string, readonly exitCode = 2) {
    super(message);
    this.name = "LaunchError";
  }
}

export const LAUNCH_USAGE = "Use: manthan launch [claude|opencode] [--model <id>] [--yes] [--config] [--remote] [--debug] [-- <client args>]";

/** Arguments after `manthan launch`. Everything after `--` goes to the client unchanged. */
export function parseLaunchArgs(argv: string[]): LaunchArgs {
  const out: LaunchArgs = { yes: false, config: false, debug: false, remote: false, passthrough: [] };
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
    if (a === "--debug") {
      out.debug = true;
      continue;
    }
    if (a === "--remote") {
      out.remote = true;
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
  if (out.remote && out.config) throw new LaunchError("--remote starts a client; it cannot be combined with --config.");
  if (out.remote && out.client) {
    const bad = refusedRemoteClientArg(out.client, out.passthrough);
    if (bad) {
      throw new LaunchError(out.client === "claude"
        ? `With --remote, Manthan pins Claude Code's permission mode and adds its own settings, so "${bad}" cannot be passed.`
        : `With --remote, OpenCode joins the Manthan Remote server and asks before each edit or command, so "${bad}" cannot be passed.`);
    }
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
 */
export type ModelAccess = "plan" | "payg" | "own" | "byok";

export type LaunchModel = {
  id: string;
  access: ModelAccess;
  available: boolean;
  isDefault: boolean;
  contextTokens: number | null;
  maxOutputTokens: number | null;
  inputModalities: string[] | null;
  /** GET /v1/models `reasoning_efforts`: the levels the model really takes ([]: none). Absent: not reported. */
  reasoningEfforts?: string[] | null;
  /** Hosted only: the console catalogue's customer facts (name, price, dated speed). Absent: not known. */
  facts?: HostedFacts;
  /**
   * A listed variant's model (GET /v1/models `manthan_base_model`: a pinned precision such as `<model>:fp8`, or a pinned
   * revision such as `<model>-1214`): the menu
   * keeps it under its model, labelled as a variant. Absent: the row is a model of its own.
   */
  baseModelId?: string | null;
  /** What the variant pins (`manthan_weight_precision` "FP8", `manthan_revision` "Revision 1214", or a pinned `manthan_location` "India only"), shown in its menu line. */
  variantLabel?: string | null;
};

/**
 * What the console's model catalogue says about one hosted model (GET /v1/enterprise/models/catalog,
 * `hostedCatalogue.offers`), read here without copying any figure: the name, whether it is the
 * recommended coding model, its standard model when it is a faster variant, the published fresh, cached and output
 * price per million tokens, and the viewer's state when it is not usable. Speed is not shown in the CLI (ruling 20 Dec).
 */
export type HostedFacts = {
  /** "" for a pinned variant: its menu line already says what it pins and of which model. */
  name: string;
  recommended: boolean;
  pairedWithId: string | null;
  /** The catalogue says this choice is faster than its pair. A pair can also be, say, the same model with a longer context. */
  faster?: boolean;
  price: string;
  /** "unavailable" or "needs_setup" with its one-line reason; null when usable. */
  blocked: string | null;
};

const CURRENCY_SIGN: Record<string, string> = { INR: "\u20b9", USD: "$" };
/**
 * A per-1M-token rate from micros, exact, the console's rule (shared rateLabel): two decimals when that is exact,
 * otherwise every decimal down to the micro ("$0.056", not "$0.06"), so the label reconciles with the charge.
 * Whole units grouped as the currency writes them (en-IN for rupees). Kept here because the CLI ships without
 * the console's module; a private test compares the two on the same inputs.
 */
export function perMillionLabel(micros: number, sign: string, grouping: "en-IN" | "en-US"): string {
  const whole = Math.floor(micros / 1_000_000);
  if (micros % 10_000 === 0) return `${sign}${whole.toLocaleString(grouping)}.${String((micros % 1_000_000) / 10_000).padStart(2, "0")}`;
  const frac = String(micros % 1_000_000).padStart(6, "0").replace(/0+$/, "");
  return `${sign}${whole.toLocaleString(grouping)}.${frac.length < 2 ? frac.padEnd(2, "0") : frac}`;
}
const perMillion = (micros: unknown, sign: string): string | null =>
  typeof micros === "number" && Number.isSafeInteger(micros) && micros >= 0 ? perMillionLabel(micros, sign, sign === "$" ? "en-US" : "en-IN") : null;

/** The published price of one catalogue record, or "Price not published". Only ever from that record's own rates. */
function priceOf(rates: unknown): string {
  const r = (rates ?? null) as Record<string, unknown> | null;
  const sign = r && typeof r.currency === "string" ? CURRENCY_SIGN[r.currency] : undefined;
  const fresh = r && sign ? perMillion(r.freshMicrosPerMtok, sign) : null;
  const output = r && sign ? perMillion(r.outputMicrosPerMtok, sign) : null;
  const cached = r && sign ? perMillion(r.cachedMicrosPerMtok, sign) : null;
  // No separate cached price: cached input is charged at the fresh price.
  return fresh && output ? `${fresh} fresh, ${cached ?? fresh} cached, ${output} output per 1M tokens` : "Price not published";
}

/**
 * The catalogue's offers (signed-in `hostedCatalogue`, or the public shape) and its pinned variants (signed-in
 * `hostedVariantLayer`, public `variantLayer`) as facts by model id. A variant can cost more than its model, so it only
 * ever gets its own rates. Never throws.
 */
export function hostedFactsFrom(body: unknown): Map<string, HostedFacts> {
  const out = new Map<string, HostedFacts>();
  const b = (body ?? {}) as Record<string, unknown>;
  const cat = (b.hostedCatalogue ?? b) as Record<string, unknown>;
  const offers = Array.isArray(cat.offers) ? cat.offers : [];
  for (const raw of offers) {
    const o = (raw ?? {}) as Record<string, unknown>;
    const id = typeof o.id === "string" ? o.id.trim() : "";
    if (!id) continue;
    const price = priceOf(o.rates);
    const f = (o.funding ?? {}) as Record<string, unknown>;
    const state = f.state === "unavailable" || f.state === "needs_setup" ? f.state : null;
    const reason = typeof f.reason === "string" && f.reason.trim() ? f.reason.trim() : null;
    out.set(id.toLowerCase(), {
      name: typeof o.displayName === "string" && o.displayName.trim() ? o.displayName.trim() : id,
      recommended: o.recommended === true,
      pairedWithId: typeof o.pairedWithId === "string" && o.pairedWithId.trim() ? o.pairedWithId.trim() : null,
      faster: o.speedTier === "fast" || o.speedTier === "priority",
      price,
      blocked: state ? (reason ? `${state === "unavailable" ? "unavailable" : "needs setup"}: ${reason}` : state === "unavailable" ? "unavailable" : "needs setup") : null,
    });
  }
  const layer = (b.hostedVariantLayer ?? b.variantLayer ?? cat.variantLayer ?? {}) as Record<string, unknown>;
  for (const raw of Array.isArray(layer.variants) ? layer.variants : []) {
    const v = (raw ?? {}) as Record<string, unknown>;
    const id = typeof v.id === "string" ? v.id.trim().toLowerCase() : "";
    if (!id || out.has(id)) continue;
    out.set(id, { name: "", recommended: false, pairedWithId: null, price: priceOf(v.rates), blocked: null });
  }
  return out;
}

/** Hosted models (plan or pay-as-you-go) get their catalogue facts by id; `<id>@hosted` uses its plain id's facts. */
export function withHostedFacts(models: LaunchModel[], facts: Map<string, HostedFacts>): LaunchModel[] {
  if (!facts.size) return models;
  return models.map((m) => {
    if (m.access !== "plan" && m.access !== "payg") return m;
    const f = facts.get(m.id.replace(/@hosted$/i, "").toLowerCase());
    // Under a priced model, a variant with no price line would read as the same price: say that it can differ.
    if (!f) {
      return m.baseModelId
        ? { ...m, facts: { name: "", recommended: false, pairedWithId: null, price: `Price not available here; it can differ from ${m.baseModelId}`, blocked: null } }
        : m;
    }
    // Discovery wins: a model /v1/models offers as usable never carries the catalogue's "unavailable" or
    // "needs setup" text (uncertain enrichment is omitted, not shown as a contradiction).
    return { ...m, facts: m.available && f.blocked ? { ...f, blocked: null } : f };
  });
}

export const ACCESS_LABEL: Record<ModelAccess, string> = {
  plan: "included in your plan",
  payg: "pay-as-you-go (charged per use)",
  own: "your organization's machines",
  byok: "your organization's provider key",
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
    const access: ModelAccess = r.owned_by === "manthan-hybrid"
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
      contextTokens: positiveInt(r.context_length),
      maxOutputTokens: positiveInt(r.max_tokens),
      inputModalities: modalities,
      ...(Array.isArray(r.reasoning_efforts) && r.reasoning_efforts.every((x) => typeof x === "string") ? { reasoningEfforts: r.reasoning_efforts as string[] } : {}),
      ...(typeof r.manthan_base_model === "string" && r.manthan_base_model.trim() && r.manthan_base_model.trim().toLowerCase() !== id.toLowerCase()
        ? { baseModelId: r.manthan_base_model.trim(), variantLabel: typeof r.manthan_weight_precision === "string" ? r.manthan_weight_precision.toUpperCase() : typeof r.manthan_revision === "string" ? r.manthan_revision : typeof r.manthan_location === "string" && r.manthan_location_pinned === true ? `${r.manthan_location} only` : null }
        : {}),
    });
  }
  // The API also lists every hosted model as `<id>@hosted` when the organization has machines of its own, so a
  // configuration can pin hosted while its machine serves the same id. In this menu that is a duplicate unless one of
  // the organization's own machines (or its provider key) really serves `<id>`: keep `<id>@hosted` only then.
  const base = (x: string) => x.replace(/@(byoc|managed|hosted)$/i, "").toLowerCase();
  const servedOtherwise = new Set(out.filter((m) => m.access === "own" || m.access === "byok").map((m) => base(m.id)));
  return out.filter((m) => !/@hosted$/i.test(m.id) || servedOtherwise.has(base(m.id)));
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
  return ready.find((m) => m.access === "own") ?? ready.find((m) => m.access === "byok") ?? null;
}

/** The order the menu shows: the default first, then plan, own, provider key, pay-as-you-go. */
export function menuOrder(models: LaunchModel[]): LaunchModel[] {
  const rank: Record<ModelAccess, number> = { plan: 0, own: 1, byok: 2, payg: 3 };
  const def = defaultModel(models);
  const sorted = [...models].sort((a, b) => {
    if (a === def) return -1;
    if (b === def) return 1;
    if (a.available !== b.available) return a.available ? -1 : 1;
    return rank[a.access] - rank[b.access];
  });
  // A paired choice sits right after its standard model (the pairing the console shows).
  const out: LaunchModel[] = [];
  // A listed variant (baseModelId) sits under its model the same way.
  const paired = (m: LaunchModel) => (m.baseModelId ?? m.facts?.pairedWithId)?.toLowerCase() ?? null;
  const placed = new Set<LaunchModel>();
  const place = (m: LaunchModel): void => {
    if (placed.has(m)) return;
    placed.add(m);
    out.push(m);
    // Nested to any depth (a revision pin of a faster variant sits under that variant).
    for (const v of sorted) if (paired(v) === m.id.toLowerCase()) place(v);
  };
  for (const m of sorted) {
    const p = paired(m);
    if (p && sorted.some((x) => x.id.toLowerCase() === p)) continue;
    place(m);
  }
  // Never drop a row: anything left (a pairing cycle) keeps its sorted place at the end.
  for (const m of sorted) place(m);
  return out;
}

/** The whole menu as printed (testable against a fixture): order, default marker and every line. */
export function menuLines(models: LaunchModel[]): string[] {
  const ordered = menuOrder(models);
  const def = defaultModel(models);
  return ordered.map((m, i) => modelLine(m, i, m === def));
}

/** The menu line for one model. */
export function modelLine(m: LaunchModel, index: number, isDefault: boolean): string {
  const ctx = m.contextTokens ? `, ${Math.round(m.contextTokens / 1024)}K context` : "";
  const state = m.available ? "" : " (starting)";
  const variant = m.baseModelId ? `  ${m.variantLabel ? `${m.variantLabel} ` : ""}variant of ${m.baseModelId}` : "";
  const line = `  ${String(index + 1).padStart(2)}. ${m.id}${state}  [${ACCESS_LABEL[m.access]}${ctx}]${variant}${isDefault ? "  (default)" : ""}`;
  const f = m.facts;
  if (!f) return line;
  const name = `${f.name}${f.recommended ? ", recommended" : ""}${f.pairedWithId ? `, ${f.faster ? "faster " : ""}variant of ${f.pairedWithId}` : ""}`;
  return `${line}\n        ${name ? `${name}. ` : ""}${f.blocked ? `${f.blocked}. ` : ""}${f.price}.`;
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
  /** The best-effort catalogue read's timeout (default CATALOGUE_TIMEOUT_MS). */
  catalogueTimeoutMs?: number;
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
  const models = classifyModels(await res.json().catch(() => null));
  if (!models.some((m) => m.access === "plan" || m.access === "payg")) return models;
  return withHostedFacts(models, await fetchHostedFacts({ apiBase: opts.apiBase, headers, fetchImpl: opts.fetchImpl, timeoutMs: opts.catalogueTimeoutMs ?? CATALOGUE_TIMEOUT_MS }));
}

/** How long launch waits for the best-effort catalogue read before showing the plain menu. */
export const CATALOGUE_TIMEOUT_MS = 8_000;

/**
 * The console catalogue for this key (GET /v1/enterprise/models/catalog): customer facts for hosted
 * models. Best effort: an older API, a missing permission or a slow answer leaves the menu as before.
 */
async function fetchHostedFacts(opts: { apiBase: string; headers: Record<string, string>; fetchImpl?: typeof fetch; timeoutMs: number }): Promise<Map<string, HostedFacts>> {
  try {
    const res = await (opts.fetchImpl ?? fetch)(`${opts.apiBase}/v1/enterprise/models/catalog`, {
      headers: opts.headers,
      redirect: "error",
      signal: AbortSignal.timeout(opts.timeoutMs),
    });
    if (!res.ok) return new Map();
    return hostedFactsFrom(await res.json().catch(() => null));
  } catch {
    return new Map();
  }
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
    CLAUDE_CODE_USE_MANTLE: "",
    CLAUDE_CODE_USE_ANTHROPIC_AWS: "",
    CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD: "",
    // Claude Code's own usage logs to Anthropic stay off for this run. It also skips its auto-update, release notes and /feedback;
    // model discovery is not affected (code.claude.com/docs/en/env-vars).
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
    CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "1",
    CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
    // With ANTHROPIC_DEFAULT_OPUS_MODEL set, Claude Code rewrites a saved "model": "opus" to "opus[1m]" in the person's own
    // settings file, which outlives this launch (2.1.355, 23 Dec 2026). This stops it; the context size comes from
    // CLAUDE_CODE_MAX_CONTEXT_TOKENS below and is the same either way.
    CLAUDE_CODE_DISABLE_1M_CONTEXT: "1",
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
  // Every model is selectable in OpenCode's /models. A hosted one says in its name how it is paid, in the web setup
  // scripts' words; the organization's own machines and provider key are neither, so they keep the plain id.
  const paid = m.access === "plan" ? " (in your plan)" : m.access === "payg" ? " (pay-as-you-go)" : "";
  const entry: Record<string, unknown> = { name: `${m.id}${paid}` };
  if (m.contextTokens) {
    const out = Math.min(m.contextTokens, m.maxOutputTokens ?? Math.min(32_768, Math.floor(m.contextTokens / 4)));
    entry.limit = { context: m.contextTokens, output: out };
  }
  if (m.inputModalities) entry.modalities = { input: m.inputModalities, output: ["text"] };
  // Without a list OpenCode offers low, medium and high for every model, whatever it takes (22 Dec 2026).
  if (m.reasoningEfforts) entry.variants = Object.fromEntries(m.reasoningEfforts.map((e) => [e, { reasoningEffort: e }]));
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
    const { modalities, variants, ...rest } = raw;
    models[id] = {
      ...rest,
      ...(modalities ? { capabilities: modalities } : {}),
      ...(variants ? { variants: Object.entries(variants as Record<string, unknown>).map(([level, settings]) => ({ id: level, settings })) } : {}),
    };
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

/** The variables shown by `--debug`, with the key (and any other secret given) replaced. */
export function redactEnv(env: Record<string, string>, apiKey: string, ...secrets: string[]): Record<string, string> {
  const hide = [apiKey, ...secrets].filter((s) => s.length > 0);
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(env)) out[k] = hide.reduce((acc, s) => (acc.includes(s) ? acc.split(s).join(REDACTED) : acc), v);
  return out;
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
  return resolveClientCandidates(client, deps)[0] ?? null;
}

/**
 * Every distinct install of the client: PATH order first, then the known locations. resolveClient returns the first.
 * (15 Dec 2026: a Mac had OpenCode 1.19.6 in ~/.opencode/bin ahead of Homebrew's 2.4.3 on PATH; 2.4.3 had already
 * migrated the shared database, so the PATH-first 1.x failed with "Database is not empty and has no session table".)
 */
export function resolveClientCandidates(client: LaunchClient, deps: ResolveDeps = {}): string[] {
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
  const out: string[] = [];
  for (const d of dirs) for (const n of names) { const p = join2(d, n); if (isFile(p) && !out.includes(p)) out.push(p); }
  for (const p of knownLocations(client, platform, home)) if (isFile(p) && !out.includes(p)) out.push(p);
  return out;
}

/** "opencode v2.4.3" / "1.19.6" -> [2, 4, 3]; null when unreadable. */
export function parseClientVersion(versionOutput: string): [number, number, number] | null {
  const m = versionOutput.trim().split(/\s+/).pop()?.replace(/^v/, "").match(/^(\d+)\.(\d+)\.(\d+)/);
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

const cmpVersion = (a: [number, number, number], b: [number, number, number]) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2];

/**
 * Picks among several OpenCode installs: the newest readable version (OpenCode 2 migrates the shared database, which
 * OpenCode 1 then cannot open). One install, or no readable version: the first on PATH, as before. The note tells
 * the person which one runs and why.
 */
export function pickOpenCodeInstall(
  candidates: string[],
  readVersion: (exe: string) => string | null,
): { exe: string; note: string | null } | null {
  if (!candidates.length) return null;
  if (candidates.length === 1) return { exe: candidates[0]!, note: null };
  const versions = candidates.map((exe) => ({ exe, raw: readVersion(exe), v: null as [number, number, number] | null }));
  for (const c of versions) c.v = c.raw ? parseClientVersion(c.raw) : null;
  const known = versions.filter((c) => c.v);
  if (!known.length) return { exe: candidates[0]!, note: null };
  const newest = known.reduce((a, b) => (cmpVersion(b.v!, a.v!) > 0 ? b : a));
  const first = versions[0]!;
  const fmt = (v: [number, number, number] | null) => (v ? v.join(".") : "unknown version");
  const others = versions.filter((c) => c.exe !== newest.exe).map((c) => `${fmt(c.v)} at ${c.exe}`).join("; ");
  const note =
    `Several OpenCode installs found. Using the newest, OpenCode ${fmt(newest.v)} at ${newest.exe}` +
    (first.exe !== newest.exe ? ` (an older one comes first on your PATH: ${fmt(first.v)} at ${first.exe})` : "") +
    `. Others: ${others}. To avoid surprises when you run opencode yourself, remove the older install or run \`opencode upgrade\` with it.`;
  return { exe: newest.exe, note };
}

export function readClientVersion(exe: string): string | null {
  try {
    const plan = spawnPlan(exe, ["--version"]);
    const r = spawnSync(plan.command, plan.args, { encoding: "utf8", timeout: 5_000, windowsVerbatimArguments: plan.windowsVerbatimArguments });
    return r.status === 0 ? String(r.stdout || "") : null;
  } catch {
    return null;
  }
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
  apiBase: string;
  apiKey: string;
  enterpriseId?: string;
  fetchImpl?: typeof fetch;
  resolve?: (client: LaunchClient) => string | null;
  run?: (exe: string, args: string[], env: Record<string, string>) => Promise<number>;
  platform?: NodeJS.Platform;
  /** The installed OpenCode's major version (default: `opencode --version`). */
  openCodeMajor?: (exe: string) => 1 | 2 | null;
  /**
   * `--remote` only: how to join the running Manthan Remote bridge (scripts/manthan-remote.ts
   * remoteLaunchInfo). Throws a LaunchError when the bridge is not running.
   */
  remote?: (client: LaunchClient) => RemoteLaunchInfo;
  /** The folder the client starts in (default: the current directory). */
  cwd?: string;
};

/** What a remote-enabled launch needs from the running bridge (read from its 0600 files). */
export type RemoteLaunchInfo = {
  /** The bridge's shared OpenCode server. */
  opencode?: { url: string; password: string };
  /** Claude Code hooks (experimental): the bridge's hook URL for this launch and its derived token. */
  claude?: { hookUrl: string; hookToken: string; waitSec: number };
  /** The model the bridge's OpenCode server is configured with. */
  model: string;
  /**
   * The same project trust gate as a phone-started session (scripts/remote/state.ts projectTrust): a folder with its
   * own agent settings, hooks, MCP servers or plugins is refused unless the owner trusted it on this Mac with
   * `manthan remote projects trust` and its content hash still matches. `notice`: printed when trusted.
   */
  folderTrust: (folder: string) => { ok: true; notice?: string } | { ok: false; error: string };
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

/** `manthan launch ...` after the key is known. Resolves with the client's exit code (0 for --config). */
export async function launch(args: LaunchArgs, ctx: LaunchContext, io: LaunchIO): Promise<number> {
  let client = args.client;
  if (!client) {
    if (!io.interactive) throw new LaunchError(`Name the client: manthan launch claude, or manthan launch opencode.`);
    const idx = await io.choose("Start which coding tool?", LAUNCH_CLIENTS.map((c, i) => `  ${i + 1}. ${CLIENT_LABEL[c]}`), 0);
    if (idx === null) throw new LaunchError("Cancelled. Nothing was started.", 1);
    client = LAUNCH_CLIENTS[idx]!;
  }
  let exe = args.config ? null : (ctx.resolve ?? ((c) => resolveClient(c)))(client);
  if (!args.config && client === "opencode" && !ctx.resolve) {
    const picked = pickOpenCodeInstall(resolveClientCandidates("opencode"), readClientVersion);
    if (picked) {
      exe = picked.exe;
      if (picked.note) io.log(`[manthan] ${picked.note}`);
    }
  }
  if (!args.config && !exe) throw new LaunchError(installGuidance(client, ctx.platform ?? process.platform), 127);
  if (args.remote) return launchRemote(client, exe!, args, ctx, io);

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

/**
 * `manthan launch <client> --remote`: the same client, joined to the running Manthan Remote bridge.
 * Everything is per launch: argv and the child's environment. See the header for the rules.
 */
async function launchRemote(client: LaunchClient, exe: string, args: LaunchArgs, ctx: LaunchContext, io: LaunchIO): Promise<number> {
  const bad = refusedRemoteClientArg(client, args.passthrough);
  if (bad) throw new LaunchError(`"${bad}" cannot be passed with --remote.`);
  if (!ctx.remote) throw new LaunchError("Manthan Remote is not available in this build.");
  const info = ctx.remote(client);
  // Trust gate (17 Dec 2026): a session joined to Manthan Remote is approvable from the phone, so a
  // folder whose own settings can pre-approve tools or run code is refused here exactly as for a phone-started one.
  const cwd = ctx.cwd ?? process.cwd();
  const trust = info.folderTrust(cwd);
  if (!trust.ok) throw new LaunchError(trust.error);
  if (trust.notice) io.log(trust.notice);
  if (client === "opencode") {
    if (!info.opencode) throw new LaunchError("Manthan Remote has no OpenCode server running (it starts one only for a supported OpenCode 2 with the default driver). Run `manthan remote status`.");
    const major = (ctx.openCodeMajor ?? readOpenCodeMajor)(exe);
    if (major !== 2) throw new LaunchError("`manthan launch opencode --remote` needs OpenCode 2.");
    const env = { [OPENCODE_SERVER_PASSWORD_ENV]: info.opencode.password };
    const childArgs = openCodeRemoteArgs(info.opencode.url, args.passthrough);
    if (args.debug) {
      io.log(`[manthan] OpenCode: ${exe} ${childArgs.join(" ")}`);
      for (const [k, v] of Object.entries(redactEnv(env, ctx.apiKey, info.opencode.password))) io.log(`[manthan]   ${k}=${v}`);
    }
    if (args.model) io.log(`[manthan] --model is ignored with --remote: the Manthan Remote server uses ${info.model}.`);
    io.log(`[manthan] Starting OpenCode on the Manthan Remote server (${info.model}) in ${cwd}. This session is visible and approvable on the Manthan Remote page.`);
    return (ctx.run ?? runClient)(exe, childArgs, env);
  }
  if (!info.claude) throw new LaunchError("Claude Code with --remote is experimental: start the bridge with `MANTHAN_REMOTE_CLAUDE=1 manthan remote` first.");
  const models = await fetchLaunchModels({ apiBase: ctx.apiBase, apiKey: ctx.apiKey, enterpriseId: ctx.enterpriseId, fetchImpl: ctx.fetchImpl });
  const model = await pickModel(args, models, io);
  const env = { ...claudeEnv({ apiBase: ctx.apiBase, apiKey: ctx.apiKey, model, enterpriseId: ctx.enterpriseId }), [HOOK_TOKEN_ENV]: info.claude.hookToken };
  const childArgs = claudeRemoteArgs(info.claude.hookUrl, info.claude.waitSec, args.passthrough);
  if (args.debug) {
    io.log(`[manthan] Claude Code: ${exe} ${childArgs.join(" ")}`);
    for (const [k, v] of Object.entries(redactEnv(env, ctx.apiKey, info.claude.hookToken))) io.log(`[manthan]   ${k}=${v}`);
  }
  io.log(`[manthan] Starting Claude Code with ${model.id} (${ACCESS_LABEL[model.access]}) in ${cwd}, joined to Manthan Remote (experimental): permission mode manual, approvals also on the Manthan Remote page.`);
  return (ctx.run ?? runClient)(exe, childArgs, env);
}
