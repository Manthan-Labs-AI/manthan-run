/**
 * Mac CLI surface: big MANTHAN wordmark (boot) + compact live serve.
 * Active when MANTHAN_QUIET=1 (standalone `manthan run`).
 */

export type UxStageId =
  | "runtime"
  | "weights"
  | "engine"
  | "connect"
  | "ready";

export type UxServePhase = "idle" | "prefill" | "generate" | "tools" | "video";

type StageState = "pending" | "active" | "done" | "error";

type Stage = {
  id: UxStageId;
  label: string;
  state: StageState;
  detail: string;
};

type LiveJob = {
  jobId: string;
  shortId: string;
  phase: UxServePhase;
  startedAt: number;
  firstTokenAt: number | null;
  ttftMs: number | null;
  promptTokens: number | null;
  cachedTokens: number | null;
  prefillPct: number | null;
  outputTokens: number;
  outputChars: number;
  toolRounds: number;
  slotLabel: string | null;
  videoStep: number | null;
  videoSteps: number | null;
};

const STAGE_ORDER: UxStageId[] = [
  "runtime",
  "weights",
  "engine",
  "connect",
  "ready",
];

const STAGE_LABEL: Record<UxStageId, string> = {
  runtime: "Runtime",
  weights: "Model",
  engine: "Inference",
  connect: "Connect",
  ready: "Ready",
};

const ANSI = {
  reset: "\x1b[0m",
  bold: "\x1b[1m",
  dim: "\x1b[2m",
  copper: "\x1b[38;2;196;112;48m",
  stone: "\x1b[38;2;120;114;108m",
  ok: "\x1b[38;2;52;120;72m",
  err: "\x1b[38;2;180;50;40m",
  clearLine: "\x1b[2K",
  eraseDown: "\x1b[J",
  hideCursor: "\x1b[?25l",
  showCursor: "\x1b[?25h",
};

function quietOn(): boolean {
  return /^(1|true|yes|on)$/i.test((process.env.MANTHAN_QUIET || "").trim());
}

function colorEnabled(): boolean {
  if (process.env.NO_COLOR != null && process.env.NO_COLOR !== "") return false;
  if (/^(1|true|yes|on)$/i.test(process.env.FORCE_COLOR || "")) return true;
  return !!process.stdout.isTTY;
}

function c(code: string, s: string): string {
  return colorEnabled() ? `${code}${s}${ANSI.reset}` : s;
}

/** Big wordmark - boot only (~72 cols). */
export function manthanWordmark(): string {
  const lines = [
    "███╗   ███╗ █████╗ ███╗   ██╗████████╗██╗  ██╗ █████╗ ███╗   ██╗",
    "████╗ ████║██╔══██╗████╗  ██║╚══██╔══╝██║  ██║██╔══██╗████╗  ██║",
    "██╔████╔██║███████║██╔██╗ ██║   ██║   ███████║███████║██╔██╗ ██║",
    "██║╚██╔╝██║██╔══██║██║╚██╗██║   ██║   ██╔══██║██╔══██║██║╚██╗██║",
    "██║ ╚═╝ ██║██║  ██║██║ ╚████║   ██║   ██║  ██║██║  ██║██║ ╚████║",
    "╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝",
  ];
  return lines.map((l) => c(ANSI.bold + ANSI.copper, l)).join("\n");
}

function fmtGb(bytes: number): string {
  return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
}

function fmtMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function fmtInt(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

function kv(label: string, value: string, opts?: { emphasize?: boolean }): string {
  const lab = c(ANSI.stone, label.padEnd(10));
  const val = opts?.emphasize ? c(ANSI.bold, value) : c(ANSI.dim, value);
  return `  ${lab}${val}`;
}

function hairline(): string {
  return c(ANSI.stone, `  ${"─".repeat(RULE_WIDTH)}`);
}

function spinGlyph(): string {
  return process.stdout.isTTY
    ? c(ANSI.copper, SPIN[spinnerFrame % SPIN.length]!)
    : c(ANSI.copper, "◐");
}

function glyph(state: StageState): string {
  switch (state) {
    case "done":
      return c(ANSI.ok, "●");
    case "active":
      return c(ANSI.copper, "◐");
    case "error":
      return c(ANSI.err, "✗");
    default:
      return c(ANSI.stone, "○");
  }
}

function progressBar(ratio: number, width = 28): string {
  const r = Math.max(0, Math.min(1, ratio));
  const filled = Math.round(r * width);
  const body =
    "█".repeat(filled) + "░".repeat(Math.max(0, width - filled));
  return c(ANSI.copper, body);
}

/** Fixed serve height so idle ↔ busy redraws never leave ghost lines. */
const SERVE_PANEL_ROWS = 14;
const RULE_WIDTH = 44;

let active = false;
let mode: "boot" | "serve" = "boot";
let model = "";
let apiHost = "";
let stages: Stage[] = [];
/** Mutable status panel (boot stages or serve body). */
let panelLines = 0;
/** Boot wordmark + tagline pinned above the status panel (cleared on serve). */
let bootChromeLines = 0;
let spinnerFrame = 0;
let ticker: ReturnType<typeof setInterval> | null = null;
let busy = 0;
let maxSlots = 1;
let live: LiveJob | null = null;
let lastSummary = "";
let link: "connecting" | "authenticating" | "live" | "reconnecting" =
  "connecting";
let everAuthenticated = false;
let linkDetail = "";
let reconnectAttempt = 0;
let reconnectSince = 0;
let painting = false;
let paintQueued = false;

const SPIN = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

export function isEnterpriseUxActive(): boolean {
  return active && quietOn();
}

/** True after first successful auth (serve / reconnect UX). */
export function uxEverAuthenticated(): boolean {
  return everAuthenticated;
}

function ensureStages(): void {
  stages = STAGE_ORDER.map((id) => ({
    id,
    label: STAGE_LABEL[id],
    state: "pending" as StageState,
    detail: "",
  }));
}

function writeRaw(s: string): void {
  process.stdout.write(s);
}

function phaseLabel(phase: UxServePhase): string {
  switch (phase) {
    case "prefill":
      return "Prefill";
    case "generate":
      return "Generate";
    case "tools":
      return "Tools";
    case "video":
      return "Generating";
    default:
      return "Idle";
  }
}

function decodeTokPerSec(job: LiveJob): number | null {
  if (job.firstTokenAt == null || job.outputTokens < 1) return null;
  const sec = (Date.now() - job.firstTokenAt) / 1000;
  if (sec < 0.05) return null;
  return job.outputTokens / sec;
}

function cacheHitPct(job: LiveJob): number | null {
  if (job.promptTokens == null || job.promptTokens <= 0) return null;
  if (job.cachedTokens == null) return null;
  return Math.min(
    100,
    Math.round((job.cachedTokens / job.promptTokens) * 100),
  );
}

/**
 * Mutable boot status only. The big wordmark is printed once at start;
 * redrawing it every spinner tick scrolled / stacked on narrow TTYs
 * (wrapped lines break panelLines cursor math).
 */
function renderBootPanel(): string {
  const meta = [
    c(ANSI.dim, "  "),
    c(ANSI.bold, model || "model"),
    c(ANSI.stone, "  ·  "),
    c(ANSI.stone, apiHost || "api"),
  ].join("");

  const stageLines = stages.map((st) => {
    const g =
      st.state === "active" && process.stdout.isTTY
        ? c(ANSI.copper, SPIN[spinnerFrame % SPIN.length]!)
        : glyph(st.state);
    const label =
      st.state === "active"
        ? c(ANSI.bold, st.label.padEnd(10))
        : c(ANSI.stone, st.label.padEnd(10));
    const detail = st.detail ? c(ANSI.dim, `  ${st.detail}`) : "";
    return `  ${g}  ${label}${detail}`;
  });

  return ["", meta, "", ...stageLines].join("\n");
}

function padPanel(lines: string[], rows: number): string[] {
  const out = lines.slice();
  while (out.length < rows) out.push("");
  return out.slice(0, rows);
}

function renderServePanel(): string {
  // Big ASCII wordmark stays pinned from boot (bootChromeLines > 0).
  // Only fall back to compact brand if chrome was never pinned.
  const lines: string[] = [];
  if (bootChromeLines <= 0) {
    lines.push(
      "",
      c(ANSI.bold + ANSI.copper, "  MANTHAN"),
      c(ANSI.stone, "  private inference  ·  your machine"),
      "",
    );
  } else {
    lines.push("");
  }
  lines.push(
    kv("Model", model || "—", { emphasize: true }),
    kv("API", apiHost || "—"),
    kv("Capacity", `${busy} / ${Math.max(1, maxSlots)} busy`),
    hairline(),
  );

  const spin = spinGlyph();

  if (link === "reconnecting") {
    const waited =
      reconnectSince > 0 ? fmtMs(Date.now() - reconnectSince) : "";
    lines.push(
      `  ${spin} ${c(ANSI.copper + ANSI.bold, "RECONNECTING")}`,
    );
    lines.push(
      kv(
        "Attempt",
        `${Math.max(1, reconnectAttempt)}${waited ? `  ·  ${waited}` : ""}`,
      ),
    );
    if (linkDetail) lines.push(kv("Detail", linkDetail));
  } else if (link === "connecting") {
    lines.push(`  ${spin} ${c(ANSI.copper + ANSI.bold, "CONNECTING")}`);
    lines.push(kv("Detail", "reaching API"));
  } else if (link === "authenticating") {
    lines.push(`  ${spin} ${c(ANSI.copper + ANSI.bold, "AUTHENTICATING")}`);
    lines.push(kv("Detail", "verifying key"));
  } else if (live && live.phase !== "idle") {
    const elapsed = fmtMs(Date.now() - live.startedAt);
    const phase = phaseLabel(live.phase);
    lines.push(
      `  ${spin} ${c(ANSI.bold, phase.toUpperCase())}${c(ANSI.stone, `  ·  ${elapsed}`)}`,
    );
    lines.push(
      kv(
        "Job",
        `#${live.shortId}` +
          (live.slotLabel ? `  ·  slot ${live.slotLabel}` : "") +
          (live.toolRounds > 0 ? `  ·  ${live.toolRounds} tool round${live.toolRounds === 1 ? "" : "s"}` : ""),
      ),
    );

    if (live.phase === "prefill" && live.prefillPct != null) {
      lines.push(
        `  ${c(ANSI.stone, " ".padEnd(10))}${progressBar(live.prefillPct / 100, 22)}  ${live.prefillPct}%`,
      );
    }

    const cache = cacheHitPct(live);
    const prompt =
      live.promptTokens != null
        ? `${fmtInt(live.promptTokens)} tok` +
          (cache != null ? `  ·  ${cache}% cached` : "")
        : live.prefillPct != null
          ? `${live.prefillPct}%`
          : "—";
    lines.push(kv("Prompt", prompt));

    const dps = decodeTokPerSec(live);
    const out =
      `${fmtInt(live.outputTokens)} tok` +
      (dps != null ? `  ·  ${dps.toFixed(0)} tok/s` : "");
    lines.push(kv("Output", out));

    if (live.ttftMs != null) {
      lines.push(kv("TTFT", fmtMs(live.ttftMs)));
    }
  } else {
    lines.push(
      `  ${c(ANSI.ok, "●")} ${c(ANSI.bold, "LIVE")}${c(ANSI.stone, "  ·  idle  ·  waiting for requests")}`,
    );
    if (lastSummary) {
      lines.push(kv("Last", lastSummary));
    }
  }

  return padPanel(lines, SERVE_PANEL_ROWS).join("\n");
}

function panelContentLines(): string[] {
  const raw = (mode === "serve" ? renderServePanel() : renderBootPanel()).split(
    "\n",
  );
  while (raw.length > 0 && raw[raw.length - 1] === "") raw.pop();
  return raw;
}

function cursorUp(n: number): void {
  if (n > 0) writeRaw(`\x1b[${n}A`);
}

/** Wipe boot chrome + status panel (used when switching to serve). */
function clearBootSurface(): void {
  if (!process.stdout.isTTY) {
    bootChromeLines = 0;
    panelLines = 0;
    return;
  }
  const total = bootChromeLines + panelLines;
  if (total > 0) {
    cursorUp(total);
    writeRaw(ANSI.eraseDown);
  }
  bootChromeLines = 0;
  panelLines = 0;
}

function paint(): void {
  if (!active) return;
  if (painting) {
    paintQueued = true;
    return;
  }
  painting = true;
  try {
    do {
      paintQueued = false;
      const content = panelContentLines();
      if (process.stdout.isTTY) {
        if (panelLines > 0) cursorUp(panelLines);
        // Wipe leftover lines when the panel shrinks (idle ↔ busy).
        writeRaw(ANSI.eraseDown);
        for (const line of content) {
          writeRaw(`${ANSI.clearLine}${line}\n`);
        }
        panelLines = content.length;
      } else {
        writeRaw(content.join("\n") + "\n");
        panelLines = 0;
      }
    } while (paintQueued);
  } finally {
    painting = false;
  }
}

function startTicker(): void {
  if (ticker || !process.stdout.isTTY) return;
  writeRaw(ANSI.hideCursor);
  const ms = mode === "serve" ? 250 : 100;
  ticker = setInterval(() => {
    spinnerFrame++;
    paint();
  }, ms);
}

function stopTicker(): void {
  if (ticker) {
    clearInterval(ticker);
    ticker = null;
  }
  if (process.stdout.isTTY) writeRaw(ANSI.showCursor);
}

function restartTickerForMode(): void {
  if (!active || !process.stdout.isTTY) return;
  if (ticker) {
    clearInterval(ticker);
    ticker = null;
  }
  startTicker();
}

export function startEnterpriseUx(opts: {
  model: string;
  apiHost: string;
}): void {
  if (!quietOn()) return;
  stopTicker();
  active = true;
  mode = "boot";
  model = opts.model;
  apiHost = opts.apiHost;
  busy = 0;
  maxSlots = 1;
  live = null;
  lastSummary = "";
  link = "connecting";
  everAuthenticated = false;
  linkDetail = "";
  reconnectAttempt = 0;
  reconnectSince = 0;
  panelLines = 0;
  bootChromeLines = 0;
  ensureStages();
  // Pin brand once; spinner only repaints the stage list below.
  const chrome = [
    "",
    ...manthanWordmark().split("\n"),
    c(ANSI.stone, "  private inference  ·  your machine"),
    "",
  ];
  bootChromeLines = chrome.length;
  writeRaw(chrome.join("\n") + "\n");
  startTicker();
  setUxStage("runtime", "active", "preparing runtime");
}

export function setUxStage(
  id: UxStageId,
  state: StageState,
  detail?: string,
): void {
  if (!isEnterpriseUxActive()) return;
  if (mode === "serve") return;
  const st = stages.find((s) => s.id === id);
  if (!st) return;
  st.state = state;
  if (detail != null) st.detail = detail;

  if (state === "active") {
    const idx = STAGE_ORDER.indexOf(id);
    for (let i = 0; i < idx; i++) {
      const prev = stages.find((s) => s.id === STAGE_ORDER[i]);
      if (prev && prev.state !== "done" && prev.state !== "error") {
        prev.state = "done";
        if (!prev.detail || /[█░]|\d+%/.test(prev.detail)) {
          prev.detail = "done";
        }
      }
    }
  }

  if (state === "done" && id === "ready") {
    uxSetLink("live");
    enterUxServeMode({ maxSlots });
    return;
  }

  paint();
}

/**
 * "of 18.6 GB  42 MB/s  ETA 6m 10s" from bytes seen since the download began.
 * Speed needs 2 s of samples; ETA needs a known total. Pure, exported for tests.
 */
export function downloadRateText(opts: {
  bytes: number;
  totalBytes?: number | null;
  startBytes: number;
  elapsedMs: number;
}): string {
  const parts: string[] = [];
  if (opts.totalBytes && opts.totalBytes > 0) parts.push(`of ${fmtGb(opts.totalBytes)}`);
  const got = opts.bytes - opts.startBytes;
  if (opts.elapsedMs >= 2000 && got > 0) {
    const bps = got / (opts.elapsedMs / 1000);
    parts.push(`${(bps / 1e6).toFixed(bps >= 1e8 ? 0 : 1)} MB/s`);
    if (opts.totalBytes && opts.totalBytes > opts.bytes) {
      const sec = Math.round((opts.totalBytes - opts.bytes) / bps);
      const h = Math.floor(sec / 3600);
      const m = Math.floor((sec % 3600) / 60);
      const s = sec % 60;
      parts.push(`ETA ${h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`}`);
    }
  }
  return parts.join("  ");
}

let downloadRate: { at: number; startBytes: number } | null = null;

export function setUxDownloadProgress(opts: {
  bytes: number;
  totalBytes?: number | null;
  resuming?: boolean;
}): void {
  if (!isEnterpriseUxActive()) return;
  const { bytes, totalBytes, resuming } = opts;
  const now = Date.now();
  if (!downloadRate || bytes < downloadRate.startBytes) downloadRate = { at: now, startBytes: bytes };
  const rate = downloadRateText({
    bytes,
    totalBytes,
    startBytes: downloadRate.startBytes,
    elapsedMs: now - downloadRate.at,
  });
  let detail: string;
  if (totalBytes && totalBytes > 0) {
    const pct = Math.min(100, Math.round((bytes / totalBytes) * 100));
    detail = `${progressBar(bytes / totalBytes)}  ${pct}%  ${fmtGb(bytes)}`;
  } else {
    detail = `${resuming ? "resuming  " : "fetching  "}${fmtGb(bytes)}`;
  }
  if (rate) detail += `  ${rate}`;
  if (totalBytes && bytes >= totalBytes) downloadRate = null;
  setUxStage("weights", "active", detail);
}

export function enterUxServeMode(opts?: { maxSlots?: number }): void {
  if (!isEnterpriseUxActive()) return;
  const wasBoot = mode === "boot";
  mode = "serve";
  if (opts?.maxSlots != null && opts.maxSlots > 0) {
    maxSlots = Math.floor(opts.maxSlots);
  }
  if (wasBoot) {
    // Clear boot stage list only; keep the big ASCII wordmark + tagline.
    if (process.stdout.isTTY && panelLines > 0) {
      cursorUp(panelLines);
      writeRaw(ANSI.eraseDown);
      panelLines = 0;
    }
    restartTickerForMode();
  } else {
    startTicker();
  }
  paint();
}

/**
 * API websocket link state. After a successful auth, later connect() calls
 * become RECONNECTING (e.g. WiFi flap) instead of a stale LIVE.
 */
export function uxSetLink(
  state: "connecting" | "authenticating" | "live" | "reconnecting",
  detail?: string,
): void {
  if (!isEnterpriseUxActive()) return;

  let next = state;
  if (state === "connecting" && everAuthenticated) {
    next = "reconnecting";
  }

  if (next === "reconnecting") {
    if (link !== "reconnecting") {
      reconnectAttempt += 1;
      reconnectSince = Date.now();
    } else if (state === "connecting") {
      reconnectAttempt += 1;
    }
    link = "reconnecting";
    if (detail != null) linkDetail = detail;
    else if (!linkDetail) linkDetail = "API socket lost · retrying…";
  } else if (next === "live") {
    link = "live";
    everAuthenticated = true;
    reconnectAttempt = 0;
    reconnectSince = 0;
    linkDetail = "";
    if (mode !== "serve") enterUxServeMode({ maxSlots });
  } else {
    link = next;
    if (detail != null) linkDetail = detail;
  }

  if (everAuthenticated && mode === "boot") {
    mode = "serve";
    restartTickerForMode();
  }

  paint();
}

export function uxSetCapacity(opts: { busy: number; maxSlots: number }): void {
  if (!isEnterpriseUxActive() || mode !== "serve") return;
  busy = Math.max(0, opts.busy);
  maxSlots = Math.max(1, Math.floor(opts.maxSlots));
  paint();
}

export function uxJobStarted(opts: {
  jobId: string;
  busy: number;
  maxSlots: number;
  slotIds?: number[];
}): void {
  if (!isEnterpriseUxActive()) return;
  if (mode !== "serve") enterUxServeMode({ maxSlots: opts.maxSlots });
  busy = opts.busy;
  maxSlots = Math.max(1, Math.floor(opts.maxSlots));
  const slots = opts.slotIds?.filter((n) => Number.isFinite(n)) ?? [];
  const slotLabel =
    slots.length > 0
      ? `${slots[0]}${maxSlots > 1 ? `/${maxSlots}` : ""}`
      : maxSlots > 1
        ? `?/${maxSlots}`
        : null;
  live = {
    jobId: opts.jobId,
    shortId: opts.jobId.slice(-6),
    phase: "prefill",
    startedAt: Date.now(),
    firstTokenAt: null,
    ttftMs: null,
    promptTokens: null,
    cachedTokens: null,
    prefillPct: null,
    outputTokens: 0,
    outputChars: 0,
    toolRounds: 0,
    slotLabel,
    videoStep: null,
    videoSteps: null,
  };
  paint();
}

export function uxJobUpdateSlots(opts: {
  jobId?: string;
  slotIds: number[];
}): void {
  if (!isEnterpriseUxActive() || !live) return;
  if (opts.jobId && opts.jobId !== live.jobId) return;
  const slots = opts.slotIds.filter((n) => Number.isFinite(n));
  if (slots.length === 0) return;
  live.slotLabel = `${slots[0]}${maxSlots > 1 ? `/${maxSlots}` : ""}`;
  paint();
}

export function uxVideoJobStarted(opts: { jobId: string; steps: number }): void {
  if (!isEnterpriseUxActive()) return;
  if (mode !== "serve") enterUxServeMode({ maxSlots: 1 });
  busy = 1;
  maxSlots = Math.max(1, maxSlots);
  live = {
    jobId: opts.jobId,
    shortId: opts.jobId.slice(-6),
    phase: "video",
    startedAt: Date.now(),
    firstTokenAt: null,
    ttftMs: null,
    promptTokens: null,
    cachedTokens: null,
    prefillPct: null,
    outputTokens: 0,
    outputChars: 0,
    toolRounds: 0,
    slotLabel: null,
    videoStep: 0,
    videoSteps: opts.steps,
  };
  paint();
}

export function uxVideoJobProgress(opts: {
  jobId: string;
  step: number;
  steps: number;
}): void {
  if (!isEnterpriseUxActive() || !live || live.phase !== "video") return;
  if (opts.jobId !== live.jobId) return;
  live.videoStep = opts.step;
  live.videoSteps = opts.steps;
  paint();
}

export function uxVideoJobFinished(opts: { jobId: string; ok: boolean }): void {
  if (!isEnterpriseUxActive()) return;
  if (live?.jobId === opts.jobId) {
    const elapsed = fmtMs(Date.now() - live.startedAt);
    const steps = live.videoSteps;
    lastSummary = [opts.ok ? "ok" : "fail", elapsed, steps ? `${steps} steps` : null]
      .filter(Boolean)
      .join(" · ");
    live = null;
  }
  busy = 0;
  paint();
}

export function uxJobProgress(opts: {
  jobId?: string;
  stage?: string;
  promptTokens?: number;
  promptTokensProcessed?: number;
  promptTokensCached?: number;
  percent?: number;
}): void {
  if (!isEnterpriseUxActive() || !live) return;
  if (opts.jobId && opts.jobId !== live.jobId) return;
  if (opts.promptTokens != null) live.promptTokens = opts.promptTokens;
  if (opts.promptTokensCached != null) {
    live.cachedTokens = opts.promptTokensCached;
  }
  if (opts.percent != null) live.prefillPct = Math.round(opts.percent);
  if (opts.stage === "generation") {
    live.phase = "generate";
  } else if (opts.stage === "tools" || opts.stage === "tool_calls") {
    live.phase = "tools";
  } else if (live.phase === "idle" || live.phase === "prefill") {
    live.phase = "prefill";
  }
  paint();
}

export function uxJobDelta(opts: {
  jobId?: string;
  content?: string | null;
  toolCalls?: boolean;
}): void {
  if (!isEnterpriseUxActive() || !live) return;
  if (opts.jobId && opts.jobId !== live.jobId) return;
  if (opts.toolCalls) {
    if (live.phase !== "tools") {
      live.toolRounds += 1;
    }
    live.phase = "tools";
  }
  const text = opts.content || "";
  if (text) {
    if (live.firstTokenAt == null) {
      live.firstTokenAt = Date.now();
      live.ttftMs = live.firstTokenAt - live.startedAt;
      live.phase = live.phase === "tools" ? "tools" : "generate";
    }
    live.outputChars += text.length;
    live.outputTokens = Math.max(
      live.outputTokens,
      Math.round(live.outputChars / 4),
    );
  }
  // Ticker refreshes elapsed/tok-s; avoid paint storm on every token.
}

export function uxJobFinished(opts: {
  jobId?: string;
  ok: boolean;
  busy: number;
  maxSlots: number;
  promptTokens?: number | null;
  outputTokens?: number | null;
  elapsedMs?: number | null;
  decodeTokPerSec?: number | null;
  slotIds?: number[];
}): void {
  if (!isEnterpriseUxActive()) return;
  if (mode !== "serve") enterUxServeMode({ maxSlots: opts.maxSlots });
  busy = opts.busy;
  maxSlots = Math.max(1, Math.floor(opts.maxSlots));

  const elapsed =
    opts.elapsedMs != null
      ? opts.elapsedMs
      : live
        ? Date.now() - live.startedAt
        : null;
  const outTok = opts.outputTokens ?? live?.outputTokens ?? null;
  const dps =
    opts.decodeTokPerSec ?? (live ? decodeTokPerSec(live) : null);
  lastSummary = [
    opts.ok ? "ok" : "fail",
    elapsed != null ? fmtMs(elapsed) : null,
    outTok != null ? `${outTok} out` : null,
    dps != null ? `${dps.toFixed(0)} tok/s` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  if (!live || (opts.jobId && live.jobId === opts.jobId) || busy === 0) {
    live = null;
  }
  paint();
}

export function failEnterpriseUx(message: string): void {
  if (!isEnterpriseUxActive()) return;
  if (mode === "boot") {
    const activeStage = stages.find((s) => s.state === "active");
    if (activeStage) {
      activeStage.state = "error";
      activeStage.detail = message.slice(0, 80);
    }
  }
  stopTicker();
  paint();
  writeRaw(`\n${c(ANSI.err, "  failed")}  ${message}\n\n`);
}

/** Idle API probes required before the live socket is closed. */
export const API_PROBE_MISS_LIMIT = 3;

/**
 * A side TCP probe can fail while Gemma is busy or the wifi blips for one
 * heartbeat. Job traffic means the socket is alive. Close only after several
 * misses in a row while idle.
 */
export function nextApiHostProbe(state: {
  misses: number;
  socketOpen: boolean;
  jobs: number;
  reachable: boolean;
}): { misses: number; closeSocket: boolean } {
  if (!state.socketOpen || state.jobs > 0 || state.reachable) {
    return { misses: 0, closeSocket: false };
  }
  const misses = state.misses + 1;
  if (misses >= API_PROBE_MISS_LIMIT) {
    return { misses: 0, closeSocket: true };
  }
  return { misses, closeSocket: false };
}

export function teardownEnterpriseUx(): void {
  stopTicker();
  active = false;
  mode = "boot";
  live = null;
  link = "connecting";
  everAuthenticated = false;
  linkDetail = "";
  reconnectAttempt = 0;
  reconnectSince = 0;
  panelLines = 0;
  bootChromeLines = 0;
}
