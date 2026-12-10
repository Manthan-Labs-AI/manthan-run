/**
 * Runtime evidence for deployment activity (29 Nov 2026): model loading, KV cache
 * allocation and server start are reported from the inference engine's own log lines, not
 * inferred from a finished download or a timer.
 *
 * The engine's stdout and stderr are teed: every byte still reaches the agent's own output
 * unchanged (journald, `manthan run --debug` logs), and each complete line is matched against a
 * short list of known vLLM / SGLang lines. A match is reported with fixed wording and parsed
 * numbers only; the raw line (paths, ids, exceptions) never leaves the machine through this path.
 * Each kind is reported once per engine process; a progress bar (JIT warmup, DeepGEMM warmup,
 * GPU graph capture, 30 Nov 2026) at most once per quarter. Best-effort: nothing here can fail a boot.
 *
 * Escape hatch: MANTHAN_ENGINE_LOG_ACTIVITY=0 keeps the engine on inherited stdio (no tee).
 */
import type { Subprocess } from "bun";
import { reportFleetBootEvent, type FleetBootDetail } from "./extension-ports";
import type { WarmupProgress } from "../../../shared/activity-detail";

export type EngineKind = "vllm" | "sglang";
export type EngineActivity = { key: string; phase: string; message: string; detail: FleetBootDetail; level?: "warn" };
/**
 * kernelCacheWarm: this machine's kernel cache held files before the engine started
 * (gpu-local-cache.ts measured it). A compile line then means the engine is compiling what that
 * cache lacks, and says so; with an empty or unmeasured cache the wording is unchanged.
 */
export type EngineWatchOpts = { kernelCacheWarm?: boolean };

const GIB_TO_GB = 1.073741824;
const num = (s: string | undefined): number | null => {
  if (s == null) return null;
  const n = Number(s.replace(/,/g, ""));
  return Number.isFinite(n) && n >= 0 ? n : null;
};
const round1 = (n: number) => Math.round(n * 10) / 10;

/** The activity one engine log line proves, or null. Pure. */
export function activityFromEngineLine(kind: EngineKind, line: string, opts: EngineWatchOpts = {}): EngineActivity | null {
  if (kind === "vllm") {
    const a = vllmActivity(line);
    if (a && opts.kernelCacheWarm && (a.key === "compile_start" || a.key === "jit_start")) {
      a.message = a.key === "compile_start" ? "Engine is compiling kernels missing from this machine's cache" : "Engine is compiling GPU kernels missing from this machine's cache (JIT warmup)";
      if (a.detail.warmup) a.detail.warmup.missing = true;
    }
    return a;
  }
  if (/Load weight begin/.test(line)) {
    return { key: "load_start", phase: "model_load", message: "Engine started loading the model weights", detail: { stage: "model_load" } };
  }
  let m = /Load weight end\..*?mem usage=([\d.,]+) ?GB/.exec(line);
  if (m || /Load weight end/.test(line)) {
    const gb = num(m?.[1]);
    const d: FleetBootDetail = { stage: "model_load" };
    if (gb) d.modelMemoryGb = round1(gb);
    return { key: "load_done", phase: "model_load", message: gb ? `Engine loaded the model weights: ${round1(gb)} GB of GPU memory` : "Engine loaded the model weights", detail: d };
  }
  m = /KV Cache is allocated\..*?#tokens: ?([\d,]+)/.exec(line);
  if (m) {
    const kv = num(m[1]);
    return { key: "kv_size", phase: "kv", message: kv ? `Engine allocated the KV cache: ${kv} tokens` : "Engine allocated the KV cache", detail: kv ? { stage: "kv_alloc", kvCacheTokens: kv } : { stage: "kv_alloc" } };
  }
  if (/Capture (?:cuda|CUDA) graph begin/.test(line)) {
    return { key: "graphs", phase: "kv", message: "Engine is capturing GPU graphs", detail: { stage: "kv_alloc" } };
  }
  if (/Uvicorn running on|Application startup complete/.test(line)) {
    return { key: "server", phase: "server", message: "Engine HTTP server started", detail: { stage: "server_start" } };
  }
  return null;
}

/** tqdm progress on a line: "<desc>:  37%|###   | 123/333 [..]". null when absent. */
function tqdmProgress(line: string, desc: RegExp): { done: number; total: number; label: string } | null {
  const m = new RegExp(`(${desc.source})(?: \\(([A-Za-z_]+)\\))?:\\s*\\d+%\\|[^|]*\\|\\s*(\\d+)\\/(\\d+)`).exec(line);
  if (!m) return null;
  const done = Number(m[m.length - 2]);
  const total = Number(m[m.length - 1]);
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0 || done > total) return null;
  return { done, total, label: (m[m.length - 3] || "").toLowerCase() };
}

/** 0, 25, 50, 75 or 100: a progress bar is reported at most five times per step. */
const bucket = (done: number, total: number) => Math.min(100, Math.floor((done / total) * 4) * 25);

/**
 * vLLM lines (formats cited from vLLM v0.34.0 source, 30 Nov 2026):
 *   v1/worker/gpu/model_runner.py   "Loading model from scratch...", "Model loading took %s GiB memory and %.6f seconds",
 *                                   "Graph capturing finished in %.0f secs, took %.2f GiB"
 *   model_loader/default_loader.py  "Loading weights took %.2f seconds"
 *   compilation/monitor.py          "Starting torch.compile", "torch.compile took %.2f s in total",
 *                                   "Initial profiling/warmup run took %.2f s"
 *   compilation/backends.py         "Directly load the compiled graph(s) for compile range %s from the cache, took %.3f s",
 *                                   "Compiling a graph for compile range %s takes %.2f s"
 *   v1/worker/gpu_worker.py         "Available KV cache memory: %s GiB"
 *   v1/core/kv_cache_utils.py       "GPU KV cache size: %s tokens, Maximum concurrency for %s tokens per request: %.2fx"
 *   warmup/kernel_warmup.py         "JIT kernel warmup starting.", "JIT kernel warmup finished in %.2fs."
 *   warmup/jit_warmup.py            tqdm "JIT kernel warmup (%d compile keys)"
 *   warmup/deep_gemm_warmup.py      tqdm "DeepGEMM warmup"
 *   v1/worker/gpu/cudagraph_utils.py tqdm "Capturing CUDA graphs (<MODE>)"
 *   v1/engine/core.py               "init engine (profile, create kv cache, warmup model) took %.2f s[ (compilation: %.2f s ...)]"
 *   utils/flashinfer.py             "FlashInfer's precompiled kernels are missing or do not match ..."
 * Older vLLM spellings ("Starting to load model", "GPU KV cache size: N tokens" alone) still match.
 */
function vllmActivity(line: string): EngineActivity | null {
  if (/Starting to load model\b|Loading model from scratch/.test(line)) {
    return { key: "load_start", phase: "model_load", message: "Engine started loading the model weights", detail: { stage: "model_load" } };
  }
  let m = /Loading weights took ([\d.,]+) ?s/.exec(line);
  if (m) {
    const s = num(m[1]);
    return { key: "weights_read", phase: "model_load", message: s != null ? `Engine read the model weights in ${Math.round(s)} s` : "Engine read the model weights", detail: { stage: "model_load" } };
  }
  m = /Model loading took ([\d.,]+) ?GiB(?: memory)?(?: and ([\d.,]+) ?s)?/.exec(line);
  if (m) {
    const gib = num(m[1]);
    const secs = num(m[2]);
    const d: FleetBootDetail = { stage: "model_load" };
    if (gib) d.modelMemoryGb = round1(gib * GIB_TO_GB);
    const took = secs != null ? ` in ${Math.round(secs)} s` : "";
    return { key: "load_done", phase: "model_load", message: gib ? `Engine loaded the model weights: ${round1(gib)} GiB of GPU memory${took}` : `Engine loaded the model weights${took}`, detail: d };
  }
  if (/FlashInfer's precompiled kernels are missing or do not match/.test(line)) {
    return { key: "fi_missing", phase: "model_load", level: "warn", message: "Engine reports prebuilt GPU kernels are missing for this runtime; it compiles them during startup", detail: { stage: "model_load", warmup: { step: "compile" } } };
  }
  m = /Directly load the compiled graph\(s\) for .*?from the cache, took ([\d.,]+) ?s/.exec(line);
  if (m) {
    const s = num(m[1]);
    const w: WarmupProgress = { step: "compile", cached: true };
    if (s != null) w.seconds = round1(s);
    return { key: "compile_cached", phase: "model_load", message: `Engine reused the model compiled on an earlier start${s != null ? ` (${round1(s)} s)` : ""}`, detail: { stage: "model_load", warmup: w } };
  }
  if (/Starting torch\.compile|Dynamo bytecode transform time|Compiling a graph for compile range/.test(line)) {
    return { key: "compile_start", phase: "model_load", message: "Engine is compiling the model for this GPU", detail: { stage: "model_load", warmup: { step: "compile" } } };
  }
  m = /torch\.compile took ([\d.,]+) ?s in total/.exec(line);
  if (m) {
    const s = num(m[1]);
    const w: WarmupProgress = { step: "compile" };
    if (s != null) w.seconds = round1(s);
    return { key: "compile_done", phase: "model_load", message: `Engine compiled the model${s != null ? ` in ${Math.round(s)} s` : ""}`, detail: { stage: "model_load", warmup: w } };
  }
  m = /Initial profiling\/warmup run took ([\d.,]+) ?s/.exec(line);
  if (m) {
    const s = num(m[1]);
    const w: WarmupProgress = { step: "profile" };
    if (s != null) w.seconds = round1(s);
    return { key: "profile_done", phase: "model_load", message: `Engine measured GPU memory with a test pass${s != null ? ` in ${Math.round(s)} s` : ""}`, detail: { stage: "model_load", warmup: w } };
  }
  m = /Available KV cache memory: ([\d.,]+) ?GiB/.exec(line);
  if (m) {
    const gib = num(m[1]);
    return { key: "kv_mem", phase: "kv", message: gib != null ? `Engine reserved ${round1(gib)} GiB of GPU memory for the KV cache` : "Engine reserved GPU memory for the KV cache", detail: { stage: "kv_alloc" } };
  }
  m = /KV cache size: ([\d,]+) tokens/.exec(line);
  if (m) {
    const kv = num(m[1]);
    const c = /Maximum concurrency for ([\d,]+) tokens per request: ([\d.,]+)x/.exec(line);
    const d: FleetBootDetail = { stage: "kv_alloc" };
    if (kv) d.kvCacheTokens = kv;
    const ctx = num(c?.[1]);
    const conc = num(c?.[2]);
    if (ctx) d.contextTokens = ctx;
    if (conc) d.maxConcurrency = round1(conc);
    const tail = c ? `; memory for ${conc ?? "?"} requests of ${ctx ?? "?"} tokens at once` : "";
    return { key: "kv_size", phase: "kv", message: kv ? `Engine allocated the KV cache: ${kv} tokens${tail}` : "Engine allocated the KV cache", detail: d };
  }
  m = /Maximum concurrency for ([\d,]+) tokens per request: ([\d.,]+)x/.exec(line);
  if (m) {
    const ctx = num(m[1]);
    const conc = num(m[2]);
    const d: FleetBootDetail = { stage: "kv_alloc" };
    if (ctx) d.contextTokens = ctx;
    if (conc) d.maxConcurrency = round1(conc);
    return { key: "kv_conc", phase: "kv", message: `Engine reports memory for ${conc ?? "?"} requests of ${ctx ?? "?"} tokens at once`, detail: d };
  }
  if (/JIT kernel warmup starting/.test(line)) {
    return { key: "jit_start", phase: "kv", message: "Engine is compiling GPU kernels (JIT warmup)", detail: { stage: "kv_alloc", warmup: { step: "jit" } } };
  }
  m = /JIT kernel warmup finished in ([\d.,]+) ?s/.exec(line);
  if (m) {
    const s = num(m[1]);
    const w: WarmupProgress = { step: "jit" };
    if (s != null) w.seconds = round1(s);
    return { key: "jit_done", phase: "kv", message: `Engine compiled GPU kernels (JIT warmup)${s != null ? ` in ${Math.round(s)} s` : ""}`, detail: { stage: "kv_alloc", warmup: w } };
  }
  let p = tqdmProgress(line, /JIT kernel warmup \(\d+ compile keys\)/);
  if (p) {
    const b = bucket(p.done, p.total);
    return { key: `jit_p${b}`, phase: "kv", message: `Engine is compiling GPU kernels (JIT warmup): ${p.done} of ${p.total}`, detail: { stage: "kv_alloc", warmup: { step: "jit", done: p.done, total: p.total } } };
  }
  p = tqdmProgress(line, /DeepGEMM warmup/);
  if (p) {
    const b = bucket(p.done, p.total);
    return { key: `dg_p${b}`, phase: "kv", message: `Engine is warming up DeepGEMM kernels: ${p.done} of ${p.total} shapes`, detail: { stage: "kv_alloc", warmup: { step: "deepgemm", done: p.done, total: p.total } } };
  }
  p = tqdmProgress(line, /Capturing CUDA graphs/);
  if (p) {
    const b = bucket(p.done, p.total);
    const mode = p.label ? ` (${p.label})` : "";
    return { key: `graphs_${p.label || "all"}_p${b}`, phase: "kv", message: `Engine is capturing GPU graphs${mode}: ${p.done} of ${p.total}`, detail: { stage: "kv_alloc", warmup: { step: "graphs", done: p.done, total: p.total } } };
  }
  m = /Graph capturing finished in ([\d.,]+) ?secs?(?:, took ([\d.,]+) ?GiB)?/.exec(line);
  if (m) {
    const s = num(m[1]);
    const gib = num(m[2]);
    const w: WarmupProgress = { step: "graphs" };
    if (s != null) w.seconds = round1(s);
    return { key: "graphs_done", phase: "kv", message: `Engine captured GPU graphs${s != null ? ` in ${Math.round(s)} s` : ""}${gib != null ? ` using ${round1(gib)} GiB` : ""}`, detail: { stage: "kv_alloc", warmup: w } };
  }
  if (/Capturing CUDA graphs?\b/i.test(line)) {
    return { key: "graphs", phase: "kv", message: "Engine is capturing GPU graphs", detail: { stage: "kv_alloc", warmup: { step: "graphs" } } };
  }
  m = /init engine \(profile, create kv cache, warmup model\) took ([\d.,]+) ?s(?: \(compilation: ([\d.,]+) ?s)?/.exec(line);
  if (m) {
    const s = num(m[1]);
    const c = num(m[2]);
    const w: WarmupProgress = { step: "engine" };
    if (s != null) w.seconds = round1(s);
    return { key: "engine_init", phase: "kv", message: `Engine finished memory profiling, KV cache and warmup${s != null ? ` in ${Math.round(s)} s` : ""}${c != null ? ` (compilation ${Math.round(c)} s)` : ""}`, detail: { stage: "kv_alloc", warmup: w } };
  }
  if (/Starting vLLM API server|Uvicorn running on|Application startup complete/.test(line)) {
    return { key: "server", phase: "server", message: "Engine HTTP server started", detail: { stage: "server_start" } };
  }
  return null;
}

/** Stateful line matcher: each kind once. Feed raw chunks; returns what to report. */
export function engineLineWatcher(kind: EngineKind, seen: Set<string> = new Set(), opts: EngineWatchOpts = {}) {
  let carry = "";
  return (chunk: string): EngineActivity[] => {
    const text = carry + chunk;
    const lines = text.split(/\r?\n|\r/);
    carry = lines.pop() ?? "";
    if (carry.length > 16_384) carry = carry.slice(-16_384); // a progress bar with no newline
    const out: EngineActivity[] = [];
    for (const l of lines) {
      const a = activityFromEngineLine(kind, l, opts);
      if (!a || seen.has(a.key)) continue;
      seen.add(a.key);
      out.push(a);
    }
    return out;
  };
}

/** stdio for Bun.spawn: piped (teed below) unless the escape hatch turns it off. */
export function engineStdio(env: NodeJS.ProcessEnv = process.env): "pipe" | "inherit" {
  return env.MANTHAN_ENGINE_LOG_ACTIVITY?.trim() === "0" ? "inherit" : "pipe";
}

async function pump(
  stream: ReadableStream<Uint8Array>,
  sink: NodeJS.WriteStream,
  watch: (chunk: string) => EngineActivity[],
  report: typeof reportFleetBootEvent,
): Promise<void> {
  const decoder = new TextDecoder();
  const reader = stream.getReader();
  for (;;) {
    let r: Awaited<ReturnType<typeof reader.read>>;
    try {
      r = await reader.read();
    } catch {
      return;
    }
    if (r.done) return;
    try {
      sink.write(r.value);
    } catch {
      /* our own stdout closed: keep draining so the engine never blocks on a full pipe */
    }
    try {
      for (const a of watch(decoder.decode(r.value, { stream: true }))) void report(a.phase, a.message, { detail: a.detail, ...(a.level ? { level: a.level } : {}) });
    } catch {
      /* never fail a boot over a log line */
    }
  }
}

/**
 * Tee a spawned engine's piped stdout/stderr to the agent's own and report runtime evidence.
 * A no-op for streams that are not piped (escape hatch on).
 */
export function teeEngineOutput(child: Subprocess, kind: EngineKind, report: typeof reportFleetBootEvent = reportFleetBootEvent, opts: EngineWatchOpts = {}): void {
  // One line buffer per stream; one "seen" set, so a kind is reported once whichever stream carries it.
  const seen = new Set<string>();
  const out = child.stdout as unknown;
  const err = child.stderr as unknown;
  if (out instanceof ReadableStream) void pump(out as ReadableStream<Uint8Array>, process.stdout, engineLineWatcher(kind, seen, opts), report);
  if (err instanceof ReadableStream) void pump(err as ReadableStream<Uint8Array>, process.stderr, engineLineWatcher(kind, seen, opts), report);
}
