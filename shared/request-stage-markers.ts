/**
 * Lightweight wall-clock markers for per-request latency breakdown.
 * Marks are absolute epoch ms; spans are durations between named marks.
 */

export type StageSpan = { name: string; ms: number | null };

export type RequestStageTimings = {
  /** Ordered stages for logs / admin UI. */
  stages: StageSpan[];
  /** Absolute mark timestamps (epoch ms). */
  marks?: Record<string, number>;
  /** Convenience fields (same data as stages). */
  apiPrepMs?: number | null;
  queueMs?: number | null;
  routingMs?: number | null;
  agentPrepMs?: number | null;
  baseRestoreMs?: number | null;
  modelLoadMs?: number | null;
  promptEvalMs?: number | null;
  firstTokenGenMs?: number | null;
  decodeMs?: number | null;
  ttftMs?: number | null;
  totalLatencyMs?: number | null;
};

export class StageMarks {
  readonly t0: number;
  private readonly marks = new Map<string, number>();

  constructor(t0 = Date.now()) {
    this.t0 = t0;
    this.marks.set("start", t0);
  }

  mark(name: string, at = Date.now()): this {
    this.marks.set(name, at);
    return this;
  }

  has(name: string): boolean {
    return this.marks.has(name);
  }

  at(name: string): number | undefined {
    return this.marks.get(name);
  }

  /** ms since start for a mark. */
  sinceStart(name: string): number | undefined {
    const t = this.marks.get(name);
    return t == null ? undefined : Math.max(0, t - this.t0);
  }

  /** Duration between two marks (ms). */
  span(from: string, to: string): number | undefined {
    const a = this.marks.get(from);
    const b = this.marks.get(to);
    if (a == null || b == null) return undefined;
    return Math.max(0, b - a);
  }

  /** Total ms from start to now (or to a mark). */
  elapsed(to?: string): number {
    const end = to != null ? this.marks.get(to) : Date.now();
    if (end == null) return Math.max(0, Date.now() - this.t0);
    return Math.max(0, end - this.t0);
  }

  toMarksRecord(): Record<string, number> {
    return Object.fromEntries(this.marks);
  }

  toSinceStartRecord(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.marks) out[k] = Math.max(0, v - this.t0);
    return out;
  }
}

function finiteOrNull(n: number | null | undefined): number | null {
  return n != null && Number.isFinite(n) && n >= 0 ? Math.round(n) : null;
}

/**
 * Merge API prep marks + known job/agent timings into one ordered report.
 */
export function buildRequestStageTimings(input: {
  apiMarks?: StageMarks | null;
  agentMarks?: StageMarks | null;
  apiPrepMs?: number | null;
  queueMs?: number | null;
  routingMs?: number | null;
  agentPrepMs?: number | null;
  baseRestoreMs?: number | null;
  modelLoadMs?: number | null;
  promptEvalMs?: number | null;
  firstTokenGenMs?: number | null;
  decodeMs?: number | null;
  ttftMs?: number | null;
  totalLatencyMs?: number | null;
}): RequestStageTimings {
  const apiPrep =
    finiteOrNull(input.apiPrepMs) ??
    finiteOrNull(input.apiMarks?.elapsed("job_created")) ??
    finiteOrNull(input.apiMarks?.span("start", "job_created"));

  const agentPrep =
    finiteOrNull(input.agentPrepMs) ??
    finiteOrNull(input.agentMarks?.span("job_received", "inference_start"));

  const baseRestore =
    finiteOrNull(input.baseRestoreMs) ??
    finiteOrNull(input.agentMarks?.span("base_restore_start", "base_restore_done"));

  const modelLoad =
    finiteOrNull(input.modelLoadMs) ??
    finiteOrNull(input.agentMarks?.span("llama_fetch_start", "model_load_done"));

  const promptEval = finiteOrNull(input.promptEvalMs);
  const firstTokenGen = finiteOrNull(input.firstTokenGenMs);
  const decode = finiteOrNull(input.decodeMs);
  const queue = finiteOrNull(input.queueMs);
  const routing = finiteOrNull(input.routingMs);
  const ttft = finiteOrNull(input.ttftMs);
  const total = finiteOrNull(input.totalLatencyMs);

  const stages: StageSpan[] = [
    { name: "api_prep", ms: apiPrep },
    { name: "queue", ms: queue },
    { name: "routing", ms: routing },
    { name: "agent_prep", ms: agentPrep },
    { name: "base_restore", ms: baseRestore },
    { name: "model_load", ms: modelLoad },
    { name: "prompt_eval", ms: promptEval },
    { name: "first_token_gen", ms: firstTokenGen },
    { name: "decode", ms: decode },
    { name: "ttft", ms: ttft },
    { name: "total_latency", ms: total },
  ];

  const marks: Record<string, number> = {
    ...(input.apiMarks?.toMarksRecord() ?? {}),
    ...(input.agentMarks?.toMarksRecord() ?? {}),
  };

  return {
    stages,
    marks: Object.keys(marks).length ? marks : undefined,
    apiPrepMs: apiPrep,
    queueMs: queue,
    routingMs: routing,
    agentPrepMs: agentPrep,
    baseRestoreMs: baseRestore,
    modelLoadMs: modelLoad,
    promptEvalMs: promptEval,
    firstTokenGenMs: firstTokenGen,
    decodeMs: decode,
    ttftMs: ttft,
    totalLatencyMs: total,
  };
}

export function stageTimingsLogFields(t: RequestStageTimings): Record<string, unknown> {
  const spans: Record<string, number | null> = {};
  for (const s of t.stages) spans[s.name] = s.ms;
  return {
    event: "request_stage_timings",
    stages: spans,
    api_prep_ms: t.apiPrepMs ?? null,
    queue_ms: t.queueMs ?? null,
    routing_ms: t.routingMs ?? null,
    agent_prep_ms: t.agentPrepMs ?? null,
    base_restore_ms: t.baseRestoreMs ?? null,
    model_load_ms: t.modelLoadMs ?? null,
    prompt_eval_ms: t.promptEvalMs ?? null,
    first_token_gen_ms: t.firstTokenGenMs ?? null,
    decode_ms: t.decodeMs ?? null,
    ttft_ms: t.ttftMs ?? null,
    total_latency_ms: t.totalLatencyMs ?? null,
  };
}

export function parseStageMarksJson(
  raw: string | null | undefined,
): StageMarks | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as {
      t0?: number;
      marks?: Record<string, number>;
    };
    if (!parsed?.marks || typeof parsed.t0 !== "number") return null;
    const sm = new StageMarks(parsed.t0);
    for (const [k, v] of Object.entries(parsed.marks)) {
      if (typeof v === "number" && Number.isFinite(v)) sm.mark(k, v);
    }
    return sm;
  } catch {
    return null;
  }
}

export function serializeStageMarks(sm: StageMarks): string {
  return JSON.stringify({ t0: sm.t0, marks: sm.toMarksRecord() });
}

export function parseRequestStageTimingsJson(
  raw: string | null | undefined,
): RequestStageTimings | null {
  if (!raw) return null;
  try {
    return JSON.parse(raw) as RequestStageTimings;
  } catch {
    return null;
  }
}
