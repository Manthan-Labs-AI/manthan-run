import {
  appendFileSync as fsAppendFileSync,
  existsSync,
  mkdirSync as fsMkdirSync,
  readFileSync,
  readdirSync,
  statSync,
  writeFileSync as fsWriteFileSync,
} from "node:fs";
import { homedir } from "node:os";
import path from "node:path";
import { llamaCppRuntimeMeta } from "../../../shared/llama-cpp-baseline";
import type { LlamaPresetRuntime } from "../../../shared/llama-preset-runtime";
import { manthanStateDir } from "../../../shared/state-dir";
import { redactImageDataInText } from "../../../shared/redact-image-data";

// Debug dumps hold prompts and model output. Every folder and file this module creates is owner-only
// (0700 / 0600), whatever the umask. Existing files keep their mode.
function mkdirSync(dir: string, _opts: { recursive: true }): void {
  fsMkdirSync(dir, { recursive: true, mode: 0o700 });
}
function writeFileSync(file: string, body: string): void {
  if (restrictedDebugJobs.size > 0) return; // audit P2: a colleague's job is running
  // Image data never reaches a stored record (shared/redact-image-data.ts, 21 Dec 2026).
  fsWriteFileSync(file, redactImageDataInText(body), { mode: 0o600 });
}
function appendFileSync(file: string, body: string): void {
  if (restrictedDebugJobs.size > 0) return; // audit P2: a colleague's job is running
  fsAppendFileSync(file, redactImageDataInText(body), { mode: 0o600 });
}

/** The owner asked for --debug (MANTHAN_DEBUG=1). Never on in the shared .env. */
export function manthanDebugRequested(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  return /^(1|true|yes|on)$/i.test((env.MANTHAN_DEBUG || "").trim());
}

/**
 * Audit P2 (14 Dec 2026): jobs from a colleague on this owner's shared machine (the API sends
 * requester_is_machine_owner: false). While any is running, nothing is archived: manthanDebugEnabled() is false and
 * every write in this module is skipped, so a concurrent own job also pauses (the safe direction).
 */
const restrictedDebugJobs = new Set<string>();

export function restrictManthanDebugJob(jobId: string, env: NodeJS.ProcessEnv = process.env, cwd: string = process.cwd()): void {
  // The folder is resolved before the restriction starts (manthanDebugDir answers null while one is active).
  const root = manthanDebugDir(env, cwd);
  restrictedDebugJobs.add(safeJobId(jobId));
  // Metadata only: the job id and the time, never its prompt, tools or output.
  try {
    if (!root) return;
    fsMkdirSync(root, { recursive: true, mode: 0o700 });
    fsAppendFileSync(
      path.join(root, "not-recorded-jobs.log"),
      `${new Date().toISOString()} ${safeJobId(jobId)} a colleague's request on this shared machine: not recorded\n`,
      { mode: 0o600 },
    );
  } catch {
    // best effort
  }
}

export function releaseManthanDebugJob(jobId: string): void {
  restrictedDebugJobs.delete(safeJobId(jobId));
}

/** Tests only. */
export function resetManthanDebugRestrictionsForTests(): void {
  restrictedDebugJobs.clear();
}

/** One line for the start banner when --debug runs on a machine shared with the workspace (audit P2). */
export function manthanDebugSharedNote(env: NodeJS.ProcessEnv = process.env): string | null {
  if (!manthanDebugRequested(env)) return null;
  if (!/^(1|true|yes|on)$/i.test((env.MANTHAN_ENTERPRISE_SHARED || "").trim())) return null;
  return "[manthan] this machine is shared with your workspace: --debug records only your own requests; colleagues' requests are listed by id in not-recorded-jobs.log, never saved";
}

/** Off unless MANTHAN_DEBUG=1, and paused while a colleague's job runs (audit P2). */
export function manthanDebugEnabled(
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  return manthanDebugRequested(env) && restrictedDebugJobs.size === 0;
}

/**
 * Folder for one debug run. MANTHAN_DEBUG_DIR wins.
 * Otherwise <cwd>/manthan-debug. Start scripts set that to the directory
 * the user launched from (the agent process itself runs in apps/agent).
 */
export function manthanDebugDir(
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): string | null {
  if (!manthanDebugEnabled(env)) return null;
  const explicit = (env.MANTHAN_DEBUG_DIR || "").trim();
  if (explicit) return explicit;
  return path.join(cwd, "manthan-debug");
}

/** Point the agent at <startDir>/manthan-debug and create that folder. */
export function pinManthanDebugDir(
  env: NodeJS.ProcessEnv,
  startDir: string,
): string | null {
  if (!manthanDebugEnabled(env)) return null;
  if (!(env.MANTHAN_DEBUG_DIR || "").trim()) {
    env.MANTHAN_DEBUG_DIR = path.join(startDir, "manthan-debug");
  }
  const dir = env.MANTHAN_DEBUG_DIR!.trim();
  mkdirSync(dir, { recursive: true });
  return dir;
}

export function ensureManthanDebugDir(
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): string | null {
  const dir = manthanDebugDir(env, cwd);
  if (!dir) return null;
  mkdirSync(dir, { recursive: true });
  return dir;
}

function safeJobId(jobId?: string | null): string {
  const job = (jobId || "nojob").replace(/[^a-zA-Z0-9_-]/g, "") || "nojob";
  return job;
}

export type SlotCacheFileType = "main-slot" | "shared-prefix" | "other";

export type SlotCacheInventoryFile = {
  filename: string;
  size: number;
  mtime: string;
  type: SlotCacheFileType;
};

export type SlotCacheInventory = {
  captured_at: string;
  dir: string;
  exists: boolean;
  files: SlotCacheInventoryFile[];
};

/** One llama.cpp call. Files inside share this job id. */
export type ManthanDebugSession = {
  jobId: string;
  dir: string;
  writeRequest(payload: string): void;
  appendRawSseLine(line: string): void;
  writeFinalResponse(body: unknown): void;
  writeParsedResponse(body: unknown): void;
  appendEvent(event: Record<string, unknown>): void;
  writeArtifact(name: string, body: unknown): void;
};

/** Active job for slot-save/restore events that fire before request.json. */
let activeDebugJobId: string | null = null;

/** Set by a non-llama runtime so runtime.json describes what actually served the job. */
let runtimeMetaOverride: Record<string, unknown> | null = null;

export function setManthanDebugRuntimeMeta(meta: Record<string, unknown> | null): void {
  runtimeMetaOverride = meta;
}

/**
 * One line of the MLX server's stderr. Goes to the active job folder, or to
 * <debug root>/mlx-server.log between jobs (startup, the KV write after a turn).
 */
export function appendManthanDebugServerLine(
  line: string,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): void {
  const root = ensureManthanDebugDir(env, cwd);
  if (!root) return;
  const text = line.endsWith("\n") ? line : `${line}\n`;
  const dir = activeDebugJobId ? path.join(root, activeDebugJobId) : root;
  mkdirSync(dir, { recursive: true });
  appendFileSync(path.join(dir, "mlx-server.log"), text);
}

export function currentManthanDebugJobId(): string | null {
  return activeDebugJobId;
}

export function bindManthanDebugJob(jobId: string | null | undefined): void {
  activeDebugJobId = jobId ? safeJobId(jobId) : null;
}

export function unbindManthanDebugJob(jobId?: string | null): void {
  if (jobId == null || safeJobId(jobId) === activeDebugJobId) {
    activeDebugJobId = null;
  }
}

export function activeManthanDebugJobId(): string | null {
  return activeDebugJobId;
}

export function classifySlotCacheFilename(filename: string): SlotCacheFileType {
  const base = path.basename(filename);
  if (base.startsWith("main-slot-") && base.endsWith(".bin")) return "main-slot";
  if (base.startsWith("shared-prefix-") && base.endsWith(".bin")) {
    return "shared-prefix";
  }
  return "other";
}

export function slotCacheDirFromEnv(
  env: NodeJS.ProcessEnv = process.env,
): string {
  return (
    (env.LLAMA_SLOT_SAVE_PATH || "").trim() ||
    (env.INFER_POOL_SLOT_CACHE_DIR || "").trim() ||
    path.join(manthanStateDir(), "slot-cache")
  );
}

/** Metadata-only inventory of <state dir>/slot-cache (no .bin contents). */
export function captureSlotCacheInventory(
  env: NodeJS.ProcessEnv = process.env,
): SlotCacheInventory {
  const dir = slotCacheDirFromEnv(env);
  const captured_at = new Date().toISOString();
  if (!existsSync(dir)) {
    return { captured_at, dir, exists: false, files: [] };
  }
  const files: SlotCacheInventoryFile[] = [];
  try {
    for (const name of readdirSync(dir)) {
      const abs = path.join(dir, name);
      try {
        const st = statSync(abs);
        if (!st.isFile()) continue;
        files.push({
          filename: name,
          size: st.size,
          mtime: st.mtime.toISOString(),
          type: classifySlotCacheFilename(name),
        });
      } catch {
        // skip unreadable entries
      }
    }
  } catch {
    return { captured_at, dir, exists: true, files: [] };
  }
  files.sort((a, b) => a.filename.localeCompare(b.filename));
  return { captured_at, dir, exists: true, files };
}

export function listSlotCacheDirNames(
  env: NodeJS.ProcessEnv = process.env,
): string[] {
  const dir = slotCacheDirFromEnv(env);
  if (!existsSync(dir)) return [];
  try {
    return readdirSync(dir).sort();
  } catch {
    return [];
  }
}

function sessionForDir(
  id: string,
  dir: string,
  env: NodeJS.ProcessEnv,
  llamaPreset?: LlamaPresetRuntime,
): ManthanDebugSession {
  mkdirSync(dir, { recursive: true });
  const runtimePath = path.join(dir, "runtime.json");
  if (!existsSync(runtimePath)) {
    const llamaCpp = llamaCppRuntimeMeta(env);
    const meta =
      runtimeMetaOverride ?? (llamaPreset ? { llamaCpp, llamaPreset } : { llamaCpp });
    writeFileSync(runtimePath, JSON.stringify(meta));
  }
  const writeJson = (name: string, body: unknown) => {
    if (typeof body === "string") {
      // Exact payload bytes for request/final/parsed (no forced trailing newline).
      writeFileSync(path.join(dir, name), body);
      return;
    }
    writeFileSync(
      path.join(dir, name),
      `${JSON.stringify(body, null, 2)}\n`,
    );
  };
  return {
    jobId: id,
    dir,
    writeRequest(payload: string) {
      writeJson("request.json", payload);
    },
    appendRawSseLine(line: string) {
      appendFileSync(
        path.join(dir, "raw-sse.jsonl"),
        line.endsWith("\n") ? line : `${line}\n`,
      );
    },
    writeFinalResponse(body: unknown) {
      writeJson("final-response.json", JSON.stringify(body));
    },
    writeParsedResponse(body: unknown) {
      writeJson("parsed-response.json", JSON.stringify(body));
    },
    appendEvent(event: Record<string, unknown>) {
      const line = {
        ts: new Date().toISOString(),
        job_id: id,
        ...event,
      };
      appendFileSync(
        path.join(dir, "events.jsonl"),
        `${JSON.stringify(line)}\n`,
      );
    },
    writeArtifact(name: string, body: unknown) {
      writeJson(name, body);
    },
  };
}

/**
 * Open (or reuse) the job debug folder. Reuses an in-progress dir that has
 * not finished writing request.json yet so early slot events and the llama
 * request share one archive folder.
 */
export function openManthanDebugSession(
  jobId?: string | null,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
  llamaPreset?: LlamaPresetRuntime,
): ManthanDebugSession | null {
  const root = ensureManthanDebugDir(env, cwd);
  if (!root) return null;
  const id = safeJobId(jobId);
  let dir = path.join(root, id);
  const requestPath = path.join(dir, "request.json");
  const finalPath = path.join(dir, "final-response.json");
  if (existsSync(requestPath) && !existsSync(finalPath)) {
    // In-progress job (early bind before llama request.json): reuse.
  } else if (existsSync(requestPath) && existsSync(finalPath)) {
    let n = 2;
    for (;;) {
      const candidate = path.join(root, `${id}-${n}`);
      const req = path.join(candidate, "request.json");
      const fin = path.join(candidate, "final-response.json");
      if (existsSync(req) && !existsSync(fin)) {
        dir = candidate;
        break;
      }
      if (!existsSync(req)) {
        dir = candidate;
        break;
      }
      n += 1;
    }
  }
  return sessionForDir(id, dir, env, llamaPreset);
}

/** Resolve the job dir used for events (creates if needed). */
export function ensureManthanDebugJobDir(
  jobId?: string | null,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): string | null {
  const session = openManthanDebugSession(jobId, env, cwd);
  return session?.dir ?? null;
}

/** Append one JSONL event under the active or explicit job id. */
export function appendManthanDebugEvent(
  event: Record<string, unknown>,
  opts?: { jobId?: string | null },
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): void {
  if (!manthanDebugEnabled(env)) return;
  const jobId = opts?.jobId ?? activeDebugJobId;
  if (!jobId) return;
  const session = openManthanDebugSession(jobId, env, cwd);
  session?.appendEvent(event);
}

export function writeManthanDebugArtifact(
  name: string,
  body: unknown,
  opts?: { jobId?: string | null },
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): void {
  if (!manthanDebugEnabled(env)) return;
  const jobId = opts?.jobId ?? activeDebugJobId;
  if (!jobId) return;
  const session = openManthanDebugSession(jobId, env, cwd);
  session?.writeArtifact(name, body);
}

/** Exact Anthropic SSE frame, one JSON line, same job id as the llama call. */
export function appendManthanDebugAnthropicFrame(
  jobId: string | null | undefined,
  frame: string,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): void {
  const root = ensureManthanDebugDir(env, cwd);
  if (!root || !frame) return;
  const dir = path.join(root, safeJobId(jobId));
  mkdirSync(dir, { recursive: true });
  appendFileSync(
    path.join(dir, "anthropic-response.jsonl"),
    `${JSON.stringify({ frame })}\n`,
  );
}

/** Write the exact POST body. `payload` must be the string fetch sends. */
export function writeManthanDebugRequest(
  payload: string,
  opts: { jobId?: string | null },
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): string | null {
  const session = openManthanDebugSession(opts.jobId, env, cwd);
  if (!session) return null;
  session.writeRequest(payload);
  return path.join(session.dir, "request.json");
}

export type ClassifierDebugEntry = {
  index: number;
  job_id: string;
  session_id: string | null;
  cold_warm: "cold" | "warm";
  shared_prefix_restored: boolean;
  shared_prefix_restored_tokens: number;
  save_success: boolean;
  ttft_ms: number | null;
  cache_n: number | null;
  preserve_main: boolean;
  main_restore_success: boolean | null;
};

export type MainAfterClassifierEntry = {
  job_id: string;
  session_id: string | null;
  restore_success: boolean | null;
  cache_n: number | null;
  reuse_pct: number | null;
  prompt_tokens: number | null;
  fresh_tokens: number | null;
  owner_kind: string | null;
};

export type ClassifierKvSummary = {
  updated_at: string;
  question: string;
  classifiers: ClassifierDebugEntry[];
  main_after_classifier: MainAfterClassifierEntry | null;
  lifecycle_answer: string | null;
};

const SUMMARY_QUESTION =
  "main warm → classifier1 → classifier2 → main warm again?";

function readClassifierKvSummary(
  root: string,
): ClassifierKvSummary {
  const p = path.join(root, "classifier-kv-summary.json");
  if (!existsSync(p)) {
    return {
      updated_at: new Date().toISOString(),
      question: SUMMARY_QUESTION,
      classifiers: [],
      main_after_classifier: null,
      lifecycle_answer: null,
    };
  }
  try {
    return JSON.parse(readFileSync(p, "utf8")) as ClassifierKvSummary;
  } catch {
    return {
      updated_at: new Date().toISOString(),
      question: SUMMARY_QUESTION,
      classifiers: [],
      main_after_classifier: null,
      lifecycle_answer: null,
    };
  }
}

function answerLifecycle(summary: ClassifierKvSummary): string {
  const c1 = summary.classifiers[0];
  const c2 = summary.classifiers[1];
  const main = summary.main_after_classifier;
  const parts: string[] = [];
  if (!c1) {
    return "insufficient: no classifier jobs recorded yet";
  }
  parts.push(
    `classifier1=${c1.cold_warm}` +
      (c1.shared_prefix_restored ? "+shared_prefix" : "") +
      (c1.save_success ? "+save_ok" : "+save_fail"),
  );
  if (c2) {
    parts.push(
      `classifier2=${c2.cold_warm}` +
        (c2.shared_prefix_restored ? "+shared_prefix" : "") +
        (c2.save_success ? "+save_ok" : "+save_fail"),
    );
  } else {
    parts.push("classifier2=missing");
  }
  if (!main) {
    parts.push("main_after=missing");
    return parts.join(" → ");
  }
  const warmAgain =
    main.restore_success !== false &&
    ((main.cache_n != null && main.cache_n > 0) ||
      (main.reuse_pct != null && main.reuse_pct > 0));
  parts.push(
    `main_after=${warmAgain ? "warm" : "cold"}` +
      (main.restore_success === false ? "+restore_fail" : "") +
      (main.cache_n != null ? `+cache_n=${main.cache_n}` : "") +
      (main.reuse_pct != null ? `+reuse=${main.reuse_pct}%` : ""),
  );
  const ok =
    Boolean(c1) &&
    Boolean(c2) &&
    c2.cold_warm === "warm" &&
    warmAgain &&
    c1.save_success &&
    c2.save_success &&
    main.restore_success !== false;
  return `${ok ? "YES" : "NO_OR_PARTIAL"}: ${parts.join(" → ")}`;
}

/** Record a finished classifier job into the archive-root summary. */
export function recordClassifierDebugSummary(
  entry: Omit<ClassifierDebugEntry, "index">,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): ClassifierKvSummary | null {
  const root = ensureManthanDebugDir(env, cwd);
  if (!root) return null;
  const summary = readClassifierKvSummary(root);
  const next: ClassifierDebugEntry = {
    ...entry,
    index: summary.classifiers.length + 1,
  };
  summary.classifiers.push(next);
  summary.updated_at = new Date().toISOString();
  summary.question = SUMMARY_QUESTION;
  summary.lifecycle_answer = answerLifecycle(summary);
  writeFileSync(
    path.join(root, "classifier-kv-summary.json"),
    `${JSON.stringify(summary, null, 2)}\n`,
  );
  // Per-job mirror for easy zip inspection.
  writeManthanDebugArtifact(
    "classifier-summary-slice.json",
    {
      label: `Classifier ${next.index}`,
      cold_warm: next.cold_warm,
      shared_prefix_restored: next.shared_prefix_restored,
      save_success: next.save_success,
      ttft_ms: next.ttft_ms,
    },
    { jobId: entry.job_id },
    env,
    cwd,
  );
  return summary;
}

/** Record the next main turn after classifiers into the archive-root summary. */
export function recordMainAfterClassifierDebugSummary(
  entry: MainAfterClassifierEntry,
  env: NodeJS.ProcessEnv = process.env,
  cwd: string = process.cwd(),
): ClassifierKvSummary | null {
  const root = ensureManthanDebugDir(env, cwd);
  if (!root) return null;
  const summary = readClassifierKvSummary(root);
  if (summary.classifiers.length === 0) return summary;
  const lastClassifier = summary.classifiers[summary.classifiers.length - 1];
  summary.main_after_classifier = {
    ...entry,
    restore_success:
      entry.restore_success ?? lastClassifier?.main_restore_success ?? null,
  };
  summary.updated_at = new Date().toISOString();
  summary.question = SUMMARY_QUESTION;
  summary.lifecycle_answer = answerLifecycle(summary);
  writeFileSync(
    path.join(root, "classifier-kv-summary.json"),
    `${JSON.stringify(summary, null, 2)}\n`,
  );
  writeManthanDebugArtifact(
    "main-after-classifier-slice.json",
    {
      label: "Main after classifier",
      restore_success: entry.restore_success,
      cache_reuse: {
        cache_n: entry.cache_n,
        reuse_pct: entry.reuse_pct,
        prompt_tokens: entry.prompt_tokens,
        fresh_tokens: entry.fresh_tokens,
      },
    },
    { jobId: entry.job_id },
    env,
    cwd,
  );
  return summary;
}
