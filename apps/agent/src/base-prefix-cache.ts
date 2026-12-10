/**
 * Shared OpenCode/Kilo tools+system prefix cache.
 *
 * Simple model:
 *   1) READY → one fake chat call (system+tools) into slot 0
 *   2) Real chats use cache_prompt and LCP that prefix
 *   3) Never erase/restore `.bin` over a live warm on New Chat
 */
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import {
  baseCacheFilename,
  basePrefixFingerprint,
  type BasePrefixMessage,
} from "../../../shared/base-prefix";
import { isGpuServerRuntime, type InferenceRuntimeKind } from "./capabilities";
import { ensureInferenceUserQuery } from "../../../shared/ensure-inference-user-query";
import { classifyKvDrop, slotTimeline } from "./slot-timeline";
import { manthanStateDir } from "../../../shared/state-dir";

/** Slots that have held a real chat completion (diagnostics / optional guards). */
const slotsWithConversation = new Set<number>();

export function markSlotHasConversation(slotId: number) {
  if (Number.isFinite(slotId) && slotId >= 0) {
    slotsWithConversation.add(Math.floor(slotId));
  }
}

export function slotHasConversationKv(slotId: number): boolean {
  return slotsWithConversation.has(Math.floor(slotId));
}

export function clearSlotConversationMarks() {
  slotsWithConversation.clear();
}

export type BaseCachePrepareResult = {
  baseCacheHit: boolean;
  restoredTokens: number;
  restoreTimeMs: number;
  warmed: boolean;
  warmTokens: number;
  warmTimeMs: number;
  fingerprint: string;
  filename: string;
  error?: string;
};

function slotSaveDir(): string {
  const raw =
    process.env.LLAMA_SLOT_SAVE_PATH ||
    process.env.INFER_POOL_SLOT_CACHE_DIR ||
    join(manthanStateDir(), "slot-cache");
  mkdirSync(raw, { recursive: true });
  return raw;
}

export function resolveSlotSavePath(): string {
  return slotSaveDir();
}

/** Agent sets this when runtime selection resolves (vLLM has no `/slots`). */
let basePrefixRuntimeKind: InferenceRuntimeKind | null = null;
let loggedBasePrefixVllmNoop = false;

export function setBasePrefixRuntimeKind(
  kind: InferenceRuntimeKind | null,
): void {
  basePrefixRuntimeKind = kind;
}

export function resetBasePrefixRuntimeKindForTests(): void {
  basePrefixRuntimeKind = null;
  loggedBasePrefixVllmNoop = false;
}

function isVllmRuntimeForBasePrefix(): boolean {
  // vLLM, vLLM-Omni and SGLang: engine prefix cache, no llama.cpp `/slots`.
  if (isGpuServerRuntime(basePrefixRuntimeKind)) return true;
  if (basePrefixRuntimeKind === "llamacpp") return false;
  // Before applyRuntimeKind: honor explicit force.
  return /^(vllm|sglang)$/i.test((process.env.MANTHAN_RUNTIME || "").trim());
}

export function basePrefixCacheEnabled(): boolean {
  // Default OFF - OpenCode New Chat owns warmup (greeting + loader).
  // Opt in: MANTHAN_BASE_PREFIX_CACHE=1 (llama.cpp /slots only).
  const envOn = /^(1|true|on|yes)$/i.test(
    (process.env.MANTHAN_BASE_PREFIX_CACHE || "0").trim(),
  );
  if (isVllmRuntimeForBasePrefix()) {
    // vLLM/SGLang: engine prefix cache owns reuse - /slots is wrong path.
    if (envOn && !loggedBasePrefixVllmNoop) {
      loggedBasePrefixVllmNoop = true;
      console.log(
        "[base-prefix] MANTHAN_BASE_PREFIX_CACHE ignored on runtime=vllm|sglang " +
          "(no llama.cpp /slots) - engine prefix cache owns reuse",
      );
    }
    return false;
  }
  return envOn;
}

/** Full OpenCode/Kilo base (system + tools) captured from a real request. */
export type LastBasePayload = {
  filename: string;
  fingerprint: string;
  modelId: string;
  chatTemplate: string;
  clineVersion?: string;
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
  baseMessages: BasePrefixMessage[];
  tools: unknown;
  savedAt: number;
};

const LAST_BASE_PAYLOAD = "last-base-payload.json";

/** In-memory: slot holds this fingerprint after a successful chat warm. */
let hotBaseFingerprint: string | null = null;
let hotBaseSlotId: number | null = null;

export function clearHotBasePrefix(): void {
  hotBaseFingerprint = null;
  hotBaseSlotId = null;
}

export function isBasePrefixHot(opts: {
  fingerprint: string;
  slotId: number;
}): boolean {
  return (
    !!opts.fingerprint &&
    hotBaseFingerprint === opts.fingerprint &&
    hotBaseSlotId === opts.slotId
  );
}

export function basePrefixWarmOnReadyEnabled(): boolean {
  // Default OFF with base-prefix cache. Opt in: MANTHAN_BASE_PREFIX_WARM_ON_READY=1
  return /^(1|true|on|yes)$/i.test(
    (process.env.MANTHAN_BASE_PREFIX_WARM_ON_READY || "0").trim(),
  );
}

/** @deprecated kept for tests - READY always chat-warms when payload exists. */
export function basePrefixWarmPrefillOnReadyEnabled(modelId: string): boolean {
  if (!basePrefixWarmOnReadyEnabled()) return false;
  void modelId;
  return true;
}

/** @deprecated bin restore disabled; always false unless USE_BIN=1 (ignored). */
export function basePrefixUseBinRestore(_modelId?: string): boolean {
  return false;
}

function defaultReasoningEffort(): string {
  return (
    process.env.OPENCODE_DEFAULT_REASONING_EFFORT ||
    process.env.KILO_DEFAULT_REASONING_EFFORT ||
    "low"
  );
}

function writeLastBasePayload(p: LastBasePayload) {
  writeFileSync(
    join(slotSaveDir(), LAST_BASE_PAYLOAD),
    JSON.stringify(p, null, 2),
  );
}

export function readLastBasePayload(): LastBasePayload | null {
  try {
    const raw = readFileSync(join(slotSaveDir(), LAST_BASE_PAYLOAD), "utf8");
    const j = JSON.parse(raw) as Partial<LastBasePayload>;
    if (
      !j ||
      typeof j.modelId !== "string" ||
      typeof j.fingerprint !== "string" ||
      !Array.isArray(j.baseMessages) ||
      j.baseMessages.length === 0
    ) {
      return null;
    }
    return {
      filename: String(j.filename || ""),
      fingerprint: j.fingerprint,
      modelId: j.modelId,
      chatTemplate: String(j.chatTemplate || "jinja-embedded"),
      clineVersion:
        typeof j.clineVersion === "string" ? j.clineVersion : undefined,
      ctx: j.ctx,
      cacheTypeK: typeof j.cacheTypeK === "string" ? j.cacheTypeK : undefined,
      cacheTypeV: typeof j.cacheTypeV === "string" ? j.cacheTypeV : undefined,
      baseMessages: j.baseMessages as BasePrefixMessage[],
      tools: j.tools ?? [],
      savedAt: Number(j.savedAt) || 0,
    };
  } catch {
    return null;
  }
}

/** Persist tools+system from a live request so READY can fake-call the same prefix. */
export function persistClientBasePayload(opts: {
  modelId: string;
  chatTemplate: string;
  clineVersion?: string;
  baseMessages: BasePrefixMessage[];
  tools: unknown;
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
}): { fingerprint: string; filename: string } {
  const fingerprint = basePrefixFingerprint({
    modelId: opts.modelId,
    chatTemplate: opts.chatTemplate,
    clineVersion: opts.clineVersion,
    tools: opts.tools,
    baseMessages: opts.baseMessages,
    ctx: opts.ctx,
    cacheTypeK: opts.cacheTypeK,
    cacheTypeV: opts.cacheTypeV,
  });
  const filename = baseCacheFilename(fingerprint);
  writeLastBasePayload({
    filename,
    fingerprint,
    modelId: opts.modelId,
    chatTemplate: opts.chatTemplate,
    clineVersion: opts.clineVersion,
    ctx: opts.ctx,
    cacheTypeK: opts.cacheTypeK,
    cacheTypeV: opts.cacheTypeV,
    baseMessages: opts.baseMessages,
    tools: opts.tools,
    savedAt: Date.now(),
  });
  return { fingerprint, filename };
}

/**
 * Qwen/Laguna jinja (tools path) needs a user turn. Base warm is system(+tools)
 * only - append an empty user so the template matches real OpenCode calls.
 */
export function ensureChatTemplateUserQuery(
  messages: BasePrefixMessage[],
): BasePrefixMessage[] {
  return ensureInferenceUserQuery(messages);
}

/** Drop the last user turn from an apply-template prompt (legacy helper). */
export function stripTrailingUserTurn(prompt: string): string {
  const markers = [
    "<|im_start|>user\n",
    "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>",
  ];
  let cut = -1;
  for (const m of markers) {
    const i = prompt.lastIndexOf(m);
    if (i > cut) cut = i;
  }
  if (cut < 0) return prompt;
  return prompt.slice(0, cut);
}

/**
 * Fake OpenCode-shaped chat call that fills slot KV with system+tools.
 * Same path as real inference so cache_prompt LCP works.
 */
export async function warmBasePrefixPromptOnly(opts: {
  llamaUrl: string;
  messages: BasePrefixMessage[];
  tools: unknown;
  slotId: number;
  signal?: AbortSignal;
  reasoningEffort?: string;
  toolChoice?: unknown;
  modelId?: string;
  /** When `vllm` + Laguna, omit tool_choice auto (reasoning stream). */
  runtimeKind?: string;
}): Promise<{
  promptTokens?: number;
  cachedTokens?: number;
  ok: boolean;
  error?: string;
  ms?: number;
}> {
  const t0 = Date.now();
  const messages = ensureChatTemplateUserQuery(opts.messages);
  const effort = opts.reasoningEffort || defaultReasoningEffort();
  try {
    const body: Record<string, unknown> = {
      messages: messages.map((m) => ({
        role: m.role,
        content: m.content,
      })),
      max_tokens: 0,
      stream: false,
      cache_prompt: true,
      id_slot: opts.slotId,
      temperature: 0,
      reasoning_effort: effort,
    };
    const { llamaReasoningBudgetFields } = await import("./runtime");
    const reasoningBudget = llamaReasoningBudgetFields({
      reasoningEffort: effort,
      modelId: opts.modelId,
    });
    if (reasoningBudget) Object.assign(body, reasoningBudget);
    const {
      attachToolsToUpstreamBody,
      scrubEmptyToolsFromUpstreamBody,
      toolChoiceForUpstream,
    } = await import("../../../shared/tool-calling/llama-schema");
    if (Array.isArray(opts.tools) && opts.tools.length > 0) {
      attachToolsToUpstreamBody(body, {
        tools: opts.tools,
        tool_choice: toolChoiceForUpstream({
          toolChoice:
            opts.toolChoice !== undefined ? opts.toolChoice : "auto",
          modelId: opts.modelId,
          runtimeKind: opts.runtimeKind,
        }),
      });
      body.parse_tool_calls = true;
    }
    scrubEmptyToolsFromUpstreamBody(body);
    const res = await fetch(`${opts.llamaUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: opts.signal ?? AbortSignal.timeout(300_000),
    });
    if (!res.ok) {
      const text = await res.text().catch(() => "");
      return {
        ok: false,
        error: `warm chat HTTP ${res.status}: ${text.slice(0, 200)}`,
        ms: Date.now() - t0,
      };
    }
    const json = (await res.json().catch(() => ({}))) as {
      usage?: {
        prompt_tokens?: number;
        prompt_tokens_details?: { cached_tokens?: number };
      };
      timings?: { prompt_n?: number; cache_n?: number };
    };
    return {
      ok: true,
      promptTokens:
        json.timings?.prompt_n ?? json.usage?.prompt_tokens ?? undefined,
      cachedTokens:
        json.timings?.cache_n ??
        json.usage?.prompt_tokens_details?.cached_tokens ??
        undefined,
      ms: Date.now() - t0,
    };
  } catch (err) {
    return {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      ms: Date.now() - t0,
    };
  }
}

/**
 * READY: one fake OpenCode call → shared slot KV. Awaited before accepting chats.
 */
export async function warmClientBaseAfterReady(opts: {
  llamaUrl: string;
  modelId: string;
  chatTemplate: string;
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
  slotId?: number;
  runtimeKind?: string;
}): Promise<void> {
  if (!basePrefixCacheEnabled() || !basePrefixWarmOnReadyEnabled()) return;
  clearHotBasePrefix();
  clearSlotConversationMarks();
  const slotId = opts.slotId ?? 0;

  const payload = readLastBasePayload();
  if (!payload || payload.modelId !== opts.modelId) {
    console.log(
      JSON.stringify({
        event: "base_prefix_ready_warm_skipped",
        reason: payload ? "model_mismatch" : "no_payload",
        tip: "No saved OpenCode tools base yet - first real chat captures it; next READY will warm.",
        loaded_model: opts.modelId,
        payload_model: payload?.modelId ?? null,
      }),
    );
    return;
  }

  console.log(
    JSON.stringify({
      event: "base_prefix_ready_warm_start",
      fingerprint: payload.fingerprint,
      model_id: opts.modelId,
      note: "fake_opencode_call_into_shared_slot",
      base_chars: payload.baseMessages.reduce(
        (n, m) => n + (m.content?.length || 0),
        0,
      ),
      tools_n: Array.isArray(payload.tools) ? payload.tools.length : 0,
    }),
  );

  const warm = await warmBasePrefixPromptOnly({
    llamaUrl: opts.llamaUrl,
    messages: payload.baseMessages,
    tools: payload.tools,
    slotId,
    modelId: opts.modelId,
    reasoningEffort: defaultReasoningEffort(),
    toolChoice: "auto",
    runtimeKind: opts.runtimeKind,
  });

  let hotFp = payload.fingerprint;
  if (warm.ok) {
    // Persist may recompute fp when chatTemplate/ctx differ from the file.
    const persisted = persistClientBasePayload({
      modelId: opts.modelId,
      chatTemplate: opts.chatTemplate || payload.chatTemplate,
      clineVersion: payload.clineVersion,
      baseMessages: payload.baseMessages,
      tools: payload.tools,
      ctx: opts.ctx ?? payload.ctx,
      cacheTypeK: opts.cacheTypeK ?? payload.cacheTypeK,
      cacheTypeV: opts.cacheTypeV ?? payload.cacheTypeV,
    });
    hotFp = persisted.fingerprint;
    hotBaseFingerprint = hotFp;
    hotBaseSlotId = slotId;
    slotTimeline.record({
      ts: Date.now(),
      slotId,
      requestType: "base_warm",
      promptTokens: warm.promptTokens ?? null,
      cacheAfter: warm.promptTokens ?? null,
      restoreBase: false,
      kvReason: classifyKvDrop({ warmed: true }),
      note: "READY fake OpenCode warm",
    });
  }

  console.log(
    JSON.stringify({
      event: "base_prefix_ready_warm_done",
      ok: warm.ok,
      fingerprint: hotFp,
      warmed: warm.ok,
      warm_tokens: warm.promptTokens ?? null,
      cached_tokens: warm.cachedTokens ?? null,
      warm_time_ms: warm.ms ?? null,
      error: warm.error || null,
    }),
  );
}

/**
 * Request path: if shared base is hot for this fingerprint, do nothing.
 * If cold (or tools/system changed), run the same fake call once.
 * Never restores `.bin` (that wiped READY warm and never LCP-matched chat).
 */
export async function ensureSharedBaseForInference(opts: {
  llamaUrl: string;
  modelId: string;
  chatTemplate: string;
  clineVersion?: string;
  baseMessages: BasePrefixMessage[];
  tools: unknown;
  slotId: number;
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
  signal?: AbortSignal;
  reasoningEffort?: string;
  toolChoice?: unknown;
  /** Compaction / new cache epoch - must re-warm even if fingerprint matches. */
  forceWarm?: boolean;
  runtimeKind?: string;
}): Promise<BaseCachePrepareResult> {
  const fp = basePrefixFingerprint({
    modelId: opts.modelId,
    chatTemplate: opts.chatTemplate,
    clineVersion: opts.clineVersion,
    tools: opts.tools,
    baseMessages: opts.baseMessages,
    ctx: opts.ctx,
    cacheTypeK: opts.cacheTypeK,
    cacheTypeV: opts.cacheTypeV,
  });
  const filename = baseCacheFilename(fp);
  persistClientBasePayload({
    modelId: opts.modelId,
    chatTemplate: opts.chatTemplate,
    clineVersion: opts.clineVersion,
    baseMessages: opts.baseMessages,
    tools: opts.tools,
    ctx: opts.ctx,
    cacheTypeK: opts.cacheTypeK,
    cacheTypeV: opts.cacheTypeV,
  });

  if (
    !opts.forceWarm &&
    isBasePrefixHot({ fingerprint: fp, slotId: opts.slotId })
  ) {
    console.log(
      JSON.stringify({
        event: "base_prefix_shared_hot",
        fingerprint: fp,
        slot_id: opts.slotId,
        note: "reuse READY fake-OpenCode KV",
      }),
    );
    return {
      baseCacheHit: true,
      restoredTokens: 0,
      restoreTimeMs: 0,
      warmed: false,
      warmTokens: 0,
      warmTimeMs: 0,
      fingerprint: fp,
      filename,
    };
  }

  console.log(
    JSON.stringify({
      event: "base_prefix_shared_warm_start",
      fingerprint: fp,
      slot_id: opts.slotId,
      force: opts.forceWarm === true,
      note: "shared slot cold or fingerprint changed - one fake OpenCode call",
    }),
  );

  const warm = await warmBasePrefixPromptOnly({
    llamaUrl: opts.llamaUrl,
    messages: opts.baseMessages,
    tools: opts.tools,
    slotId: opts.slotId,
    signal: opts.signal,
    reasoningEffort: opts.reasoningEffort || defaultReasoningEffort(),
    toolChoice: opts.toolChoice ?? "auto",
    modelId: opts.modelId,
    runtimeKind: opts.runtimeKind,
  });

  if (!warm.ok) {
    return {
      baseCacheHit: false,
      restoredTokens: 0,
      restoreTimeMs: 0,
      warmed: false,
      warmTokens: 0,
      warmTimeMs: warm.ms ?? 0,
      fingerprint: fp,
      filename,
      error: warm.error || "warm failed",
    };
  }

  hotBaseFingerprint = fp;
  hotBaseSlotId = opts.slotId;
  const cached = Math.max(0, Number(warm.cachedTokens) || 0);
  const alreadyHot = cached >= 64;

  console.log(
    JSON.stringify({
      event: "base_prefix_shared_warm_done",
      fingerprint: fp,
      slot_id: opts.slotId,
      cached_tokens: cached,
      prompt_tokens: warm.promptTokens ?? null,
      warm_time_ms: warm.ms ?? null,
      reused_existing: alreadyHot,
    }),
  );

  return {
    baseCacheHit: alreadyHot,
    restoredTokens: 0,
    restoreTimeMs: 0,
    warmed: !alreadyHot,
    warmTokens: warm.promptTokens ?? 0,
    warmTimeMs: warm.ms ?? 0,
    fingerprint: fp,
    filename,
  };
}

/** @deprecated use ensureSharedBaseForInference */
export async function prepareBasePrefixCache(opts: {
  llamaUrl: string;
  modelId: string;
  chatTemplate: string;
  clineVersion?: string;
  baseMessages: BasePrefixMessage[];
  tools: unknown;
  slotId: number;
  restoreBase?: boolean;
  forceRestore?: boolean;
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
  signal?: AbortSignal;
  reasoningEffort?: string;
  toolChoice?: unknown;
}): Promise<BaseCachePrepareResult> {
  if (opts.restoreBase === false) {
    const fp = basePrefixFingerprint({
      modelId: opts.modelId,
      chatTemplate: opts.chatTemplate,
      clineVersion: opts.clineVersion,
      tools: opts.tools,
      baseMessages: opts.baseMessages,
      ctx: opts.ctx,
      cacheTypeK: opts.cacheTypeK,
      cacheTypeV: opts.cacheTypeV,
    });
    return {
      baseCacheHit: false,
      restoredTokens: 0,
      restoreTimeMs: 0,
      warmed: false,
      warmTokens: 0,
      warmTimeMs: 0,
      fingerprint: fp,
      filename: baseCacheFilename(fp),
    };
  }
  return ensureSharedBaseForInference({
    ...opts,
    forceWarm: opts.forceRestore === true,
  });
}

export function estimateTtftImprovementMs(opts: {
  baseCacheHit: boolean;
  warmed: boolean;
  restoredTokens: number;
  restoreTimeMs: number;
  newlyEvaluatedTokens: number;
  promptMs?: number;
}): number | undefined {
  if (!opts.baseCacheHit || opts.warmed || opts.restoredTokens <= 0) {
    return undefined;
  }
  if (
    opts.promptMs != null &&
    opts.promptMs > 0 &&
    opts.newlyEvaluatedTokens > 0
  ) {
    const avoided = Math.round(
      opts.restoredTokens * (opts.promptMs / opts.newlyEvaluatedTokens),
    );
    return Math.max(0, avoided - Math.max(0, opts.restoreTimeMs));
  }
  if (opts.newlyEvaluatedTokens === 0) {
    const avoided = Math.round((opts.restoredTokens / 80) * 1000);
    return Math.max(0, avoided - Math.max(0, opts.restoreTimeMs));
  }
  return undefined;
}

/** @deprecated no-op - bin restore removed from the hot path. */
export async function autoRestoreBaseSlotOnBoot(_opts: {
  llamaUrl: string;
  modelId: string;
  slotId?: number;
}): Promise<void> {
  // intentionally empty
}

/** @deprecated unused - kept so older imports do not break. */
export async function saveLlamaSlot(
  _llamaUrl: string,
  _slotId: number,
  _filename: string,
): Promise<{ ok: boolean; nSaved?: number; saveMs?: number; error?: string }> {
  return { ok: false, error: "bin save disabled (chat warm only)" };
}

/** @deprecated unused - kept so older imports do not break. */
export async function restoreLlamaSlot(
  _llamaUrl: string,
  _slotId: number,
  _filename: string,
): Promise<{
  ok: boolean;
  nRestored?: number;
  restoreMs?: number;
  error?: string;
}> {
  return { ok: false, error: "bin restore disabled (chat warm only)" };
}
