import {
  actionsCodec,
  loadShardingWebRtc,
  shardingP2p,
  shardingPeer,
  shardingPolicy,
  shardingRelay,
  videoWorker,
} from "./extension-ports";
import {
  claimStageJob,
  extensionHelloFields,
  handleExtensionServerMessage,
  jobGateRefusal,
  runAgentStartHooks,
  runShutdownHooks,
  type StageJobResult,
  type WebRtcSignalPayload,
} from "./extensions";
import { loadPlatformExtensions } from "./platform-extensions";
import {
  cacheSaltField,
  callerScopeNoReuseLog,
  type CacheIsolationEngine,
  forgetSlotKvScope,
  isolateSlotForScope,
  engineCacheRequest,
  noteSlotKvScope,
  planSlotForScope,
  resolveJobCacheScope,
  sharedCallerMachine,
  slotKvScopeOf,
} from "./caller-cache-scope";
import { sendAgentFrame, setAgentTransport, type AgentOutboundFrame } from "./job-transport";
import {
  assertConnectedMode,
  connectedFailFastEnabled,
  EXIT_API_UNREACHABLE,
  EXIT_CREDENTIAL_REJECTED,
  isLocalMode,
  testEngineBin,
  testEngineUrl,
  testForceCaffeinate,
} from "./run-mode";
import { ownedEngineCount, stopOwnedEngines } from "./engine-process";
import { DEFAULT_API_HOST } from "./connect/defaults";
import { machineTokenOrEmpty, resolveMachineCredential } from "./machine-credential";
import {
  allocateMachineIdentity,
  cancelLlamaBusySlots,
  chatTemplateFingerprintKey,
  ensureHelperRuntime,
  ensureInferenceRuntime,
  ensureLeaderRuntime,
  listBusyLlamaSlots,
  llamaKvTypeFingerprint,
  llamaPresetRuntime,
  llamaCacheReuseRequestField,
  llamaReasoningBudgetFields,
  capReasoningBudgetFieldsForMaxTokens,
  dryFields,
  repetitionPenaltyFields,
  setLlamaSlotsApiEnabled,
  isLlamaSlotsApiEnabled,
  stripReasoningLeak,
  extractReasoningLeak,
  stripThinkTags,
  createThinkContentGate,
  sseReasoningDeltaText,
  resolveReasoningBudgetTokens,
  resolveCompletionMaxTokens,
  resolveReservedOutputTokens,
  shouldSendVllmThinkingTokenBudget,
  type ThinkContentEmit,
  withLagunaSafeSystem,
  MODEL_PRESETS,
  assertConfiguredModelSupported,
  listModelPresetAvailability,
  resolveModelPath,
  type ManagedRuntime,
  modelsCacheDir,
  startOwnedEngineAt,
} from "./runtime";
import { isVideoModel, videoEnabled } from "../../../shared/video-generation";
import { macMlxEnabled } from "../../../shared/mac-mlx";
import {
  formatLlamaCppBaseline,
  llamaCppRuntimeMeta,
} from "../../../shared/llama-cpp-baseline";
import {
  detectMachineCapabilities,
  isGpuServerRuntime,
  isGptOss120bVllmModel,
  isGptOssHarmonyVllmModel,
  gptOssKeepsReasoningOutOfContent,
  glm53SelfhostKeepsReasoningOutOfContent,
  deepseekV4SelfhostKeepsReasoningOutOfContent,
  isNemotronUltraSelfhostModel,
  nemotronUltraSelfhostKeepsReasoningOutOfContent,
  agentReasoningEffortForJob,
  selfhostSendsReasoningEffortOnly,
  splitsHarmonyMarkersFromContent,
  isMinimaxM27Model,
  isPi05Model,
  isQwen3OmniModel,
  isQwen35_122bA10bModel,
  llamaSlotsApiSupported,
  logRuntimeSelection,
  selectInferenceRuntime,
  shouldPreferFullRole,
  type InferenceRuntimeKind,
} from "./capabilities";
import { createHarmonyContentSplitter } from "./harmony-content";
import {
  resolveSidecarPlacement,
  sidecarPlacementEnv,
  sidecarReasoningEnv,
} from "./sidecar-placement";
import {
  killProcessTree,
  sweepInferPoolInference,
} from "../../../shared/process-kill";
import { keepLlamaEnabled } from "./keep-llama";
import {
  basePrefixCacheEnabled,
  clearHotBasePrefix,
  clearSlotConversationMarks,
  ensureSharedBaseForInference,
  estimateTtftImprovementMs,
  isBasePrefixHot,
  markSlotHasConversation,
  persistClientBasePayload,
  setBasePrefixRuntimeKind,
  warmClientBaseAfterReady,
} from "./base-prefix-cache";
import { resolveMaxModelLen } from "./runtimes/vllm";
import {
  attachSglangQwen35ThinkingBudgetFields,
  shouldSendSglangThinkingBudget,
} from "./runtimes/sglang-thinking-budget";
import {
  attachSglangRequestRid,
  cancelSglangJob,
  sglangRidForJob,
} from "./runtimes/sglang-abort";
import {
  acquireSglangGpuLane,
  releaseSglangGpuLane,
  sglangGpuLaneHolder,
  sglangGpuLaneOccupied,
  startSglangGpuLaneWatchdog,
  touchSglangGpuLaneActivity,
} from "./runtimes/sglang-gpu-lane";
import {
  releaseInferenceLane,
  reserveInferenceLane,
} from "./inference-lane";
import {
  beginSlotLease,
  finishSlotRequest,
  inferenceCapacityCount,
  noteCacheHit,
  noteSafeCapacity,
  releaseSlotLease,
  requestKindFromJob,
  localRequestKindFromJob,
  requestKindFromSession,
  reusePct,
  mainSlotFilename,
  scheduleSlot,
  SLOT_WAIT_SESSION,
  slotCapacityError,
  slotOwner,
  slotSchedulerMetrics,
  withMainSlotPreserved,
  type SlotSnapshot,
} from "./slot-kv-guard";
import {
  buildSharedPrefixKvMetrics,
  restoreSharedPrefixIfAny,
  saveSharedPrefixKv,
  sharedPrefixKvEnabled,
  sharedPrefixKvLogFields,
  sharedPrefixRuntimeKey,
  type SharedPrefixKvMetrics,
} from "./shared-prefix-kv";
import {
  basePrefixFingerprint,
  splitBasePrefix,
} from "../../../shared/base-prefix";
import {
  bindManthanDebugJob,
  manthanDebugRequested,
  releaseManthanDebugJob,
  restrictManthanDebugJob,
  captureSlotCacheInventory,
  ensureManthanDebugDir,
  manthanDebugEnabled,
  openManthanDebugSession,
  recordClassifierDebugSummary,
  recordMainAfterClassifierDebugSummary,
  unbindManthanDebugJob,
  currentManthanDebugJobId,
  writeManthanDebugArtifact,
  type ManthanDebugSession,
} from "./debug-dump";
import { outputRoomAfterOverflow } from "./context-overflow-room";
import {
  extractClaudeTransientClientState,
  scrubClaudeTransientFromTranscript,
} from "../../../shared/claude-transient-client-state";
import {
  extractNoTransient,
  pinSystemWithTransientState,
} from "../../../shared/transient-client-state";
import { ensureInferenceUserQuery } from "../../../shared/ensure-inference-user-query";
import {
  classifyKvDrop,
  slotTimeline,
} from "./slot-timeline";
import { resolvePrefillProgress } from "./prefill-progress";
import {
  serializeStageMarks,
  StageMarks,
} from "../../../shared/request-stage-markers";
import {
  diagnosePromptLcp,
  promptLcpLogFields,
  renderPromptBytes,
} from "../../../shared/prompt-lcp";
import {
  detectClaudeSeverityConstraint,
  parseClassifierSeverity,
} from "../../../shared/claude-classifier-constraint";
import { friendlyError } from "./friendly-error";
import { normalizeChatForInference } from "./openai-messages";
import {
  accumulateToolCallDeltas,
  extractToolCallsFromText,
  stripAssistantMessageWrappers,
  toolCallsToDeltas,
  type OpenAIToolCall,
  type OpenAIToolCallDelta,
} from "../../../shared/openai-tools";
import { ensureToolCallIds } from "../../../shared/ensure-tool-call-ids";
import { reshapeMessagesForMinimaxChatTemplate } from "../../../shared/minimax-chat-template-messages";
import {
  isNemotronCascadeTemplateModel,
  nemotronCallInsideThink,
  reshapeMessagesForNemotronCascadeTemplate,
} from "../../../shared/nemotron-chat-template-messages";
import { nemotronUltraSelfhostTemplateKwargs } from "../../../shared/model-capabilities";
import {
  isOmniAudioContentDelta,
  OMNI_TEXT_ONLY_MODALITIES,
  stripLeakedOmniAudioFromText,
  stripMultimodalContentParts,
} from "../../../shared/strip-multimodal-messages";
import { mediaKindOf, wireContent } from "../../../shared/media-content";
import { modelAcceptsInput } from "../../../shared/model-modalities";
import { isLongLaunchContext } from "../../../shared/worker-context";
import {
  buildToolCallingContext,
  createToolStreamAdapter,
  finalizeModelToolOutput,
  attachToolsToUpstreamBody,
  looksLikeToolAvoidanceProse,
  requestHasMutationTools,
  planToolAvoidanceRetry,
  appendNudgeToLastUserMessage,
  selectModelToolAdapter,
  scrubEmptyToolsFromUpstreamBody,
  stripNorthReasoningMarkers,
  toolChoiceForUpstream,
  toolsForUpstreamRequest,
  type ToolCallObservability,
} from "../../../shared/tool-calling";
import { isLocalhostHost, tcpReachable } from "./net-probe";
import { shardedModelId } from "./shard-role";
import { getMachineSpecs } from "./specs";
import { MAC_CATALOG } from "../../../shared/mac-catalog";
import { installThisMacGpuBudgetProvider, macHardwareWireFacts, recordMeasuredDecode, setMacBuildScanSource } from "./mac-hardware";
import { setMetalGpuBudgetProvider } from "../../../shared/metal-memory-plan";
import { connect as tcpConnect } from "node:net";
import { randomUUID } from "node:crypto";
import {
  apiUsesTls,
  resolveApiWsUrl as resolveApiWsUrlFromEnv,
} from "../../../shared/net-url";
import { isCaffeinateWrapper, keepMacAwake } from "./caffeinate";
import { purgeMacMemory } from "./purge-mac";
import { engineDebug, engineStopLine, installQuietConsole, plainEngineWording } from "./quiet-console";
import {
  failEnterpriseUx,
  setUxStage,
  startEnterpriseUx,
  teardownEnterpriseUx,
  uxEverAuthenticated,
  uxJobDelta,
  uxJobFinished,
  uxJobProgress,
  uxJobStarted,
  uxJobUpdateSlots,
  uxSetCapacity,
  uxSetLink,
  nextApiHostProbe,
} from "./enterprise-ux";
import { installIdentityHelloFields } from "./install-identity";
import { agentVersionHelloFields } from "./agent-version";

// Optional features come from the build's extensions (see extensions.ts). The open runtime has
// none: these are then the "off" implementations and this machine always serves alone.
loadPlatformExtensions();
const {
  abortHelperRpcBridges,
  bridgeHelperRpcConnect,
  detachHelperRelayKeepGgml,
  ensureLeaderP2POrRelayProxy,
  ensureLeaderRelayProxy,
  armHybridUpgrade,
  getHelperReconnectCount,
  getHelperRpcPath,
  getHelperRpcTransport,
  listHelperRpcTransports,
  helperIsDirectGgml,
  helperUsesMeteredProxy,
  hasHelperRelaySplice,
  hybridRpcMode,
  parkHelperGgmlForHybrid,
  resolveRpcWsUrlPreferLocal,
  rpcMode,
  rpcTransportLabel,
  stopAllLeaderRelayProxies,
  stopLeaderRelayProxy,
  upgradeLeaderRelayToWebRtc,
  clearRemoteHelperShipBytes,
  noteRemoteHelperShipBytes,
  getRelayProgress,
  getRemoteHelperShipProgress,
} = shardingRelay();
const { dialP2PCandidates, pipeSockets, getLanShimUpBytes } = shardingP2p();
const { sanitizeShardAttachPeers, sanitizeWebRtcSignal } = shardingPolicy();
const { allowLocalPeer, ensureTailscaleAlive, resolveShardRole } = shardingPeer();
const { pi05ActionsFromResponse, pi05ActionsRequest } = actionsCodec();
const { ensureVideoWorkerRuntime, handleVideoServerMessage, videoJobInFlight } = videoWorker();

function resolveApiUrl(): string {
  return resolveApiWsUrlFromEnv();
}

const API_URL = resolveApiUrl();
// No default credential. main() refuses to start without one (see machine-credential.ts).
const MACHINE_TOKEN = machineTokenOrEmpty();
const identity = allocateMachineIdentity();
const MACHINE_ID = identity.id;
const MACHINE_NAME = identity.name;
const MOCK_INFERENCE = process.env.MOCK_INFERENCE === "1";
const HEARTBEAT_MS = Number(process.env.HEARTBEAT_MS || 5000);
/** Configured at process start; `auto` waits for API `shard_role`. */
const CONFIGURED_ROLE = resolveShardRole();
/** Active runtime role (mutates when API elects). */
let SHARD_ROLE: "full" | "helper" | "leader" | "auto" = CONFIGURED_ROLE;
const AUTO_MANAGED = CONFIGURED_ROLE === "auto";

/** MODEL=… | path/to.gguf | https://…gguf - default Laguna XS 2.1 (Kilo/coding). */
const MODEL =
  process.env.MODEL?.trim() ||
  process.env.MODEL_ID?.trim() ||
  (/^(1|true|yes|on)$/i.test(process.env.MANTHAN_LOCAL || "") ||
  (process.env.MANTHAN_ENV || "").toLowerCase() === "local"
    ? "qwen1.5b"
    : "laguna-xs-2.1");

type ChatTurn = {
  role: string;
  content: string;
  tool_calls?: OpenAIToolCall[];
  tool_call_id?: string;
  name?: string;
  /** Prior thinking - forwarded to llama for North tool follow-ups. */
  reasoning_content?: string;
  /** Images/files with this message (shared/media-content.ts); sent only to a model that reads them. */
  content_parts?: unknown[];
};

type ServerMessage =
  | { type: "ok" }
  | {
      type: "vla_actions";
      requestId: string;
      images?: unknown;
      state?: unknown;
      instruction?: string;
    }
  | { type: "error"; error: string }
  | {
      type: "job";
      job: {
        id: string;
        messages: ChatTurn[];
        tools?: unknown;
        tool_choice?: unknown;
        parallel_tool_calls?: boolean;
        temperature?: number;
        max_tokens?: number;
        reasoning_effort?: string;
        skip_tool_avoidance?: boolean;
        stop?: string | string[];
        /** OpenAI `response_format`; the runtime constrains decoding to it. */
        response_format?: unknown;
        session_id?: string;
        helperMachineId?: string;
        assigned_at?: number;
        /** Audit P2: false = a colleague's request on this shared machine. */
        requester_is_machine_owner?: boolean;
        /** Opaque caller cache scope (`cs1:<32 hex>`); KV is reused only within it (caller-cache-scope.ts). */
        caller_scope?: string;
        preferred_slot_id?: number;
        /** Restore shared Cline base-prefix KV (new session / affinity miss). */
        restore_base_prefix?: boolean;
        session_affinity_hit?: boolean;
        cline_version?: string;
      };
    }
  | {
      type: "shard_role";
      role: "leader" | "helper";
      modelFamily: string;
    }
  | {
      type: "shard_attach";
      modelFamily: string;
      helperMachineId: string;
      peerHost: string;
      peerPort: number;
      peers?: Array<{
        machineId: string;
        peerHost: string;
        peerPort: number;
        relay?: boolean;
        candidates?: Array<{ host: string; port: number; kind?: string }>;
      }>;
      tensorSplit?: string;
      /** Cluster generation - ignore stale shard_detach with a different gen. */
      generation?: number;
    }
  | {
      type: "rpc_connect";
      connId: string;
      leaderMachineId: string;
    }
  | {
      type: "p2p_dial";
      connId: string;
      leaderMachineId: string;
      candidates: Array<{ host: string; port: number; kind?: string }>;
    }
  | {
      type: "webrtc_signal";
      fromMachineId?: string;
      connId: string;
      payload: WebRtcSignalPayload;
    }
  | {
      type: "shard_detach";
      reason?: string;
      helperMachineId?: string;
      generation?: number;
    }
  | { type: "job_cancel"; jobId: string }
  | {
      type: "video_job";
      uploadNonce?: string;
      job?: Record<string, unknown>;
    }
  | { type: "video_cancel"; jobId?: string }
  | {
      /** API forwards helper LAN-shim / tunnel byte counts during Direct load. */
      type: "helper_rpc_progress";
      helperId: string;
      upBytes: number;
      downBytes?: number;
    }
  | {
      type: "realtime_bridge_open";
      sessionId: string;
      modelId: string;
    }
  | {
      type: "realtime_bridge_up";
      sessionId: string;
      data: string;
    }
  | {
      type: "realtime_bridge_close";
      sessionId: string;
    };

let modelId = MODEL;
let modelFamily = MODEL.replace(/-sharded$/i, "");
type AttachPeer = {
  machineId: string;
  peerHost: string;
  peerPort: number;
  relay?: boolean;
  candidates?: Array<{ host: string; port: number; kind?: string }>;
};

let llamaUrl = process.env.LLAMA_URL || "http://127.0.0.1:8080";

/** Local vLLM-Omni /v1/realtime bridges keyed by Manthan sessionId. */
const omniRealtimeBridges = new Map<
  string,
  { ws: WebSocket; modelId: string; pending: string[] }
>();

function omniRealtimeWsUrl(httpBase: string): string {
  const raw = httpBase.trim() || "http://127.0.0.1:8080";
  const u = new URL(raw.includes("://") ? raw : `http://${raw}`);
  u.protocol = u.protocol === "https:" ? "wss:" : "ws:";
  let path = u.pathname.replace(/\/$/, "") || "";
  if (!path.endsWith("/v1")) {
    path = `${path}/v1`.replace(/\/+/g, "/");
  }
  u.pathname = `${path}/realtime`;
  u.search = "";
  u.hash = "";
  return u.toString();
}

function openOmniRealtimeBridge(sessionId: string, modelId: string): void {
  if (omniRealtimeBridges.has(sessionId)) return;
  if (runtimeKind === "llamacpp" || runtime?.runtimeKind === "llamacpp") {
    send({
      type: "realtime_bridge_error",
      sessionId,
      error: "realtime_requires_g4_omni",
    });
    return;
  }
  const url = omniRealtimeWsUrl(llamaUrl);
  let ws: WebSocket;
  try {
    ws = new WebSocket(url);
  } catch (err) {
    send({
      type: "realtime_bridge_error",
      sessionId,
      error: err instanceof Error ? err.message : String(err),
    });
    return;
  }
  const entry = { ws, modelId, pending: [] as string[] };
  omniRealtimeBridges.set(sessionId, entry);
  ws.addEventListener("open", () => {
    send({ type: "realtime_bridge_ready", sessionId });
    for (const data of entry.pending) {
      try {
        ws.send(data);
      } catch {
        // ignore
      }
    }
    entry.pending.length = 0;
  });
  ws.addEventListener("message", (ev) => {
    const data =
      typeof ev.data === "string"
        ? ev.data
        : Buffer.isBuffer(ev.data)
          ? ev.data.toString("utf8")
          : String(ev.data);
    send({ type: "realtime_bridge_down", sessionId, data });
  });
  ws.addEventListener("close", () => {
    omniRealtimeBridges.delete(sessionId);
    send({ type: "realtime_bridge_closed", sessionId });
  });
  ws.addEventListener("error", () => {
    // close event follows
  });
}

function forwardOmniRealtimeUp(sessionId: string, data: string): void {
  const b = omniRealtimeBridges.get(sessionId);
  if (!b) return;
  if (b.ws.readyState !== WebSocket.OPEN) {
    if (b.pending.length < 64) b.pending.push(data);
    return;
  }
  try {
    b.ws.send(data);
  } catch {
    // ignore
  }
}

function closeOmniRealtimeBridge(sessionId: string): void {
  const b = omniRealtimeBridges.get(sessionId);
  if (!b) return;
  omniRealtimeBridges.delete(sessionId);
  try {
    b.ws.close();
  } catch {
    // ignore
  }
}

let shardReady = SHARD_ROLE !== "leader" && SHARD_ROLE !== "auto";
/** Matches API shard_attach.generation - guards against stale detach. */
let shardGeneration = 0;
let peerHost: string | undefined;
let peerPort: number | undefined;
let p2pCandidates: Array<{ host: string; port: number; kind?: string }> = [];
/** In-flight chat jobs (up to maxSlots). */
const activeJobIds = new Set<string>();
/**
 * Same-session requests waiting for their own slot to finish.
 * They are not running inference, so they do not consume a worker slot.
 */
const sessionWaitJobIds = new Set<string>();
/**
 * Jobs that have claimed the parallel=1 slot but are not yet in activeJobIds
 * (entered handleJob, about to supersede orphans). Cancels for other jobs must
 * not touch slot 0 while a claimant exists.
 */
const pendingSlotOwners = new Set<string>();
/** Which job currently holds each inference slot lock. */
const slotOwners = new Map<
  number,
  { jobId: string; sessionId?: string; startedAt: number }
>();
/** AbortControllers for in-flight llama fetches (Stop button). */
const jobAbortControllers = new Map<string, AbortController>();
/**
 * Jobs cancelled before handleJob registered an AbortController (Stop race).
 * handleJob must no-op / fail immediately if the id is in this set.
 */
const cancelledJobIds = new Set<string>();
/**
 * client/API job_id → llama slot/task mapping for scoped cancel.
 * Retries create a new AbortController + new mapping entry.
 */
type JobLlamaMapping = {
  jobId: string;
  llamaTaskId?: string;
  slotIds: number[];
  startedAt: number;
  cancelSentAt?: number;
  cancelAckAt?: number;
  stoppedAt?: number;
};
const jobLlamaTasks = new Map<string, JobLlamaMapping>();

function rememberJobLlamaTask(
  jobId: string,
  patch: Partial<Omit<JobLlamaMapping, "jobId" | "startedAt" | "slotIds">> & {
    slotIds?: number[];
  },
) {
  const prev = jobLlamaTasks.get(jobId) || {
    jobId,
    slotIds: [],
    startedAt: Date.now(),
  };
  const next: JobLlamaMapping = {
    ...prev,
    ...patch,
    slotIds:
      patch.slotIds && patch.slotIds.length > 0
        ? [...new Set([...prev.slotIds, ...patch.slotIds])]
        : prev.slotIds,
  };
  jobLlamaTasks.set(jobId, next);
  return next;
}

async function cancelJobLlama(
  jobId: string,
  reason: string,
): Promise<void> {
  const mapping = jobLlamaTasks.get(jobId);
  const isSglang =
    runtime?.runtimeKind === "sglang" || runtimeKind === "sglang";

  if (isSglang) {
    const rid = mapping?.llamaTaskId || sglangRidForJob(jobId);
    rememberJobLlamaTask(jobId, { llamaTaskId: rid, cancelSentAt: Date.now() });
    // Abort SGLang endpoints BEFORE the HTTP stream teardown (caller should
    // await this before ac.abort). On 0.5.18, rid-only abort no-ops after
    // stream close; abort_all still reaches the scheduler.
    const result = await cancelSglangJob(llamaUrl, rid);
    const ackAt = Date.now();
    rememberJobLlamaTask(jobId, {
      cancelAckAt: ackAt,
      stoppedAt: result.ridOk || result.allOk ? ackAt : mapping?.stoppedAt,
    });
    console.log(
      JSON.stringify({
        event: "sglang_abort_sent",
        job_id: jobId,
        rid,
        reason,
        ok: result.ridOk,
        http_status: result.ridStatus ?? null,
        abort_all_ok: result.allOk,
      }),
    );
    return;
  }

  // Prefer mapped slots; if cancel races mapping, force slot 0 when parallel=1.
  let slotIds = mapping?.slotIds?.length ? mapping.slotIds : undefined;
  if (!slotIds?.length) {
    const parallel = Number(process.env.LLAMA_PARALLEL || "1") || 1;
    const successors = [
      ...activeJobIds,
      ...pendingSlotOwners,
    ].filter((id) => id !== jobId);
    // Unmapped cancel + another active/pending job: do not touch slot 0 -
    // the successor owns it (warm/infer). Hitting it races and drops cache.
    if (parallel <= 1 && successors.length > 0) {
      console.log(
        JSON.stringify({
          event: "upstream_cancel_skipped_slot",
          job_id: jobId,
          reason,
          active_other: successors,
          note: "successor_owns_parallel1_slot",
        }),
      );
      return;
    }
    if (parallel <= 1) slotIds = [0];
  }
  console.log(
    JSON.stringify({
      event: "upstream_cancel_sent",
      job_id: jobId,
      llama_task_id: mapping?.llamaTaskId ?? null,
      slot_ids: slotIds ?? null,
      reason,
    }),
  );
  rememberJobLlamaTask(jobId, { cancelSentAt: Date.now() });
  const result = await cancelLlamaBusySlots(
    llamaUrl,
    reason,
    slotIds,
  );
  const ackAt = Date.now();
  rememberJobLlamaTask(jobId, {
    cancelAckAt: ackAt,
    stoppedAt: result.cancelled > 0 ? ackAt : mapping?.stoppedAt,
  });
  const { getCancelKvCounters } = await import(
    "../../../shared/session-cache-telemetry"
  );
  const cancelKv = getCancelKvCounters();
  console.log(
    JSON.stringify({
      event: "upstream_cancel_acknowledged",
      job_id: jobId,
      llama_task_id: mapping?.llamaTaskId ?? null,
      acknowledged_slots: result.acknowledged,
      preserved_slots: result.preserved ?? [],
      failed_slots: result.failed,
      cancel_erased_kv: cancelKv.cancel_erased_kv,
      cancel_preserved_kv: cancelKv.cancel_preserved_kv,
      model_processing_stopped_ms:
        mapping?.startedAt != null ? ackAt - mapping.startedAt : null,
    }),
  );
}

/** Abort every in-flight chat and ask llama to drop busy slots. */
function abortAllInflightJobs(reason: string) {
  const n = jobAbortControllers.size;
  if (n === 0) {
    void cancelLlamaBusySlots(llamaUrl, reason);
    return;
  }
  console.warn(`[cancel] aborting ${n} in-flight job(s) - ${reason}`);
  const ids = [...jobAbortControllers.keys()];
  for (const jobId of ids) {
    const ac = jobAbortControllers.get(jobId);
    try {
      console.log(
        JSON.stringify({
          event: "abort_controller_triggered",
          job_id: jobId,
          reason,
        }),
      );
      // Tell API immediately so the client is not left waiting / requeued.
      send({
        type: "job_failed",
        jobId,
        error: "Generation stopped.",
      });
    } catch {
      // ignore
    }
    console.log(`[job ${jobId}] abort (${reason})`);
    // Abort SGLang (or llama slots) before tearing down the HTTP fetch.
    void (async () => {
      await cancelJobLlama(jobId, reason);
      try {
        ac?.abort();
      } catch {
        // ignore
      }
    })();
  }
}

// Build extensions start here (for example a serve-authorization check). None are registered in
// the open runtime; an extension that is registered stays inert unless its own env turns it on.
runAgentStartHooks({ abortAllInflightJobs });

/** Updated when llama starts; until then, optimistic estimate. */
let maxSlots = (() => {
  const env = process.env.LLAMA_PARALLEL?.trim();
  if (env && Number(env) >= 1) return Math.floor(Number(env));
  return 4;
})();
let socket: WebSocket | null = null;
let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
let apiProbeMisses = 0;
let apiProbeInFlight = false;
let shipProgressTimer: ReturnType<typeof setInterval> | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
/** Critical msgs (job_result / job_failed) if WS dropped mid-inference. */
const pendingControlPlane: unknown[] = [];
const PENDING_CONTROL_MAX = 32;
/**
 * Delay aborting in-flight jobs after control-plane WS close.
 * API already keeps shard runtime for DISCONNECT_GRACE_MS (~8s); we wait longer
 * so a Mumbai flap / reconnect does not kill a multi-minute RPC prefill.
 * Stale close from a replaced socket must never abort (see connect()).
 */
const WS_CLOSE_JOB_ABORT_GRACE_MS = Math.max(
  5_000,
  Number(process.env.MANTHAN_WS_CLOSE_JOB_ABORT_GRACE_MS || 45_000) || 45_000,
);
let wsCloseAbortTimer: ReturnType<typeof setTimeout> | null = null;

function clearWsCloseAbortTimer() {
  if (wsCloseAbortTimer) {
    clearTimeout(wsCloseAbortTimer);
    wsCloseAbortTimer = null;
  }
}
let runtime: ManagedRuntime | null = null;
/** Selected / active inference backend for hello + role decisions. */
let runtimeKind: InferenceRuntimeKind = "llamacpp";

function applyRuntimeKind(kind: InferenceRuntimeKind): void {
  runtimeKind = kind;
  // vLLM has no llama.cpp `/slots` - health is `/health` + `/v1/models` only.
  setLlamaSlotsApiEnabled(llamaSlotsApiSupported(kind));
  setBasePrefixRuntimeKind(kind);
}

function syncSglangGpuWatchdog(): void {
  if (isAgentSglangRuntime() && llamaUrl.trim()) {
    startSglangGpuLaneWatchdog(llamaUrl);
  }
}
let startingLeader = false;
/** Peer set key for the in-flight bind (ignore attach flicker for same helpers). */
let bindingPeerKey: string | undefined;
/** Peers currently being bound - used to detect mid-ship expand. */
let bindingPeerObjs: AttachPeer[] | undefined;
/** Set when a larger helper set arrives mid-load - abort current llama ship. */
let bindAbortExpand = false;
let boundRpcPeers: string | undefined;
let boundTensorSplit: string | undefined;
let lastAttach:
  | { peerObjs: AttachPeer[]; tensorSplit?: string }
  | undefined;
let rebindTimer: ReturnType<typeof setTimeout> | null = null;
let lastTailscaleRecoverAt = 0;
let lastRpcRecoverAt = 0;
let recoveringHelper = false;
let applyingRole = false;
let lastIgnoredRoleAt = 0;
/** One helper dial-out bridge at a time - duplicates Accept/Close ggml. */
let helperDialOutBusy = false;
/** Tear down in-flight helper→leader P2P bridge (ggml single-client). */
let helperDialOutAbort: (() => void) | null = null;
let pendingAttach:
  | { peerObjs: AttachPeer[]; tensorSplit?: string }
  | undefined;
/** Attach arrived before/during role apply - run after becoming leader. */
let pendingRoleAttach:
  | { peerObjs: AttachPeer[]; tensorSplit?: string }
  | undefined;

function specsFields() {
  const s = getMachineSpecs();
  return {
    ramTotalGb: s.ramTotalGb,
    ramFreeGb: s.ramFreeGb,
    /** Usable chat context per slot - advertised on /v1/models for Kilo/Cline/OpenCode. */
    contextN: codingCtxTokens(),
    maxOutputTokens: maxOutputTokens(),
    /** Optional Mac facts (chip, GPU budget, pressure, builds). undefined off macOS. */
    macHardware: macHardwareWireFacts(),
  };
}

function runtimeCapabilityFields() {
  try {
    const caps = detectMachineCapabilities();
    const primary = caps.gpus[0];
    const kind = runtime?.runtimeKind || runtimeKind;
    return {
      runtimeKind: kind,
      ...(kind === "llamacpp"
        ? {
            llamaCpp: llamaCppRuntimeMeta(),
            llamaPreset: llamaPresetRuntime(modelId),
          }
        : {}),
      gpu: {
        vendor: caps.nvidiaVisible
          ? ("nvidia" as const)
          : caps.metalAvailable
            ? ("apple" as const)
            : ("none" as const),
        name: primary?.name,
        vramGb: caps.vramMaxGb || undefined,
        count: caps.gpus.length || undefined,
      },
    };
  } catch {
    return {
      runtimeKind: runtime?.runtimeKind || runtimeKind,
    };
  }
}

function isAgentSglangRuntime(): boolean {
  return runtime?.runtimeKind === "sglang" || runtimeKind === "sglang";
}

/**
 * Runtimes that batch concurrent requests themselves, so the agent must not
 * serialize them. SGLang is excluded deliberately: it has its own exclusive
 * GPU lane (see sglang-gpu-lane.ts) and running two jobs through it is a
 * separate decision from this one.
 */
function isAgentVllmRuntime(): boolean {
  if (isAgentSglangRuntime()) return false;
  return isGpuServerRuntime(runtimeKind) || isGpuServerRuntime(runtime?.runtimeKind);
}

function activeJobCount() {
  const laneHolder = sglangGpuLaneHolder();
  const laneExtra =
    sglangGpuLaneOccupied() &&
    laneHolder &&
    !activeJobIds.has(laneHolder)
      ? 1
      : 0;
  return inferenceCapacityCount(activeJobIds, sessionWaitJobIds) + laneExtra;
}

/** Jobs that are aborting (cancel/supersede) - still in activeJobIds until finally. */
function nonAbortedActiveJobCount() {
  let n = 0;
  for (const id of activeJobIds) {
    if (sessionWaitJobIds.has(id)) continue;
    const ac = jobAbortControllers.get(id);
    if (ac?.signal.aborted) continue;
    n += 1;
  }
  return n;
}

function atJobCapacity() {
  return activeJobCount() >= maxSlots;
}

function atHardJobCapacity() {
  // Prefer non-aborted count so a superseding turn can wait out cancel unwind
  // instead of hard-failing while the prior job is already aborting.
  return nonAbortedActiveJobCount() >= maxSlots;
}

async function waitForCapacity(
  timeoutMs = 2_000,
  pollMs = 50,
): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!atJobCapacity()) return true;
    // Only aborted jobs remain - give finally/cancel a moment to clear.
    if (!atHardJobCapacity()) {
      await new Promise((r) => setTimeout(r, pollMs));
      continue;
    }
    return false;
  }
  return !atJobCapacity();
}

function slotFields() {
  const owners = [...slotOwners.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([slotId, o]) => ({
      slotId,
      jobId: o.jobId,
      sessionId: o.sessionId,
      startedAt: o.startedAt,
    }));
  return {
    maxSlots,
    activeJobs: activeJobCount(),
    slotOwners: owners,
    slotMetrics: slotSchedulerMetrics(),
    ...rpcTransportFields(),
  };
}

function publishSlots() {
  send({
    type: "heartbeat",
    status: heartbeatStatus(),
    modelId,
    shardReady,
    ...slotFields(),
    ...specsFields(),
  });
}

/** Stage jobs skip the chat slot lock, so the cluster page never saw them. */
function showStageSlot(jobId: string, sessionId?: string): number {
  const used = new Set(slotOwners.keys());
  let slot = 0;
  while (used.has(slot)) slot += 1;
  slotOwners.set(slot, { jobId, sessionId, startedAt: Date.now() });
  publishSlots();
  return slot;
}

function hideStageSlot(slot: number, jobId: string) {
  if (slotOwners.get(slot)?.jobId === jobId) slotOwners.delete(slot);
  publishSlots();
}

/** Same worker panel a normal chat uses. Stage jobs return before that path. */
function beginStageJob(jobId: string, sessionId?: string): { slot: number; startedAt: number } {
  const slot = showStageSlot(jobId, sessionId);
  uxJobStarted({
    jobId,
    busy: activeJobCount(),
    maxSlots: effectiveParallelSlots(),
    slotIds: [slot],
  });
  return { slot, startedAt: Date.now() };
}

function endStageJob(
  jobId: string,
  shown: { slot: number; startedAt: number },
  ok: boolean,
  usage?: { tokensIn?: number; tokensOut?: number },
): void {
  hideStageSlot(shown.slot, jobId);
  uxJobFinished({
    jobId,
    ok,
    busy: activeJobCount(),
    maxSlots: effectiveParallelSlots(),
    elapsedMs: Date.now() - shown.startedAt,
    promptTokens: usage?.tokensIn,
    outputTokens: usage?.tokensOut,
    slotIds: [shown.slot],
  });
}

/** Leader → API: which RPC transport each paired helper actually uses. */
function rpcTransportFields(): {
  rpcTransports?: Array<{
    helperId: string;
    transport: string;
    label: string;
  }>;
} {
  if (SHARD_ROLE !== "leader" || !lastAttach?.peerObjs?.length) return {};
  const rows = listHelperRpcTransports(
    lastAttach.peerObjs.map((p) => p.machineId),
  );
  return { rpcTransports: rows };
}

function setMaxSlots(
  n: number,
  kvBytesPerSlot?: number,
  plan?: { requested: number | null; safe: number },
) {
  maxSlots = Math.max(1, Math.floor(n));
  noteSafeCapacity({
    slots: plan?.safe ?? maxSlots,
    kvBytesPerSlot,
    requestedSlots: plan?.requested ?? null,
    effectiveSlots: maxSlots,
  });
}

function slotPlanOf(runtime: {
  parallelSlots: number;
  requestedParallelSlots?: number | null;
  safeParallelSlots?: number;
}): { requested: number | null; safe: number } {
  return {
    requested: runtime.requestedParallelSlots ?? null,
    safe: runtime.safeParallelSlots ?? runtime.parallelSlots,
  };
}

/**
 * Slots this runtime actually has, not what LLAMA_PARALLEL asks for.
 *
 * The env knob partitions llama.cpp's fixed `-c`, and the shared `.env` sets it
 * to 1 so one conversation keeps its KV warm on a Mac. SGLang and vLLM report
 * their own count through `setMaxSlots`, and reading the env instead makes a
 * multi-slot GPU worker behave as if it were single-slot.
 */
function effectiveParallelSlots(): number {
  return maxSlots;
}

function heartbeatStatus(): "idle" | "busy" {
  return activeJobCount() > 0 ? "busy" : "idle";
}

/** Consecutive HELLO/134 bind failures - drives auto-recovery backoff. */
let consecutiveRpcBindFails = 0;

function scheduleLeaderRebind(delayMs?: number) {
  if (SHARD_ROLE !== "leader") return;
  if (rebindTimer) clearTimeout(rebindTimer);
  const delay =
    delayMs ??
    Math.min(60_000, Math.round(8_000 * Math.pow(1.6, consecutiveRpcBindFails)));
  rebindTimer = setTimeout(() => {
    rebindTimer = null;
    if (shardReady || startingLeader || activeJobCount() > 0) return;
    const target = lastAttach;
    if (!target) return;
    console.log(
      `retrying leader bind → ${target.peerObjs.length} helper(s) split=${target.tensorSplit || "default"}` +
        (consecutiveRpcBindFails > 0
          ? ` (auto-recover attempt after ${consecutiveRpcBindFails} HELLO fail(s), wait ${delay}ms)`
          : ""),
    );
    void bindLeaderToPeers(target.peerObjs, target.tensorSplit).catch((err) => {
      console.error(err instanceof Error ? err.message : err);
    });
  }, delay);
}

function isCriticalControlMsg(msg: unknown): boolean {
  const t = (msg as { type?: string } | null)?.type;
  return t === "job_result" || t === "job_failed";
}

function enqueueCriticalControlMsg(msg: unknown): void {
  pendingControlPlane.push(msg);
  while (pendingControlPlane.length > PENDING_CONTROL_MAX) {
    pendingControlPlane.shift();
  }
  console.error(
    JSON.stringify({
      event: "ws_send_queued",
      type: (msg as { type?: string }).type,
      job_id: (msg as { jobId?: string }).jobId,
      pending: pendingControlPlane.length,
      ready_state: socket?.readyState ?? null,
    }),
  );
}

function flushPendingControlPlane(): void {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  if (pendingControlPlane.length === 0) return;
  const batch = pendingControlPlane.splice(0, pendingControlPlane.length);
  console.log(
    JSON.stringify({
      event: "ws_send_flush",
      count: batch.length,
      types: batch.map((m) => (m as { type?: string }).type),
    }),
  );
  for (const msg of batch) {
    try {
      socket.send(JSON.stringify(msg));
    } catch (err) {
      enqueueCriticalControlMsg(msg);
      console.error(
        "ws flush failed:",
        err instanceof Error ? err.message : err,
      );
      break;
    }
  }
}

/** The cloud transport's sender: one frame to the API WebSocket (critical frames queue while it is down). */
function wsSend(msg: unknown) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    try {
      socket.send(JSON.stringify(msg));
      return;
    } catch (err) {
      console.error(
        "ws send failed:",
        err instanceof Error ? err.message : err,
      );
      uxSetLink(
        "reconnecting",
        "ws send failed · check WiFi / VPN",
      );
      if (isCriticalControlMsg(msg)) enqueueCriticalControlMsg(msg);
      return;
    }
  }
  if (uxEverAuthenticated()) {
    uxSetLink(
      "reconnecting",
      `API socket not open (state=${socket?.readyState ?? "none"})`,
    );
  }
  if (isCriticalControlMsg(msg)) {
    enqueueCriticalControlMsg(msg);
    return;
  }
  const t = (msg as { type?: string } | null)?.type;
  if (t && t !== "hello" && t !== "heartbeat") {
    console.warn(
      JSON.stringify({
        event: "ws_send_dropped",
        type: t,
        ready_state: socket?.readyState ?? null,
      }),
    );
  }
}

// Every outbound frame goes through the installed transport. The default is the cloud transport
// (the API WebSocket above). Local mode installs the local broker in its place before any job runs.
setAgentTransport({
  kind: "cloud",
  send: wsSend,
  isLive: () => !!socket && socket.readyState === WebSocket.OPEN,
});

function send(msg: unknown) {
  sendAgentFrame(msg as AgentOutboundFrame);
}

/**
 * Reach the API before connecting. With RPC_MODE=relay (default), Tailscale is
 * only needed when API_HOST itself is a 100.x address. Otherwise any reachable
 * API (LAN IP, public host, localhost) is enough - RPC is tunneled over WS.
 */
async function ensureApiPathReady() {
  assertConnectedMode("ensureApiPathReady");
  let host = "127.0.0.1";
  let port = 3000;
  let tls = false;
  try {
    const u = new URL(API_URL.replace(/^ws/i, "http"));
    host = u.hostname;
    tls = apiUsesTls(host) || u.protocol === "https:";
    port = Number(u.port || (tls ? 443 : 3000));
  } catch {
    // keep defaults
  }

  const apiOnTailscale = host.startsWith("100.");
  const directPeers = rpcMode() === "direct";
  const needsTailscale =
    apiOnTailscale || (directPeers && !allowLocalPeer() && !isLocalhostHost(host));

  if (needsTailscale) {
    console.log("[net] bringing up Tailscale before API connect…");
    try {
      const ip = await ensureTailscaleAlive();
      if (ip) {
        console.log(`[net] Tailscale ready at ${ip}`);
      } else {
        throw new Error(
          "Tailscale has no working 100.x IP. For true remote without Tailscale: expose the API over a public TLS tunnel and set API_HOST to the tunnel hostname.",
        );
      }
    } catch (err) {
      throw new Error(
        `Tailscale bring-up failed: ${
          err instanceof Error ? err.message : err
        }`,
      );
    }
  } else if (rpcMode() === "relay") {
    console.log(
      tls
        ? `[net] RPC_MODE=relay · public TLS API ${host}`
        : "[net] RPC_MODE=relay - skipping Tailscale (RPC tunnels through API)",
    );
  } else if (rpcMode() === "p2p") {
    console.log(
      "[net] RPC_MODE=p2p - LAN/TCP first, then dial-out / relay / WebRTC",
    );
  }

  console.log(`[net] probing API ${host}:${port}${tls ? " (TLS)" : ""}…`);
  let ok = await tcpReachable(host, port, 5);
  if (!ok && tls) {
    try {
      const res = await fetch(`https://${host}/health`, {
        signal: AbortSignal.timeout(8000),
      });
      ok = res.ok || res.status === 403 || res.status === 404;
    } catch {
      ok = false;
    }
  }
  if (!ok) {
    throw new Error(
      `Cannot reach API at ${host}:${port}. For true remote: expose the API over a public TLS tunnel, put the tunnel hostname in this laptop's API_HOST, RPC_MODE=relay.`,
    );
  }
  console.log(`[net] API reachable at ${host}:${port}`);
}

function startHeartbeat() {
  if (heartbeatTimer) clearInterval(heartbeatTimer);
  apiProbeMisses = 0;
  heartbeatTimer = setInterval(() => {
    void (async () => {
      // A wifi flap can leave the websocket OPEN until TCP times out.
      // One failed side probe is not enough to close it: Gemma load misses
      // a 2s check, and closing here drops the worker mid-job.
      if (uxEverAuthenticated()) {
        if (!socket || socket.readyState !== WebSocket.OPEN) {
          apiProbeMisses = 0;
          uxSetLink(
            "reconnecting",
            `API socket not open (state=${socket?.readyState ?? "none"})`,
          );
        } else if (activeJobCount() > 0) {
          apiProbeMisses = 0;
        } else if (!apiProbeInFlight) {
          const probed = socket;
          apiProbeInFlight = true;
          try {
            const u = new URL(API_URL.replace(/^ws/i, "http"));
            const host = u.hostname;
            const port = Number(u.port) || (u.protocol === "https:" ? 443 : 80);
            const ok = await tcpReachable(host, port, 5);
            const decision = nextApiHostProbe({
              misses: apiProbeMisses,
              socketOpen:
                probed === socket && probed.readyState === WebSocket.OPEN,
              jobs: activeJobCount(),
              reachable: ok,
            });
            apiProbeMisses = decision.misses;
            if (
              decision.closeSocket &&
              probed === socket &&
              probed.readyState === WebSocket.OPEN
            ) {
              uxSetLink(
                "reconnecting",
                `cannot reach ${host}:${port} · check WiFi`,
              );
              try {
                probed.close(4001, "api_host_unreachable");
              } catch {
                // ignore
              }
            }
          } catch {
            // ignore probe parse errors
          } finally {
            apiProbeInFlight = false;
          }
        }
      }

      // Helper (direct/Tailscale peers only): recover mesh if Tailscale died.
      // API relay helpers bind localhost - never touch Tailscale.
      if (
        SHARD_ROLE === "helper" &&
        peerPort &&
        rpcMode() === "direct" &&
        peerHost &&
        peerHost !== "relay" &&
        !isLocalhostHost(peerHost)
      ) {
        const now = Date.now();
        if (now - lastTailscaleRecoverAt > 30_000) {
          lastTailscaleRecoverAt = now;
          const ip = await ensureTailscaleAlive();
          if (ip && ip !== peerHost) {
            console.log(`Tailscale peer host changed ${peerHost} → ${ip}`);
            peerHost = ip;
            send(helloPayload());
          }
        }

        // RPC process often dies while the agent WS stays up - restart it.
        // Use process liveness, NOT nc/tcp probe: ggml-rpc-server is
        // single-client; a probe while the leader is loading looks "dead"
        // and we used to kill the transfer mid-flight.
        if (
          activeJobCount() === 0 &&
          !recoveringHelper &&
          now - lastRpcRecoverAt > 8_000 &&
          runtime &&
          !runtime.alive()
        ) {
          lastRpcRecoverAt = now;
          recoveringHelper = true;
          console.warn(
            `helper RPC :${peerPort} dead - restarting ggml-rpc-server…`,
          );
          shardReady = false;
          send({
            type: "heartbeat",
            status: "idle",
            modelId,
            shardReady: false,
            ...specsFields(),
          });
          try {
            try {
              runtime?.stop();
            } catch {
              // ignore
            }
            runtime = await ensureHelperRuntime(MODEL);
            modelId = runtime.modelId;
            modelFamily = runtime.modelFamily;
            peerHost = runtime.peerHost;
            peerPort = runtime.peerPort;
            p2pCandidates = runtime.p2pCandidates || [];
            shardReady = true;
            send(helloPayload());
            console.log(
              `helper RPC recovered at ${peerHost}:${peerPort}`,
            );
          } catch (err) {
            console.error(
              "helper RPC restart failed:",
              err instanceof Error ? err.message : err,
            );
            shardReady = false;
          } finally {
            recoveringHelper = false;
          }
        }
      }

      // Relay helpers: only restart local ggml-rpc if the process exited.
      // Never tcpReachable/nc-probe - that Accept/closes the only client slot
      // and falsely triggers restart while weights are loading.
      if (
        SHARD_ROLE === "helper" &&
        peerPort &&
        (rpcMode() === "relay" || peerHost === "relay")
      ) {
        const now = Date.now();
        if (
          activeJobCount() === 0 &&
          !recoveringHelper &&
          now - lastRpcRecoverAt > 8_000 &&
          runtime &&
          !runtime.alive()
        ) {
          lastRpcRecoverAt = now;
          recoveringHelper = true;
          console.warn(
            `helper RPC :${peerPort} process exited - restarting ggml-rpc-server…`,
          );
          shardReady = false;
          send({
            type: "heartbeat",
            status: "idle",
            modelId,
            shardReady: false,
            ...specsFields(),
          });
          try {
            try {
              runtime?.stop();
            } catch {
              // ignore
            }
            runtime = await ensureHelperRuntime(MODEL);
            modelId = runtime.modelId;
            modelFamily = runtime.modelFamily;
            peerHost = runtime.peerHost;
            peerPort = runtime.peerPort;
            p2pCandidates = runtime.p2pCandidates || [];
            shardReady = true;
            send(helloPayload());
            console.log(`[relay] helper RPC recovered on :${peerPort}`);
          } catch (err) {
            console.error(
              "helper RPC restart failed:",
              err instanceof Error ? err.message : err,
            );
            shardReady = false;
          } finally {
            recoveringHelper = false;
          }
        }
      }

      // Full + leader: don't claim ready if llama-server is gone.
      // Skip while a job is in flight - /v1/models during heavy load flakes.
      let llamaHealthy: boolean | undefined;
      if (
        (SHARD_ROLE === "leader" || SHARD_ROLE === "full") &&
        shardReady &&
        activeJobCount() === 0 &&
        llamaUrl.startsWith("http")
      ) {
        try {
          let ok = false;
          try {
            const healthRes = await fetch(`${llamaUrl}/health`, {
              signal: AbortSignal.timeout(2000),
            });
            ok = healthRes.ok;
          } catch {
            // /health may be missing on older llama builds - fall through.
          }
          if (!ok) {
            const res = await fetch(`${llamaUrl}/v1/models`, {
              signal: AbortSignal.timeout(2500),
            });
            if (!res.ok) throw new Error(`llama ${res.status}`);
            ok = true;
          }
          llamaHealthy = ok;
        } catch {
          llamaHealthy = false;
          console.warn(
            `${SHARD_ROLE} llama unreachable at ${llamaUrl} - marking not ready`,
          );
          try {
            runtime?.stop();
          } catch {
            // ignore
          }
          runtime = null;
          shardReady = false;
          boundRpcPeers = undefined;
          boundTensorSplit = undefined;
          clearHotBasePrefix();
          if (SHARD_ROLE === "leader") {
            scheduleLeaderRebind(3_000);
          }
        }
      } else if (
        (SHARD_ROLE === "leader" || SHARD_ROLE === "full") &&
        shardReady
      ) {
        // Busy: assume healthy to avoid false negatives during inference.
        llamaHealthy = true;
      }
      send({
        type: "heartbeat",
        status: heartbeatStatus(),
        modelId,
        shardReady,
        llamaHealthy,
        peerHost: SHARD_ROLE === "helper" ? peerHost : undefined,
        peerPort: SHARD_ROLE === "helper" ? peerPort : undefined,
        p2pCandidates:
          SHARD_ROLE === "helper" && p2pCandidates.length > 0
            ? p2pCandidates
            : undefined,
        ...modelPresetsFields(),
        ...slotFields(),
        ...specsFields(),
        ...runtimeCapabilityFields(),
        ...rpcShipProgressFields(),
      });
    })();
  }, HEARTBEAT_MS);
  startShipProgressReporter();
}

/**
 * Helper → API → leader: push LAN-shim / tunnel ↑bytes so Direct ggml can show %.
 * Only emits while bytes are actively growing (weight ship).
 */
function startShipProgressReporter() {
  if (shipProgressTimer) clearInterval(shipProgressTimer);
  let lastSentUp = -1;
  shipProgressTimer = setInterval(() => {
    if (SHARD_ROLE !== "helper") return;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    let up = 0;
    let down = 0;
    try {
      const shim = getLanShimUpBytes();
      const prog = getRelayProgress();
      // Prefer live shim counter for Direct; fall back to aggregate tunnel meter.
      up = shim > 0 ? shim : prog.upBytes;
      down = prog.downBytes;
    } catch {
      return;
    }
    if (up <= 0) {
      lastSentUp = -1;
      return;
    }
    // Helper counter reset (new Direct bridge).
    if (lastSentUp >= 0 && up < lastSentUp) lastSentUp = -1;
    // Skip quiet chat-RPC trickle after weights settled.
    if (lastSentUp >= 0 && up - lastSentUp < 32 * 1024) return;
    lastSentUp = up;
    send({
      type: "rpc_ship_progress",
      upBytes: up,
      downBytes: down,
    });
  }, 1_500);
}

function rpcShipProgressFields(): {
  rpcShipProgress?: {
    upBytes: number;
    expectedBytes: number;
    pct: number | null;
    phase: "shipping" | "idle" | "ready";
  };
} {
  if (SHARD_ROLE === "helper") {
    try {
      const shim = getLanShimUpBytes();
      const prog = getRelayProgress();
      const up = shim > 0 ? shim : prog.upBytes;
      if (up <= 0) return {};
      return {
        rpcShipProgress: {
          upBytes: up,
          expectedBytes: prog.expectedBytes,
          pct:
            prog.expectedBytes > 0
              ? Math.min(99, Math.floor((up / prog.expectedBytes) * 100))
              : null,
          phase: "shipping",
        },
      };
    } catch {
      return {};
    }
  }
  if (SHARD_ROLE !== "leader") return {};
  try {
    const local = getRelayProgress();
    const helperIds = (lastAttach?.peerObjs || []).map((p) => p.machineId);
    const remote = getRemoteHelperShipProgress(helperIds);
    const up = Math.max(local.upBytes, remote.upBytes);
    const expected = Math.max(local.expectedBytes, remote.expectedBytes);
    if (shardReady) {
      return {
        rpcShipProgress: {
          upBytes: up,
          expectedBytes: 0,
          pct: null,
          phase: "ready",
        },
      };
    }
    const pct =
      expected > 0 ? Math.min(99, Math.floor((up / expected) * 100)) : null;
    return {
      rpcShipProgress: {
        upBytes: up,
        expectedBytes: expected,
        pct,
        phase: expected > 0 || up > 0 ? "shipping" : "idle",
      },
    };
  } catch {
    return {};
  }
}

function modelPresetsFields() {
  try {
    return { modelPresets: listModelPresetAvailability() };
  } catch {
    return {};
  }
}

function helloPayload() {
  const isSidecar =
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_IS_SIDECAR || "");
  const enterpriseId = (
    process.env.MANTHAN_ENTERPRISE_ID ||
    process.env.ENTERPRISE_ID ||
    ""
  ).trim();
  return {
    type: "hello" as const,
    machineId: MACHINE_ID,
    name: MACHINE_NAME,
    modelId,
    modelFamily,
    ...(enterpriseId ? { enterpriseId } : {}),
    ...(process.env.MANTHAN_ENTERPRISE_SHARED === "0" ||
    process.env.MANTHAN_ENTERPRISE_SHARED === "1"
      ? { enterpriseShared: process.env.MANTHAN_ENTERPRISE_SHARED === "1" }
      : {}),
    ...(isSidecar ? { isSidecar: true as const } : {}),
    ...(isVideoModel(modelId) ? { serve: "video" as const } : {}),
    shardRole: SHARD_ROLE,
    // vLLM full-node: do not participate in RPC leader/helper election.
    autoManaged:
      AUTO_MANAGED && !isGpuServerRuntime(runtimeKind) ? true : undefined,
    peerHost,
    peerPort,
    rpcRelay:
      SHARD_ROLE === "helper" &&
      (rpcMode() === "relay" || peerHost === "relay")
        ? true
        : undefined,
    p2pCandidates:
      SHARD_ROLE === "helper" && p2pCandidates.length > 0
        ? p2pCandidates
        : undefined,
    shardReady,
    ...extensionHelloFields(),
    ...modelPresetsFields(),
    ...slotFields(),
    ...specsFields(),
    ...runtimeCapabilityFields(),
    ...rpcShipProgressFields(),
    ...installIdentityHelloFields(MACHINE_TOKEN),
    ...agentVersionHelloFields(),
    token: MACHINE_TOKEN,
  };
}

/** Stop current runtime and clear bind state (role switch / model restart). */
function stopRuntime(reason = "runtime stop") {
  // Cancel prompts before killing llama - otherwise clients hang until timeout
  // and the API may requeue orphaned jobs after WS drop.
  abortAllInflightJobs(reason);
  // Role / model changes must kill even with MANTHAN_KEEP_LLAMA.
  const force =
    !keepLlamaEnabled() ||
    /role switch|model restart|expand|unbind|detach/i.test(reason);
  try {
    runtime?.stop({ force });
  } catch {
    // ignore
  }
  if (SHARD_ROLE === "leader") stopAllLeaderRelayProxies();
  runtime = null;
  shardReady = false;
  boundRpcPeers = undefined;
  boundTensorSplit = undefined;
  peerHost = undefined;
  peerPort = undefined;
  p2pCandidates = [];
  startingLeader = false;
  bindingPeerKey = undefined;
  bindingPeerObjs = undefined;
  bindAbortExpand = false;
  if (rebindTimer) {
    clearTimeout(rebindTimer);
    rebindTimer = null;
  }
}

/** Nested sidecar agent child - only on leader/full, never on RPC helper. */
let sidecarProc: ReturnType<typeof Bun.spawn> | null = null;

function envFlagDefaultOn(name: string, defaultOn: boolean): boolean {
  const raw = (process.env[name] ?? "").trim().toLowerCase();
  if (!raw) return defaultOn;
  if (/^(0|false|no|off)$/.test(raw)) return false;
  if (/^(1|true|yes|on)$/.test(raw)) return true;
  return defaultOn;
}

function wantLeaderSidecar(): boolean {
  if (/^(1|true|yes|on)$/i.test(process.env.MANTHAN_IS_SIDECAR || "")) {
    return false;
  }
  // Defaults on (Mac + GCP/vLLM same): leader/full also spawns Qwen sidecar.
  // Kill: SIDECAR_ENABLED=0 or SIDECAR_AUTO_SPAWN=0.
  if (!envFlagDefaultOn("SIDECAR_ENABLED", true)) return false;
  if (!envFlagDefaultOn("SIDECAR_AUTO_SPAWN", true)) return false;
  const m = (process.env.MODEL || MODEL || "").toLowerCase();
  if (/qwen3\.5-4b|sidecar/.test(m)) return false;
  return true;
}

function stopSidecarChild(reason: string) {
  const pid = sidecarProc?.pid;
  if (!pid) {
    sidecarProc = null;
    return;
  }
  console.log(`[sidecar] stopping (${reason}) pid=${pid}`);
  killProcessTree(pid, "SIGTERM");
  setTimeout(() => {
    try {
      killProcessTree(pid, "SIGKILL");
    } catch {
      /* ignore */
    }
  }, 600);
  sidecarProc = null;
}

/** Spawn Qwen3.5-4B full agent only on leader/full coding workers. */
function ensureLeaderSidecar() {
  if (!wantLeaderSidecar()) return;
  if (sidecarProc?.pid) {
    try {
      process.kill(sidecarProc.pid, 0);
      return;
    } catch {
      sidecarProc = null;
    }
  }
  const sideModel = process.env.SIDECAR_MODEL?.trim() || "qwen3.5-4b";
  // 8k + Laguna's LLAMA_MAX_TOKENS=4096 left only ~4k prompt budget → hard-fit
  // every compress. Default 16k ctx + 1024 max out so compress fits cleanly.
  const sideCtx = process.env.SIDECAR_CTX?.trim() || "16384";
  const sideMaxOut = process.env.SIDECAR_MAX_TOKENS?.trim() || "1024";
  const sidePort =
    process.env.SIDECAR_LLAMA_PORT?.trim() || "18100";
  const apiUrl = process.env.API_URL?.trim();
  if (!apiUrl) {
    console.warn("[sidecar] skip spawn - API_URL unset");
    return;
  }
  const mainRuntime =
    runtimeKind || runtime?.runtimeKind || process.env.MANTHAN_RUNTIME || "llamacpp";
  const gpuCount = detectMachineCapabilities().gpus.length;
  const placement = resolveSidecarPlacement({
    mainRuntimeKind: mainRuntime,
    gpuCount,
  });
  if (
    isGpuServerRuntime(mainRuntime) &&
    gpuCount < 2 &&
    placement.ngl !== "0"
  ) {
    console.warn(
      "[sidecar] single-GPU vLLM + llama.cpp Qwen share one device - VRAM OOM risk" +
        ` (gpus=${gpuCount}, ngl=${placement.ngl}, device=${placement.device || "auto"})`,
    );
  }
  console.log(
    `[sidecar] leader/full spawning MODEL=${sideModel} ngl=${placement.ngl}` +
      ` device=${placement.device || "auto"} (${placement.reason})` +
      ` ctx=${sideCtx} max_out=${sideMaxOut} port=${sidePort}`,
  );
  const sideEnv: Record<string, string | undefined> = {
    ...process.env,
    SHARD_ROLE: "full",
    API_URL: apiUrl,
    MODEL: sideModel,
    // Qwen has no vLLM recipe - force llama.cpp (Mac Metal / Linux Vulkan|CPU).
    MANTHAN_RUNTIME: "llamacpp",
    ...sidecarPlacementEnv(placement),
    ...sidecarReasoningEnv(),
    LLAMA_CTX: sideCtx,
    LLAMA_MAX_TOKENS: sideMaxOut,
    LLAMA_PARALLEL: "1",
    LLAMA_PORT: sidePort,
    LLAMA_SPEC: "0",
    MANTHAN_IS_SIDECAR: "1",
    MACHINE_NAME: "sidecar-qwen35-4b",
  };
  delete sideEnv.MACHINE_ID;
  // Standalone binary (manthan-node): re-exec self with env only.
  // Repo checkout: bun run apps/agent/src/index.ts from package root.
  const standalone =
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_STANDALONE || "");
  if (standalone) {
    sidecarProc = Bun.spawn([process.execPath], {
      stdout: "inherit",
      stderr: "inherit",
      env: sideEnv,
    });
  } else {
    const agentRoot = `${import.meta.dir}/..`;
    sidecarProc = Bun.spawn([process.execPath, "run", "src/index.ts"], {
      cwd: agentRoot,
      stdout: "inherit",
      stderr: "inherit",
      env: sideEnv,
    });
  }
  const spawned = sidecarProc;
  void spawned.exited.then((code) => {
    if (sidecarProc === spawned) {
      console.warn(`[sidecar] exited code=${code}`);
      sidecarProc = null;
    }
  });
}

async function applyAssignedRole(role: "leader" | "helper", fam?: string) {
  if (!AUTO_MANAGED) {
    console.warn(`ignored shard_role=${role} (this agent is pinned ${CONFIGURED_ROLE})`);
    return;
  }
  // vLLM MVP is full-node only - no CUDA RPC helper/leader path yet.
  if (isGpuServerRuntime(runtimeKind) && (role === "helper" || role === "leader")) {
    console.warn(
      `[auto] refusing ${role} assignment - runtime=${runtimeKind} (CUDA RPC deferred); staying full`,
    );
    send({
      type: "role_nack",
      role: "full",
      refused: role,
      reason: "gpu-server full-node only",
    });
    return;
  }
  if (applyingRole) {
    console.log(`shard_role=${role} while applying - will re-check after`);
  }
  if (
    SHARD_ROLE === role &&
    ((role === "helper" && peerPort && runtime?.alive()) ||
      // Leaders keep llama + LAN proxies across control-plane reconnects.
      (role === "leader" && (runtime?.alive() || !peerPort)))
  ) {
    // Already in the assigned role - do not stopRuntime / reload weights.
    if (fam) modelFamily = fam;
    if (role === "leader") ensureLeaderSidecar();
    if (role === "helper") stopSidecarChild("still helper");
    return;
  }

  // Never kill a live helper/leader mid-transfer because of a flaky re-elect.
  // Do NOT re-hello here - that calls elect again and loops with the API.
  if (
    role === "leader" &&
    SHARD_ROLE === "helper" &&
    runtime?.alive() &&
    peerPort
  ) {
    const now = Date.now();
    if (now - lastIgnoredRoleAt > 30_000) {
      lastIgnoredRoleAt = now;
      console.warn(
        `[auto] refusing promote → leader (helper RPC :${peerPort} still up)`,
      );
    }
    send({
      type: "role_nack",
      role: "helper",
      refused: "leader",
      reason: "live helper rpc",
    });
    return;
  }
  if (
    role === "helper" &&
    SHARD_ROLE === "leader" &&
    (startingLeader || runtime?.alive() || !!boundRpcPeers)
  ) {
    const now = Date.now();
    if (now - lastIgnoredRoleAt > 30_000) {
      lastIgnoredRoleAt = now;
      console.warn(
        `[auto] refusing demote → helper (leader bind/load in progress)`,
      );
    }
    send({
      type: "role_nack",
      role: "leader",
      refused: "helper",
      reason: "leader busy",
    });
    return;
  }

  applyingRole = true;
  try {
    console.log(`[auto] status: becoming ${role}…`);
    stopRuntime(`role switch → ${role}`);
    SHARD_ROLE = role;
    if (fam) modelFamily = fam;

    if (role === "helper") {
      stopSidecarChild("role=helper");
      runtime = await ensureHelperRuntime(MODEL);
      modelId = runtime.modelId;
      modelFamily = runtime.modelFamily;
      peerHost = runtime.peerHost;
      peerPort = runtime.peerPort;
      p2pCandidates = runtime.p2pCandidates || [];
      shardReady = true;
      console.log(
        `[helper] status: READY · rpc://${peerHost}:${peerPort} · family=${modelFamily}`,
      );
      send(helloPayload());
    } else {
      const resolved = await resolveModelPath(MODEL);
      modelFamily = resolved.modelId;
      modelId = shardedModelId(modelFamily);
      shardReady = false;
      console.log(
        "[leader] status: IDLE - waiting for helper (API shard_attach)",
      );
      ensureLeaderSidecar();
      send(helloPayload());
      const queued = pendingRoleAttach;
      pendingRoleAttach = undefined;
      if (queued) {
        console.log(
          `applying queued shard_attach → ${queued.peerObjs.length} helper(s) split=${queued.tensorSplit || "default"}`,
        );
        await bindLeaderToPeers(queued.peerObjs, queued.tensorSplit);
      }
    }
  } finally {
    applyingRole = false;
  }
}

function detachLeader(reason: string) {
  console.warn(`shard_detach: ${reason}`);
  lastLlamaPromptBySession.clear();
  lastCacheNBySlot.clear();
  clearSlotConversationMarks();
  stopAllLeaderRelayProxies();
  try {
    runtime?.stop();
  } catch {
    // ignore
  }
  runtime = null;
  shardReady = false;
  boundRpcPeers = undefined;
  boundTensorSplit = undefined;
  // Keep pendingAttach if a new helper already sent attach during teardown.
  send({
    type: "heartbeat",
    status: heartbeatStatus(),
    modelId,
    shardReady: false,
    ...slotFields(),
    ...specsFields(),
  });
}

async function resolveRpcPeerList(
  peers: AttachPeer[],
  opts?: { forceRelay?: boolean; forceDialOut?: boolean },
): Promise<string> {
  const apiRpcUrl = await resolveRpcWsUrlPreferLocal(API_URL);
  const parts: string[] = [];
  const mode = rpcMode();
  for (const p of peers) {
    // Leader RPC_MODE wins. Helper advertising peerHost=relay must NOT skip
    // DIRECT/LAN - that was forcing API relay on same Wi‑Fi whenever the
    // helper .env still said RPC_MODE=relay.
    const forceRelayOnly = !!opts?.forceRelay || mode === "relay";
    const wantP2P =
      !forceRelayOnly &&
      (mode === "p2p" ||
        p.peerHost === "p2p" ||
        (p.candidates?.length ?? 0) > 0 ||
        // Helper may say "relay" but still expose a local ggml port - try auto.
        (typeof p.peerPort === "number" && p.peerPort > 0));

    if (wantP2P) {
      const local = await ensureLeaderP2POrRelayProxy({
        apiRpcUrl,
        token: MACHINE_TOKEN,
        leaderId: MACHINE_ID,
        helperId: p.machineId,
        helperCandidates: p.candidates || [],
        helperRpcPort: p.peerPort,
        forceDialOut: opts?.forceDialOut,
        requestHelperDial: ({ connId, candidates }) => {
          send({
            type: "p2p_listen",
            helperMachineId: p.machineId,
            connId,
            candidates,
          });
        },
        sendWebRtcSignal: ({ connId, payload }) => {
          send({
            type: "webrtc_signal",
            toMachineId: p.machineId,
            connId,
            payload,
          });
        },
      });
      console.log(
        `[lan] helper ${p.machineId} path=${local.path}${
          helperUsesMeteredProxy(p.machineId)
            ? ` via 127.0.0.1:${local.port} (Wi‑Fi dial-out)`
            : local.path === "relay"
              ? ` via 127.0.0.1:${local.port} (API relay)`
              : ` DIRECT ${local.host}:${local.port}`
        }`,
      );
      parts.push(`${local.host}:${local.port}`);
    } else if (forceRelayOnly) {
      stopLeaderRelayProxy(p.machineId);
      const local = await ensureLeaderRelayProxy({
        apiRpcUrl,
        token: MACHINE_TOKEN,
        leaderId: MACHINE_ID,
        helperId: p.machineId,
      });
      parts.push(`${local.host}:${local.port}`);
    } else {
      parts.push(`${p.peerHost}:${p.peerPort}`);
    }
  }
  return parts.join(",");
}

type RpcResetAckWait = {
  resolve: (ok: boolean) => void;
  timer: ReturnType<typeof setTimeout>;
};
const pendingRpcResetAcks = new Map<string, RpcResetAckWait>();

function noteRpcResetAck(connId: string, ok: boolean) {
  const wait = pendingRpcResetAcks.get(connId);
  if (!wait) return;
  clearTimeout(wait.timer);
  pendingRpcResetAcks.delete(connId);
  wait.resolve(ok);
}

/**
 * Soft/hard-reset helpers and wait for ack (or timeout).
 * Hard reset restarts ggml-rpc - required after HELLO exit 134 wedges.
 */
async function awaitHelperRpcResets(
  peers: AttachPeer[],
  mode: "soft" | "hard" = "soft",
  timeoutMs?: number,
): Promise<number> {
  if (peers.length === 0) return 0;
  const timeout =
    timeoutMs ?? (mode === "hard" ? 25_000 : 4_000);
  const waits: Promise<boolean>[] = [];
  for (const p of peers) {
    const connId = `rpc_reset:${mode}:${randomUUID()}`;
    waits.push(
      new Promise<boolean>((resolve) => {
        const timer = setTimeout(() => {
          pendingRpcResetAcks.delete(connId);
          console.warn(
            `[lan] helper ${p.machineId.slice(0, 16)}… rpc_reset ${mode} ack timeout (${timeout}ms)`,
          );
          resolve(false);
        }, timeout);
        pendingRpcResetAcks.set(connId, { resolve, timer });
        send({
          type: "p2p_listen",
          helperMachineId: p.machineId,
          connId,
          candidates: [],
        });
      }),
    );
  }
  console.log(
    `[lan] auto ${mode}-reset ${peers.length} helper(s) - waiting for ggml slot…`,
  );
  const results = await Promise.all(waits);
  const ok = results.filter(Boolean).length;
  console.log(`[lan] rpc_reset ${mode} acks ${ok}/${peers.length}`);
  // Brief settle so LAN shim / port advertise is listening before HELLO.
  await Bun.sleep(mode === "hard" ? 800 : 400);
  return ok;
}

function isRpcBindFailure(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return /RPC HELLO|Failed to connect|could not TCP-connect|malformed|Remote RPC|exited \(code 134\)|version mismatch|DIRECT LAN hung/i.test(
    msg,
  );
}

/** True when at least one peer can use LAN/P2P (must not fall through to GCP relay). */
function peersCanUseLan(peers: AttachPeer[]): boolean {
  if (rpcMode() === "relay") return false;
  return peers.some((p) => {
    if (p.peerHost === "p2p") return true;
    if ((p.candidates?.length ?? 0) > 0) return true;
    // peerHost=relay only means helper preferred relay mode - still try LAN
    // if it exposed a ggml port / candidates.
    if (typeof p.peerPort === "number" && p.peerPort > 0) return true;
    return !!(p.peerHost && p.peerHost !== "relay" && p.peerPort);
  });
}

function ackHelperRpcReset(
  leaderMachineId: string | undefined,
  connId: string,
  mode: "soft" | "hard",
  ok: boolean,
) {
  if (!leaderMachineId) return;
  send({
    type: "webrtc_signal",
    toMachineId: leaderMachineId,
    connId,
    payload: { kind: "rpc_reset_done", mode, ok },
  });
}

async function resetHelperRpcSlot(
  reason: string,
  mode: "soft" | "hard" = "soft",
  opts?: { leaderMachineId?: string; connId?: string },
): Promise<boolean> {
  if (SHARD_ROLE !== "helper") return false;

  const waitStart = Date.now();
  while (recoveringHelper && Date.now() - waitStart < 25_000) {
    await Bun.sleep(150);
  }
  if (recoveringHelper) {
    console.warn(`[helper] RPC reset abandoned (still recovering): ${reason}`);
    ackHelperRpcReset(opts?.leaderMachineId, opts?.connId || "", mode, false);
    return false;
  }

  recoveringHelper = true;
  console.warn(`[helper] RPC reset (${mode}): ${reason}`);
  let ok = false;
  try {
    try {
      helperDialOutAbort?.();
    } catch {
      // ignore
    }
    helperDialOutAbort = null;
    helperDialOutBusy = false;
    const closed = abortHelperRpcBridges();
    if (closed) {
      console.log("[helper] closed leftover relay/P2P bridges on ggml");
    }

    if (mode === "soft") {
      // Keep ggml process + port - only free the single-client TCP slot.
      console.log(
        `[helper] soft reset done · ggml still on :${peerPort} (ready for first client)`,
      );
      ok = true;
      return true;
    }

    shardReady = false;
    send({
      type: "heartbeat",
      status: "idle",
      modelId,
      shardReady: false,
      ...specsFields(),
    });
    try {
      runtime?.stop();
    } catch {
      // ignore
    }
    runtime = null;
    // Let OS release the TCP port before respawn (wedged HELLO leftover).
    await Bun.sleep(500);
    runtime = await ensureHelperRuntime(MODEL);
    modelId = runtime.modelId;
    modelFamily = runtime.modelFamily;
    peerHost = runtime.peerHost;
    peerPort = runtime.peerPort;
    p2pCandidates = runtime.p2pCandidates || [];
    shardReady = true;
    send(helloPayload());
    send({
      type: "heartbeat",
      status: "idle",
      modelId,
      shardReady: true,
      ...specsFields(),
    });
    console.log(
      `[helper] hard RPC reset done · rpc://${peerHost}:${peerPort} (fresh process)`,
    );
    ok = true;
    return true;
  } catch (err) {
    console.error(
      "[helper] RPC reset failed:",
      err instanceof Error ? err.message : err,
    );
    if (mode === "hard") shardReady = false;
    ok = false;
    return false;
  } finally {
    recoveringHelper = false;
    if (opts?.connId) {
      ackHelperRpcReset(opts.leaderMachineId, opts.connId, mode, ok);
    }
  }
}

function peerObjsKey(peers: AttachPeer[]): string {
  return peers
    .map((p) => `${p.machineId}:${p.peerHost}:${p.peerPort}:${p.relay ? 1 : 0}`)
    .join(",");
}

/** Stable helper identity (ignore port/host flicker). */
function peerMachineKey(peers: AttachPeer[]): string {
  return peers
    .map((p) => p.machineId)
    .sort()
    .join(",");
}

/** New attach adds helpers (superset) - worth aborting an in-flight ship. */
function isHelperExpand(prev: AttachPeer[], next: AttachPeer[]): boolean {
  const p = new Set(prev.map((x) => x.machineId));
  const n = new Set(next.map((x) => x.machineId));
  return n.size > p.size && [...p].every((id) => n.has(id));
}

function throwIfBindExpandAbort() {
  if (bindAbortExpand) {
    throw new Error("BIND_ABORT_EXPAND");
  }
}

async function localHostSet(): Promise<Set<string>> {
  const { localLanHosts } = await shardingP2p();
  return new Set(
    [...localLanHosts(), "127.0.0.1", "::1", "localhost"].map((h) =>
      h.toLowerCase(),
    ),
  );
}

/** Helper whose ggml endpoint lives on this Mac (loopback / our LAN IPs). */
async function helperIsSameHost(p: AttachPeer): Promise<boolean> {
  const mine = await localHostSet();
  const hostCands = (p.candidates || []).filter(
    (c) => !c.kind || c.kind === "host",
  );
  if (hostCands.length > 0) {
    return hostCands.every((c) => mine.has(c.host.toLowerCase()));
  }
  const h = (p.peerHost || "").toLowerCase();
  if (h === "relay" || h === "p2p" || !h) return false;
  return mine.has(h);
}

/** True when every helper only advertises this machine's IPs (same-Mac dual agent). */
async function helpersAreSameHost(peers: AttachPeer[]): Promise<boolean> {
  if (!peers.length) return false;
  for (const p of peers) {
    if (!(await helperIsSameHost(p))) return false;
  }
  return true;
}

/**
 * Drop helpers on THIS machine when any remote helper exists.
 * Mixing self+remote in --rpc (e.g. .8,.7) corrupts layer split / hangs get_tensor.
 * Re-slice tensor-split to leader + kept helpers.
 */
async function dropSameHostHelpers(
  peers: AttachPeer[],
  tensorSplit?: string,
): Promise<{ peers: AttachPeer[]; tensorSplit?: string }> {
  if (peers.length <= 1) return { peers, tensorSplit };
  const keepIdx: number[] = [];
  const kept: AttachPeer[] = [];
  const dropped: string[] = [];
  for (let i = 0; i < peers.length; i++) {
    const p = peers[i]!;
    if (await helperIsSameHost(p)) {
      dropped.push(p.machineId);
      continue;
    }
    keepIdx.push(i);
    kept.push(p);
  }
  if (!dropped.length || !kept.length) return { peers, tensorSplit };
  console.warn(
    `[leader] dropping same-host helper(s) from shard_attach: ${dropped.join(",")} ` +
      `(keep ${kept.length} remote; RPC-to-self breaks tensor-split)`,
  );
  let split = tensorSplit?.trim();
  if (split) {
    const parts = split.split(",").map((s) => s.trim()).filter(Boolean);
    // parts[0]=leader, parts[i+1]=peers[i]
    const next = [parts[0] || "1"];
    for (const i of keepIdx) {
      next.push(parts[i + 1] || "1");
    }
    split = next.join(",");
  }
  return { peers: kept, tensorSplit: split };
}

async function bindLeaderToPeers(peerObjs: AttachPeer[], tensorSplit?: string) {
  if (!peerObjs.length) {
    throw new Error("shard_attach missing peers");
  }
  ({ peers: peerObjs, tensorSplit } = await dropSameHostHelpers(
    peerObjs,
    tensorSplit,
  ));
  const attachKey = peerObjsKey(peerObjs);
  const attachMachines = peerMachineKey(peerObjs);

  // Queue / abort BEFORE any P2P dial - otherwise every attach while loading
  // opens another ggml TCP and wedges weight ship.
  if (startingLeader) {
    const bindingMachines = bindingPeerObjs
      ? peerMachineKey(bindingPeerObjs)
      : bindingPeerKey;
    // Same helpers (port/split flicker) - ignore.
    if (
      bindingMachines === attachMachines ||
      (pendingAttach && peerMachineKey(pendingAttach.peerObjs) === attachMachines)
    ) {
      console.log(
        `leader binding - ignore attach flicker (same helpers, split=${tensorSplit || "default"})`,
      );
      return;
    }
    pendingAttach = { peerObjs, tensorSplit };
    // Expand mid-ship: kill current 1-helper load and rebind with the larger set
    // immediately (don't wait until Ready then throw the work away).
    if (bindingPeerObjs && isHelperExpand(bindingPeerObjs, peerObjs)) {
      console.log(
        `leader binding - expand mid-ship ${bindingPeerObjs.length}→${peerObjs.length} helpers; aborting current load split=${tensorSplit || "default"}`,
      );
      bindAbortExpand = true;
      try {
        runtime?.stop();
      } catch {
        // ignore
      }
      return;
    }
    console.log(
      `leader already binding - queued rebind (helper set changed, no abort) split=${tensorSplit || "default"}`,
    );
    return;
  }

  const prevAttach = lastAttach;
  lastAttach = { peerObjs, tensorSplit };
  const splitKey = tensorSplit?.trim() || "";
  const sameHelperMachines =
    !!prevAttach &&
    peerMachineKey(prevAttach.peerObjs) === peerMachineKey(peerObjs);
  // Warm restart: boundRpcPeers may be host:port from disk while attachKey
  // includes machineId. First attach after adopt has no prevAttach.
  const warmRestored =
    shardReady && !!runtime?.alive() && !!boundRpcPeers && !prevAttach;
  const alreadyBound =
    boundRpcPeers === attachKey ||
    (shardReady && !!runtime?.alive() && sameHelperMachines) ||
    warmRestored;

  // Already bound to this helper set+split and healthy - skip.
  // Do not soft-reset helpers or restart llama between jobs / reconnects.
  if (shardReady && runtime && alreadyBound && (boundTensorSplit || "") === splitKey) {
    try {
      const res = await fetch(`${llamaUrl}/v1/models`, {
        signal: AbortSignal.timeout(1500),
      });
      if (res.ok) {
        boundRpcPeers = attachKey;
        boundTensorSplit = splitKey;
        console.log(
          `shard_attach skip - cluster healthy peers=${attachKey} split=${splitKey || "default"} gen=${shardGeneration}`,
        );
        // Hold READY until tools base is restored/warmed. Previously we
        // heartbeated ready first, then warmed - API could dispatch a New Chat
        // into a cold slot during that window.
        shardReady = false;
        send({
          type: "heartbeat",
          status: "idle",
          modelId,
          shardReady: false,
          ...slotFields(),
          ...specsFields(),
        });
        await ensureClientBaseCachedBeforeReady();
        shardReady = true;
        send(helloPayload());
        send({
          type: "heartbeat",
          status: heartbeatStatus(),
          modelId,
          shardReady: true,
          ...slotFields(),
          ...specsFields(),
        });
        console.log(
          `[leader] status: READY · reattach (base warm done) · ${modelId}`,
        );
        return;
      }
    } catch {
      // fall through and rebind
    }
  }

  startingLeader = true;
  bindingPeerKey = attachKey;
  bindingPeerObjs = peerObjs;
  bindAbortExpand = false;
  pendingAttach = undefined;
  const leaderRuntimeOpts = {
    shouldAbort: () => bindAbortExpand,
  };
  try {
    if (runtime) {
      console.log("stopping previous leader runtime before rebind…");
      try {
        runtime.stop();
      } catch {
        // ignore
      }
      runtime = null;
      shardReady = false;
    }

    // Same Mac running helper+leader: Metal+RPC to self yields junk (sys/matplotlib…).
    // Load the full model locally instead of tensor-splitting over loopback.
    if (await helpersAreSameHost(peerObjs)) {
      console.warn(
        `[leader] helper is on THIS machine - loading full model without RPC ` +
          `(same-Mac Metal+ggml-rpc corrupts Qwen3; use a second laptop for sharding)`,
      );
      runtime = await ensureInferenceRuntime(MODEL);
      applyRuntimeKind(runtime.runtimeKind || runtimeKind);
      setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
      modelId = runtime.modelId;
      modelFamily = runtime.modelFamily;
      llamaUrl = runtime.llamaUrl;
      syncSglangGpuWatchdog();
      boundRpcPeers = attachKey;
      boundTensorSplit = "full-same-host";
      await ensureClientBaseCachedBeforeReady();
      shardReady = true;
      send(helloPayload());
      send({
        type: "heartbeat",
        status: "idle",
        modelId,
        shardReady: true,
        ...specsFields(),
        ...slotFields(),
      });
      console.log(
        `[leader] status: READY · ${modelId} · ${llamaUrl} · full (same-host, no RPC)`,
      );
      console.log(`[leader] status: accepting chats · path=local`);
      return;
    }

    // Resolve peers only after we own the bind lock (one dial per helper).
    // Soft-free helper ggml first - leftover bridges cause HELLO → exit 134.
    await awaitHelperRpcResets(peerObjs, "soft");
    throwIfBindExpandAbort();

    clearRemoteHelperShipBytes();
    const helperIds = peerObjs.map((p) => p.machineId);

    let usedRelayFallback = false;
    let usedDialOutFallback = false;
    let peerList = await resolveRpcPeerList(peerObjs);
    throwIfBindExpandAbort();
    const peerCount = peerObjs.length;
    const triedDirect = peerObjs.some((p) => helperIsDirectGgml(p.machineId));

    console.log(
      `shard_attach helpers=${peerCount} peers=${peerList} split=${tensorSplit || "default"}`,
    );
    console.log(
      `shard_attach → starting leader with --rpc ${peerList} --tensor-split ${tensorSplit || "(pending capacity)"} (${peerCount} helper${peerCount === 1 ? "" : "s"})`,
    );
    console.log(
      "[leader] status: binding llama-server (model load can take 1–3 min)…",
    );
    try {
      runtime = await ensureLeaderRuntime(MODEL, peerList, tensorSplit, {
        // Direct LAN: llama dials helper itself - meter via helper WS byte reports.
        requireRelayBytes: peerObjs.some((p) =>
          helperUsesMeteredProxy(p.machineId),
        ),
        helperIds,
        ...leaderRuntimeOpts,
      });
    } catch (err) {
      if (!isRpcBindFailure(err)) throw err;
      let lastBindErr: unknown = err;

      // DIRECT HELLO failed → try LAN dial-out proxy before GCP relay.
      if (triedDirect) {
        console.warn(
          `[leader] DIRECT LAN HELLO failed - soft-reset + dial-out fallback…`,
        );
        console.warn(
          `  cause: ${lastBindErr instanceof Error ? lastBindErr.message : lastBindErr}`,
        );
        try {
          runtime?.stop();
        } catch {
          // ignore
        }
        runtime = null;
        stopAllLeaderRelayProxies();
        await awaitHelperRpcResets(peerObjs, "soft");
        throwIfBindExpandAbort();
        usedDialOutFallback = true;
        peerList = await resolveRpcPeerList(peerObjs, { forceDialOut: true });
        console.log(
          `shard_attach (dial-out fallback) peers=${peerList} split=${tensorSplit || "default"}`,
        );
        try {
          runtime = await ensureLeaderRuntime(MODEL, peerList, tensorSplit, {
            requireRelayBytes: peerObjs.some((p) =>
              helperUsesMeteredProxy(p.machineId),
            ),
            helperIds,
            ...leaderRuntimeOpts,
          });
        } catch (err2) {
          if (!isRpcBindFailure(err2)) throw err2;
          lastBindErr = err2;
        }
      }

      // Dial-out HELLO failed (wedged ggml / race) - soft-reset LAN retry
      // then auto hard-reset (fresh ggml) before giving up.
      if (!runtime) {
        console.warn(
          `[leader] LAN RPC HELLO failed - soft-reset helpers and retry dial-out once…`,
        );
        console.warn(
          `  cause: ${lastBindErr instanceof Error ? lastBindErr.message : lastBindErr}`,
        );
        runtime = null;
        stopAllLeaderRelayProxies();
        await awaitHelperRpcResets(peerObjs, "soft");
        throwIfBindExpandAbort();
        usedDialOutFallback = true;
        peerList = await resolveRpcPeerList(peerObjs, { forceDialOut: true });
        console.log(
          `shard_attach (dial-out retry) peers=${peerList} split=${tensorSplit || "default"}`,
        );
        try {
          runtime = await ensureLeaderRuntime(MODEL, peerList, tensorSplit, {
            requireRelayBytes: peerObjs.some((p) =>
              helperUsesMeteredProxy(p.machineId),
            ),
            helperIds,
            ...leaderRuntimeOpts,
          });
        } catch (err2) {
          if (!isRpcBindFailure(err2)) throw err2;
          lastBindErr = err2;
        }
      }

      // Auto hard-reset (stop the ggml helpers, as a manual kill would) + HELLO again.
      if (!runtime && peersCanUseLan(peerObjs)) {
        const cause =
          lastBindErr instanceof Error ? lastBindErr.message : lastBindErr;
        console.warn(
          `[leader] LAN HELLO still failing - auto hard-reset helpers (fresh ggml-rpc) and retry…`,
        );
        console.warn(`  cause: ${cause}`);
        runtime = null;
        stopAllLeaderRelayProxies();
        await awaitHelperRpcResets(peerObjs, "hard");
        throwIfBindExpandAbort();
        usedDialOutFallback = true;
        peerList = await resolveRpcPeerList(peerObjs, { forceDialOut: true });
        console.log(
          `shard_attach (after auto hard-reset) peers=${peerList} split=${tensorSplit || "default"}`,
        );
        try {
          runtime = await ensureLeaderRuntime(MODEL, peerList, tensorSplit, {
            requireRelayBytes: peerObjs.some((p) =>
              helperUsesMeteredProxy(p.machineId),
            ),
            helperIds,
            ...leaderRuntimeOpts,
          });
        } catch (err3) {
          if (!isRpcBindFailure(err3)) throw err3;
          lastBindErr = err3;
        }
      }

      if (!runtime) {
        const cause =
          lastBindErr instanceof Error ? lastBindErr.message : lastBindErr;
        runtime = null;
        stopAllLeaderRelayProxies();

        // Same-LAN clusters (incl. after killing one helper) must NOT ship
        // weights through GCP. Hard-reset already ran; schedule backoff rebind.
        if (peersCanUseLan(peerObjs)) {
          console.warn(
            `[leader] LAN RPC bind failed after auto hard-reset - NOT falling back to API relay; ` +
              `will retry LAN automatically…`,
          );
          console.warn(`  cause: ${cause}`);
          throw new Error(
            `LAN RPC bind failed after auto helper hard-reset (will retry). ${cause}`,
          );
        }

        console.warn(
          `[leader] no LAN path available - hard-reset helpers and falling back to API relay…`,
        );
        console.warn(`  cause: ${cause}`);
        await awaitHelperRpcResets(peerObjs, "hard");
        throwIfBindExpandAbort();
        usedRelayFallback = true;
        peerList = await resolveRpcPeerList(peerObjs, { forceRelay: true });
        console.log(
          `shard_attach (relay fallback) peers=${peerList} split=${tensorSplit || "default"}`,
        );
        runtime = await ensureLeaderRuntime(MODEL, peerList, tensorSplit, {
          requireRelayBytes: true,
          helperIds,
          ...leaderRuntimeOpts,
        });
      }
    }
    if (usedDialOutFallback && !usedRelayFallback) {
      console.log(`[leader] bound via LAN dial-out after DIRECT HELLO failure`);
    }
    if (usedRelayFallback) {
      console.log(`[leader] bound via API relay after DIRECT HELLO failure`);
    }
    setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
    modelId = runtime.modelId;
    modelFamily = runtime.modelFamily;
    llamaUrl = runtime.llamaUrl;
    syncSglangGpuWatchdog();
    boundRpcPeers = attachKey;
    boundTensorSplit = splitKey;
    // Cache system+tools into the slot before READY so first/new chats LCP-hit.
    await ensureClientBaseCachedBeforeReady();

    // Hybrid remote only: WebRTC splice before chats. LAN/direct already best.
    if (hybridRpcMode()) {
      const needsUpgrade = peerObjs.some((p) => {
        const path = getHelperRpcPath(p.machineId);
        return path === "relay" || path === undefined;
      });
      if (needsUpgrade) {
        console.log(
          `[hybrid] upgrading remote helpers to WebRTC before accepting chats…`,
        );
        for (const p of peerObjs) {
          const before = getHelperRpcPath(p.machineId);
          if (before === "p2p" || before === "webrtc") continue;
          const ok = await upgradeLeaderRelayToWebRtc({
            helperId: p.machineId,
            sendWebRtcSignal: ({ connId, payload }) => {
              send({
                type: "webrtc_signal",
                toMachineId: p.machineId,
                connId,
                payload,
              });
            },
          });
          const after = getHelperRpcPath(p.machineId);
          if (ok && after === "webrtc") {
            console.log(`[hybrid] helper ${p.machineId} upgraded to WebRTC`);
          } else if (after === "p2p") {
            console.log(`[auto] helper ${p.machineId} on LAN/direct TCP`);
          } else {
            console.warn(
              `[hybrid] helper ${p.machineId} stayed on relay (chat still works)`,
            );
          }
        }
      } else {
        console.log(
          `[auto] all helpers on LAN/direct or WebRTC - no upgrade needed`,
        );
      }
    }

    shardReady = true;
    consecutiveRpcBindFails = 0;
    send(helloPayload());
    send({
      type: "heartbeat",
      status: "idle",
      modelId,
      shardReady: true,
      ...specsFields(),
      ...slotFields(),
    });
    const paths = peerObjs
      .map((p) => {
        const t = getHelperRpcTransport(p.machineId);
        return `${p.machineId.slice(0, 12)}=${rpcTransportLabel(t)}`;
      })
      .join(", ");
    console.log(
      `[leader] status: READY · ${modelId} · ${llamaUrl} · split=${tensorSplit || boundTensorSplit || "?"} · helpers=${peerCount}`,
    );
    console.log(`[leader] status: accepting chats · rpc=${paths || "none"}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (/BIND_ABORT_EXPAND/i.test(msg)) {
      console.log(
        `[leader] aborted mid-ship load - applying expanded helper set next`,
      );
      runtime = null;
      shardReady = false;
      boundRpcPeers = undefined;
      boundTensorSplit = undefined;
      // finally applies pendingAttach - do not scheduleLeaderRebind
    } else {
      console.error("leader bind failed:", msg);
      runtime = null;
      shardReady = false;
      boundRpcPeers = undefined;
      boundTensorSplit = undefined;
      if (isRpcBindFailure(err)) consecutiveRpcBindFails += 1;
      scheduleLeaderRebind();
    }
  } finally {
    startingLeader = false;
    bindingPeerKey = undefined;
    bindingPeerObjs = undefined;
    bindAbortExpand = false;
    // Other handlers may queue an attach while we bind; CFA sees pendingAttach
    // as cleared above, so assert the runtime-possible queued value.
    const queuedAttach = pendingAttach as
      | { peerObjs: AttachPeer[]; tensorSplit?: string }
      | undefined;
    pendingAttach = undefined;
    if (queuedAttach) {
      if (
        shardReady &&
        boundRpcPeers === peerObjsKey(queuedAttach.peerObjs)
      ) {
        // Finished healthy bind - drop split-flicker rebinds for the same helpers.
        console.log(
          `discarding queued rebind - already ready on ${boundRpcPeers} (split flicker ignored)`,
        );
      } else if (
        !shardReady ||
        boundRpcPeers !== peerObjsKey(queuedAttach.peerObjs) ||
        (boundTensorSplit || "") !== (queuedAttach.tensorSplit?.trim() || "")
      ) {
        console.log(
          `applying queued shard_attach → ${queuedAttach.peerObjs.length} helper(s) split=${queuedAttach.tensorSplit || "default"}`,
        );
        void bindLeaderToPeers(
          queuedAttach.peerObjs,
          queuedAttach.tensorSplit,
        ).catch((err) => {
          console.error(err instanceof Error ? err.message : err);
        });
      }
    }
  }
}

function estimateTokens(text: string): number {
  // Conservative vs real llama tokenization (chars/2.6 ≈ slightly high).
  return Math.ceil((text || "").length / 2.6);
}

function messageTokens(m: ChatTurn): number {
  let n = estimateTokens(m.content || "") + 4;
  if (m.tool_calls?.length) {
    n += estimateTokens(JSON.stringify(m.tool_calls)) + 8;
  }
  if (m.tool_call_id) n += 4;
  if (m.name) n += 2;
  return n;
}

function toolsTokenCount(tools: unknown): number {
  if (tools == null) return 0;
  if (Array.isArray(tools) && tools.length === 0) return 0;
  try {
    // Jinja expands tools into the prompt; +64 for template wrappers.
    return estimateTokens(JSON.stringify(tools)) + 64;
  } catch {
    return 0;
  }
}

function messagesTokenCount(messages: ChatTurn[], tools?: unknown): number {
  return (
    messages.reduce((n, m) => n + messageTokens(m), 0) + toolsTokenCount(tools)
  );
}

/**
 * Usable engine context (tokens) for compaction. This is one llama slot
 * (`-c / --parallel`), not the `-c` total and not a separate prompt cap.
 * Prefer the live runtime window over bare `LLAMA_CTX`.
 */
function codingCtxTokens(): number {
  const live = runtime?.contextN;
  if (typeof live === "number" && Number.isFinite(live) && live >= 1024) {
    return Math.max(1024, Math.floor(live));
  }
  const kind = runtime?.runtimeKind || runtimeKind;
  if (isGpuServerRuntime(kind)) {
    // Before ManagedRuntime.contextN is set - still use vLLM resolver, not 64k LLAMA_CTX.
    return Math.max(1024, resolveMaxModelLen());
  }
  const raw = Number(process.env.LLAMA_CTX || "131072") || 131072;
  return Math.max(8192, Math.floor(raw));
}

/**
 * Load shared system+tools KV into the live slot *before* advertising READY.
 * One fake OpenCode chat warm (awaits - first chat should not pay ~10k tools).
 */
async function ensureClientBaseCachedBeforeReady(): Promise<void> {
  if (!llamaUrl) return;
  // vLLM: base-prefix is forced off (APC); skip noisy pre_ready logs.
  if (!basePrefixCacheEnabled()) return;
  const kv = llamaKvTypeFingerprint();
  console.log(
    JSON.stringify({
      event: "base_prefix_pre_ready_start",
      model_id: modelId,
      llama_url: llamaUrl,
    }),
  );
  try {
    await warmClientBaseAfterReady({
      llamaUrl,
      modelId,
      chatTemplate: chatTemplateFingerprintKey(modelId),
      ctx: codingCtxTokens(),
      cacheTypeK: kv.cacheTypeK,
      cacheTypeV: kv.cacheTypeV,
      runtimeKind:
        isGpuServerRuntime(runtimeKind) || isGpuServerRuntime(runtime?.runtimeKind)
          ? (runtime?.runtimeKind === "sglang" || runtimeKind === "sglang"
              ? "sglang"
              : "vllm")
          : runtimeKind,
    });
  } catch (err) {
    console.warn(
      `[base-cache] pre-READY warm failed: ${err instanceof Error ? err.message : err}`,
    );
  }
  console.log(
    JSON.stringify({
      event: "base_prefix_pre_ready_done",
      model_id: modelId,
    }),
  );
}

/** @deprecated name - prefer ensureClientBaseCachedBeforeReady */
function scheduleClientBaseWarmAfterReady() {
  void ensureClientBaseCachedBeforeReady();
}

function maxOutputTokens(): number {
  const raw = Number(process.env.LLAMA_MAX_TOKENS || "4096") || 4096;
  return resolveReservedOutputTokens(raw, codingCtxTokens());
}

/** Stable system prefix actually pinned for KV (excludes replaceable client state). */
const stableSystemBySession = new Map<string, string>();
/** Last transient client-state kind/hash per session (Plan Mode, etc.). */
const transientStateBySession = new Map<
  string,
  {
    kind: string | null;
    hash: string | null;
    ephemeralLatest: string | null;
    anchor: number | null;
  }
>();
/** First pin in a job sees the real segment delta. A later pin in that same job must not overwrite it. */
const segmentDeltaByDebugJob = new Map<string, string[]>();

function pinSessionSystemMessages(
  messages: ChatTurn[],
  sessionId: string | undefined,
  opts?: { claudeCode?: boolean },
): ChatTurn[] {
  const sk = sessionFitKey(sessionId);
  const rawSys = messages.find((m) => m.role === "system")?.content || "";
  const blob = messages.map((m) => m.content || "").join("\n");
  // Claude when flagged, or when mode banners / client-state markers are present
  // (API may have already stripped banners out of the system message).
  const claude =
    opts?.claudeCode === true ||
    /Plan mode is active\.|## Exited Plan Mode|<manthan-client-state\b/.test(
      `${rawSys}\n${blob}`,
    );
  const prevTransient = transientStateBySession.get(sk);
  const pinned = pinSystemWithTransientState({
    messages,
    previousStable: stableSystemBySession.get(sk) ?? null,
    previousTransientKind: prevTransient?.kind,
    previousTransientHash: prevTransient?.hash,
    previousEphemeralLatest: prevTransient?.ephemeralLatest,
    previousTransientAnchor: prevTransient?.anchor,
    extract: claude ? extractClaudeTransientClientState : extractNoTransient,
    scrubTranscript: claude ? scrubClaudeTransientFromTranscript : undefined,
  });
  if (pinned.stableSystem) {
    stableSystemBySession.set(sk, pinned.stableSystem);
  }
  transientStateBySession.set(sk, {
    kind: pinned.debug.transient_kind,
    hash: pinned.debug.transient_hash,
    ephemeralLatest:
      pinned.debug.ephemeral_telemetry_removed > 0
        ? pinned.debug.ephemeral_telemetry_latest
        : (prevTransient?.ephemeralLatest ?? null),
    anchor: pinned.transientAnchor,
  });
  const debugJob = currentManthanDebugJobId();
  const seen = pinned.debug.segments_changed;
  const segments =
    debugJob && segmentDeltaByDebugJob.has(debugJob)
      ? segmentDeltaByDebugJob.get(debugJob)!
      : seen;
  if (debugJob && !segmentDeltaByDebugJob.has(debugJob)) {
    segmentDeltaByDebugJob.clear();
    segmentDeltaByDebugJob.set(debugJob, [...seen]);
  }
  console.log(
    JSON.stringify({
      event: "system_stable_transient",
      session_id: sessionId || null,
      ...pinned.debug,
      segments_changed: segments,
    }),
  );
  if (manthanDebugEnabled()) {
    writeManthanDebugArtifact(
      "system-stable-transient.json",
      {
        session_id: sessionId || null,
        ...pinned.debug,
        segments_changed: segments,
        stable_system_preview: pinned.stableSystem.slice(0, 240),
        transient_preview: pinned.transientState?.text.slice(0, 400) ?? null,
      },
      undefined,
    );
  }
  // Inference messages include current transient; do not use durable strip here
  // (agent has no separate freeze - API already froze durable history).
  return pinned.messages as ChatTurn[];
}

function sessionFitKey(sessionId?: string): string {
  return sessionId && sessionId.trim() ? sessionId.trim() : "_default";
}

function isContextOverflow(text: string): boolean {
  // llama.cpp: exceed_context_size / available context size
  // vLLM / OpenAI-compat: "maximum context length is N" / context_length_exceeded
  return /exceed_context_size|exceeds the available context|n_prompt_tokens|context size|n_ctx|maximum context length|context_length_exceeded|max_model_len|max model len|prompt.?tokens?.{0,40}(exceed|greater|larger)|input tokens?.{0,40}(exceed|greater|larger)/i.test(
    text,
  );
}

function cloneMessages(messages: ChatTurn[]): ChatTurn[] {
  return messages.map((m) => ({
    ...m,
    content: m.content ?? "",
    tool_calls: m.tool_calls ? [...m.tool_calls] : undefined,
  }));
}

/**
 * The messages the engine sees: the job's messages as sent, with the session's
 * stable system pinned. Nothing is trimmed, dropped or rewritten (CTX-AGENT,
 * 2026-11-26), on llama.cpp, MLX, vLLM and SGLang alike.
 *
 * This used to fit the prompt to n_ctx minus the reply reserve on a chars/2.6
 * estimate: strip workspace chrome, cap tool results at 12k chars, drop history
 * from the front, cut bodies to 1,600..400 chars, cut the system to 1,500, and
 * at the end hard-fit to the system plus a clipped last user message. Overflow
 * retries went further (system + last user, cache off). None of it reached the
 * client, which then answered a conversation it had never seen. The engine
 * counts the real tokens; its overflow fails the job and the API answers 400
 * context_length_exceeded.
 */
function fitMessagesForContext(
  messages: ChatTurn[],
  sessionId?: string,
  tools?: unknown,
): ChatTurn[] {
  const working = pinSessionSystemMessages(cloneMessages(messages), sessionId, {
    claudeCode: true,
  });
  const nCtx = codingCtxTokens();
  console.log(
    `[ctx] n_ctx=${nCtx} reserved_output=${maxOutputTokens()}` +
      ` · estimated≈${messagesTokenCount(working, tools)} (sent as is; engine decides)` +
      ` · msgs ${working.length} session=${sessionFitKey(sessionId)}`,
  );
  return working;
}

function stopSequencesForModel(id: string): string[] {
  const s = id.toLowerCase();
  if (/codellama|code-llama|llama-2|llama2/.test(s)) {
    return ["</s>", "[INST]"];
  }
  if (/llama-3|llama3|meta-llama-3/.test(s)) {
    return ["<|eot_id|>", "<|end_of_text|>"];
  }
  if (/qwen|chatml/.test(s)) {
    return ["<|im_end|>", "<|endoftext|>"];
  }
  if (/mistral|mixtral|devstral/.test(s)) {
    return ["</s>", "[INST]"];
  }
  // Prefer model EOS only - do not inject Qwen/ChatML stops into other families.
  return [];
}

function stripLeakedMarkup(text: string): string {
  let content = stripNorthReasoningMarkers(
    stripAssistantMessageWrappers(text),
  );
  const cut = content.search(
    /<\|im_start\|>|<\|im_end\|>|<\/s>\s*\[INST\]|\nUser:|\nAssistant:/i,
  );
  if (cut >= 0) content = content.slice(0, cut).trimEnd();
  return content
    .replace(/<\|im_start\|>\s*(system|user|assistant)?\s*/gi, "")
    .replace(/<\|im_end\|>/gi, "")
    .replace(/<\|endoftext\|>/gi, "")
    .trimEnd();
}

function toLlamaMessages(
  messages: ChatTurn[],
  forModelId: string = modelId,
): Array<Record<string, unknown>> {
  let prepared = ensureToolCallIds(messages);
  if (isMinimaxM27Model(forModelId)) {
    prepared = reshapeMessagesForMinimaxChatTemplate(prepared) as ChatTurn[];
  }
  if (isNemotronCascadeTemplateModel(forModelId)) {
    prepared = reshapeMessagesForNemotronCascadeTemplate(prepared) as ChatTurn[];
  }
  const readsImages = modelAcceptsInput(forModelId, "image");
  // A media part this model cannot read fails the job; it is never dropped. The API refuses such a
  // request before dispatch, so this only guards a job that reached the wrong model. Part types only.
  const unread = prepared.some(
    (m) =>
      Array.isArray(m.content_parts) &&
      m.content_parts.some((p) => {
        const kind = mediaKindOf(p);
        return kind != null && !modelAcceptsInput(forModelId, kind);
      }),
  );
  if (unread) {
    throw new Error(`${forModelId} cannot read an image, file, audio or video part in this job (unsupported_content).`);
  }
  let mapped = prepared.map((m) => {
    const out: Record<string, unknown> = {
      role: m.role,
      // Media parts (OpenAI image_url, ...) for a model declared to read them
      // (shared/model-modalities.ts); a message without content_parts keeps its string.
      content: Array.isArray(m.content_parts) ? wireContent(m) : (m.content ?? ""),
    };
    if (m.tool_calls?.length) out.tool_calls = m.tool_calls;
    // North/Cohere Jinja requires tool_call_id to be defined (not undefined).
    if (m.role === "tool") {
      out.tool_call_id = m.tool_call_id || "missing_tool";
    } else if (m.tool_call_id) {
      out.tool_call_id = m.tool_call_id;
    }
    if (m.name) out.name = m.name;
    // Prior thinking for Cohere/North print_thinking on tool follow-ups.
    if (typeof m.reasoning_content === "string" && m.reasoning_content) {
      out.reasoning_content = m.reasoning_content;
    }
    return out;
  });
  // Never forward image/audio/video parts to text-only recipes (Laguna, MiniMax, …).
  if (!isQwen3OmniModel(forModelId) && !readsImages) {
    mapped = stripMultimodalContentParts(mapped) as typeof mapped;
  }
  return mapped;
}

/** Per-session last rendered llama prompt bytes (for LCP diagnostics). */
const lastLlamaPromptBySession = new Map<string, string>();
/** Last observed cache_n per slot (for cache_before on next request). */
const lastCacheNBySlot = new Map<number, number>();
/** Serialize inference on a slot so retries cannot overlap. */
const slotInferChain = new Map<number, Promise<unknown>>();

async function withSlotLock<T>(
  slotId: number,
  fn: () => Promise<T>,
  owner?: { jobId?: string; sessionId?: string },
): Promise<T> {
  const prev = slotInferChain.get(slotId) ?? Promise.resolve();
  let release!: () => void;
  const gate = new Promise<void>((r) => {
    release = r;
  });
  const next = prev.then(() => gate);
  slotInferChain.set(
    slotId,
    next.catch(() => {}),
  );
  await prev.catch(() => {});
  if (owner?.jobId) {
    slotOwners.set(slotId, {
      jobId: owner.jobId,
      sessionId: owner.sessionId,
      startedAt: Date.now(),
    });
    console.log(
      JSON.stringify({
        event: "slot_acquired",
        slot_id: slotId,
        job_id: owner.jobId,
        session_id: owner.sessionId || null,
        previous_owner_job_id: null,
      }),
    );
  }
  try {
    return await fn();
  } finally {
    if (owner?.jobId && slotOwners.get(slotId)?.jobId === owner.jobId) {
      slotOwners.delete(slotId);
    }
    release();
  }
}

async function streamCompletion(
  messages: ChatTurn[],
  onToken: (token: string) => void,
  signal?: AbortSignal,
  opts?: {
    tools?: unknown;
    tool_choice?: unknown;
    parallel_tool_calls?: unknown;
    temperature?: number;
    max_tokens?: number;
    /** OpenAI reasoning_effort - forwarded to llama ("none" skips thinking). */
    reasoning_effort?: string;
    /** Claude path: return a plan with no tool call. Do not generate again. */
    skipToolAvoidance?: boolean;
    stop?: string | string[];
    responseFormat?: unknown;
    /** llama.cpp GBNF grammar (Claude classifier constrained decoding). */
    grammar?: string;
    classifierConstraintKind?: string;
    jobId?: string;
    sessionId?: string;
    /** Pin llama.cpp slot for KV reuse across session turns. */
    preferredSlotId?: number;
    /** When false, skip llama KV prompt cache (overflow recovery). */
    cachePrompt?: boolean;
    /** Caller cache scope as `cache_salt` (vLLM, SGLang, MLX prefix-cache namespace). Absent: no field. */
    cacheSalt?: string;
    /** Shared stage markers for this job (mutated here). */
    stages?: StageMarks;
    /** Internal: tool-avoidance retry count for this job (0 = first pass). */
    proseRetryAttempt?: number;
    onDelta?: (delta: {
      content?: string | null;
      tool_calls?: OpenAIToolCallDelta[];
      /** Model thinking (North) - display-only reasoning channel. */
      reasoning?: string;
    }) => void;
    /** Pipeline progress for API SSE `event: progress` (never assistant text). */
    onProgress?: (
      stage: "model_loading" | "prompt_eval" | "generation" | "routing",
      detail?: {
        prompt_tokens?: number;
        prompt_tokens_processed?: number;
        prompt_tokens_cached?: number;
        percent?: number;
      },
    ) => void;
  },
): Promise<{
  content: string;
  tool_calls?: OpenAIToolCall[];
  finish_reason: string;
  stop_sequence?: string | null;
  toolObservability?: ToolCallObservability;
  tokensIn?: number;
  tokensOut?: number;
  cachedTokens?: number;
  ttftMs?: number;
  promptMs?: number;
  predictedMs?: number;
  promptN?: number;
  predictedN?: number;
  coldStart?: boolean;
  modelLoad?: boolean;
  modelLoadMs?: number;
  slotId?: number;
  promptHash?: string;
}> {
  // llama.cpp returns 503 while weights are still loading - wait (32B RPC can be long).
  let res: Response | null = null;
  let coldStart = false;
  let modelLoadMs = 0;
  // Laguna's embedded Poolside system → SPECIAL_12 loops (budget never closes).
  let safeMessages = withLagunaSafeSystem(messages);
  if (safeMessages !== messages) {
    console.log(
      `[laguna] swapped system prompt to avoid SPECIAL_12 decode loop` +
        (opts?.jobId ? ` job=${opts.jobId}` : ""),
    );
  }
  const userGuarded = ensureInferenceUserQuery(safeMessages, {
    claudeCode: opts?.skipToolAvoidance === true,
  });
  if (userGuarded !== safeMessages) {
    safeMessages = userGuarded;
    console.log(
      `[qwen-template] appended trailing user for tool-loop jinja` +
        (opts?.jobId ? ` job=${opts.jobId}` : ""),
    );
  }
  const familyStops = stopSequencesForModel(modelId);
  const clientStop = opts?.stop;
  const stops = [
    ...familyStops,
    ...(typeof clientStop === "string"
      ? [clientStop]
      : Array.isArray(clientStop)
        ? clientStop
        : []),
  ].filter((s, i, a) => s && a.indexOf(s) === i);
  const hasTools = Array.isArray(opts?.tools) && opts!.tools!.length > 0;
  // Harmony body shape (no enable_thinking / thinking_token_budget): 120b and 20b.
  const gptOss = isGptOssHarmonyVllmModel(modelId);
  const maxTok = resolveCompletionMaxTokens({
    requested: opts?.max_tokens,
    envCap: maxOutputTokens(),
    nCtx: codingCtxTokens(),
    modelId,
    hasTools,
    reasoningEffort: opts?.reasoning_effort,
  });
  const nemotron = isNemotronCascadeTemplateModel(modelId);
  // Nemotron 3 Ultra is published at the same sampling as Cascade 2.
  const publishedSampling = nemotron || isNemotronUltraSelfhostModel(modelId);
  const temp =
    typeof opts?.temperature === "number" && Number.isFinite(opts.temperature)
      ? opts.temperature
      : publishedSampling
        ? 1
        : 0.7;
  const body: Record<string, unknown> = {
    model: modelId,
    messages: toLlamaMessages(safeMessages),
    stream: true,
    temperature: temp,
    max_tokens: maxTok,
    // Reuse KV for shared prompt prefix across agent turns (needs --parallel 1).
    cache_prompt: opts?.cachePrompt !== false,
    // KV shift reuse for non-prefix identical chunks (pairs with --cache-reuse).
    ...llamaCacheReuseRequestField(),
    // OpenAI-compatible; llama.cpp ignores unknown fields safely.
    stream_options: { include_usage: true },
    // Cascade 2 is published at temperature 1 and top_p 0.95, with no
    // repeat penalty. A client temperature still wins.
    ...(publishedSampling ? { top_p: 0.95 } : repetitionPenaltyFields()),
    ...dryFields(),
    ...(stops.length ? { stop: stops } : {}),
  };
  // vLLM-Omni defaults to text+audio; without this, WAV base64 streams as content.
  if (isQwen3OmniModel(modelId)) {
    body.modalities = [...OMNI_TEXT_ONLY_MODALITIES];
  }
  // Pin slot when session affinity provided a prior id_slot.
  if (
    opts?.preferredSlotId != null &&
    Number.isFinite(opts.preferredSlotId) &&
    opts.preferredSlotId >= 0
  ) {
    body.id_slot = Math.floor(opts.preferredSlotId);
  }
  // Caller isolation for engines with a shared prefix cache (caller-cache-scope.ts). Constant per caller, so a
  // session's prefix still reuses turn after turn; never set for llama.cpp slots or local mode.
  Object.assign(body, cacheSaltField(opts?.cacheSalt ?? null));
  // Structured output. Every runtime we serve takes the OpenAI field directly
  // - vLLM and SGLang constrain decoding from it, llama.cpp turns a schema
  // into a grammar - so it is forwarded rather than translated three ways.
  //
  // Not forwarded alongside tools. Tool calling is already a constraint on the
  // same stream, expressed as its own grammar on llama.cpp, and asking for a
  // second one either errors or quietly wins and eats the tool call. A request
  // carrying both is a client mistake worth ignoring rather than failing on:
  // the tools are what the agent loop needs to keep working.
  if (opts?.responseFormat && !hasTools) {
    body.response_format = opts.responseFormat;
  }
  // Native GBNF (Claude Stage-1 severity classifier). Prefer this over response_format
  // when both are absent of tools - grammar is the exact schema Claude asked for.
  if (typeof opts?.grammar === "string" && opts.grammar.trim() && !hasTools) {
    body.grammar = opts.grammar;
  }
  // Per-request thinking control: llama-server b10223+ honors OpenAI
  // reasoning_effort ("none" → template pre-closes the thinking block).
  if (opts?.reasoning_effort) body.reasoning_effort = opts.reasoning_effort;
  // Bind reasoning budget for templates (Laguna) whose parser omits think tags.
  // Without these, CLI --reasoning-budget never attaches the sampler.
  // Kilo reasoningEffort (none|low|medium|high) → per-request token budget.
  const reasoningBudget = capReasoningBudgetFieldsForMaxTokens(
    llamaReasoningBudgetFields({
      reasoningEffort: opts?.reasoning_effort,
      modelId,
    }),
    maxTok,
  );
  if (reasoningBudget) Object.assign(body, reasoningBudget);
  const thinkingOn =
    reasoningBudget != null &&
    (reasoningBudget.chat_template_kwargs as { enable_thinking?: boolean } | undefined)
      ?.enable_thinking === true;
  // vLLM Laguna: keep reasoning_effort + chat_template_kwargs.enable_thinking;
  // drop llama.cpp-only sampler / KV fields.
  if (isGpuServerRuntime(runtimeKind) || isGpuServerRuntime(runtime?.runtimeKind)) {
    delete body.cache_prompt;
    delete body.id_slot;
    for (const k of Object.keys(body)) {
      if (k.startsWith("reasoning_budget") || k === "reasoning_format") {
        delete body[k];
      }
    }
    // gpt-oss Harmony: only reasoning_effort. Laguna enable_thinking /
    // thinking_token_budget do not apply and can fight the template.
    if (!gptOss) {
      if (reasoningBudget?.chat_template_kwargs) {
        body.chat_template_kwargs = reasoningBudget.chat_template_kwargs;
      }
      // MiniMax M2.7 on vLLM 0.28: default LLAMA_REASONING=on + enable_thinking
      // (and thinking_token_budget) returns empty content. Only enable when the
      // client sends an explicit non-none reasoning_effort.
      if (isMinimaxM27Model(modelId)) {
        const effort = String(opts?.reasoning_effort || "")
          .trim()
          .toLowerCase();
        const wantThink =
          Boolean(effort) && !/^(none|off|minimal)$/.test(effort);
        body.chat_template_kwargs = { enable_thinking: wantThink };
      }
      // Cap think tokens (vLLM: thinking_token_budget; SGLang Qwen3.5: custom_logit_processor).
      const thinkBudget = Number(reasoningBudget?.reasoning_budget_tokens);
      const isSglangQwen35 =
        (runtime?.runtimeKind === "sglang" || runtimeKind === "sglang") &&
        isQwen35_122bA10bModel(modelId);
      if (
        thinkingOn &&
        thinkBudget > 0 &&
        shouldSendVllmThinkingTokenBudget(modelId) &&
        !isSglangQwen35
      ) {
        body.thinking_token_budget = thinkBudget;
      }
      if (
        isSglangQwen35 &&
        thinkingOn &&
        thinkBudget > 0 &&
        shouldSendSglangThinkingBudget(modelId)
      ) {
        attachSglangQwen35ThinkingBudgetFields(body, thinkBudget);
      }
    } else {
      delete body.chat_template_kwargs;
    }
    // GLM-5.3 self-host: the template reads only reasoning_effort (low|high, else Max) and
    // never enable_thinking, so the generic enable_thinking:false would claim "off" while
    // the model thinks. DeepSeek-V4-Flash-0731: vLLM derives enable_thinking from
    // reasoning_effort for both the renderer and the reasoning parser. Both send
    // reasoning_effort alone (shared/model-capabilities.ts has the upstream evidence).
    if (selfhostSendsReasoningEffortOnly(modelId)) {
      delete body.chat_template_kwargs;
      delete body.thinking_token_budget;
    }
    // Nemotron 3 Ultra self-host: its template reads enable_thinking and medium_effort only.
    if (isNemotronUltraSelfhostModel(modelId)) {
      body.chat_template_kwargs = nemotronUltraSelfhostTemplateKwargs(opts?.reasoning_effort);
      delete body.reasoning_effort;
      delete body.thinking_token_budget;
    }
  }
  // Forward tools / tool_choice / parallel_tool_calls for OpenAI clients.
  // Never send tools:[] - vLLM / Laguna reject empty arrays (omit the field).
  // Sanitize schemas for llama.cpp grammar (Kilo patterns often lack ^…$).
  const llamaTools = toolsForUpstreamRequest(opts?.tools);
  const isGpuUpstreamBody =
    isGpuServerRuntime(runtimeKind) || isGpuServerRuntime(runtime?.runtimeKind);
  const upstreamRuntimeKind =
    runtime?.runtimeKind === "sglang" || runtimeKind === "sglang"
      ? "sglang"
      : isGpuUpstreamBody
        ? "vllm"
        : runtimeKind;
  const upstreamToolChoice = toolChoiceForUpstream({
    toolChoice: opts?.tool_choice,
    modelId,
    runtimeKind: upstreamRuntimeKind,
  });
  attachToolsToUpstreamBody(body, {
    tools: opts?.tools,
    tool_choice: upstreamToolChoice,
    parallel_tool_calls: opts?.parallel_tool_calls,
  });
  // Ask llama.cpp to parse Hermes/Qwen/Mistral tool markup into delta.tool_calls.
  if (hasTools) body.parse_tool_calls = true;
  // SGLang gpt-oss (official tool-parser notes): keep special tokens / <|call|>
  // so the detector can emit structured tool_calls instead of truncated text.
  if (
    hasTools &&
    upstreamRuntimeKind === "sglang" &&
    isGptOss120bVllmModel(modelId)
  ) {
    body.no_stop_trim = true;
    body.skip_special_tokens = false;
  }
  if (upstreamRuntimeKind === "sglang" && opts?.jobId) {
    attachSglangRequestRid(body, opts.jobId);
    rememberJobLlamaTask(opts.jobId, {
      llamaTaskId: sglangRidForJob(opts.jobId),
    });
  }

  const toolNames = (() => {
    if (!Array.isArray(llamaTools)) return [];
    return llamaTools
      .map((t) => {
        if (!t || typeof t !== "object") return null;
        const fn = (t as { function?: { name?: string } }).function;
        return typeof fn?.name === "string" ? fn.name : null;
      })
      .filter((n): n is string => !!n);
  })();
  const jobTag = opts?.jobId ? `job=${opts.jobId}` : "job=?";
  const sessTag = opts?.sessionId ? ` session=${opts.sessionId}` : "";
  console.log(
    `[tools] ${jobTag}${sessTag} tools=${toolNames.length}` +
      (toolNames.length
        ? ` [${toolNames.slice(0, 12).join(", ")}${toolNames.length > 12 ? ", …" : ""}]`
        : "") +
      ` tool_choice_in=${JSON.stringify(opts?.tool_choice ?? null)}` +
      ` tool_choice_up=${JSON.stringify(upstreamToolChoice ?? null)}` +
      ` → sanitized + forwarded to llama /v1/chat/completions`,
  );

  const tBodyBuilt = Date.now();
  opts?.stages?.mark("prompt_body_built", tBodyBuilt);

  // Exact rendered prompt LCP vs prior turn (closest to what llama tokenizes).
  const renderedBytes = renderPromptBytes(
    safeMessages,
    llamaTools,
    llamaTools !== undefined ? upstreamToolChoice : undefined,
  );
  const sk = sessionFitKey(opts?.sessionId);
  const prevBytes = lastLlamaPromptBySession.get(sk);
  const lcpDiag = diagnosePromptLcp({
    previousBytes: prevBytes,
    currentBytes: renderedBytes,
    currentMessages: safeMessages,
  });
  const tLcpDone = Date.now();
  opts?.stages?.mark("lcp_diag_done", tLcpDone);
  console.log(
    JSON.stringify(
      promptLcpLogFields(lcpDiag, {
        job_id: opts?.jobId || null,
        session_id: opts?.sessionId || null,
        id_slot: body.id_slot ?? null,
        side: "agent_llama_body",
      }),
    ),
  );
  lastLlamaPromptBySession.set(sk, renderedBytes);
  // Char estimate of the rendered template - llama /slots n_prompt_tokens
  // during prefill is often just the current n_batch chunk, not this total.
  const expectedPromptTokens = Math.max(
    1,
    Math.ceil(estimateTokens(renderedBytes) * 1.08),
  );

  // Callers that run a job pass a lane (a vLLM lane, or llama.cpp's affinity
  // slot); direct callers without one share slot 0. The LLAMA_PARALLEL branch
  // that used to sit here returned 0 either way, which is how every GPU job
  // ended up serialized on one lock.
  const pinnedSlot =
    opts?.preferredSlotId != null &&
    Number.isFinite(opts.preferredSlotId) &&
    opts.preferredSlotId >= 0
      ? Math.floor(opts.preferredSlotId)
      : 0;

  const firstPass = await withSlotLock(
    pinnedSlot,
    async () => {
  const cacheBefore = lastCacheNBySlot.get(pinnedSlot) ?? null;
  const startedAt = Date.now();
  slotTimeline.record({
    ts: startedAt,
    slotId: pinnedSlot,
    requestId: opts?.jobId,
    interactionId: opts?.jobId,
    sessionId: opts?.sessionId,
    requestType: "chat_completion",
    promptHash: lcpDiag.promptHash,
    lcpTokens: lcpDiag.lcpTokens,
    cacheBefore,
    startedAt,
    affinityHit: undefined,
    kvReason: null,
    note: "llama_fetch_start",
  });

  const t0 = Date.now();
  let ttftMs: number | undefined;
  let loadWaitStarted: number | undefined;
  const busyBefore = new Set(await listBusyLlamaSlots(llamaUrl));
  opts?.stages?.mark("llama_fetch_start", t0);
  opts?.onProgress?.(
    "prompt_eval",
    resolvePrefillProgress({ expectedTotal: expectedPromptTokens }) ?? undefined,
  );

  // Short grace for a load that is about to finish; beyond it, fail fast with
  // a model_loading error so the API can 503 the client immediately instead
  // of holding a dead stream until the TTFT timeout.
  const loadingGraceMs = Math.max(
    5_000,
    Number(process.env.MODEL_LOADING_GRACE_MS || "20000") || 20_000,
  );
  let debugSession: ManthanDebugSession | null = null;
  for (let i = 0; i < 120; i++) {
    if (signal?.aborted) {
      throw new Error("Generation stopped.");
    }
    // Never serialize tools:[] - vLLM rejects empty arrays.
    scrubEmptyToolsFromUpstreamBody(body);
    const payload = JSON.stringify(body);
    if (i === 0) {
      debugSession = openManthanDebugSession(
        opts?.jobId,
        process.env,
        process.cwd(),
        llamaPresetRuntime(modelId),
      );
      debugSession?.writeRequest(payload);
      if (debugSession) console.log(`[manthan] debug session ${debugSession.dir}`);
    }
    res = await fetch(`${llamaUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: payload,
      // Bun ends a silent fetch after 5 minutes. A cold prompt on a long launch context can be read for
      // longer before the first token; the job's own cancel and the API's limits still end it.
      ...(isLongLaunchContext(modelId, codingCtxTokens()) ? { timeout: false } : {}),
    });
    if (res.status !== 503) break;
    const text = await res.text().catch(() => "");
    if (!/loading model|unavailable/i.test(text) && text.length > 0) break;
    coldStart = true;
    opts?.onProgress?.("model_loading");
    if (loadWaitStarted == null) loadWaitStarted = t0;
    if (Date.now() - t0 >= loadingGraceMs) {
      throw new Error(
        `model_loading: the model is still loading (waited ${Math.round((Date.now() - t0) / 1000)}s) - retry in a few minutes`,
      );
    }
    console.warn(`llama still loading (503) - retry ${i + 1}/120`);
    await Bun.sleep(2500);
  }
  if (coldStart && loadWaitStarted != null) {
    modelLoadMs = Math.max(0, Date.now() - loadWaitStarted);
  }
  opts?.stages?.mark("model_load_done");
  opts?.stages?.mark("prompt_eval_start");
  opts?.onProgress?.(
    "prompt_eval",
    resolvePrefillProgress({ expectedTotal: expectedPromptTokens }) ?? undefined,
  );

  if (!res) throw new Error("llama-server: no response");

  if (!res.ok) {
    const text = await res.text();
    throw new Error(`llama-server ${res.status}: ${text}`);
  }

  if (!res.body) throw new Error("llama-server returned empty body");

  // Live prefill % from llama /slots while the stream waits on first token.
  // vLLM has no /slots - skip (progress falls back to expected-token estimate).
  let stopSlotPoll = false;
  const slotPoll = (async () => {
    if (!isLlamaSlotsApiEnabled()) return;
    const prefer =
      opts?.preferredSlotId != null && Number.isFinite(opts.preferredSlotId)
        ? Math.floor(opts.preferredSlotId)
        : 0;
    let lastKey = "";
    while (!stopSlotPoll && !signal?.aborted) {
      try {
        const slotRes = await fetch(`${llamaUrl}/slots`, {
          signal: AbortSignal.timeout(2000),
        });
        if (slotRes.ok) {
          const slots = (await slotRes.json()) as Array<{
            id?: number;
            n_prompt_tokens?: number;
            n_prompt_tokens_processed?: number;
            n_prompt_tokens_cache?: number;
            pp_progress?: number;
            is_processing?: boolean;
          }>;
          const s =
            slots.find((x) => x.id === prefer) ??
            slots.find((x) => x.is_processing) ??
            slots[0];
          const snap = resolvePrefillProgress({
            expectedTotal: expectedPromptTokens,
            slot: s,
          });
          if (snap && snap.prompt_tokens > 0) {
            const key = `${snap.prompt_tokens_processed}/${snap.prompt_tokens}/${snap.percent}`;
            if (key !== lastKey) {
              lastKey = key;
              opts?.onProgress?.("prompt_eval", snap);
            }
          }
        }
      } catch {
        // ignore transient slot poll errors
      }
      await Bun.sleep(400);
    }
  })();

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let content = "";
  let toolCalls: OpenAIToolCall[] = [];
  let sawStructuredToolCalls = false;
  let streamedXmlTools = false;
  let streamedContentLive = false;
  const toolCtx = buildToolCallingContext({
    modelId,
    tools: opts?.tools,
    toolChoice: opts?.tool_choice,
    parallelToolCalls: opts?.parallel_tool_calls,
  });
  const streamAdapter = hasTools
    ? createToolStreamAdapter(toolCtx)
    : null;
  // llama.cpp closer-only templates (Laguna): assume think until </think>.
  // Bare qwen3.5-4b as main chat often never emits </think> - assumeThinking
  // would swallow the whole answer into reasoning (UI: think live, answer empty/final).
  const isVllmUpstream =
    isGpuServerRuntime(runtimeKind) || isGpuServerRuntime(runtime?.runtimeKind);
  const thinkOpen =
    typeof reasoningBudget?.reasoning_budget_start_tag === "string"
      ? reasoningBudget.reasoning_budget_start_tag
      : "<think>";
  const thinkClose =
    typeof reasoningBudget?.reasoning_budget_end_tag === "string"
      ? reasoningBudget.reasoning_budget_end_tag
      : "</think>";
  // Closer-only templates already opened <think>. Gemma prints both tags.
  const assumeCloserOnlyThink =
    thinkingOn &&
    thinkOpen === "<think>" &&
    !isVllmUpstream &&
    !/^qwen3\.5-4b$/i.test(String(modelId || "").replace(/-sidecar$/i, ""));
  const thinkGate = thinkingOn
    ? createThinkContentGate({
        assumeThinking: assumeCloserOnlyThink,
        openTag: thinkOpen,
        closeTag: thinkClose,
      })
    : null;
  // gpt-oss Harmony: control sequences that the upstream parser missed never
  // reach the answer channel (analysis -> reasoning, final -> content).
  const harmonyGate = splitsHarmonyMarkersFromContent(modelId)
    ? createHarmonyContentSplitter()
    : null;
  console.log(
    `[tools] adapter=${selectModelToolAdapter(modelId).id}` +
      ` tools_received=[${toolCtx.tools.map((t) => t.name).join(", ")}]` +
      ` stream=true live_text=${hasTools ? "incremental" : "onToken"}` +
      ` think_assume=${assumeCloserOnlyThink}`,
  );
  let finishReason = "stop";
  let rawFinishReason: string | null = null;
  let rawContent = "";
  let rawReasoning = "";
  let rawToolCalls: OpenAIToolCall[] = [];
  let rawUsage: unknown = null;
  let stopSequence: string | null = null;
  let tokensIn: number | undefined;
  let tokensOut: number | undefined;
  let cachedTokens: number | undefined;
  let reasoningChars = 0;
  let reasoningAcc = "";
  let llamaTaskId: string | undefined;
  let timings: {
    prompt_n?: number;
    prompt_ms?: number;
    prompt_per_second?: number;
    predicted_n?: number;
    predicted_ms?: number;
    predicted_per_second?: number;
    cache_n?: number;
  } | null = null;

  const streamTiming = {
    llama_request_started_at: t0,
    first_raw_llama_sse_at: null as number | null,
    first_raw_content_at: null as number | null,
    first_content_token_at: null as number | null,
    first_reasoning_token_at: null as number | null,
    first_tool_call_fragment_at: null as number | null,
    first_downstream_sse_at: null as number | null,
    llama_generation_completed_at: null as number | null,
  };

  const noteDownstream = () => {
    if (streamTiming.first_downstream_sse_at == null) {
      streamTiming.first_downstream_sse_at = Date.now();
      opts?.stages?.mark("first_downstream_sse");
    }
  };

  const emitLive = (delta: {
    content?: string | null;
    tool_calls?: OpenAIToolCallDelta[];
    reasoning?: string;
  }) => {
    const hasContent = !!(delta.content && delta.content.length > 0);
    const hasToolsDelta = !!(delta.tool_calls && delta.tool_calls.length > 0);
    const hasReasoning = !!(delta.reasoning && delta.reasoning.length > 0);
    if (!hasContent && !hasToolsDelta && !hasReasoning) return;
    if (hasReasoning && !hasContent && !hasToolsDelta) {
      // Thinking channel: downstream-visible for the UI, but does NOT count
      // as TTFT / first_token (those track the first answer/tool token).
      if (streamTiming.first_reasoning_token_at == null) {
        streamTiming.first_reasoning_token_at = Date.now();
        opts?.stages?.mark("first_reasoning_token");
        opts?.onProgress?.("generation");
      }
      noteDownstream();
      reasoningAcc += delta.reasoning || "";
      opts?.onDelta?.({ reasoning: delta.reasoning });
      return;
    }
    // TTFT / first_token = first *downstream-visible* emit (after North
    // thinking / free-prose hold). Raw llama content is marked separately.
    if (ttftMs == null) {
      ttftMs = Date.now() - t0;
      opts?.stages?.mark("first_token");
      stopSlotPoll = true;
    }
    if (hasContent) {
      streamedContentLive = true;
      if (streamTiming.first_content_token_at == null) {
        streamTiming.first_content_token_at = Date.now();
        opts?.stages?.mark("first_content_token");
        opts?.onProgress?.("generation");
      }
    }
    if (hasToolsDelta && streamTiming.first_tool_call_fragment_at == null) {
      streamTiming.first_tool_call_fragment_at = Date.now();
      opts?.stages?.mark("first_tool_call_fragment");
      opts?.onProgress?.("generation");
    }
    noteDownstream();
    // Prefer onDelta for all live chunks (content + tool_calls). Using both
    // onToken and onDelta would double-append in the API stream buffer.
    if (opts?.onDelta) {
      opts.onDelta(delta);
    } else if (hasContent) {
      onToken(delta.content!);
    }
  };

  // Map this job to newly-busy slots (and completion id when present).
  if (opts?.jobId) {
    const busyNow = await listBusyLlamaSlots(llamaUrl);
    const newSlots = busyNow.filter((id) => !busyBefore.has(id));
    rememberJobLlamaTask(opts.jobId, {
      slotIds: newSlots.length > 0 ? newSlots : busyNow,
    });
    const mapped = newSlots.length > 0 ? newSlots : busyNow;
    if (mapped.length > 0) {
      uxJobUpdateSlots({ jobId: opts.jobId, slotIds: mapped });
    }
  }

  const writeDebugFinal = () => {
    debugSession?.writeFinalResponse({
      content: rawContent,
      reasoning_content: rawReasoning,
      tool_calls: rawToolCalls,
      finish_reason: rawFinishReason,
      usage: rawUsage,
    });
  };

  // One answer-channel token through think gate, control-loop guard, and the
  // tool stream adapter. Harmony-split pieces land here too.
  const processAnswerToken = (token: string) => {
    let gated: ThinkContentEmit[];
    if (thinkGate) {
      gated = thinkGate.push(token);
    } else if (/^\s*<\/think>\s*$/i.test(token)) {
      gated = [];
    } else {
      const cleanedOnly = stripThinkTags(token);
      gated = cleanedOnly.length ? [{ content: cleanedOnly }] : [];
    }
    for (const piece of gated) {
      if (piece.reasoning && piece.reasoning.length > 0) {
        reasoningChars += piece.reasoning.length;
        emitLive({ reasoning: piece.reasoning });
      }
      const cleanedTok = piece.content;
      if (typeof cleanedTok !== "string" || !cleanedTok.length) continue;
      if (process.env.STREAM_CHUNK_DEBUG === "1") {
        console.log(
          JSON.stringify({
            event: "llama_sse_delta_content",
            job_id: opts?.jobId ?? null,
            content: cleanedTok,
          }),
        );
      }
      // Raw model bytes (may be held thinking / intention - not TTFT).
      if (streamTiming.first_raw_content_at == null) {
        streamTiming.first_raw_content_at = Date.now();
        opts?.stages?.mark(
          "first_raw_content",
          streamTiming.first_raw_content_at,
        );
      }
      content += cleanedTok;
      // ngram/RPC failure: endless ASCII 0x1c (or other C0) spam.
      // Detect both majority-control and a clean prefix then trailing loop.
      if (content.length >= 24) {
        let ctrl = 0;
        for (let i = 0; i < content.length; i++) {
          const c = content.charCodeAt(i);
          if (c < 32 && c !== 9 && c !== 10 && c !== 13) ctrl++;
        }
        let trailing = 0;
        for (let i = content.length - 1; i >= 0; i--) {
          const c = content.charCodeAt(i);
          if (c < 32 && c !== 9 && c !== 10 && c !== 13) trailing++;
          else break;
        }
        if (ctrl / content.length > 0.5 || trailing >= 24) {
          throw new Error(
            "Generation stopped: model emitted control-character loop " +
              "(often North/IQuest + ngram-mod or corrupt RPC shard). " +
              "Set LLAMA_SPEC=0 and reload leader.",
          );
        }
      }
      if (!hasTools || !streamAdapter) {
        emitLive({ content: cleanedTok });
      } else {
        // Incremental parse: emit confirmed text / tool fragments live.
        // Buffer only ambiguous tool-markup prefixes inside the adapter.
        const emits = streamAdapter.onContentToken(cleanedTok);
        for (const em of emits) {
          if (typeof em.reasoning === "string" && em.reasoning.length > 0) {
            emitLive({ reasoning: em.reasoning });
          }
          if (em.tool_calls?.length) {
            streamedXmlTools = true;
            toolCalls = accumulateToolCallDeltas(
              toolCalls,
              em.tool_calls,
            );
            emitLive({ tool_calls: em.tool_calls });
          }
          if (typeof em.content === "string" && em.content.length > 0) {
            if (process.env.STREAM_CHUNK_DEBUG === "1") {
              console.log(
                JSON.stringify({
                  event: "adapter_emit_content",
                  job_id: opts?.jobId ?? null,
                  content: em.content,
                }),
              );
            }
            emitLive({ content: em.content });
          }
        }
      }
    }
  };
  const processHarmonyPieces = (
    pieces: Array<{ reasoning?: string; content?: string }>,
  ) => {
    for (const hp of pieces) {
      if (hp.reasoning && hp.reasoning.length > 0) {
        reasoningChars += hp.reasoning.length;
        emitLive({ reasoning: hp.reasoning });
      }
      if (hp.content && hp.content.length > 0) processAnswerToken(hp.content);
    }
  };

  try {
    while (true) {
      if (signal?.aborted) {
        try {
          await reader.cancel();
        } catch {
          // ignore
        }
        throw new Error("Generation stopped.");
      }
      // Don't block forever on prefill: race abort so Stop cancels the body
      // reader immediately (fetch abort alone can lag on RPC Metal).
      const readResult = await new Promise<
        ReadableStreamReadResult<Uint8Array>
      >((resolve, reject) => {
        if (signal?.aborted) {
          reject(new Error("Generation stopped."));
          return;
        }
        const onAbort = () => {
          void reader.cancel().catch(() => {});
          reject(new Error("Generation stopped."));
        };
        signal?.addEventListener("abort", onAbort, { once: true });
        reader
          .read()
          .then((r) => {
            signal?.removeEventListener("abort", onAbort);
            resolve(r as ReadableStreamReadResult<Uint8Array>);
          })
          .catch((err) => {
            signal?.removeEventListener("abort", onAbort);
            reject(err);
          });
      });
      const { done, value } = readResult;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        debugSession?.appendRawSseLine(line);
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (data === "[DONE]") continue;
        try {
          const json = JSON.parse(data) as {
            id?: string;
            task_id?: number | string;
            slot_id?: number;
            /** vLLM-Omni stream: "text" | "audio" when modalities include audio. */
            modality?: string;
            error?: { message?: string };
            prompt_progress?: {
              total?: number;
              processed?: number;
              cache?: number;
              time_ms?: number;
            };
            choices?: Array<{
              delta?: {
                content?: string | null;
                /** llama.cpp jinja / DeepSeek-style thinking field. */
                reasoning_content?: string | null;
                /** vLLM `--reasoning-parser` (poolside_v1) uses this name. */
                reasoning?: string | null;
                tool_calls?: OpenAIToolCallDelta[];
              };
              finish_reason?: string | null;
              /** vLLM reports the matched stop string here; SGLang uses matched_stop. */
              stop_reason?: string | number | null;
              matched_stop?: string | number | null;
            }>;
            usage?: {
              prompt_tokens?: number;
              completion_tokens?: number;
              prompt_tokens_details?: { cached_tokens?: number };
              /** Some older OpenAI-compat builds; prefer prompt_tokens_details. */
              num_cached_tokens?: number;
            };
            timings?: {
              prompt_n?: number;
              prompt_ms?: number;
              prompt_per_second?: number;
              predicted_n?: number;
              predicted_ms?: number;
              predicted_per_second?: number;
              cache_n?: number;
            };
          };
          if (String(json.modality || "").toLowerCase() === "audio") {
            continue;
          }
          const mlxError =
            json.error && typeof json.error === "object"
              ? String(json.error.message || "MLX generation failed")
              : "";
          if (mlxError.startsWith("MLX generation failed")) {
            throw new Error(mlxError);
          }
          const sseProgress = json.prompt_progress;
          if (
            sseProgress &&
            (Number(sseProgress.total) > 0 ||
              Number(sseProgress.processed) > 0 ||
              Number(sseProgress.cache) > 0)
          ) {
            const snap = resolvePrefillProgress({
              expectedTotal: expectedPromptTokens,
              sse: sseProgress,
            });
            if (snap) opts?.onProgress?.("prompt_eval", snap);
          }
          const peekChoice = json.choices?.[0];
          const peekDelta = peekChoice?.delta;
          const isPrefillOnly =
            !!sseProgress &&
            !(
              (typeof peekDelta?.content === "string" &&
                peekDelta.content.length > 0) ||
              sseReasoningDeltaText(peekDelta).length > 0 ||
              (peekDelta?.tool_calls && peekDelta.tool_calls.length > 0) ||
              peekChoice?.finish_reason ||
              json.usage
            );
          if (!isPrefillOnly && streamTiming.first_raw_llama_sse_at == null) {
            const now = Date.now();
            streamTiming.first_raw_llama_sse_at = now;
            // llama only emits SSE after prompt eval completes (unless
            // prompt_progress chunks arrive during prefill).
            opts?.stages?.mark("prompt_eval_done", now);
            opts?.stages?.mark("first_raw_llama_sse", now);
          }
          if (json.timings) timings = json.timings;
          if (opts?.jobId) {
            if (typeof json.id === "string" && json.id && !llamaTaskId) {
              llamaTaskId = json.id;
              rememberJobLlamaTask(opts.jobId, { llamaTaskId });
              console.log(
                JSON.stringify({
                  event: "llama_task_id",
                  job_id: opts.jobId,
                  llama_task_id: llamaTaskId,
                }),
              );
            }
            if (json.slot_id != null && Number.isFinite(Number(json.slot_id))) {
              rememberJobLlamaTask(opts.jobId, {
                slotIds: [Number(json.slot_id)],
              });
              uxJobUpdateSlots({
                jobId: opts.jobId,
                slotIds: [Number(json.slot_id)],
              });
            }
            if (
              json.task_id != null &&
              !llamaTaskId &&
              (typeof json.task_id === "string" ||
                typeof json.task_id === "number")
            ) {
              llamaTaskId = String(json.task_id);
              rememberJobLlamaTask(opts.jobId, { llamaTaskId });
            }
          }
          const choice = json.choices?.[0];
          const delta = choice?.delta;
          if (typeof delta?.content === "string" && delta.content.length > 0) {
            rawContent += delta.content;
          }
          const rawReasonDelta = delta?.reasoning_content ?? delta?.reasoning;
          if (typeof rawReasonDelta === "string" && rawReasonDelta.length > 0) {
            rawReasoning += rawReasonDelta;
          }
          if (delta?.tool_calls?.length) {
            rawToolCalls = accumulateToolCallDeltas(rawToolCalls, delta.tool_calls);
          }
          if (json.usage) rawUsage = json.usage;
          if (choice?.finish_reason) {
            rawFinishReason = choice.finish_reason;
            finishReason = choice.finish_reason;
            // Anthropic strips the stop string from the text, so this field is
            // the only place a caller can learn which sequence ended the reply.
            // A token id here is not a stop sequence and is left alone.
            for (const v of [choice.stop_reason, choice.matched_stop]) {
              if (typeof v === "string" && v) {
                stopSequence = v;
                break;
              }
            }
          }
          // llama.cpp → delta.reasoning_content; vLLM poolside_v1 → delta.reasoning.
          // Forward either on the display-only reasoning channel (cohere adapter
          // covers marker leaks when parsers miss).
          const reasoningTok = stripThinkTags(sseReasoningDeltaText(delta));
          if (reasoningTok.length > 0) {
            thinkGate?.noteUpstreamReasoning();
            reasoningChars += reasoningTok.length;
            emitLive({ reasoning: reasoningTok });
          }
          const token = delta?.content;
          // Preserve whitespace-only tokens (truthy for any non-empty string).
          if (
            typeof token === "string" &&
            token.length > 0 &&
            !isOmniAudioContentDelta(token, json.modality)
          ) {
            if (harmonyGate) {
              processHarmonyPieces(harmonyGate.push(token));
            } else {
              processAnswerToken(token);
            }
          }
          if (delta?.tool_calls?.length) {
            sawStructuredToolCalls = true;
            streamAdapter?.onNativeToolCallDeltas(delta.tool_calls);
            toolCalls = accumulateToolCallDeltas(toolCalls, delta.tool_calls);
            emitLive({ tool_calls: delta.tool_calls });
            // Native tool_calls path: any later plain content streams immediately.
          }
          if (json.usage) {
            if (json.usage.prompt_tokens != null) {
              tokensIn = json.usage.prompt_tokens;
            }
            if (json.usage.completion_tokens != null) {
              tokensOut = json.usage.completion_tokens;
            }
            const usageCached =
              json.usage.prompt_tokens_details?.cached_tokens ??
              json.usage.num_cached_tokens;
            if (usageCached != null && Number.isFinite(Number(usageCached))) {
              cachedTokens = Math.max(0, Math.floor(Number(usageCached)));
            }
          }
        } catch (err) {
          if (
            err instanceof Error &&
            err.message.startsWith("MLX generation failed")
          ) {
            throw err;
          }
          // ignore partial json
        }
      }
    }
    if (buffer) debugSession?.appendRawSseLine(buffer);
  } catch (err) {
    stopSlotPoll = true;
    void slotPoll;
    if (buffer) debugSession?.appendRawSseLine(buffer);
    writeDebugFinal();
    if (signal?.aborted || (err instanceof Error && /Generation stopped/i.test(err.message))) {
      throw new Error("Generation stopped.");
    }
    if (err instanceof Error && /abort/i.test(err.message)) {
      throw new Error("Generation stopped.");
    }
    throw err;
  }

  stopSlotPoll = true;
  void slotPoll;
  writeDebugFinal();
  streamTiming.llama_generation_completed_at = Date.now();
  opts?.stages?.mark("llama_generation_completed");
  if (harmonyGate) {
    processHarmonyPieces(harmonyGate.flush());
    if (harmonyGate.stats.markers > 0) {
      console.warn(
        JSON.stringify({
          event: "harmony_markers_split_from_content",
          job_id: opts?.jobId ?? null,
          session_id: opts?.sessionId ?? null,
          model_id: modelId,
          runtime: upstreamRuntimeKind,
          ...harmonyGate.stats,
          tip: "upstream gpt-oss reasoning parser left Harmony markup on delta.content",
        }),
      );
    }
  }
  if (thinkGate) {
    for (const piece of thinkGate.flush()) {
      if (piece.reasoning && piece.reasoning.length > 0) {
        reasoningChars += piece.reasoning.length;
        emitLive({ reasoning: piece.reasoning });
      }
      if (piece.content && piece.content.length > 0) {
        content += piece.content;
        if (!hasTools || !streamAdapter) {
          emitLive({ content: piece.content });
        } else {
          const emits = streamAdapter.onContentToken(piece.content);
          for (const em of emits) {
            if (typeof em.reasoning === "string" && em.reasoning.length > 0) {
              emitLive({ reasoning: em.reasoning });
            }
            if (em.tool_calls?.length) {
              streamedXmlTools = true;
              toolCalls = accumulateToolCallDeltas(toolCalls, em.tool_calls);
              emitLive({ tool_calls: em.tool_calls });
            }
            if (typeof em.content === "string" && em.content.length > 0) {
              emitLive({ content: em.content });
            }
          }
        }
      }
    }
  }
  if (thinkingOn) {
    const leaked = extractReasoningLeak(content);
    if (leaked.reasoning && reasoningChars === 0) {
      reasoningChars += leaked.reasoning.length;
      emitLive({ reasoning: leaked.reasoning });
      console.log(
        JSON.stringify({
          event: "thinking_salvaged_from_content",
          job_id: opts?.jobId ?? null,
          session_id: opts?.sessionId ?? null,
          reasoning_chars: leaked.reasoning.length,
        }),
      );
    } else if (reasoningChars === 0) {
      console.warn(
        JSON.stringify({
          event: "thinking_empty_despite_enabled",
          job_id: opts?.jobId ?? null,
          session_id: opts?.sessionId ?? null,
          reasoning_effort: opts?.reasoning_effort ?? null,
          finish_reason: finishReason,
          content_chars: content.length,
          tip: "Laguna closed <think> empty - check reasoning-budget / chat template, not API system injection",
        }),
      );
    }
    // Always drop residual think tags from the answer channel (Qwen closer leak).
    content = leaked.content;
  }
  // Defense: if Omni still streamed WAV into content, cut it before return.
  content = stripLeakedOmniAudioFromText(content);
  // assumeThinking / missing </think>: answer never left the think channel.
  // Cascade 2's unclosed thought is still the thought. Promoting it made the
  // prose parser invent an Artifact call from the plan.
  if (
    !content.trim() &&
    reasoningAcc.trim() &&
    !nemotron &&
    !gptOssKeepsReasoningOutOfContent({
      modelId,
      finishReason,
      toolCallCount: toolCalls.length,
    }) &&
    // GLM-5.3 self-host (vLLM glm47 parser): tool-call / length turns keep their
    // reasoning on the reasoning channel. See capabilities.ts for the upstream reason.
    !glm53SelfhostKeepsReasoningOutOfContent({
      modelId,
      finishReason,
      toolCallCount: toolCalls.length,
    }) &&
    // DeepSeek-V4-Flash-0731 self-host (vLLM deepseek_v4 parser): same rule.
    !deepseekV4SelfhostKeepsReasoningOutOfContent({
      modelId,
      finishReason,
      toolCallCount: toolCalls.length,
    }) &&
    !nemotronUltraSelfhostKeepsReasoningOutOfContent({
      modelId,
      finishReason,
      toolCallCount: toolCalls.length,
    })
  ) {
    content = reasoningAcc.trim();
    console.log(
      JSON.stringify({
        event: "answer_promoted_from_reasoning",
        job_id: opts?.jobId ?? null,
        session_id: opts?.sessionId ?? null,
        content_chars: content.length,
      }),
    );
  }
  // llama.cpp streaming often omits usage - estimate so metering still works.
  if (tokensIn == null) {
    tokensIn =
      timings?.prompt_n ??
      messages.reduce((n, m) => n + estimateTokens(m.content || ""), 0);
  }
  if (tokensOut == null) {
    tokensOut =
      timings?.predicted_n ?? Math.max(1, estimateTokens(content));
  }

  const totalMs = Date.now() - t0;
  const cacheN = timings?.cache_n ?? cachedTokens;
  if (cachedTokens == null && timings?.cache_n != null) {
    cachedTokens = timings.cache_n;
  }
  const newlyEval =
    tokensIn != null && cacheN != null
      ? Math.max(0, tokensIn - cacheN)
      : undefined;
  // LCP-style reuse fraction (llama cache_n / prompt). sim_best/f_keep not
  // exposed on this llama build - approximate with cache hit ratio.
  const fKeep =
    tokensIn != null && tokensIn > 0 && cacheN != null
      ? cacheN / tokensIn
      : undefined;
  const promptTokS =
    timings?.prompt_per_second ??
    (timings?.prompt_ms && timings.prompt_ms > 0 && timings.prompt_n
      ? (timings.prompt_n / timings.prompt_ms) * 1000
      : undefined);
  const decodeTokS =
    timings?.predicted_per_second ??
    (timings?.predicted_ms && timings.predicted_ms > 0 && timings.predicted_n
      ? (timings.predicted_n / timings.predicted_ms) * 1000
      : tokensOut && totalMs > 0
        ? tokensOut / (totalMs / 1000)
        : undefined);

  console.log(
    `[perf] ${jobTag}${sessTag}` +
      ` TTFT=${ttftMs != null ? `${ttftMs}ms` : "n/a"}` +
      ` · load=${modelLoadMs > 0 ? `${modelLoadMs}ms` : "0"}` +
      ` · prompt=${promptTokS != null ? `${promptTokS.toFixed(1)} tok/s` : "n/a"}` +
      ` · decode=${decodeTokS != null ? `${decodeTokS.toFixed(1)} tok/s` : "n/a"}` +
      ` · cache_n=${cacheN != null ? cacheN : "n/a"}` +
      ` · reused=${cacheN != null ? cacheN : "n/a"}` +
      ` · fresh_tokens=${newlyEval != null ? newlyEval : "n/a"}` +
      ` · reuse_pct=${
        fKeep != null ? `${(fKeep * 100).toFixed(1)}%` : "n/a"
      }` +
      ` · new_eval=${newlyEval != null ? newlyEval : "n/a"}` +
      ` · f_keep=${fKeep != null ? fKeep.toFixed(3) : "n/a"}` +
      ` · helper_reconnects=${getHelperReconnectCount()}` +
      ` · in=${tokensIn} out=${tokensOut} total=${totalMs}ms`,
  );

  // Measured Mac decode (real llama timings only, never the wall-clock fallback).
  if ((runtime?.runtimeKind || runtimeKind) === "llamacpp") {
    const realDecode =
      timings?.predicted_per_second ??
      (timings?.predicted_ms && timings.predicted_ms > 0 && timings.predicted_n
        ? (timings.predicted_n / timings.predicted_ms) * 1000
        : undefined);
    recordMeasuredDecode({
      modelId,
      quant: process.env.MANTHAN_MODEL_BUILD?.trim() || null,
      tokS: realDecode,
      tokensOut: timings?.predicted_n ?? tokensOut,
    });
  }

  // Structured prefill breakdown - do not treat llama prompt_ms as "15-token eval".
  const wallFirstSseMs =
    streamTiming.first_raw_llama_sse_at != null
      ? Math.max(0, streamTiming.first_raw_llama_sse_at - t0)
      : null;
  const wallFirstDownstreamMs =
    streamTiming.first_downstream_sse_at != null
      ? Math.max(0, streamTiming.first_downstream_sse_at - t0)
      : null;
  const wallFirstTokenMs =
    ttftMs != null && Number.isFinite(ttftMs) ? Math.round(ttftMs) : null;
  const firstDecodeAfterPrefillMs =
    streamTiming.first_raw_llama_sse_at != null &&
    (streamTiming.first_content_token_at != null ||
      streamTiming.first_tool_call_fragment_at != null)
      ? Math.max(
          0,
          (streamTiming.first_content_token_at ??
            streamTiming.first_tool_call_fragment_at)! -
            streamTiming.first_raw_llama_sse_at,
        )
      : null;
  const usageCached =
    cachedTokens != null && Number.isFinite(cachedTokens)
      ? Number(cachedTokens)
      : null;
  const llamaCacheN =
    timings?.cache_n != null && Number.isFinite(timings.cache_n)
      ? Number(timings.cache_n)
      : null;
  const llamaPromptN =
    timings?.prompt_n != null && Number.isFinite(timings.prompt_n)
      ? Number(timings.prompt_n)
      : null;
  // Logged after slot resolution below (needs resolvedSlot).
  const prefillBreakdownBase = {
    event: "timing.prefill_breakdown" as const,
    job_id: opts?.jobId ?? null,
    session_id: opts?.sessionId ?? null,
    model_id: modelId,
    shard_role: SHARD_ROLE,
    timing: {
      prompt_build_ms: Math.max(
        0,
        tBodyBuilt - (opts?.stages?.at("inference_start") ?? tBodyBuilt),
      ),
      lcp_calc_ms: Math.max(0, tLcpDone - tBodyBuilt),
      slot_prepare_ms: Math.max(0, t0 - tLcpDone),
      model_load_ms: modelLoadMs > 0 ? modelLoadMs : 0,
      // Wall: HTTP dispatch → first SSE byte (llama only emits after prefill).
      wall_fetch_to_first_sse_ms: wallFirstSseMs,
      // llama.cpp timings.prompt_ms - often includes cache scan / graph / RPC sync,
      // NOT only evaluating newlyEvaluatedTokens.
      llama_prompt_ms: timings?.prompt_ms ?? null,
      llama_prompt_per_second: timings?.prompt_per_second ?? promptTokS ?? null,
      first_decode_ms: firstDecodeAfterPrefillMs,
      first_sse_ms: wallFirstSseMs,
      first_downstream_sse_ms: wallFirstDownstreamMs,
      first_token_ms: wallFirstTokenMs,
      first_reasoning_ms:
        streamTiming.first_reasoning_token_at != null
          ? Math.max(0, streamTiming.first_reasoning_token_at - t0)
          : null,
      total_ms: totalMs,
      // Placeholders: not observable outside llama-server / ggml-rpc.
      tokenize_ms: null as number | null,
      cache_lookup_ms: null as number | null,
      kv_restore_ms: null as number | null,
      rpc_prepare_ms: null as number | null,
      fresh_prompt_eval_ms: null as number | null,
      sampler_init_ms: null as number | null,
    },
    tokens: {
      prompt_tokens: tokensIn ?? null,
      llama_prompt_n: llamaPromptN,
      llama_cache_n: llamaCacheN,
      usage_cached_tokens: usageCached,
      // Prefer llama cache_n for fresh/reuse (P0: never report reuse% alone).
      fresh_tokens: newlyEval ?? null,
      reuse_pct:
        tokensIn != null &&
        tokensIn > 0 &&
        cacheN != null &&
        Number.isFinite(cacheN)
          ? Math.round(
              (Math.min(Number(cacheN), tokensIn) / tokensIn) * 1000,
            ) / 10
          : null,
      // Manthan UI "new tokens" when prompt_n absent: prompt - usage.cached
      manthan_newly_eval:
        tokensIn != null && usageCached != null
          ? Math.max(0, tokensIn - Math.min(usageCached, tokensIn))
          : newlyEval ?? null,
      manthan_cached:
        tokensIn != null && usageCached != null
          ? Math.min(usageCached, tokensIn)
          : cacheN ?? null,
      predicted_n: timings?.predicted_n ?? tokensOut ?? null,
      lcp_tokens_agent: lcpDiag.lcpTokens,
      lcp_bytes: lcpDiag.lcpBytes ?? null,
      rendered_bytes: renderedBytes.length,
    },
    flags: {
      cache_prompt: body.cache_prompt === true,
      id_slot: body.id_slot ?? pinnedSlot,
      cache_before: cacheBefore,
      helper_reconnects: getHelperReconnectCount(),
      rpc_peers: boundRpcPeers || null,
      tensor_split: boundTensorSplit || null,
      helper_count: boundRpcPeers
        ? boundRpcPeers.split(",").filter(Boolean).length
        : 0,
    },
    note:
      "Admin 'Prompt evaluation' = llama timings.prompt_ms. " +
      "With high cache% + high prompt_ms, cost is usually LCP/KV/RPC prep inside llama, not 15-token Metal eval.",
  };

  content = stripLeakedMarkup(content);
  if (nemotron && hasTools && toolCalls.length === 0) {
    const lifted = nemotronCallInsideThink(rawReasoning);
    if (lifted) content = `${content}${lifted.call}`;
  }

  // Flush incremental model stream parser (complete any open tool markup).
  // Do not replace `content` with flushed leftovers alone - live text already
  // accumulated in `content`.
  if (streamAdapter && !sawStructuredToolCalls) {
    const flushed = streamAdapter.finish();
    if (flushed.ok && flushed.tool_calls.length > 0) {
      const alreadyStreamed = streamedXmlTools;
      toolCalls = flushed.tool_calls;
      finishReason = "tool_calls";
      if (!content.trim() && flushed.content) {
        content = flushed.content;
      }
      streamedXmlTools = true;
      // Only emit if incremental feed never surfaced tool_calls yet.
      if (!alreadyStreamed) {
        opts?.onDelta?.({ tool_calls: toolCallsToDeltas(toolCalls) });
        noteDownstream();
      }
    } else if (flushed.ok && flushed.content && !streamedContentLive) {
      content = flushed.content || content;
    }
  } else if (streamAdapter && sawStructuredToolCalls) {
    // Native tool_calls already streamed; still run finish for obs consistency.
    void streamAdapter.finish();
  }

  // Standards pipeline: model adapter → validate against request tools → OpenAI.
  const finalized = finalizeModelToolOutput({
    rawContent: content,
    nativeToolCalls:
      toolCalls.length > 0 ? toolCalls.filter((t) => t.function.name) : null,
    ctx: toolCtx,
  });

  let toolObservability = finalized.observability;
  if (!finalized.ok) {
    console.warn(
      JSON.stringify({
        event: "model_tool_parse_error",
        ...finalized.observability,
        message: finalized.message,
      }),
    );
    content = finalized.content;
    toolCalls = [];
    finishReason = "stop";
    // Surface as empty tool_calls + stop; API may elevate to error when tools required.
  } else {
    content = finalized.content;
    if (finalized.tool_calls.length > 0) {
      const hadStreamedTools =
        sawStructuredToolCalls || streamedXmlTools;
      toolCalls = finalized.tool_calls;
      finishReason = "tool_calls";
      // Keep finalized content (North START_TEXT / cleaned prose). Thinking and
      // intention residue are already stripped by the model adapter.
      // Emit tool_calls now if they were not already streamed as XML/native.
      if (hasTools && !hadStreamedTools) {
        opts?.onDelta?.({ tool_calls: toolCallsToDeltas(toolCalls) });
        noteDownstream();
      }
      console.log(
        JSON.stringify({
          event: "tool_calls_finalized",
          ...toolObservability,
          finish_reason: "tool_calls",
        }),
      );
    } else if (hasTools) {
      content = stripNorthReasoningMarkers(
        stripAssistantMessageWrappers(content),
      );
      // Defer streaming plan/clarify prose when mutation tools exist - outer
      // retry may force tool_choice=required instead of showing a fake plan.
      const deferAvoidance =
        !(opts?.proseRetryAttempt ?? 0) &&
        requestHasMutationTools(opts?.tools) &&
        looksLikeToolAvoidanceProse(content);
      if (!streamedContentLive && content && !deferAvoidance) {
        opts?.onDelta?.({ content });
        noteDownstream();
        streamedContentLive = true;
      }
      finishReason = finalized.finish_reason;
    } else {
      content = stripAssistantMessageWrappers(content);
      if (finalized.tool_calls.length > 0) {
        toolCalls = finalized.tool_calls;
        finishReason = "tool_calls";
      }
    }
  }

  console.log(
    JSON.stringify({
      event: "stream_timing",
      job_id: opts?.jobId || null,
      session_id: opts?.sessionId || null,
      stream: true,
      ...streamTiming,
      first_token_gen_ms:
        streamTiming.first_content_token_at != null &&
        streamTiming.first_raw_llama_sse_at != null
          ? Math.max(
              0,
              streamTiming.first_content_token_at -
                streamTiming.first_raw_llama_sse_at,
            )
          : streamTiming.first_tool_call_fragment_at != null &&
              streamTiming.first_raw_llama_sse_at != null
            ? Math.max(
                0,
                streamTiming.first_tool_call_fragment_at -
                  streamTiming.first_raw_llama_sse_at,
              )
            : null,
      // Decode = first token → generation complete (NOT part of first_token_gen).
      decode_ms:
        streamTiming.first_content_token_at != null &&
        streamTiming.llama_generation_completed_at != null
          ? Math.max(
              0,
              streamTiming.llama_generation_completed_at -
                streamTiming.first_content_token_at,
            )
          : streamTiming.first_tool_call_fragment_at != null &&
              streamTiming.llama_generation_completed_at != null
            ? Math.max(
                0,
                streamTiming.llama_generation_completed_at -
                  streamTiming.first_tool_call_fragment_at,
              )
            : null,
      raw_llama_to_downstream_ms:
        streamTiming.first_raw_llama_sse_at != null &&
        streamTiming.first_downstream_sse_at != null
          ? Math.max(
              0,
              streamTiming.first_downstream_sse_at -
                streamTiming.first_raw_llama_sse_at,
            )
          : null,
      prompt_ms: timings?.prompt_ms ?? null,
      ttft_ms: ttftMs ?? null,
      streamed_content_live: streamedContentLive,
      streamed_tools_live: sawStructuredToolCalls || streamedXmlTools,
    }),
  );

  const finalCalls =
    toolCalls.length > 0
      ? toolCalls.filter((t) => t.function.name)
      : undefined;

  if (finalCalls?.length) {
    content = stripAssistantMessageWrappers(
      extractToolCallsFromText(content, {
        tools: opts?.tools,
        modelId,
      }).content,
    );
  }
  // Never copy CoT onto the answer channel - that broke OpenCode's grey
  // Thinking UI. Empty content + think-only stays on the reasoning channel;
  // thinking_token_budget should force </think> so content can fill.

  opts?.stages?.mark("inference_done");

  const resolvedSlot = (() => {
    const m = opts?.jobId ? jobLlamaTasks.get(opts.jobId) : undefined;
    const sid = m?.slotIds?.[0];
    if (sid != null && Number.isFinite(sid)) return sid;
    if (
      opts?.preferredSlotId != null &&
      Number.isFinite(opts.preferredSlotId) &&
      opts.preferredSlotId >= 0
    ) {
      return Math.floor(opts.preferredSlotId);
    }
    const parallel = Number(process.env.LLAMA_PARALLEL || "1") || 1;
    if (parallel <= 1) return 0;
    return pinnedSlot;
  })();

  const cacheAfter = cacheN ?? cachedTokens ?? null;
  if (cacheAfter != null && Number.isFinite(cacheAfter)) {
    lastCacheNBySlot.set(resolvedSlot, Number(cacheAfter));
  }
  markSlotHasConversation(resolvedSlot);

  console.log(
    JSON.stringify({
      ...prefillBreakdownBase,
      flags: {
        ...prefillBreakdownBase.flags,
        slot_id: resolvedSlot,
        cache_after: cacheAfter,
        kv_shift_or_drop: null as string | null,
      },
    }),
  );

  const endedAt = Date.now();
  const kvReason = classifyKvDrop({
    cacheBefore,
    cacheAfter: cacheAfter != null ? Number(cacheAfter) : null,
    staticPrefixEst: 4697,
    cancelled: signal?.aborted === true,
    ephemeralBranch:
      cacheBefore != null &&
      cacheBefore > 5500 &&
      cacheAfter != null &&
      Number(cacheAfter) >= 4500 &&
      Number(cacheAfter) <= 4900,
  });
  slotTimeline.record({
    ts: endedAt,
    slotId: resolvedSlot,
    requestId: opts?.jobId,
    interactionId: opts?.jobId,
    sessionId: opts?.sessionId,
    requestType: "chat_completion",
    promptTokens: tokensIn ?? timings?.prompt_n ?? null,
    promptHash: lcpDiag.promptHash,
    lcpTokens: lcpDiag.lcpTokens,
    cacheBefore,
    cacheAfter: cacheAfter != null ? Number(cacheAfter) : null,
    llamaTaskId: llamaTaskId ?? null,
    startedAt,
    endedAt,
    cancelStatus: signal?.aborted ? "aborted" : "none",
    kvReason,
    note:
      kvReason !== "none"
        ? `cache ${cacheBefore ?? "?"} → ${cacheAfter ?? "?"}`
        : "chat_complete",
  });
  if (kvReason !== "none" && kvReason !== "cancel_stop_no_erase") {
    slotTimeline.dump(resolvedSlot, 20);
  }

  const parsed = {
    content: stripReasoningLeak(content),
    tool_calls: finalCalls,
    finish_reason:
      finalCalls && finalCalls.length > 0
        ? finishReason === "stop"
          ? "tool_calls"
          : finishReason
        : finishReason || "stop",
    stop_sequence: stopSequence,
    toolObservability,
    tokensIn,
    tokensOut,
    cachedTokens,
    ttftMs,
    promptMs: timings?.prompt_ms,
    predictedMs: timings?.predicted_ms,
    // Only llama.cpp timings.prompt_n (newly evaluated). Never fall back to
    // OpenAI usage.prompt_tokens - that made vLLM cache reuse always report 0.
    promptN: timings?.prompt_n,
    predictedN: timings?.predicted_n ?? tokensOut,
    coldStart,
    modelLoad: coldStart,
    modelLoadMs: modelLoadMs > 0 ? modelLoadMs : undefined,
    slotId: resolvedSlot,
    promptHash: lcpDiag.promptHash,
  };
  debugSession?.writeParsedResponse({
    content: parsed.content,
    tool_calls: parsed.tool_calls ?? [],
    finish_reason: parsed.finish_reason,
    stop_sequence: parsed.stop_sequence ?? null,
    usage: {
      prompt_tokens: parsed.tokensIn ?? null,
      completion_tokens: parsed.tokensOut ?? null,
      cached_tokens: parsed.cachedTokens ?? null,
    },
  });
  return parsed;
  },
    {
      jobId: opts?.jobId,
      sessionId: opts?.sessionId,
    },
  ); // withSlotLock

  // Coding agents (OpenCode): model often emits a plan then finish=stop with
  // no tool_calls. Up to 3 silent retries on gpt-oss/SGLang (no tool_choice=required).
  const sglangGptOss =
    (runtime?.runtimeKind === "sglang" || runtimeKind === "sglang") &&
    isGptOss120bVllmModel(modelId);
  const retryPlan = opts?.skipToolAvoidance
    ? null
    : planToolAvoidanceRetry({
    messages: safeMessages,
    content: firstPass.content || "",
    finishReason: firstPass.finish_reason,
    hasToolCalls: !!(firstPass.tool_calls && firstPass.tool_calls.length > 0),
    hasTools,
    tools: opts?.tools,
    isGptOss: isGptOss120bVllmModel(modelId),
    sglangGptOss,
    attempt: opts?.proseRetryAttempt ?? 0,
  });
  if (retryPlan) {
    console.log(
      JSON.stringify({
        event: "tool_avoidance_retry",
        job_id: opts?.jobId || null,
        session_id: opts?.sessionId || null,
        model: modelId,
        prose_chars: (firstPass.content || "").length,
        finish_reason: firstPass.finish_reason,
        trigger: retryPlan.trigger,
        attempt: (opts?.proseRetryAttempt ?? 0) + 1,
        max_attempts: sglangGptOss ? 3 : 2,
        tool_choice: retryPlan.toolChoice,
        reasoning_effort: opts?.reasoning_effort ?? null,
      }),
    );
    return streamCompletion(
      appendNudgeToLastUserMessage(safeMessages, retryPlan.nudge),
      onToken,
      signal,
      {
        ...opts,
        tool_choice: retryPlan.toolChoice,
        proseRetryAttempt: (opts?.proseRetryAttempt ?? 0) + 1,
      },
    );
  }

  return firstPass;
}

async function runInference(
  messages: ChatTurn[],
  onToken: (token: string) => void,
  signal?: AbortSignal,
  opts?: {
    tools?: unknown;
    tool_choice?: unknown;
    parallel_tool_calls?: unknown;
    temperature?: number;
    max_tokens?: number;
    reasoning_effort?: string;
    skipToolAvoidance?: boolean;
    stop?: string | string[];
    responseFormat?: unknown;
    grammar?: string;
    classifierConstraintKind?: string;
    jobId?: string;
    sessionId?: string;
    preferredSlotId?: number;
    cachePrompt?: boolean;
    cacheSalt?: string;
    stages?: StageMarks;
    onDelta?: (delta: {
      content?: string | null;
      tool_calls?: OpenAIToolCallDelta[];
      reasoning?: string;
    }) => void;
    onProgress?: (
      stage: "model_loading" | "prompt_eval" | "generation" | "routing",
      detail?: {
        prompt_tokens?: number;
        prompt_tokens_processed?: number;
        prompt_tokens_cached?: number;
        percent?: number;
      },
    ) => void;
  },
): Promise<{
  content: string;
  tool_calls?: OpenAIToolCall[];
  finish_reason: string;
  stop_sequence?: string | null;
  toolObservability?: ToolCallObservability;
  tokensIn?: number;
  tokensOut?: number;
  cachedTokens?: number;
  ttftMs?: number;
  promptMs?: number;
  predictedMs?: number;
  promptN?: number;
  predictedN?: number;
  coldStart?: boolean;
  modelLoad?: boolean;
  modelLoadMs?: number;
  slotId?: number;
  promptHash?: string;
}> {
  if (MOCK_INFERENCE) {
    const last = messages.filter((m) => m.role === "user").at(-1)?.content || "";
    const reply = `Mock reply from ${MACHINE_NAME}: I received “${last.slice(0, 120)}”.`;
    for (const word of reply.split(/(\s+)/)) {
      if (signal?.aborted) throw new Error("Generation stopped.");
      onToken(word);
      await Bun.sleep(30);
    }
    return {
      content: reply,
      finish_reason: "stop",
      tokensIn: Math.ceil(last.length / 4),
      tokensOut: Math.ceil(reply.length / 4),
    };
  }

  const fitted = fitMessagesForContext(messages, opts?.sessionId, opts?.tools);
  try {
    return await streamCompletion(fitted, onToken, signal, opts);
  } catch (err) {
    const first = err instanceof Error ? err : new Error(String(err));
    if (/Generation stopped/i.test(first.message)) throw first;
    if (!isContextOverflow(first.message)) throw first;
    // vLLM / SGLang refuse a prompt that fits when prompt + max_tokens does not,
    // and report the real prompt count. Resend once with the room they reported;
    // the messages are unchanged. A prompt past the window fails the job as is.
    const room = outputRoomAfterOverflow(first.message);
    if (room == null) throw first;
    console.warn(
      `[ctx] engine refused the reply budget; resending with max_tokens=${room} (messages unchanged)`,
    );
    return await streamCompletion(fitted, onToken, signal, {
      ...opts,
      max_tokens: room,
    });
  }
}

async function handleJob(job: {
  id: string;
  messages: ChatTurn[];
  tools?: unknown;
  tool_choice?: unknown;
  parallel_tool_calls?: boolean;
  temperature?: number;
  max_tokens?: number;
  reasoning_effort?: string;
  /** Claude path: agent must not retry a plan that has no tool call (the service's job message). */
  skip_tool_avoidance?: boolean;
  stop?: string | string[];
  response_format?: unknown;
  grammar?: string;
  classifier_constraint_kind?: string;
  session_id?: string;
  /** Local mode: where session_id came from (local-wire); a header-less session is never aux. */
  session_source?: "header" | "body" | "derived" | "missing";
  assigned_at?: number;
  /** Audit P2: false = a colleague's request on this owner's shared machine; --debug records metadata only. */
  requester_is_machine_owner?: boolean;
  /** Opaque caller cache scope (`cs1:<32 hex>`); KV is reused only within it (caller-cache-scope.ts). */
  caller_scope?: string;
  preferred_slot_id?: number;
  restore_base_prefix?: boolean;
  session_affinity_hit?: boolean;
  cache_generation?: number;
  cache_branch_reset?: boolean;
  cache_branch_reset_reason?: string;
  cache_prompt?: boolean;
  cline_version?: string;
}) {
  // A build extension may refuse the job before any engine work (for example no live serve authorization).
  const refusal = jobGateRefusal(job.id);
  if (refusal) {
    console.warn(JSON.stringify(refusal.log));
    send({ type: "job_failed", jobId: job.id, error: refusal.error });
    return;
  }
  // Stop clicked before we got the job - do not start llama.
  if (cancelledJobIds.has(job.id)) {
    cancelledJobIds.delete(job.id);
    console.log(
      JSON.stringify({
        event: "client_cancel_received",
        job_id: job.id,
        note: "cancelled_before_start",
      }),
    );
    send({
      type: "job_failed",
      jobId: job.id,
      error: "Generation stopped.",
    });
    return;
  }

  // API reconnect/orphan soft-requeue can re-send the same job id while llama
  // is still decoding. Must NOT fail with "at capacity" (that soft-requeues
  // again → "job assigned" spam). Ignore duplicates; first handleJob owns it.
  if (activeJobIds.has(job.id) || jobAbortControllers.has(job.id)) {
    console.warn(
      JSON.stringify({
        event: "duplicate_job_assign_ignored",
        job_id: job.id,
        note: "already_running",
        active_jobs: [...activeJobIds],
      }),
    );
    send({
      type: "heartbeat",
      status: heartbeatStatus(),
      modelId,
      shardReady,
      ...slotFields(),
      ...specsFields(),
    });
    return;
  }

  const jobReceivedAt = Date.now();
  const stages = new StageMarks(jobReceivedAt);
  stages.mark("job_received", jobReceivedAt);
  send({
    type: "job_progress",
    jobId: job.id,
    stage: "routing",
    at: jobReceivedAt,
  });
  const routingMs =
    job.assigned_at != null && Number.isFinite(job.assigned_at)
      ? Math.max(0, jobReceivedAt - job.assigned_at)
      : undefined;
  if (SHARD_ROLE === "helper" || SHARD_ROLE === "auto") {
    send({
      type: "job_failed",
      jobId: job.id,
      error:
        SHARD_ROLE === "auto"
          ? "waiting for API role assignment (auto elects leader vs helper)"
          : "helper shard - chat runs on the leader only (this machine is tensor capacity)",
    });
    return;
  }
  if (SHARD_ROLE === "leader" && !shardReady) {
    send({
      type: "job_failed",
      jobId: job.id,
      error: "leader not bound to helper yet - model still loading",
    });
    return;
  }
  // Stage jobs (registered by a build extension): one bounded engine call outside the chat path.
  const stageRun = claimStageJob(job);
  if (stageRun) {
    activeJobIds.add(job.id);
    const shown = beginStageJob(job.id, job.session_id);
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), stageRun.timeoutMs);
    jobAbortControllers.set(job.id, ac);
    let staged: StageJobResult | undefined;
    try {
      staged = await stageRun.run({
        url: llamaUrl,
        loadedModelId: modelId,
        ready: shardReady !== false,
        signal: ac.signal,
      });
    } finally {
      clearTimeout(timer);
      jobAbortControllers.delete(job.id);
      activeJobIds.delete(job.id);
      endStageJob(job.id, shown, staged?.ok === true, staged && staged.ok ? staged.usage : undefined);
    }
    if (!staged || !staged.ok) {
      send({ type: "job_failed", jobId: job.id, error: staged?.error ?? stageRun.failureCode });
      return;
    }
    send({
      type: "job_result",
      jobId: job.id,
      content: staged.content,
      finish_reason: "stop",
      ...staged.result,
    });
    return;
  }
  // Claim slot before supersede so orphan cancels skip slot 0.
  pendingSlotOwners.add(job.id);

  // Single slot: a new job id always wins. Abort orphans left by missed Stop /
  // cancel races - but never erase slot KV (successor warms/reuses slot 0).
  // Await so a late cancel cannot land after this job's base warm.
  //
  // Must be the runtime's real slot count. Reading LLAMA_PARALLEL here meant a
  // multi-slot SGLang worker still superseded, so a Claude Code subagent's job
  // aborted its own parent's turn the moment it was assigned.
  try {
    if (effectiveParallelSlots() <= 1) {
      const orphans = [...activeJobIds].filter((id) => id !== job.id);
      for (const otherId of orphans) {
        console.warn(
          JSON.stringify({
            event: "supersede_orphan_job",
            job_id: job.id,
            orphan_job_id: otherId,
            note: "parallel_1_new_assign_abort_preserve_kv",
          }),
        );
        cancelledJobIds.add(otherId);
        setTimeout(() => cancelledJobIds.delete(otherId), 120_000);
        jobAbortControllers.get(otherId)?.abort();
        await cancelJobLlama(otherId, `superseded_by:${job.id}`);
      }
      if (atJobCapacity()) {
        await waitForCapacity(5_000, 50);
      }
    }
  } catch (err) {
    pendingSlotOwners.delete(job.id);
    throw err;
  }

  // Supersede race: prior job may still be in activeJobIds while aborting.
  // Wait briefly for cancel unwind before hard-failing capacity.
  if (atJobCapacity()) {
    const freed = await waitForCapacity(2_000, 50);
    if (cancelledJobIds.has(job.id)) {
      cancelledJobIds.delete(job.id);
      pendingSlotOwners.delete(job.id);
      send({
        type: "job_failed",
        jobId: job.id,
        error: "Generation stopped.",
      });
      return;
    }
    if (!freed || atJobCapacity()) {
      pendingSlotOwners.delete(job.id);
      send({
        type: "job_failed",
        jobId: job.id,
        error: `leader at capacity (${maxSlots} parallel slots)`,
      });
      return;
    }
  }

  // Register AbortController BEFORE any await so late job_cancel always hits.
  activeJobIds.add(job.id);
  pendingSlotOwners.delete(job.id);
  const ac = new AbortController();
  jobAbortControllers.set(job.id, ac);
  jobLlamaTasks.set(job.id, {
    jobId: job.id,
    slotIds: [],
    startedAt: Date.now(),
    ...((runtime?.runtimeKind === "sglang" || runtimeKind === "sglang")
      ? { llamaTaskId: sglangRidForJob(job.id) }
      : {}),
  });
  ac.signal.addEventListener(
    "abort",
    () => {
      console.log(
        JSON.stringify({
          event: "abort_controller_triggered",
          job_id: job.id,
          reason: "signal",
        }),
      );
      void cancelJobLlama(job.id, `signal:${job.id}`);
    },
    { once: true },
  );
  // Cancel arrived while we were entering handleJob.
  if (cancelledJobIds.has(job.id)) {
    cancelledJobIds.delete(job.id);
    ac.abort();
  }
  if (ac.signal.aborted) {
    send({
      type: "job_failed",
      jobId: job.id,
      error: "Generation stopped.",
    });
    jobAbortControllers.delete(job.id);
    activeJobIds.delete(job.id);
    send({
      type: "heartbeat",
      status: heartbeatStatus(),
      modelId,
      shardReady,
      ...slotFields(),
      ...specsFields(),
    });
    return;
  }
  send({
    type: "heartbeat",
    status: "busy",
    modelId,
    shardReady,
    ...slotFields(),
    ...specsFields(),
  });
  uxJobStarted({
    jobId: job.id,
    busy: activeJobCount(),
    maxSlots: effectiveParallelSlots(),
  });

  let useSglangGpuLane = false;
  let jobFinishedOk = false;
  let slotLease: {
    slotId: number;
    generation: number;
    borrow: boolean;
    reason: string;
  } | null = null;
  let ownerBefore: SlotSnapshot | null = null;
  let jobFinishMeta: {
    promptTokens?: number | null;
    outputTokens?: number | null;
    elapsedMs?: number | null;
    decodeTokPerSec?: number | null;
    slotIds?: number[];
  } = {};
  const jobStartedAt = Date.now();
  // Audit P2 (14 Dec 2026): a colleague's request on this owner's shared machine is never archived by --debug.
  // While it runs every debug write pauses (manthanDebugEnabled() is false); only a metadata line is kept.
  const debugRestricted = manthanDebugRequested() && job.requester_is_machine_owner === false;
  if (debugRestricted) restrictManthanDebugJob(job.id);
  try {
    if (manthanDebugEnabled()) {
      bindManthanDebugJob(job.id);
      openManthanDebugSession(
        job.id,
        process.env,
        process.cwd(),
        llamaPresetRuntime(modelId),
      );
      writeManthanDebugArtifact(
        "slot-cache-inventory-before.json",
        captureSlotCacheInventory(),
        { jobId: job.id },
      );
    }
    // Trust API append-only rendering - do NOT re-normalize (agent strip set
    // differs from API and rewrites durable history → breaks llama KV LCP).
    const normalized = job.messages.map((m) => ({
      ...m,
      content: m.content ?? "",
    })) as ChatTurn[];
    stages.mark("normalize_done");
    const hasTools = Array.isArray(job.tools) && job.tools.length > 0;
    // Warm/restore shared system base even when tools are absent (OpenCode chat).
    const split = splitBasePrefix(
      normalized.map((m) => ({
        role: m.role as "system" | "user" | "assistant" | "tool",
        content: m.content || "",
        ...(m.tool_calls ? { tool_calls: m.tool_calls } : {}),
        ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}),
        ...(m.name ? { name: m.name } : {}),
      })),
      job.tools ?? [],
    );
    stages.mark("base_split_done");

    // Severity GBNF / sidecar detect before slot pick: Archive 15 still ran
    // classifiers as main (slot-cache never wrote bins; cache_n=0; Bash timed
    // out). Force aux whenever this is a Stage-1 severity job, even if tools
    // were wrongly present on the job and broke sidecar-shape detection.
    const severityConstraint =
      job.grammar?.trim()
        ? {
            kind: job.classifier_constraint_kind || "severity_0_100",
            grammar: job.grammar,
          }
        : detectClaudeSeverityConstraint(job.messages || [], job.tools);
    const forceAuxClassifier = Boolean(
      severityConstraint ||
        job.grammar?.trim() ||
        job.classifier_constraint_kind,
    );
    // vLLM addresses no slots and matches prefixes by content, so session
    // affinity's remembered id buys nothing there - and since that id is only
    // ever the 0 a previous turn reported, honouring it put every job on one
    // lane and one lock. Give concurrent jobs their own lane so the engine can
    // batch them; keep the affinity pin for llama.cpp, where it holds warm KV.
    // llama.cpp: Claude /aux (classifier, title) must not default onto slot 0
    // when LLAMA_PARALLEL>=2 - sharing wipes the parent turn's warm KV.
    // Fall back to sidecar message shape when session_id lost the /aux suffix
    // (Archive 13: classifiers ran as main, cache_n=0, warm coding KV wiped).
    const requestKind = forceAuxClassifier
      ? ("aux" as const)
      : isLocalMode()
        ? localRequestKindFromJob({
            sessionId: job.session_id,
            sessionSource: job.session_source,
            messages: job.messages,
            tools: job.tools,
          })
        : requestKindFromJob({
            sessionId: job.session_id,
            messages: job.messages,
            tools: job.tools,
          });
    const llamaSlots = !isAgentVllmRuntime() && !isAgentSglangRuntime();
    // Caller cache scope (17 Dec 2026): llama.cpp slots reuse KV only from this scope (erase on a scope change); vLLM,
    // SGLang and MLX get it as `cache_salt`. On a shared machine a job without a valid scope reuses nothing and leaves
    // nothing reusable (`noCacheReuse`). Private machines and local mode: null until the API sends scopes, and then
    // everything below is unchanged.
    const cacheDecision = resolveJobCacheScope(job.caller_scope, { sharedMachine: sharedCallerMachine() });
    const cacheScope = cacheDecision.scope;
    const noCacheReuse = cacheDecision.noReuse;
    if (noCacheReuse) {
      console.warn(callerScopeNoReuseLog({ jobId: job.id, fault: cacheDecision.fault, runtime: runtimeKind }));
    }
    const llamaCppSlotKv = llamaSlots && runtimeKind !== "mlx";
    const cacheEngine: CacheIsolationEngine = llamaCppSlotKv
      ? "llamacpp"
      : runtimeKind === "mlx"
        ? "mlx"
        : isAgentSglangRuntime()
          ? "sglang"
          : "vllm";
    // Shared-prefix aux files are another caller's KV on disk: a no-reuse job neither restores nor writes them.
    const sharedPrefixForJob = sharedPrefixKvEnabled() && !noCacheReuse;
    let preferredSlot: number;
    if (!llamaSlots) {
      preferredSlot = reserveInferenceLane(
        job.id,
        effectiveParallelSlots(),
        slotOwners.keys(),
      );
    } else {
      // Local mode: nothing upstream admits jobs, so aux may borrow an idle main slot (KV saved
      // and restored), and a job the local broker already admitted waits for its slot for as long
      // as its client does (bounded), instead of failing after 15 s. Connected mode is unchanged:
      // the API soft-requeues a capacity refusal.
      const localSlots = isLocalMode();
      let picked: ReturnType<typeof scheduleSlot> = scheduleSlot({
        parallelSlots: effectiveParallelSlots(),
        sessionId: job.session_id || "",
        type: requestKind,
        auxBorrowIdleMain: localSlots,
        callerScope: llamaCppSlotKv ? cacheScope : null,
        kvScopeOf: slotKvScopeOf,
      });
      if (picked == null || picked === SLOT_WAIT_SESSION) {
        const deadline = Date.now() + (localSlots ? LOCAL_SLOT_WAIT_MS : 15_000);
        while ((picked == null || picked === SLOT_WAIT_SESSION) && Date.now() < deadline) {
          if (picked === SLOT_WAIT_SESSION) sessionWaitJobIds.add(job.id);
          if (ac.signal.aborted || cancelledJobIds.has(job.id)) break;
          await new Promise((r) => setTimeout(r, 50));
          picked = scheduleSlot({
            parallelSlots: effectiveParallelSlots(),
            sessionId: job.session_id || "",
            type: requestKind,
            auxBorrowIdleMain: localSlots,
            callerScope: llamaCppSlotKv ? cacheScope : null,
            kvScopeOf: slotKvScopeOf,
          });
        }
      }
      sessionWaitJobIds.delete(job.id);
      if (picked == null || picked === SLOT_WAIT_SESSION) {
        const stopped = ac.signal.aborted || cancelledJobIds.has(job.id);
        console.warn(
          JSON.stringify({
            event: "llama_slot_busy",
            job_id: job.id,
            session_id: job.session_id || null,
            request_type: requestKind,
            safe_slots: effectiveParallelSlots(),
            ...slotSchedulerMetrics(),
          }),
        );
        send({
          type: "job_failed",
          jobId: job.id,
          error: stopped
            ? "Generation stopped."
            : slotCapacityError(effectiveParallelSlots()),
        });
        return;
      }
      ownerBefore = slotOwner(picked.slotId);
      const generation = beginSlotLease({
        slotId: picked.slotId,
        sessionId: job.session_id || "",
        type: requestKind,
        borrow: picked.borrow,
        now: Date.now(),
        reason: picked.reason,
      });
      slotLease = {
        slotId: picked.slotId,
        generation,
        borrow: picked.borrow,
        reason: picked.reason,
      };
      preferredSlot = picked.slotId;
      if (picked.borrow) {
        console.warn(
          JSON.stringify({
            event: "llama_aux_kv_preserve",
            job_id: job.id,
            session_id: job.session_id || null,
            slot: picked.slotId,
            note: "one slot: save the chat KV, run the helper, restore",
          }),
        );
      }
    }

    // One llama slot: every aux must save/restore main KV. Prefer the scheduler
    // borrow bit; also force-preserve when kind is aux and parallel<=1 so a
    // missing /aux session suffix cannot clobber the coding prefix (Archive 13).
    // Severity classifiers always preserve on a single slot (Archive 15).
    const preserveMain =
      Boolean(llamaSlots) &&
      runtimeKind !== "mlx" &&
      requestKind === "aux" &&
      (slotLease?.borrow === true ||
        effectiveParallelSlots() <= 1 ||
        forceAuxClassifier);

    // Caller isolation on a llama.cpp slot: KV written by another scope (or of unknown origin) is erased before this
    // request, so it can neither reuse that prefix nor time it. A preserved main slot is erased after its KV is saved
    // (beforeRun below) and restored afterwards for its owner. An erase that fails falls back to cache_prompt=false.
    const slotScopePlan = llamaCppSlotKv
      ? planSlotForScope(preferredSlot, cacheScope)
      : { erase: false, previous: null };
    let slotIsolationFailed = false;
    const isolateSlotForCaller = async (): Promise<void> => {
      if (!slotScopePlan.erase || MOCK_INFERENCE) return;
      const erased = await isolateSlotForScope({ llamaUrl, slotId: preferredSlot, plan: slotScopePlan });
      if (erased.failed) slotIsolationFailed = true;
      // Base-prefix hot marks and the LCP diagnostics described the erased KV.
      clearHotBasePrefix();
      clearSlotConversationMarks();
      console.log(
        JSON.stringify({
          event: "caller_scope_slot_erase",
          job_id: job.id,
          slot: preferredSlot,
          previous_scope_known: slotScopePlan.previous != null,
          ok: erased.erased,
          error: erased.error ?? null,
          note: erased.erased ? "kv of another caller dropped" : "erase failed; this request runs with cache_prompt=false",
        }),
      );
    };
    // The slot now holds (or is about to hold) this caller's KV. After a failed erase its content is not known: the
    // next scoped request erases it again rather than trusting it.
    const noteSlotOwnedByCaller = (): void => {
      if (slotIsolationFailed) forgetSlotKvScope(preferredSlot);
      else noteSlotKvScope(preferredSlot, cacheScope);
    };
    if (llamaCppSlotKv && !preserveMain) {
      await isolateSlotForCaller();
      noteSlotOwnedByCaller();
    }
    // In scoped mode the shared base-prefix files serve the machine owner only: a colleague's job neither restores
    // nor writes them (a restore from disk is the same timing signal as a resident slot).
    const basePrefixForCaller =
      basePrefixCacheEnabled() &&
      !noCacheReuse &&
      (cacheScope == null || job.requester_is_machine_owner === true);

    const kv = llamaKvTypeFingerprint();
    const chatTemplate = chatTemplateFingerprintKey(modelId);
    // Persist ASAP so READY can pre-warm even if this turn is cancelled mid-prefill.
    let incomingBaseFp = "";
    if (split.hasBase && basePrefixForCaller) {
      const saved = persistClientBasePayload({
        modelId,
        chatTemplate,
        clineVersion: job.cline_version,
        baseMessages: split.baseMessages,
        tools: split.tools,
        ctx: codingCtxTokens(),
        cacheTypeK: kv.cacheTypeK,
        cacheTypeV: kv.cacheTypeV,
      });
      incomingBaseFp = saved.fingerprint;
      console.log(
        JSON.stringify({
          event: "base_prefix_payload_captured",
          job_id: job.id,
          fingerprint: saved.fingerprint,
          affinity_hit: job.session_affinity_hit === true,
          restore_flag: job.restore_base_prefix === true,
        }),
      );
    } else if (split.hasBase) {
      incomingBaseFp = basePrefixFingerprint({
        modelId,
        chatTemplate,
        clineVersion: job.cline_version,
        tools: split.tools,
        baseMessages: split.baseMessages,
        ctx: codingCtxTokens(),
        cacheTypeK: kv.cacheTypeK,
        cacheTypeV: kv.cacheTypeV,
      });
    }

    // Shared base = READY fake-OpenCode KV in slot 0.
    // New Chat: do NOT wipe hot mark / do NOT restore .bin. Only re-warm if
    // cold or compaction changed the prefix (branch reset).
    const hotOk =
      !!incomingBaseFp &&
      isBasePrefixHot({ fingerprint: incomingBaseFp, slotId: preferredSlot });
    const branchReset = job.cache_branch_reset === true;
    if (job.restore_base_prefix === true || branchReset) {
      // Drop conversation bookkeeping only - keep live slot KV if still hot.
      clearSlotConversationMarks();
    }
    let cachePrompt = job.cache_prompt;
    if (branchReset) {
      clearHotBasePrefix();
      if (job.session_id) {
        lastLlamaPromptBySession.delete(sessionFitKey(job.session_id));
      }
      cachePrompt = job.cache_prompt !== false;
      console.log(
        JSON.stringify({
          event: "cache_branch_reset_applied",
          job_id: job.id,
          session_id: job.session_id || null,
          cache_generation: job.cache_generation ?? null,
          cache_branch_reset_reason: job.cache_branch_reset_reason || null,
          cache_prompt: cachePrompt !== false,
          note: "re_warm_shared_base_new_epoch",
        }),
      );
    }

    let baseCache: Awaited<ReturnType<typeof ensureSharedBaseForInference>> = {
      baseCacheHit: false,
      restoredTokens: 0,
      restoreTimeMs: 0,
      warmed: false,
      warmTokens: 0,
      warmTimeMs: 0,
      fingerprint: incomingBaseFp,
      filename: "",
    };

    if (basePrefixForCaller && split.hasBase) {
      stages.mark("base_restore_start");
      send({
        type: "job_progress",
        jobId: job.id,
        stage: "prompt_eval",
        message: hotOk && !branchReset
          ? "shared tools base hot"
          : "warming shared OpenCode tools base",
      });
      baseCache = await ensureSharedBaseForInference({
        llamaUrl,
        modelId,
        chatTemplate,
        clineVersion: job.cline_version,
        baseMessages: split.baseMessages,
        tools: split.tools,
        slotId: preferredSlot,
        ctx: codingCtxTokens(),
        cacheTypeK: kv.cacheTypeK,
        cacheTypeV: kv.cacheTypeV,
        signal: ac.signal,
        reasoningEffort:
          job.reasoning_effort ||
          process.env.OPENCODE_DEFAULT_REASONING_EFFORT ||
          process.env.KILO_DEFAULT_REASONING_EFFORT ||
          "low",
        toolChoice: job.tool_choice ?? "auto",
        forceWarm: branchReset,
        runtimeKind:
          isGpuServerRuntime(runtimeKind) ||
          isGpuServerRuntime(runtime?.runtimeKind)
            ? runtime?.runtimeKind === "sglang" || runtimeKind === "sglang"
              ? "sglang"
              : "vllm"
            : runtimeKind,
      });
      stages.mark("base_restore_done");
      cachePrompt = true;
      if (baseCache.error) {
        console.warn(
          `[base-cache] job=${job.id} shared warm failed: ${baseCache.error}`,
        );
      }
    }

    // The slot still holds another caller's KV (erase failed), or this job may reuse nothing: no prompt cache.
    if (slotIsolationFailed || noCacheReuse) cachePrompt = false;

    let inferenceMessages = (split.hasBase
      ? split.inferenceMessages
      : normalized) as ChatTurn[];

    // Pin stable system every turn; replaceable client state (Plan Mode) is
    // current-only and must not accumulate in tool history (Archive 17).
    inferenceMessages = pinSessionSystemMessages(
      inferenceMessages,
      job.session_id,
      { claudeCode: job.skip_tool_avoidance === true },
    );

    stages.mark("inference_start");
    const agentPrepMs = stages.span("job_received", "inference_start");
    useSglangGpuLane = isAgentSglangRuntime();
    if (useSglangGpuLane) {
      await acquireSglangGpuLane(job.id, ac.signal, () => {
        send({
          type: "job_progress",
          jobId: job.id,
          stage: "queue",
          at: Date.now(),
        });
      });
    }
    if (forceAuxClassifier && llamaSlots && !preserveMain) {
      console.error(
        JSON.stringify({
          event: "claude_classifier_preserve_skipped",
          job_id: job.id,
          session_id: job.session_id || null,
          request_kind: requestKind,
          borrow: slotLease?.borrow ?? null,
          parallel: effectiveParallelSlots(),
          note: "severity job would clobber main KV and cold-miss shared prefix",
        }),
      );
    }
    const inferenceTools =
      Array.isArray(split?.tools) && split.tools.length > 0
        ? split.tools
        : Array.isArray(job.tools) && job.tools.length > 0
          ? job.tools
          : undefined;
    const inferenceToolChoice =
      inferenceTools != null ? job.tool_choice : undefined;
    // Same bytes runInference uses for LCP - needed before aux so we can
    // restore a content-addressed shared prefix across /aux session ids.
    const sharedPromptBytes = renderPromptBytes(
      inferenceMessages,
      inferenceTools,
      inferenceToolChoice,
    );
    const sharedRuntimeKey = sharedPrefixRuntimeKey({
      modelId,
      chatTemplate,
      cacheTypeK: kv.cacheTypeK,
      cacheTypeV: kv.cacheTypeV,
      ctx: codingCtxTokens(),
      callerScope: cacheScope,
    });
    // Written inside the inference closures below; read through the box so the type is not
    // narrowed to the `null` initializer at the reads after them.
    const sharedPrefixBox: { metrics: SharedPrefixKvMetrics | null } = { metrics: null };
    let sharedPrefixSaveOk: boolean | null = null;
    let sharedPrefixLifecycle: Record<string, unknown> | null = null;
    let mainPreserveDebug: Record<string, unknown> | null = null;
    if (severityConstraint && !job.grammar?.trim()) {
      console.log(
        JSON.stringify({
          event: "claude_classifier_constraint_agent",
          job_id: job.id,
          session_id: job.session_id || null,
          kind: severityConstraint.kind,
          note: "API job lacked grammar; attached from sidecar semantics",
        }),
      );
    }
    if (forceAuxClassifier) {
      const slotPlan = {
        event: "claude_classifier_slot_plan",
        request_id: job.id,
        job_id: job.id,
        session_id: job.session_id || null,
        request_kind: requestKind,
        requestKind,
        preserve_main: preserveMain,
        borrow: slotLease?.borrow ?? null,
        slot: preferredSlot,
        shared_prefix: sharedPrefixForJob,
        shared_prefix_enabled: sharedPrefixKvEnabled(),
        constrained: Boolean(severityConstraint?.grammar?.trim()),
        grammar_constrained_decoding: Boolean(
          severityConstraint?.grammar?.trim() || job.grammar?.trim(),
        ),
        classifier_constraint_kind:
          severityConstraint?.kind || job.classifier_constraint_kind || null,
      };
      console.log(JSON.stringify(slotPlan));
      if (manthanDebugEnabled()) {
        writeManthanDebugArtifact("classifier-slot-plan.json", slotPlan, {
          jobId: job.id,
        });
      }
    }
    const inference = () => runInference(
      inferenceMessages,
      (token) => {
        // Fallback path when onDelta is absent (should be rare).
        send({ type: "job_token", jobId: job.id, token, at: Date.now() });
      },
      ac.signal,
      {
        tools: inferenceTools,
        tool_choice: inferenceToolChoice,
        parallel_tool_calls: job.parallel_tool_calls,
        temperature: job.temperature,
        max_tokens: job.max_tokens,
        // Laguna template pre-closes </think> if enable_thinking is false; unset
        // must not fall through to LLAMA_REASONING=off → false. GLM-5.3 self-host
        // maps to a level its template renders (agentReasoningEffortForJob).
        reasoning_effort: agentReasoningEffortForJob(modelId, job.reasoning_effort),
        skipToolAvoidance: job.skip_tool_avoidance === true,
        stop: job.stop,
        responseFormat: job.response_format,
        grammar: severityConstraint?.grammar || job.grammar,
        classifierConstraintKind:
          severityConstraint?.kind || job.classifier_constraint_kind,
        jobId: job.id,
        sessionId: job.session_id,
        preferredSlotId: preferredSlot,
        // Read when the request goes out: a preserved slot's erase (beforeRun) may have failed by then. llama.cpp
        // slots are isolated by erase; vLLM / SGLang / MLX get a per-caller `cache_salt` (a fresh random one for a
        // no-reuse job, which on MLX also sends cache_prompt=false).
        ...engineCacheRequest({
          engine: cacheEngine,
          decision: cacheDecision,
          cachePrompt,
          slotIsolationFailed,
        }),
        stages,
        onDelta: (delta) => {
          touchSglangGpuLaneActivity(job.id);
          uxJobDelta({
            jobId: job.id,
            content: delta.content,
            toolCalls: !!(delta.tool_calls && delta.tool_calls.length > 0),
          });
          send({
            type: "job_token",
            jobId: job.id,
            delta,
            // Send time for the API's stream timing (D3); numbers only.
            at: Date.now(),
          });
        },
        onProgress: (stage, detail) => {
          uxJobProgress({
            jobId: job.id,
            stage,
            promptTokens: detail?.prompt_tokens,
            promptTokensProcessed: detail?.prompt_tokens_processed,
            promptTokensCached: detail?.prompt_tokens_cached,
            percent: detail?.percent,
          });
          send({
            type: "job_progress",
            jobId: job.id,
            stage,
            at: Date.now(),
            prompt_tokens: detail?.prompt_tokens,
            prompt_tokens_processed: detail?.prompt_tokens_processed,
            prompt_tokens_cached: detail?.prompt_tokens_cached,
            percent: detail?.percent,
          });
        },
      },
    );
    let preservedMain = false;
    let restoreFailed = false;
    let preserveError: string | undefined;
    const result = preserveMain
      ? await (async () => {
          // Set by beforeRun (a callback), read after withMainSlotPreserved resolves.
          const prefixRestoreBox: {
            current: Awaited<ReturnType<typeof restoreSharedPrefixIfAny>> | null;
          } = { current: null };
          let savedEntryFilename: string | null = null;
          let savedPrefixTokens: number | null = null;
          const preserved = withMainSlotPreserved({
            llamaUrl,
            slotId: preferredSlot,
            mainKvTokensBefore: ownerBefore?.promptTokens ?? null,
            beforeRun:
              sharedPrefixForJob || slotScopePlan.erase
                ? async () => {
                    // Main KV is saved: drop another caller's KV before this aux reuses anything.
                    await isolateSlotForCaller();
                    noteSlotOwnedByCaller();
                    if (!sharedPrefixForJob) return;
                    const prefixRestore = await restoreSharedPrefixIfAny({
                      llamaUrl,
                      slotId: preferredSlot,
                      runtimeKey: sharedRuntimeKey,
                      promptBytes: sharedPromptBytes,
                    });
                    prefixRestoreBox.current = prefixRestore;
                    if (prefixRestore.error) {
                      console.warn(
                        JSON.stringify({
                          event: "shared_prefix_kv_restore_failed",
                          job_id: job.id,
                          session_id: job.session_id || null,
                          error: prefixRestore.error,
                        }),
                      );
                    }
                  }
                : undefined,
            run: inference,
            afterRun:
              sharedPrefixForJob
                ? async (auxResult) => {
                    const promptTok = Math.max(
                      0,
                      Number(auxResult.tokensIn) || 0,
                    );
                    const saved = await saveSharedPrefixKv({
                      llamaUrl,
                      slotId: preferredSlot,
                      runtimeKey: sharedRuntimeKey,
                      promptBytes: sharedPromptBytes,
                      promptTokens: promptTok,
                    });
                    sharedPrefixSaveOk = saved.ok;
                    savedEntryFilename = saved.entry?.filename ?? null;
                    savedPrefixTokens = saved.entry?.promptTokens ?? promptTok;
                    if (!saved.ok) {
                      console.warn(
                        JSON.stringify({
                          event: "shared_prefix_kv_save_failed",
                          job_id: job.id,
                          session_id: job.session_id || null,
                          error: saved.error ?? "save failed",
                        }),
                      );
                    }
                  }
                : undefined,
          });
          // The aux threw: its own restore may or may not have put the owner's KV back, so the slot is unknown.
          const wrapped = await preserved.catch((err: unknown) => {
            forgetSlotKvScope(preferredSlot);
            throw err;
          });
          if (!wrapped.ran || wrapped.result == null) {
            throw new Error(
              wrapped.error || "main slot save failed; aux was not run",
            );
          }
          preservedMain = wrapped.restored;
          restoreFailed = !wrapped.restored;
          preserveError = wrapped.error;
          // Restored: the slot holds its owner's KV again. Not restored: it holds this aux's prompt.
          if (wrapped.restored) {
            if (slotScopePlan.previous == null) forgetSlotKvScope(preferredSlot);
            else noteSlotKvScope(preferredSlot, slotScopePlan.previous);
          } else {
            noteSlotOwnedByCaller();
          }
          const auxResult = wrapped.result;
          const prefixRestore = prefixRestoreBox.current;
          const promptTok = Math.max(0, Number(auxResult.tokensIn) || 0);
          const usageCachedAux =
            auxResult.cachedTokens != null &&
            Number.isFinite(Number(auxResult.cachedTokens))
              ? Math.max(0, Math.floor(Number(auxResult.cachedTokens)))
              : null;
          const sharedPrefixMetrics = buildSharedPrefixKvMetrics({
            promptBytes: sharedPromptBytes.length,
            promptTokens: promptTok || null,
            match: prefixRestore?.match ?? null,
            restored: prefixRestore?.restored === true,
            restoreTimeMs: prefixRestore?.restoreTimeMs ?? 0,
            cacheSource: prefixRestore?.cacheSource ?? "none",
            cachedTokens: usageCachedAux,
            ttftMs: auxResult.ttftMs ?? null,
            mainRestored: wrapped.restored,
          });
          sharedPrefixBox.metrics = sharedPrefixMetrics;
          sharedPrefixLifecycle = {
            request_id: job.id,
            session_id: job.session_id || null,
            lookup_key: prefixRestore?.lookup?.lookup_key ?? null,
            bins_considered: prefixRestore?.lookup?.bins_considered ?? [],
            selected_bin: prefixRestore?.match?.entry.filename ?? null,
            exact_shared_prefix_tokens:
              prefixRestore?.match?.sharedTokens ?? 0,
            restored_tokens:
              prefixRestore?.restoredTokensFromLlama ??
              (prefixRestore?.restored
                ? prefixRestore.match?.sharedTokens ?? 0
                : 0),
            fresh_tokens: sharedPrefixMetrics.freshTokens,
            restore_duration_ms: prefixRestore?.restoreTimeMs ?? 0,
            saved_prefix_tokens: savedPrefixTokens,
            output_bin_filename: savedEntryFilename,
            save_success: sharedPrefixSaveOk,
            cache_source: sharedPrefixMetrics.cacheSource,
          };
          mainPreserveDebug = {
            request_id: job.id,
            session_id: job.session_id || null,
            main_kv_tokens_before: ownerBefore?.promptTokens ?? null,
            main_snapshot_filename: mainSlotFilename(preferredSlot),
            preserve_success: wrapped.saved,
            main_restore_attempted: true,
            restore_success: wrapped.restored,
            tokens_after_restore: slotOwner(preferredSlot)?.promptTokens ?? null,
            slot_owner_after: (() => {
              const o = slotOwner(preferredSlot);
              return o
                ? {
                    session_id: o.sessionId,
                    kind: o.kind,
                    prompt_tokens: o.promptTokens,
                    kv_state: o.kvState,
                  }
                : null;
            })(),
            error: wrapped.error ?? null,
          };
          return auxResult;
        })()
      : await (async () => {
          // Dedicated aux slot (parallel>=2): still reuse classifier shared-prefix.
          if (requestKind !== "aux" || !sharedPrefixForJob) {
            return inference();
          }
          let prefixRestore: Awaited<
            ReturnType<typeof restoreSharedPrefixIfAny>
          > | null = null;
          prefixRestore = await restoreSharedPrefixIfAny({
            llamaUrl,
            slotId: preferredSlot,
            runtimeKey: sharedRuntimeKey,
            promptBytes: sharedPromptBytes,
          });
          const auxResult = await inference();
          const promptTok = Math.max(0, Number(auxResult.tokensIn) || 0);
          const saved = await saveSharedPrefixKv({
            llamaUrl,
            slotId: preferredSlot,
            runtimeKey: sharedRuntimeKey,
            promptBytes: sharedPromptBytes,
            promptTokens: promptTok,
          });
          sharedPrefixSaveOk = saved.ok;
          const usageCachedAux =
            auxResult.cachedTokens != null &&
            Number.isFinite(Number(auxResult.cachedTokens))
              ? Math.max(0, Math.floor(Number(auxResult.cachedTokens)))
              : null;
          const sharedPrefixMetrics = buildSharedPrefixKvMetrics({
            promptBytes: sharedPromptBytes.length,
            promptTokens: promptTok || null,
            match: prefixRestore?.match ?? null,
            restored: prefixRestore?.restored === true,
            restoreTimeMs: prefixRestore?.restoreTimeMs ?? 0,
            cacheSource: prefixRestore?.cacheSource ?? "none",
            cachedTokens: usageCachedAux,
            ttftMs: auxResult.ttftMs ?? null,
            mainRestored: null,
          });
          sharedPrefixBox.metrics = sharedPrefixMetrics;
          sharedPrefixLifecycle = {
            request_id: job.id,
            session_id: job.session_id || null,
            lookup_key: prefixRestore?.lookup?.lookup_key ?? null,
            bins_considered: prefixRestore?.lookup?.bins_considered ?? [],
            selected_bin: prefixRestore?.match?.entry.filename ?? null,
            exact_shared_prefix_tokens:
              prefixRestore?.match?.sharedTokens ?? 0,
            restored_tokens:
              prefixRestore?.restoredTokensFromLlama ??
              (prefixRestore?.restored
                ? prefixRestore.match?.sharedTokens ?? 0
                : 0),
            fresh_tokens: sharedPrefixMetrics.freshTokens,
            restore_duration_ms: prefixRestore?.restoreTimeMs ?? 0,
            saved_prefix_tokens: saved.entry?.promptTokens ?? promptTok,
            output_bin_filename: saved.entry?.filename ?? null,
            save_success: saved.ok,
            cache_source: sharedPrefixMetrics.cacheSource,
          };
          return auxResult;
        })();
    const selected = (result.tool_calls || []).map((t) => t.function.name);
    const promptTokens = Math.max(0, Number(result.tokensIn) || 0);
    // llama.cpp only: timings.prompt_n = newly evaluated (not total prompt).
    const llamaPromptN =
      result.promptN != null && Number.isFinite(Number(result.promptN))
        ? Math.max(0, Math.floor(Number(result.promptN)))
        : null;
    const usageCached =
      result.cachedTokens != null && Number.isFinite(Number(result.cachedTokens))
        ? Math.max(0, Math.floor(Number(result.cachedTokens)))
        : null;
    // Prefer engine-reported cache hits (vLLM prompt_tokens_details / llama cache_n).
    // Do not invent reuse from LCP. When unknown, leave null (UI shows N/A).
    let newlyEvaluatedTokens: number;
    let cachedTokensReport: number | null;
    if (usageCached != null && promptTokens > 0) {
      cachedTokensReport = Math.min(usageCached, promptTokens);
      newlyEvaluatedTokens = Math.max(0, promptTokens - cachedTokensReport);
    } else if (llamaPromptN != null && promptTokens > 0) {
      newlyEvaluatedTokens = Math.min(promptTokens, llamaPromptN);
      cachedTokensReport = Math.max(0, promptTokens - newlyEvaluatedTokens);
    } else {
      newlyEvaluatedTokens = promptTokens;
      cachedTokensReport = null;
    }
    const hitPct = reusePct(cachedTokensReport, promptTokens);
    if (hitPct != null) noteCacheHit(hitPct);
    const pickReason = slotLease?.reason ?? null;
    if (slotLease) {
      finishSlotRequest({
        slotId: preferredSlot,
        sessionId: job.session_id || "",
        kind: requestKind,
        promptTokens,
        preservedMain: preservedMain && !restoreFailed,
        generation: slotLease.generation,
        borrow: slotLease.borrow,
        restoreFailed,
      });
      slotLease = null;
    }
    const ownerAfter = slotOwner(preferredSlot);
    const sharedPrefixMetrics = sharedPrefixBox.metrics;
    if (sharedPrefixMetrics) {
      console.log(
        JSON.stringify(
          sharedPrefixKvLogFields(sharedPrefixMetrics, {
            job_id: job.id,
            session_id: job.session_id || null,
            request_type: requestKind,
            slot: preferredSlot,
            cached_tokens: cachedTokensReport,
          }),
        ),
      );
    }
    const effectiveGrammar =
      severityConstraint?.grammar || job.grammar || "";
    const effectiveConstraintKind =
      severityConstraint?.kind || job.classifier_constraint_kind || null;
    const predictedNForDecode =
      result.predictedN != null && Number.isFinite(Number(result.predictedN))
        ? Math.max(0, Math.floor(Number(result.predictedN)))
        : result.tokensOut != null
          ? Math.max(0, Math.floor(Number(result.tokensOut)))
          : null;
    const decodeTokS =
      result.predictedMs != null &&
      result.predictedMs > 0 &&
      predictedNForDecode != null &&
      predictedNForDecode > 0
        ? Math.round(((predictedNForDecode / result.predictedMs) * 1000) * 10) /
          10
        : null;
    if (effectiveGrammar.trim() || effectiveConstraintKind) {
      const rawResult = (result.content || "").trim();
      console.log(
        JSON.stringify({
          event: "claude_classifier_metrics",
          job_id: job.id,
          session_id: job.session_id || null,
          model: modelId,
          prompt_tokens: promptTokens,
          shared_prefix_restored:
            sharedPrefixMetrics?.restoredKvTokens ?? 0,
          fresh_tokens:
            sharedPrefixMetrics?.freshTokens ?? newlyEvaluatedTokens,
          ttft_ms: result.ttftMs ?? null,
          decode_tok_per_s: decodeTokS,
          raw_result: rawResult.slice(0, 200),
          parsed_severity: parseClassifierSeverity(rawResult),
          constrained_decoding: Boolean(effectiveGrammar.trim()),
          classifier_constraint_kind: effectiveConstraintKind,
          request_kind: requestKind,
          main_preserved: preservedMain && !restoreFailed,
          timeout_or_cancelled:
            ac.signal.aborted || cancelledJobIds.has(job.id),
          cache_source: sharedPrefixMetrics?.cacheSource ?? null,
        }),
      );
    }
    if (manthanDebugEnabled()) {
      const perf = {
        request_id: job.id,
        session_id: job.session_id || null,
        request_kind: requestKind,
        prompt_tokens: promptTokens,
        cache_n: cachedTokensReport,
        fresh_tokens: newlyEvaluatedTokens,
        reuse_pct: hitPct,
        ttft_ms: result.ttftMs ?? null,
        prompt_eval_ms: result.promptMs ?? null,
        decode_tok_per_s: decodeTokS,
        predicted_ms: result.predictedMs ?? null,
      };
      writeManthanDebugArtifact("perf.json", perf, { jobId: job.id });
      if (sharedPrefixLifecycle) {
        writeManthanDebugArtifact(
          "shared-prefix.json",
          sharedPrefixLifecycle,
          { jobId: job.id },
        );
      }
      if (mainPreserveDebug) {
        writeManthanDebugArtifact("main-preserve.json", mainPreserveDebug, {
          jobId: job.id,
        });
      }
      const inventoryAfter = captureSlotCacheInventory();
      writeManthanDebugArtifact(
        "slot-cache-inventory-after.json",
        inventoryAfter,
        { jobId: job.id },
      );
      writeManthanDebugArtifact(
        "slot-cache-inventory.json",
        inventoryAfter,
        { jobId: job.id },
      );
      if (forceAuxClassifier) {
        const snapshotRestoreSuccess =
          (sharedPrefixMetrics?.restoredKvTokens ?? 0) > 0 ||
          sharedPrefixMetrics?.cacheSource === "shared_prefix_bin";
        // warm = llama actually reused KV. Disk restore alone is not warm
        // (hybrid SWA: restore can succeed with cache_n=0 until checkpoints persist).
        const warm =
          cachedTokensReport != null && cachedTokensReport > 0;
        recordClassifierDebugSummary({
          job_id: job.id,
          session_id: job.session_id || null,
          cold_warm: warm ? "warm" : "cold",
          shared_prefix_restored: snapshotRestoreSuccess,
          shared_prefix_restored_tokens:
            sharedPrefixMetrics?.restoredKvTokens ?? 0,
          save_success:
            !sharedPrefixForJob || sharedPrefixSaveOk === true,
          ttft_ms: result.ttftMs ?? null,
          cache_n: cachedTokensReport,
          preserve_main: preserveMain,
          main_restore_success: preserveMain
            ? preservedMain && !restoreFailed
            : null,
        });
      } else if (requestKind === "main") {
        recordMainAfterClassifierDebugSummary({
          job_id: job.id,
          session_id: job.session_id || null,
          restore_success: null,
          cache_n: cachedTokensReport,
          reuse_pct: hitPct,
          prompt_tokens: promptTokens,
          fresh_tokens: newlyEvaluatedTokens,
          owner_kind: ownerAfter?.kind ?? null,
        });
      }
    }
    console.log(
      JSON.stringify({
        event: "llama_slot_turnover",
        request_type: requestKind,
        session_id: job.session_id || null,
        slot: preferredSlot,
        prompt_tokens: promptTokens,
        cached_tokens: cachedTokensReport,
        reuse_pct: hitPct,
        owner_before: ownerBefore
          ? {
              session_id: ownerBefore.sessionId,
              kind: ownerBefore.kind,
              prompt_tokens: ownerBefore.promptTokens,
            }
          : null,
        owner_after: ownerAfter
          ? {
              session_id: ownerAfter.sessionId,
              kind: ownerAfter.kind,
              prompt_tokens: ownerAfter.promptTokens,
            }
          : null,
        preserved_main: preservedMain && !restoreFailed,
        kv_state: ownerAfter?.kvState ?? null,
        preserve_error: preserveError ?? null,
        pick_reason: pickReason,
      }),
    );
    if (
      (isGpuServerRuntime(runtimeKind) ||
        isGpuServerRuntime(runtime?.runtimeKind)) &&
      usageCached != null
    ) {
      console.log(
        JSON.stringify({
          event: "gpu_server_prefix_cache",
          job_id: job.id,
          session_id: job.session_id || null,
          prompt_tokens: promptTokens,
          cached_tokens: usageCached,
          hit: usageCached > 0,
        }),
      );
    }
    const promptTokS =
      result.promptMs && result.promptMs > 0 && newlyEvaluatedTokens > 0
        ? (newlyEvaluatedTokens / result.promptMs) * 1000
        : null;
    if (
      promptTokS != null &&
      promptTokS < 20 &&
      promptTokens > 0 &&
      cachedTokensReport != null &&
      cachedTokensReport / promptTokens >= 0.9 &&
      newlyEvaluatedTokens > 0
    ) {
      console.warn(
        JSON.stringify({
          event: "slow_cache_hit_prefill",
          job_id: job.id,
          session_id: job.session_id || null,
          prompt_tokens: promptTokens,
          cached_tokens: cachedTokensReport,
          newly_evaluated_tokens: newlyEvaluatedTokens,
          prompt_ms: result.promptMs ?? null,
          prompt_tok_per_s: Math.round(promptTokS * 10) / 10,
          note: "high cache% but low prompt tok/s - live KV/RPC may be stalling",
        }),
      );
    }
    const ttftImprovementMs = estimateTtftImprovementMs({
      baseCacheHit: baseCache.baseCacheHit,
      warmed: baseCache.warmed,
      restoredTokens: baseCache.restoredTokens,
      restoreTimeMs: baseCache.restoreTimeMs,
      newlyEvaluatedTokens,
      promptMs: result.promptMs,
    });
    console.log(
      JSON.stringify({
        event: "timing.job_summary",
        job_id: job.id,
        session_id: job.session_id || null,
        timing: {
          agent_prep_ms: agentPrepMs ?? null,
          base_restore_ms: baseCache.restoreTimeMs || 0,
          base_warm_ms: baseCache.warmTimeMs || 0,
          llama_prompt_ms: result.promptMs ?? null,
          ttft_ms: result.ttftMs ?? null,
          predicted_ms: result.predictedMs ?? null,
        },
        tokens: {
          prompt_tokens: promptTokens,
          cached_tokens_report: cachedTokensReport,
          newly_evaluated_tokens: newlyEvaluatedTokens,
          llama_prompt_n: llamaPromptN,
          usage_cached_raw: usageCached,
        },
        flags: {
          cache_prompt: cachePrompt !== false,
          cache_generation: job.cache_generation ?? null,
          cache_branch_reset: branchReset,
          cache_branch_reset_reason: job.cache_branch_reset_reason || null,
          base_cache_hit: baseCache.baseCacheHit,
          base_warmed: baseCache.warmed,
          affinity_hit: job.session_affinity_hit === true,
          restore_base_prefix: job.restore_base_prefix === true,
          hot_ok: hotOk,
          slot_id: result.slotId ?? preferredSlot,
          helper_count: boundRpcPeers
            ? boundRpcPeers.split(",").filter(Boolean).length
            : 0,
          rpc_peers: boundRpcPeers || null,
          tensor_split: boundTensorSplit || null,
        },
      }),
    );
    console.log(
      `[job ${job.id}] finish=${result.finish_reason}` +
        (selected.length ? ` selected_tools=[${selected.join(", ")}]` : "") +
        (result.content?.length
          ? ` content_chars=${result.content.length}`
          : "") +
        (cachedTokensReport != null
          ? ` cached_tokens=${cachedTokensReport}`
          : "") +
        (result.slotId != null ? ` slot_id=${result.slotId}` : "") +
        (baseCache.baseCacheHit
          ? ` base_cache_hit restored=${baseCache.restoredTokens}`
          : baseCache.warmed
            ? ` base_cache_warmed=${baseCache.warmTokens}`
            : ""),
    );
    console.log(
      JSON.stringify({
        event: "base_prefix_metrics",
        job_id: job.id,
        session_id: job.session_id || null,
        base_cache_hit: baseCache.baseCacheHit,
        restored_tokens: baseCache.restoredTokens,
        restore_time_ms: baseCache.restoreTimeMs,
        newly_evaluated_tokens: newlyEvaluatedTokens,
        warmed: baseCache.warmed,
        warm_tokens: baseCache.warmTokens,
        warm_time_ms: baseCache.warmTimeMs,
        ttft_ms: result.ttftMs ?? null,
        ttft_improvement_ms: ttftImprovementMs ?? null,
        fingerprint: baseCache.fingerprint || null,
      }),
    );
    console.log(
      JSON.stringify({
        event: "agent_stage_timings",
        job_id: job.id,
        session_id: job.session_id || null,
        routing_ms: routingMs ?? null,
        agent_prep_ms: agentPrepMs ?? null,
        marks_ms: stages.toSinceStartRecord(),
        spans: {
          normalize_ms: stages.span("job_received", "normalize_done") ?? null,
          base_split_ms: stages.span("normalize_done", "base_split_done") ?? null,
          base_restore_ms:
            stages.span("base_restore_start", "base_restore_done") ?? null,
          model_load_ms:
            stages.span("llama_fetch_start", "model_load_done") ?? null,
          to_first_token_ms:
            stages.span("llama_fetch_start", "first_token") ?? null,
          prompt_eval_to_first_token_ms:
            stages.span("prompt_eval_done", "first_token") ??
            stages.span("first_raw_llama_sse", "first_content_token") ??
            null,
          first_downstream_ms:
            stages.span("llama_fetch_start", "first_downstream_sse") ?? null,
          decode_ms:
            stages.span("first_token", "inference_done") ??
            stages.span("first_content_token", "llama_generation_completed") ??
            null,
        },
      }),
    );
    send({
      type: "job_result",
      jobId: job.id,
      content: result.content,
      tool_calls: result.tool_calls,
      finish_reason: result.finish_reason,
      stop_sequence: result.stop_sequence ?? null,
      tokensIn: result.tokensIn,
      tokensOut: result.tokensOut,
      ttftMs: result.ttftMs,
      promptMs: result.promptMs,
      predictedMs: result.predictedMs,
      promptN: llamaPromptN ?? result.promptN,
      predictedN: result.predictedN,
      cachedTokens: cachedTokensReport ?? undefined,
      coldStart: result.coldStart,
      modelLoad: result.modelLoad,
      modelLoadMs: result.modelLoadMs,
      routingMs,
      contextN: codingCtxTokens(),
      toolCallCount: result.tool_calls?.length || 0,
      slotId: result.slotId ?? preferredSlot,
      baseCacheHit: baseCache.baseCacheHit,
      restoredTokens: baseCache.restoredTokens,
      restoreTimeMs: baseCache.restoreTimeMs,
      newlyEvaluatedTokens,
      ttftImprovementMs,
      baseCacheWarmed: baseCache.warmed,
      baseCacheFingerprint: baseCache.fingerprint || undefined,
      agentStageMarksJson: serializeStageMarks(stages),
      agentPrepMs,
      llamaRequestStartedAt: stages.at("llama_fetch_start") ?? undefined,
      ...(await (async () => {
        try {
          const { getCancelKvCounters } = await import(
            "../../../shared/session-cache-telemetry"
          );
          const c = getCancelKvCounters();
          return {
            cancelErasedKv: c.cancel_erased_kv,
            cancelPreservedKv: c.cancel_preserved_kv,
          };
        } catch {
          return {};
        }
      })()),
    });
    const mappingOk = jobLlamaTasks.get(job.id);
    console.log(
      JSON.stringify({
        event: "final_status",
        job_id: job.id,
        final_status: "succeeded",
        llama_task_id: mappingOk?.llamaTaskId ?? null,
        slot_ids: mappingOk?.slotIds ?? [],
        model_processing_stopped_ms: mappingOk?.startedAt
          ? Date.now() - mappingOk.startedAt
          : null,
      }),
    );
    jobFinishedOk = true;
    const outTok =
      result.tokensOut != null && Number.isFinite(Number(result.tokensOut))
        ? Math.max(0, Math.floor(Number(result.tokensOut)))
        : null;
    const decodeTokPerSec =
      result.predictedMs &&
      result.predictedMs > 0 &&
      outTok != null &&
      outTok > 0
        ? (outTok / result.predictedMs) * 1000
        : null;
    jobFinishMeta = {
      promptTokens: promptTokens,
      outputTokens: outTok,
      elapsedMs: Date.now() - jobStartedAt,
      decodeTokPerSec,
      slotIds:
        result.slotId != null
          ? [result.slotId]
          : mappingOk?.slotIds,
    };
  } catch (err) {
    if (slotLease) {
      releaseSlotLease(slotLease.slotId, slotLease.generation);
      slotLease = null;
    }
    const raw = err instanceof Error ? err.message : String(err);
    const cancelled =
      /Generation stopped|operation was aborted|AbortError/i.test(raw);
    // Local mode: a stopped request (client gone, Ctrl-C) is a normal cancellation, not a failure.
    if (cancelled && isLocalMode()) console.log(`[job ${job.id}] cancelled: ${raw}`);
    else console.warn(`[job ${job.id}] inference failed:`, raw);
    const msg = cancelled ? "Generation stopped." : friendlyError(err);
    const mapping = jobLlamaTasks.get(job.id);
    console.log(
      JSON.stringify({
        event: "final_status",
        job_id: job.id,
        final_status: cancelled ? "cancelled" : "failed",
        llama_task_id: mapping?.llamaTaskId ?? null,
        slot_ids: mapping?.slotIds ?? [],
        model_processing_stopped_ms: mapping?.startedAt
          ? Date.now() - mapping.startedAt
          : null,
      }),
    );
    send({
      type: "job_failed",
      jobId: job.id,
      error: msg,
    });
    // Local recovery: dead llama after helper kill / crashed full worker.
    if (
      /unable to connect|econnrefused|fetch failed|connection refused/i.test(
        msg,
      )
    ) {
      if (SHARD_ROLE === "leader") {
        detachLeader(msg);
      } else if (SHARD_ROLE === "full") {
        console.warn("full worker llama unreachable - marking not ready");
        try {
          runtime?.stop();
        } catch {
          // ignore
        }
        runtime = null;
        shardReady = false;
      }
    }
  } finally {
    unbindManthanDebugJob(job.id);
    if (debugRestricted) releaseManthanDebugJob(job.id);
    if (useSglangGpuLane) {
      await releaseSglangGpuLane(job.id, {
        llamaUrl,
        aborted: ac.signal.aborted,
      });
    }
    releaseInferenceLane(job.id);
    jobAbortControllers.delete(job.id);
    sessionWaitJobIds.delete(job.id);
    activeJobIds.delete(job.id);
    uxJobFinished({
      jobId: job.id,
      ok: jobFinishedOk,
      busy: activeJobCount(),
      maxSlots: effectiveParallelSlots(),
      ...jobFinishMeta,
    });
    // Keep mapping briefly for cancel-ack logs; drop after job ends.
    setTimeout(() => jobLlamaTasks.delete(job.id), 5_000);
    send({
      type: "heartbeat",
      status: heartbeatStatus(),
      modelId,
      shardReady,
      ...slotFields(),
      ...specsFields(),
    });
  }
}

/** True once the API has answered this process's hello with `ok`. */
let acceptedByApi = false;

function configuredApiHostLabel(): string {
  try {
    return new URL(API_URL.replace(/^ws/i, "http")).host;
  } catch {
    return API_URL;
  }
}

function credentialRejectedMessage(detail: string): string {
  const why = detail.trim().slice(0, 200);
  return (
    `[manthan] Manthan rejected this machine's credential${why ? ` (${why})` : ""}. ` +
    "This machine is configured for connected mode, so it is not falling back to local mode. " +
    "Run `manthan configure` to fix the key, or `manthan run --local` to serve on this machine only."
  );
}

function apiUnreachableMessage(detail: string): string {
  return (
    `[manthan] Cannot reach the Manthan API at ${configuredApiHostLabel()}. ` +
    "This machine is configured for connected mode, so it is not falling back to local mode. " +
    "Check the network or VPN and run `manthan run` again, or run `manthan run --local` to serve on this machine only." +
    (detail ? `\n[manthan] ${detail}` : "")
  );
}

/**
 * Connected start refused before the API ever accepted this machine (Mac CLI path only): say why,
 * stop whatever this process started, and exit. Local serving is never started from here.
 */
let connectedStartFailed = false;
function exitConnectedStartFailure(code: number, message: string): void {
  if (connectedStartFailed) return;
  connectedStartFailed = true;
  if (reconnectTimer) clearTimeout(reconnectTimer);
  if (heartbeatTimer) clearInterval(heartbeatTimer);
  teardownEnterpriseUx();
  console.error(message);
  abortAllInflightJobs("connected start refused");
  runShutdownHooks();
  // Same engine teardown as a signal exit, when this process started an engine.
  if (runtime !== null) {
    try {
      stopSidecarChild("connected start refused");
    } catch {
      // ignore
    }
    try {
      stopRuntime("connected start refused");
    } catch {
      // ignore
    }
    sweepInferPoolInference({ signal: "SIGTERM" });
    sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
  }
  process.exit(code);
}

/**
 * Stop one job: mark it cancelled, stop the engine request, abort the generation. Called for a
 * `job_cancel` frame from the API and by the local broker when a local client goes away.
 */
function cancelJob(jobId: string): void {
  cancelledJobIds.add(jobId);
  // Expire the cancel mark so a later legitimate retry of the same id works.
  setTimeout(() => cancelledJobIds.delete(jobId), 120_000);
  // Keep the READY hot mark. Cancel aborts generation and (with preserve-on-
  // stop) leaves slot KV intact - OpenCode cancel→retry must still LCP.
  // Hot is cleared only on llama death / branch reset / model rebind.
  console.log(
    JSON.stringify({
      event: "client_cancel_received",
      job_id: jobId,
      llama_task_id: jobLlamaTasks.get(jobId)?.llamaTaskId ?? null,
      slot_ids: jobLlamaTasks.get(jobId)?.slotIds ?? [],
      clear_hot: false,
    }),
  );
  const ac = jobAbortControllers.get(jobId);
  void (async () => {
    // SGLang 0.5.18: abort endpoints MUST run before killing the HTTP stream,
    // otherwise TokenizerManager drops rid_to_state and /abort_request no-ops
    // while the scheduler keeps decoding (spam: "state was deleted").
    await cancelJobLlama(jobId, `job_cancel:${jobId}`);
    if (ac) {
      console.log(
        JSON.stringify({
          event: "abort_controller_triggered",
          job_id: jobId,
          reason: "job_cancel",
        }),
      );
      console.log(`[job ${jobId}] cancel - aborting generation`);
      ac.abort();
    } else {
      console.log(
        `[job ${jobId}] cancel - no active generation yet (will block start)`,
      );
    }
  })();
}

function connect() {
  assertConnectedMode("connect");
  console.log(
    `connecting to ${API_URL} as ${MACHINE_ID} (model=${modelId} role=${SHARD_ROLE})`,
  );
  setUxStage("connect", "active", "opening secure channel");
  uxSetLink("connecting", "opening secure channel");

  // New socket first - old socket's close must see socket !== closedWs and
  // must not abort in-flight jobs (API closes prev on re-hello).
  const ws = new WebSocket(API_URL);
  socket = ws;

  const connectWatch = setTimeout(() => {
    if (socket !== ws || ws.readyState === WebSocket.OPEN) return;
    console.error(
      `[${SHARD_ROLE}] still connecting to ${API_URL} after 12s - Tailscale/API may be unreachable`,
    );
    uxSetLink(
      "reconnecting",
      "still reaching API after 12s - check WiFi / VPN",
    );
  }, 12_000);

  ws.addEventListener("open", () => {
    if (socket !== ws) return;
    clearTimeout(connectWatch);
    clearWsCloseAbortTimer();
    console.log(`[${SHARD_ROLE}] status: connected to API`);
    setUxStage("connect", "done", "API reached");
    setUxStage("ready", "active", "authenticating");
    uxSetLink("authenticating", "verifying member key");
    send(helloPayload());
    startHeartbeat();
  });

  ws.addEventListener("message", (event) => {
    if (socket !== ws) return;
    let msg: ServerMessage;
    try {
      msg = JSON.parse(String(event.data)) as ServerMessage;
    } catch {
      return;
    }

    if (msg.type === "video_job" || msg.type === "video_cancel") {
      void handleVideoServerMessage(msg, send, modelId);
      return;
    }
    if (msg.type === "ok") {
      acceptedByApi = true;
      console.log(
        `[${SHARD_ROLE}] status: authenticated · ${shardReady ? "READY" : "waiting"}`,
      );
      if (shardReady) {
        setUxStage("ready", "done", "authenticated");
        uxSetLink("live");
        uxSetCapacity({ busy: activeJobCount(), maxSlots });
      } else {
        setUxStage("ready", "active", "waiting for shard");
        uxSetLink("authenticating", "waiting for shard");
      }
      flushPendingControlPlane();
      if (isVideoModel(modelId)) {
        const active = videoJobInFlight();
        send({
          type: "video_resume",
          jobId: active?.jobId || "",
          childAlive: !!active,
        });
      }
      return;
    }
    if (msg.type === "helper_rpc_progress") {
      if (SHARD_ROLE === "leader") {
        noteRemoteHelperShipBytes(msg.helperId, msg.upBytes);
      }
      return;
    }
    if (msg.type === "error") {
      console.error("server error:", msg.error);
      // Mac CLI path, before the API ever accepted this machine: stop, never retry forever.
      if (!acceptedByApi && connectedFailFastEnabled()) {
        exitConnectedStartFailure(EXIT_CREDENTIAL_REJECTED, credentialRejectedMessage(String(msg.error || "")));
        return;
      }
      uxSetLink(
        "reconnecting",
        String(msg.error || "server error").slice(0, 80),
      );
      return;
    }
    if (msg.type === "shard_role") {
      void applyAssignedRole(msg.role, msg.modelFamily).catch((err) => {
        console.error(
          "shard_role apply failed:",
          err instanceof Error ? err.message : err,
        );
      });
      return;
    }
    if (msg.type === "shard_detach") {
      if (SHARD_ROLE === "leader") {
        if (startingLeader) {
          console.warn(
            `ignoring shard_detach during model bind (${msg.reason || "helper gone"}) - keep loading`,
          );
          return;
        }
        if (
          typeof msg.generation === "number" &&
          msg.generation !== shardGeneration
        ) {
          console.warn(
            `ignoring stale shard_detach gen=${msg.generation} (current=${shardGeneration}) reason=${msg.reason || ""}`,
          );
          return;
        }
        detachLeader(msg.reason || "helper gone");
      }
      return;
    }
    if (msg.type === "rpc_connect") {
      if (SHARD_ROLE !== "helper" || !peerPort) {
        console.warn(
          `rpc_connect ignored (role=${SHARD_ROLE} port=${peerPort || "none"})`,
        );
        return;
      }
      void (async () => {
        try {
          await bridgeHelperRpcConnect({
            apiRpcUrl: await resolveRpcWsUrlPreferLocal(API_URL),
            token: MACHINE_TOKEN,
            connId: msg.connId,
            leaderId: msg.leaderMachineId,
            helperId: MACHINE_ID,
            localRpcPort: peerPort,
          });
        } catch (err) {
          console.error(
            "rpc_connect bridge failed:",
            err instanceof Error ? err.message : err,
          );
        }
      })();
      return;
    }
    if (msg.type === "p2p_dial") {
      if (SHARD_ROLE !== "helper" || !peerPort) {
        console.warn(`p2p_dial ignored (role=${SHARD_ROLE})`);
        return;
      }
      // Leader asks helper to free ggml before DIRECT dial (no API schema change).
      if (String(msg.connId || "").startsWith("rpc_reset:")) {
        const mode = String(msg.connId).startsWith("rpc_reset:hard:")
          ? "hard"
          : "soft";
        void resetHelperRpcSlot(
          `leader requested rpc_reset (${mode}) before bind`,
          mode,
          {
            leaderMachineId: msg.leaderMachineId,
            connId: msg.connId,
          },
        );
        return;
      }
      if (helperDialOutBusy) {
        console.warn(
          `[lan] dial-out ignored - bridge already live (prevents ggml Accept/Close flap)`,
        );
        return;
      }
      helperDialOutBusy = true;
      void (async () => {
        let hitSocket: import("node:net").Socket | null = null;
        let ggml: import("node:net").Socket | null = null;
        const clearBusy = () => {
          if (helperDialOutAbort === abortDial) helperDialOutAbort = null;
          helperDialOutBusy = false;
        };
        const abortDial = () => {
          try {
            hitSocket?.destroy();
          } catch {
            // ignore
          }
          try {
            ggml?.destroy();
          } catch {
            // ignore
          }
          clearBusy();
        };
        helperDialOutAbort = abortDial;
        try {
          console.log(
            `[lan] dial-out to leader ${msg.leaderMachineId} (${msg.candidates.length} candidates)`,
          );
          const hit = await dialP2PCandidates(
            msg.candidates.map((c) => ({
              host: c.host,
              port: c.port,
              kind: (c.kind as "host" | "srflx" | "upnp") || "srflx",
            })),
            2500,
          );
          if (!hit) {
            console.warn("[lan] dial-out failed - leader will retry / relay");
            clearBusy();
            return;
          }
          hitSocket = hit.socket;
          ggml = tcpConnect({
            host: "127.0.0.1",
            port: peerPort!,
          });
          await new Promise<void>((resolve, reject) => {
            ggml!.once("connect", () => resolve());
            ggml!.once("error", reject);
          });
          try {
            ggml.setNoDelay(true);
            hitSocket.setNoDelay(true);
          } catch {
            // ignore
          }
          hitSocket.on("close", clearBusy);
          ggml.on("close", clearBusy);
          pipeSockets(hitSocket, ggml, { tcpNoDelay: true });
          console.log(
            `[lan] helper bridged leader↔ggml :${peerPort} via ${hit.candidate.kind} ${hit.candidate.host}:${hit.candidate.port}`,
          );
        } catch (err) {
          abortDial();
          console.error(
            "[p2p] dial-out bridge failed:",
            err instanceof Error ? err.message : err,
          );
        }
      })();
      return;
    }
    if (msg.type === "webrtc_signal") {
      // ICE candidates come from the control plane on behalf of any machine: private RPC
      // addresses only (security audit S-4).
      const safePayload = sanitizeWebRtcSignal(msg.payload);
      if (!safePayload) return;
      msg.payload = safePayload;
      if (msg.payload?.kind === "rpc_reset_done") {
        noteRpcResetAck(msg.connId, msg.payload.ok !== false);
        console.log(
          `[lan] helper rpc_reset ${msg.payload.mode} ack ok=${msg.payload.ok !== false}` +
            (msg.fromMachineId ? ` from ${msg.fromMachineId.slice(0, 16)}…` : ""),
        );
        return;
      }
      void (async () => {
        const {
          ingestWebRtcSignal,
          acceptHelperWebRtcBridge,
          acceptHelperWebRtcPipe,
          bindTcpToWebRtcPipe,
        } = await loadShardingWebRtc();
        if (
          msg.payload.kind === "offer" &&
          SHARD_ROLE === "helper" &&
          peerPort
        ) {
          const fromId = msg.fromMachineId || "leader";
          const sendSignal = (
            payload: WebRtcSignalPayload,
          ) => {
            send({
              type: "webrtc_signal",
              toMachineId: fromId,
              connId: msg.connId,
              payload,
            });
          };

          // Hybrid upgrade: keep ggml (weights already loaded), drop relay hop.
          if (hasHelperRelaySplice()) {
            armHybridUpgrade();
            // Detach BEFORE answering when still on relay so leader's relay
            // teardown cannot destroy ggml mid-ICE.
            const ggmlEarly = detachHelperRelayKeepGgml();
            const pipe = await acceptHelperWebRtcPipe({
              connId: msg.connId,
              offerSdp: msg.payload.sdp,
              sendSignal,
            });
            if (!pipe) {
              console.warn("[hybrid] helper WebRTC upgrade failed");
              parkHelperGgmlForHybrid(ggmlEarly);
              return;
            }
            const ggml =
              ggmlEarly && !ggmlEarly.destroyed
                ? ggmlEarly
                : detachHelperRelayKeepGgml();
            if (!ggml || ggml.destroyed) {
              console.warn("[hybrid] no ggml socket to splice");
              pipe.close();
              return;
            }
            bindTcpToWebRtcPipe(ggml, pipe);
            try {
              ggml.resume();
            } catch {
              // ignore
            }
            console.log(
              "[hybrid] helper path=webrtc (ggml kept - weights not reloaded)",
            );
            return;
          }

          const ok = await acceptHelperWebRtcBridge({
            connId: msg.connId,
            offerSdp: msg.payload.sdp,
            localRpcPort: peerPort,
            sendSignal,
          });
          if (!ok) console.warn("[webrtc] helper bridge failed");
          return;
        }
        ingestWebRtcSignal(msg.connId, msg.payload);
      })();
      return;
    }
    if (msg.type === "shard_attach") {
      if (typeof msg.generation === "number") {
        shardGeneration = msg.generation;
      }
      const requestedPeers: AttachPeer[] =
        msg.peers && msg.peers.length > 0
          ? msg.peers.map((p) => ({
              machineId: p.machineId,
              peerHost: p.peerHost,
              peerPort: p.peerPort,
              relay: p.relay || p.peerHost === "relay",
              candidates: p.candidates,
            }))
          : [
              {
                machineId: msg.helperMachineId,
                peerHost: msg.peerHost,
                peerPort: msg.peerPort,
                relay: msg.peerHost === "relay",
              },
            ];
      // Peers come from the control plane: private RPC addresses only, or the API relay (S-4).
      const peerObjs = sanitizeShardAttachPeers(requestedPeers);
      if (!peerObjs) {
        console.error("shard_attach refused: a peer is not on a private network");
        return;
      }

      void (async () => {
        try {
          if (SHARD_ROLE !== "leader" || applyingRole) {
            pendingRoleAttach = {
              peerObjs,
              tensorSplit: msg.tensorSplit,
            };
            console.log(
              `shard_attach queued (role=${SHARD_ROLE}, applying=${applyingRole}) gen=${shardGeneration}`,
            );
            return;
          }
          await bindLeaderToPeers(peerObjs, msg.tensorSplit);
        } catch (err) {
          console.error(err instanceof Error ? err.message : err);
        }
      })();
      return;
    }
    if (msg.type === "job_cancel") {
      cancelJob(msg.jobId);
      return;
    }
    if (msg.type === "vla_actions") {
      const requestId = String(msg.requestId || "");
      const reply = (body: Record<string, unknown>) => {
        try {
          ws.send(
            JSON.stringify({ type: "vla_actions_result", requestId, ...body }),
          );
        } catch {
          /* socket closed */
        }
      };
      if (!isPi05Model(modelId)) {
        reply({
          ok: false,
          error: `Node is serving ${modelId}, not pi05.`,
        });
        return;
      }
      const path = (
        process.env.PI05_ACTIONS_PATH || "/v1/actions/generations"
      ).trim();
      void (async () => {
        try {
          const res = await fetch(`${llamaUrl}${path}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: AbortSignal.timeout(60_000),
            body: JSON.stringify(
              pi05ActionsRequest({
                images: msg.images,
                state: msg.state,
                instruction:
                  typeof msg.instruction === "string" ? msg.instruction : "",
              }),
            ),
          });
          const data = await res.json().catch(() => null);
          if (!res.ok) {
            reply({
              ok: false,
              error:
                (data && typeof data === "object" && "error" in data
                  ? String((data as { error?: unknown }).error)
                  : "") || `actions HTTP ${res.status}`,
            });
            return;
          }
          reply({ ok: true, actions: pi05ActionsFromResponse(data) });
        } catch (err) {
          reply({
            ok: false,
            error: err instanceof Error ? err.message : "actions failed",
          });
        }
      })();
      return;
    }
    if (msg.type === "realtime_bridge_open") {
      void openOmniRealtimeBridge(msg.sessionId, msg.modelId);
      return;
    }
    if (msg.type === "realtime_bridge_up") {
      forwardOmniRealtimeUp(msg.sessionId, msg.data);
      return;
    }
    if (msg.type === "realtime_bridge_close") {
      closeOmniRealtimeBridge(msg.sessionId);
      return;
    }
    // Message types the core does not know belong to a build extension.
    if (handleExtensionServerMessage(msg)) return;
    if (msg.type === "job") {
      console.log("job assigned:", msg.job.id);
      void handleJob(msg.job);
    }
  });

  ws.addEventListener("close", (ev) => {
    clearTimeout(connectWatch);
    const code = typeof ev?.code === "number" ? ev.code : -1;
    const reason =
      typeof ev?.reason === "string" && ev.reason ? ev.reason : "";
    const why =
      code === 4000
        ? "replaced_by_newer_socket"
        : code === 4001
          ? "api_heartbeat_stale"
          : code === 1000
            ? "normal"
            : code === 1001
              ? "going_away"
              : code === 1006
                ? "abnormal_loss"
                : `code_${code}`;
    // Replaced by a newer connect() / API re-hello close of the previous
    // socket - keep llama jobs running; the live socket owns them.
    if (socket !== ws) {
      console.log(
        `[${SHARD_ROLE}] status: stale websocket closed (superseded) - jobs kept` +
          ` (${why}${reason ? ` ${reason}` : ""})`,
      );
      return;
    }
    // Mac CLI path: a policy refusal (1008) before the API ever accepted this machine ends the run.
    if (!acceptedByApi && code === 1008 && connectedFailFastEnabled()) {
      exitConnectedStartFailure(EXIT_CREDENTIAL_REJECTED, credentialRejectedMessage(reason || "policy refusal"));
      return;
    }
    console.log(
      `[${SHARD_ROLE}] status: disconnected - ${why}` +
        `${reason ? ` (${reason})` : ""} - reconnecting in 2s`,
    );
    uxSetLink(
      "reconnecting",
      `disconnected (${why}) · retry in 2s`,
    );
    if (heartbeatTimer) clearInterval(heartbeatTimer);
    if (shipProgressTimer) clearInterval(shipProgressTimer);
    if (reconnectTimer) clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connect, 2000);
    // Grace: brief Mumbai flaps often reconnect within seconds. Aborting
    // immediately was killing 4–8 min RPC prefills (llama_task_id still null).
    clearWsCloseAbortTimer();
    const inflight = jobAbortControllers.size;
    if (inflight > 0) {
      console.warn(
        `[cancel] ws closed with ${inflight} in-flight job(s) - abort in ${WS_CLOSE_JOB_ABORT_GRACE_MS}ms unless reconnected`,
      );
      wsCloseAbortTimer = setTimeout(() => {
        wsCloseAbortTimer = null;
        if (socket && socket.readyState === WebSocket.OPEN) return;
        abortAllInflightJobs("api websocket closed");
      }, WS_CLOSE_JOB_ABORT_GRACE_MS);
    }
  });

  ws.addEventListener("error", (err) => {
    if (socket !== ws) return;
    console.error("socket error", err);
  });
}

/**
 * Local mode: how long a job the local broker admitted waits for an engine slot (its own session's
 * previous request still unwinding, a cancelled job still releasing). The client leaving ends the
 * wait at once. Past it the job fails with the capacity error, which the local server answers as
 * an overloaded/rate-limit status with retry-after (local-wire.ts), never 500.
 */
const LOCAL_SLOT_WAIT_MS = 300_000;

/** The local API server, when this process runs in local mode. */
let localServer: { stop: () => Promise<void> } | null = null;

/**
 * Local mode: load the engine on this machine and serve the local API. No credential, no API
 * probe, no WebSocket, no heartbeat, no sidecar, no connected-mode terminal panel.
 */
async function mainLocal(): Promise<void> {
  installQuietConsole();
  const debugDir = ensureManthanDebugDir();
  if (debugDir) console.log(`[manthan] debug folder ${debugDir}`);
  // Test seam: a stand-in engine on loopback (local mode under NODE_ENV=test only).
  const standInEngine = testEngineUrl();
  // Local mode never purges (no sudo, no password prompt; purge-mac.ts `purgeAllowed`). The test
  // seam that forces the re-exec keeps the real order (an await before the re-exec), so signal
  // handlers register in the same order as a real start.
  if (!standInEngine || testForceCaffeinate()) {
    await Promise.resolve();
    await keepMacAwake();
  }
  SHARD_ROLE = "full";
  if (isVideoModel(MODEL)) {
    throw new Error("Video generation is not available in local mode.");
  }
  const { resolveLocalServerOptions, startLocalServer } = await import("./local-server");
  // A bind the server would refuse stops here, before any model loads.
  const serverOptions = resolveLocalServerOptions();

  if (standInEngine) {
    const ctx = Number(process.env.LLAMA_CTX);
    // Test seam: a stand-in engine executable, started and owned like the real engine.
    const standInBin = testEngineBin();
    const owned = standInBin ? await startOwnedEngineAt(standInBin, standInEngine) : null;
    runtime = {
      modelId: MODEL,
      modelFamily: MODEL.replace(/-sharded$/i, ""),
      llamaUrl: standInEngine,
      modelPath: "",
      port: Number(new URL(standInEngine).port) || 0,
      shardRole: "full",
      parallelSlots: Math.max(1, Math.floor(Number(process.env.LLAMA_PARALLEL) || 1)),
      runtimeKind: "llamacpp",
      contextN: ctx >= 1024 ? Math.floor(ctx) : undefined,
      stop: owned ? owned.stop : () => {},
      alive: owned ? owned.alive : () => true,
    };
  } else {
    installThisMacGpuBudgetProvider(setMetalGpuBudgetProvider);
    if (process.platform === "darwin") {
      setMacBuildScanSource({ catalog: MAC_CATALOG, modelsDir: modelsCacheDir() });
    }
    await assertConfiguredModelSupported(MODEL);
    runtime = await ensureInferenceRuntime(MODEL);
  }
  applyRuntimeKind(runtime.runtimeKind || runtimeKind);
  setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
  modelId = runtime.modelId;
  modelFamily = runtime.modelFamily;
  llamaUrl = runtime.llamaUrl;
  await ensureClientBaseCachedBeforeReady();
  shardReady = true;

  localServer = startLocalServer({
    ...serverOptions,
    handleJob,
    cancelJob,
    parallelSlots: effectiveParallelSlots,
    modelId: () => modelId,
    // `serve` names the catalog id the user selected when the engine runs under a preset id.
    publicModelId: () => (process.env.MANTHAN_LOCAL_MODEL_ID || "").trim() || modelId,
    isReady: () => shardReady && runtime !== null,
    contextTokens: codingCtxTokens,
  });
}

async function main() {
  if (isLocalMode()) {
    await mainLocal();
    return;
  }
  const credential = resolveMachineCredential();
  if (!credential.ok) {
    console.error(`[agent] cannot start: ${credential.message}`);
    process.exit(1);
  }
  installQuietConsole();
  const debugDir = ensureManthanDebugDir();
  if (debugDir) console.log(`[manthan] debug folder ${debugDir}`);
  // Purge before caffeinate re-exec so sudo password is entered once in this
  // TTY; the child inherits INFER_POOL_PURGED=1 and skips a second prompt.
  await purgeMacMemory();
  await keepMacAwake();

  // After caffeinate: only the live worker owns the branded TTY panel.
  if (
    process.env.MANTHAN_STANDALONE === "1" &&
    /^(1|true|yes|on)$/i.test((process.env.MANTHAN_QUIET || "").trim())
  ) {
    let host = process.env.API_HOST?.trim() || "";
    try {
      host = host || new URL(API_URL.replace(/^ws/i, "http")).hostname;
    } catch {
      // keep host
    }
    startEnterpriseUx({ model: MODEL, apiHost: host || DEFAULT_API_HOST });
  }

  // Mac CLI path: reach the API before anything loads. Unreachable ends the run here; it never
  // becomes a local run, and no model is loaded first. Linux GPU agents keep the probe where it was.
  if (connectedFailFastEnabled()) {
    try {
      await ensureApiPathReady();
    } catch (err) {
      exitConnectedStartFailure(
        EXIT_API_UNREACHABLE,
        apiUnreachableMessage(err instanceof Error ? err.message : String(err)),
      );
      return;
    }
  }

  if (MOCK_INFERENCE) {
    modelId = "mock";
    modelFamily = "mock";
    shardReady = true;
    console.log("MOCK_INFERENCE=1 - skipping llama install/model");
    connect();
    return;
  }

  if (isVideoModel(MODEL)) {
    if (!videoEnabled()) {
      throw new Error("video generation is disabled (set MANTHAN_VIDEO=1)");
    }
    // The video worker is MLX only, and MLX is hidden (product decision
    // 2026-11-26) unless the undocumented MANTHAN_EXPERIMENTAL_MLX=1 is set.
    if (!macMlxEnabled()) {
      throw new Error("video generation is not available in this build");
    }
    runtime = await ensureVideoWorkerRuntime(MODEL);
    applyRuntimeKind("mlx");
    setMaxSlots(1);
    modelId = runtime.modelId;
    modelFamily = runtime.modelFamily;
    llamaUrl = runtime.llamaUrl;
    shardReady = true;
    console.log(`video worker ${modelId} · connecting as ${MACHINE_ID}`);
    await ensureApiPathReady();
    connect();
    return;
  }

  console.log(`bun run agent - worker = one laptop identity`);
  console.log(`MACHINE_ID=${MACHINE_ID}`);
  console.log(`SHARD_ROLE=${CONFIGURED_ROLE}`);
  console.log(`MODEL=${MODEL}`);
  try {
    if (selectInferenceRuntime(MODEL).kind !== "mlx") {
      console.log(formatLlamaCppBaseline());
    }
  } catch {
    console.log(formatLlamaCppBaseline());
  }
  console.log(`presets: ${Object.keys(MODEL_PRESETS).join(", ")}`);
  console.log(`LLAMA_PARALLEL=${process.env.LLAMA_PARALLEL || "auto"} (≤50% RAM; slots set when llama starts)`);
  const specs = getMachineSpecs();
  console.log(
    `capacity: ${specs.ramFreeGb}GB free / ${specs.ramTotalGb}GB total (for tensor-split)`,
  );
  // Mac only: cap the Metal plan by the measured GPU budget (pinned for this process).
  installThisMacGpuBudgetProvider(setMetalGpuBudgetProvider);
  if (process.platform === "darwin") {
    // Downloaded-build scan for the macHardware block (stat only, 60 s cache).
    setMacBuildScanSource({
      catalog: MAC_CATALOG,
      modelsDir: modelsCacheDir(),
    });
  }
  try {
    process.stdout.write("");
  } catch {
    /* ignore */
  }

  // Capability gate before load/download - never silent model fallback.
  await assertConfiguredModelSupported(MODEL);
  for (const p of listModelPresetAvailability()) {
    if (!p.available) {
      console.log(
        `preset ${p.id}: unavailable - ${p.reason || "unsupported architecture"}`,
      );
    }
  }

  if (CONFIGURED_ROLE === "auto") {
    const sel = selectInferenceRuntime(MODEL);
    logRuntimeSelection(sel);
    applyRuntimeKind(sel.kind);
    // Solitary NVIDIA / vLLM: run as full immediately (no RPC helper wait).
    if (shouldPreferFullRole(sel)) {
      console.log(
        `[auto] runtime=${sel.kind} → prefer full (skip helper/leader election wait)`,
      );
      SHARD_ROLE = "full";
      console.log(
        `steps: start ${sel.kind} → connect API`,
      );
      runtime = await ensureInferenceRuntime(MODEL);
      applyRuntimeKind(runtime.runtimeKind || sel.kind);
      setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
      modelId = runtime.modelId;
      modelFamily = runtime.modelFamily;
      llamaUrl = runtime.llamaUrl;
      syncSglangGpuWatchdog();
      await ensureClientBaseCachedBeforeReady();
      shardReady = true;
      console.log(
        `${sel.kind} port ${runtime.port} · connecting as ${MACHINE_ID}`,
      );
      ensureLeaderSidecar();
      await ensureApiPathReady();
      connect();
      return;
    }

    const presetKey = MODEL.replace(/-sharded$/i, "");
    const preset = MODEL_PRESETS[presetKey as keyof typeof MODEL_PRESETS];
    modelFamily = preset?.id || presetKey;
    modelId = shardedModelId(modelFamily);
    shardReady = false;

    if (!shardReady) {
      console.log(
        `[auto] status: IDLE - connect to API, then elect leader vs helper`,
      );
    }
    await ensureApiPathReady();
    connect();
    return;
  }

  if (SHARD_ROLE === "helper") {
    runtime = await ensureHelperRuntime(MODEL);
    modelId = runtime.modelId;
    modelFamily = runtime.modelFamily;
    peerHost = runtime.peerHost;
    peerPort = runtime.peerPort;
    p2pCandidates = runtime.p2pCandidates || [];
    shardReady = true;
    console.log(
      `helper rpc://${peerHost}:${peerPort} · family=${modelFamily} · id=${MACHINE_ID}`,
    );
    console.log(`[helper] status: READY · waiting for leader to attach`);
    await ensureApiPathReady();
    connect();
    return;
  }

  if (SHARD_ROLE === "leader") {
    await ensureApiPathReady();
    const resolved = await resolveModelPath(MODEL);
    modelFamily = resolved.modelId;
    modelId = shardedModelId(modelFamily);
    shardReady = false;
    ensureLeaderSidecar();

    const envPeers = process.env.RPC_PEERS?.trim();
    if (envPeers) {
      runtime = await ensureLeaderRuntime(MODEL, envPeers);
      setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
      modelId = runtime.modelId;
      modelFamily = runtime.modelFamily;
      llamaUrl = runtime.llamaUrl;
      syncSglangGpuWatchdog();
      await ensureClientBaseCachedBeforeReady();
      shardReady = true;
      console.log(`[leader] status: READY via RPC_PEERS=${envPeers}`);
    } else {
      console.log(
        "[leader] status: IDLE - waiting for helper (API shard_attach)",
      );
    }
    connect();
    return;
  }

  console.log(
    (process.env.MANTHAN_RUNTIME || "").trim().toLowerCase() === "mlx"
      ? `steps: install MLX (if needed) → download weights → free port → start server → connect API`
      : `steps: install llama.cpp (if needed) → download model → free port → start server → connect API`,
  );

  runtime = await ensureInferenceRuntime(MODEL);
  applyRuntimeKind(runtime.runtimeKind || runtimeKind);
  setMaxSlots(runtime.parallelSlots, runtime.kvBytesPerSlot, slotPlanOf(runtime));
  modelId = runtime.modelId;
  modelFamily = runtime.modelFamily;
  llamaUrl = runtime.llamaUrl;
  syncSglangGpuWatchdog();
  await ensureClientBaseCachedBeforeReady();
  shardReady = true;
  console.log(`llama port ${runtime.port} · connecting as ${MACHINE_ID}`);
  ensureLeaderSidecar();
  await ensureApiPathReady();
  connect();
}

main().catch(async (err) => {
  const { formatManthanError, mapUnknownToManthanError } = await import(
    "../../../shared/manthan-cli-errors"
  );
  const quiet = /^(1|true|yes|on)$/i.test(
    (process.env.MANTHAN_QUIET || "").trim(),
  );
  const verbose = /^(1|true|yes|on)$/i.test(
    (process.env.MANTHAN_VERBOSE || "").trim(),
  );
  const mapped = mapUnknownToManthanError(err, { verbose: true });
  failEnterpriseUx(mapped.title);
  if (quiet && !verbose) {
    console.error(formatManthanError(mapped, false));
  } else {
    console.error(formatManthanError(mapped, true));
    console.error(err instanceof Error ? err.stack || err.message : err);
  }
  process.exit(1);
});

// Ctrl+C / SIGTERM: cancel jobs; by default also stop llama/rpc.
// MANTHAN_KEEP_LLAMA=1 - leave llama/ggml up so agent restarts skip weight ship.
let agentShuttingDown = false;
function shutdownAgentFromSignal(reason: string, code: number) {
  // The outer caffeinate wrapper forwards the signal to the inner agent and waits for it.
  if (isCaffeinateWrapper()) return;
  if (agentShuttingDown) return;
  agentShuttingDown = true;
  teardownEnterpriseUx();
  // Public build, local mode: one plain line; the internal shutdown detail is debug only.
  if (plainEngineWording() && (localServer || ownedEngineCount() > 0)) console.log(engineStopLine());
  // Local mode: stop accepting requests and remove the server state file (no-op when connected).
  // Open streams get a terminal error frame naming the shutdown, before the jobs are aborted below
  // (which would end them as "Generation stopped."); `serverStopped` settles once they flushed.
  let serverStopped: Promise<void> | null = null;
  try {
    serverStopped = localServer ? localServer.stop().catch(() => {}) : null;
  } catch {
    // ignore
  }
  localServer = null;
  abortAllInflightJobs(reason);
  runShutdownHooks();
  // Local mode: the engine this process started is stopped by its recorded pid and process group,
  // SIGTERM then SIGKILL within a bound (engine-process.ts), before anything else can fail. No
  // process listing is needed. Connected mode records no engine and no server and goes straight on.
  if (ownedEngineCount() > 0) {
    void Promise.all([stopOwnedEngines(), serverStopped]).finally(() => finishAgentShutdown(reason, code));
    return;
  }
  if (serverStopped) {
    void serverStopped.finally(() => finishAgentShutdown(reason, code));
    return;
  }
  finishAgentShutdown(reason, code);
}

function finishAgentShutdown(reason: string, code: number) {
  // Local test seam: the engine is a stand-in that this process did not start (or, with the
  // engine-binary seam, already stopped above). Never true outside local mode under NODE_ENV=test.
  if (testEngineUrl()) {
    process.exit(code);
    return;
  }
  if (keepLlamaEnabled()) {
    console.log(
      `[agent] ${reason} - MANTHAN_KEEP_LLAMA=1 · agent exiting, llama/ggml kept ` +
        `(stop the engine process to end inference)`,
    );
    try {
      // stop() is a no-op for kept children (detaches only).
      runtime?.stop();
    } catch {
      // ignore
    }
    runtime = null;
    process.exit(code);
    return;
  }
  const stopDetail = `[agent] ${reason} - stopping runtime + sweeping llama/rpc…`;
  if (plainEngineWording()) engineDebug(stopDetail);
  else console.log(stopDetail);
  try {
    stopSidecarChild(reason);
  } catch {
    // ignore
  }
  try {
    stopRuntime(reason);
  } catch {
    // ignore
  }
  // Extra safety: kill any caffeinate-orphaned pinned binaries.
  sweepInferPoolInference({ signal: "SIGTERM" });
  sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
  process.exit(code);
}
process.on("SIGINT", () => shutdownAgentFromSignal("SIGINT", 130));
process.on("SIGTERM", () => shutdownAgentFromSignal("SIGTERM", 143));
