/**
 * Agent extension registry.
 *
 * The agent core (job loop, engine control, cache) knows nothing about what a build adds on top
 * of it. Anything optional is registered here by `platform-extensions.ts`, which is the one file
 * a build may replace. The open runtime ships a `platform-extensions.ts` that registers nothing:
 * every hook below is then a no-op and every optional feature reports "not part of this build".
 *
 * Two kinds of registration:
 *  - Lifecycle extensions (`registerAgentExtension`): named hooks the agent calls at fixed points
 *    (start, hello, before a job, unknown server message, stage jobs, shutdown), in registration order.
 *  - Features (`registerFeature`): one implementation per optional capability (sharding, engine
 *    cache, reporting, extra runtimes). Interfaces are declared here so the core never imports an
 *    implementation; the implementations must stay assignable to them.
 *
 * This file imports types only. It must not import `platform-extensions.ts` or any implementation.
 */
import type { Socket as TcpSocket } from "node:net";
import type { ActivityDetail } from "../../../shared/activity-detail";
import type { ManagedRuntime } from "./runtime";
import type { ShardRole } from "./shard-role";

/* ------------------------------------------------------------------ lifecycle */

export type AgentStartContext = {
  /** Abort every job in flight (the reason is logged and sent with the failure). */
  abortAllInflightJobs: (reason: string) => void;
};

/** A job refused before any engine work: one log line and the error the caller sees. */
export type JobRefusal = { log: Record<string, unknown>; error: string };

/** What a stage job needs from the agent to call the loaded engine. */
export type StageJobEngine = { url: string; loadedModelId: string; ready: boolean; signal: AbortSignal };

export type StageJobResult =
  | {
      ok: true;
      /** Fields of the `job_result` message after `type`, `jobId`, `content` and `finish_reason`. */
      content: string;
      result: Record<string, unknown>;
      /** Token usage for the worker panel, when the stage reports it. */
      usage?: { tokensIn?: number; tokensOut?: number };
    }
  | { ok: false; error?: string };

/** A job that runs outside the chat path: one bounded engine call, one result. */
export type StageJobRun = {
  timeoutMs: number;
  /** `job_failed.error` when the run throws or returns no error of its own. */
  failureCode: string;
  run: (engine: StageJobEngine) => Promise<StageJobResult>;
};

export type AgentExtension = {
  name: string;
  /** Once, at agent module start, where the core has its job table ready. */
  onAgentStart?: (ctx: AgentStartContext) => void;
  /** Extra fields for the hello message. */
  onHelloFields?: () => Record<string, unknown>;
  /** Return a refusal to reject a job before any engine work; null lets it run. */
  onJobGate?: (jobId: string) => JobRefusal | null;
  /** Handlers for server message types the core does not know, by `type`. */
  serverMessages?: Record<string, (msg: Record<string, unknown>) => void>;
  /** Claim a job as a stage job (returns how to run it), or null for a normal chat job. */
  claimStageJob?: (job: Record<string, unknown>) => StageJobRun | null;
  /** Agent is stopping. */
  onShutdown?: () => void;
};

/* ------------------------------------------------------------------ reporting */

export type BootReportExtra = { level?: "info" | "warn" | "error"; detail?: ActivityDetail };
/** Best-effort boot and activity line for an operator's live log. */
export type BootReporter = (phase: string, message: string, extra?: BootReportExtra) => Promise<void>;

export type ActivityReporter = {
  reportVllmServerFacts: (url: string) => Promise<void>;
  reportSglangServerFacts: (url: string) => Promise<void>;
  /** Starts periodic model download progress lines; returns the stop function. */
  startModelDownloadReporter: (repo: string, opts?: { env?: NodeJS.ProcessEnv; revision?: string | null }) => () => void;
};

/* ------------------------------------------------------------------ GPU engine cache */

/**
 * Facts an engine cache keys its artifacts on (hardware, library versions, model, compile flags).
 * Opaque to the core: the cache produces them and is handed them back.
 */
export type EngineCacheFacts = Readonly<Record<string, string | number | undefined>>;

/** Name of one engine compile cache, for example "vllm" or "triton". */
export type EngineCacheKind = string;

export type EngineCacheContext = {
  engine: "vllm" | "sglang";
  modelId: string;
  modelRevision?: string;
  argv: readonly string[];
  pythonBin: string;
  env?: Record<string, string | undefined>;
  root?: string;
  facts?: EngineCacheFacts;
  notApplicable?: Partial<Record<EngineCacheKind, "compilation_disabled">>;
  flashinferPrecompiled?: boolean;
};

export type PreparedEngineCache = {
  /** Variables to put on the engine process (operator values already win). */
  env: Record<string, string>;
  roots: { working: string };
  /** Measured before the engine started. */
  evidence: { files: number; bytes: number };
  /** After readiness. Never throws. */
  afterReady: () => void;
};

export type EngineCacheRestore = { facts?: EngineCacheFacts };

/** Persistent compile caches and shared kernel artifacts for GPU engines. */
export type EngineCache = {
  gpuCacheDisabled: (env?: Record<string, string | undefined>) => boolean;
  probeCacheFacts: (ctx: EngineCacheContext) => EngineCacheFacts | null;
  prepareGpuCache: (
    engine: "vllm" | "sglang",
    env?: Record<string, string | undefined>,
    deps?: { facts?: EngineCacheFacts | null },
  ) => PreparedEngineCache | null;
  applyGpuCacheEnv: (childEnv: NodeJS.ProcessEnv, prepared: PreparedEngineCache | null) => void;
  restoreArtifacts: (ctx: EngineCacheContext) => Promise<EngineCacheRestore>;
  collectAndReport: (ctx: EngineCacheContext) => Promise<void>;
  markEngineReady: (env?: Record<string, string | undefined>) => void;
};

/* ------------------------------------------------------------------ sharding */

export type RpcTransportKind = "direct_ggml" | "lan_dialout" | "webrtc" | "relay" | "unknown";
export type RpcCandidate = { host: string; port: number; kind?: string };
export type P2PCandidate = { host: string; port: number; kind: "host" | "srflx" | "upnp" };

export type WebRtcSignalPayload =
  | { kind: "offer"; sdp: string }
  | { kind: "answer"; sdp: string }
  | { kind: "ice"; candidate: string; sdpMid?: string | null; sdpMLineIndex?: number | null }
  | { kind: "rpc_reset_done"; mode: "soft" | "hard"; ok: boolean };

export type WebRtcPipe = {
  send: (data: Buffer) => void;
  onPayload: (cb: (data: Buffer) => void) => void;
  close: () => void;
};

type SendWebRtcSignal = (args: { connId: string; payload: WebRtcSignalPayload }) => void;

export type ShardingRelay = {
  abortHelperRpcBridges: () => boolean;
  bridgeHelperRpcConnect: (opts: {
    apiRpcUrl: string;
    token: string;
    connId: string;
    leaderId: string;
    helperId: string;
    localRpcPort: number;
  }) => Promise<void>;
  detachHelperRelayKeepGgml: () => TcpSocket | null;
  ensureLeaderP2POrRelayProxy: (opts: {
    apiRpcUrl: string;
    token: string;
    leaderId: string;
    helperId: string;
    helperCandidates: RpcCandidate[];
    helperRpcPort: number;
    forceDialOut?: boolean;
    requestHelperDial: (args: { connId: string; candidates: RpcCandidate[] }) => void;
    sendWebRtcSignal: SendWebRtcSignal;
  }) => Promise<{ host: string; port: number; path: "webrtc" | "p2p" | "relay" }>;
  ensureLeaderRelayProxy: (opts: {
    apiRpcUrl: string;
    token: string;
    leaderId: string;
    helperId: string;
  }) => Promise<{ host: string; port: number }>;
  armHybridUpgrade: () => void;
  getHelperReconnectCount: () => number;
  getHelperRpcPath: (helperId: string) => "webrtc" | "p2p" | "relay" | undefined;
  getHelperRpcTransport: (helperId: string) => RpcTransportKind;
  listHelperRpcTransports: (helperIds: string[]) => Array<{ helperId: string; transport: RpcTransportKind; label: string }>;
  helperIsDirectGgml: (helperId: string) => boolean;
  helperUsesMeteredProxy: (helperId: string) => boolean;
  hasHelperRelaySplice: () => boolean;
  hybridRpcMode: () => boolean;
  parkHelperGgmlForHybrid: (sock: TcpSocket | null) => void;
  resolveRpcWsUrlPreferLocal: (apiConnectUrl: string) => Promise<string>;
  rpcMode: () => "relay" | "direct" | "p2p";
  rpcTransportLabel: (kind: RpcTransportKind) => string;
  stopAllLeaderRelayProxies: () => void;
  stopLeaderRelayProxy: (helperId: string) => void;
  upgradeLeaderRelayToWebRtc: (opts: { helperId: string; sendWebRtcSignal: SendWebRtcSignal }) => Promise<boolean>;
  clearRemoteHelperShipBytes: () => void;
  noteRemoteHelperShipBytes: (helperId: string, upBytes: number) => void;
  getRelayProgress: () => { upBytes: number; downBytes: number; expectedBytes: number; pct: number | null };
  getRemoteHelperShipProgress: (helperIds: string[]) => { upBytes: number; expectedBytes: number; pct: number | null };
  markRelayShipComplete: () => void;
  registerHelperLanShimDrop: (fn: (() => void) | null) => void;
  resetRelayProgress: (expectedUpBytes?: number) => void;
};

export type ShardingP2p = {
  dialP2PCandidates: (
    candidates: P2PCandidate[],
    timeoutPerMs?: number,
  ) => Promise<{ socket: TcpSocket; candidate: P2PCandidate } | null>;
  pipeSockets: (
    a: TcpSocket,
    b: TcpSocket,
    meter?: {
      onAtoB?: (n: number) => void;
      onBtoA?: (n: number) => void;
      closeBOnAClose?: boolean;
      tcpNoDelay?: boolean;
    },
  ) => void;
  getLanShimUpBytes: () => number;
  localLanHosts: () => string[];
  startHelperLanShim: (opts: {
    ggmlPort: number;
  }) => Promise<{ port: number; host: string; stop: () => void; dropClients: () => void }>;
  gatherP2PCandidates: (listenPort: number, bindHost?: string) => Promise<P2PCandidate[]>;
};

export type ShardingPolicy = {
  sanitizeShardAttachPeers: <
    P extends { machineId: string; peerHost: string; peerPort: number; relay?: boolean; candidates?: RpcCandidate[] },
  >(
    peers: readonly P[],
    env?: NodeJS.ProcessEnv,
  ) => P[] | null;
  sanitizeWebRtcSignal: <T extends { kind: string; sdp?: string; candidate?: string }>(
    payload: T,
    env?: NodeJS.ProcessEnv,
  ) => T | null;
  isLoopbackHost: (host: string) => boolean;
  isPrivateRpcIpv4: (host: string) => boolean;
};

export type ShardingPeer = {
  allowLocalPeer: () => boolean;
  ensureTailscaleAlive: () => Promise<string | undefined>;
  resolveShardRole: () => ShardRole;
  resolvePeerHost: () => Promise<string>;
};

export type ShardingWebRtc = {
  ingestWebRtcSignal: (connId: string, signal: WebRtcSignalPayload) => boolean;
  acceptHelperWebRtcBridge: (opts: {
    connId: string;
    offerSdp: string;
    localRpcPort: number;
    sendSignal: (s: WebRtcSignalPayload) => void;
  }) => Promise<boolean>;
  acceptHelperWebRtcPipe: (opts: {
    connId: string;
    offerSdp: string;
    sendSignal: (s: WebRtcSignalPayload) => void;
  }) => Promise<WebRtcPipe | null>;
  bindTcpToWebRtcPipe: (tcp: TcpSocket, pipe: WebRtcPipe) => void;
};

/** Splitting one model across machines. */
export type Sharding = {
  relay: ShardingRelay;
  p2p: ShardingP2p;
  policy: ShardingPolicy;
  peer: ShardingPeer;
  /** Loaded on first use (pulls the WebRTC stack). */
  webrtc: () => Promise<ShardingWebRtc>;
};

/* ------------------------------------------------------------------ extra runtimes and serve kinds */

export type MlxRuntime = {
  /** Throws when the model has no MLX pack. */
  mlxPackForModel: (modelId: string) => unknown;
  ensureMlxFullRuntime: (modelId: string) => Promise<ManagedRuntime>;
};

export type VideoWorker = {
  ensureVideoWorkerRuntime: (modelId: string) => Promise<ManagedRuntime>;
  handleVideoServerMessage: (
    msg: { type: string; job?: Record<string, unknown>; jobId?: string; uploadNonce?: string },
    send: (payload: Record<string, unknown>) => void,
    modelId: string,
  ) => Promise<boolean>;
  videoJobInFlight: () => { jobId: string } | null;
};

/** Request and response shaping for an action-generation engine route. */
export type ActionsCodec = {
  pi05ActionsRequest: (opts: { images: unknown; state: unknown; instruction: string }) => Record<string, unknown>;
  pi05ActionsFromResponse: (data: unknown) => unknown;
};

/* ------------------------------------------------------------------ CLI */

/** Which models a picker does not offer (the default hides only what the model catalog itself hides). */
export type ModelCuration = {
  isCustomerHiddenModel: (id: string) => boolean;
};

export type ConnectClaudeContext = {
  flags: { uninstall: boolean; status: boolean; doctor: boolean; writePolicy: boolean };
  /** The CLI's config file. */
  configPath: string;
  /** The compiled binary's own path, or null when run from source. */
  selfBinaryPath: string | null;
  /** The CLI entry script (used when run from source). */
  scriptPath: string;
  hasConfig: () => boolean;
  configure: () => Promise<void>;
};

/** CLI commands that only exist for a machine linked to a Manthan account (connected mode). */
export type ConnectedCli = {
  /** `connect claude`: register the delegation MCP server with Claude Code. */
  connectClaude: (ctx: ConnectClaudeContext) => Promise<void>;
  /** `workers-mcp`: serve the delegation MCP server on stdio. */
  startWorkerMcpStdio: () => void;
};

/* ------------------------------------------------------------------ registry */

export type FeatureMap = {
  bootReporter: BootReporter;
  activityReporter: ActivityReporter;
  engineCache: EngineCache;
  sharding: Sharding;
  actionsCodec: ActionsCodec;
  modelCuration: ModelCuration;
  /** Older API host names mapped to the current one (saved configs are moved on load). */
  apiHostAliases: Readonly<Record<string, string>>;
  /** Lazy: loaded only by the commands that need it. */
  connectedCli: () => Promise<ConnectedCli>;
  videoWorker: VideoWorker;
  /** Lazy: loads the runtime on first use. */
  mlxRuntime: () => Promise<MlxRuntime>;
};

export type FeatureName = keyof FeatureMap;

const agentExtensions: AgentExtension[] = [];
const features: Partial<FeatureMap> = {};

export function registerAgentExtension(ext: AgentExtension): void {
  if (agentExtensions.some((e) => e.name === ext.name)) {
    throw new Error(`agent extension "${ext.name}" is already registered`);
  }
  agentExtensions.push(ext);
}

export function registerFeature<K extends FeatureName>(name: K, impl: FeatureMap[K]): void {
  if (features[name] !== undefined) throw new Error(`feature "${name}" is already registered`);
  features[name] = impl;
}

export function feature<K extends FeatureName>(name: K): FeatureMap[K] | undefined {
  return features[name];
}

/** Names of the registered lifecycle extensions, in registration order. */
export function registeredAgentExtensions(): string[] {
  return agentExtensions.map((e) => e.name);
}

/** Names of the registered features, sorted. */
export function registeredFeatures(): FeatureName[] {
  return (Object.keys(features) as FeatureName[]).filter((k) => features[k] !== undefined).sort();
}

/** Tests only: empty the registry. */
export function resetExtensionsForTest(): void {
  agentExtensions.length = 0;
  for (const k of Object.keys(features) as FeatureName[]) delete features[k];
}

/* ------------------------------------------------------------------ hook runners */

export function runAgentStartHooks(ctx: AgentStartContext): void {
  for (const e of agentExtensions) e.onAgentStart?.(ctx);
}

/** Hello fields of every extension, merged in registration order. */
export function extensionHelloFields(): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const e of agentExtensions) Object.assign(out, e.onHelloFields?.());
  return out;
}

/** The first refusal, or null when every extension lets the job run. */
export function jobGateRefusal(jobId: string): JobRefusal | null {
  for (const e of agentExtensions) {
    const r = e.onJobGate?.(jobId);
    if (r) return r;
  }
  return null;
}

/** True when an extension handled this server message type. */
export function handleExtensionServerMessage(msg: { type: string }): boolean {
  for (const e of agentExtensions) {
    const h = e.serverMessages?.[msg.type];
    if (h) {
      h(msg as Record<string, unknown>);
      return true;
    }
  }
  return false;
}

/** The first extension that claims this job as a stage job, or null. */
export function claimStageJob(job: Record<string, unknown>): StageJobRun | null {
  for (const e of agentExtensions) {
    const run = e.claimStageJob?.(job);
    if (run) return run;
  }
  return null;
}

export function runShutdownHooks(): void {
  for (const e of agentExtensions) {
    try {
      e.onShutdown?.();
    } catch {
      /* shutdown is best-effort */
    }
  }
}
