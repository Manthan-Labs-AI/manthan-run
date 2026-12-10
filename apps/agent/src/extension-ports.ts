/**
 * The agent's view of optional features (see `./extensions`).
 *
 * Each export is a thin call into the registered implementation, with the behaviour of a build
 * that has none: reports are dropped, the GPU engine cache is off, the machine never joins a
 * sharded cluster, and an optional runtime says it is not part of this build.
 *
 * Every accessor loads the build's extensions first, so a module that is imported on its own
 * (a test, a script) sees the same registry the agent does.
 */
import type { ActivityDetail } from "../../../shared/activity-detail";
import { isCatalogHiddenModel } from "../../../shared/model-catalog-visibility";
import {
  feature,
  type ActionsCodec,
  type ConnectedCli,
  type ModelCuration,
  type BootReportExtra,
  type EngineCacheFacts,
  type EngineCacheContext,
  type EngineCacheRestore,
  type FeatureMap,
  type FeatureName,
  type MlxRuntime,
  type PreparedEngineCache,
  type Sharding,
  type ShardingP2p,
  type ShardingPeer,
  type ShardingPolicy,
  type ShardingRelay,
  type ShardingWebRtc,
  type VideoWorker,
} from "./extensions";
import { setProductTextLoader } from "../../../shared/product-text";
import { loadPlatformExtensions } from "./platform-extensions";
import { isLocalMode } from "./run-mode";

// User-visible text registered by the build (shared/product-text.ts) loads with the extensions.
setProductTextLoader(loadPlatformExtensions);

function loaded<K extends FeatureName>(name: K): FeatureMap[K] | undefined {
  loadPlatformExtensions();
  return feature(name);
}

function notInThisBuild(what: string): Error {
  return new Error(`${what} is not part of this build.`);
}

/* ------------------------------------------------------------------ reporting */

/** Structured facts a boot line may carry. */
export type FleetBootDetail = ActivityDetail;

/** Boot and activity line for an operator's live log (best-effort; dropped when no reporter is registered). */
export async function reportFleetBootEvent(phase: string, message: string, extra: BootReportExtra = {}): Promise<void> {
  // Local mode reports to nobody.
  if (isLocalMode()) return;
  const report = loaded("bootReporter");
  if (report) await report(phase, message, extra);
}

export async function reportVllmServerFacts(url: string): Promise<void> {
  if (isLocalMode()) return;
  await loaded("activityReporter")?.reportVllmServerFacts(url);
}

export async function reportSglangServerFacts(url: string): Promise<void> {
  if (isLocalMode()) return;
  await loaded("activityReporter")?.reportSglangServerFacts(url);
}

/** Starts model download progress lines; returns the stop function. */
export function startModelDownloadReporter(repo: string, opts: { env?: NodeJS.ProcessEnv; revision?: string | null } = {}): () => void {
  if (isLocalMode()) return () => {};
  return loaded("activityReporter")?.startModelDownloadReporter(repo, opts) ?? (() => {});
}

/* ------------------------------------------------------------------ GPU engine cache */

export type RestoreSummary = EngineCacheRestore;

/** True when there is no engine cache in this build, or the operator turned it off. */
export function gpuCacheDisabled(env: Record<string, string | undefined> = process.env): boolean {
  return loaded("engineCache")?.gpuCacheDisabled(env) ?? true;
}

export function probeCacheFacts(ctx: EngineCacheContext): EngineCacheFacts | null {
  return loaded("engineCache")?.probeCacheFacts(ctx) ?? null;
}

/** null: disabled, or no engine cache in this build; the engine then keeps its own defaults. */
export function prepareGpuCache(
  engine: "vllm" | "sglang",
  env: Record<string, string | undefined> = process.env,
  deps: { facts?: EngineCacheFacts | null } = {},
): PreparedEngineCache | null {
  return loaded("engineCache")?.prepareGpuCache(engine, env, deps) ?? null;
}

export function applyGpuCacheEnv(childEnv: NodeJS.ProcessEnv, prepared: PreparedEngineCache | null): void {
  loaded("engineCache")?.applyGpuCacheEnv(childEnv, prepared);
}

export async function restoreArtifacts(ctx: EngineCacheContext): Promise<RestoreSummary> {
  const cache = loaded("engineCache");
  return cache ? cache.restoreArtifacts(ctx) : {};
}

export async function collectAndReport(ctx: EngineCacheContext): Promise<void> {
  await loaded("engineCache")?.collectAndReport(ctx);
}

export function markEngineReady(env: Record<string, string | undefined> = process.env): void {
  loaded("engineCache")?.markEngineReady(env);
}

/* ------------------------------------------------------------------ sharding */

const noSharding = (): Error => notInThisBuild("Sharding a model across machines");

/** A build without sharding: this machine always serves alone and never opens a peer link. */
const SHARDING_OFF: Sharding = {
  relay: {
    abortHelperRpcBridges: () => false,
    bridgeHelperRpcConnect: () => Promise.reject(noSharding()),
    detachHelperRelayKeepGgml: () => null,
    ensureLeaderP2POrRelayProxy: () => Promise.reject(noSharding()),
    ensureLeaderRelayProxy: () => Promise.reject(noSharding()),
    armHybridUpgrade: () => {},
    getHelperReconnectCount: () => 0,
    getHelperRpcPath: () => undefined,
    getHelperRpcTransport: () => "unknown",
    listHelperRpcTransports: () => [],
    helperIsDirectGgml: () => false,
    helperUsesMeteredProxy: () => false,
    hasHelperRelaySplice: () => false,
    hybridRpcMode: () => false,
    parkHelperGgmlForHybrid: () => {},
    resolveRpcWsUrlPreferLocal: (apiConnectUrl) => Promise.resolve(apiConnectUrl),
    rpcMode: () => "relay",
    rpcTransportLabel: (kind) => kind,
    stopAllLeaderRelayProxies: () => {},
    stopLeaderRelayProxy: () => {},
    upgradeLeaderRelayToWebRtc: () => Promise.resolve(false),
    clearRemoteHelperShipBytes: () => {},
    noteRemoteHelperShipBytes: () => {},
    getRelayProgress: () => ({ upBytes: 0, downBytes: 0, expectedBytes: 0, pct: null }),
    getRemoteHelperShipProgress: () => ({ upBytes: 0, expectedBytes: 0, pct: null }),
    markRelayShipComplete: () => {},
    registerHelperLanShimDrop: () => {},
    resetRelayProgress: () => {},
  },
  p2p: {
    dialP2PCandidates: () => Promise.resolve(null),
    pipeSockets: () => {},
    getLanShimUpBytes: () => 0,
    localLanHosts: () => [],
    startHelperLanShim: () => Promise.reject(noSharding()),
    gatherP2PCandidates: () => Promise.resolve([]),
  },
  policy: {
    sanitizeShardAttachPeers: () => null,
    sanitizeWebRtcSignal: () => null,
    isLoopbackHost: () => false,
    isPrivateRpcIpv4: () => false,
  },
  peer: {
    allowLocalPeer: () => false,
    ensureTailscaleAlive: () => Promise.resolve(undefined),
    resolveShardRole: () => "full",
    resolvePeerHost: () => Promise.reject(noSharding()),
  },
  webrtc: () => Promise.reject(noSharding()),
};

function sharding(): Sharding {
  return loaded("sharding") ?? SHARDING_OFF;
}

export function shardingRelay(): ShardingRelay {
  return sharding().relay;
}

export function shardingP2p(): ShardingP2p {
  return sharding().p2p;
}

export function shardingPolicy(): ShardingPolicy {
  return sharding().policy;
}

export function shardingPeer(): ShardingPeer {
  return sharding().peer;
}

export function loadShardingWebRtc(): Promise<ShardingWebRtc> {
  return sharding().webrtc();
}

/* ------------------------------------------------------------------ extra runtimes and serve kinds */

export function loadMlxRuntime(): Promise<MlxRuntime> {
  const load = loaded("mlxRuntime");
  return load ? load() : Promise.reject(notInThisBuild("The MLX runtime"));
}

const VIDEO_OFF: VideoWorker = {
  ensureVideoWorkerRuntime: () => Promise.reject(notInThisBuild("Video generation")),
  handleVideoServerMessage: () => Promise.resolve(false),
  videoJobInFlight: () => null,
};

export function videoWorker(): VideoWorker {
  return loaded("videoWorker") ?? VIDEO_OFF;
}

const ACTIONS_OFF: ActionsCodec = {
  pi05ActionsRequest: () => {
    throw notInThisBuild("Action generation");
  },
  pi05ActionsFromResponse: () => {
    throw notInThisBuild("Action generation");
  },
};

export function actionsCodec(): ActionsCodec {
  return loaded("actionsCodec") ?? ACTIONS_OFF;
}

/* ------------------------------------------------------------------ CLI */

const CATALOG_CURATION: ModelCuration = { isCustomerHiddenModel: isCatalogHiddenModel };

/** Which models a picker hides. Without a registered curation: only what the catalog itself hides. */
export function modelCuration(): ModelCuration {
  return loaded("modelCuration") ?? CATALOG_CURATION;
}

/** Older API host names and the host that replaced each (empty in a build that never had one). */
export function apiHostAliases(): Readonly<Record<string, string>> {
  return loaded("apiHostAliases") ?? {};
}

export function loadConnectedCli(): Promise<ConnectedCli> {
  const load = loaded("connectedCli");
  return load ? load() : Promise.reject(notInThisBuild("Connecting a coding client through a Manthan account"));
}
