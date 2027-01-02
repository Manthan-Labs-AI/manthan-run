/**
 * The local API server: OpenAI chat completions and Anthropic Messages on this machine, in front
 * of the same job handler the connected mode uses.
 *
 * It runs inside the agent process (the engine state is module level there), listens on loopback
 * unless remote access was asked for explicitly, and checks every request with
 * `checkLocalRequest` before routing it. Requests become agent jobs through the local broker,
 * which queues them so one request never supersedes another, and the wire encoders in
 * `./local-wire` turn the job's events into each surface's response.
 *
 * Routes: GET /health, HEAD|GET /api/hello, GET /v1/models, POST /v1/chat/completions,
 * POST /v1/messages, POST /v1/messages/count_tokens.
 */
import { randomUUID } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { AgentJob, JobEvent } from "../../../shared/agent-job";
import { isTerminalJobEvent } from "../../../shared/agent-job";
import { anthropicErrorFromOpenAi } from "../../../shared/anthropic-messages";
import { setAgentTransport } from "./job-transport";
import { createLocalBroker, LocalQueueFullError, type LocalBroker } from "./local-broker";
import {
  checkLocalRequest,
  ensureLocalApiKeyFile,
  LOCAL_MAX_BODY_BYTES,
  resolveBind,
  type LocalGuardConfig,
} from "./local-http-guard";
import {
  AnthropicResponseCollector,
  AnthropicStreamEncoder,
  anthropicContextFor,
  anthropicCountTokensResponse,
  anthropicRequestToAgentJob,
  LOCAL_BUSY_RETRY_AFTER_SECONDS,
  OpenAiResponseCollector,
  OpenAiStreamEncoder,
  openAiRequestToAgentJob,
  queueFullAnthropicError,
  queueFullOpenAiError,
  wireContextFor,
} from "./local-wire";
import { assertLocalMode, localApiKeyPath, localServerStatePath } from "./run-mode";
import { parseAnthropicRequestJson } from "../../../shared/exact-json-numbers";
import { homeFor } from "../../../shared/state-dir";

/** A stalled client: more than this much response text waiting to be read cancels the job. */
export const LOCAL_MAX_BUFFERED_BYTES = 8 * 1024 * 1024;
/** Keep-alive interval while a streamed response has nothing to send (prompt evaluation, queue). */
export const LOCAL_KEEPALIVE_MS = 15_000;
/** The terminal error an open stream gets when the server stops under it. */
export const LOCAL_SHUTDOWN_MESSAGE = "The local server is shutting down. Retry once it is running again.";
/** How long a stopping server lets open streams flush their last frames before it closes the sockets. */
export const LOCAL_SHUTDOWN_FLUSH_MS = 1_000;

export const SERVE_HOST_ENV = "MANTHAN_SERVE_HOST";
export const SERVE_PORT_ENV = "MANTHAN_SERVE_PORT";
export const SERVE_ALLOW_REMOTE_ENV = "MANTHAN_SERVE_ALLOW_REMOTE";
export const SERVE_CORS_ORIGINS_ENV = "MANTHAN_SERVE_CORS_ORIGINS";

type Env = Record<string, string | undefined>;

/** A bind the server refuses. The caller prints `message` and exits with `exitCode`. */
export class LocalBindError extends Error {
  readonly exitCode = 2;
  constructor(message: string) {
    super(message);
    this.name = "LocalBindError";
  }
}

export type LocalServerOptions = {
  hostname: string;
  port: number;
  /** True when the server accepts connections from other machines. */
  remote: boolean;
  /** Required on every request when set. */
  apiKey: string | null;
  corsOrigins: string[];
};

/**
 * Where and how the server listens, from the environment the CLI exported. Remote access needs
 * the explicit flag, and then a key: the key file is created (0600) on first use.
 */
export function resolveLocalServerOptions(env: Env = process.env): LocalServerOptions {
  const allowRemote = /^(1|true|yes|on)$/i.test((env[SERVE_ALLOW_REMOTE_ENV] || "").trim());
  const portRaw = (env[SERVE_PORT_ENV] || "").trim();
  const apiKey = allowRemote ? ensureLocalApiKeyFile(localApiKeyPath(env)).key : null;
  const bind = resolveBind({
    host: (env[SERVE_HOST_ENV] || "").trim() || null,
    port: portRaw ? Number(portRaw) : null,
    allowRemote,
    apiKey,
  });
  if (!bind.ok) throw new LocalBindError(bind.message);
  const corsOrigins = (env[SERVE_CORS_ORIGINS_ENV] || "")
    .split(",")
    .map((o) => o.trim())
    .filter(Boolean);
  return { hostname: bind.hostname, port: bind.port, remote: bind.remote, apiKey, corsOrigins };
}

export type LocalServerState = {
  pid: number;
  port: number;
  host: string;
  model: string;
  ctx: number | null;
  startedAt: string;
  /** The engine behind it, when the CLI chose one (`MANTHAN_LOCAL_BACKEND`). */
  backend?: "llamacpp" | "mlx";
};

export function writeLocalServerState(path: string, state: LocalServerState): void {
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  writeFileSync(path, `${JSON.stringify(state, null, 2)}\n`, { mode: 0o600 });
  chmodSync(path, 0o600);
}

/** The backend the CLI recorded for this serve (only when it chose one). */
export function localBackendField(env: NodeJS.ProcessEnv): Pick<LocalServerState, "backend"> {
  const b = (env.MANTHAN_LOCAL_BACKEND || "").trim();
  return b === "llamacpp" || b === "mlx" ? { backend: b } : {};
}

export function readLocalServerState(path: string): LocalServerState | null {
  try {
    if (!existsSync(path)) return null;
    const raw = JSON.parse(readFileSync(path, "utf8")) as Partial<LocalServerState>;
    if (typeof raw.pid !== "number" || typeof raw.port !== "number" || typeof raw.model !== "string") return null;
    return {
      pid: raw.pid,
      port: raw.port,
      host: typeof raw.host === "string" && raw.host ? raw.host : "127.0.0.1",
      model: raw.model,
      ctx: typeof raw.ctx === "number" ? raw.ctx : null,
      startedAt: typeof raw.startedAt === "string" ? raw.startedAt : "",
      ...(raw.backend === "llamacpp" || raw.backend === "mlx" ? { backend: raw.backend } : {}),
    };
  } catch {
    return null;
  }
}

/** Remove the state file, but only the one this process wrote. */
export function removeLocalServerState(path: string, pid: number = process.pid): void {
  const state = readLocalServerState(path);
  if (!state || state.pid !== pid) return;
  try {
    unlinkSync(path);
  } catch {
    // already gone
  }
}

/** `~/...` for a path under the home folder (what the banner always printed for the default folder). */
function tildePath(p: string): string {
  const home = homeFor().replace(/\/+$/, "");
  return home && p.startsWith(`${home}/`) ? `~${p.slice(home.length)}` : p;
}

/** The address a client on this machine uses (a wildcard bind is reached through loopback). */
export function localBaseUrl(hostname: string, port: number): string {
  const host = hostname === "0.0.0.0" || hostname === "::" ? "127.0.0.1" : hostname;
  return `http://${host.includes(":") ? `[${host}]` : host}:${port}`;
}

/** What `manthan serve` prints once the server is up: endpoints and the two client setups. */
export function formatLocalBanner(opts: { baseUrl: string; model: string; ctx: number | null; keyRequired: boolean }): string {
  const { baseUrl, model } = opts;
  const token = opts.keyRequired ? `<contents of ${tildePath(localApiKeyPath())}>` : "local";
  const lines = [
    `[manthan] Local mode: ${model} is ready. It runs on this machine; this server sends nothing to Manthan.`,
    `[manthan]   OpenAI API      ${baseUrl}/v1/chat/completions`,
    `[manthan]   Anthropic API   ${baseUrl}/v1/messages`,
    `[manthan]   Health          ${baseUrl}/health`,
    "",
    "Claude Code:",
    // A saved cloud-provider switch outranks the base URL, so "local" work would go to that cloud account. unset covers the
    // shell; the managed-by-host line makes Claude Code ignore the switches in the person's settings files (2.1.355, 23 Dec 2026).
    "  unset CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY CLAUDE_CODE_USE_MANTLE CLAUDE_CODE_USE_ANTHROPIC_AWS CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD",
    "  export CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST=1",
    // Without it Claude Code sends its own usage logs to Anthropic while it works with the local model (2.1.355, 24 Dec 2026).
    "  export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
    `  export ANTHROPIC_BASE_URL=${baseUrl}`,
    `  export ANTHROPIC_AUTH_TOKEN=${token} ANTHROPIC_API_KEY=""`,
    `  export ANTHROPIC_MODEL=${model} ANTHROPIC_DEFAULT_OPUS_MODEL=${model} ANTHROPIC_DEFAULT_SONNET_MODEL=${model} \\`,
    `         ANTHROPIC_DEFAULT_HAIKU_MODEL=${model} ANTHROPIC_SMALL_FAST_MODEL=${model}`,
    // The Opus variable above makes Claude Code rewrite a saved "model": "opus" to "opus[1m]" in the person's own settings
    // (2.1.355, 23 Dec 2026). The 1M opt-out stops that; the context size is the MAX_CONTEXT_TOKENS value either way.
    `  export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_1M_CONTEXT=1${opts.ctx ? ` CLAUDE_CODE_MAX_CONTEXT_TOKENS=${opts.ctx}` : ""}`,
    "",
    "OpenCode (opencode.json):",
    `  "provider": { "manthan-local": { "npm": "@ai-sdk/openai-compatible",`,
    `    "options": { "baseURL": "${baseUrl}/v1", "apiKey": "${token}", "includeUsage": true },`,
    `    "models": { "${model}": {} } } }`,
    "",
    "Stop with Ctrl+C.",
  ];
  return lines.join("\n");
}

/**
 * The body of one streamed response: a pull-based stream backed by a queue of frames. The job
 * writes at decode speed and the client reads at its own; if the client stops reading, the queue
 * grows, and past the cap `onStall` fires once (the server cancels the job).
 *
 * Limit, measured on Bun 1.3.14: Bun.serve pulls from the stream as fast as frames arrive and
 * buffers them itself, whether or not the client's socket is draining, so with Bun.serve this
 * queue stays near empty and the cap does not catch a connected client that has stopped reading.
 * A client that disconnects is still cancelled (request abort). The cap guards a consumer that
 * does apply backpressure.
 */
export class SseChannel {
  private readonly queue: Uint8Array[] = [];
  private queuedBytes = 0;
  private ended = false;
  private stalled = false;
  private wake: (() => void) | null = null;
  private readonly encoder = new TextEncoder();
  lastWriteAt = Date.now();
  readonly stream: ReadableStream<Uint8Array>;

  constructor(
    private readonly hooks: { onStall: () => void; onCancel: () => void; maxBufferedBytes?: number },
  ) {
    this.stream = new ReadableStream<Uint8Array>({
      pull: async (controller) => {
        while (this.queue.length === 0 && !this.ended) {
          await new Promise<void>((resolve) => {
            this.wake = resolve;
          });
        }
        const next = this.queue.shift();
        if (next) {
          this.queuedBytes -= next.byteLength;
          controller.enqueue(next);
          return;
        }
        controller.close();
      },
      cancel: () => {
        this.ended = true;
        this.queue.length = 0;
        this.queuedBytes = 0;
        this.hooks.onCancel();
      },
    });
  }

  get bufferedBytes(): number {
    return this.queuedBytes;
  }

  get closed(): boolean {
    return this.ended;
  }

  write(frame: string): void {
    if (this.ended || !frame) return;
    const bytes = this.encoder.encode(frame);
    this.queue.push(bytes);
    this.queuedBytes += bytes.byteLength;
    this.lastWriteAt = Date.now();
    this.notify();
    if (!this.stalled && this.queuedBytes > (this.hooks.maxBufferedBytes ?? LOCAL_MAX_BUFFERED_BYTES)) {
      this.stalled = true;
      this.hooks.onStall();
    }
  }

  /** End the stream after what is queued has been read. */
  close(): void {
    if (this.ended) return;
    this.ended = true;
    this.notify();
  }

  private notify(): void {
    const wake = this.wake;
    this.wake = null;
    wake?.();
  }
}

export type LocalServerDeps = LocalServerOptions & {
  handleJob(job: AgentJob): Promise<void>;
  cancelJob(jobId: string): void;
  parallelSlots(): number;
  modelId(): string;
  /**
   * The id clients are told to use (health, /v1/models, the banner, every response): the catalog id
   * the user selected, when the engine runs under an internal preset id (Qwen3.6 35B-A3B UD-IQ3_XXS
   * runs as `qwen3.6-35b-a3b-iq3`). Requests may name either id. Default `modelId()`.
   */
  publicModelId?(): string;
  isReady(): boolean;
  contextTokens(): number | null;
  /** Default: `<state dir>/local-server.json` (shared/state-dir.ts, or MANTHAN_STATE_DIR). */
  statePath?: string;
  keepAliveMs?: number;
  /** Response text a client may leave unread before its job is cancelled. Default 8 MiB. */
  maxBufferedBytes?: number;
  /** Requests that may wait for a slot. Default 16; one more is answered 429. */
  maxQueued?: number;
  /** Print the endpoints and client setups. Default true. */
  banner?: boolean;
};

export type LocalServerHandle = {
  url: string;
  hostname: string;
  port: number;
  broker: LocalBroker;
  /**
   * Stop accepting requests and remove the state file at once. Each open stream gets a terminal
   * error frame; the promise resolves when those responses ended, or after
   * LOCAL_SHUTDOWN_FLUSH_MS, with every socket closed.
   */
  stop(): Promise<void>;
};

type Surface = "openai" | "anthropic";

const JSON_HEADERS = { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" };
const SSE_HEADERS = {
  "content-type": "text/event-stream; charset=utf-8",
  "cache-control": "no-cache, no-transform",
  connection: "keep-alive",
  "x-accel-buffering": "no",
};

function lowerHeaders(headers: Headers): Record<string, string> {
  const out: Record<string, string> = {};
  headers.forEach((value, key) => {
    out[key.toLowerCase()] = value;
  });
  return out;
}

function surfaceOf(pathname: string): Surface {
  return pathname.startsWith("/v1/messages") ? "anthropic" : "openai";
}

/** An OpenAI-shaped error body in the shape of the surface that was called. */
function errorBody(surface: Surface, status: number, body: Record<string, unknown>): { status: number; body: Record<string, unknown> } {
  if (surface === "openai") return { status, body };
  const mapped = anthropicErrorFromOpenAi(status, body);
  return { status: mapped.status, body: mapped.body };
}

function openAiError(status: number, message: string, code: string): Record<string, unknown> {
  const type = status === 404 ? "not_found_error" : status >= 500 ? "server_error" : "invalid_request_error";
  return { error: { message, type, code } };
}

/**
 * Start the local API server. Local mode only: it installs the local broker as the agent's
 * transport, so from here on job events go to local requests and nothing goes to a WebSocket.
 */
export function startLocalServer(deps: LocalServerDeps): LocalServerHandle {
  assertLocalMode("startLocalServer");
  const bind = resolveBind({
    host: deps.hostname,
    port: deps.port,
    allowRemote: deps.remote,
    apiKey: deps.apiKey,
  });
  if (!bind.ok) throw new LocalBindError(bind.message);

  const broker = createLocalBroker({
    handleJob: deps.handleJob,
    cancelJob: deps.cancelJob,
    parallelSlots: deps.parallelSlots,
    ...(deps.maxQueued != null ? { maxQueued: deps.maxQueued } : {}),
  });
  setAgentTransport(broker);

  const guardCfg: LocalGuardConfig = {
    port: deps.port,
    host: deps.hostname,
    apiKey: deps.apiKey,
    corsOrigins: deps.corsOrigins,
    maxBodyBytes: LOCAL_MAX_BODY_BYTES,
  };
  const allowedOrigins = new Set(deps.corsOrigins.map((o) => o.trim().toLowerCase().replace(/\/+$/, "")));
  const keepAliveMs = Math.max(250, deps.keepAliveMs ?? LOCAL_KEEPALIVE_MS);
  const statePath = deps.statePath ?? localServerStatePath();
  /** Open streams by job id: how to end each one with an error (server shutdown). */
  const liveStreams = new Map<string, (error: string) => void>();

  const corsHeaders = (req: Request): Record<string, string> => {
    const origin = req.headers.get("origin");
    if (!origin || !allowedOrigins.has(origin.trim().toLowerCase().replace(/\/+$/, ""))) return {};
    return { "access-control-allow-origin": origin, vary: "Origin" };
  };

  const json = (req: Request, status: number, body: unknown, extra: Record<string, string> = {}): Response =>
    new Response(JSON.stringify(body), { status, headers: { ...JSON_HEADERS, ...corsHeaders(req), ...extra } });

  const refuse = (req: Request, surface: Surface, status: number, body: Record<string, unknown>, extra: Record<string, string> = {}): Response => {
    const mapped = errorBody(surface, status, body);
    return json(req, mapped.status, mapped.body, extra);
  };

  const shownModelId = (): string => deps.publicModelId?.()?.trim() || deps.modelId();

  const health = (): Record<string, unknown> => {
    const stats = broker.stats();
    return {
      ok: true,
      mode: "local",
      model: shownModelId(),
      ready: deps.isReady(),
      ctx: deps.contextTokens(),
      slots: { total: stats.slots, active: stats.active, queued: stats.queued },
    };
  };

  const models = (): Record<string, unknown> => {
    const id = shownModelId();
    const created = Math.floor(startedAt / 1000);
    const ctx = deps.contextTokens();
    return {
      object: "list",
      data: [
        {
          id,
          object: "model",
          type: "model",
          display_name: id,
          created,
          created_at: new Date(startedAt).toISOString(),
          owned_by: "local",
          ...(ctx ? { context_window: ctx, max_input_tokens: ctx } : {}),
        },
      ],
      has_more: false,
      first_id: id,
      last_id: id,
    };
  };

  /** Run one chat request (either surface) as an agent job. */
  const runChat = async (req: Request, surface: Surface): Promise<Response> => {
    let rawBody: unknown;
    try {
      // An Anthropic tool call arrives as JSON values and is printed again for the model: its numbers keep their digits.
      rawBody = surface === "anthropic" ? parseAnthropicRequestJson(await req.text()) : await req.json();
    } catch {
      return refuse(req, surface, 400, openAiError(400, "The request body is not valid JSON.", "invalid_json"));
    }
    if (!deps.isReady()) {
      return refuse(req, surface, 503, openAiError(503, "The model is still loading. Try again shortly.", "model_loading"), { "retry-after": "5" });
    }
    const model = deps.modelId();
    const input = { body: rawBody, headers: lowerHeaders(req.headers), jobId: "", loadedModelId: model };
    const abort = new AbortController();
    if (req.signal.aborted) abort.abort();
    else req.signal.addEventListener("abort", () => abort.abort(), { once: true });

    let stream: boolean;
    let job: AgentJob;
    let onEvent: (ev: JobEvent) => void;
    let keepAliveFrame: () => string;
    let finalResponse: (() => { status: number; body: Record<string, unknown> } | null) | null = null;
    let channel: SseChannel | null = null;

    const makeChannel = (): SseChannel =>
      new SseChannel({
        onStall: () => abort.abort(),
        onCancel: () => abort.abort(),
        maxBufferedBytes: deps.maxBufferedBytes,
      });

    if (surface === "openai") {
      const parsed = openAiRequestToAgentJob({ ...input, jobId: `chatcmpl-${randomUUID().replace(/-/g, "")}` });
      if (!parsed.ok) return json(req, parsed.refusal.status, parsed.refusal.body);
      const ctx = wireContextFor(parsed.request, shownModelId(), undefined, model);
      job = parsed.request.job;
      stream = parsed.request.stream;
      keepAliveFrame = () => ": keep-alive\n\n";
      if (stream) {
        const encoder = new OpenAiStreamEncoder(ctx);
        const ch = (channel = makeChannel());
        onEvent = (ev) => {
          for (const frame of encoder.pushSse(ev)) ch.write(frame);
          if (isTerminalJobEvent(ev)) ch.close();
        };
      } else {
        const collector = new OpenAiResponseCollector(ctx);
        let result: { status: number; body: Record<string, unknown> } | null = null;
        onEvent = (ev) => {
          result = collector.push(ev) ?? result;
        };
        finalResponse = () => result;
      }
    } else {
      const parsed = anthropicRequestToAgentJob({ ...input, jobId: `msg_${randomUUID().replace(/-/g, "")}` });
      if (!parsed.ok) return json(req, parsed.refusal.status, parsed.refusal.body);
      const ctx = anthropicContextFor(parsed.request, shownModelId(), undefined, model);
      job = parsed.request.job;
      stream = parsed.request.stream;
      if (stream) {
        const encoder = new AnthropicStreamEncoder(ctx);
        const ch = (channel = makeChannel());
        // message_start goes into the channel before the job is submitted: a job can emit its
        // first event before submit() returns, and no frame may precede message_start.
        for (const frame of encoder.start()) ch.write(frame);
        keepAliveFrame = () => encoder.ping();
        onEvent = (ev) => {
          for (const frame of encoder.push(ev)) ch.write(frame);
          if (isTerminalJobEvent(ev)) ch.close();
        };
      } else {
        const collector = new AnthropicResponseCollector(ctx);
        let result: { status: number; body: Record<string, unknown> } | null = null;
        keepAliveFrame = () => "";
        onEvent = (ev) => {
          result = collector.push(ev) ?? result;
        };
        finalResponse = () => result;
      }
    }

    const done = broker.submit(job, { onEvent: (ev) => onEvent(ev) }, abort.signal);
    // A refusal (queue full, duplicate id) rejects at once, before any event: answer it as a
    // status code. A job that was admitted or queued is still pending after this turn.
    const early = await Promise.race([
      done.then(
        () => null,
        (err: unknown) => (err instanceof Error ? err : new Error(String(err))),
      ),
      new Promise<null>((resolve) => setTimeout(() => resolve(null), 0)),
    ]);
    if (early) {
      channel?.close();
      if (early instanceof LocalQueueFullError) {
        const refusal = surface === "openai" ? queueFullOpenAiError(early.message) : queueFullAnthropicError(early.message);
        return json(req, refusal.status, refusal.body, { "retry-after": String(early.retryAfterSeconds) });
      }
      return refuse(req, surface, 409, openAiError(409, early.message, "request_conflict"));
    }

    if (channel) {
      const ch = channel;
      const jobId = job.id;
      liveStreams.set(jobId, (error) => onEvent({ type: "job_failed", jobId, error }));
      const timer = setInterval(() => {
        if (ch.closed) return;
        if (Date.now() - ch.lastWriteAt < keepAliveMs) return;
        const frame = keepAliveFrame();
        if (frame) ch.write(frame);
      }, Math.max(100, Math.floor(keepAliveMs / 3)));
      const end = (): void => {
        clearInterval(timer);
        liveStreams.delete(jobId);
        ch.close();
      };
      void done.then(end, end);
      return new Response(ch.stream, { status: 200, headers: { ...SSE_HEADERS, ...corsHeaders(req) } });
    }

    try {
      await done;
    } catch (err) {
      return refuse(req, surface, 500, openAiError(500, err instanceof Error ? err.message : String(err), "inference_failed"));
    }
    const result = finalResponse?.() ?? null;
    if (!result) {
      return refuse(req, surface, 500, openAiError(500, "The engine ended this request without a result.", "inference_failed"));
    }
    // Busy (the engine had no slot): tell the client when to retry.
    const busy = result.status === 429 || result.status === 529;
    return json(req, result.status, result.body, busy ? { "retry-after": String(LOCAL_BUSY_RETRY_AFTER_SECONDS) } : {});
  };

  const startedAt = Date.now();
  const server = Bun.serve({
    hostname: deps.hostname,
    port: deps.port,
    maxRequestBodySize: LOCAL_MAX_BODY_BYTES,
    // Prompt evaluation can be silent for minutes on a non-stream request.
    idleTimeout: 0,
    async fetch(req) {
      const url = new URL(req.url);
      const path = url.pathname.replace(/\/+$/, "") || "/";
      const surface = surfaceOf(path);
      const verdict = checkLocalRequest(req, guardCfg);
      if (!verdict.ok) return refuse(req, surface, verdict.status, verdict.body);

      const method = req.method.toUpperCase();
      try {
        if (path === "/health" && method === "GET") return json(req, 200, health());
        if (path === "/api/hello" && (method === "HEAD" || method === "GET")) {
          return method === "HEAD"
            ? new Response(null, { status: 200, headers: corsHeaders(req) })
            : json(req, 200, { ok: true });
        }
        if (path === "/v1/models" && method === "GET") return json(req, 200, models());
        if (path === "/v1/chat/completions" && method === "POST") return await runChat(req, "openai");
        if (path === "/v1/messages" && method === "POST") return await runChat(req, "anthropic");
        if (path === "/v1/messages/count_tokens" && method === "POST") {
          let body: unknown;
          try {
            body = await req.json();
          } catch {
            return refuse(req, "anthropic", 400, openAiError(400, "The request body is not valid JSON.", "invalid_json"));
          }
          return json(req, 200, anthropicCountTokensResponse(body));
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        return refuse(req, surface, 500, openAiError(500, message, "internal_error"));
      }
      return refuse(req, surface, 404, openAiError(404, `No route for ${method} ${path} on the local server.`, "not_found"));
    },
    error(err) {
      // Bun reports an oversized body here when the length was not declared.
      const tooLarge = /too large|body.*exceed|max.*body/i.test(String(err?.message || err));
      const status = tooLarge ? 413 : 500;
      return new Response(
        JSON.stringify(openAiError(status, tooLarge ? `The request body exceeds ${LOCAL_MAX_BODY_BYTES} bytes.` : "Internal error.", tooLarge ? "request_too_large" : "internal_error")),
        { status, headers: JSON_HEADERS },
      );
    },
  });

  const port = server.port ?? deps.port;
  writeLocalServerState(statePath, {
    pid: process.pid,
    port,
    host: deps.hostname,
    model: shownModelId(),
    ctx: deps.contextTokens(),
    startedAt: new Date(startedAt).toISOString(),
    ...localBackendField(process.env),
  });
  const onExit = (): void => removeLocalServerState(statePath);
  process.on("exit", onExit);

  let stopping: Promise<void> | null = null;
  const stop = (): Promise<void> => {
    if (stopping) return stopping;
    process.off("exit", onExit);
    removeLocalServerState(statePath);
    // A client mid-stream reads why its response ended (an error frame, the surface's shape)
    // instead of a reset socket.
    for (const fail of liveStreams.values()) fail(LOCAL_SHUTDOWN_MESSAGE);
    liveStreams.clear();
    stopping = (async () => {
      try {
        await Promise.race([server.stop(false), Bun.sleep(LOCAL_SHUTDOWN_FLUSH_MS)]);
      } catch {
        // already stopped
      }
      try {
        await server.stop(true);
      } catch {
        // already stopped
      }
    })();
    return stopping;
  };

  const url = localBaseUrl(deps.hostname, port);
  if (deps.banner !== false) {
    // Written directly: the quiet console filter would drop the setup lines.
    process.stdout.write(
      `${formatLocalBanner({ baseUrl: url, model: shownModelId(), ctx: deps.contextTokens(), keyRequired: !!deps.apiKey })}\n`,
    );
  }
  return { url, hostname: deps.hostname, port, broker, stop };
}
