/**
 * MANTHAN_KEEP_LLAMA - leave llama / ggml-rpc / vLLM running when the agent exits.
 * Default: off (agent Ctrl+C / exit stops inference).
 *
 * Opt in: MANTHAN_KEEP_LLAMA=1 - restart the bun agent without killing the
 * server; on next start, reattach when model/peers/ctx still match
 * (skips the multi‑GB RPC weight ship).
 *
 * Force a full reload while kept: stop the kept engine process (kill <pid>), then start again.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";
import { spawnSync } from "node:child_process";
import type { ManagedRuntime } from "./runtime";
import { shardedModelId } from "./shard-role";
import { killProcessTree } from "../../../shared/process-kill";
import { manthanStateDir } from "../../../shared/state-dir";

export type KeptLeaderState = {
  role: "leader" | "full";
  pid: number;
  port: number;
  modelPath: string;
  modelId: string;
  rpcPeers?: string;
  tensorSplit?: string;
  ctx: number;
  parallelSlots: number;
  updatedAt: string;
};

export type KeptHelperState = {
  role: "helper";
  pid: number;
  ggmlPort: number;
  modelId: string;
  updatedAt: string;
};

function keepDir(): string {
  const d = manthanStateDir();
  mkdirSync(d, { recursive: true });
  return d;
}

export function leaderStatePath(): string {
  return join(keepDir(), "keep-llama-leader.json");
}

export function helperStatePath(): string {
  return join(keepDir(), "keep-llama-helper.json");
}

export function keepLlamaEnabled(): boolean {
  const raw = (
    process.env.MANTHAN_KEEP_LLAMA ||
    process.env.LLAMA_KEEP ||
    ""
  )
    .trim()
    .toLowerCase();
  return raw === "1" || raw === "true" || raw === "yes" || raw === "on";
}

export function writeLeaderState(state: KeptLeaderState): void {
  writeFileSync(leaderStatePath(), JSON.stringify(state, null, 2));
}

export function writeHelperState(state: KeptHelperState): void {
  writeFileSync(helperStatePath(), JSON.stringify(state, null, 2));
}

export function readLeaderState(): KeptLeaderState | null {
  try {
    if (!existsSync(leaderStatePath())) return null;
    return JSON.parse(readFileSync(leaderStatePath(), "utf8")) as KeptLeaderState;
  } catch {
    return null;
  }
}

export function readHelperState(): KeptHelperState | null {
  try {
    if (!existsSync(helperStatePath())) return null;
    return JSON.parse(readFileSync(helperStatePath(), "utf8")) as KeptHelperState;
  } catch {
    return null;
  }
}

/** Normalize "a:1,b:2" peer lists for equality (trim, no empty). */
export function normalizePeerList(peers: string | undefined): string {
  return (peers || "")
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean)
    .join(",");
}

export function normalizeSplit(split: string | undefined): string {
  return (split || "")
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean)
    .join(",");
}

type PsRow = { pid: number; args: string };

export function listLlamaServerProcs(): PsRow[] {
  const out = spawnSync("ps", ["-ax", "-o", "pid=,args="], {
    encoding: "utf8",
  });
  if (out.status !== 0 || !out.stdout) return [];
  const rows: PsRow[] = [];
  for (const line of out.stdout.split("\n")) {
    const m = line.trim().match(/^(\d+)\s+(.+)$/);
    if (!m) continue;
    const args = m[2]!;
    if (!/llama-server/.test(args)) continue;
    if (/grep/.test(args)) continue;
    rows.push({ pid: Number(m[1]), args });
  }
  return rows;
}

export function listGgmlRpcProcs(): PsRow[] {
  const out = spawnSync("ps", ["-ax", "-o", "pid=,args="], {
    encoding: "utf8",
  });
  if (out.status !== 0 || !out.stdout) return [];
  const rows: PsRow[] = [];
  for (const line of out.stdout.split("\n")) {
    const m = line.trim().match(/^(\d+)\s+(.+)$/);
    if (!m) continue;
    const args = m[2]!;
    if (!/ggml-rpc-server/.test(args)) continue;
    if (/grep/.test(args)) continue;
    rows.push({ pid: Number(m[1]), args });
  }
  return rows;
}

function flagValue(args: string, flag: string): string | undefined {
  const parts = args.split(/\s+/);
  const i = parts.indexOf(flag);
  if (i >= 0 && parts[i + 1]) return parts[i + 1];
  return undefined;
}

export function parseLlamaArgs(args: string): {
  modelPath?: string;
  port?: number;
  rpcPeers?: string;
  tensorSplit?: string;
  /** llama `-c` / `--ctx-size`: total tokens across every slot. */
  ctx?: number;
  /** `--parallel` / `-np`. Omitted means llama's default of 1. */
  parallel?: number;
} {
  const parallelRaw = Number(
    flagValue(args, "--parallel") || flagValue(args, "-np") || "",
  );
  return {
    modelPath: flagValue(args, "-m"),
    port: Number(flagValue(args, "--port") || "") || undefined,
    rpcPeers: flagValue(args, "--rpc"),
    tensorSplit: flagValue(args, "--tensor-split"),
    ctx: Number(flagValue(args, "-c") || flagValue(args, "--ctx-size") || "") || undefined,
    parallel:
      Number.isFinite(parallelRaw) && parallelRaw >= 1
        ? Math.floor(parallelRaw)
        : undefined,
  };
}

/**
 * Usable tokens in one llama slot. `-c` is the total window; llama divides it
 * by `--parallel`. A missing parallel flag is 1, not the planner's request.
 */
export function perSlotContextTokens(totalCtx: number, parallel?: number): number {
  const slots = Math.max(1, Math.floor(parallel ?? 1) || 1);
  const total = Math.max(0, Math.floor(totalCtx) || 0);
  return Math.max(1024, Math.floor(total / slots));
}

function processAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function llamaHttpReady(
  url: string,
  modelPath: string,
): Promise<boolean> {
  try {
    const res = await fetch(`${url}/v1/models`, { signal: AbortSignal.timeout(2500) });
    if (!res.ok) return false;
    const body = (await res.json()) as {
      data?: Array<{ id?: string }>;
      models?: Array<{ id?: string; name?: string; model?: string }>;
    };
    const labels: string[] = [];
    for (const m of body.data || []) if (m.id) labels.push(m.id);
    for (const m of body.models || []) {
      if (m.id) labels.push(m.id);
      if (m.name) labels.push(m.name);
      if (m.model) labels.push(m.model);
    }
    const expected = (modelPath.split("/").pop() || "")
      .replace(/\.gguf$/i, "")
      .toLowerCase();
    if (!expected) return true;
    const blob = labels.join(" | ").toLowerCase();
    if (blob.includes(expected)) return true;
    const parts = expected.split("-").filter((p) => p.length > 1).slice(0, 3);
    return parts.every((p) => blob.includes(p));
  } catch {
    return false;
  }
}

function attachedRuntime(opts: {
  modelId: string;
  modelFamily: string;
  llamaUrl: string;
  modelPath: string;
  port: number;
  shardRole: ManagedRuntime["shardRole"];
  parallelSlots: number;
  /** Per-slot usable context (not llama -c total). */
  contextN?: number;
  pid: number;
  peerHost?: string;
  peerPort?: number;
}): ManagedRuntime {
  const pid = opts.pid;
  return {
    modelId: opts.modelId,
    modelFamily: opts.modelFamily,
    llamaUrl: opts.llamaUrl,
    modelPath: opts.modelPath,
    port: opts.port,
    shardRole: opts.shardRole,
    parallelSlots: opts.parallelSlots,
    ...(typeof opts.contextN === "number" && opts.contextN >= 1024
      ? { contextN: Math.floor(opts.contextN) }
      : {}),
    peerHost: opts.peerHost,
    peerPort: opts.peerPort,
    stop: (opts?: { force?: boolean }) => {
      if (keepLlamaEnabled() && !opts?.force) {
        console.log(
          `[llama] MANTHAN_KEEP_LLAMA=1 - leave pid ${pid} running (stop it with: kill ${pid})`,
        );
        return;
      }
      killProcessTree(pid, "SIGTERM");
      killProcessTree(pid, "SIGKILL");
    },
    alive: () => processAlive(pid),
  };
}

/**
 * If a compatible kept llama is already READY, return an attached runtime.
 * If an incompatible llama holds the port, kill it so spawn can reclaim.
 */
export async function tryAttachLeaderRuntime(opts: {
  modelPath: string;
  modelId: string;
  rpcPeers: string;
  tensorSplit: string;
  ctx: number;
  parallelSlots: number;
  host?: string;
  port?: number;
}): Promise<ManagedRuntime | null> {
  if (!keepLlamaEnabled()) return null;

  const host = opts.host || process.env.LLAMA_HOST || "127.0.0.1";
  const port = opts.port || Number(process.env.LLAMA_PORT || 8080) || 8080;
  const wantPeers = normalizePeerList(opts.rpcPeers);
  const wantSplit = normalizeSplit(opts.tensorSplit);
  const wantCtx = opts.ctx;

  const procs = listLlamaServerProcs();
  const match = procs.find((p) => {
    const a = parseLlamaArgs(p.args);
    return a.port === port || a.modelPath === opts.modelPath;
  });

  if (!match) {
    // Stale state only - nothing to attach.
    return null;
  }

  const parsed = parseLlamaArgs(match.args);
  const reasons: string[] = [];
  if (parsed.modelPath !== opts.modelPath) {
    reasons.push(`model ${parsed.modelPath || "?"} ≠ ${opts.modelPath}`);
  }
  if (normalizePeerList(parsed.rpcPeers) !== wantPeers) {
    reasons.push(
      `rpc ${normalizePeerList(parsed.rpcPeers) || "(none)"} ≠ ${wantPeers}`,
    );
  }
  if (
    wantSplit &&
    normalizeSplit(parsed.tensorSplit) &&
    normalizeSplit(parsed.tensorSplit) !== wantSplit
  ) {
    reasons.push(
      `split ${normalizeSplit(parsed.tensorSplit)} ≠ ${wantSplit}`,
    );
  }
  if (parsed.ctx != null && wantCtx > 0 && parsed.ctx !== wantCtx) {
    // llama uses -c = ctx * parallel; accept exact total or per-slot.
    if (parsed.ctx !== wantCtx && parsed.ctx !== wantCtx * opts.parallelSlots) {
      reasons.push(`ctx -c ${parsed.ctx} ≠ ${wantCtx} (or ×parallel)`);
    }
  }

  if (reasons.length) {
    console.warn(
      `[llama] kept process pid ${match.pid} incompatible - ${reasons.join("; ")} · killing to respawn`,
    );
    killProcessTree(match.pid, "SIGTERM");
    killProcessTree(match.pid, "SIGKILL");
    await Bun.sleep(800);
    return null;
  }

  const llamaUrl = `http://${host}:${parsed.port || port}`;
  if (!(await llamaHttpReady(llamaUrl, opts.modelPath))) {
    console.warn(
      `[llama] kept pid ${match.pid} not healthy at ${llamaUrl} - killing to respawn`,
    );
    killProcessTree(match.pid, "SIGTERM");
    killProcessTree(match.pid, "SIGKILL");
    await Bun.sleep(800);
    return null;
  }

  const modelId = shardedModelId(opts.modelId);
  const liveParallel = parsed.parallel ?? 1;
  const liveTotal = parsed.ctx ?? wantCtx;
  console.log(
    `[llama] MANTHAN_KEEP_LLAMA=1 - attached to existing leader pid ${match.pid} at ${llamaUrl} (no weight ship)`,
  );
  writeLeaderState({
    role: "leader",
    pid: match.pid,
    port: parsed.port || port,
    modelPath: opts.modelPath,
    modelId,
    rpcPeers: wantPeers,
    tensorSplit: wantSplit,
    ctx: liveTotal,
    parallelSlots: liveParallel,
    updatedAt: new Date().toISOString(),
  });
  return attachedRuntime({
    modelId,
    modelFamily: opts.modelId,
    llamaUrl,
    modelPath: opts.modelPath,
    port: parsed.port || port,
    shardRole: "leader",
    parallelSlots: liveParallel,
    contextN: perSlotContextTokens(liveTotal, liveParallel),
    pid: match.pid,
  });
}

export async function tryAttachFullRuntime(opts: {
  modelPath: string;
  modelId: string;
  ctx: number;
  parallelSlots: number;
  host?: string;
  port?: number;
}): Promise<ManagedRuntime | null> {
  if (!keepLlamaEnabled()) return null;

  const host = opts.host || process.env.LLAMA_HOST || "127.0.0.1";
  const port = opts.port || Number(process.env.LLAMA_PORT || 8080) || 8080;
  const procs = listLlamaServerProcs();
  const match = procs.find((p) => {
    const a = parseLlamaArgs(p.args);
    return a.port === port || a.modelPath === opts.modelPath;
  });
  if (!match) return null;

  const parsed = parseLlamaArgs(match.args);
  const reasons: string[] = [];
  if (parsed.modelPath !== opts.modelPath) {
    reasons.push(`model mismatch`);
  }
  if (parsed.rpcPeers) {
    reasons.push(`still has --rpc (sharded) - not a full runtime`);
  }
  if (
    parsed.ctx != null &&
    parsed.ctx !== opts.ctx &&
    parsed.ctx !== opts.ctx * opts.parallelSlots
  ) {
    reasons.push(`ctx mismatch`);
  }
  if (reasons.length) {
    console.warn(
      `[llama] kept full-candidate pid ${match.pid} incompatible - ${reasons.join("; ")} · killing`,
    );
    killProcessTree(match.pid, "SIGTERM");
    killProcessTree(match.pid, "SIGKILL");
    await Bun.sleep(800);
    return null;
  }

  const llamaUrl = `http://${host}:${parsed.port || port}`;
  if (!(await llamaHttpReady(llamaUrl, opts.modelPath))) {
    killProcessTree(match.pid, "SIGTERM");
    killProcessTree(match.pid, "SIGKILL");
    await Bun.sleep(800);
    return null;
  }

  const liveParallel = parsed.parallel ?? 1;
  const liveTotal = parsed.ctx ?? opts.ctx;
  console.log(
    `[llama] MANTHAN_KEEP_LLAMA=1 - attached to existing full llama pid ${match.pid} at ${llamaUrl}`,
  );
  writeLeaderState({
    role: "full",
    pid: match.pid,
    port: parsed.port || port,
    modelPath: opts.modelPath,
    modelId: opts.modelId,
    ctx: liveTotal,
    parallelSlots: liveParallel,
    updatedAt: new Date().toISOString(),
  });
  return attachedRuntime({
    modelId: opts.modelId,
    modelFamily: opts.modelId,
    llamaUrl,
    modelPath: opts.modelPath,
    port: parsed.port || port,
    shardRole: "full",
    parallelSlots: liveParallel,
    contextN: perSlotContextTokens(liveTotal, liveParallel),
    pid: match.pid,
  });
}

/** Reuse an already-listening ggml-rpc-server (helper) when keep is on. */
export function tryAttachHelperGgml(opts: {
  modelId: string;
  preferredPort?: number;
}): { pid: number; port: number } | null {
  if (!keepLlamaEnabled()) return null;
  const state = readHelperState();
  const procs = listGgmlRpcProcs();
  if (procs.length === 0) return null;

  const wantPort = opts.preferredPort || state?.ggmlPort;
  const match =
    (wantPort
      ? procs.find((p) => p.args.includes(`--port`) && p.args.includes(String(wantPort)))
      : null) || procs[0];
  if (!match) return null;

  const portStr = flagValue(match.args, "--port");
  const port = Number(portStr || wantPort || 0);
  if (!port) return null;

  console.log(
    `[llama] MANTHAN_KEEP_LLAMA=1 - reusing ggml-rpc-server pid ${match.pid} :${port}`,
  );
  writeHelperState({
    role: "helper",
    pid: match.pid,
    ggmlPort: port,
    modelId: shardedModelId(opts.modelId),
    updatedAt: new Date().toISOString(),
  });
  return { pid: match.pid, port };
}
