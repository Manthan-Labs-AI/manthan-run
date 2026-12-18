/**
 * `manthan remote`: Manthan Remote M1, the local bridge (14 Dec 2026).
 *
 *   manthan remote [serve] [--port N] [--opencode-driver serve|acp] [--experimental-claude]
 *                          [--model ID] [--yes] [--no-here] [--local-only]
 *   manthan remote status
 *   manthan remote stop
 *   manthan remote projects [list | add <folder> | remove <id|folder> | trust <folder>]
 *   manthan remote pair                      (M2) pair a phone: shows a code, confirm the six digits here
 *   manthan remote devices [list | revoke <id>]
 *
 * Off unless the Mac's owner runs it (foreground; Ctrl+C stops every session it started). The bridge listens
 * on 127.0.0.1 only, and there is no option to change that. Phone access (M2) is an outbound, end-to-end
 * encrypted connection to the Manthan API (/remote/host, scripts/remote/relay-host.ts): Manthan forwards
 * ciphertext between this Mac and phones its owner paired here; it never sees prompts, output or code.
 * It needs a connected Mac (`manthan connect`, then `manthan run` once so the Mac is in Fleet under its
 * owner) and org.remote.control; --local-only keeps M1's local-only behaviour.
 *
 * Credentials: none new. Agent sessions use the member API key `manthan connect` saved, exactly as
 * `manthan launch` does (one unified key, rights governed by RBAC). The bridge's random bearer token is a
 * local session secret for the loopback page, not a Manthan credential; it changes every start.
 *
 * Claude Code is EXPERIMENTAL (commercial terms under review): off unless MANTHAN_REMOTE_CLAUDE=1 or
 * --experimental-claude.
 */

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { DEFAULT_API_HOST } from "../apps/agent/src/connect/defaults";
import { LaunchError, resolveClient, type LaunchClient, type RemoteLaunchInfo } from "./manthan-launch";
import { startBridge, type OpenCodeDriverKind } from "./remote/bridge";
import { describeDevice, readDevices, writeDevices } from "./remote/relay-host";
import type { RemoteBackend } from "./remote/agents";
import { BRIDGE_HOST } from "./remote/policy";
import { randomToken, sleep } from "./remote/proc";
import { hookToken, mergeProjects, projectFor, projectTrust, readPrivateJson, readPrivateText, readProjects, remotePaths, repoAgentConfigNotice, removeFiles, trustProject, untrustProject, writeProjects, type RemoteProject } from "./remote/state";
import { obj, str } from "./remote/types";

export type RemoteArgs =
  | { action: "serve"; port?: number; opencodeDriver: OpenCodeDriverKind; experimentalClaude: boolean; model?: string; yes: boolean; here: boolean; localOnly?: boolean; noHistory?: boolean }
  | { action: "pair" }
  | { action: "devices"; sub: "list" | "revoke"; target?: string }
  | { action: "status" }
  | { action: "stop" }
  | { action: "projects"; sub: "list" | "add" | "remove" | "trust"; target?: string }
  | { action: "permission-mcp" }
  | { action: "help" };

export const REMOTE_USAGE = `Use: manthan remote [serve] [--port <n>] [--opencode-driver serve|acp] [--experimental-claude] [--model <id>] [--yes] [--no-here] [--local-only] [--no-history]
     manthan remote status | stop
     manthan remote projects [list | add <folder> | remove <id|folder> | trust <folder>]
     manthan remote pair
     manthan remote devices [list | revoke <id>]`;

export class RemoteError extends Error {
  constructor(message: string, readonly exitCode = 2) {
    super(message);
    this.name = "RemoteError";
  }
}

const BIND_FLAGS = /^(--host|--bind|--listen|--address|--addr|--public|--lan|--expose|--tunnel|--relay)(=|$)/;

export function parseRemoteArgs(argv: string[]): RemoteArgs {
  const head = argv[0];
  if (head === "help" || head === "--help" || head === "-h") return { action: "help" };
  if (head === "permission-mcp") return { action: "permission-mcp" };
  if (head === "status" || head === "stop") {
    if (argv.length > 1) throw new RemoteError(`Unknown argument "${argv[1]}". ${REMOTE_USAGE}`);
    return { action: head };
  }
  if (head === "pair") {
    if (argv.length > 1) throw new RemoteError(`Unknown argument "${argv[1]}". ${REMOTE_USAGE}`);
    return { action: "pair" };
  }
  if (head === "devices") {
    const sub = argv[1] ?? "list";
    if (sub === "list" && argv.length <= 2) return { action: "devices", sub };
    if (sub === "revoke" && argv[2] && argv.length === 3) return { action: "devices", sub, target: argv[2] };
    throw new RemoteError(REMOTE_USAGE);
  }
  if (head === "projects") {
    const sub = argv[1] ?? "list";
    if (sub === "list" && argv.length <= 2) return { action: "projects", sub };
    if ((sub === "add" || sub === "remove" || sub === "trust") && argv[2] && argv.length === 3) return { action: "projects", sub, target: argv[2] };
    throw new RemoteError(REMOTE_USAGE);
  }
  const rest = head === "serve" ? argv.slice(1) : argv;
  const out: Extract<RemoteArgs, { action: "serve" }> = { action: "serve", opencodeDriver: "serve", experimentalClaude: false, yes: false, here: true };
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i]!;
    if (BIND_FLAGS.test(a)) {
      throw new RemoteError(`Manthan Remote only listens on ${BRIDGE_HOST} (this Mac). There is no option to open it to a network.`);
    }
    if (a === "--port") {
      const v = Number(rest[++i]);
      if (!Number.isInteger(v) || v < 1024 || v > 65535) throw new RemoteError("--port needs a number from 1024 to 65535.");
      out.port = v;
    } else if (a === "--opencode-driver") {
      const v = rest[++i];
      if (v !== "serve" && v !== "acp") throw new RemoteError("--opencode-driver is serve (default) or acp.");
      out.opencodeDriver = v;
    } else if (a === "--experimental-claude") out.experimentalClaude = true;
    else if (a === "-m" || a === "--model") {
      const v = rest[++i];
      if (!v || v.startsWith("-")) throw new RemoteError(`Missing value after ${a}.`);
      out.model = v;
    } else if (a === "-y" || a === "--yes") out.yes = true;
    else if (a === "--no-here") out.here = false;
    else if (a === "--local-only") out.localOnly = true;
    else if (a === "--no-history") out.noHistory = true;
    else if (/^(--dangerously-skip-permissions|--allow-dangerously-skip-permissions|--permission-mode|--auto|--yolo|--shell)(=|$)/.test(a)) {
      throw new RemoteError(`Manthan Remote never runs agents without asking: "${a}" is not accepted.`);
    } else throw new RemoteError(`Unknown argument "${a}". ${REMOTE_USAGE}`);
  }
  return out;
}

const truthy = (v: string | undefined) => /^(1|true|yes|on)$/i.test((v || "").trim());

export function claudeRemoteEnabled(args: { experimentalClaude: boolean }, env: NodeJS.ProcessEnv = process.env): boolean {
  return args.experimentalClaude || truthy(env.MANTHAN_REMOTE_CLAUDE);
}

/** argv that runs this CLI again: the compiled binary itself, or bun with this source tree. */
export function selfCommand(): string[] {
  const compiled = import.meta.path.includes("$bunfs");
  return compiled ? [process.execPath] : [process.execPath, join(import.meta.dir, "manthan-node.ts")];
}

/** The MCP permission server argv the Claude Code driver gives Claude Code. */
export function permServerArgv(): string[] {
  return [...selfCommand(), "remote", "permission-mcp"];
}

// ------------------------------------------------------------------------------------------------
// The running bridge, as its owner's other commands see it (files are 0600 in the data folder).
// ------------------------------------------------------------------------------------------------

export type RunningBridge = { url: string; port: number; pid: number; token: string; claude: boolean; opencodeDriver: string; hookWaitSec: number };

export function readRunningBridge(stateDir: string): RunningBridge | null {
  const paths = remotePaths(stateDir);
  const j = readPrivateJson(paths.bridge);
  const token = readPrivateText(paths.token);
  if (!j || !token) return null;
  const url = str(j.url) ?? "";
  if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(url)) return null;
  const pid = Number(j.pid);
  try {
    process.kill(pid, 0);
  } catch {
    return null; // stale files of a bridge that is gone
  }
  return { url, port: Number(j.port), pid, token, claude: j.claude === true, opencodeDriver: str(j.opencodeDriver) ?? "serve", hookWaitSec: Number(j.hookWaitSec) || 120 };
}

async function bridgeControl(b: RunningBridge, method: "GET" | "POST", path: string, body?: Record<string, unknown>): Promise<Record<string, unknown>> {
  const r = await fetch(`${b.url}${path}`, {
    method,
    headers: { authorization: `Bearer ${b.token}`, "content-type": "application/json" },
    body: method === "POST" ? JSON.stringify(body ?? {}) : undefined,
    signal: AbortSignal.timeout(10_000),
  });
  const j = obj(await r.json().catch(() => null));
  if (!r.ok) throw new RemoteError(str(j.error) ?? `Manthan Remote answered ${r.status}.`);
  return j;
}

/** The API origin the relay lives on: the saved connection's own origin (one key, one host). */
export function remoteRelayOrigin(apiOrigin: string, env: NodeJS.ProcessEnv = process.env): string {
  // Test seam (NODE_ENV=test only; dropped from the release binary, apps/agent/src/test-seams.ts): in the
  // local end-to-end test the agents' inference goes to a mock model while the relay is a local API.
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const o = env.NODE_ENV === "test" ? (env.MANTHAN_TEST_REMOTE_RELAY_ORIGIN || "").trim() : "";
    if (o) return o.replace(/\/+$/, "");
  }
  return apiOrigin;
}

/**
 * The phone app a phone opens to pair (16 Dec 2026: its own origin, the API host's "remote." sibling, never the
 * console): the Manthan Cloud default only. The code stays in the fragment, which a browser never sends to a server;
 * the workspace id (not a secret) goes in the query so the sign-in picks the right workspace.
 */
export function remotePairLink(apiOrigin: string, enterpriseId: string | undefined, code: string): string | null {
  if (apiOrigin !== `https://${DEFAULT_API_HOST}` || !DEFAULT_API_HOST.startsWith("api.")) return null;
  const remoteHost = `remote.${DEFAULT_API_HOST.slice("api.".length)}`;
  return `https://${remoteHost}/${enterpriseId ? `?ent=${encodeURIComponent(enterpriseId)}` : ""}#pair=${encodeURIComponent(code)}`;
}

async function bridgeRpc(b: RunningBridge, method: string, params?: Record<string, unknown>): Promise<unknown> {
  const r = await fetch(`${b.url}/rpc`, { method: "POST", headers: { authorization: `Bearer ${b.token}`, "content-type": "application/json" }, body: JSON.stringify({ id: 1, method, params }), signal: AbortSignal.timeout(5000) });
  const j = obj(await r.json());
  if (j.error !== undefined) throw new RemoteError(String(j.error));
  return j.result;
}

/** For `manthan launch <client> --remote`: how to join the running bridge. */
export function remoteLaunchInfo(stateDir: string, client: LaunchClient): RemoteLaunchInfo {
  const b = readRunningBridge(stateDir);
  if (!b) throw new LaunchError("Manthan Remote is not running on this Mac. Start it with `manthan remote` in another terminal, then run this again.");
  const paths = remotePaths(stateDir);
  const info: RemoteLaunchInfo = { model: "", folderTrust: (folder) => launchFolderTrust(paths, folder) };
  const oc = readPrivateJson(paths.opencodeServer);
  if (client === "opencode" && oc && /^http:\/\/127\.0\.0\.1:\d+$/.test(str(oc.url) ?? "") && str(oc.password)) {
    info.opencode = { url: str(oc.url)!, password: str(oc.password)! };
    info.model = str(oc.model) ?? "";
  }
  if (client === "claude" && b.claude) {
    const tag = randomToken(12);
    info.claude = { hookUrl: `${b.url}/hook/claude/${tag}`, hookToken: hookToken(b.token, tag), waitSec: b.hookWaitSec };
  }
  return info;
}

/**
 * `manthan launch <client> --remote` in `folder`: the phone-started session's trust rule (bridge.ts session/new). A
 * folder with no agent settings of its own passes; one with settings passes only when trusted with the same content.
 */
export function launchFolderTrust(paths: ReturnType<typeof remotePaths>, folder: string): { ok: true; notice?: string } | { ok: false; error: string } {
  let p: RemoteProject;
  try {
    p = projectFor(folder);
  } catch (e) {
    return { ok: false, error: `Cannot check this folder for agent settings (${e instanceof Error ? e.message : String(e)}). Nothing was started.` };
  }
  const t = projectTrust(paths, p);
  const notice = repoAgentConfigNotice(p, t);
  if (t.state === "clean") return { ok: true };
  if (t.state === "trusted") return { ok: true, ...(notice ? { notice } : {}) };
  return { ok: false, error: `${(notice ?? "").replace(/^\[manthan\] /, "").replace("remote sessions there are refused", "--remote is refused there")} Nothing was started.` };
}

// ------------------------------------------------------------------------------------------------
// The command
// ------------------------------------------------------------------------------------------------

export type RemoteDeps = {
  stateDir: string;
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  log?: (line: string) => void;
  /** The saved key, its model list and the chosen model (same rules as `manthan launch`). */
  loadBackend: (args: { model?: string; yes: boolean }) => Promise<RemoteBackend>;
  /** Resolves when the owner stops the bridge (default: Ctrl+C or SIGTERM). */
  waitForStop?: () => Promise<void>;
  /** Phone access settings for a connected Mac (relay origin, machine id, install identity), or null. */
  relayFor?: (backend: RemoteBackend) => RelaySettings | null;
  /** Asks the owner a yes/no question in this terminal (pairing). */
  ask?: (question: string) => Promise<string>;
  /** For the pairing link: the phone app's origin is derived from it (production only). */
  pairLinkInfo?: () => { apiOrigin: string; enterpriseId?: string } | null;
};

export type RelaySettings = { origin: string; machineId: string; install: { installId: string; secret: string } };

function waitForSignal(): Promise<void> {
  return new Promise((r) => {
    const done = () => r();
    process.once("SIGINT", done);
    process.once("SIGTERM", done);
    process.once("SIGHUP", done);
  });
}

export async function cmdRemote(args: RemoteArgs, deps: RemoteDeps): Promise<number> {
  const log = deps.log ?? ((l: string) => console.log(l));
  const env = deps.env ?? process.env;
  const paths = remotePaths(deps.stateDir);
  switch (args.action) {
    case "help":
      log(REMOTE_USAGE);
      return 0;
    case "permission-mcp": {
      const { runPermissionMcpServer } = await import("./remote/perm-mcp");
      await runPermissionMcpServer();
      return 0;
    }
    case "projects": {
      const list = readProjects(paths);
      if (args.sub === "list") {
        if (!list.length) log("[manthan] No Manthan Remote projects saved. `manthan remote projects add <folder>` adds one; `manthan remote` also offers the folder it runs in.");
        for (const p of list) {
          const t = projectTrust(paths, p);
          log(`  ${p.id}  ${p.label}  ${p.path}${t.state === "untrusted" ? "  (own agent settings, not trusted: remote sessions refused)" : t.state === "trusted" ? "  (own agent settings, trusted)" : ""}`);
        }
        return 0;
      }
      if (args.sub === "trust") {
        let p: RemoteProject;
        try {
          p = projectFor(resolve(deps.cwd ?? process.cwd(), args.target!));
        } catch {
          throw new RemoteError(`${args.target} is not a folder on this Mac.`);
        }
        const r = trustProject(paths, p);
        if (!r.ok) throw new RemoteError(`${p.path} ${r.error}. Remote sessions there stay refused.`);
        if (!r.files.length) {
          log(`[manthan] ${p.path} has no agent settings of its own; remote sessions need no trust there.`);
          return 0;
        }
        log(`[manthan] Trusted the agent settings in ${p.path}:`);
        for (const f of r.files.slice(0, 50)) log(`  ${f}`);
        if (r.files.length > 50) log(`  ... and ${r.files.length - 50} more`);
        log("[manthan] Remote sessions there follow these files (they can pre-approve tools or run code). If any of them changes, remote sessions are refused again until you trust the folder again.");
        if (!list.some((x) => x.id === p.id)) log(`[manthan] The folder is not in your Remote projects yet: \`manthan remote projects add ${JSON.stringify(p.path)}\` adds it.`);
        return 0;
      }
      if (args.sub === "add") {
        let p: RemoteProject;
        try {
          p = projectFor(resolve(deps.cwd ?? process.cwd(), args.target!));
        } catch {
          throw new RemoteError(`${args.target} is not a folder on this Mac.`);
        }
        writeProjects(paths, mergeProjects(list, [p]));
        log(`[manthan] Added ${p.path} (${p.id}). Remote sessions can start in it while \`manthan remote\` runs.`);
        const notice = repoAgentConfigNotice(p, projectTrust(paths, p));
        if (notice) log(notice);
        return 0;
      }
      let target = args.target!;
      try {
        if (existsSync(target)) target = projectFor(target).id;
      } catch {
        /* an id */
      }
      const kept = list.filter((p) => p.id !== target);
      if (kept.length === list.length) throw new RemoteError(`No saved project ${args.target}.`);
      writeProjects(paths, kept);
      for (const p of list) if (p.id === target) untrustProject(paths, p.path);
      log(`[manthan] Removed ${args.target}.`);
      return 0;
    }
    case "status": {
      const b = readRunningBridge(deps.stateDir);
      if (!b) {
        log("[manthan] Manthan Remote is not running on this Mac.");
        return 1;
      }
      const info = obj(await bridgeRpc(b, "machine/info"));
      const sessions = (await bridgeRpc(b, "session/list")) as unknown[];
      const agents = obj(info.agents);
      const oc = obj(agents.opencode);
      const cl = obj(agents.claude);
      log(`[manthan] Manthan Remote is running (pid ${b.pid}) at ${b.url}, on this Mac only. Model ${String(info.model)}.`);
      log(`[manthan]   OpenCode ${oc.version ?? "not installed"} via ${String(oc.driver)}${oc.usable ? "" : ` (not usable: ${String(oc.reason)})`}`);
      log(`[manthan]   Claude Code ${cl.version ?? "not installed"}${cl.enabled ? " (experimental, on)" : " (experimental, off)"}`);
      log(`[manthan]   ${sessions.length} session(s), ${String(info.liveAgentProcesses)} of ${String(info.maxAgentProcesses)} agent processes`);
      return 0;
    }
    case "stop": {
      const b = readRunningBridge(deps.stateDir);
      if (!b) {
        log("[manthan] Manthan Remote is not running on this Mac.");
        removeFiles(paths.token, paths.bridge, paths.opencodeServer);
        return 0;
      }
      // Only a process that answers with our token is ours to stop (a reused pid is left alone).
      await bridgeRpc(b, "machine/info");
      process.kill(b.pid, "SIGTERM");
      for (let i = 0; i < 100 && readRunningBridge(deps.stateDir); i++) await sleep(100);
      log("[manthan] Manthan Remote stopped.");
      return 0;
    }
    case "pair":
      return pairCommand(deps, log);
    case "devices": {
      const b = readRunningBridge(deps.stateDir);
      const file = join(paths.dir, "devices.json");
      if (args.sub === "list") {
        const list = readDevices(file);
        if (!list.length) log("[manthan] No phone is paired with this Mac. `manthan remote pair` pairs one (while `manthan remote` runs).");
        for (const d of list) log(`  ${describeDevice(d)}`);
        return 0;
      }
      // Revoke: through the running bridge (also ends that phone's open connections), else in the file.
      if (b) {
        const r = await bridgeControl(b, "POST", `/control/devices/${encodeURIComponent(args.target!)}/revoke`).catch(() => ({ revoked: false }));
        if (r.revoked === true) {
          log(`[manthan] Revoked ${args.target}: it can no longer reach this Mac.`);
          return 0;
        }
      }
      const list = readDevices(file);
      const kept = list.filter((d) => d.deviceId !== args.target);
      if (kept.length === list.length) throw new RemoteError(`No paired device ${args.target}.`);
      writeDevices(file, kept);
      log(`[manthan] Revoked ${args.target}: it can no longer reach this Mac.`);
      return 0;
    }
    case "serve":
      break;
  }

  const running = readRunningBridge(deps.stateDir);
  if (running) throw new RemoteError(`Manthan Remote is already running at ${running.url} (pid ${running.pid}). \`manthan remote stop\` stops it.`);
  const here = args.here ? [projectFor(deps.cwd ?? process.cwd())] : [];
  const projects = mergeProjects(here, readProjects(paths));
  if (!projects.length) throw new RemoteError("No project to offer: run `manthan remote` in a project folder, or add one with `manthan remote projects add <folder>`.");
  const backend = await deps.loadBackend({ model: args.model, yes: args.yes });
  const claudeEnabled = claudeRemoteEnabled(args, env);
  const relaySettings = args.localOnly ? null : (deps.relayFor?.(backend) ?? null);
  const bridge = await startBridge({
    stateDir: deps.stateDir,
    port: args.port,
    backend,
    projects,
    agentBaseEnv: { ...env },
    exes: { opencode: resolveClient("opencode"), claude: claudeEnabled ? resolveClient("claude") : null },
    opencodeDriver: args.opencodeDriver,
    claudeEnabled,
    permServerArgv: permServerArgv(),
    env,
    relay: relaySettings ? { ...relaySettings, apiKey: backend.apiKey, notify: log } : undefined,
    history: !args.noHistory,
  });
  log(`[manthan] Manthan Remote is on, on this Mac only. Open this link in a browser on this Mac:`);
  log(`  ${bridge.url}/#token=${bridge.token}`);
  log(`[manthan] The link changes every start. Anyone with it on this Mac can drive these sessions. Ctrl+C stops every session it started.`);
  log(`[manthan] Model ${backend.model.id}. Projects: ${projects.map((p) => `${p.label} (${p.path})`).join(", ")}`);
  for (const p of projects) {
    const notice = repoAgentConfigNotice(p, projectTrust(paths, p));
    if (notice) log(notice);
  }
  log(`[manthan] Terminal sessions: \`manthan launch opencode --remote\`${claudeEnabled ? "; Claude Code (experimental): `manthan launch claude --remote`" : ""}`);
  if (bridge.relay) {
    const n = bridge.relay.devices().length;
    log(`[manthan] Phone access: ${n ? `${n} paired phone(s); connecting to Manthan (end-to-end encrypted)` : "no phone paired yet. Run `manthan remote pair` in another terminal"}. --local-only turns it off.`);
  } else log("[manthan] Phone access: off (local only).");
  await (deps.waitForStop ?? waitForSignal)();
  log("[manthan] Stopping Manthan Remote...");
  await bridge.stop();
  return 0;
}

/**
 * `manthan remote pair`: asks the running bridge for a single-use code, shows it, waits for a phone to join,
 * shows the six digits the phone shows too, and pins the phone only when the owner types y here.
 */
async function pairCommand(deps: RemoteDeps, log: (l: string) => void): Promise<number> {
  const b = readRunningBridge(deps.stateDir);
  if (!b) throw new RemoteError("Manthan Remote is not running on this Mac. Start it with `manthan remote` in another terminal, then run `manthan remote pair`.");
  const opened = await bridgeControl(b, "POST", "/control/pair");
  const code = str(opened.code) ?? "";
  const pairingId = str(opened.pairingId) ?? "";
  const info = deps.pairLinkInfo?.() ?? null;
  const link = info ? remotePairLink(info.apiOrigin, info.enterpriseId, code) : null;
  log("[manthan] Pair a phone with this Mac. On the phone, open Manthan Remote, sign in and enter this code:");
  log(`  ${code}`);
  if (link) log(`[manthan] Or open this link on the phone (same code): ${link}`);
  log("[manthan] The code works once, for 5 minutes. Only show it to your own phone.");
  const ask = deps.ask ?? defaultAsk;
  for (;;) {
    await sleep(500);
    const st: Record<string, unknown> = await bridgeControl(b, "GET", `/control/pair/${pairingId}`).catch((e: unknown) => ({ state: "failed", reason: e instanceof Error ? e.message : "error" }));
    if (st.state === "waiting") continue;
    if (st.state === "failed") {
      log(`[manthan] Pairing failed: ${(str(st.reason) ?? "unknown").replace(/\.$/, "")}. Nothing was paired.`);
      return 1;
    }
    if (st.state === "confirm") {
      log(`[manthan] "${str(st.label)}" wants to pair. The phone shows the code ${str(st.sas)}.`);
      const a = (await ask(`[manthan] Does the phone show ${str(st.sas)}, and is it yours? Pair it? [y/N] `)).trim().toLowerCase();
      const done = await bridgeControl(b, "POST", `/control/pair/${pairingId}/confirm`, { accept: a === "y" || a === "yes" });
      if (done.state === "paired") {
        log(`[manthan] Paired ${str(done.label)} (${str(done.deviceId)}). It can now control this Mac while \`manthan remote\` runs. \`manthan remote devices revoke ${str(done.deviceId)}\` removes it.`);
        return 0;
      }
      log(`[manthan] Not paired${done.reason ? `: ${str(done.reason)}` : ""}.`);
      return 1;
    }
    if (st.state === "paired") return 0;
  }
}

function defaultAsk(question: string): Promise<string> {
  return new Promise((resolve) => {
    process.stdout.write(question);
    let buf = "";
    const onData = (d: Buffer) => {
      buf += d.toString("utf8");
      const i = buf.indexOf("\n");
      if (i >= 0) {
        process.stdin.off("data", onData);
        process.stdin.pause();
        resolve(buf.slice(0, i));
      }
    };
    process.stdin.on("data", onData);
    process.stdin.resume();
  });
}
