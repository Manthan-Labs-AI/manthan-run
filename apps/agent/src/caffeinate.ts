/**
 * On macOS, re-exec under `caffeinate -dims` so the laptop stays awake
 * during long model downloads / RPC weight loads / inference.
 *
 * Opt out: NO_CAFFEINATE=1
 */
import { spawnSync } from "node:child_process";
import { sweepInferPoolInference } from "../../../shared/process-kill";
import { reapRecordedEngines } from "./engine-process";
import { isLocalMode, localServerStatePath, testEngineUrl } from "./run-mode";

/** How long the wrapper waits for the inner agent's own shutdown before it kills what is left. */
const INNER_SHUTDOWN_GRACE_MS = 10_000;
/** After SIGTERM to the leftovers, how long before SIGKILL. */
const LEFTOVER_KILL_GRACE_MS = 2_000;

let wrapperActive = false;

/**
 * True in the outer process once it has re-exec'd under caffeinate. That process runs no engine,
 * server or socket: it only forwards signals to the inner agent and waits for it. The agent's own
 * signal handler must not run here (it would exit before the inner agent was told to stop).
 */
export function isCaffeinateWrapper(): boolean {
  return wrapperActive;
}

/**
 * Every live descendant of `pid`, found by parent pid. Best effort only: with no `pgrep` (or a
 * sandbox that refuses it) this is empty, and the engine is still stopped from its record.
 */
function descendantPids(pid: number): number[] {
  const out: number[] = [];
  let stdout = "";
  try {
    stdout = spawnSync("pgrep", ["-P", String(pid)], { encoding: "utf8" }).stdout || "";
  } catch {
    return out;
  }
  for (const line of stdout.trim().split("\n")) {
    const kid = Number(line.trim());
    if (kid > 1) out.push(kid, ...descendantPids(kid));
  }
  return out;
}

function alive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function signal(pid: number, sig: NodeJS.Signals): void {
  try {
    process.kill(pid, sig);
  } catch {
    // already gone
  }
}

/**
 * The inner agent `agentPid` is gone and may not have cleaned up (it was killed): stop the engine
 * it recorded and, in local mode, remove the server state file it wrote. Neither needs `ps`.
 */
async function cleanUpAfterInnerAgent(agentPid: number): Promise<void> {
  await reapRecordedEngines(agentPid, { graceMs: LEFTOVER_KILL_GRACE_MS });
  if (!isLocalMode()) return;
  try {
    const { removeLocalServerState } = await import("./local-server");
    removeLocalServerState(localServerStatePath(), agentPid);
  } catch {
    // ignore
  }
}

async function waitUntilGone(pids: number[], ms: number): Promise<void> {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline && pids.some(alive)) await Bun.sleep(50);
}

export async function keepMacAwake(): Promise<void> {
  if (process.platform !== "darwin") return;
  if (process.env.INFER_POOL_CAFFEINATED === "1") return;
  if (process.env.NO_CAFFEINATE === "1") return;

  const bin = Bun.which("caffeinate");
  if (!bin) {
    console.warn(
      "[agent] caffeinate not found - Mac may sleep during long RPC loads",
    );
    return;
  }

  console.log(
    "[agent] keeping Mac awake (caffeinate -dims); set NO_CAFFEINATE=1 to disable",
  );

  // Bun --compile puts `/$bunfs/root/…` in argv[1]. Re-passing that makes the
  // child CLI treat it as a command ("Unknown command /$bunfs/…").
  const reexecArgs = process.argv
    .slice(1)
    .filter((a) => !a.startsWith("/$bunfs/") && !a.includes("/$bunfs/"));

  const child = Bun.spawn(
    [bin, "-dims", "--", process.execPath, ...reexecArgs],
    {
      stdout: "inherit",
      stderr: "inherit",
      stdin: "inherit",
      env: {
        ...process.env,
        INFER_POOL_CAFFEINATED: "1",
        // Outer process already ran sudo purge (or skipped) - don't prompt again.
        INFER_POOL_PURGED: process.env.INFER_POOL_PURGED || "1",
      },
    },
  );

  wrapperActive = true;

  // macOS `caffeinate -- <utility>` execs the utility in its own pid and forks a helper that holds
  // the power assertion and exits with its parent. So child.pid is the inner agent (the process
  // that serves and owns the engine), and caffeinate is its child. The agent's own SIGINT/SIGTERM
  // handler was registered in this process before the re-exec; it would exit here first and the
  // inner agent would never hear the signal. In this process the wrapper is the only handler.
  process.removeAllListeners("SIGINT");
  process.removeAllListeners("SIGTERM");

  let shuttingDown = false;
  const forward = async (sig: NodeJS.Signals, exitCode: number): Promise<void> => {
    if (shuttingDown) return;
    shuttingDown = true;
    const pid = child.pid;
    if (pid && pid > 1) {
      // Remember the tree now: once the agent exits its children are re-parented away from it.
      const tree = descendantPids(pid);
      // 1. The inner agent first, so its own shutdown runs (server stop, state file, hooks, engine).
      signal(pid, sig);
      await Promise.race([child.exited, Bun.sleep(INNER_SHUTDOWN_GRACE_MS)]);
      // 2. Whatever is still there (the agent past its grace, caffeinate, an orphaned engine).
      const left = [pid, ...tree, ...descendantPids(pid)].filter(
        (p, i, all) => p > 1 && all.indexOf(p) === i && alive(p),
      );
      for (const p of left) signal(p, "SIGTERM");
      await waitUntilGone(left, LEFTOVER_KILL_GRACE_MS);
      for (const p of left) if (alive(p)) signal(p, "SIGKILL");
      // 3. The engine the inner agent recorded, by pid and process group, when the agent could not
      //    stop it itself (killed past its grace). Needs no process listing.
      await cleanUpAfterInnerAgent(pid);
    }
    // Local test seam: the stand-in engine is not ours, and the sweep is machine-wide.
    if (!testEngineUrl()) {
      sweepInferPoolInference({ signal: "SIGTERM" });
      sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
    }
    process.exit(exitCode);
  };
  process.on("SIGINT", () => void forward("SIGINT", 130));
  process.on("SIGTERM", () => void forward("SIGTERM", 143));

  const code = await child.exited;
  // A signal is being forwarded: forward() finishes the cleanup and exits.
  if (shuttingDown) await new Promise<never>(() => {});
  // The inner agent ended without a forwarded signal (it crashed, or something killed it): an
  // engine it recorded and did not stop would be orphaned, so stop it here.
  if (child.pid && child.pid > 1) await cleanUpAfterInnerAgent(child.pid);
  process.exit(code ?? 1);
}
