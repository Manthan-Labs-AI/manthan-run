/**
 * Kill process trees and sweep leftover Manthan llama/rpc/vLLM processes.
 * Used so Ctrl+C does not leave orphaned Metal/RPC/CUDA workers.
 */
import { spawnSync } from "node:child_process";
import { homedir } from "node:os";

/** Kill pid and every descendant (children first). */
export function killProcessTree(
  pid: number,
  sig: NodeJS.Signals | number = "SIGTERM",
): void {
  if (!pid || pid <= 1) return;
  try {
    const kids = spawnSync("pgrep", ["-P", String(pid)], {
      encoding: "utf8",
    });
    for (const line of (kids.stdout || "").trim().split("\n")) {
      const child = Number(line.trim());
      if (child > 1) killProcessTree(child, sig);
    }
  } catch {
    // ignore
  }
  try {
    process.kill(pid, sig);
  } catch {
    // ignore
  }
}

/**
 * Sweep llama-server / ggml-rpc started from ~/.infer-pool/bin (pinned releases)
 * and agent-spawned vLLM OpenAI servers.
 * Safe when caffeinate / bun reparent orphans outside the wrapper tree.
 */
export function sweepInferPoolInference(opts?: {
  signal?: NodeJS.Signals;
  alsoPathLlama?: boolean;
}): void {
  const sig = opts?.signal || "SIGTERM";
  const home = homedir().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  // Match pinned release binaries only (not unrelated brew installs by default).
  const patterns = [
    // Both state folder names (shared/state-dir.ts): a process started through the
    // `~/.infer-pool -> .manthan` symlink left by `manthan migrate` reports either path.
    `${home}/\\.(infer-pool|manthan)/bin/.*/llama-server`,
    `${home}/\\.(infer-pool|manthan)/bin/.*/ggml-rpc-server`,
    `${home}/\\.(infer-pool|manthan)/bin/.*/rpc-server`,
    // vLLM OpenAI entrypoints started by the agent (not nvidia-persistenced).
    "vllm\\.entrypoints\\.openai",
    "vllm serve ",
    // SGLang OpenAI server + scheduler (GPU server default for gpt-oss / Laguna / Qwen3.5).
    "sglang\\.launch_server",
    "sglang::scheduler",
    // MLX weight download. hf_xet keeps writing after Manthan exits on Ctrl+C.
    "snapshot_download",
    "hf_xet",
    "hf-xet",
    "hf_transfer",
  ];
  if (opts?.alsoPathLlama) {
    patterns.push("ggml-rpc-server");
  }
  for (const p of patterns) {
    spawnSync("pkill", [`-${sig === "SIGKILL" ? "9" : "TERM"}`, "-f", p], {
      stdio: "ignore",
    });
  }
}

/** Full shutdown helper for agent wrappers (auto/full/helper/leader). */
export function shutdownAgentChild(childPid: number | undefined): void {
  if (childPid && childPid > 1) {
    killProcessTree(childPid, "SIGTERM");
  }
  sweepInferPoolInference({ signal: "SIGTERM" });
  // Brief grace so Metal/RPC/vLLM can exit cleanly.
  spawnSync("sleep", ["0.4"]);
  if (childPid && childPid > 1) {
    killProcessTree(childPid, "SIGKILL");
  }
  sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
}
