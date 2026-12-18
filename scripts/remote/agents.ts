/**
 * The agents Manthan Remote drives, configured exactly as `manthan launch` configures them
 * (scripts/manthan-launch.ts claudeEnv / openCodeConfig): same provider, same key handling (the key
 * only in the child's environment), same model ids. Nothing of the person's is written.
 */

import { spawnSync } from "node:child_process";
import {
  claudeEnv,
  OPENCODE_CONFIG_ENV,
  OPENCODE_KEY_ENV,
  openCodeConfig,
  openCodeConfigV2,
  type LaunchModel,
} from "../manthan-launch";

/** The Manthan models the bridge's sessions use: the saved key's list and the chosen model. */
export type RemoteBackend = { apiBase: string; apiKey: string; model: LaunchModel; models: LaunchModel[]; enterpriseId?: string };

/**
 * OpenCode versions whose native server routes and events the serve driver was verified against
 * (M0, 14 Dec 2026). Other versions are refused for the serve driver (the API is labelled
 * experimental and its paths changed between releases); the ACP driver checks its protocol version
 * instead. Escape hatch for a person who accepts the risk: MANTHAN_REMOTE_OPENCODE_ANY_VERSION=1.
 */
export const OPENCODE_SERVE_PINNED: readonly string[] = ["2.4.3"];
/** The Claude Code version the experimental driver was verified against (reported, not enforced). */
export const CLAUDE_VERIFIED = "2.1.346";

export function parseVersion(output: string): string | null {
  // "opencode v2.4.3", "2.1.346 (Claude Code)": the first x.y.z, also right after a "v".
  return output.match(/(?:^|[^\d.])(\d+\.\d+\.\d+)(?![\d.])/)?.[1] ?? null;
}

export function readVersion(exe: string, env?: Record<string, string | undefined>): string | null {
  try {
    const r = spawnSync(exe, ["--version"], { encoding: "utf8", timeout: 15_000, env: env as NodeJS.ProcessEnv | undefined });
    return r.status === 0 ? parseVersion(String(r.stdout || "")) : null;
  } catch {
    return null;
  }
}

export function openCodeServeSupported(version: string | null, env: NodeJS.ProcessEnv = process.env): boolean {
  if (/^(1|true|yes|on)$/i.test((env.MANTHAN_REMOTE_OPENCODE_ANY_VERSION || "").trim())) return !!version && version.startsWith("2.");
  return !!version && OPENCODE_SERVE_PINNED.includes(version);
}

/**
 * OpenCode 2 configuration for bridge sessions: the launcher's provider block, plus permission rules
 * that make edits and shell commands ask, so every one reaches the person (remote approval is the point
 * of a remote session). Inline config for the bridge's own processes only; no file is written.
 */
export function remoteOpenCodeConfig(b: RemoteBackend): Record<string, unknown> {
  const c = openCodeConfigV2(openCodeConfig({ apiBase: b.apiBase, models: b.models, start: b.model, enterpriseId: b.enterpriseId }));
  return { ...c, permission: { edit: "ask", bash: "ask", write: "ask" } };
}

export function remoteOpenCodeEnv(b: RemoteBackend, base: Record<string, string | undefined>): Record<string, string | undefined> {
  return { ...base, [OPENCODE_CONFIG_ENV]: JSON.stringify(remoteOpenCodeConfig(b)), [OPENCODE_KEY_ENV]: b.apiKey };
}

export function remoteClaudeEnv(b: RemoteBackend, base: Record<string, string | undefined>): Record<string, string | undefined> {
  return { ...base, ...claudeEnv({ apiBase: b.apiBase, apiKey: b.apiKey, model: b.model, enterpriseId: b.enterpriseId }) };
}
