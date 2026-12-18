/**
 * What `manthan launch <client> --remote` adds to a terminal session so the bridge sees it and the
 * person can approve from the page. Per launch only: nothing in ~/.claude or ~/.config/opencode is
 * written or changed.
 *
 * - OpenCode: `opencode --server <bridge's OpenCode server>` with OPENCODE_SERVER_PASSWORD in the
 *   child's environment, instead of the launcher's default `--standalone` private server.
 * - Claude Code (EXPERIMENTAL): `--permission-mode manual` (pinned, so every edit and command asks) and
 *   `--settings <json>` with documented `http` hooks to the bridge; the hook token is read from the
 *   child's environment (MANTHAN_REMOTE_HOOK_TOKEN), so it is in neither argv nor a file.
 */

export const CLAUDE_HOOK_EVENTS = ["SessionStart", "UserPromptSubmit", "PermissionRequest", "PostToolUse", "Stop", "SessionEnd"] as const;
export const HOOK_TOKEN_ENV = "MANTHAN_REMOTE_HOOK_TOKEN";
export const OPENCODE_SERVER_PASSWORD_ENV = "OPENCODE_SERVER_PASSWORD";
/** The permission mode a remote-enabled Claude Code session is pinned to: every edit and command asks. */
export const CLAUDE_REMOTE_PERMISSION_MODE = "manual";

export function claudeHookSettings(hookUrl: string, permissionWaitSec: number): Record<string, unknown> {
  const hook = (timeout: number) => ({ type: "http", url: hookUrl, timeout, headers: { Authorization: `Bearer $${HOOK_TOKEN_ENV}` }, allowedEnvVars: [HOOK_TOKEN_ENV] });
  const hooks: Record<string, unknown> = {};
  for (const ev of CLAUDE_HOOK_EVENTS) hooks[ev] = [{ matcher: "*", hooks: [hook(ev === "PermissionRequest" ? permissionWaitSec + 15 : 10)] }];
  return { hooks };
}

export function claudeRemoteArgs(hookUrl: string, permissionWaitSec: number, passthrough: string[]): string[] {
  return ["--permission-mode", CLAUDE_REMOTE_PERMISSION_MODE, "--settings", JSON.stringify(claudeHookSettings(hookUrl, permissionWaitSec)), ...passthrough];
}

export function openCodeRemoteArgs(serverUrl: string, passthrough: string[]): string[] {
  return ["--server", serverUrl, ...passthrough];
}
