/**
 * Outbound tool-call policy for the Anthropic Messages translator (shared/anthropic-messages.ts).
 *
 * The translator asks this policy about every tool call it is about to hand to the client. The
 * open-source runtime ships the no-op below: nothing is blocked, deferred or rewritten, and the
 * client judges each call itself. A gateway installs its own policy once, at import time, before
 * any translator is constructed (apps/api/src/anthropic-messages.ts does this).
 *
 * Member types are the signatures of the functions a gateway installs. They are written out here
 * so this module imports nothing outside shared/.
 */

/** Largest file body (Write / Edit content) the translator keeps while a call is deferred. */
export const CLAUDE_FILE_BODY_MAX = 262_144;

export interface ClaudeOutboundPolicy {
  /** Text shown to the model when a call was not sent. */
  blockedNotice: (name: string, reason: string) => string;
  /** A reason when the call must not reach the client, else null. */
  isBrokenTool: (
    name: string,
    argsRaw: string,
    allowedToolNames?: Set<string> | null,
    opts?: {
      allowNestedAgent?: boolean;
      repeatedFailures?: Set<string> | null;
      requiredFields?: Map<string, string[]> | null;
      failureHints?: Map<string, string> | null;
      redundantReads?: Set<string> | null;
      fruitlessProbes?: Set<string> | null;
      stuckCall?: { fingerprint: string; detail: string } | null;
      shadowedTools?: Map<string, string> | null;
      sessionCwd?: string | null;
      userText?: string | null;
      /** Exact paths issued by tool infrastructure earlier in this request. */
      infrastructurePaths?: Set<string> | null;
      /** Absolute paths the client wrote into the system prompt. */
      promptIssuedPaths?: Set<string> | null;
      /** The turn was served by a remote inference service; model-hygiene checks are skipped. */
      hosted?: boolean;
    },
  ) => { reason: string } | null;
  /** True for a shell command whose only effect is printing a sentence. */
  bashIsStatusEcho: (argsOrCommand: string) => boolean;
  /** True once this tool name has already been refused with some arguments. */
  toolNameHasRepeatedFailure: (
    name: string,
    repeatedFailures: Set<string> | null | undefined,
  ) => boolean;
  /** True when the call waits for complete arguments before it is streamed. */
  shouldDeferTool: (name: string, allowedToolNames?: Set<string> | null) => boolean;
  /** Tools to withhold from the model, mapped to the tool that replaces each one. */
  shadowedWebTools: (tools: unknown) => Map<string, string>;
  /** Arguments with parameters the schema does not declare removed. */
  dropUnknownToolArgs: (
    name: string,
    argsRaw: string,
    allowed: Map<string, Set<string>> | null | undefined,
  ) => string;
}

/**
 * The default: no call is broken, deferred, withheld or rewritten. `blockedNotice` is still
 * reachable, because the translator itself refuses one shape (a finite command chained to a
 * stay-running one, shared/tool-calling/bash-background.ts); it states the reason plainly.
 */
export const NOOP_CLAUDE_OUTBOUND_POLICY: ClaudeOutboundPolicy = Object.freeze({
  blockedNotice: (name: string, reason: string) =>
    `Blocked ${(name || "tool").trim() || "tool"}: ${reason}`,
  isBrokenTool: () => null,
  bashIsStatusEcho: () => false,
  toolNameHasRepeatedFailure: () => false,
  shouldDeferTool: () => false,
  shadowedWebTools: () => new Map<string, string>(),
  dropUnknownToolArgs: (_name: string, argsRaw: string) => argsRaw,
});

let current: ClaudeOutboundPolicy = NOOP_CLAUDE_OUTBOUND_POLICY;

/** Install the policy every translator call uses from now on. */
export function setClaudeOutboundPolicy(p: ClaudeOutboundPolicy): void {
  current = p;
}

/** The installed policy (the no-op until a gateway installs its own). */
export function getClaudeOutboundPolicy(): ClaudeOutboundPolicy {
  return current;
}

/**
 * What the translator calls. Each member reads the installed policy at call time, so the order
 * in which modules load cannot leave a translator holding a stale policy.
 */
export const claudeOutboundPolicy: ClaudeOutboundPolicy = {
  blockedNotice: (...a) => current.blockedNotice(...a),
  isBrokenTool: (...a) => current.isBrokenTool(...a),
  bashIsStatusEcho: (...a) => current.bashIsStatusEcho(...a),
  toolNameHasRepeatedFailure: (...a) => current.toolNameHasRepeatedFailure(...a),
  shouldDeferTool: (...a) => current.shouldDeferTool(...a),
  shadowedWebTools: (...a) => current.shadowedWebTools(...a),
  dropUnknownToolArgs: (...a) => current.dropUnknownToolArgs(...a),
};
