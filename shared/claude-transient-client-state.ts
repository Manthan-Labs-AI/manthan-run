/**
 * Claude Code adapter: identify replaceable mode/state banners in the system
 * prompt. Generic pin/cache code consumes the resulting split only.
 */

import {
  stripEphemeralTokenBudget,
  type SystemStableTransientSplit,
  type TransientClientState,
} from "./transient-client-state";

export type ClaudeTransientKind =
  | "plan_mode_active"
  | "plan_mode_exited"
  | "none";

type Block = {
  kind: Exclude<ClaudeTransientKind, "none">;
  start: number;
  end: number;
  text: string;
};

const PLAN_ACTIVE_START = "Plan mode is active.";
const EXITED_HEADING = "## Exited Plan Mode";

function extractPlanActive(system: string): Block | null {
  const start = system.indexOf(PLAN_ACTIVE_START);
  if (start < 0) return null;
  const from = system.slice(start);
  const exitedRel = from.indexOf(`\n\n${EXITED_HEADING}`);
  const end = exitedRel >= 0 ? start + exitedRel : system.length;
  const text = system.slice(start, end).trim();
  if (!text) return null;
  return { kind: "plan_mode_active", start, end, text };
}

function extractExited(system: string): Block | null {
  const start = system.indexOf(EXITED_HEADING);
  if (start < 0) return null;
  const from = system.slice(start);
  const planRel = from.indexOf(`\n\n${PLAN_ACTIVE_START}`);
  // Prefer stopping before a following plan-active block; otherwise take the
  // exited banner through the next blank line after its body (or EOF).
  let end: number;
  if (planRel >= 0) {
    end = start + planRel;
  } else {
    const body = from.match(
      /^## Exited Plan Mode\n\nYou have exited plan mode\.[^\n]*(?:\n(?!## )[^\n]*)*/,
    );
    end = body ? start + body[0]!.length : system.length;
  }
  const text = system.slice(start, end).trim();
  if (!text) return null;
  return { kind: "plan_mode_exited", start, end, text };
}

/**
 * Split Claude system text into stable instructions vs current mode state.
 * When both plan-active and exited appear, the later block is authoritative.
 */
export function extractClaudeTransientClientState(
  system: string,
): SystemStableTransientSplit {
  const raw = stripEphemeralTokenBudget(system || "").text;
  const plan = extractPlanActive(raw);
  const exited = extractExited(raw);
  const blocks = [plan, exited].filter(Boolean) as Block[];
  if (blocks.length === 0) {
    return {
      stableSystem: raw,
      transientState: null,
      removedBlocks: [],
    };
  }

  // Later start wins (re-enter after exit, or exit after plan).
  blocks.sort((a, b) => a.start - b.start);
  const winner = blocks[blocks.length - 1]!;

  // Remove every mode block from stable (winner included).
  const removedSorted = [...blocks].sort((a, b) => b.start - a.start);
  let stable = raw;
  for (const b of removedSorted) {
    stable = stable.slice(0, b.start) + stable.slice(b.end);
  }
  stable = stable.replace(/\n{3,}/g, "\n\n").trimEnd();

  const transientState: TransientClientState = {
    kind: winner.kind,
    text: winner.text,
  };

  return {
    stableSystem: stable,
    transientState,
    removedBlocks: blocks.map((b) => ({ kind: b.kind, text: b.text })),
  };
}

/**
 * Strip Claude mode banners that were wrongly relocated into tool/user history
 * (Archive 17). Does not strip EnterPlanMode's native tool prose
 * ("Entered plan mode. You should now focus...").
 */
export function scrubClaudeTransientFromTranscript(content: string): string {
  let out = content || "";
  // Match at start or after a blank line (Archive 17 relocated onto tool bodies).
  const atBoundary = "(?:^|\n\n)";
  // Full plan-active + plan file + workflow relocated blob.
  out = out.replace(
    new RegExp(
      `${atBoundary}Plan mode is active\\. The user indicated that they do not want you to execute yet[\\s\\S]*?(?=\\n\\n## Exited Plan Mode|\\n\\n<manthan-client-state\\b|$)`,
      "g",
    ),
    "\n\n",
  );
  // Shorter plan-active without the long workflow (defensive).
  out = out.replace(
    new RegExp(
      `${atBoundary}Plan mode is active\\.[^\\n]*(?:\\n(?!## )[^\\n]*)*(?:\\n\\n## Plan (?:File Info|Workflow)[\\s\\S]*?)?(?=\\n\\n## Exited Plan Mode|\\n\\n<manthan-client-state\\b|$)`,
      "g",
    ),
    "\n\n",
  );
  out = out.replace(
    new RegExp(
      `${atBoundary}## Exited Plan Mode\\n\\nYou have exited plan mode\\.[\\s\\S]*?(?=\\n\\nPlan mode is active\\.|\\n\\n## (?!Plan (?:File Info|Workflow))|\\n\\n<manthan-client-state\\b|$)`,
      "g",
    ),
    "\n\n",
  );
  return stripEphemeralTokenBudget(out.replace(/\n{3,}/g, "\n\n").trimEnd()).text;
}

export function claudeTransientKind(
  state: TransientClientState | null | undefined,
): ClaudeTransientKind {
  if (!state?.kind) return "none";
  if (state.kind === "plan_mode_active") return "plan_mode_active";
  if (state.kind === "plan_mode_exited") return "plan_mode_exited";
  return "none";
}

/** True when the model-facing prompt still has an active Plan Mode edit ban. */
export function promptHasActivePlanModeRestriction(
  system: string,
  messages: Array<{ role: string; content?: string }>,
): boolean {
  const blob = [
    system,
    ...messages.map((m) => m.content || ""),
  ].join("\n");
  // Active restriction text (not merely the words "plan mode" in tool prose).
  return /Plan mode is active\. The user indicated that they do not want you to execute yet/.test(
    blob,
  );
}

/**
 * Plan mode's own contract is that the turn ends in a tool (AskUserQuestion
 * or ExitPlanMode), not in prose. Leave an explicit client choice alone.
 * `auto` and an omitted choice are what let the model print the tool name
 * and stop.
 */
export function claudeToolChoiceForPlanMode(
  toolChoice: unknown,
  planModeActive: boolean,
): unknown {
  if (!planModeActive) return toolChoice;
  if (toolChoice == null) return "required";
  if (typeof toolChoice === "string") {
    const t = toolChoice.trim().toLowerCase();
    return t === "auto" || t === "" ? "required" : toolChoice;
  }
  if (typeof toolChoice === "object") {
    const type = String((toolChoice as { type?: unknown }).type || "")
      .trim()
      .toLowerCase();
    if (type === "auto") return "required";
  }
  return toolChoice;
}

export function promptAllowsImplementation(
  messages: Array<{ role: string; content?: string }>,
): boolean {
  const blob = messages.map((m) => m.content || "").join("\n");
  return (
    /You have exited plan mode\. You can now make edits/.test(blob) ||
    /<manthan-client-state kind="plan_mode_exited">/.test(blob)
  );
}
