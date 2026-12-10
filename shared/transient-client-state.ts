/**
 * Generic replaceable client-state for model-facing prompts.
 *
 * Model-facing order is the stable system prefix, then the conversation with
 * the current transient state as its own system turn. It keeps the system
 * role so its authority does not change, and it sits after the tool schemas
 * so a mode change does not re-prefill them (chat templates render tools
 * inside the leading system turn).
 *
 * Placement is sticky: when the state changes, the turn goes at the end of
 * the conversation at that moment, after the newest message. While the state
 * stays the same, the turn stays where it was and new messages append after
 * it, so every later request is a pure append of the previous prompt. The
 * anchor is the count of durable messages before the turn; callers persist it
 * per session. It is current-only: the next value replaces it, and durable
 * user/tool history never receives it.
 */

import { createHash } from "node:crypto";
import {
  changedSystemTail,
  relocateChangedSystemTail,
} from "./system-prefix-pin";

export const CLIENT_STATE_OPEN = "<manthan-client-state";
export const CLIENT_STATE_CLOSE = "</manthan-client-state>";

export type TransientClientState = {
  /** Adapter-defined kind, e.g. plan_mode_active / plan_mode_exited. */
  kind: string;
  text: string;
};

export type SystemStableTransientSplit = {
  stableSystem: string;
  transientState: TransientClientState | null;
  /** Every transient block removed from the raw system (including superseded). */
  removedBlocks: Array<{ kind: string; text: string }>;
};

export type TransientExtractor = (
  system: string,
) => SystemStableTransientSplit;

type Msg = { role: string; content?: string };

export type PinSystemWithTransientResult<T extends Msg> = {
  messages: T[];
  /** Durable copy: stable system, no client-state markers on turns. */
  durableMessages: T[];
  stableSystem: string;
  transientState: TransientClientState | null;
  transientChanged: boolean;
  previousTransientKind: string | null;
  /** Durable messages before the transient turn; null when there is no turn. */
  transientAnchor: number | null;
  debug: {
    stable_system_hash: string;
    stable_system_length: number;
    transient_kind: string | null;
    transient_hash: string | null;
    transient_length: number;
    transient_changed: boolean;
    previous_transient_kind: string | null;
    transient_anchor: number | null;
    superseded_removed: Array<{ kind: string; length: number }>;
    final_composition: string;
    stable_changed: boolean;
    ephemeral_telemetry_omitted: true;
    ephemeral_telemetry_removed: number;
    ephemeral_telemetry_latest: string | null;
    ephemeral_telemetry_changed: boolean;
    /** Which model-facing segments differ from the previous pin. */
    segments_changed: Array<
      "stable" | "authoritative_transient" | "ephemeral_telemetry"
    >;
  };
};

export function hashText(text: string): string {
  return createHash("sha256").update(text || "").digest("hex").slice(0, 16);
}

/** Default extractor: nothing is transient (all system text is stable). */
export function extractNoTransient(system: string): SystemStableTransientSplit {
  return {
    stableSystem: system || "",
    transientState: null,
    removedBlocks: [],
  };
}

/**
 * Claude Code appends `<total_tokens>N tokens left</total_tokens>` on every
 * turn, and stacks the old lines. That countdown is not an instruction and
 * not Plan Mode. It is omitted from the model-facing prompt so a new number
 * cannot sit in front of the conversation and wipe the slot prefix.
 */
const TOKEN_BUDGET_RE =
  /<total_tokens>\s*([\d][\d,]*)\s*tokens left\s*<\/total_tokens>/gi;

export function stripEphemeralTokenBudget(text: string): {
  text: string;
  removedCount: number;
  latest: string | null;
} {
  const found: string[] = [];
  TOKEN_BUDGET_RE.lastIndex = 0;
  const stripped = (text || "").replace(TOKEN_BUDGET_RE, (_match, raw: string) => {
    found.push(String(raw).replace(/,/g, ""));
    return "";
  });
  if (found.length === 0) {
    return { text: text || "", removedCount: 0, latest: null };
  }
  return {
    text: stripped.replace(/\n{3,}/g, "\n\n").trimEnd(),
    removedCount: found.length,
    latest: found[found.length - 1] || null,
  };
}

const CLIENT_STATE_BLOCK_RE =
  /\n*\s*<manthan-client-state\b[^>]*>[\s\S]*?<\/manthan-client-state>\s*/gi;

const CLIENT_STATE_CAPTURE_RE =
  /<manthan-client-state\b[^>]*\bkind="([^"]*)"[^>]*>([\s\S]*?)<\/manthan-client-state>/gi;

/** Remove previously applied replaceable client-state markers. */
export function stripClientStateMarkers(content: string): string {
  return (content || "")
    .replace(CLIENT_STATE_BLOCK_RE, "\n\n")
    .replace(/\n{3,}/g, "\n\n")
    .trimEnd();
}

/**
 * Recover the latest replaceable client-state block from messages.
 * Needed when a downstream stage (agent) re-pins after the API already split
 * the system and attached transient state onto the latest turn.
 */
export function recoverClientStateFromMessages(
  messages: Array<{ role?: string; content?: string }>,
): TransientClientState | null {
  let found: TransientClientState | null = null;
  for (const m of messages) {
    const c = m.content || "";
    CLIENT_STATE_CAPTURE_RE.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = CLIENT_STATE_CAPTURE_RE.exec(c)) != null) {
      const kind = (match[1] || "state").trim();
      const text = (match[2] || "").trim();
      if (kind && text) found = { kind, text };
    }
  }
  return found;
}

export function formatClientStateBlock(state: TransientClientState): string {
  const kind = (state.kind || "state").replace(/[^\w.-]+/g, "_");
  return (
    `${CLIENT_STATE_OPEN} kind="${kind}">\n` +
    `${state.text.trim()}\n` +
    `${CLIENT_STATE_CLOSE}`
  );
}

/** True for a system message that held only a client-state block from an earlier pin. */
function isTransientSystemTurn(m: Msg, index: number, systemIndex: number): boolean {
  if (index === systemIndex || m.role !== "system") return false;
  return !stripClientStateMarkers(m.content || "").trim();
}

/** Current transient state as a system turn after `anchor` durable messages. */
export function insertTransientSystemTurn<T extends Msg>(
  messages: T[],
  state: TransientClientState | null,
  anchor: number,
): T[] {
  if (!state?.text.trim()) return messages;
  const turn = { role: "system", content: formatClientStateBlock(state) } as T;
  const at = Math.max(1, Math.min(anchor, messages.length));
  return [...messages.slice(0, at), turn, ...messages.slice(at)];
}

/**
 * Where the transient turn goes. An upstream pin that already placed this
 * exact state wins (API then agent). Unchanged state keeps its anchor. A new
 * or changed state goes after the newest message, so the whole prompt before
 * it stays a byte-identical prefix of the previous request.
 */
function transientAnchorFor(opts: {
  durableLength: number;
  changed: boolean;
  previousAnchor: number | null | undefined;
  upstreamAnchor: number | null;
}): number {
  const valid = (n: number | null | undefined): n is number =>
    typeof n === "number" && Number.isInteger(n) && n >= 1 && n <= opts.durableLength;
  if (valid(opts.upstreamAnchor)) return opts.upstreamAnchor;
  if (!opts.changed && valid(opts.previousAnchor)) return opts.previousAnchor;
  return opts.durableLength;
}

/**
 * Pin stable system bytes for KV. Current transient state is a replaceable
 * system turn inside the conversation (see the header). Durable messages keep
 * only the stable prefix.
 */
export function pinSystemWithTransientState<T extends Msg>(opts: {
  messages: T[];
  previousStable: string | null;
  extract: TransientExtractor;
  /** Optional scrub of adapter-known banners left in tool/user history. */
  scrubTranscript?: (content: string) => string;
  previousTransientKind?: string | null;
  previousTransientHash?: string | null;
  /** Latest omitted token-budget value from the previous pin. */
  previousEphemeralLatest?: string | null;
  /** Anchor of the transient turn from the previous pin of this session. */
  previousTransientAnchor?: number | null;
}): PinSystemWithTransientResult<T> {
  const extract = opts.extract || extractNoTransient;
  const idx = opts.messages.findIndex((m) => m.role === "system");
  const rawSystem =
    idx >= 0 ? opts.messages[idx]!.content || "" : opts.previousStable || "";
  const budget = stripEphemeralTokenBudget(rawSystem);
  const previousTransientKind = opts.previousTransientKind ?? null;
  const previousTransientHash = opts.previousTransientHash ?? null;
  const previousEphemeralLatest = opts.previousEphemeralLatest ?? null;
  // A prior pin may already have placed the block on the system message.
  // Recover that, then extract from the unmarked system so the block is not
  // parsed as part of the stable prefix.
  const recoveredTransient = recoverClientStateFromMessages(opts.messages);
  const split = extract(stripClientStateMarkers(budget.text));

  // An upstream pin may have placed the turn already. Remember where (as a
  // count of the surrounding messages) and take it out of the working copy.
  let upstreamAnchor = null as number | null;
  let upstreamText: string | null = null;
  const kept: T[] = [];
  opts.messages.forEach((m, i) => {
    if (isTransientSystemTurn(m, i, idx)) {
      upstreamAnchor = kept.length;
      upstreamText = recoverClientStateFromMessages([m])?.text ?? null;
      return;
    }
    kept.push(m);
  });
  let working = kept
    .map((m, i) => {
      if (i === idx) return { ...m, content: split.stableSystem };
      let content = stripClientStateMarkers(m.content || "");
      if (opts.scrubTranscript && (m.role === "user" || m.role === "tool")) {
        content = opts.scrubTranscript(content);
      }
      return { ...m, content };
    }) as T[];

  if (idx < 0 && split.stableSystem) {
    working = [
      { role: "system", content: split.stableSystem } as T,
      ...working,
    ];
    if (upstreamAnchor != null) upstreamAnchor += 1;
  }

  const prevStable = opts.previousStable;
  let stableSystem = split.stableSystem;
  if (prevStable && split.stableSystem && split.stableSystem !== prevStable) {
    const relocated = relocateChangedSystemTail(working, prevStable);
    working = relocated.messages;
    stableSystem = relocated.system;
  } else if (prevStable && !split.stableSystem) {
    stableSystem = prevStable;
    const lead = working.findIndex((m) => m.role === "system");
    working = working.map((m, i) =>
      i === lead ? { ...m, content: prevStable } : m,
    ) as T[];
  } else if (!prevStable) {
    stableSystem = split.stableSystem;
  }

  const picked = split.transientState?.text.trim()
    ? split.transientState
    : recoveredTransient?.text.trim()
      ? recoveredTransient
      : null;
  const cleanedTransient = picked
    ? stripEphemeralTokenBudget(picked.text)
    : null;
  const transient = cleanedTransient?.text.trim()
    ? { kind: picked!.kind, text: cleanedTransient.text.trim() }
    : null;
  const ephemeralLatest = budget.latest ?? cleanedTransient?.latest ?? null;
  const ephemeralRemoved =
    budget.removedCount || cleanedTransient?.removedCount || 0;
  const transientHash = transient ? hashText(transient.text) : null;
  const transientChanged =
    (transient?.kind || null) !== (previousTransientKind || null) ||
    transientHash !== previousTransientHash;
  const stableChanged =
    prevStable != null && stableSystem !== prevStable;
  // A re-pin of an already stripped system has no budget line. That is not
  // the countdown disappearing, and it must not wipe the value we compare
  // on the next client turn.
  const ephemeralChanged =
    ephemeralRemoved > 0 && ephemeralLatest !== previousEphemeralLatest;
  const segmentsChanged: Array<
    "stable" | "authoritative_transient" | "ephemeral_telemetry"
  > = [];
  if (stableChanged) segmentsChanged.push("stable");
  if (transientChanged) segmentsChanged.push("authoritative_transient");
  if (ephemeralChanged) segmentsChanged.push("ephemeral_telemetry");

  // Inference is the stable system and the conversation, with the current
  // transient as a system turn at its anchor. User and tool turns stay their
  // own content. Durable freeze keeps the stable prefix only. Later system
  // turns the client placed in the conversation (Claude Code's environment
  // update after a cd) are conversation and keep their own content.
  const leadSystem = working.findIndex((m) => m.role === "system");
  const durableMessages = working.map((m, i) => ({
    ...m,
    content:
      i === leadSystem
        ? stableSystem
        : stripClientStateMarkers(m.content || ""),
  })) as T[];
  const anchor = transient
    ? transientAnchorFor({
        durableLength: durableMessages.length,
        changed: transientChanged,
        previousAnchor: opts.previousTransientAnchor,
        upstreamAnchor:
          upstreamText != null && upstreamText === transient.text
            ? upstreamAnchor
            : null,
      })
    : null;
  const conversation = durableMessages.map((m) => ({ ...m })) as T[];
  const inferenceMessages =
    anchor == null
      ? conversation
      : insertTransientSystemTurn(conversation, transient, anchor);

  return {
    messages: inferenceMessages,
    durableMessages,
    stableSystem,
    transientState: transient,
    transientChanged,
    previousTransientKind,
    transientAnchor: anchor,
    debug: {
      stable_system_hash: hashText(stableSystem),
      stable_system_length: stableSystem.length,
      transient_kind: transient?.kind ?? null,
      transient_hash: transient ? hashText(transient.text) : null,
      transient_length: transient?.text.length ?? 0,
      transient_changed: transientChanged,
      previous_transient_kind: previousTransientKind,
      transient_anchor: anchor,
      superseded_removed: split.removedBlocks.map((b) => ({
        kind: b.kind,
        length: b.text.length,
      })),
      final_composition:
        "system=stableSystemPrefix; transient=currentSystemTurnAtStickyAnchor; ephemeralTelemetry=omitted; conversation=user_tool_unchanged",
      stable_changed: stableChanged,
      ephemeral_telemetry_omitted: true,
      ephemeral_telemetry_removed: ephemeralRemoved,
      ephemeral_telemetry_latest: ephemeralLatest,
      ephemeral_telemetry_changed: ephemeralChanged,
      segments_changed: segmentsChanged,
    },
  };
}

/** Re-export for callers that still need stable-only delta text. */
export { changedSystemTail };
