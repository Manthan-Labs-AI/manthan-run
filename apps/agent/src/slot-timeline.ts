/**
 * Chronological slot-lifecycle timeline for debugging KV loss.
 * Every inference / restore / warm / cancel / erase / smoke that touches
 * a llama slot should call `slotTimeline.record(...)`.
 */
export type SlotRequestType =
  | "chat_completion"
  | "chat_retry"
  | "base_restore"
  | "base_warm"
  | "slot_cancel"
  | "slot_erase"
  | "smoke_test"
  | "health_probe"
  | "unknown";

export type SlotTimelineEvent = {
  ts: number;
  slotId: number;
  requestId?: string;
  interactionId?: string;
  sessionId?: string;
  requestType: SlotRequestType;
  promptTokens?: number | null;
  promptHash?: string | null;
  lcpTokens?: number | null;
  cacheBefore?: number | null;
  cacheAfter?: number | null;
  llamaTaskId?: string | null;
  startedAt?: number;
  endedAt?: number;
  cancelStatus?: "none" | "requested" | "acked" | "aborted" | "skipped";
  /** Why KV may have been truncated/cleared. */
  kvReason?: string | null;
  note?: string;
  affinityHit?: boolean | null;
  restoreBase?: boolean | null;
};

const MAX_EVENTS = 500;
const events: SlotTimelineEvent[] = [];

function iso(ts: number): string {
  return new Date(ts).toISOString();
}

export const slotTimeline = {
  record(ev: SlotTimelineEvent): void {
    const row: SlotTimelineEvent = {
      ...ev,
      ts: ev.ts || Date.now(),
      cancelStatus: ev.cancelStatus ?? "none",
    };
    events.push(row);
    while (events.length > MAX_EVENTS) events.shift();

    console.log(
      JSON.stringify({
        event: "slot_timeline",
        slot_id: row.slotId,
        request_id: row.requestId ?? null,
        interaction_id: row.interactionId ?? null,
        session_id: row.sessionId ?? null,
        request_type: row.requestType,
        prompt_tokens: row.promptTokens ?? null,
        prompt_hash: row.promptHash?.slice(0, 16) ?? null,
        lcp_tokens: row.lcpTokens ?? null,
        cache_before: row.cacheBefore ?? null,
        cache_after: row.cacheAfter ?? null,
        llama_task_id: row.llamaTaskId ?? null,
        started_at: row.startedAt ? iso(row.startedAt) : null,
        ended_at: row.endedAt ? iso(row.endedAt) : null,
        cancel_status: row.cancelStatus,
        kv_reason: row.kvReason ?? null,
        affinity_hit: row.affinityHit ?? null,
        restore_base: row.restoreBase ?? null,
        note: row.note ?? null,
        t: iso(row.ts),
      }),
    );
  },

  /** Last N events for a slot (oldest → newest). */
  forSlot(slotId: number, limit = 40): SlotTimelineEvent[] {
    return events.filter((e) => e.slotId === slotId).slice(-limit);
  },

  /** Print human-readable chronology for slot (default 0). */
  dump(slotId = 0, limit = 40): void {
    const rows = this.forSlot(slotId, limit);
    console.log(
      JSON.stringify({
        event: "slot_timeline_dump",
        slot_id: slotId,
        count: rows.length,
        rows: rows.map((r) => ({
          t: iso(r.ts),
          type: r.requestType,
          req: r.requestId ?? null,
          session: r.sessionId ?? null,
          prompt_n: r.promptTokens ?? null,
          cache_before: r.cacheBefore ?? null,
          cache_after: r.cacheAfter ?? null,
          lcp: r.lcpTokens ?? null,
          kv_reason: r.kvReason ?? null,
          cancel: r.cancelStatus,
          note: r.note ?? null,
        })),
      }),
    );
  },

  clear(): void {
    events.length = 0;
  },
};

/**
 * Infer why cache_n dropped to ~static base after a prior high cache.
 */
export function classifyKvDrop(opts: {
  cacheBefore?: number | null;
  cacheAfter?: number | null;
  staticPrefixEst?: number | null;
  restored?: boolean;
  warmed?: boolean;
  erased?: boolean;
  cancelled?: boolean;
  smoke?: boolean;
  promptDivergedAtBase?: boolean;
  ephemeralBranch?: boolean;
  overflowRetry?: boolean;
}): string {
  const after = opts.cacheAfter;
  const before = opts.cacheBefore;
  const base = opts.staticPrefixEst ?? 4697;
  const afterIsBase =
    after != null && after >= base - 200 && after <= base + 200;
  const beforeWasHigh = before != null && before > base + 500;

  if (opts.erased) return "slot_erase";
  if (opts.restored) return "base_prefix_restore_wiped_conversation";
  if (opts.warmed) return "base_prefix_warm_overwrote_slot";
  if (opts.smoke) return "smoke_test_overwrote_slot";
  if (opts.overflowRetry) return "context_overflow_retry_short_prompt_truncated";
  if (opts.ephemeralBranch) {
    return "ephemeral_hint_branch_truncated_lcp";
  }
  if (opts.promptDivergedAtBase || (beforeWasHigh && afterIsBase)) {
    return "prompt_lcp_stopped_at_static_prefix";
  }
  if (opts.cancelled) return "cancel_stop_no_erase";
  if (after != null && before != null && after < before) {
    return "kv_truncated_to_lcp";
  }
  return "none";
}
