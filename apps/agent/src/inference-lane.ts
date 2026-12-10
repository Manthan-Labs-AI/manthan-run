/**
 * Which inference lane a job runs on, for runtimes that batch server-side.
 *
 * llama.cpp partitions its context into `--parallel` slots and a request names
 * one with `id_slot`; pinning a conversation to its slot is what keeps that
 * slot's KV warm across turns, so there the agent serializes per slot on
 * purpose. vLLM and SGLang have no such addressing - they schedule continuous
 * batches and match prefixes by content - so a slot id means nothing upstream
 * and is only ever the agent's own concurrency bookkeeping.
 *
 * That distinction was lost: slot selection fell through to a constant 0 for
 * every job, so every request on a GPU worker queued behind the previous one's
 * decode on one lock. A 2026-09-05 run showed what it cost - `maxSlots: 4`
 * advertised to the API, but vLLM reporting `num_requests_running 1`,
 * `num_requests_waiting 0` and zero preemptions throughout, while a Claude Code
 * parent turn waited 77s for first token behind its subagent's 60k turn, and a
 * 716-token permission check waited 31.9s behind both. TTFT median was 4.8s
 * against a p90 of 65.7s, entirely from queueing rather than compute.
 *
 * Handing each concurrent job its own lane is what lets the engine batch them.
 * The lane number is arbitrary to vLLM; it exists so `slotOwners` telemetry and
 * the per-lane lock keep working, and so two jobs cannot claim one lane.
 */

/** lane index -> job holding it. Reserved synchronously at selection. */
const lanes = new Map<number, string>();

/**
 * Claim a free lane for `jobId`, or its existing one if it already holds one.
 *
 * Reservation has to be synchronous. The per-lane lock only records an owner
 * after awaiting the previous holder, so two jobs choosing in the same tick
 * would otherwise both see the same lane free and collide on it.
 *
 * `busy` carries lanes held outside this map (the live lock owners), so a
 * restart or a stray owner cannot hand out a lane that is already running.
 */
export function reserveInferenceLane(
  jobId: string,
  maxLanes: number,
  busy?: Iterable<number>,
): number {
  const held = laneForJob(jobId);
  if (held != null) return held;
  const total = Math.max(1, Math.floor(maxLanes));
  const taken = new Set<number>(lanes.keys());
  for (const lane of busy ?? []) {
    if (Number.isFinite(lane)) taken.add(Math.floor(lane));
  }
  for (let lane = 0; lane < total; lane += 1) {
    if (taken.has(lane)) continue;
    lanes.set(lane, jobId);
    return lane;
  }
  // Every lane busy: the API's capacity gate should have held this job back, so
  // treat it as a race rather than an error. Lane 0 queues behind its current
  // holder, which is the old behaviour and still correct, just not concurrent.
  return 0;
}

export function releaseInferenceLane(jobId: string): void {
  for (const [lane, owner] of lanes) {
    if (owner === jobId) lanes.delete(lane);
  }
}

export function laneForJob(jobId: string): number | undefined {
  for (const [lane, owner] of lanes) {
    if (owner === jobId) return lane;
  }
  return undefined;
}

export function reservedLaneCount(): number {
  return lanes.size;
}

export function resetInferenceLanesForTests(): void {
  lanes.clear();
}
