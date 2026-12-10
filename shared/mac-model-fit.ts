/**
 * Which Mac recipes fit this machine (RAM / weight), for `./manthan models` + run.
 */

import {
  effectiveRamFreeGb,
  getModelNativeLimits,
  recommendSpawnLimits,
} from "./model-limits";
import { isVideoModel, VIDEO_MIN_RAM_GB } from "./video-generation";

export type MacModelFit = "supported" | "tight" | "unavailable";

export type MacModelFitRow = {
  id: string;
  fit: MacModelFit;
  /** Short user-facing reason (no engine names). */
  reason: string;
  recommendedCtx: number;
  recommendedMaxOutput: number;
};

export function classifyMacModelFit(opts: {
  modelId: string;
  ramTotalGb: number;
  ramFreeGb?: number;
}): MacModelFitRow {
  const limits = getModelNativeLimits(opts.modelId);
  const weight = Math.max(0.5, limits.weightGbApprox ?? 8);
  // Catalog fit uses reclaimable-aware free (macOS "free" is often tiny).
  const free = effectiveRamFreeGb(opts.ramTotalGb, opts.ramFreeGb);
  const reportedFree =
    opts.ramFreeGb != null && opts.ramFreeGb > 0 ? opts.ramFreeGb : free;
  const rec = recommendSpawnLimits({
    modelId: opts.modelId,
    ramTotalGb: opts.ramTotalGb,
    ramFreeGb: free,
  });

  // Unavailable from total RAM only (not momentary free).
  // Wan's run gate is 36GB. Other models keep the weight estimate.
  const minNeed = isVideoModel(opts.modelId)
    ? VIDEO_MIN_RAM_GB
    : weight + 3 + 1.5;
  if (opts.ramTotalGb < minNeed) {
    return {
      id: opts.modelId,
      fit: "unavailable",
      reason: `Needs more memory than this Mac has (${opts.ramTotalGb.toFixed(0)}GB).`,
      recommendedCtx: rec.ctx,
      recommendedMaxOutput: rec.maxOutput,
    };
  }

  const minRec = limits.recommendMinContext ?? rec.ctx;
  if (rec.ctx < Math.min(minRec, limits.nativeContext) * 0.5) {
    return {
      id: opts.modelId,
      fit: "tight",
      reason: `Fits with a smaller context (${rec.ctx.toLocaleString()} tokens).`,
      recommendedCtx: rec.ctx,
      recommendedMaxOutput: rec.maxOutput,
    };
  }

  // Soft hint when both reported and reclaimable-aware free look tight.
  if (
    reportedFree < weight + 4 &&
    free < weight + 4 &&
    reportedFree < free * 0.5
  ) {
    return {
      id: opts.modelId,
      fit: "tight",
      reason: "Fits if you free some memory first.",
      recommendedCtx: rec.ctx,
      recommendedMaxOutput: rec.maxOutput,
    };
  }

  return {
    id: opts.modelId,
    fit: "supported",
    reason: "Ready on this Mac.",
    recommendedCtx: rec.ctx,
    recommendedMaxOutput: rec.maxOutput,
  };
}

export function filterMacModelsForMachine(opts: {
  modelIds: string[];
  ramTotalGb: number;
  ramFreeGb?: number;
  /** When false, hide unavailable (default). */
  includeUnavailable?: boolean;
  /** When false, hide tight (default include). */
  includeTight?: boolean;
}): MacModelFitRow[] {
  const includeUnavailable = opts.includeUnavailable === true;
  const includeTight = opts.includeTight !== false;
  const rows: MacModelFitRow[] = [];
  for (const id of opts.modelIds) {
    const row = classifyMacModelFit({
      modelId: id,
      ramTotalGb: opts.ramTotalGb,
      ramFreeGb: opts.ramFreeGb,
    });
    if (row.fit === "unavailable" && !includeUnavailable) continue;
    if (row.fit === "tight" && !includeTight) continue;
    rows.push(row);
  }
  return rows;
}
