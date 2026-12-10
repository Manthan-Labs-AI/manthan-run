/**
 * Local (this laptop) view of a model: fit + Metal planner.
 * Never invents cloud product flags.
 */

import {
  highestFullMetalContext,
  planMetalMemory,
} from "./metal-memory-plan";
import { getModelNativeLimits } from "./model-limits";
import {
  classifyMacModelFit,
  type MacModelFit,
  type MacModelFitRow,
} from "./mac-model-fit";

export type MemoryFitLabel = "Good" | "Tight" | "Does not fit";
export type RuntimeMetalLabel = "Full Metal" | "Partial / fit" | "Unavailable";

export type MacModelLocalView = MacModelFitRow & {
  weightGb: number;
  fullMetal: boolean;
  cacheTypeK: string;
  cacheTypeV: string;
  memoryFitLabel: MemoryFitLabel;
  runtimeLabel: RuntimeMetalLabel;
};

export function localViewForModel(opts: {
  modelId: string;
  ramTotalGb: number;
  ramFreeGb?: number;
}): MacModelLocalView {
  const fit = classifyMacModelFit(opts);
  const metalBest = highestFullMetalContext({
    modelId: opts.modelId,
    ramTotalGb: opts.ramTotalGb,
  });
  const plan = planMetalMemory({
    modelId: opts.modelId,
    ctx: fit.recommendedCtx,
    ramTotalGb: opts.ramTotalGb,
    explicitContext: true,
  });
  const weightGb =
    getModelNativeLimits(opts.modelId).weightGbApprox ?? metalBest.weightGb;

  let memoryFitLabel: MemoryFitLabel = "Good";
  if (fit.fit === "unavailable") memoryFitLabel = "Does not fit";
  else if (fit.fit === "tight") memoryFitLabel = "Tight";

  let runtimeLabel: RuntimeMetalLabel = "Partial / fit";
  if (fit.fit === "unavailable") runtimeLabel = "Unavailable";
  else if (plan.fullMetal) runtimeLabel = "Full Metal";

  return {
    ...fit,
    weightGb,
    fullMetal: plan.fullMetal,
    cacheTypeK: plan.cacheTypeK,
    cacheTypeV: plan.cacheTypeV,
    memoryFitLabel,
    runtimeLabel,
  };
}

export function localViewsForModels(opts: {
  modelIds: string[];
  ramTotalGb: number;
  ramFreeGb?: number;
  includeUnavailable?: boolean;
  includeTight?: boolean;
}): MacModelLocalView[] {
  const includeUnavailable = opts.includeUnavailable === true;
  const includeTight = opts.includeTight !== false;
  const out: MacModelLocalView[] = [];
  for (const id of opts.modelIds) {
    const row = localViewForModel({
      modelId: id,
      ramTotalGb: opts.ramTotalGb,
      ramFreeGb: opts.ramFreeGb,
    });
    if (row.fit === "unavailable" && !includeUnavailable) continue;
    if (row.fit === "tight" && !includeTight) continue;
    out.push(row);
  }
  return out;
}

export function fitRank(fit: MacModelFit): number {
  if (fit === "supported") return 0;
  if (fit === "tight") return 1;
  return 2;
}
