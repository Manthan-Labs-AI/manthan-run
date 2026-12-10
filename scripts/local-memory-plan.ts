#!/usr/bin/env bun
/**
 * Print the local serve memory plan (shared/local-serve-memory.ts) for a model, to compare the
 * per-component estimate with a measured peak (wired / footprint) during calibration.
 *
 *   bun scripts/local-memory-plan.ts <model-id> [--quant Q4_K_M] [--ram 32] [--available 15.4]
 *       [--ctx 65536] [--slots 2] [--cache-ram 2048] [--kv q8_0] [--tight] [--json]
 *
 * Without --ram / --available it reads this Mac (total RAM, measured Metal limit, memory free
 * now). Every build of the model is printed unless --quant names one. Each row also gives the
 * memory policy verdict `serve` applies (fits now / fits after closing apps / does not fit this
 * Mac) and whether `--allow-tight-memory` (`--tight` here) would start it. Estimates only; nothing
 * is loaded or downloaded. Run it in the public tree for the public catalog (inkling-2-mini).
 */
import { detectMacHardware } from "../apps/agent/src/mac-hardware";
import { macPracticalCtxCap } from "../shared/mac-memory-model";
import {
  LOCAL_MEMORY_CALIBRATION,
  LOCAL_MEMORY_VERDICT_TEXT,
  localMemoryDecision,
  localMemoryFit,
  localMemoryPlanLine,
  localMinUsableCtx,
  planLocalServeMemory,
} from "../shared/local-serve-memory";
import { getMacCatalogEntry } from "../shared/mac-catalog";

function arg(name: string): string | null {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] ?? null : null;
}
const num = (v: string | null) => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));

const id = process.argv[2];
if (!id || id.startsWith("--")) {
  console.error("usage: bun scripts/local-memory-plan.ts <model-id> [--quant Q] [--ram GB] [--available GB] [--ctx N] [--json]");
  process.exit(2);
}
const entry = getMacCatalogEntry(id);
if (!entry || !entry.memory) {
  console.error(`no catalog entry with memory facts for ${id}`);
  process.exit(2);
}
const hw = detectMacHardware({ force: true });
const ramGb = num(arg("ram")) ?? (hw?.memBytes ? hw.memBytes / 1024 ** 3 : 0);
const availableGb = num(arg("available")) ?? (arg("ram") != null ? null : hw?.availableGb ?? null);
const wiredCapGb = arg("ram") != null ? null : hw?.gpuBudgetMib ? hw.gpuBudgetMib / 1024 : null;
const ctx = num(arg("ctx")) ?? Math.min(entry.nativeContext, macPracticalCtxCap(ramGb, entry.tierUseCase === "long" ? "long" : null));
const quant = arg("quant");
const builds = entry.builds.filter((b) => !quant || b.quant === quant);
if (builds.length === 0) {
  console.error(`no build ${quant} for ${id}: ${entry.builds.map((b) => b.quant).join(", ")}`);
  process.exit(2);
}
const tightFlag = process.argv.includes("--tight");
const rows = builds.map((b) => {
  const common = {
    ramGb,
    wiredCapGb,
    availableGb,
    weightsBytes: b.sizeBytes,
    arch: entry.memory!,
    nativeCtx: entry.nativeContext,
    ctxTyped: arg("ctx") != null,
    slots: num(arg("slots")),
    cacheRamMib: num(arg("cache-ram")),
    kvType: arg("kv") ?? "q8_0",
    minCtx: localMinUsableCtx(entry),
  };
  const fit = localMemoryFit({ ...common, ctx });
  const decision = localMemoryDecision(fit, tightFlag);
  const plan = planLocalServeMemory({ ...common, ctx, tight: decision === "start_tight" });
  return { model: id, quant: b.quant, fileBytes: b.sizeBytes, ramGb: Math.round(ramGb * 10) / 10, availableGb, fit, decision, plan };
});
if (process.argv.includes("--json")) {
  console.log(JSON.stringify({ calibration: LOCAL_MEMORY_CALIBRATION, rows }, null, 2));
} else {
  for (const r of rows) {
    console.log(`${r.model} ${r.quant} (RAM ${r.ramGb} GiB, free now ${r.availableGb ?? "unknown"} GiB)`);
    console.log(
      `  policy: ${LOCAL_MEMORY_VERDICT_TEXT[r.fit.verdict]} (smallest usable setting ${r.fit.minimum.ctx} tokens needs ${r.fit.minimum.requiredGb} GiB with a load peak of ${r.fit.minimum.loadPeakGb}; ` +
        `Mac budget ${r.fit.macBudgetGb}, free budget ${r.fit.freeBudgetGb ?? "unknown"}; --allow-tight-memory ${r.fit.tightAllowed ? "would start it" : r.fit.tightRefusal ? `refuses (${r.fit.tightRefusal})` : "not needed"}) -> serve ${r.decision}`,
    );
    if (r.decision !== "refuse") console.log(`  ${localMemoryPlanLine(r.plan)}`);
    console.log(`  components GiB ${JSON.stringify(r.plan.components)} total ${r.plan.estimatedGb} budget ${r.plan.budgetGb} (${r.plan.budget})`);
    console.log(`  engine: -c ${r.plan.ctx * r.plan.slots} --parallel ${r.plan.slots} --cache-ram ${r.plan.cacheRamMib}${r.plan.ctxCheckpoints != null ? ` --ctx-checkpoints ${r.plan.ctxCheckpoints}` : ""}`);
  }
}
