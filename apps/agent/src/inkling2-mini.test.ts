/**
 * Inkling 2 Mini (Mac llama.cpp model on the llama-latest runtime). PUBLIC BUILD ONLY: this file
 * and the Inkling entries come from oss/overrides; the account build ships neither.
 *
 * The model gets its own runtime and reasoning shape; an existing model is asserted unchanged.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { DEFAULT_LLAMA_RUNTIME_ID, LATEST_LLAMA_RUNTIME_ID } from "../../../shared/llama-runtimes";
import { customerVisibleMacCatalog, getMacCatalogEntry, macBuildUrl } from "../../../shared/mac-catalog";
import { requiredArchitectureForPreset } from "../../../shared/llama-capabilities";
import {
  capabilitiesForModelRef,
  inkling2TemplateReasoningEffort,
} from "../../../shared/model-capabilities";
import { getModelNativeLimits, recommendSpawnLimits } from "../../../shared/model-limits";
import { classifyMacModelFit } from "../../../shared/mac-model-fit";
import { setMetalGpuBudgetProvider } from "../../../shared/metal-memory-plan";
import { notOfferedReason } from "../../../scripts/manthan-local-models";
import { modelLicense } from "../../../shared/model-artifacts";
import { agentReasoningEffortForJob, isInkling2Model } from "./capabilities";
import {
  MODEL_PRESETS,
  llamaChatExtraArgs,
  llamaReasoningBudgetFields,
  llamaRuntimeIdForActiveModel,
} from "./runtime";

const INK = "inkling-2-mini";
const INK_FILE = "Inkling-2-Mini-UD-Q4_K_M.gguf";
const OTHER = "qwen3-coder-30b-a3b";
/** A reasoning model on the default runtime with the generic think-tag shape. */
const OTHER_REASONING = "nemotron-cascade-2";

let savedReasoning: string | undefined;
beforeEach(() => {
  savedReasoning = process.env.LLAMA_REASONING;
});
afterEach(() => {
  if (savedReasoning === undefined) delete process.env.LLAMA_REASONING;
  else process.env.LLAMA_REASONING = savedReasoning;
});

describe("Inkling 2 Mini catalog and runtime", () => {
  test("pinned GGUF, offered, tested on a Mac (8 Dec 2026 campaign runs), needs llama-latest", () => {
    const e = getMacCatalogEntry(INK)!;
    expect(e.lifecycle).toBe("available");
    expect(e.validation).toBe("measured_on_mac");
    expect(e.builds[0]!.validation).toBe("measured_on_mac");
    expect(e.runs!.every((r) => r.runtime === "llamacpp" && r.quant === "UD-Q4_K_M" && r.modelRevision === e.builds[0]!.revision)).toBe(true);
    expect(e.limitations.join(" ")).not.toContain("Not tested on a Mac");
    expect(e.llamaRuntime).toBe(LATEST_LLAMA_RUNTIME_ID);
    expect(e.llamaArch).toBe("inkling2_loop");
    expect(e.nativeContext).toBe(1_048_576);
    expect(e.builds).toHaveLength(1);
    const b = e.builds[0]!;
    expect(b.hfRepo).toBe("unsloth/Inkling-2-Mini-GGUF");
    expect(b.revision).toBe("8078d149286eec7193795413b9e0643da6d11fa1");
    expect(b.file).toBe(INK_FILE);
    expect(b.sizeBytes).toBe(16_610_544_608);
    expect(b.sha256).toBe("78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae");
    expect(MODEL_PRESETS[INK]!.url).toBe(macBuildUrl(b));
    expect(MODEL_PRESETS[INK]!.filename).toBe(INK_FILE);
  });

  test("32 GB tier fits with KV room at 16K or more", () => {
    const t32 = getMacCatalogEntry(INK)!.tiers.find((t) => t.tierGb === 32)!;
    expect(t32.verdict).not.toBe("not_suitable");
    expect(t32.ctx).toBeGreaterThanOrEqual(16_384);
    expect(getModelNativeLimits(INK).nativeContext).toBe(1_048_576);
  });

  test("the runtime comes from the catalog, not a preset override; loop count has no flag", () => {
    expect(MODEL_PRESETS[INK]!.llamaRuntime).toBeUndefined();
    expect(llamaRuntimeIdForActiveModel(INK)).toBe(LATEST_LLAMA_RUNTIME_ID);
    expect(requiredArchitectureForPreset(INK)).toBe("inkling2_loop");
    const argv = llamaChatExtraArgs(INK_FILE).join(" ");
    expect(argv).not.toMatch(/loop/i);
    expect(argv).not.toContain("--swa-full");
  });

  test("offered by the public build: listed, licence declared, pull and serve allowed", () => {
    expect(customerVisibleMacCatalog().some((e) => e.id === INK)).toBe(true);
    expect(modelLicense(INK).license).toBe("Apache-2.0");
    expect(getMacCatalogEntry(INK)!.license).toBe("Apache-2.0");
    expect(notOfferedReason(getMacCatalogEntry(INK)!, "public")).toBeNull();
  });

  test("context: its 16k workloads fit (quality floor 20,480; 32 GB default 65,536)", () => {
    setMetalGpuBudgetProvider(null);
    expect(getModelNativeLimits(INK).recommendMinContext).toBe(20_480);
    expect(getModelNativeLimits(INK).weightGbApprox).toBe(16.61);
    const rec = recommendSpawnLimits({ modelId: INK, ramTotalGb: 32 });
    expect(rec.ctx).toBeGreaterThanOrEqual(20_480);
    expect(classifyMacModelFit({ modelId: INK, ramTotalGb: 32 }).fit).toBe("supported");
    expect(classifyMacModelFit({ modelId: INK, ramTotalGb: 16 }).fit).toBe("unavailable");
  });

  test("an existing model stays on the default runtime with unchanged spawn args", () => {
    expect(getMacCatalogEntry(OTHER)!.llamaRuntime).toBeUndefined();
    expect(llamaRuntimeIdForActiveModel(OTHER)).toBe(DEFAULT_LLAMA_RUNTIME_ID);
    expect(isInkling2Model(OTHER)).toBe(false);
    expect(llamaChatExtraArgs(OTHER)).toEqual(llamaChatExtraArgs("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"));
  });
});

describe("isInkling2Model", () => {
  test("matches the preset id and the pinned file path only", () => {
    expect(isInkling2Model(INK)).toBe(true);
    expect(isInkling2Model(`/tmp/m/models/${INK_FILE}`)).toBe(true);
    expect(isInkling2Model("inkling-2-mini-sharded")).toBe(true);
    for (const id of [OTHER, OTHER_REASONING, "gemma-4-26b-a4b", "inkling", "", null]) {
      expect(isInkling2Model(id)).toBe(false);
    }
  });
});

describe("Inkling 2 reasoning shape", () => {
  test("template levels: off -> none, named levels kept, xhigh -> max, unknown -> nothing", () => {
    expect(inkling2TemplateReasoningEffort("off")).toBe("none");
    expect(inkling2TemplateReasoningEffort("none")).toBe("none");
    for (const l of ["minimal", "low", "medium", "high", "max"] as const) {
      expect(inkling2TemplateReasoningEffort(l)).toBe(l);
    }
    expect(inkling2TemplateReasoningEffort("xhigh")).toBe("max");
    for (const u of [undefined, null, "", "adaptive", "1024", "on"]) {
      expect(inkling2TemplateReasoningEffort(u)).toBeUndefined();
    }
  });

  test("job effort never forwards a string the template would raise on", () => {
    expect(agentReasoningEffortForJob(INK, "adaptive")).toBeUndefined();
    expect(agentReasoningEffortForJob(INK, "high")).toBe("high");
    expect(agentReasoningEffortForJob(INK, "none")).toBe("none");
    expect(capabilitiesForModelRef(INK).reasoning_mode).toBe("optional");
  });

  test("thinking off sends reasoning_effort none in the template kwargs", () => {
    process.env.LLAMA_REASONING = "off";
    const f = llamaReasoningBudgetFields({ modelId: INK })!;
    expect(f.chat_template_kwargs).toEqual({ enable_thinking: false, reasoning_effort: "none" });
    const g = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "none" })!;
    expect(g.chat_template_kwargs).toEqual({ enable_thinking: false, reasoning_effort: "none" });
  });

  test("thinking off leaves Inkling's short thinking unbudgeted, another model keeps budget 0", () => {
    // Release-candidate Inkling run (8 Dec 2026): with reasoning_budget_tokens 0 the engine returned empty
    // content and finish "length" on most requests; with -1 every reply had its answer.
    process.env.LLAMA_REASONING = "off";
    expect(llamaReasoningBudgetFields({ modelId: INK })!.reasoning_budget_tokens).toBe(-1);
    expect(llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "none" })!.reasoning_budget_tokens).toBe(-1);
    expect(llamaReasoningBudgetFields({ modelId: OTHER_REASONING })!.reasoning_budget_tokens).toBe(0);
    process.env.LLAMA_REASONING = "on";
    expect(llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "none" })!.reasoning_budget_tokens).toBe(-1);
    expect(llamaReasoningBudgetFields({ modelId: OTHER_REASONING, reasoningEffort: "none" })!.reasoning_budget_tokens).toBe(0);
  });

  test("thinking on sends the level and Inkling's thinking tags", () => {
    process.env.LLAMA_REASONING = "on";
    const f = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "high" })!;
    expect(f.chat_template_kwargs).toEqual({ enable_thinking: true, reasoning_effort: "high" });
    expect(f.reasoning_budget_start_tag).toBe("<|content_thinking|>");
    expect(f.reasoning_budget_end_tag).toBe("<|end_message|>");
    expect(f.reasoning_format).toBe("deepseek");
  });

  test("the same effort gives the same fields every turn (prompt prefix stays stable)", () => {
    process.env.LLAMA_REASONING = "on";
    const a = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "medium" });
    const b = llamaReasoningBudgetFields({ modelId: INK, reasoningEffort: "medium" });
    expect(a).toEqual(b);
  });

  test("another reasoning model keeps enable_thinking only and <think> tags", () => {
    process.env.LLAMA_REASONING = "on";
    const f = llamaReasoningBudgetFields({ modelId: OTHER_REASONING, reasoningEffort: "high" })!;
    expect(f.chat_template_kwargs).toEqual({ enable_thinking: true });
    expect(f.reasoning_budget_start_tag).toBe("<think>");
    expect(f.reasoning_budget_end_tag).toBe("</think>");
    process.env.LLAMA_REASONING = "off";
    const g = llamaReasoningBudgetFields({ modelId: OTHER_REASONING })!;
    expect(g.chat_template_kwargs).toEqual({ enable_thinking: false });
    expect(agentReasoningEffortForJob(OTHER_REASONING, "adaptive")).toBe("adaptive");
  });
});

describe("public catalog: release campaign runs of 8 Dec 2026", () => {
  const CAMPAIGN_IDS = { "qwen3.5-9b": "Q4_K_M", "gpt-oss-20b": "MXFP4", "gemma-4-26b-a4b": "QAT Q4_0", "inkling-2-mini": "UD-Q4_K_M" } as const;

  test("each model records its campaign runs with setup, and is tested on a Mac in that build only", () => {
    for (const [id, quant] of Object.entries(CAMPAIGN_IDS)) {
      const e = getMacCatalogEntry(id)!;
      const runs = (e.runs ?? []).filter((r) => r.date === "2026-12-08");
      expect(runs.length).toBe(2);
      for (const r of runs) {
        expect(r).toMatchObject({ runtime: "llamacpp", kind: "benchmark", quant, hardware: "M1 Pro, 32 GB" });
        expect(r.modelRevision).toBe(e.builds.find((b) => b.quant === quant)!.revision);
        expect(r.ctx).toBeGreaterThan(0);
        expect(r.source).toStartWith("Recorded run on a 32 GB M1 Pro Mac, 2026-12-08, release-candidate build: ");
        expect(r.source).not.toMatch(/not published|OVERNIGHT|campaign|\bRC\d+\b/);
      }
      expect(runs.some((r) => r.decodeTokS != null)).toBe(true);
      expect(e.validation).toBe("measured_on_mac");
      expect(e.limitations.join(" ")).not.toContain("Not tested on a Mac yet");
      for (const b of e.builds) expect(b.validation === "measured_on_mac").toBe(b.quant === quant || (id === "gemma-4-26b-a4b" && b.validation === "measured_on_mac"));
    }
  });

  test("Qwen3.6 is not marked tested here (release decision pending); the coding default is unchanged", () => {
    const q36 = getMacCatalogEntry("qwen3.6-35b-a3b")!;
    expect(q36.validation).toBe("static_checked");
    for (const b of q36.builds) expect(b.validation).toBe("static_checked");
    expect(customerVisibleMacCatalog()[0]!.id).toBe("qwen3-coder-30b-a3b");
  });

  test("a model without campaign runs is unchanged (Gemma 4 31B stays static checked)", () => {
    const g31 = getMacCatalogEntry("gemma-4-31b")!;
    expect(g31.validation).toBe("static_checked");
    expect(g31.runs).toBeUndefined();
  });
});
