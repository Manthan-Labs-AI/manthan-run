/**
 * Model recipes: which canonical model ids exist and which engines and machine classes can
 * serve them. Model facts only: no launch machines, prices or availability policy here.
 *
 * When adding a GPU or Mac model:
 * 1. Add the agent spawn recipe (apps/agent runtimes + MODEL_PRESETS).
 * 2. Add a row here (id, label, runtimes, machineClasses).
 */

export type FleetModelRuntime ="sglang" | "vllm" | "llamacpp" | "mlx";
export type FleetMachineClass = "g4" | "byo-mac" | "byo-phone";

export type FleetModelRecipe = {
  id: string;
  label: string;
  runtimes: readonly FleetModelRuntime[];
  machineClasses: readonly FleetMachineClass[];
  /** Lower sorts first in admin. */
  sortOrder?: number;
  /**
   * Minimum visible NVIDIA GPUs required to serve this id (tensor parallel).
   * Default 1. MiniMax NVFP4 needs 2×96GB (`g4-standard-96`).
   */
  minGpus?: number;
  /**
   * Minimum GPU VRAM (GB) for the default SKU seed.
   * GPU server chat recipes default to 96 so the 24GB tier stays Off.
   */
  minVramGb?: number;
  /**
   * When set, only these machine shape ids seed On.
   * An operator can still enable others later.
   */
  defaultMachineIds?: readonly string[];
  /**
   * `chat` (default) is text chat + /v1/models.
   * `actions` is a separate route and playground (pi05).
   */
  serve?: "chat" | "actions" | "video";
  /**
   * GPU server recipe not yet certified. Informational only: the recipe can still run where
   * the hardware fits, with a "not yet tested" notice. Remove the flag only with the smoke
   * evidence for the exact model, runtime, quant, hardware and destination recorded. Mac
   * (byo-mac) rows are unaffected.
   */
  pendingCertification?: true;
};

/** NVIDIA GPU servers (SGLang or vLLM); machine class id "g4". */
const G4 = ["g4"] as const satisfies readonly FleetMachineClass[];
/** Mac llama.cpp. */
const BYO_MAC = ["byo-mac"] as const satisfies readonly FleetMachineClass[];
/** Phone node (llama.rn). */
const BYO_PHONE = ["byo-phone"] as const satisfies readonly FleetMachineClass[];
/** Same id on Mac and on a GPU server (GPU recipe added later, certified separately). */
const G4_AND_MAC = ["g4", "byo-mac"] as const satisfies readonly FleetMachineClass[];

export const FLEET_MODEL_RECIPES: readonly FleetModelRecipe[] = [
  {
    id: "gpt-oss-120b",
    label: "OpenAI gpt-oss-120b",
    runtimes: ["sglang", "vllm"],
    machineClasses: G4,
    sortOrder: 10,
  },
  {
    id: "laguna-s-2.1",
    label: "Poolside Laguna S 2.1",
    runtimes: ["sglang", "vllm"],
    machineClasses: G4,
    sortOrder: 20,
  },
  {
    id: "qwen3.5-122b-a10b",
    label: "Qwen3.5-122B-A10B",
    runtimes: ["sglang"],
    machineClasses: G4,
    sortOrder: 30,
  },
  {
    id: "qwen3-coder-next",
    label: "Qwen3-Coder-Next",
    runtimes: ["sglang", "vllm", "llamacpp"],
    // Mac: pinned GGUF, 64 GB tier only (shared/mac-catalog.ts).
    machineClasses: G4_AND_MAC,
    sortOrder: 40,
  },
  {
    id: "qwen3-next-80b-a3b-thinking",
    label: "Qwen3-Next-80B Thinking",
    runtimes: ["vllm"],
    machineClasses: G4,
    sortOrder: 50,
  },
  {
    id: "puzzle-75b-a9b",
    label: "Nemotron Puzzle 75B-A9B",
    runtimes: ["vllm"],
    machineClasses: G4,
    sortOrder: 60,
  },
  {
    id: "mistral-small-4",
    label: "Mistral Small 4 119B-A6.5B",
    runtimes: ["sglang", "vllm"],
    machineClasses: G4,
    sortOrder: 70,
  },
  {
    id: "minimax-m2.7",
    label: "MiniMax M2.7 NVFP4",
    runtimes: ["sglang", "vllm"],
    machineClasses: G4,
    minGpus: 2,
    minVramGb: 96,
    sortOrder: 80,
  },
  {
    id: "gpt-oss-20b",
    label: "OpenAI gpt-oss-20b",
    runtimes: ["vllm", "llamacpp"],
    // Mac: pinned MXFP4 GGUF (shared/mac-catalog.ts).
    machineClasses: G4_AND_MAC,
    minVramGb: 24,
    pendingCertification: true,
    sortOrder: 11,
  },
  {
    id: "gemma-4-12b",
    label: "Gemma 4 12B",
    runtimes: ["vllm", "llamacpp"],
    // Mac: pinned QAT Q4_0 GGUF (shared/mac-catalog.ts).
    machineClasses: G4_AND_MAC,
    minVramGb: 24,
    pendingCertification: true,
    sortOrder: 12,
  },
  {
    id: "nemotron-3.5-super-vl",
    label: "NVIDIA Nemotron 3.5 Super VL (NVFP4)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minVramGb: 96,
    pendingCertification: true,
    sortOrder: 13,
  },
  {
    // Self-host certification recipe: RedHatAI NVFP4 on 1x B300 288GB, vLLM 0.34.0
    // (own venv, shared/vllm-engine-pins.ts). Distinct from the `glm-5.3-flash` id.
    id: "glm-5.3-flash-selfhost",
    label: "GLM-5.3-Flash NVFP4 (self-host)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minVramGb: 288,
    defaultMachineIds: ["b300-288"],
    pendingCertification: true,
    sortOrder: 14,
  },
  {
    // Self-host certification recipe: official DeepSeek-V4-Flash-0731 (FP8, FP4 experts) on
    // 1x B300 288GB, vLLM 0.34.0 (own venv). Not the DeepSeek V4.1 Flash id.
    id: "deepseek-v4-flash-0731-selfhost",
    label: "DeepSeek-V4-Flash-0731 (self-host)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minVramGb: 288,
    defaultMachineIds: ["b300-288"],
    pendingCertification: true,
    sortOrder: 15,
  },
  {
    // Self-host recipe: NVIDIA's NVFP4 checkpoint (328 GiB) on 2x B300 288GB, vLLM 0.34.0 (own
    // venv). Not yet started on a machine: launch pages say so (shared/first-start-notice.ts).
    // Distinct from the hosted `nemotron-3-ultra-550b-a55b` id.
    id: "nemotron-3-ultra-selfhost",
    label: "NVIDIA Nemotron 3 Ultra NVFP4 (self-host)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minGpus: 2,
    minVramGb: 288,
    defaultMachineIds: ["b300-576"],
    pendingCertification: true,
    sortOrder: 16,
  },
  {
    // Gemma 4 31B dense on GPU servers (vLLM). Separate ids from the Mac `gemma-4-31b`
    // (text-only QAT Q4_0 GGUF), which keeps its row, artifact and license unchanged: the
    // GPU checkpoints carry the vision tower, a different quantization and a hosting license.
    // BF16 (google/gemma-4-31B-it, ~58 GiB): 1x 96 GB up to 262,144, 80 GB cards up to 65,536.
    id: "gemma-4-31b-bf16",
    label: "Gemma 4 31B (GPU, full precision)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minVramGb: 80,
    pendingCertification: true,
    sortOrder: 16,
  },
  {
    // FP8 (RedHatAI/gemma-4-31B-it-FP8-dynamic, ~31 GiB) for 48 GB FP8 cards (L40S) and up.
    // FP8 needs Ada / Hopper / Blackwell: A6000 and A100 are refused by the capacity table.
    id: "gemma-4-31b-fp8",
    label: "Gemma 4 31B (GPU, 8-bit)",
    runtimes: ["vllm"],
    machineClasses: G4,
    minVramGb: 48,
    pendingCertification: true,
    sortOrder: 17,
  },
  {
    id: "pi05",
    label: "Physical Intelligence π0.5",
    runtimes: ["sglang"],
    machineClasses: G4,
    minGpus: 1,
    minVramGb: 24,
    defaultMachineIds: ["l4-24", "rtx3090-24"],
    serve: "actions",
    sortOrder: 90,
  },
  {
    id: "qwen3-omni-30b-a3b",
    label: "Qwen3-Omni 30B-A3B",
    runtimes: ["vllm", "llamacpp"],
    machineClasses: [...G4, ...BYO_MAC],
    minGpus: 1,
    sortOrder: 85,
  },
  {
    id: "laguna-xs-2.1",
    label: "Poolside Laguna XS 2.1",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 110,
  },
  {
    id: "qwen3.5-4b",
    label: "Qwen3.5 4B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 120,
  },
  {
    id: "qwen3.5-27b",
    label: "Qwen3.5 27B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 130,
  },
  {
    id: "qwen3.6-27b",
    label: "Qwen3.6 27B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 140,
  },
  {
    id: "qwen3.8-27b",
    label: "Qwen3.8 27B",
    runtimes: ["mlx", "llamacpp", "vllm"],
    machineClasses: G4_AND_MAC,
    // GPU server: official FP8 checkpoint on vLLM (pending certification).
    minVramGb: 48,
    pendingCertification: true,
    sortOrder: 145,
  },
  {
    id: "qwen3.6-35b-a3b",
    label: "Qwen3.6 35B-A3B",
    runtimes: ["mlx", "llamacpp", "vllm"],
    machineClasses: G4_AND_MAC,
    // GPU server: official FP8 checkpoint on vLLM (pending certification).
    minVramGb: 48,
    pendingCertification: true,
    sortOrder: 150,
  },
  {
    id: "gemma-4-26b-a4b",
    label: "Gemma 4 26B-A4B",
    runtimes: ["llamacpp", "vllm"],
    machineClasses: G4_AND_MAC,
    // GPU server: BF16 checkpoint (~52 GB) on vLLM (pending certification).
    minVramGb: 80,
    pendingCertification: true,
    sortOrder: 160,
  },
  {
    id: "iquest-coder-v1-14b-thinking",
    label: "iQuest Coder v1 14B Thinking",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 170,
  },
  {
    id: "devstral-small-2",
    label: "Devstral Small 2",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 180,
  },
  {
    id: "north-mini-code-1.0",
    label: "North Mini Code 1.0",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 190,
  },
  {
    id: "north-mini-code-1.0-iq3",
    label: "North Mini Code 1.0 IQ3",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 191,
  },
  {
    id: "nemotron-cascade-2",
    label: "Nemotron Cascade 2 30B-A3B Q4_K_S",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 194,
  },
  {
    id: "bonsai-2",
    label: "Ternary Bonsai 2 27B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 193,
  },
  {
    id: "qwen3-coder-30b-a3b",
    label: "Qwen3-Coder 30B-A3B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 195,
  },
  {
    id: "qwen3-coder-30b-a3b-iq3",
    label: "Qwen3-Coder 30B-A3B IQ3",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 196,
  },
  {
    id: "deepseek-coder-v2-lite",
    label: "DeepSeek-Coder-V2-Lite",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 197,
  },
  {
    id: "glm-4.7-flash",
    label: "GLM-4.7-Flash",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 198,
  },
  {
    id: "glm-4.7-flash-iq3",
    label: "GLM-4.7-Flash IQ3",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 199,
  },
  {
    id: "qwen3-14b",
    label: "Qwen3 14B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 200,
  },
  {
    id: "ministral-3-14b",
    label: "Ministral 3 14B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 201,
  },
  {
    id: "mellum2-12b-thinking",
    label: "Mellum2 12B Thinking",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 202,
  },
  {
    id: "qwen1.5b",
    label: "Qwen2.5 1.5B",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 203,
  },
  {
    id: "qwen3.5-2b",
    label: "Qwen3.5 2B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 204,
  },
  {
    id: "llama3.1-8b",
    label: "Llama 3.1 8B Instruct",
    runtimes: ["mlx", "llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 205,
  },
  // Mac catalog additions (shared/mac-catalog.ts, 2026-11-27). llama.cpp GGUF only.
  {
    id: "qwen3.5-9b",
    label: "Qwen3.5 9B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 206,
  },
  {
    id: "gemma-4-e4b",
    label: "Gemma 4 E4B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 207,
  },
  {
    id: "gemma-4-31b",
    label: "Gemma 4 31B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 208,
  },
  {
    id: "mellum2.1-12b-thinking",
    label: "Mellum 2.1 12B Thinking",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 209,
  },
  {
    // Public build only (oss/overrides): Mac llama.cpp on the llama-latest runtime.
    id: "inkling-2-mini",
    label: "Inkling 2 Mini",
    runtimes: ["llamacpp"],
    machineClasses: BYO_MAC,
    sortOrder: 215,
  },
  {
    id: "qwen2.5-1.5b",
    label: "Qwen2.5 1.5B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_PHONE,
    sortOrder: 210,
  },
  {
    id: "qwen2.5-0.5b",
    label: "Qwen2.5 0.5B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_PHONE,
    sortOrder: 220,
  },
  {
    id: "qwen2.5-3b",
    label: "Qwen2.5 3B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_PHONE,
    sortOrder: 230,
  },
  {
    id: "llama-3.2-1b",
    label: "Llama 3.2 1B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_PHONE,
    sortOrder: 240,
  },
  {
    id: "llama-3.2-3b",
    label: "Llama 3.2 3B",
    runtimes: ["llamacpp"],
    machineClasses: BYO_PHONE,
    sortOrder: 250,
  },
  {
    id: "wan2.2-ti2v-5b",
    label: "Wan 2.2 TI2V-5B",
    runtimes: ["mlx"],
    machineClasses: BYO_MAC,
    serve: "video",
    sortOrder: 260,
  },
];

const BY_ID = new Map(FLEET_MODEL_RECIPES.map((r) => [r.id, r]));

/**
 * Decision (2026-11-26): Mac users run llama.cpp only. The "mlx" entries in
 * the recipe rows above stay (the MLX implementation is hidden, not removed), but
 * every runtime list a person sees goes through this and never shows MLX.
 */
export function customerVisibleRuntimes(
  runtimes: readonly FleetModelRuntime[],
): FleetModelRuntime[] {
  return runtimes.filter((r) => r !== "mlx");
}

export function getFleetModelRecipe(id: string): FleetModelRecipe | undefined {
  return BY_ID.get(String(id || "").trim().toLowerCase());
}

/** True for a GPU server recipe not yet certified (informational; see `pendingCertification`). */
export function isPendingCertification(id: string): boolean {
  return getFleetModelRecipe(id)?.pendingCertification === true;
}

/** Runtime × machine_class pairs implied by a recipe (invalid pairs skipped). */
export function recipeCompatRows(
  recipe: FleetModelRecipe,
): Array<{ runtime: FleetModelRuntime; machineClass: FleetMachineClass }> {
  const out: Array<{
    runtime: FleetModelRuntime;
    machineClass: FleetMachineClass;
  }> = [];
  for (const runtime of recipe.runtimes) {
    for (const machineClass of recipe.machineClasses) {
      if (runtime === "llamacpp" && machineClass === "g4") continue;
      if (runtime === "mlx" && machineClass !== "byo-mac") continue;
      if (
        (runtime === "sglang" || runtime === "vllm") &&
        machineClass !== "g4"
      ) {
        continue;
      }
      out.push({ runtime, machineClass });
    }
  }
  return out;
}

export function recipeIdsForRuntime(
  runtime: "sglang" | "vllm",
): readonly string[] {
  return FLEET_MODEL_RECIPES.filter(
    (r) =>
      r.runtimes.includes(runtime) &&
      r.machineClasses.includes("g4") &&
      r.serve !== "actions" &&
      r.serve !== "video",
  ).map((r) => r.id);
}

export function recipeActionIds(): readonly string[] {
  return FLEET_MODEL_RECIPES.filter((r) => r.serve === "actions").map(
    (r) => r.id,
  );
}

export function recipeByoIds(): readonly string[] {
  return FLEET_MODEL_RECIPES.filter(
    (r) =>
      r.runtimes.includes("llamacpp") &&
      (r.machineClasses.includes("byo-mac") ||
        r.machineClasses.includes("byo-phone")),
  ).map((r) => r.id);
}

export function recipeModelIds(): readonly string[] {
  return FLEET_MODEL_RECIPES.map((r) => r.id);
}

export function recipeMinGpus(id: string): number {
  return getFleetModelRecipe(id)?.minGpus ?? 1;
}

export function recipeFitsGpuCount(
  modelId: string,
  gpuCount: number,
): boolean {
  return recipeMinGpus(modelId) <= Math.max(0, Math.floor(gpuCount));
}

/** GPU server chat models need 96GB unless the recipe sets minVramGb. */
export function recipeMinVramGb(id: string): number {
  const recipe = getFleetModelRecipe(id);
  if (typeof recipe?.minVramGb === "number") return recipe.minVramGb;
  if (recipe?.machineClasses.includes("g4")) return 96;
  return 0;
}

export function recipeServeKind(id: string): "chat" | "actions" | "video" {
  const serve = getFleetModelRecipe(id)?.serve;
  if (serve === "actions" || serve === "video") return serve;
  return "chat";
}
