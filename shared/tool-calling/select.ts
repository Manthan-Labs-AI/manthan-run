import type { ModelAdapterId, ModelToolAdapter } from "./types";
import { capabilitiesForModelRef } from "../model-capabilities";
import { devstralAdapter } from "./adapters/devstral";
import { hermesAdapter, qwenAdapter } from "./adapters/qwen";
import { llamaAdapter } from "./adapters/llama";
import { cohereAdapter } from "./adapters/cohere";
import { gemma4Adapter } from "./adapters/gemma4";
import { lagunaAdapter } from "./adapters/laguna";
import { genericAdapter } from "./adapters/generic";

const ADAPTERS: Record<ModelAdapterId, ModelToolAdapter> = {
  devstral: devstralAdapter,
  qwen: qwenAdapter,
  hermes: hermesAdapter,
  llama: llamaAdapter,
  cohere: cohereAdapter,
  gemma4: gemma4Adapter,
  laguna: lagunaAdapter,
  generic: genericAdapter,
};

/** Pick the adapter named by the recipe. Unconfigured ids do not guess. */
export function selectModelToolAdapter(
  modelId?: string | null,
): ModelToolAdapter {
  const caps = capabilitiesForModelRef(modelId);
  if (!caps.configured || caps.tool_parser === "none" || caps.tool_parser === "generic") {
    return ADAPTERS.generic;
  }
  return ADAPTERS[caps.tool_parser] || ADAPTERS.generic;
}

export function getModelToolAdapter(id: ModelAdapterId): ModelToolAdapter {
  return ADAPTERS[id] || ADAPTERS.generic;
}
