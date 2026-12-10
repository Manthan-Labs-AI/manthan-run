/**
 * What this llama.cpp process actually spawned for the active preset.
 * Benchmarks read this off the worker heartbeat. It is not the binary pin.
 */
export type LlamaPresetRuntime = {
  /** --swa-full. Mellum coding preset only. */
  swaFull: boolean;
  /** Slots this preset will start. Mellum coding is 1. */
  parallel: number;
  flashAttn: string;
  cacheTypeK: string;
  cacheTypeV: string;
  /** Native context the preset is built for, tokens per slot. */
  ctx: number;
};
