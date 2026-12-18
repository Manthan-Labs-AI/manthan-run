import { apiCredential } from "./machine-credential";
import { sharedCallerMachine } from "./caller-cache-scope";
import {
  createOutputTail,
  isRuntimeLibraryMissing,
  missingDylibFromOutput,
  runtimeLibraryMissingMessage,
} from "./llama-startup-diagnosis";
import { LLAMA_VENDOR, LLAMA_VENDORS, type LlamaVendor } from "./llama-vendor-bundle";
import { isHuggingFaceHost } from "./hf-host";
import {
  ensureBundledLlamaRuntime,
  llamaRuntimeIdForModel,
  locateBundledRuntimeBins,
} from "./llama-bundled-runtime";
import { LATEST_LLAMA_RUNTIME_ID } from "../../../shared/llama-runtimes";
import { DEFAULT_LLAMA_RUNTIME_ID, llamaRuntimeSpec } from "../../../shared/llama-runtimes";
import { createHash } from "node:crypto";
import {
  mkdirSync,
  existsSync,
  readFileSync,
  renameSync,
  chmodSync,
  copyFileSync,
  readdirSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { basename, join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { homedir, hostname, totalmem } from "node:os";
import { spawnSync } from "node:child_process";
import type { Subprocess } from "bun";
import { loadMlxRuntime, shardingP2p, shardingPeer, shardingPolicy, shardingRelay, videoWorker } from "./extension-ports";
import { isLocalhostHost, tcpPortListening, tcpReachable } from "./net-probe";
import { shardedModelId, type ShardRole } from "./shard-role";
import { classifyKvDrop, slotTimeline } from "./slot-timeline";
import { noteStartupFailure } from "./slot-kv-guard";
import { clearSlotConversationMarks } from "./base-prefix-cache";
import {
  llamaSpecExtraArgs,
  llamaSpecLabel,
  speculativeDecodingEnabled,
} from "./llama-spec";
import {
  detectMachineCapabilities,
  isGptOss120bVllmModel,
  isGptOssLocalReasoningModel,
  gptOssTemplateReasoningEffort,
  isInkling2Model,
  isMinimaxM27Model,
  logRuntimeSelection,
  presetSupportsVllm,
  hasExplicitG4VllmRecipe,
  selectInferenceRuntime,
} from "./capabilities";
import { isGemma4Model } from "./capabilities";
import {
  backendReasoningEffort,
  capabilitiesForModelRef,
  inkling2TemplateReasoningEffort,
} from "../../../shared/model-capabilities";
import {
  artifactStampMatches,
  artifactStampPath,
  type ArtifactStamp,
} from "../../../shared/artifact-stamp";
import {
  LLAMA_CPP_BASELINE,
  formatLlamaCppBaseline,
  isManthanSlotCkptPin,
  llamaCppRuntimeMeta,
} from "../../../shared/llama-cpp-baseline";
import type { LlamaPresetRuntime } from "../../../shared/llama-preset-runtime";
import { getModelNativeLimits } from "../../../shared/model-limits";
import {
  estimateKvBytesForSlot,
  metalOffloadArgv,
  planMetalMemory,
} from "../../../shared/metal-memory-plan";
import { createMetalBudgetLogScanner, setActiveMacWeights } from "./mac-hardware";
import { ensureCatalogBuild, macCatalogBuildForPreset } from "./mac-catalog-build";
import { engineConsoleLabel, isLocalMode, isOffline, offlineRefusal } from "./run-mode";
import {
  aria2Program,
  cachedModelLine,
  curlDownload,
  DownloadProgress,
  downloadDebug,
  downloadSourceName,
  formatBytes,
  plainDownloadWording,
} from "./model-download";
import { getMacCatalogEntry } from "../../../shared/mac-catalog";
import { macPracticalCtxCap } from "../../../shared/mac-memory-model";
import {
  createLlamaOffloadLogScanner,
  llamaPerfLabelFromArgv,
  metalOffloadVerifyLines,
  summarizeLlamaSpawnArgv,
} from "../../../shared/metal-offload-verify";
import { GPT_OSS_120B_VLLM, LAGUNA_S_21_NVFP4_VLLM, MINIMAX_M27_VLLM, MISTRAL_SMALL_4_VLLM, PUZZLE_VLLM, QWEN3_CODER_NEXT_VLLM, QWEN3_NEXT_THINKING_VLLM } from "./runtimes/vllm";
import { QWEN3_OMNI_30B_VLLM } from "./runtimes/vllm-omni";
import {
  assertModelLoadable,
  isPresetAvailableOnBinary,
  listPresetAvailability,
  llamaBinarySupportsArchitecture,
  NEWER_LLAMA_RUNTIME_REASON,
  readGgufArchitecture,
  requiredArchitectureForPreset,
  type PresetAvailability,
} from "../../../shared/llama-capabilities";
import {
  ensurePrismBonsaiBins,
  llamaBinMatchesFlavor,
  llamaRuntimeFlavor,
  PRISM_LLAMA_TAG,
  prismBonsaiDir,
  type LlamaRuntimeFlavor,
} from "./prism-bonsai-runtime";
import { machoMinos } from "./macho-minos";
import { lagunaDflashSkipReason, macDeveloperToolsInstalled } from "./dev-toolchain";
import {
  cancelReasonRequiresErase,
  preserveSlotOnStopEnabled,
  resolveCacheReuseDefault,
} from "../../../shared/manthan-context-auto";
import {
  killProcessTree,
  sweepInferPoolInference,
} from "../../../shared/process-kill";
import { engineOwnsGroup, killEngineNow, trackEngine } from "./engine-process";
import {
  keepLlamaEnabled,
  listLlamaServerProcs,
  parseLlamaArgs,
  tryAttachFullRuntime,
  tryAttachHelperGgml,
  tryAttachLeaderRuntime,
  writeHelperState,
  writeLeaderState,
} from "./keep-llama";
import {
  agentChildStdio,
  agentQuietMode,
  EngineStartProgress,
  engineDebug,
  engineLoadedLine,
  engineMemoryWarningLine,
  engineOffloadWarningLine,
  engineRetryLine,
  plainEngineWording,
} from "./quiet-console";
import type { Distribution } from "../../../shared/release-channels";
import { pruneSlotCacheDir } from "./slot-cache-prune";
import {
  isEnterpriseUxActive,
  setUxDownloadProgress,
  setUxStage,
} from "./enterprise-ux";
import { manthanStateDir } from "../../../shared/state-dir";

const AGENT_DIR = dirname(fileURLToPath(import.meta.url));
const DEVSTRAL_TOOLS_JINJA = join(
  AGENT_DIR,
  "..",
  "chat-templates",
  "devstral-small-2507.jinja",
);

function attachLifecycle(
  child: Subprocess,
  lifecycle: { ownGroup?: boolean } = {},
): (opts?: { force?: boolean }) => void {
  const keep = keepLlamaEnabled();
  // Local mode: the engine leads its own process group and is recorded (engine-process.ts). It is
  // stopped by pid and group, never through a process listing, and the agent's own signal
  // shutdown (index.ts) owns the bounded stop, so no signal hook is added here.
  const ownGroup = lifecycle.ownGroup === true;
  const killChild = () => {
    if (ownGroup) {
      killEngineNow(child, true);
      return;
    }
    const pid = child.pid;
    if (pid) {
      killProcessTree(pid, "SIGTERM");
      killProcessTree(pid, "SIGKILL");
    }
    try {
      child.kill();
    } catch {
      // ignore
    }
  };
  if (keep) {
    console.log(
      `[llama] MANTHAN_KEEP_LLAMA=1 - will not kill pid ${child.pid ?? "?"} on agent exit`,
    );
    // No process signal hooks - index.ts shutdown skips sweep when keep is on.
    return (opts?: { force?: boolean }) => {
      if (!opts?.force) {
        console.log(
          `[llama] MANTHAN_KEEP_LLAMA=1 - leave pid ${child.pid ?? "?"} running (stop it with: kill ${child.pid ?? "<pid>"})`,
        );
        return;
      }
      killChild();
    };
  }
  const stop = (_opts?: { force?: boolean }) => killChild();
  const onExit = () => stop();
  if (ownGroup) {
    process.on("exit", onExit);
    return (opts?: { force?: boolean }) => {
      stop(opts);
      process.off("exit", onExit);
    };
  }
  const onSig = () => {
    stop();
    // Also sweep orphans if caffeinate/reparent left llama outside this tree.
    sweepInferPoolInference({ signal: "SIGTERM" });
    sweepInferPoolInference({ signal: "SIGKILL", alsoPathLlama: true });
    process.exit(130);
  };
  process.on("exit", onExit);
  process.on("SIGINT", onSig);
  process.on("SIGTERM", onSig);
  return (opts?: { force?: boolean }) => {
    stop(opts);
    process.off("exit", onExit);
    process.off("SIGINT", onSig);
    process.off("SIGTERM", onSig);
  };
}

export type ModelPreset = {
  id: string;
  filename: string;
  url: string;
  /** Optional speculative-decoding draft (e.g. Qwen3.6 MTP head GGUF). */
  draftFilename?: string;
  draftUrl?: string;
  /** --spec-type when the draft is active (default draft-mtp). */
  draftSpecType?: string;
  /**
   * vLLM / HF recipe (Linux NVIDIA). GGUF fields above remain for llama.cpp.
   * When runtime=vLLM, agent skips GGUF download and uses hfRepo.
   */
  vllm?: {
    hfRepo: string;
    servedModelName?: string;
    extraArgs?: string[];
    toolParser?: string;
    reasoningParser?: string;
    minVllm?: string;
  };
  /**
   * Identity beyond model + quant. When set, a cached file is reused only
   * if its sidecar matches this source, revision, and URL.
   */
  artifact?: {
    source: string;
    revision: string;
  };
  /**
   * Keep the full sliding-window KV, not just the recent window.
   * Required for agent prefix reuse on architectures like Mellum.
   */
  swaFull?: boolean;
  /** Hard cap on llama --parallel for this preset. Unset follows LLAMA_PARALLEL. */
  maxParallel?: number;
  /**
   * Bundled llama.cpp runtime id (shared/llama-runtimes.ts) this preset needs. Overrides the
   * Mac catalog entry; unset follows the catalog, then the default runtime.
   */
  llamaRuntime?: string;
};

const QWEN36_MTP_DRAFT = {
  draftFilename: "mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf",
  draftUrl:
    "https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/5c2410d71524f4f72b023ce8daf7a80528226d5f/mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf",
  draftSpecType: "draft-mtp",
} as const;

const QWEN36_27B_MTP_DRAFT = {
  draftFilename: "mtp-Qwen_Qwen3.6-27B-Q8_0.gguf",
  draftUrl:
    "https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF/resolve/4612927928b49982f8319dc3e2e6f62b9b73b192/mtp-Qwen_Qwen3.6-27B-Q8_0.gguf",
  draftSpecType: "draft-mtp",
} as const;

/**
 * Laguna XS 2.1 DFlash draft (Q8_0 GGUF from official HF safetensors).
 * Speeds decode; not prefill/TTFT.
 *
 * NOT the Lucebox `qwen35-dflash-draft` file - that engine arch never loads in
 * llama.cpp. Produce this file + Poolside llama.cpp@laguna via:
 *   bun run llama:laguna-dflash
 * Stock b10223 has Laguna *target* support only; Laguna DFlash needs the fork.
 */
const LAGUNA_XS_DFLASH_DRAFT = {
  // Prefer Q8_0 when present; setup also produces BF16. See lagunaDflashDraftPath().
  draftFilename: "Laguna-XS-2.1-DFlash-Q8_0.gguf",
  draftSpecType: "draft-dflash",
} as const;
const LAGUNA_XS_DFLASH_DRAFT_FALLBACKS = [
  "Laguna-XS-2.1-DFlash-Q8_0.gguf",
  "Laguna-XS-2.1-DFlash-BF16.gguf",
] as const;

/**
 * IQuest 14B has no MTP/DFlash head - use same-vocab 7B Thinking as
 * `--spec-type draft-simple` (leader-local draft; target can stay RPC-sharded).
 */
const IQUEST_7B_DRAFT = {
  draftFilename: "IQuest-Coder-V1-7B-Thinking-Q4_K_M.gguf",
  draftUrl:
    "https://huggingface.co/xhxlb/IQuest-Coder-V1-7B-Thinking-GGUF/resolve/922cc3c118b1c39ee1c6696935cb70f68060f7b0/IQuest-Coder-V1-7B-Thinking-Q4_K_M.gguf",
  draftSpecType: "draft-simple",
} as const;

/**
 * Gemma 4 26B-A4B MTP drafter (arch gemma4-assistant).
 * Unsloth MTP/ + llama.cpp --spec-type draft-mtp (b10223+).
 */
const GEMMA4_MTP_DRAFT = {
  draftFilename: "mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
  draftUrl:
    "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
  draftSpecType: "draft-mtp",
} as const;

/** Pass MODEL=laguna-xs-2.1 | qwen3.6-27b | qwen3.5-27b | … (or a .gguf path / https URL). */
export const MODEL_PRESETS: Record<string, ModelPreset> = {
  /**
   * Default coding / agent model - Qwen3.6-27B dense (~18GB Q4_K_M).
   * Architecture qwen35 (llama.cpp b10223+). Hybrid Gated DeltaNet + attention.
   * MTP draft when LLAMA_SPEC=1.
   */
  "qwen3.6-27b": {
    id: "qwen3.6-27b",
    filename: "Qwen_Qwen3.6-27B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.6-27B-GGUF/resolve/4612927928b49982f8319dc3e2e6f62b9b73b192/Qwen_Qwen3.6-27B-Q4_K_M.gguf",
    ...QWEN36_27B_MTP_DRAFT,
  },
  /**
   * Qwen3.8-27B dense (~17.4GB Q4_K_M). Architecture qwen35.
   * Text and image. No MTP head is published in the GGUF repo.
   */
  "qwen3.8-27b": {
    id: "qwen3.8-27b",
    filename: "Qwen3.8-27B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen3.8-27B-GGUF/resolve/87410e7b9a5c21e6ca70c0c9cc5237de909fe621/Qwen3.8-27B-Q4_K_M.gguf",
  },
  /**
   * Sidecar context model - Qwen3.5-4B dense (~2.7GB Q4_K_M). Architecture qwen35.
   * Run as a separate full agent (GPU by default): bun run agent:sidecar
   */
  "qwen3.5-4b": {
    id: "qwen3.5-4b",
    filename: "Qwen3.5-4B-Q4_K_M.gguf",
    url: "https://huggingface.co/jc-builds/Qwen3.5-4B-Q4_K_M-GGUF/resolve/816bbda2c1aa35e679d6146eccda1302f460473a/Qwen3.5-4B-Q4_K_M.gguf",
  },
  /** Alias */
  "qwen3.5-4b-sidecar": {
    id: "qwen3.5-4b",
    filename: "Qwen3.5-4B-Q4_K_M.gguf",
    url: "https://huggingface.co/jc-builds/Qwen3.5-4B-Q4_K_M-GGUF/resolve/816bbda2c1aa35e679d6146eccda1302f460473a/Qwen3.5-4B-Q4_K_M.gguf",
  },
  /**
   * Qwen3.5-27B dense (~18GB Q4_K_M). Architecture qwen35.
   */
  "qwen3.5-27b": {
    id: "qwen3.5-27b",
    filename: "Qwen_Qwen3.5-27B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.5-27B-GGUF/resolve/d7b113c40283f4d99f4eb0ec20d126ad653cc736/Qwen_Qwen3.5-27B-Q4_K_M.gguf",
  },
  /** Alias */
  "qwen3.5": {
    id: "qwen3.5-27b",
    filename: "Qwen_Qwen3.5-27B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.5-27B-GGUF/resolve/d7b113c40283f4d99f4eb0ec20d126ad653cc736/Qwen_Qwen3.5-27B-Q4_K_M.gguf",
  },
  /**
   * Qwen3.6-35B-A3B (35B MoE, ~3B active, ~22.3GB Q4).
   * Architecture qwen35moe. Ships MTP head for --spec-type draft-mtp.
   */
  "qwen3.6-35b-a3b": {
    id: "qwen3.6-35b-a3b",
    filename: "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/5c2410d71524f4f72b023ce8daf7a80528226d5f/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  /** Alias */
  "qwen3.6": {
    id: "qwen3.6-35b-a3b",
    filename: "Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF/resolve/5c2410d71524f4f72b023ce8daf7a80528226d5f/Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  /**
   * Tighter quant (~17.7GB) - fits a single 32GB Mac (no sharding needed).
   * Unsloth dynamic Q3; same MTP draft head applies.
   */
  "qwen3.6-35b-a3b-q3": {
    id: "qwen3.6-35b-a3b-q3",
    filename: "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  /**
   * North Mini Code 1.0 (30B-A3B MoE, ~19GB Q4).
   * Architecture cohere2moe (llama.cpp b9626+; Manthan pin b10223 has it).
   */
  "north-mini-code-1.0": {
    id: "north-mini-code-1.0",
    filename: "North-Mini-Code-1.0-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/North-Mini-Code-1.0-GGUF/resolve/6ff6563002170723a6f7a672bf4c99775be6c0dd/North-Mini-Code-1.0-Q4_K_M.gguf",
  },
  /** Alias */
  "north-mini-code": {
    id: "north-mini-code-1.0",
    filename: "North-Mini-Code-1.0-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/North-Mini-Code-1.0-GGUF/resolve/6ff6563002170723a6f7a672bf4c99775be6c0dd/North-Mini-Code-1.0-Q4_K_M.gguf",
  },
  /**
   * Same North model, Unsloth UD-IQ3_S (~12.8GB). Q4 is ~19GB and does not
   * fit a 24GB Mac. 36 of 49 layers slide at 4096, so 131k Q8 KV is ~2GB.
   */
  "north-mini-code-1.0-iq3": {
    id: "north-mini-code-1.0-iq3",
    filename: "North-Mini-Code-1.0-UD-IQ3_S.gguf",
    url: "https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF/resolve/e306bb4bf0df610f5471d97a01de2b6e0b24d356/North-Mini-Code-1.0-UD-IQ3_S.gguf",
  },
  "north-mini-code-iq3": {
    id: "north-mini-code-1.0-iq3",
    filename: "North-Mini-Code-1.0-UD-IQ3_S.gguf",
    url: "https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF/resolve/e306bb4bf0df610f5471d97a01de2b6e0b24d356/North-Mini-Code-1.0-UD-IQ3_S.gguf",
  },
  /**
   * Qwen3-Coder 30B-A3B Instruct (~18.6GB Q4_K_M, arch qwen3moe, ~3B active).
   * Mac / BYO llama.cpp only. Distinct from G4 `qwen3-coder-next` (80B FP8).
   * Native ctx 262k; agent:auto sizes KV to device RAM.
   */
  "qwen3-coder-30b-a3b": {
    id: "qwen3-coder-30b-a3b",
    filename: "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
  },
  /** Aliases */
  "qwen3-coder-30b": {
    id: "qwen3-coder-30b-a3b",
    filename: "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
  },
  "qwen3-coder-30b-a3b-instruct": {
    id: "qwen3-coder-30b-a3b",
    filename: "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
  },
  /**
   * Same coder, Unsloth UD-IQ3_XXS (~12.8GB). For a 24GB Mac: the 18.6GB Q4
   * leaves no room for a 64k cache. Full attention, so the prompt cache holds.
   * Instruct: thinking stays off unless the client asks.
   */
  "qwen3-coder-30b-a3b-iq3": {
    id: "qwen3-coder-30b-a3b-iq3",
    filename: "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
  },
  "qwen3-coder-30b-iq3": {
    id: "qwen3-coder-30b-a3b-iq3",
    filename: "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf",
  },
  /**
   * DeepSeek-Coder-V2-Lite-Instruct (16B MoE, ~2.4B active, ~10.4GB Q4_K_M).
   * Must be a current DeepSeek2 GGUF: head_count_kv=1, key_length=576,
   * value_length=512, key_length_mla=192, value_length_mla=128, split
   * attn_k_b / attn_v_b. The 2024 bartowski file lacks those and expands KV.
   * Local name differs so that old file is not reused. Thinking stays off.
   */
  "deepseek-coder-v2-lite": {
    id: "deepseek-coder-v2-lite",
    filename: "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-mla.gguf",
    url: "https://huggingface.co/vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF/resolve/main/deepseek-coder-v2-lite-instruct-q4_k_m.gguf",
    artifact: {
      source: "vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF",
      revision: "mla-2026-07-30",
    },
  },
  "deepseek-coder-v2-lite-instruct": {
    id: "deepseek-coder-v2-lite",
    filename: "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-mla.gguf",
    url: "https://huggingface.co/vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF/resolve/main/deepseek-coder-v2-lite-instruct-q4_k_m.gguf",
    artifact: {
      source: "vwdvaan/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M-GGUF",
      revision: "mla-2026-07-30",
    },
  },
  /**
   * GLM-4.7-Flash (30B-A3B MoE, ~18.3GB Q4_K_M, arch glm4moe).
   * Mac / BYO llama.cpp only (stock b10223 has glm4moe). Native ctx ~198k.
   * Unsloth: disable repeat penalty (INFER_REPETITION_PENALTY=1) for best quality.
   */
  "glm-4.7-flash": {
    id: "glm-4.7-flash",
    filename: "GLM-4.7-Flash-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf",
  },
  /** Aliases */
  "glm-4.7": {
    id: "glm-4.7-flash",
    filename: "GLM-4.7-Flash-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf",
  },
  "glm4.7-flash": {
    id: "glm-4.7-flash",
    filename: "GLM-4.7-Flash-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-Q4_K_M.gguf",
  },
  /**
   * Same GLM, Unsloth UD-IQ3_XXS (~12.9GB). Q4 is ~18.3GB and does not leave
   * room for 64k+ Q8 KV on a 24GB Mac. Full attention (MLA); cache holds.
   */
  "glm-4.7-flash-iq3": {
    id: "glm-4.7-flash-iq3",
    filename: "GLM-4.7-Flash-UD-IQ3_XXS.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-UD-IQ3_XXS.gguf",
  },
  "glm-4.7-iq3": {
    id: "glm-4.7-flash-iq3",
    filename: "GLM-4.7-Flash-UD-IQ3_XXS.gguf",
    url: "https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF/resolve/0d32489ecb9db6d2a4fc93bd27ef01519f95474d/GLM-4.7-Flash-UD-IQ3_XXS.gguf",
  },
  /**
   * Qwen3-14B (~9.0GB Q4_K_M, arch qwen3, dense).
   * Mac / BYO llama.cpp. Native ~40k (config); YaRN up to 131k not defaulted.
   * Thinking + tools via embedded ChatML jinja (stock b10223).
   */
  "qwen3-14b": {
    id: "qwen3-14b",
    filename: "Qwen3-14B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf",
  },
  /** Aliases */
  "qwen3.14b": {
    id: "qwen3-14b",
    filename: "Qwen3-14B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf",
  },
  "qwen-3-14b": {
    id: "qwen3-14b",
    filename: "Qwen3-14B-Q4_K_M.gguf",
    url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf",
  },
  /**
   * Laguna XS 2.1 / XS.2 family (33B MoE, ~3B active, ~20GB Q4) + DFlash draft.
   * Requires architecture "laguna" (pinned LLAMA_RELEASE=b10223+).
   * Capability-gated - never auto-falls-back to another model.
   */
  "laguna-xs-2.1": {
    id: "laguna-xs-2.1",
    filename: "Laguna-XS-2.1-Q4_K_M.gguf",
    url: "https://huggingface.co/poolside/Laguna-XS-2.1-GGUF/resolve/1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6/Laguna-XS-2.1-Q4_K_M.gguf",
    ...LAGUNA_XS_DFLASH_DRAFT,
    vllm: {
      // BF16 ~80GB; Spot g4-standard-24 (~48GB) uses NVFP4/FP8 via selectLagunaVllmHfRepo.
      // Override: VLLM_HF_REPO=poolside/Laguna-XS-2.1 | …-FP8 | …-NVFP4 | …-INT4
      hfRepo: "poolside/Laguna-XS-2.1-FP8",
      servedModelName: "laguna-xs-2.1",
      minVllm: "0.22.0",
    },
  },
  /** Alias - Poolside "XS.2" product name / short id */
  "laguna-xs": {
    id: "laguna-xs-2.1",
    filename: "Laguna-XS-2.1-Q4_K_M.gguf",
    url: "https://huggingface.co/poolside/Laguna-XS-2.1-GGUF/resolve/1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6/Laguna-XS-2.1-Q4_K_M.gguf",
    ...LAGUNA_XS_DFLASH_DRAFT,
    vllm: {
      hfRepo: "poolside/Laguna-XS-2.1-FP8",
      servedModelName: "laguna-xs-2.1",
      minVllm: "0.22.0",
    },
  },
  "laguna-xs-2": {
    id: "laguna-xs-2.1",
    filename: "Laguna-XS-2.1-Q4_K_M.gguf",
    url: "https://huggingface.co/poolside/Laguna-XS-2.1-GGUF/resolve/1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6/Laguna-XS-2.1-Q4_K_M.gguf",
    ...LAGUNA_XS_DFLASH_DRAFT,
    vllm: {
      hfRepo: "poolside/Laguna-XS-2.1-FP8",
      servedModelName: "laguna-xs-2.1",
      minVllm: "0.22.0",
    },
  },
  "laguna-xs.2": {
    id: "laguna-xs-2.1",
    filename: "Laguna-XS-2.1-Q4_K_M.gguf",
    url: "https://huggingface.co/poolside/Laguna-XS-2.1-GGUF/resolve/1a37c0a5fb8c7a18e6106decb6be6327d1b63fa6/Laguna-XS-2.1-Q4_K_M.gguf",
    ...LAGUNA_XS_DFLASH_DRAFT,
    vllm: {
      hfRepo: "poolside/Laguna-XS-2.1-FP8",
      servedModelName: "laguna-xs-2.1",
      minVllm: "0.22.0",
    },
  },
  /**
   * Laguna S 2.1: SGLang INT4 (July 22 67dbeda); vLLM NVFP4 July 22 pin 07614121 (~71.9 GB).
   * Set MODEL=laguna-s-2.1. First boot downloads the engine's HF repo.
   * Mac: use MODEL=laguna-xs-2.1 (llama.cpp); S is NVIDIA only.
   */
  "laguna-s-2.1": {
    id: "laguna-s-2.1",
    filename: "vllm-only",
    url: "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4",
    vllm: LAGUNA_S_21_NVFP4_VLLM,
  },
  "laguna-s": {
    id: "laguna-s-2.1",
    filename: "vllm-only",
    url: "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4",
    vllm: LAGUNA_S_21_NVFP4_VLLM,
  },
  "laguna-s-2": {
    id: "laguna-s-2.1",
    filename: "vllm-only",
    url: "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4",
    vllm: LAGUNA_S_21_NVFP4_VLLM,
  },
  "laguna-s.2": {
    id: "laguna-s-2.1",
    filename: "vllm-only",
    url: "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4",
    vllm: LAGUNA_S_21_NVFP4_VLLM,
  },
  "laguna-s-2.1-nvfp4": {
    id: "laguna-s-2.1",
    filename: "vllm-only",
    url: "https://huggingface.co/poolside/Laguna-S-2.1-NVFP4",
    vllm: LAGUNA_S_21_NVFP4_VLLM,
  },
  /**
   * NVIDIA Nemotron Labs 3 Puzzle 75B-A9B NVFP4 (vLLM / Blackwell G4 only).
   * Set MODEL=puzzle-75b-a9b on that snapshot. First boot downloads ~50GB HF weights.
   */
  "puzzle-75b-a9b": {
    id: "puzzle-75b-a9b",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
    vllm: PUZZLE_VLLM,
  },
  "nemotron-puzzle": {
    id: "puzzle-75b-a9b",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
    vllm: PUZZLE_VLLM,
  },
  "nemotron-puzzle-75b": {
    id: "puzzle-75b-a9b",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
    vllm: PUZZLE_VLLM,
  },
  "nemotron-labs-3-puzzle": {
    id: "puzzle-75b-a9b",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
    vllm: PUZZLE_VLLM,
  },
  /**
   * Nemotron Cascade 2 30B-A3B, bartowski Q4_K_S (~22.5GB, arch nemotron_h_moe).
   * Mac / BYO llama.cpp. Hybrid: 6 attention layers of 52, so 131k KV is under 1GB.
   * Native ctx 262144. Distinct from G4 `puzzle-75b-a9b`.
   */
  "nemotron-cascade-2": {
    id: "nemotron-cascade-2",
    filename: "nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
    url: "https://huggingface.co/bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF/resolve/931b595fc71b7ca14fb9d935af011f69f7c0434c/nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
  },
  "nemotron-cascade-2-30b-a3b": {
    id: "nemotron-cascade-2",
    filename: "nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
    url: "https://huggingface.co/bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF/resolve/931b595fc71b7ca14fb9d935af011f69f7c0434c/nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
  },
  "cascade-2": {
    id: "nemotron-cascade-2",
    filename: "nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
    url: "https://huggingface.co/bartowski/nvidia_Nemotron-Cascade-2-30B-A3B-GGUF/resolve/931b595fc71b7ca14fb9d935af011f69f7c0434c/nvidia_Nemotron-Cascade-2-30B-A3B-Q4_K_S.gguf",
  },
  /**
   * Prism Ternary Bonsai 2 27B, PTQ1_0 (~5.9GB). Needs the Prism llama.cpp
   * pin (llama-prism-bonsai), not the slot-checkpoint pin.
   */
  "bonsai-2": {
    id: "bonsai-2",
    filename: "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
    url: "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-PTQ1_0.gguf",
  },
  "bonsai-2-27b": {
    id: "bonsai-2",
    filename: "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
    url: "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-PTQ1_0.gguf",
  },
  "ternary-bonsai-2": {
    id: "bonsai-2",
    filename: "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
    url: "https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/839bd57023c1558945afea70a74fa83c054f35f9/Ternary-Bonsai-2-27B-PTQ1_0.gguf",
  },
  /**
   * Mistral Small 4 119B-A6.5B NVFP4 - G4 SGLang / vLLM (1×96GB Blackwell).
   * Set MODEL=mistral-small-4. First boot downloads ~70GB HF weights.
   * Auto = SGLang; MANTHAN_RUNTIME=vllm keeps the vLLM recipe.
   */
  "mistral-small-4": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  "mistral-small-4-119b": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  "mistral-small-4-119b-a6.5b": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  "mistral-small-4-nvfp4": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  "mistral-small-4-119b-2603": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  "mistral-small-4-119b-2603-nvfp4": {
    id: "mistral-small-4",
    filename: "vllm-only",
    url: "https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4",
    vllm: MISTRAL_SMALL_4_VLLM,
  },
  /**
   * MiniMax M2.7 NVFP4 - G4 multi-GPU (TP≥2, g4-standard-96).
   * Set MODEL=minimax-m2.7. First boot downloads ~131GB HF weights.
   * Auto = SGLang; MANTHAN_RUNTIME=vllm keeps the vLLM recipe.
   */
  "minimax-m2.7": {
    id: "minimax-m2.7",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4",
    vllm: MINIMAX_M27_VLLM,
  },
  "minimax-m2.7-nvfp4": {
    id: "minimax-m2.7",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4",
    vllm: MINIMAX_M27_VLLM,
  },
  "minimax-m27": {
    id: "minimax-m2.7",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4",
    vllm: MINIMAX_M27_VLLM,
  },
  "minimax-m27-nvfp4": {
    id: "minimax-m2.7",
    filename: "vllm-only",
    url: "https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4",
    vllm: MINIMAX_M27_VLLM,
  },
  /**
   * Qwen3-Omni 30B-A3B Instruct.
   * G4: vLLM-Omni (`Qwen/Qwen3-Omni-30B-A3B-Instruct`, `--omni`).
   * Mac: ggml-org Q4_K_M GGUF (stock llama.cpp `qwen3vlmoe`; text+tools).
   *   mmproj exists on the same HF repo but is not wired into spawn yet.
   * Do not use TrevorJS/* filenames - those 404 / need an unmerged fork.
   */
  "qwen3-omni-30b-a3b": {
    id: "qwen3-omni-30b-a3b",
    filename: "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/resolve/6e35a28f4a19b18730f8949b0c579c6429649ab8/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    vllm: QWEN3_OMNI_30B_VLLM,
  },
  "qwen3-omni": {
    id: "qwen3-omni-30b-a3b",
    filename: "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/resolve/6e35a28f4a19b18730f8949b0c579c6429649ab8/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    vllm: QWEN3_OMNI_30B_VLLM,
  },
  "qwen3-omni-30b-a3b-instruct": {
    id: "qwen3-omni-30b-a3b",
    filename: "Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF/resolve/6e35a28f4a19b18730f8949b0c579c6429649ab8/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf",
    vllm: QWEN3_OMNI_30B_VLLM,
  },
  /** G4-only alias (same weights; Mac still uses GGUF when darwin). */
  "qwen3-omni-30b-a3b-nv": {
    id: "qwen3-omni-30b-a3b",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct",
    vllm: QWEN3_OMNI_30B_VLLM,
  },
  /**
   * Qwen3-Coder-Next 80B-A3B FP8 (SGLang / G4 fleet). Official qwen3_coder parser.
   * Set MODEL=qwen3-coder-next. First boot downloads ~80GB HF weights.
   * Auto = SGLang; MANTHAN_RUNTIME=vllm keeps the vLLM recipe. Not for Mac llama.cpp.
   */
  "qwen3-coder-next": {
    id: "qwen3-coder-next",
    // Mac llama.cpp GGUF (64 GB tier); G4 keeps the FP8 vLLM/SGLang recipe below.
    filename: "Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/ce09c67b53bc8739eef83fe67b2f5d293c270632/Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    vllm: QWEN3_CODER_NEXT_VLLM,
  },
  "qwen3-coder-next-fp8": {
    id: "qwen3-coder-next",
    // Mac llama.cpp GGUF (64 GB tier); G4 keeps the FP8 vLLM/SGLang recipe below.
    filename: "Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/ce09c67b53bc8739eef83fe67b2f5d293c270632/Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    vllm: QWEN3_CODER_NEXT_VLLM,
  },
  "qwen3.coder-next": {
    id: "qwen3-coder-next",
    // Mac llama.cpp GGUF (64 GB tier); G4 keeps the FP8 vLLM/SGLang recipe below.
    filename: "Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    url: "https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/resolve/ce09c67b53bc8739eef83fe67b2f5d293c270632/Qwen3-Coder-Next-UD-Q3_K_XL.gguf",
    vllm: QWEN3_CODER_NEXT_VLLM,
  },
  /**
   * Qwen3-Next-80B-A3B-Thinking FP8 (vLLM / G4). Official deepseek_r1 + hermes tools.
   * Set MODEL=qwen3-next-80b-a3b-thinking. First boot downloads ~80GB HF weights.
   */
  "qwen3-next-80b-a3b-thinking": {
    id: "qwen3-next-80b-a3b-thinking",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
    vllm: QWEN3_NEXT_THINKING_VLLM,
  },
  "qwen3-next-thinking": {
    id: "qwen3-next-80b-a3b-thinking",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
    vllm: QWEN3_NEXT_THINKING_VLLM,
  },
  "qwen3-next-80b-thinking": {
    id: "qwen3-next-80b-a3b-thinking",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
    vllm: QWEN3_NEXT_THINKING_VLLM,
  },
  "qwen3-next-thinking-fp8": {
    id: "qwen3-next-80b-a3b-thinking",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
    vllm: QWEN3_NEXT_THINKING_VLLM,
  },
  "qwen3-next-80b-a3b-thinking-fp8": {
    id: "qwen3-next-80b-a3b-thinking",
    filename: "vllm-only",
    url: "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
    vllm: QWEN3_NEXT_THINKING_VLLM,
  },
  /**
   * OpenAI gpt-oss-120b MXFP4 MoE (vLLM / G4 1×96GB). Official openai tool +
   * openai_gptoss reasoning parsers. Set MODEL=gpt-oss-120b.
   * First boot downloads ~60GB+ HF weights. Not for Mac llama.cpp.
   */
  "gpt-oss-120b": {
    id: "gpt-oss-120b",
    filename: "vllm-only",
    url: "https://huggingface.co/openai/gpt-oss-120b",
    vllm: GPT_OSS_120B_VLLM,
  },
  "gpt-oss": {
    id: "gpt-oss-120b",
    filename: "vllm-only",
    url: "https://huggingface.co/openai/gpt-oss-120b",
    vllm: GPT_OSS_120B_VLLM,
  },
  "openai-gpt-oss-120b": {
    id: "gpt-oss-120b",
    filename: "vllm-only",
    url: "https://huggingface.co/openai/gpt-oss-120b",
    vllm: GPT_OSS_120B_VLLM,
  },
  "gptoss-120b": {
    id: "gpt-oss-120b",
    filename: "vllm-only",
    url: "https://huggingface.co/openai/gpt-oss-120b",
    vllm: GPT_OSS_120B_VLLM,
  },
  /**
   * Qwen3.5-122B-A10B NVFP4 MoE (SGLang / G4 1×96GB). Official qwen3 + qwen3_coder
   * parsers. Set MODEL=qwen3.5-122b-a10b. First boot downloads ~83.5GB HF weights
   * (HF tree size, research doc section 2). SGLang-only - no vLLM recipe yet. Not for Mac llama.cpp.
   */
  "qwen3.5-122b-a10b": {
    id: "qwen3.5-122b-a10b",
    filename: "sglang-only",
    url: "https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4",
  },
  "qwen3.5-122b": {
    id: "qwen3.5-122b-a10b",
    filename: "sglang-only",
    url: "https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4",
  },
  "qwen35-122b-a10b": {
    id: "qwen3.5-122b-a10b",
    filename: "sglang-only",
    url: "https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4",
  },
  "qwen35-122b": {
    id: "qwen3.5-122b-a10b",
    filename: "sglang-only",
    url: "https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4",
  },
  /**
   * IQuest-Coder-V1-14B-Thinking (~8.8GB Q4). Arch qwen2 - stock b10223.
   * Thinking / tool-use coding model (ChatML); 128K ctx trained.
   * Spec: 7B Thinking draft-simple (same vocab) when LLAMA_SPEC=1.
   */
  "iquest-coder-v1-14b-thinking": {
    id: "iquest-coder-v1-14b-thinking",
    filename: "IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/xhxlb/IQuest-Coder-V1-14B-Thinking-GGUF/resolve/5b6442069c2407b00048393fb6f20e13f7a479f1/IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    ...IQUEST_7B_DRAFT,
  },
  /** Aliases */
  "iquest-coder-v1-14b": {
    id: "iquest-coder-v1-14b-thinking",
    filename: "IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/xhxlb/IQuest-Coder-V1-14B-Thinking-GGUF/resolve/5b6442069c2407b00048393fb6f20e13f7a479f1/IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    ...IQUEST_7B_DRAFT,
  },
  "iquest-14b-thinking": {
    id: "iquest-coder-v1-14b-thinking",
    filename: "IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/xhxlb/IQuest-Coder-V1-14B-Thinking-GGUF/resolve/5b6442069c2407b00048393fb6f20e13f7a479f1/IQuest-Coder-V1-14B-Thinking-Q4_K_M.gguf",
    ...IQUEST_7B_DRAFT,
  },
  /**
   * Gemma 4 26B-A4B MoE (~14.4GB QAT Q4_0, ~3.8B active, arch gemma4).
   * Fast local / sharded coding+agent model; official Google GGUF.
   * MTP draft: Unsloth gemma4-assistant (--spec-type draft-mtp).
   */
  "gemma-4-26b-a4b": {
    id: "gemma-4-26b-a4b",
    filename: "gemma-4-26B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
    ...GEMMA4_MTP_DRAFT,
  },
  /** Aliases */
  "gemma-4-26b": {
    id: "gemma-4-26b-a4b",
    filename: "gemma-4-26B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
    ...GEMMA4_MTP_DRAFT,
  },
  "gemma4-26b-a4b": {
    id: "gemma-4-26b-a4b",
    filename: "gemma-4-26B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
    ...GEMMA4_MTP_DRAFT,
  },
  "gemma-4": {
    id: "gemma-4-26b-a4b",
    filename: "gemma-4-26B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf",
    ...GEMMA4_MTP_DRAFT,
  },
  /**
   * Devstral Small 2 24B Instruct 2512 (~14.3GB Q4, arch mistral3).
   * Dense coding agent model - often fits one 32GB Mac; agent:auto may still shard.
   */
  "devstral-small-2": {
    id: "devstral-small-2",
    filename: "Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF/resolve/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
  },
  /** Aliases */
  "devstral-small-2-24b": {
    id: "devstral-small-2",
    filename: "Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF/resolve/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
  },
  "devstral-small-2-2512": {
    id: "devstral-small-2",
    filename: "Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF/resolve/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
  },
  /**
   * Devstral Small 2507 / 1.1 (24B, ~14GB Q4) - prior generation.
   */
  "devstral-small-2507": {
    id: "devstral-small-2507",
    filename: "Devstral-Small-2507-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Devstral-Small-2507_gguf/resolve/main/Devstral-Small-2507-Q4_K_M.gguf",
  },
  /** Alias: Devstral Small 1.1 */
  "devstral-small-1.1": {
    id: "devstral-small-2507",
    filename: "Devstral-Small-2507-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Devstral-Small-2507_gguf/resolve/main/Devstral-Small-2507-Q4_K_M.gguf",
  },
  /** Alias: "24B" now means Small 2 (current default family). */
  "devstral-small-24b": {
    id: "devstral-small-2",
    filename: "Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF/resolve/6e458b8add42681bfd023de5eab93637694aaf82/Devstral-Small-2-24B-Instruct-2512-Q4_K_M.gguf",
  },

  /**
   * Inkling 2 Mini, unsloth UD-Q4_K_M (~16.6GB, arch inkling2_loop). Public build only, not
   * tested on a Mac yet. Runs on the llama-latest runtime through its Mac catalog entry (no preset override),
   * so this row changes no other model's runtime. The loop count comes from the GGUF
   * (`inkling2_loop.loop.count`); no override flag. Hybrid memory (shortconv + SWA) reuses
   * prompts through context checkpoints, so `swaFull` would not help and is not set.
   */
  "inkling-2-mini": {
    id: "inkling-2-mini",
    filename: "Inkling-2-Mini-UD-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_M.gguf",
  },
  /**
   * Ministral 3 14B Instruct 2512 (~8.2GB Q4, arch mistral3).
   * Text GGUF only. Tools are in the embedded template. 256k trained window.
   */
  "ministral-3-14b": {
    id: "ministral-3-14b",
    filename: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
  },
  "ministral-3-14b-instruct": {
    id: "ministral-3-14b",
    filename: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
  },
  "ministral-3-14b-instruct-2512": {
    id: "ministral-3-14b",
    filename: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
  },
  "ministral3-14b": {
    id: "ministral-3-14b",
    filename: "Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
    url: "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF/resolve/74fac473c43357d7fb2671713608183cc72496d0/Ministral-3-14B-Instruct-2512-Q4_K_M.gguf",
  },
  /**
   * Mellum2 12B-A2.5B Thinking (~8.1GB Q4, arch mellum).
   * Coding preset: 131072 context, 1 slot, flash attention, q8 KV, --swa-full.
   * Most layers attend 1,024 tokens unless the SWA cache is full-size.
   * Tools are Hermes markup. A later chat preset can set swaFull false.
   */
  "mellum2-12b-thinking": {
    id: "mellum2-12b-thinking",
    filename: "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M/resolve/71a489e7b95efacf89feaaa6fe3b2995f3542409/Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    swaFull: true,
    maxParallel: 1,
  },
  "mellum2-12b-a2.5b-thinking": {
    id: "mellum2-12b-thinking",
    filename: "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M/resolve/71a489e7b95efacf89feaaa6fe3b2995f3542409/Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    swaFull: true,
    maxParallel: 1,
  },
  "mellum2-thinking": {
    id: "mellum2-12b-thinking",
    filename: "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/JetBrains/Mellum2-12B-A2.5B-Thinking-GGUF-Q4_K_M/resolve/71a489e7b95efacf89feaaa6fe3b2995f3542409/Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    swaFull: true,
    maxParallel: 1,
  },
  /** Faster interactive coding (~8.4GB Q4). Often fits one Mac. */
  "qwen2.5-coder-14b": {
    id: "qwen2.5-coder-14b",
    filename: "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
  },
  /** Larger coding model (~19.9GB Q4). Usually needs sharding. Embedded ChatML jinja. */
  "qwen2.5-coder-32b": {
    id: "qwen2.5-coder-32b",
    filename: "Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen2.5-Coder-32B-Instruct-GGUF/resolve/main/Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf",
  },
  /** Fast hybrid/RPC POC (~1GB Q4). */
  "qwen1.5b": {
    id: "qwen1.5b",
    filename: "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/9eadc66189c7641e1ddd226b8267a9119b2ce2d4/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
  },
  /** Compact Qwen3.5 autocomplete (~1.4GB Q4_K_M). Same qwen35 arch as qwen3.5-4b. */
  "qwen3.5-2b": {
    id: "qwen3.5-2b",
    filename: "Qwen_Qwen3.5-2B-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Qwen_Qwen3.5-2B-GGUF/resolve/7d26695454df6de5fbcce2e58681e62dae06ce43/Qwen_Qwen3.5-2B-Q4_K_M.gguf",
  },
  /** Larger quality chat model (~4.6GB Q4). */
  "llama3.1-8b": {
    id: "llama3.1-8b",
    filename: "Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    url: "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/bf5b95e96dac0462e2a09145ec66cae9a3f12067/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
  },
  // ---- Mac catalog builds (shared/mac-catalog.ts). Pinned to upstream revisions. ----
  "qwen3.6-35b-a3b-iq3": {
    id: "qwen3.6-35b-a3b-iq3",
    filename: "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  "qwen3.6-35b-a3b-iq4": {
    id: "qwen3.6-35b-a3b-iq4",
    filename: "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  "qwen3.6-35b-a3b-q5": {
    id: "qwen3.6-35b-a3b-q5",
    filename: "Qwen3.6-35B-A3B-UD-Q5_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q5_K_M.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  "qwen3.6-35b-a3b-q6": {
    id: "qwen3.6-35b-a3b-q6",
    filename: "Qwen3.6-35B-A3B-UD-Q6_K.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q6_K.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  "qwen3.6-35b-a3b-q8": {
    id: "qwen3.6-35b-a3b-q8",
    filename: "Qwen3.6-35B-A3B-Q8_0.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-Q8_0.gguf",
    ...QWEN36_MTP_DRAFT,
  },
  "mellum2.1-12b-thinking": {
    id: "mellum2.1-12b-thinking",
    filename: "Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/42f68c5f53975b7b88bd6dca61161ae88dc3c149/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
    swaFull: true,
    maxParallel: 1,
  },
  "mellum2.1-thinking": {
    id: "mellum2.1-12b-thinking",
    filename: "Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
    url: "https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF/resolve/42f68c5f53975b7b88bd6dca61161ae88dc3c149/Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf",
    swaFull: true,
    maxParallel: 1,
  },
  "qwen3.5-9b": {
    id: "qwen3.5-9b",
    filename: "Qwen3.5-9B-Q4_K_M.gguf",
    url: "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf",
  },
  "gpt-oss-20b": {
    id: "gpt-oss-20b",
    filename: "gpt-oss-20b-MXFP4.gguf",
    url: "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/41e8a94d15d62070b36cf4553a0250717ecf46b8/gpt-oss-20b-MXFP4.gguf",
  },
  "gemma-4-e4b": {
    id: "gemma-4-e4b",
    filename: "gemma-4-E4B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/resolve/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf",
  },
  "gemma-4-12b": {
    id: "gemma-4-12b",
    filename: "gemma-4-12b-it-qat-q4_0.gguf",
    url: "https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/29d097773436b69ff9feafd636ab4cf873786537/gemma-4-12b-it-qat-q4_0.gguf",
  },
  "gemma-4-31b": {
    id: "gemma-4-31b",
    filename: "gemma-4-31B_q4_0-it.gguf",
    url: "https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf/resolve/59dde24573e7e61570dba08b18a2e1fe246955ed/gemma-4-31B_q4_0-it.gguf",
  },
};

const MODELS_DIR =
  process.env.MODELS_DIR || join(manthanStateDir(), "models");
/** Model cache folder (read-only accessor). */
export function modelsCacheDir(): string {
  return MODELS_DIR;
}
const BIN_DIR = process.env.LLAMA_BIN_DIR || join(manthanStateDir(), "bin");
/** Built by `bun run llama:laguna-dflash` (Poolside llama.cpp @ laguna). */
const POOLSIDE_LAGUNA_DIR = join(BIN_DIR, "llama-poolside-laguna");
/**
 * Pinned llama.cpp build tag (directory + download asset).
 * Default is Manthan `b11146-slotckpt1` (upstream 7fe450e + slot checkpoint
 * persist patch). Override via LLAMA_RELEASE (stock `b11146` still works).
 */
const LLAMA_RELEASE = llamaCppRuntimeMeta().build;
const LLAMA_HOST = process.env.LLAMA_HOST || "127.0.0.1";
/**
 * Per-slot n_ctx for llama.cpp spawn.
 * Priority: explicit LLAMA_CTX / MANTHAN_CONTEXT_LIMIT, kept as typed →
 * machine-aware recommendation when that env is unset → 32k fallback.
 * A value above the RAM recommendation warns and still launches.
 * Only a context above the model native maximum is rejected.
 * The launcher or `manthan` chooses limits.
 */
/**
 * Safe default when no context was passed (no LLAMA_CTX / MANTHAN_CONTEXT_LIMIT): on a Mac
 * the spawn context is capped at the practical ceiling for its memory
 * (`macPracticalCtxCap`), the same rule `manthan run` applies first
 * (scripts/manthan-node.ts recommendForMachine) and the Mac catalog uses. Without it a
 * direct agent start of a 256K-native model defaulted to whatever KV fits. An explicit
 * context is never capped here (`honorRequestedContext` owns it). Non-Mac is unchanged.
 */
export function capDefaultSpawnCtx(opts: {
  ctx: number;
  modelId: string;
  ramTotalGb: number;
  platform: NodeJS.Platform;
  explicit: boolean;
}): number {
  if (opts.explicit || opts.platform !== "darwin") return opts.ctx;
  if (!(opts.ramTotalGb > 0)) return opts.ctx;
  const entry = getMacCatalogEntry(opts.modelId);
  const cap = macPracticalCtxCap(
    opts.ramTotalGb,
    entry?.tierUseCase === "long" ? "long" : null,
  );
  if (opts.ctx <= cap) return opts.ctx;
  console.log(
    `[ctx] default n_ctx ${opts.ctx} capped at the practical ${cap} for a ` +
      `${Math.round(opts.ramTotalGb)}GB Mac (set LLAMA_CTX or --ctx to override)`,
  );
  return cap;
}

async function resolveLlamaSpawnCtx(modelId: string): Promise<number> {
  const { resolveWorkerContext } = await import(
    "../../../shared/worker-context"
  );
  const {
    honorRequestedContext,
    maxOutputForContext,
    recommendSpawnLimits,
  } = await import("../../../shared/model-limits");
  const caps = detectMachineCapabilities();
  const nvidia = caps.nvidiaVisible && caps.vramMaxGb > 0;
  const hasEnvCtx = !!(
    process.env.LLAMA_CTX?.trim() ||
    process.env.MANTHAN_CONTEXT_LIMIT?.trim()
  );
  const hasEnvMaxOut = !!process.env.LLAMA_MAX_TOKENS?.trim();
  const rec = recommendSpawnLimits({
    modelId,
    ramTotalGb: caps.ramTotalGb,
    ramFreeGb: caps.ramFreeGb,
  });
  const r = resolveWorkerContext({
    desired: null,
    env: process.env,
    vramMaxGb: caps.vramMaxGb,
    runtime: "llamacpp",
    applyVramCeiling: nvidia,
    modelRecommendedContext: !hasEnvCtx ? rec.ctx : null,
  });
  let effective = capDefaultSpawnCtx({
    ctx: Math.max(8192, r.effective),
    modelId,
    ramTotalGb: caps.ramTotalGb,
    platform: process.platform,
    explicit: hasEnvCtx,
  });
  // A typed / env context is the launch size. The RAM fit is only the
  // recommendation. Do not replace 131072 with 65536 after the prompt.
  if (hasEnvCtx) {
    const requested = Math.floor(
      Number(process.env.LLAMA_CTX || process.env.MANTHAN_CONTEXT_LIMIT || "0"),
    );
    const honored = honorRequestedContext({
      requested,
      recommended: rec.ctx,
      nativeContext: rec.nativeContext,
    });
    effective = honored.ctx;
    if (honored.warning) console.warn(honored.warning);
  }
  // Derive max output from the *final* n_ctx, not a prior tight recommend.
  if (!hasEnvMaxOut) {
    process.env.LLAMA_MAX_TOKENS = String(
      maxOutputForContext(modelId, effective),
    );
  }
  if (r.source === "model_native") {
    console.log(
      `[ctx] auto n_ctx=${effective} · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        ` · official native=${rec.nativeContext.toLocaleString()}` +
        (r.clamped ? ` (${r.clamp_reason})` : ""),
    );
    for (const line of rec.rationale) {
      console.log(`[ctx]   · ${line}`);
    }
  } else if (r.clamped && !hasEnvCtx) {
    console.warn(`[ctx] ${r.clamp_reason}`);
  } else {
    console.log(
      `[ctx] n_ctx=${effective} · max_output=${process.env.LLAMA_MAX_TOKENS}` +
        ` · source=${r.source}`,
    );
  }
  // Heartbeats and the chat budget read LLAMA_CTX. An explicit value stays.
  if (!hasEnvCtx) process.env.LLAMA_CTX = String(effective);
  return effective;
}
const LLAMA_NGL = process.env.LLAMA_NGL || "99";
/**
 * Model thinking toggle (--reasoning on|off). Qwen templates honor it; North
 * ignores it (always thinks). Off keeps legacy behavior for models whose
 * thinking used to leak into content; with --jinja + reasoning-format auto,
 * llama extracts thinking into reasoning_content, so "on" is safe and the
 * LLAMA_REASONING_BUDGET caps its latency cost. Set in .env per deployment.
 */
function llamaReasoningEnabled(): boolean {
  return /^(1|true|on|yes)$/i.test(
    (process.env.LLAMA_REASONING || "off").trim(),
  );
}

/**
 * Thinking token budget (sampler-level, works even for templates that ignore
 * `--reasoning off`, like North/Cohere). When the model exceeds the budget,
 * llama injects the budget message and force-closes the thinking block.
 *   -1 = unlimited, 0 = end thinking immediately, N>0 = token budget.
 * Default 2048 ≈ medium chat/Kilo effort (see LLAMA_REASONING_BUDGET_*).
 */
const LLAMA_REASONING_BUDGET = (() => {
  const raw = (process.env.LLAMA_REASONING_BUDGET || "2048").trim();
  const n = Number(raw);
  return Number.isFinite(n) ? Math.trunc(n) : 2048;
})();
const LLAMA_REASONING_BUDGET_MESSAGE =
  process.env.LLAMA_REASONING_BUDGET_MESSAGE ||
  "Thinking budget reached - answering now.";

/**
 * Metal decode / KV: flash-attn + q8_0 cache (q8 needs FA on).
 * Opt out: LLAMA_FLASH_ATTN=off  |  LLAMA_CACHE_TYPE_K=f16 LLAMA_CACHE_TYPE_V=f16
 *
 * Prefill batching (llama defaults: -b 2048, -ub 512):
 *   LLAMA_BATCH / LLAMA_UBATCH - larger -ub often raises cold/compaction prompt
 *   tok/s on Metal. On RPC leaders, large -ub stalls in get_alloc_size/get_tensor
 *   over LAN - auto-capped (see resolveLlamaBatchSizes). Keep -b >= -ub.
 */
type LlamaPerfOpts = { rpc?: boolean };

/** Default RPC caps. Override with LLAMA_RPC_BATCH / LLAMA_RPC_UBATCH. */
const RPC_BATCH_CAP_DEFAULT = 512;
const RPC_UBATCH_CAP_DEFAULT = 256;

function envPositiveInt(name: string): number | undefined {
  const n = Number(process.env[name] || "");
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : undefined;
}

/** Resolve -b/-ub; RPC path always emits explicit sizes (capped). */
export function resolveLlamaBatchSizes(opts?: LlamaPerfOpts): {
  batch?: number;
  ubatch?: number;
  capped: boolean;
} {
  const envBatch = envPositiveInt("LLAMA_BATCH");
  const envUbatch = envPositiveInt("LLAMA_UBATCH");
  if (!opts?.rpc) {
    return { batch: envBatch, ubatch: envUbatch, capped: false };
  }
  const capB = envPositiveInt("LLAMA_RPC_BATCH") ?? RPC_BATCH_CAP_DEFAULT;
  const capU = envPositiveInt("LLAMA_RPC_UBATCH") ?? RPC_UBATCH_CAP_DEFAULT;
  let batch = Math.min(envBatch ?? capB, capB);
  let ubatch = Math.min(envUbatch ?? capU, capU);
  if (batch < ubatch) batch = ubatch;
  const capped =
    (envBatch != null && envBatch > batch) ||
    (envUbatch != null && envUbatch > ubatch);
  return { batch, ubatch, capped };
}

/** Preset for an id, alias, or GGUF path. */
export function findModelPreset(modelPathOrId: string): ModelPreset | undefined {
  const raw = modelPathOrId.trim();
  const key = raw.toLowerCase().replace(/-sharded$/i, "");
  const direct = MODEL_PRESETS[key];
  if (direct) return direct;
  const base = raw.split("/").pop() || raw;
  for (const preset of Object.values(MODEL_PRESETS)) {
    if (preset.id === key || preset.filename === base) return preset;
  }
  return undefined;
}

/** --swa-full only when this preset asked for a full sliding-window cache. */
export function llamaSwaArgs(modelPathOrId: string): string[] {
  return findModelPreset(modelPathOrId)?.swaFull ? ["--swa-full"] : [];
}

export function applyPresetParallelCap(
  plan: ParallelSlotPlan,
  modelPathOrId?: string,
): ParallelSlotPlan {
  const maxP = modelPathOrId
    ? findModelPreset(modelPathOrId)?.maxParallel
    : undefined;
  if (maxP == null || plan.effective <= maxP) return plan;
  console.log(
    `[slots] ${findModelPreset(modelPathOrId!)?.id || modelPathOrId} caps parallel at ${maxP} (ram safe ${plan.safe})`,
  );
  return { ...plan, effective: maxP };
}

/** Spawn settings benchmarks should record for the model that is running. */
export function llamaPresetRuntime(
  modelPathOrId: string,
  env: NodeJS.ProcessEnv = process.env,
): LlamaPresetRuntime {
  const preset = findModelPreset(modelPathOrId);
  const id = preset?.id || modelPathOrId;
  const args = llamaPerfExtraArgs({ env });
  const flashAttn = args[args.indexOf("--flash-attn") + 1] || "on";
  const cacheTypeK = args.includes("--cache-type-k")
    ? args[args.indexOf("--cache-type-k") + 1] || ""
    : "";
  const cacheTypeV = args.includes("--cache-type-v")
    ? args[args.indexOf("--cache-type-v") + 1] || ""
    : "";
  const parallel =
    preset?.maxParallel ??
    readRequestedParallel(env) ??
    1;
  return {
    swaFull: preset?.swaFull === true,
    parallel,
    flashAttn,
    cacheTypeK,
    cacheTypeV,
    ctx: getModelNativeLimits(id).nativeContext,
  };
}

function llamaPerfExtraArgs(
  opts?: LlamaPerfOpts & {
    env?: NodeJS.ProcessEnv;
    /** Planner-selected KV; env LLAMA_CACHE_TYPE_* still wins when set. */
    cacheTypeK?: string;
    cacheTypeV?: string;
  },
): string[] {
  const env = opts?.env ?? process.env;
  // The local serve memory plan's KV type (Gemma 4: f16, which the plan budgeted) over the Metal
  // plan's choice, so the spawn argv, the labels and the prefix-cache fingerprint all agree.
  const plannedKv = localPlannedKvType(env);
  if (plannedKv) opts = { ...opts, cacheTypeK: plannedKv, cacheTypeV: plannedKv };
  const faRaw = (env.LLAMA_FLASH_ATTN || "on").trim().toLowerCase();
  const faOff = faRaw === "0" || faRaw === "false" || faRaw === "off" || faRaw === "no";
  const fa =
    faOff ? "off" : faRaw === "auto" ? "auto" : "on";

  const cacheDefault = fa === "on" ? "q8_0" : "f16";
  const envK = (env.LLAMA_CACHE_TYPE_K || "").trim();
  const envV = (env.LLAMA_CACHE_TYPE_V || "").trim();
  const ctk = envK || (opts?.cacheTypeK || cacheDefault).trim();
  const ctv = envV || (opts?.cacheTypeV || cacheDefault).trim();

  const args = ["--flash-attn", fa];
  if (ctk) args.push("--cache-type-k", ctk);
  if (ctv) args.push("--cache-type-v", ctv);

  const { batch, ubatch, capped } = resolveLlamaBatchSizes(opts);
  if (opts?.rpc && capped) {
    console.warn(
      `rpc batch cap: using -b ${batch} -ub ${ubatch} ` +
        `(env LLAMA_BATCH/UBATCH too large for RPC; raise LLAMA_RPC_BATCH/UBATCH to override)`,
    );
  }
  if (typeof batch === "number" && batch > 0) {
    args.push("--batch-size", String(batch));
  }
  if (typeof ubatch === "number" && ubatch > 0) {
    args.push("--ubatch-size", String(ubatch));
  }
  return args;
}

function llamaPerfLabel(
  opts?: LlamaPerfOpts & {
    env?: NodeJS.ProcessEnv;
    cacheTypeK?: string;
    cacheTypeV?: string;
  },
): string {
  const a = llamaPerfExtraArgs(opts);
  const fa = a[a.indexOf("--flash-attn") + 1] || "?";
  const ctk = a.includes("--cache-type-k")
    ? a[a.indexOf("--cache-type-k") + 1]
    : "default";
  const ctv = a.includes("--cache-type-v")
    ? a[a.indexOf("--cache-type-v") + 1]
    : "default";
  const b = a.includes("--batch-size")
    ? a[a.indexOf("--batch-size") + 1]
    : "2048";
  const ub = a.includes("--ubatch-size")
    ? a[a.indexOf("--ubatch-size") + 1]
    : "512";
  return `fa=${fa} kv=${ctk}/${ctv} b=${b} ub=${ub}${opts?.rpc ? " (rpc)" : ""}`;
}

/**
 * Enable llama.cpp POST /slots/{id}?action=save|restore|erase.
 * Permanent Cline base-prefix .bin files live under this directory.
 */
export function llamaSlotSavePath(): string {
  const raw =
    process.env.LLAMA_SLOT_SAVE_PATH ||
    process.env.INFER_POOL_SLOT_CACHE_DIR ||
    join(manthanStateDir(), "slot-cache");
  mkdirSync(raw, { recursive: true });
  return raw;
}

/**
 * Prompt/KV disk+RAM cache flags for llama-server.
 *
 * - `--slot-save-path` - base-prefix .bin (always)
 * - `--cache-ram` - keep prompt KV in RAM (default 8192 MiB; -1 unlimited; 0 off)
 * - `--cache-idle-slots` - retain idle slot KV when cache-ram is on (default on)
 * - `--cache-reuse N` - KV shift reuse (default 0 for Laguna; set 256/512 to A/B)
 *
 * A connected machine shared with the workspace (MANTHAN_ENTERPRISE_SHARED=1, the `manthan run` default, or unset on
 * an org GPU machine) runs with the RAM prompt cache off (`sharedCallerRamOff`). That cache is one pool for every slot:
 * llama-server saves idle slots into it and loads the best-matching entry into a slot whose prompt changed, whoever
 * wrote it, so a member could get another member's prefix from cache and time it. Slot KV is erased per
 * caller in the agent; the RAM pool has no per-request control, so it is off. Private (`--no-share`, =0) machines and
 * local mode keep it. MANTHAN_SHARED_PROMPT_RAM_CACHE=1 turns it back on and accepts that channel.
 */
export function resolveLlamaSlotCacheOptions(env: NodeJS.ProcessEnv = process.env): {
  savePath: string;
  cacheRam: string | null;
  cacheIdleSlots: boolean;
  cacheReuse: number;
  /** RAM prompt cache forced off because callers share this machine; `--cache-ram 0` is passed explicitly. */
  sharedCallerRamOff: boolean;
} {
  const savePath = llamaSlotSavePath();
  const sharedCallerRamOff = sharedCallerPromptRamCacheOff(env);
  const ramRaw = sharedCallerRamOff ? "0" : (env.LLAMA_CACHE_RAM ?? "8192").trim().toLowerCase();
  const ramOff =
    ramRaw === "" ||
    ramRaw === "0" ||
    ramRaw === "false" ||
    ramRaw === "off" ||
    ramRaw === "no";
  const cacheRam = ramOff ? null : ramRaw === "-1" ? "-1" : ramRaw;

  const idleRaw = (env.LLAMA_CACHE_IDLE_SLOTS ?? "1").trim().toLowerCase();
  const cacheIdleSlots =
    !ramOff &&
    !(
      idleRaw === "0" ||
      idleRaw === "false" ||
      idleRaw === "off" ||
      idleRaw === "no"
    );

  const cacheReuse = resolveCacheReuseDefault(env);

  return { savePath, cacheRam, cacheIdleSlots, cacheReuse, sharedCallerRamOff };
}

/**
 * A machine that serves more than one caller (caller-cache-scope.ts `sharedCallerMachine`: connected and not
 * `--no-share`; org GPU machines leave MANTHAN_ENTERPRISE_SHARED unset and count as shared) and no explicit opt-in:
 * the RAM prompt cache stays off (see above).
 */
export function sharedCallerPromptRamCacheOff(env: NodeJS.ProcessEnv = process.env): boolean {
  if (!sharedCallerMachine(env)) return false;
  return !/^(1|true|on|yes)$/i.test((env.MANTHAN_SHARED_PROMPT_RAM_CACHE || "").trim());
}

/** Per-request body field mirroring --cache-reuse (llama ignores if unsupported). */
export function llamaCacheReuseRequestField(
  env: NodeJS.ProcessEnv = process.env,
): { n_cache_reuse?: number } {
  const n = resolveLlamaSlotCacheOptions(env).cacheReuse;
  return n > 0 ? { n_cache_reuse: n } : {};
}

/**
 * Mild repetition control, sent with every completion.
 *
 * A recorded transcript from 2026-09-05 has one assistant message that finishes
 * a summary and then writes the identical summary again, with no separator
 * between them: the same forty-line block four times in one snippet. We had
 * shipped no repetition control of any kind - `repetition_penalty`,
 * `frequency_penalty` and `presence_penalty` appeared nowhere in the stack - so
 * the sampler ran at vLLM's defaults of 1.0 and 0, and Claude Code's default
 * temperature of 1 arrived untouched. Long structured prose at temperature 1
 * with no penalty is the standard recipe for exactly this.
 *
 * `repetition_penalty` and not `frequency_penalty`, deliberately, because on
 * code the two behave nothing alike. OpenAI's frequency penalty scales with how
 * many times a token has already appeared, and in a source file a newline or a
 * closing brace appears hundreds of times, so even 0.1 would subtract enough
 * logit to make the model stop writing valid syntax. The HuggingFace-style
 * repetition penalty applies once to any token that has appeared at all, and is
 * bounded no matter how long the file gets. 1.05 is the low end of what coding
 * models are usually served with: enough to break a verbatim loop, not enough
 * to push the model off the obvious next token.
 *
 * Both spellings go out because llama.cpp reads `repeat_penalty` and vLLM reads
 * `repetition_penalty`, and each ignores the other's field.
 */
export function repetitionPenaltyFields(
  env: NodeJS.ProcessEnv = process.env,
): { repetition_penalty?: number; repeat_penalty?: number } {
  const raw = (env.INFER_REPETITION_PENALTY || "").trim();
  const parsed = raw ? Number(raw) : 1.05;
  if (!Number.isFinite(parsed) || parsed <= 0) return {};
  // 1.0 is "off", and is the way to disable this without a code change.
  if (parsed === 1) return {};
  const penalty = Math.min(1.5, Math.max(1, parsed));
  return { repetition_penalty: penalty, repeat_penalty: penalty };
}

/**
 * DRY (Don't Repeat Yourself) repetition control, sent with every completion.
 *
 * Off by default. DRY penalises the token that would extend a verbatim
 * repeat of recent text, growing with the repeat length. That is the wrong
 * tool for a coding agent: Archive 65 showed it mangling every legitimate
 * repeat, `temp-flowboard` became `temp-flowboar` / `temp-flowborad`,
 * "Framer Motion" became "Framizers Motion", `--template` became
 * `----template`, and a tool call gained an `index` key where `command`
 * belonged, because paths, identifiers, option names, and the tool-call
 * preamble are repeated verbatim by design. Paragraph loops are closed by
 * the thinking budget instead. INFER_DRY_MULTIPLIER=<n> opts in with
 * llama.cpp's documented companion values (the MLX server implements the
 * same algorithm) for an operator who wants it on a prose model.
 */
export function dryFields(
  env: NodeJS.ProcessEnv = process.env,
): Record<string, number> {
  const raw = (env.INFER_DRY_MULTIPLIER || "").trim();
  if (!raw) return {};
  const multiplier = Number(raw);
  if (!Number.isFinite(multiplier) || multiplier <= 0) return {};
  return {
    dry_multiplier: Math.min(5, multiplier),
    dry_base: 1.75,
    dry_allowed_length: 2,
    dry_penalty_last_n: 1024,
  };
}

function llamaSlotCacheArgs(): string[] {
  const opts = resolveLlamaSlotCacheOptions();
  pruneSlotCacheDir(opts.savePath);
  const args = ["--slot-save-path", opts.savePath];
  if (opts.cacheRam != null) {
    args.push("--cache-ram", opts.cacheRam);
  } else if (isLocalMode() || opts.sharedCallerRamOff) {
    // Local serve memory plan (shared/local-serve-memory.ts): "off" must reach the engine, whose
    // own default keeps a prompt cache. A shared connected machine passes it too (caller isolation).
    // Other connected machines keep their argv.
    args.push("--cache-ram", "0");
  }
  if (opts.cacheIdleSlots) {
    args.push("--cache-idle-slots");
  }
  if (opts.cacheReuse > 0) {
    args.push("--cache-reuse", String(opts.cacheReuse));
  }
  args.push(...localCtxCheckpointArgs());
  return args;
}

/** Local mode with a memory plan from `serve` (MANTHAN_LOCAL_MEMORY_PLAN=1). Never in connected mode. */
export function localMemoryPlanActive(
  env: NodeJS.ProcessEnv = process.env,
  local: boolean = isLocalMode(),
): boolean {
  return local && (env.MANTHAN_LOCAL_MEMORY_PLAN || "").trim() === "1";
}

/**
 * Local mode only: the context checkpoints per slot that the local serve memory plan counted
 * (MANTHAN_LOCAL_CTX_CHECKPOINTS, set by `serve`). Connected mode never passes the flag.
 */
export function localCtxCheckpointArgs(
  env: NodeJS.ProcessEnv = process.env,
  local: boolean = isLocalMode(),
): string[] {
  const raw = (env.MANTHAN_LOCAL_CTX_CHECKPOINTS || "").trim();
  if (!local || !/^\d+$/.test(raw)) return [];
  const n = Number(raw);
  return n <= 64 ? ["--ctx-checkpoints", String(n)] : [];
}

/**
 * Local mode only: the KV cache type the local serve memory plan budgeted for this model
 * (MANTHAN_LOCAL_KV_TYPE, set by `serve` from `planLocalServeMemory`), or null to keep the default.
 * Gemma 4 only (`isGemma4Model`), and only f16: q8_0 KV costs Gemma 4 23-32% decode in the Metal
 * flash-attention kernel (decode measurements, 8 Dec 2026). The plan picks f16 only when it
 * keeps the q8_0 plan's context; otherwise the variable is absent and q8_0 stays. A pinned
 * LLAMA_CACHE_TYPE_K / LLAMA_CACHE_TYPE_V always wins. Every other model's argv is unchanged.
 */
export function localPlannedKvType(env: NodeJS.ProcessEnv = process.env): string | null {
  if (!localMemoryPlanActive(env, isLocalMode(env))) return null;
  if ((env.LLAMA_CACHE_TYPE_K || "").trim() || (env.LLAMA_CACHE_TYPE_V || "").trim()) return null;
  if ((env.MANTHAN_LOCAL_KV_TYPE || "").trim().toLowerCase() !== "f16") return null;
  return isGemma4Model(env.MODEL) || isGemma4Model(env.MANTHAN_LOCAL_MODEL_ID) ? "f16" : null;
}

export function llamaSlotCacheLabel(): string {
  const o = resolveLlamaSlotCacheOptions();
  return (
    `slot-save=${o.savePath}` +
    ` ram=${o.cacheRam ?? "off"}` +
    ` idle=${o.cacheIdleSlots ? "on" : "off"}` +
    ` reuse=${o.cacheReuse}`
  );
}

/** Stable label for base-prefix fingerprint (invalidate on template change). */
export function chatTemplateFingerprintKey(modelPathOrId: string): string {
  const file = resolveChatTemplateFile(modelPathOrId);
  if (file) return `file:${file}`;
  const builtin = inferBuiltinChatTemplate(modelPathOrId);
  if (builtin) return `builtin:${builtin}`;
  if (/^(0|false|off|no)$/i.test((process.env.LLAMA_JINJA || "").trim())) {
    return "no-jinja";
  }
  const forced = process.env.LLAMA_CHAT_TEMPLATE?.trim();
  if (forced) return `forced:${forced}`;
  return "jinja-embedded";
}

/**
 * KV cache types actually passed to the running llama-server (set at spawn from the Metal plan). The prompt-cache
 * fingerprint must use these: the planner can choose a type other than the env/default one (f16 for Gemma 4 26B,
 * a q4_0 step-down elsewhere), and a cache file saved under one KV type must never be restored into another.
 */
let spawnedKvTypes: { cacheTypeK: string; cacheTypeV: string } | null = null;

/**
 * Records the KV types from the argv of the llama-server this agent serves with (`--cache-type-k/v`; absent flags are
 * recorded as "", llama-server's own default). Called for every spawn attempt and when an existing server is adopted
 * (MANTHAN_KEEP_LLAMA), so the last call always describes the server in use. Exported for tests.
 */
export function recordSpawnedKvTypes(argv: readonly string[]): void {
  const k = argv.includes("--cache-type-k") ? argv[argv.indexOf("--cache-type-k") + 1] || "" : "";
  const v = argv.includes("--cache-type-v") ? argv[argv.indexOf("--cache-type-v") + 1] || "" : "";
  spawnedKvTypes = { cacheTypeK: k, cacheTypeV: v };
}

/** Records the KV types of an adopted llama-server (found by its --port) from its process arguments. */
function recordAttachedKvTypes(port: number | undefined): void {
  const row = port ? listLlamaServerProcs().find((p) => parseLlamaArgs(p.args).port === port) : undefined;
  // Unknown process arguments: forget the old record rather than keep a stale one.
  if (row) recordSpawnedKvTypes(row.args.split(/\s+/));
  else resetSpawnedKvTypes();
}

/** Clears the record (tests; also used when an adopted server's arguments cannot be read). */
export function resetSpawnedKvTypes(): void {
  spawnedKvTypes = null;
}

export function llamaKvTypeFingerprint(): { cacheTypeK: string; cacheTypeV: string } {
  if (spawnedKvTypes) return { ...spawnedKvTypes };
  const a = llamaPerfExtraArgs();
  return {
    cacheTypeK: a.includes("--cache-type-k")
      ? a[a.indexOf("--cache-type-k") + 1] || ""
      : "",
    cacheTypeV: a.includes("--cache-type-v")
      ? a[a.indexOf("--cache-type-v") + 1] || ""
      : "",
  };
}

/**
 * Chat formatting for llama-server (b9982+).
 *
 * Prefer each GGUF’s embedded Jinja template (`--jinja`, no `--chat-template`).
 * Some older GGUFs (TheBloke CodeLlama, etc.) ship with NO chat_template;
 * llama then falls back to ChatML and the model emits <|im_start|> loops.
 *
 * CRITICAL: never pass `--jinja` *before* a short built-in name like `llama2`.
 * With jinja on, llama treats that string as the literal template source, so
 * `/apply-template` returns `"llama2"` (~4 tokens) and chat is garbage.
 * Built-in names require `--no-jinja --chat-template <name>`.
 *
 * Devstral official GGUF embeds an OpenHands template with supports_tools=false.
 * Override with Unsloth’s tools-capable jinja so OpenAI tools → [AVAILABLE_TOOLS]
 * and native [TOOL_CALLS] parsing works.
 */
function resolveChatTemplateFile(modelPathOrId: string): string | undefined {
  const forced = process.env.LLAMA_CHAT_TEMPLATE_FILE?.trim();
  if (forced && /^(0|false|off|no)$/i.test(forced)) return undefined;
  if (forced) {
    if (existsSync(forced)) return forced;
    console.warn(`[tools] LLAMA_CHAT_TEMPLATE_FILE missing: ${forced}`);
  }
  const s = modelPathOrId.toLowerCase();
  // 2507 official GGUF embeds OpenHands tools=false - override. Small 2 embeds tools.
  if (
    /devstral/.test(s) &&
    !/devstral-small-2|2512/.test(s) &&
    existsSync(DEVSTRAL_TOOLS_JINJA)
  ) {
    return DEVSTRAL_TOOLS_JINJA;
  }
  return undefined;
}

function inferBuiltinChatTemplate(modelPathOrId: string): string | undefined {
  const forced = process.env.LLAMA_CHAT_TEMPLATE?.trim();
  if (forced) return forced;
  const s = modelPathOrId.toLowerCase();
  // Known GGUFs without usable embedded chat_template metadata.
  if (/codellama|code-llama/.test(s)) return "llama2";
  return undefined;
}

export function llamaChatExtraArgs(modelPathOrId: string): string[] {
  const args: string[] = [];
  const env = (process.env.LLAMA_JINJA || "").trim();
  const jinjaForcedOff = /^(0|false|off|no)$/i.test(env);
  const jinjaForcedOn = /^(1|true|on|yes)$/i.test(env);
  const builtin = inferBuiltinChatTemplate(modelPathOrId);
  const templateFile = !builtin ? resolveChatTemplateFile(modelPathOrId) : undefined;

  if (builtin) {
    // Classic built-in (non-jinja) templates - order matters.
    args.push("--no-jinja", "--chat-template", builtin);
  } else if (jinjaForcedOff) {
    args.push("--no-jinja");
  } else {
    // Default / forced on: use GGUF-embedded Jinja (Qwen, Llama-3, …).
    // Required for OpenAI tools → structured tool_calls (Hermes/Qwen parsers).
    args.push("--jinja");
    // Ensure tool/reasoning parsers stay active (Content-only dumps XML into content).
    args.push("--no-skip-chat-parsing");
    if (templateFile) {
      args.push("--chat-template-file", templateFile);
    }
    if (jinjaForcedOn) {
      // explicit; already pushed
    }
  }
  // Process-wide flag follows the recipe. A none model stays off even when
  // its path contains "mellum" or "thinking". Required models stay on.
  const spawnCaps = capabilitiesForModelRef(modelPathOrId);
  // gpt-oss 20B in local mode: Harmony always thinks; reasoning on so llama.cpp returns it on
  // its own channel (the effort is per request, `llamaReasoningBudgetFields`).
  const reasoningOn =
    spawnCaps.reasoning_mode === "required" ||
    (spawnCaps.reasoning_mode === "optional" && llamaReasoningEnabled()) ||
    isGptOssLocalReasoningModel(modelPathOrId);
  args.push("--reasoning", reasoningOn ? "on" : "off");
  // Budget applies regardless of the --reasoning toggle: North's template
  // ignores the generic toggle but the budget sampler acts on the thinking
  // tag tokens directly. -1 disables the budget flags entirely.
  if (LLAMA_REASONING_BUDGET >= 0) {
    args.push("--reasoning-budget", String(LLAMA_REASONING_BUDGET));
    if (LLAMA_REASONING_BUDGET > 0 && LLAMA_REASONING_BUDGET_MESSAGE) {
      args.push("--reasoning-budget-message", LLAMA_REASONING_BUDGET_MESSAGE);
    }
  }
  // Laguna's autoparser often reports Content-only / no think tags, so the
  // server never derives budget start/end from the template. DeepSeek-transport
  // models extract `<think>` as reasoning_format=deepseek. Qwen3-transport
  // models (Mellum) use llama.cpp's "auto" extractor for the same tags.
  const fmt = (process.env.LLAMA_REASONING_FORMAT || "").trim();
  if (fmt) {
    args.push("--reasoning-format", fmt);
  } else if (reasoningOn) {
    args.push(
      "--reasoning-format",
      spawnCaps.reasoning_transport === "qwen3" ? "auto" : "deepseek",
    );
  }
  return args;
}

/**
 * Laguna GGUF embeds a long Poolside default system prompt. With that text
 * (or similarly long "conversationally-fluent" systems), decode collapses into
 * 〈|SPECIAL_12|〉 loops: empty content/reasoning, think never closes, and
 * --reasoning-budget looks like a no-op. A short system (or empty system to
 * opt out of the embedded default) restores normal decode + budget.
 */
export const LAGUNA_EMBEDDED_DEFAULT_SYSTEM =
  "You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through natural language conversations.";

export const LAGUNA_SAFE_SYSTEM =
  process.env.LLAMA_LAGUNA_SYSTEM?.trim() || "You are a helpful assistant.";

type ChatMessageLike = { role: string; content?: unknown };

export function withLagunaSafeSystem<T extends ChatMessageLike>(
  messages: T[],
  model = activeModelKey(),
): T[] {
  if (!model.includes("laguna") || messages.length === 0) return messages;
  if (/^(0|false|off|no)$/i.test((process.env.LLAMA_LAGUNA_SAFE_SYSTEM || "1").trim())) {
    return messages;
  }
  const first = messages[0];
  const content =
    typeof first.content === "string" ? first.content : "";
  // OpenCode/Manthan already ships a real system (+ tools). Never prepend a
  // stub system - that shifts every token and forces cache_n=0 after base warm.
  const hasRealSystem = messages.some((m) => {
    if (m.role !== "system") return false;
    const c = typeof m.content === "string" ? m.content.trim() : "";
    return c.length > 0;
  });
  if (first.role !== "system") {
    if (hasRealSystem) return messages;
    return [{ role: "system", content: LAGUNA_SAFE_SYSTEM } as T, ...messages];
  }
  const trimmed = content.trim();
  if (!trimmed) return messages; // empty system already opts out of the embed
  if (trimmed === LAGUNA_EMBEDDED_DEFAULT_SYSTEM) {
    return [
      { ...first, content: LAGUNA_SAFE_SYSTEM },
      ...messages.slice(1),
    ];
  }
  // Same failure mode as the embed: ~90+ char "conversationally-fluent…" systems.
  if (
    /conversationally-fluent assistant/i.test(trimmed) &&
    trimmed.length >= 80
  ) {
    return [
      { ...first, content: LAGUNA_SAFE_SYSTEM },
      ...messages.slice(1),
    ];
  }
  return messages;
}

/**
 * Send thinking_token_budget when vLLM can enforce it (reasoning_config set).
 * Laguna/poolside serve adds --reasoning-config in buildVllmServeArgs so budget
 * can force </think> and leave room for content. Opt out: VLLM_SKIP_THINKING_TOKEN_BUDGET=1.
 * MiniMax: skip - budget + enable_thinking yields empty content on vLLM 0.28
 * (completion_tokens=1, finish=stop) until reasoning_effort=none.
 */
export function shouldSendVllmThinkingTokenBudget(
  modelId?: string | null,
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  if (/^(1|true|on|yes)$/i.test(env.VLLM_SKIP_THINKING_TOKEN_BUDGET || "")) {
    return false;
  }
  if (modelId && isMinimaxM27Model(modelId)) return false;
  return true;
}

/**
 * Extra /v1/chat/completions fields so --reasoning-budget actually binds.
 *
 * llama.cpp wires the budget sampler when start/end tags tokenize and
 * generation_prompt prefill includes the start tag (Laguna chat →
 * `<assistant><think>`). Body tags cover residual OAI copy when the parser
 * omits them; chat_template_kwargs keeps enable_thinking on for the jinja
 * branch that opens `<think>`.
 *
 * Kilo/OpenAI `reasoning_effort` (none|low|medium|high) overrides the token
 * budget for this request when provided.
 *
 * Note: Laguna + ngram-mod speculative decoding can emit SPECIAL_12 loops that
 * look like "uncapped thinking" even with a correct budget - see llama-spec.ts.
 * Also see withLagunaSafeSystem for the embedded Poolside system prompt trap.
 */
export function resolveReasoningBudgetTokens(
  reasoningEffort?: string | null,
): number {
  const e = String(reasoningEffort || "")
    .trim()
    .toLowerCase();
  if (/^\d+$/.test(e)) return Math.max(0, Number.parseInt(e, 10));
  const envLow = Number(process.env.LLAMA_REASONING_BUDGET_LOW || 512);
  const envMed = Number(
    process.env.LLAMA_REASONING_BUDGET_MEDIUM || LLAMA_REASONING_BUDGET || 2048,
  );
  const envHigh = Number(process.env.LLAMA_REASONING_BUDGET_HIGH || 4096);
  const envXHigh = Number(process.env.LLAMA_REASONING_BUDGET_XHIGH || 8192);
  // Kilo often omits reasoning_effort. When LLAMA_REASONING=on, default to
  // low (cheap Thinking); set LLAMA_REASONING_UNSET=none to force off unless
  // the client sends an explicit effort.
  if (!e) {
    const defaultUnset = llamaReasoningEnabled() ? "low" : "none";
    const unset = (process.env.LLAMA_REASONING_UNSET || defaultUnset)
      .trim()
      .toLowerCase();
    if (unset === "on" || unset === "default") {
      return Number.isFinite(envMed)
        ? Math.max(0, Math.floor(envMed))
        : LLAMA_REASONING_BUDGET;
    }
    return resolveReasoningBudgetTokens(unset);
  }
  switch (e) {
    case "none":
    case "off":
    case "minimal":
      return 0;
    case "low":
      return Number.isFinite(envLow) ? Math.max(0, Math.floor(envLow)) : 512;
    case "medium":
    case "default":
      return Number.isFinite(envMed)
        ? Math.max(0, Math.floor(envMed))
        : LLAMA_REASONING_BUDGET;
    case "high":
      return Number.isFinite(envHigh) ? Math.max(0, Math.floor(envHigh)) : 4096;
    case "xhigh":
    case "max":
      return Number.isFinite(envXHigh) ? Math.max(0, Math.floor(envXHigh)) : 8192;
    case "adaptive":
      // llama.cpp: -1 does not force-close the think block.
      return -1;
    default:
      return LLAMA_REASONING_BUDGET;
  }
}

/**
 * Reply budget, capped at a quarter of the context.
 *
 * This is reserved, not merely permitted: the prompt budget is n_ctx minus this,
 * so a flat number that suits a 256k GPU would leave a 32k llama.cpp Mac with
 * almost no room to think. The quarter lets one LLAMA_MAX_TOKENS serve both -
 * 32k of reply on the GPU, 8k on the Mac, which is what the Mac already had.
 */
export function resolveReservedOutputTokens(rawCap: number, nCtx: number): number {
  const raw = Number.isFinite(rawCap) && rawCap > 0 ? Math.floor(rawCap) : 4096;
  const ctx = Math.max(1024, Math.floor(nCtx));
  const share = Math.max(4096, Math.floor(ctx / 4));
  return Math.max(256, Math.min(ctx - 512, share, raw));
}

/**
 * Cap for /v1/chat/completions max_tokens.
 * gpt-oss tool rounds: reasoning + Harmony tool markup share one pool. OpenCode
 * advertises 8k output; a 4k LLAMA_MAX_TOKENS clamp truncates mid-call (JSON in
 * reasoning, finish=length) especially at effort=medium/high.
 */
export function resolveCompletionMaxTokens(opts: {
  requested?: number | null;
  envCap: number;
  nCtx: number;
  modelId: string;
  hasTools: boolean;
  reasoningEffort?: string | null;
}): number {
  const softCtx = Math.max(512, opts.nCtx - 512);
  const recipe = capabilitiesForModelRef(opts.modelId);
  const ceiling = recipe.configured
    ? recipe.tested_output
    : Math.floor(opts.envCap);
  const envCap = Math.max(256, Math.min(softCtx, ceiling));
  let cap = envCap;
  if (isGptOss120bVllmModel(opts.modelId) && opts.hasTools) {
    const think = resolveReasoningBudgetTokens(opts.reasoningEffort);
    cap = Math.min(softCtx, Math.max(envCap, 8192, think + 2048));
  }
  const req = opts.requested;
  if (typeof req === "number" && Number.isFinite(req) && req > 0) {
    return Math.min(Math.floor(req), cap);
  }
  return cap;
}

export function llamaReasoningBudgetFields(opts?: {
  reasoningEffort?: string | null;
  /** Recipe lookup. Transport comes from the capability table, not the name. */
  modelId?: string | null;
}): Record<string, unknown> | null {
  // gpt-oss 20B in local mode: Harmony reads only `reasoning_effort` (low, medium, high) and
  // has no think tags, so no enable_thinking and no tag budget; the effort bounds the thinking.
  if (isGptOssLocalReasoningModel(opts?.modelId)) {
    return {
      chat_template_kwargs: { reasoning_effort: gptOssTemplateReasoningEffort(opts?.reasoningEffort) },
      reasoning_budget_tokens: -1,
      reasoning_budget_message: "",
    };
  }
  const caps = capabilitiesForModelRef(opts?.modelId);
  const rawEffort = opts?.reasoningEffort
    ? String(opts.reasoningEffort).trim()
    : "";
  // manthan run sets LLAMA_REASONING when the user turns thinking on.
  // An explicit client effort still wins, including "none". A silent client
  // (Claude Code does not send an effort) gets the deployment's unset level:
  // LLAMA_REASONING_UNSET, else low. manthan run sets it to medium; a 512
  // token budget cut Gemma's plan mid-sentence on every turn (Archive 64),
  // and it carried the rest of the deliberation into the answer.
  const unsetEffort = (process.env.LLAMA_REASONING_UNSET || "low").trim().toLowerCase();
  // "adaptive" is Claude's no-cap signal. It does not turn thinking on.
  // manthan run answering n sets LLAMA_REASONING=off, and that choice stands.
  const adaptive = rawEffort.toLowerCase() === "adaptive";
  const launchOff =
    caps.reasoning_mode === "optional" && !llamaReasoningEnabled();
  const clientEffort =
    adaptive && launchOff
      ? "none"
      : caps.reasoning_mode === "optional" &&
          llamaReasoningEnabled() &&
          !rawEffort
        ? unsetEffort === "on" || unsetEffort === "default"
          ? "medium"
          : unsetEffort
        : rawEffort || undefined;
  const effort = backendReasoningEffort(caps, clientEffort);
  const budget = resolveReasoningBudgetTokens(effort);
  const unlimited = budget < 0;
  const thinkingOn =
    caps.reasoning_mode !== "none" &&
    effort !== "none" &&
    effort !== "off" &&
    effort !== "minimal" &&
    (unlimited || budget > 0);
  const fields: Record<string, unknown> = {
    chat_template_kwargs: { enable_thinking: thinkingOn },
    reasoning_budget_tokens: !thinkingOn ? 0 : unlimited ? -1 : budget,
    reasoning_budget_message:
      thinkingOn && !unlimited ? LLAMA_REASONING_BUDGET_MESSAGE : "",
  };
  // Inkling 2: the template ignores enable_thinking and reads reasoning_effort (none turns
  // thinking off). Same effort in -> same kwarg out, so the effort system turn near the
  // head of the prompt stays fixed across a session's turns.
  const inkling = isInkling2Model(opts?.modelId);
  if (inkling) {
    INKLING_REASONING_FIELDS.add(fields);
    const level = thinkingOn ? inkling2TemplateReasoningEffort(effort) : "none";
    if (level) {
      (fields.chat_template_kwargs as Record<string, unknown>).reasoning_effort = level;
    }
    // Inkling still writes a short thinking message at effort "none" (about 40 tokens). A 0
    // budget forces the end tag at once and the reply never reached visible text: empty content
    // and finish "length" on most requests (release-candidate Inkling run, 8 Dec 2026). -1 leaves the
    // engine's own budget; the thinking goes to reasoning_content, the answer to content.
    if (!thinkingOn) fields.reasoning_budget_tokens = -1;
  }
  if (!thinkingOn) return fields;
  const gemma = caps.reasoning_transport === "gemma";
  fields.reasoning_budget_tokens = unlimited ? -1 : budget;
  fields.reasoning_budget_start_tag = inkling
    ? "<|content_thinking|>"
    : gemma ? "<|channel>thought" : "<think>";
  fields.reasoning_budget_end_tag = inkling
    ? "<|end_message|>"
    : gemma ? "<channel|>" : "</think>";
  fields.reasoning_budget_message = unlimited
    ? ""
    : LLAMA_REASONING_BUDGET_MESSAGE;
  const fmt = (process.env.LLAMA_REASONING_FORMAT || "").trim();
  if (fmt) fields.reasoning_format = fmt;
  else if (caps.reasoning_transport === "deepseek") {
    fields.reasoning_format = "deepseek";
  } else if (caps.reasoning_transport === "qwen3") {
    fields.reasoning_format = "auto";
  }
  return fields;
}

/**
 * llama.cpp shares one max_tokens pool for thinking + answer. If the think
 * budget is ≥ that pool, finish_reason=length lands with empty `content` and
 * chat looks broken (only reasoning_content filled). Cap the budget so a
 * reply always has room.
 */
export function answerTokenReserve(maxTokens: number): number {
  const n = Math.max(0, Math.floor(maxTokens));
  if (n <= 0) return 0;
  return Math.max(64, Math.min(512, Math.floor(n / 2)));
}

/** Fields built by the Inkling branch of `llamaReasoningBudgetFields` (gated by `isInkling2Model`). */
const INKLING_REASONING_FIELDS = new WeakSet<object>();
/**
 * Inkling 2: the smallest thinking budget the cap may leave. Inkling writes a thinking message of
 * about 40-80 tokens even at effort "none" (release-candidate runs, 8 Dec 2026); a budget below that
 * ends the message near its start, the empty-reply failure seen at budget 0.
 */
const INKLING_MIN_THINK_BUDGET_TOKENS = 64;

/** Inkling's verified thinking-off fields (release-candidate re-test: every reply had content, finish stop). */
function inklingThinkingOffFields(): Record<string, unknown> {
  return {
    chat_template_kwargs: { enable_thinking: false, reasoning_effort: "none" },
    reasoning_budget_tokens: -1,
    reasoning_budget_message: "",
  };
}

export function capReasoningBudgetFieldsForMaxTokens(
  fields: Record<string, unknown> | null,
  maxTokens: number,
): Record<string, unknown> | null {
  if (!fields) return null;
  const maxTok = Math.max(0, Math.floor(maxTokens));
  const thinkRaw = Number(fields.reasoning_budget_tokens);
  const think = Number.isFinite(thinkRaw) ? Math.max(0, Math.floor(thinkRaw)) : 0;
  if (think <= 0 || maxTok <= 0) return fields;
  const reserve = answerTokenReserve(maxTok);
  if (think + reserve <= maxTok) return fields;
  const capped = Math.max(0, maxTok - reserve);
  // Inkling 2: a budget of 0 (or near it) plus `{enable_thinking: false}`, which drops the
  // `reasoning_effort` its template reads, is the empty-reply shape (12 of 13 requests empty,
  // finish "length"). Too small a max_tokens for thinking gets Inkling's thinking-off fields instead.
  if (INKLING_REASONING_FIELDS.has(fields) && capped < INKLING_MIN_THINK_BUDGET_TOKENS) {
    return inklingThinkingOffFields();
  }
  const next: Record<string, unknown> = {
    ...fields,
    reasoning_budget_tokens: capped,
  };
  if (capped <= 0) {
    next.reasoning_budget_message = "";
    next.chat_template_kwargs = { enable_thinking: false };
  }
  return next;
}

/**
 * Upstream SSE thinking delta: llama.cpp / DeepSeek use `reasoning_content`;
 * recent vLLM (`--reasoning-parser`) renamed the field to `reasoning`.
 * Accept either so Laguna thinking reaches OpenCode / web chat.
 */
export function sseReasoningDeltaText(delta?: {
  reasoning_content?: string | null;
  reasoning?: string | null;
} | null): string {
  if (!delta) return "";
  if (
    typeof delta.reasoning_content === "string" &&
    delta.reasoning_content.length > 0
  ) {
    return delta.reasoning_content;
  }
  if (typeof delta.reasoning === "string" && delta.reasoning.length > 0) {
    return delta.reasoning;
  }
  return "";
}

/**
 * When deepseek extraction misses, Laguna/Qwen leave think markup in content.
 * Qwen3-Thinking often emits only `</think>` (template already opened `<think>`).
 * Pull that into the reasoning channel instead of discarding it.
 */
export function extractReasoningLeak(text: string): {
  reasoning: string;
  content: string;
} {
  if (!text) return { reasoning: "", content: "" };
  const parts: string[] = [];
  let content = text
    .replace(/Thinking budget reached\s*[-\-]\s*answering now\.?\s*/gi, "")
    .replace(/<think>([\s\S]*?)<\/think>/gi, (_m, body: string) => {
      const t = String(body || "").trim();
      if (t) parts.push(t);
      return "";
    });

  // No paired tags - split on last closer (Qwen3-Next-Thinking).
  if (parts.length === 0) {
    const closeRe = /<\/think>/i;
    let last = -1;
    let m: RegExpExecArray | null;
    const re = /<\/think>/gi;
    while ((m = re.exec(content)) !== null) last = m.index;
    if (last >= 0) {
      const before = content.slice(0, last).trim();
      const after = content.slice(last).replace(closeRe, "");
      if (before) parts.push(before);
      content = after;
    }
  }

  content = content
    .replace(/<\/?think>/gi, "")
    .replace(/^\s*[-\-]\s*answering now\.?\s*/i, "")
    .replace(/^\s+/, "");
  return {
    reasoning: parts.join("\n\n").trim(),
    content: scrubPostThinkContent(content),
  };
}

/**
 * After `</think>`, Qwen3-Thinking often leaves a mid-word crumb on the answer
 * channel (e.g. think ends `calle` + closer + content `ct.` from "called.").
 * Drop those short leftovers so OpenCode does not paint `ct.` above the reply.
 */
export function scrubPostThinkContent(text: string): string {
  if (!text) return "";
  let c = text;
  // The closer can also be split across the reasoning/content boundary, leaving
  // its tail on the answer: a 2026-09-05 permission check replied `/think><block>`
  // where the instruction required the reply to *begin* with `<block>`. Only a
  // remnant containing "think" is dropped, so a reply that really starts with
  // `>` (a quote) survives.
  c = c.replace(/^\s*<?\/?think\s*>/i, "");
  c = c.replace(/^\s*[a-z]{1,4}\.\s*/u, "");
  c = c.replace(/^\s*[a-z]{1,4}(?=\s*[\n\r])/u, "");
  // Drop blank lines after the closer; keep a single leading space (paired-tag answers).
  c = c.replace(/^[\n\r]+/, "");
  return c;
}

/** Drop think open/close tags from a reasoning or content fragment. */
export function stripThinkTags(text: string): string {
  if (!text) return "";
  return text.replace(/<\/?think>/gi, "");
}

/** Drop budget closer + think tags that leaked into assistant content. */
export function stripReasoningLeak(text: string): string {
  return extractReasoningLeak(text).content;
}

export type ThinkContentEmit = { reasoning?: string; content?: string };

/**
 * Live split for Qwen3-Thinking / DeepSeek when the upstream reasoning parser
 * misses and think body streams on `delta.content`. OpenCode renders content
 * immediately, so post-hoc extractReasoningLeak is too late.
 *
 * When `assumeThinking` is true (thinking on, no upstream reasoning channel yet),
 * treat leading content as reasoning until `</think>` (template already opened
 * `<think>`). If upstream starts sending reasoning deltas, call
 * `noteUpstreamReasoning()` so we stop assuming leading content is think - but
 * still split on think tags if they appear in content (never strip tags only;
 * that leaves the think body in the answer channel).
 */
export function createThinkContentGate(opts?: {
  assumeThinking?: boolean;
  /** From reasoning_budget_start_tag. Defaults to the DeepSeek tag. */
  openTag?: string;
  /** From reasoning_budget_end_tag. Defaults to the DeepSeek tag. */
  closeTag?: string;
}) {
  const CLOSE = opts?.closeTag || "</think>";
  const OPEN = opts?.openTag || "<think>";
  let inThink = opts?.assumeThinking === true;
  let carry = "";
  /** Scrub mid-word crumbs only on the first content chunk after a closer. */
  let scrubNextContent = false;

  const endsWithClosePrefix = (s: string): number => {
    const lower = s.toLowerCase();
    const needle = CLOSE.toLowerCase();
    for (let n = Math.min(lower.length, needle.length - 1); n >= 1; n--) {
      if (needle.startsWith(lower.slice(-n))) return n;
    }
    return 0;
  };

  const endsWithOpenPrefix = (s: string): number => {
    const lower = s.toLowerCase();
    const needle = OPEN.toLowerCase();
    for (let n = Math.min(lower.length, needle.length - 1); n >= 1; n--) {
      if (needle.startsWith(lower.slice(-n))) return n;
    }
    return 0;
  };

  const pushEmit = (out: ThinkContentEmit[], kind: "reasoning" | "content", text: string) => {
    if (!text) return;
    let t = text;
    if (kind === "content" && scrubNextContent) {
      t = scrubPostThinkContent(t);
      if (!t) return; // keep scrubbing until a real answer token arrives
      scrubNextContent = false;
    }
    const last = out[out.length - 1];
    if (last && last[kind] != null && Object.keys(last).length === 1) {
      last[kind] += t;
      return;
    }
    out.push(kind === "reasoning" ? { reasoning: t } : { content: t });
  };

  return {
    noteUpstreamReasoning() {
      // Upstream already owns a reasoning channel - don't classify ordinary
      // answer tokens as think. Keep tag/closer splitting for residual leaks.
      inThink = false;
    },
    push(raw: string): ThinkContentEmit[] {
      if (!raw) return [];
      const out: ThinkContentEmit[] = [];
      let s = carry + raw;
      carry = "";
      while (s.length > 0) {
        if (inThink) {
          const idx = s.toLowerCase().indexOf(CLOSE.toLowerCase());
          if (idx >= 0) {
            pushEmit(out, "reasoning", s.slice(0, idx));
            s = s.slice(idx + CLOSE.length);
            inThink = false;
            scrubNextContent = true;
            s = scrubPostThinkContent(s);
            continue;
          }
          const hold = endsWithClosePrefix(s);
          if (hold > 0) {
            pushEmit(out, "reasoning", s.slice(0, -hold));
            carry = s.slice(-hold);
            break;
          }
          pushEmit(out, "reasoning", s);
          s = "";
          continue;
        }
        if (OPEN.toLowerCase().startsWith("<|channel>")) {
          const marker = "<|channel>";
          const at = s.toLowerCase().indexOf(marker);
          if (at >= 0) {
            const after = s.slice(at + marker.length);
            const name = OPEN.slice(marker.length).toLowerCase();
            const head = after.toLowerCase();
            const stillThought =
              head.length === 0 || name.startsWith(head) || head.startsWith(name);
            if (!stillThought) {
              pushEmit(out, "content", stripThinkTags(s.slice(0, at)));
              const closeAt = head.indexOf(CLOSE.toLowerCase());
              if (closeAt < 0) {
                carry = s.slice(at);
                break;
              }
              s = after.slice(closeAt + CLOSE.length);
              continue;
            }
          }
        }
        const openIdx = s.toLowerCase().indexOf(OPEN.toLowerCase());
        const closeIdx = s.toLowerCase().indexOf(CLOSE.toLowerCase());
        if (openIdx >= 0 && (closeIdx < 0 || openIdx < closeIdx)) {
          pushEmit(out, "content", stripThinkTags(s.slice(0, openIdx)));
          s = s.slice(openIdx + OPEN.length);
          inThink = true;
          continue;
        }
        if (closeIdx >= 0) {
          // Closer without open (Qwen) - treat prefix as reasoning.
          pushEmit(out, "reasoning", s.slice(0, closeIdx));
          s = s.slice(closeIdx + CLOSE.length);
          inThink = false;
          scrubNextContent = true;
          s = scrubPostThinkContent(s);
          continue;
        }
        const holdOpen = endsWithOpenPrefix(s);
        const holdClose = endsWithClosePrefix(s);
        const hold = Math.max(holdOpen, holdClose);
        if (hold > 0) {
          pushEmit(out, "content", stripThinkTags(s.slice(0, -hold)));
          carry = s.slice(-hold);
          break;
        }
        pushEmit(out, "content", stripThinkTags(s));
        s = "";
      }
      return out;
    },
    flush(): ThinkContentEmit[] {
      if (!carry) return [];
      if (OPEN.toLowerCase().startsWith("<|channel>")) {
        const marker = "<|channel>";
        const at = carry.toLowerCase().indexOf(marker);
        if (at >= 0) {
          const after = carry.slice(at + marker.length).toLowerCase();
          const name = OPEN.slice(marker.length).toLowerCase();
          if (after.length > 0 && !name.startsWith(after) && !after.startsWith(name)) {
            const before = carry.slice(0, at);
            carry = "";
            if (!before) return [];
            const out: ThinkContentEmit[] = [];
            pushEmit(out, inThink ? "reasoning" : "content", before);
            return out;
          }
        }
      }
      const held = carry;
      carry = "";
      // The stream is finished, so this prefix will not complete a tag.
      // push() would hold it again and the text would never be emitted.
      const out: ThinkContentEmit[] = [];
      pushEmit(out, inThink ? "reasoning" : "content", held);
      return out;
    },
  };
}

/**
 * Human label for boot logs: reasoning toggle + thinking budget. Given the spawn argv, the toggle
 * is the `--reasoning` value the engine actually starts with: gpt-oss 20B in local mode and
 * required-reasoning models start with it on while the process-wide flag stays off, and a release
 * candidate printed "reasoning: off" for gpt-oss although the engine ran `--reasoning on` (8 Dec 2026).
 */
export function reasoningLabel(spawnArgv?: readonly string[]): string {
  const i = spawnArgv ? spawnArgv.lastIndexOf("--reasoning") : -1;
  const fromArgv = spawnArgv && i >= 0 ? spawnArgv[i + 1] : undefined;
  const toggle = fromArgv === "on" || fromArgv === "off" ? fromArgv : llamaReasoningEnabled() ? "on" : "off";
  if (LLAMA_REASONING_BUDGET < 0) return `${toggle} · budget unlimited`;
  if (LLAMA_REASONING_BUDGET === 0) return `${toggle} · budget 0 (no thinking)`;
  return `${toggle} · budget ${LLAMA_REASONING_BUDGET} tokens`;
}

function chatTemplateLabel(modelPathOrId: string): string {
  const file = resolveChatTemplateFile(modelPathOrId);
  if (file) return `${file} (jinja file)`;
  const builtin = inferBuiltinChatTemplate(modelPathOrId);
  if (builtin) return `${builtin} (builtin, --no-jinja)`;
  if (/^(0|false|off|no)$/i.test((process.env.LLAMA_JINJA || "").trim())) {
    return "(none - LLAMA_JINJA=0)";
  }
  return "(gguf embedded / jinja)";
}

function jinjaEnabledFor(modelPathOrId: string): boolean {
  if (inferBuiltinChatTemplate(modelPathOrId)) return false;
  return !/^(0|false|off|no)$/i.test((process.env.LLAMA_JINJA || "1").trim());
}

/** Whether agent should probe llama.cpp `/slots` (false for vLLM). */
let llamaSlotsApiEnabled = true;

export function setLlamaSlotsApiEnabled(enabled: boolean): void {
  llamaSlotsApiEnabled = enabled;
}

export function isLlamaSlotsApiEnabled(): boolean {
  return llamaSlotsApiEnabled;
}

/** Drop leftover slot/KV state after a model (re)load or family switch. */
export async function clearLlamaKvCache(llamaUrl: string) {
  if (!llamaSlotsApiEnabled) return;
  try {
    const slotsRes = await fetch(`${llamaUrl}/slots`);
    if (!slotsRes.ok) return;
    const slots = (await slotsRes.json()) as Array<{ id?: number }>;
    if (!Array.isArray(slots)) return;
    let erased = 0;
    let unsupported = false;
    for (const s of slots) {
      if (s.id == null) continue;
      const res = await fetch(`${llamaUrl}/slots/${s.id}?action=erase`, {
        method: "POST",
      }).catch(() => null);
      if (!res) continue;
      if (res.ok) {
        erased += 1;
        try {
          slotTimeline.record({
            ts: Date.now(),
            slotId: s.id,
            requestType: "slot_erase",
            kvReason: classifyKvDrop({ erased: true }),
            note: "clearLlamaKvCache after model load/reload",
          });
        } catch {
          // ignore
        }
      } else if (res.status === 501) unsupported = true;
    }
    if (erased > 0) {
      clearSlotConversationMarks();
      console.log(`cleared ${erased} llama slot KV cache(s)`);
    } else if (unsupported) {
      // b9982: erase needs --slot-save-path; fresh process already has empty KV.
      console.log(
        "slot KV erase not supported on this llama-server (fresh process = empty cache)",
      );
    }
  } catch {
    // older llama-server builds may lack /slots - ignore
  }
}

/** llama.cpp may return next_token as object or array (b10223+). */
export function slotHasNextToken(nextToken: unknown): boolean {
  if (!nextToken) return false;
  if (Array.isArray(nextToken)) {
    return nextToken.some(
      (t) =>
        t &&
        typeof t === "object" &&
        (t as { has_next_token?: boolean }).has_next_token === true,
    );
  }
  if (typeof nextToken === "object") {
    return (nextToken as { has_next_token?: boolean }).has_next_token === true;
  }
  return false;
}

export function slotLooksBusy(s: {
  id?: number;
  is_processing?: boolean;
  processing?: boolean;
  next_token?: unknown;
}): boolean {
  return (
    s.is_processing === true ||
    s.processing === true ||
    slotHasNextToken(s.next_token)
  );
}

/**
 * Best-effort stop of in-flight llama generation after client cancel.
 * Aborting the HTTP fetch should stop modern llama-server builds (connection
 * close → should_stop). Slot actions on b10223 are only save|restore|erase -
 * there is often no `action=cancel` (returns 400 Invalid action).
 *
 * Auto/P3: normal Stop preserves slot KV (skip erase) so OpenCode can resume
 * warm. Force-erase reasons (supersede, shard detach, …) still wipe.
 */
export async function cancelLlamaBusySlots(
  llamaUrl: string,
  reason = "cancel",
  slotIds?: number[],
): Promise<{
  cancelled: number;
  acknowledged: number[];
  failed: number[];
  preserved: number[];
}> {
  const acknowledged: number[] = [];
  const failed: number[] = [];
  const preserved: number[] = [];
  if (!llamaSlotsApiEnabled) {
    return { cancelled: 0, acknowledged, failed, preserved };
  }
  try {
    let targets: number[] = [];
    const jobScoped =
      !!slotIds && slotIds.length > 0
        ? [...new Set(slotIds.filter((id) => Number.isFinite(id)))]
        : [];
    if (jobScoped.length > 0) {
      targets = jobScoped;
    } else {
      const slotsRes = await fetch(`${llamaUrl}/slots`, {
        signal: AbortSignal.timeout(2000),
      });
      if (!slotsRes.ok) {
        return { cancelled: 0, acknowledged, failed, preserved };
      }
      const slots = (await slotsRes.json()) as Array<{
        id?: number;
        is_processing?: boolean;
        processing?: boolean;
        next_token?: unknown;
      }>;
      if (!Array.isArray(slots)) {
        return { cancelled: 0, acknowledged, failed, preserved };
      }
      for (const s of slots) {
        if (s.id == null) continue;
        if (slotLooksBusy(s)) targets.push(s.id);
      }
      if (targets.length === 0) {
        const parallel = Number(process.env.LLAMA_PARALLEL || "1") || 1;
        if (parallel <= 1) targets = [0];
      }
    }

    const preserveKv =
      preserveSlotOnStopEnabled() && !cancelReasonRequiresErase(reason);

    for (const id of targets) {
      if (preserveKv) {
        // Prefer native cancel when available; never erase on normal Stop.
        const cancelRes = await fetch(
          `${llamaUrl}/slots/${id}?action=cancel`,
          {
            method: "POST",
            headers: { "Content-Length": "0" },
            signal: AbortSignal.timeout(2000),
          },
        ).catch(() => null);
        preserved.push(id);
        try {
          const { recordCancelPreservedKv } = await import(
            "../../../shared/session-cache-telemetry"
          );
          recordCancelPreservedKv(1);
        } catch {
          // ignore
        }
        try {
          slotTimeline.record({
            ts: Date.now(),
            slotId: id,
            requestType: "slot_cancel",
            cancelStatus: cancelRes?.ok ? "acked" : "skipped",
            kvReason: classifyKvDrop({ cancelled: true }),
            note: cancelRes?.ok
              ? `action=cancel preserved KV · ${reason}`
              : `preserve_slot_on_stop: skip erase (HTTP abort stops gen) · ${reason}`,
          });
        } catch {
          // ignore
        }
        continue;
      }

      const res = await fetch(`${llamaUrl}/slots/${id}?action=erase`, {
        method: "POST",
        headers: { "Content-Length": "0" },
        signal: AbortSignal.timeout(3000),
      }).catch(() => null);
      if (res?.ok) {
        acknowledged.push(id);
        try {
          const { recordCancelErasedKv } = await import(
            "../../../shared/session-cache-telemetry"
          );
          recordCancelErasedKv(1);
        } catch {
          // ignore
        }
        try {
          slotTimeline.record({
            ts: Date.now(),
            slotId: id,
            requestType: "slot_cancel",
            cancelStatus: "acked",
            kvReason: classifyKvDrop({ cancelled: true }),
            note: `action=erase · ${reason}`,
          });
        } catch {
          // ignore
        }
      } else {
        failed.push(id);
        console.warn(
          `[llama] slot ${id} erase-cancel failed after ${reason}` +
            (res ? ` (HTTP ${res.status})` : " (unsupported/unreachable)"),
        );
      }
    }
    if (preserved.length > 0) {
      console.log(
        `[llama] preserved KV on ${preserved.length} slot(s) [${preserved.join(",")}] (${reason})`,
      );
    }
    if (acknowledged.length > 0) {
      console.log(
        `[llama] erased ${acknowledged.length} stuck slot(s) [${acknowledged.join(",")}] (${reason})`,
      );
    }
    return {
      cancelled: acknowledged.length + preserved.length,
      acknowledged,
      failed,
      preserved,
    };
  } catch {
    return { cancelled: 0, acknowledged, failed, preserved };
  }
}

/** Snapshot busy slot ids (for job → llama_task/slot mapping). */
export async function listBusyLlamaSlots(
  llamaUrl: string,
): Promise<number[]> {
  if (!llamaSlotsApiEnabled) return [];
  try {
    const slotsRes = await fetch(`${llamaUrl}/slots`, {
      signal: AbortSignal.timeout(2000),
    });
    if (!slotsRes.ok) return [];
    const slots = (await slotsRes.json()) as Array<{
      id?: number;
      is_processing?: boolean;
      processing?: boolean;
      next_token?: unknown;
    }>;
    if (!Array.isArray(slots)) return [];
    return slots
      .filter((s) => s.id != null && slotLooksBusy(s))
      .map((s) => Number(s.id));
  } catch {
    return [];
  }
}

/**
 * Fail fast if chat templating is broken (e.g. literal "llama2" prompt).
 * Manual [INST] completion can still work while /v1/chat/completions is junk.
 * Also verifies Qwen/Hermes-style tool templates when jinja is on.
 */
async function assertChatTemplateApplied(
  llamaUrl: string,
  modelPathOrId: string,
) {
  try {
    const res = await fetch(`${llamaUrl}/apply-template`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "ping" }],
      }),
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) return;
    const body = (await res.json()) as { prompt?: string };
    const prompt = (body.prompt || "").trim();
    if (!prompt) return;
    // Broken: jinja treated the builtin name as the entire template.
    if (
      /^(llama2|llama2-sys|llama3|llama4|chatml|mistral-v\d|phi\d|gemma|zephyr)$/i.test(
        prompt,
      )
    ) {
      throw new Error(
        `chat template not applied - /apply-template returned literal "${prompt}". ` +
          `For ${modelPathOrId}, use --no-jinja --chat-template <name> (not --jinja with a short name).`,
      );
    }
  } catch (err) {
    if (err instanceof Error && /chat template not applied/i.test(err.message)) {
      throw err;
    }
    // endpoint optional on older builds
  }

  if (!jinjaEnabledFor(modelPathOrId)) return;

  try {
    const propsRes = await fetch(`${llamaUrl}/props`, {
      signal: AbortSignal.timeout(5000),
    });
    if (propsRes.ok) {
      const props = (await propsRes.json()) as {
        chat_template?: string;
        chat_template_caps?: {
          supports_tools?: boolean;
          supports_tool_calls?: boolean;
        };
      };
      const caps = props.chat_template_caps || {};
      const tmpl = props.chat_template || "";
      const looksQwenTools =
        /<tool_call>/.test(tmpl) &&
        (/\{%-?\s*if\s+tools/.test(tmpl) || /if tools/.test(tmpl));
      console.log(
        `[tools] jinja caps: supports_tools=${caps.supports_tools === true}` +
          ` supports_tool_calls=${caps.supports_tool_calls === true}` +
          ` qwen_hermes_markers=${looksQwenTools}`,
      );
      if (caps.supports_tools === false || caps.supports_tool_calls === false) {
        console.warn(
          `[tools] Jinja template for ${modelPathOrId} may not support OpenAI tool calls. ` +
            `Roo/Cline need a tools-capable GGUF template (Qwen2.5 Instruct/Coder).`,
        );
      }
    }

    // Confirm tools branch actually renders into the prompt.
    const toolProbe = await fetch(`${llamaUrl}/apply-template`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "analyse the current project" }],
        tools: [
          {
            type: "function",
            function: {
              name: "list_files",
              description: "List files",
              parameters: {
                type: "object",
                properties: { path: { type: "string" } },
                required: ["path"],
              },
            },
          },
        ],
      }),
      signal: AbortSignal.timeout(5000),
    });
    if (toolProbe.ok) {
      const body = (await toolProbe.json()) as { prompt?: string };
      const { ok, flavor } = classifyToolTemplateRender(body.prompt || "");
      console.log(`[tools] apply-template with tools: ${flavor}`);
      if (!ok) {
        console.warn(
          `[tools] Selected Jinja template did not render tools for ${modelPathOrId}. ` +
            `OpenAI tool_calls may fall back to content parsing.`,
        );
      }
    }
  } catch {
    // props / apply-template optional
  }
}
/**
 * Judges the `/apply-template` probe at engine start: did the chat template render the probe tool
 * (`list_files`) into the prompt? Only a diagnostic log line depends on it. Gemma 4 renders tools as
 * `<|tool>declaration:list_files{...}<tool|>`; before it was recognised every Gemma 4 start logged
 * "WARN - tools not rendered" although the tools reached the model (release-candidate check, 8 Dec 2026).
 * Inkling 2 Mini renders a JSON tool list after `<|message_system|>tool_declare<|content_xml|>`
 * (same false warning on a release-candidate Inkling start, 8 Dec 2026).
 */
export function classifyToolTemplateRender(p: string): { ok: boolean; flavor: string } {
  const gemma4 = /<\|tool>declaration:list_files\b/.test(p);
  const inkling = /tool_declare<\|content_xml\|>/.test(p) && /"name"\s*:\s*"list_files"/.test(p);
  // North/Cohere: "# Available Tools" + ```json [...] (not Qwen <tool_call>).
  const ok =
    gemma4 ||
    inkling ||
    (/list_files/.test(p) &&
      (/<tools>/.test(p) ||
        /#\s*Available Tools/i.test(p) ||
        /# Tools/i.test(p) ||
        /tool_call/.test(p) ||
        /\[AVAILABLE_TOOLS\]/.test(p) ||
        /\[TOOL_CALLS\]/.test(p) ||
        (/```json/.test(p) && /"name"\s*:\s*"list_files"/.test(p))));
  const flavor = !ok
    ? "WARN - tools not rendered"
    : gemma4
      ? "ok (Gemma 4 tools)"
      : inkling
        ? "ok (Inkling tools)"
      : /\[AVAILABLE_TOOLS\]/.test(p)
        ? "ok (Mistral/Devstral tools)"
        : /namespace functions\s*\{/.test(p) && /type list_files\b/.test(p)
          ? "ok (Harmony tools)"
        : /#\s*Available Tools/i.test(p) || (/```json/.test(p) && /"name"\s*:\s*"list_files"/.test(p))
          ? "ok (Cohere/North tools)"
          : "ok (Qwen tool prompt)";
  return { ok, flavor };
}

/** Hard ceiling so a bad estimate can't spawn hundreds of slots. */
const LLAMA_PARALLEL_CAP = Math.max(
  1,
  Number(process.env.LLAMA_PARALLEL_CAP || "64") || 64,
);
/** Use up to this fraction of total machine RAM for weights + KV. */
const LLAMA_MEM_FRACTION = (() => {
  const n = Number(process.env.LLAMA_MEM_FRACTION || "0.5");
  if (!Number.isFinite(n) || n <= 0) return 0.5;
  return Math.min(0.9, n);
})();
const LLAMA_PORT_BASE = Number(process.env.LLAMA_PORT || 8080);
const RPC_PORT_BASE = Number(process.env.RPC_PORT || 50052);

export type ManagedRuntime = {
  modelId: string;
  /** Base model family without -sharded suffix. */
  modelFamily: string;
  /** OpenAI-compatible base URL (llama.cpp or vLLM). */
  llamaUrl: string;
  modelPath: string;
  port: number;
  shardRole: ShardRole;
  /** Concurrent chat slots (--parallel) chosen for this process. */
  parallelSlots: number;
  /** LLAMA_PARALLEL when set. Null when the safe RAM count is used as-is. */
  requestedParallelSlots?: number | null;
  /** Slots that fit in RAM. parallelSlots is min(requested, safe). */
  safeParallelSlots?: number;
  /** Which inference backend owns llamaUrl. */
  runtimeKind?: "llamacpp" | "vllm" | "vllm-omni" | "sglang" | "mlx";
  /**
   * Actual engine context window (tokens) for this process.
   * vLLM: `--max-model-len`; llama.cpp: per-slot `LLAMA_CTX`.
   * Advertise this on heartbeats - never a higher admin/OpenCode override.
   */
  contextN?: number;
  /** Estimated KV bytes for one slot. The scheduler does not open past parallelSlots. */
  kvBytesPerSlot?: number;
  /** P2P dial candidates (helper). */
  p2pCandidates?: Array<{ host: string; port: number; kind: string }>;
  peerHost?: string;
  peerPort?: number;
  /**
   * Detach / stop. With MANTHAN_KEEP_LLAMA=1, no-op unless `{ force: true }`
   * (role switch / model change / agent:kill path).
   */
  stop: (opts?: { force?: boolean }) => void;
  /** True while the managed child process is still running. */
  alive: () => boolean;
};

/**
 * Max concurrent chats for this machine.
 * Default: pack as many llama `--parallel` slots as fit in
 * `LLAMA_MEM_FRACTION` (default 50%) of total RAM after weights.
 * Also caps so each slot keeps ≥ `LLAMA_CTX_PER_SLOT` (default 4096) tokens -
 * llama divides `-c` across `--parallel`, so too many slots → tiny contexts
 * (Cline/coding agents blow up with "exceeds available context size (256)").
 * `LLAMA_PARALLEL` is a requested maximum. It cannot exceed the RAM estimate.
 */
export type ParallelSlotPlan = {
  requested: number | null;
  safe: number;
  effective: number;
};

export function parallelSlotCapWarning(plan: ParallelSlotPlan): string | null {
  if (plan.requested != null && plan.requested > plan.effective) {
    return `LLAMA_PARALLEL=${plan.requested} exceeds safe slot count ${plan.safe}; using ${plan.effective}`;
  }
  return null;
}

/** How many slots fit after weights and KV. No env override. */
export function planParallelSlots(opts: {
  modelBytes: number;
  ctx: number;
  totalRamBytes: number;
  memFraction: number;
  requested: number | null;
  localWeightFraction?: number;
  minPerSlot?: number;
  cap?: number;
  modelId?: string;
  cacheTypeK?: string;
  cacheTypeV?: string;
}): ParallelSlotPlan {
  const minPerSlot = Math.max(512, opts.minPerSlot ?? 4096);
  const ctxCap = Math.max(1, Math.floor(Math.max(512, opts.ctx) / minPerSlot));
  const cap = Math.max(1, opts.cap ?? LLAMA_PARALLEL_CAP);
  const frac = Math.min(1, Math.max(0.05, opts.localWeightFraction ?? 1));
  const budget = Math.max(0, opts.totalRamBytes) * opts.memFraction;
  const weightCost = Math.max(0, opts.modelBytes) * frac * 1.2;
  const remain = budget - weightCost;
  let safe = 1;
  if (opts.modelBytes > 0 && remain > 0) {
    const perSlot = estimateKvBytesPerSlot({
      modelBytes: opts.modelBytes,
      ctx: opts.ctx,
      localWeightFraction: frac,
      modelId: opts.modelId,
      cacheTypeK: opts.cacheTypeK,
      cacheTypeV: opts.cacheTypeV,
    });
    safe = Math.floor(remain / Math.max(1, perSlot));
    safe = Math.max(1, Math.min(cap, safe));
  }
  if (safe > ctxCap) safe = ctxCap;
  const requested =
    opts.requested == null
      ? null
      : Math.max(1, Math.min(cap, Math.floor(opts.requested)));
  const effective = requested == null ? safe : Math.max(1, Math.min(requested, safe));
  return { requested, safe, effective };
}

export function readRequestedParallel(
  env: Readonly<Record<string, string | undefined>> = process.env,
): number | null {
  const raw = env.LLAMA_PARALLEL?.trim();
  if (!raw) return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < 1) return null;
  return Math.min(LLAMA_PARALLEL_CAP, Math.floor(n));
}

export function computeParallelSlots(opts: {
  modelPath: string;
  ctx: number;
  /** Leader-local share of --tensor-split (0..1). Full model = 1. */
  localWeightFraction?: number;
  /** When set, this is the requested maximum. Unset uses LLAMA_PARALLEL. */
  requested?: number | null;
  modelId?: string;
}): number {
  return resolveLlamaSlotPlan(opts).effective;
}

export function resolveLlamaSlotPlan(opts: {
  modelPath: string;
  ctx: number;
  localWeightFraction?: number;
  requested?: number | null;
  modelId?: string;
}): ParallelSlotPlan {
  let modelBytes = 0;
  try {
    modelBytes = statSync(opts.modelPath).size;
  } catch {
    modelBytes = 0;
  }
  const minPerSlot = Math.max(
    512,
    Number(process.env.LLAMA_CTX_PER_SLOT || "4096") || 4096,
  );
  const requested =
    opts.requested !== undefined ? opts.requested : readRequestedParallel();
  // Local serve: `serve` sized the slots with the context, checkpoints and prompt cache in one
  // memory budget (shared/local-serve-memory.ts); the RAM-share rule below would second-guess it.
  if (requested != null && localMemoryPlanActive()) {
    return applyPresetParallelCap({ requested, safe: requested, effective: requested }, opts.modelId);
  }
  const plan = planParallelSlots({
    modelBytes,
    ctx: opts.ctx,
    totalRamBytes: totalmem(),
    memFraction: LLAMA_MEM_FRACTION,
    requested,
    localWeightFraction: opts.localWeightFraction,
    minPerSlot,
    cap: LLAMA_PARALLEL_CAP,
    modelId: opts.modelId,
  });
  const warning = parallelSlotCapWarning(plan);
  if (warning) console.warn(warning);
  return applyPresetParallelCap(plan, opts.modelId);
}

function localWeightFraction(tensorSplit?: string): number {
  if (!tensorSplit?.trim()) return 1;
  const parts = tensorSplit
    .split(",")
    .map((x) => Number(x.trim()))
    .filter((n) => Number.isFinite(n) && n > 0);
  if (parts.length < 1) return 1;
  const sum = parts.reduce((a, b) => a + b, 0);
  return parts[0]! / Math.max(sum, 1e-9);
}

/**
 * KV bytes for one slot. Same estimate computeParallelSlots uses to decide
 * how many slots fit. The scheduler must not open a slot past that count.
 * When `modelId` has recipe `kvPer8kGb` (GLM MLA, Qwen GQA, …), that rate is
 * used instead of the legacy weight×0.12 heuristic.
 */
export function estimateKvBytesPerSlot(opts: {
  modelBytes: number;
  ctx: number;
  localWeightFraction?: number;
  modelId?: string;
  cacheTypeK?: string;
  cacheTypeV?: string;
}): number {
  return estimateKvBytesForSlot(opts);
}

export function kvBytesForModel(
  modelPath: string,
  ctx: number,
  modelId?: string,
  cacheTypeK?: string,
  cacheTypeV?: string,
): number {
  let modelBytes = 0;
  try {
    modelBytes = statSync(modelPath).size;
  } catch {
    modelBytes = 0;
  }
  return estimateKvBytesPerSlot({
    modelBytes,
    ctx,
    modelId,
    cacheTypeK,
    cacheTypeV,
  });
}

function throwLlamaStartupFailure(err: Error): never {
  noteStartupFailure({
    oom: /out of memory|\boom\b|failed to allocate|cannot allocate|insufficient memory/i.test(
      err.message,
    ),
  });
  throw err;
}

/** @deprecated Use computeParallelSlots(); LLAMA_PARALLEL is a maximum, not a bypass. */
export function resolveParallelSlots(opts: {
  modelPath: string;
  ctx: number;
  tensorSplit?: string;
}): number {
  return computeParallelSlots({
    modelPath: opts.modelPath,
    ctx: opts.ctx,
    localWeightFraction: localWeightFraction(opts.tensorSplit),
  });
}

async function isPortFree(port: number, host = LLAMA_HOST): Promise<boolean> {
  try {
    const res = await fetch(`http://${host === "0.0.0.0" ? "127.0.0.1" : host}:${port}/v1/models`, {
      signal: AbortSignal.timeout(400),
    });
    if (res) return false;
  } catch {
    // ignore
  }

  return isTcpPortFree(port);
}

/** Real bind check - HTTP probe misses ggml-rpc-server. */
async function isTcpPortFree(port: number, host = "127.0.0.1"): Promise<boolean> {
  // Bind the same way ggml-rpc-server does (host:port). Bun.listen(0.0.0.0)
  // can report free while 127.0.0.1:port is unusable/busy.
  const { createServer } = await import("node:net");
  return await new Promise<boolean>((resolve) => {
    const server = createServer();
    const done = (ok: boolean) => {
      try {
        server.close();
      } catch {
        // ignore
      }
      resolve(ok);
    };
    server.once("error", () => done(false));
    server.listen(port, host, () => done(true));
  });
}

async function allocatePort(base: number, host = LLAMA_HOST): Promise<number> {
  for (let port = base; port < base + 50; port++) {
    if (await isPortFree(port, host)) return port;
  }
  throw new Error(`No free port in range ${base}-${base + 49}`);
}

async function allocateTcpPort(
  base: number,
  bindHost = "127.0.0.1",
  skip: Set<number> = new Set(),
): Promise<number> {
  for (let port = base; port < base + 50; port++) {
    if (skip.has(port)) continue;
    if (await isTcpPortFree(port, bindHost)) return port;
  }
  throw new Error(
    `No free TCP port in ${base}-${base + 49} for ${bindHost}. Stop other helpers (Ctrl+C) or: pkill -f ggml-rpc-server`,
  );
}

function releaseDir(): string {
  return join(BIN_DIR, `llama-${LLAMA_RELEASE}`);
}

const PIN_SHA_NAME = ".manthan-pin-sha";

/** Published tarball sha of the pin last installed into releaseDir(). */
function installedPinSha(): string | null {
  const path = join(releaseDir(), PIN_SHA_NAME);
  if (!existsSync(path)) return null;
  const sha = readFileSync(path, "utf8").trim().split(/\s+/)[0] || "";
  return /^[a-f0-9]{64}$/i.test(sha) ? sha.toLowerCase() : null;
}

function writeInstalledPinSha(sha: string): void {
  writeFileSync(join(releaseDir(), PIN_SHA_NAME), `${sha.toLowerCase()}\n`);
}

/**
 * A published sha with no local record, or a different local record, means
 * the extracted pin must be replaced. No published sha keeps the local pin.
 */
export function llamaPinNeedsReplace(
  localSha: string | null,
  remoteSha: string | null,
): boolean {
  if (!remoteSha) return false;
  return (localSha || "").toLowerCase() !== remoteSha.toLowerCase();
}

/** Directory that holds the binary's companion dylibs (Poolside vs upstream). */
function dylibDirForBin(binPath: string): string {
  return dirname(binPath);
}

/** Running macOS product version (e.g. 15.6.1), or null if not Darwin / unknown. */
function darwinProductVersion(): string | null {
  if (process.platform !== "darwin") return null;
  try {
    const r = spawnSync("sw_vers", ["-productVersion"], {
      encoding: "utf8",
      timeout: 5000,
    });
    const v = (r.stdout || "").trim();
    return /^\d+\.\d+/.test(v) ? v : null;
  } catch {
    return null;
  }
}

function parseSemverMajorMinor(v: string): { major: number; minor: number } | null {
  const m = v.trim().match(/^(\d+)\.(\d+)/);
  if (!m) return null;
  return { major: Number(m[1]), minor: Number(m[2]) };
}

/**
 * Official llama.cpp macOS GitHub assets are currently linked with minos 26.0.
 * Sequoia (15.x) dyld then fails: Symbol not found: _posix_spawn_file_actions_addchdir.
 * Returns a human reason when incompatible, else null.
 */
function darwinLlamaIncompatibleReason(binPath: string): string | null {
  if (process.platform !== "darwin") return null;
  if (!binPath || !existsSync(binPath)) return "llama-server missing";
  const hostVer = darwinProductVersion();
  if (!hostVer) return null;
  const host = parseSemverMajorMinor(hostVer);
  if (!host) return null;

  const impl = join(dylibDirForBin(binPath), "libllama-server-impl.dylib");
  const probePath = existsSync(impl) ? impl : binPath;
  // In-process: /usr/bin/otool is a Command Line Tools stub on a fresh Mac (it pops the
  // "install developer tools" dialog). Null falls through to the spawn probe below.
  const minos = machoMinos(probePath);

  const min = minos ? parseSemverMajorMinor(minos) : null;
  const tooNew =
    min != null &&
    (host.major < min.major ||
      (host.major === min.major && host.minor < min.minor));

  if (!tooNew && min != null) return null;

  const libDir = dylibDirForBin(binPath);
  const probe = spawnSync(binPath, ["--version"], {
    encoding: "utf8",
    timeout: 15_000,
    cwd: libDir,
    env: {
      ...process.env,
      DYLD_LIBRARY_PATH: [libDir, process.env.DYLD_LIBRARY_PATH || ""]
        .filter(Boolean)
        .join(":"),
    },
  });
  const errText = `${probe.stderr || ""}${probe.stdout || ""}`;
  const dyldOs =
    /built for macOS ([\d.]+) which is newer than running OS/i.test(errText) ||
    /Symbol not found:\s*_posix_spawn_file_actions_addchdir/i.test(errText);

  if (!tooNew && !dyldOs) return null;

  const need = minos || "26.0+";
  return (
    `llama.cpp requires macOS ${need}, this Mac is ${hostVer} ` +
    `(GitHub ${LLAMA_RELEASE} macOS assets are minos 26+)`
  );
}

function brewPrefixLlamaCpp(): string | null {
  const brew = Bun.which("brew");
  if (!brew) return null;
  const r = spawnSync(brew, ["--prefix", "llama.cpp"], {
    encoding: "utf8",
    timeout: 30_000,
  });
  if (r.status !== 0) return null;
  const p = (r.stdout || "").trim();
  return p && existsSync(p) ? p : null;
}

function locateBrewLlamaBins(): {
  llamaServer: string;
  rpcServer: string;
} | null {
  const prefix = brewPrefixLlamaCpp();
  if (!prefix) return null;
  const binDir = join(prefix, "bin");
  const llamaServer = join(binDir, "llama-server");
  if (!existsSync(llamaServer)) return null;
  const rpcCandidates = ["rpc-server", "ggml-rpc-server"];
  let rpcServer = "";
  for (const name of rpcCandidates) {
    const p = join(binDir, name);
    if (existsSync(p)) {
      rpcServer = p;
      break;
    }
  }
  // Full-node Macs only need llama-server; reuse it as a stub rpc path if brew
  // formula omitted rpc (ensureRpcReleaseBinaries historically required both).
  if (!rpcServer) rpcServer = llamaServer;
  const bad = darwinLlamaIncompatibleReason(llamaServer);
  if (bad) return null;
  return { llamaServer, rpcServer };
}

function autoBrewLlamaAllowed(): boolean {
  // Local mode installs nothing from the network.
  if (isLocalMode()) return false;
  if (/^(0|false|no|off)$/i.test(process.env.MANTHAN_AUTO_BREW_LLAMA || "")) {
    return false;
  }
  if (/^(1|true|yes|on)$/i.test(process.env.MANTHAN_AUTO_BREW_LLAMA || "")) {
    return true;
  }
  // Mac binary / quiet UX: handle Sequoia without manual env.
  return (
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_STANDALONE || "") ||
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_QUIET || "")
  );
}

/**
 * Prefer Homebrew llama.cpp when GitHub release dylibs need a newer macOS.
 * Optionally `brew install llama.cpp` for standalone Manthan Macs.
 */
async function ensureBrewLlamaBins(): Promise<{
  llamaServer: string;
  rpcServer: string;
} | null> {
  if (process.platform !== "darwin") return null;
  const existing = locateBrewLlamaBins();
  if (existing) return existing;

  const brew = Bun.which("brew");
  if (!brew || !autoBrewLlamaAllowed()) return null;

  const hostVer = darwinProductVersion() || "macOS";
  console.log(
    `[llama] GitHub llama.cpp macOS build is not loadable on ${hostVer}. ` +
      `Installing Sequoia-compatible llama.cpp via Homebrew…`,
  );
  const install = spawnSync(brew, ["install", "llama.cpp"], {
    timeout: 30 * 60_000,
    stdio: "inherit",
  });
  if (install.status !== 0) {
    console.warn(
      `[llama] brew install llama.cpp failed (exit ${install.status ?? "?"})`,
    );
    return null;
  }
  return locateBrewLlamaBins();
}

function clearLlamaBinEnvOverrides(): void {
  delete process.env.LLAMA_SERVER_BIN;
  delete process.env.RPC_SERVER_BIN;
}

function locateInRelease(name: string): string | null {
  const p = join(releaseDir(), name);
  return existsSync(p) ? p : null;
}

function locatePoolsideLagunaServer(): string | null {
  const p = join(POOLSIDE_LAGUNA_DIR, "llama-server");
  return existsSync(p) ? p : null;
}

function locatePoolsideLagunaRpc(): string | null {
  const p = join(POOLSIDE_LAGUNA_DIR, "ggml-rpc-server");
  return existsSync(p) ? p : null;
}

function activeModelKey(): string {
  return (process.env.MODEL || "").trim().toLowerCase();
}

type LlamaFlavor = LlamaRuntimeFlavor;

/**
 * Pick llama flavor from MODEL (+ spec). Used by agent:auto so binaries follow
 * the configured model without manual LLAMA_SERVER_BIN.
 */
/** Bundled runtime id for MODEL (preset override, Mac catalog, default). */
export function llamaRuntimeIdForActiveModel(model = activeModelKey()): string {
  return llamaRuntimeIdForModel(model, {
    presetRuntime: (id) => MODEL_PRESETS[id]?.llamaRuntime ?? null,
  });
}

/**
 * The llama.cpp label of the runtime this model starts on (the boot block). A release candidate printed the
 * default pin ("v0.5.0 commit 7fe450e binaries b11146-slotckpt1") for Inkling 2 Mini, whose engine
 * is llama-latest v1.1.0-manthan1. Models on the default runtime keep `formatLlamaCppBaseline()`.
 */
export function llamaCppBaselineLabelForModel(model = activeModelKey()): string {
  const id = llamaRuntimeIdForActiveModel(model);
  const spec = id === DEFAULT_LLAMA_RUNTIME_ID ? null : llamaRuntimeSpec(id);
  if (!spec) return formatLlamaCppBaseline();
  return formatLlamaCppBaseline({
    release: spec.upstreamTag,
    commit: spec.commit,
    build: spec.build,
    upstreamBuild: spec.upstreamTag,
    ...(spec.patches.length ? { patch: spec.patches.join(" + ") } : {}),
  });
}

function llamaFlavorForModel(model = activeModelKey()): LlamaFlavor {
  return llamaRuntimeFlavor(model, process.env, llamaRuntimeIdForActiveModel(model));
}

function lagunaDflashDraftPath(): string {
  for (const name of LAGUNA_XS_DFLASH_DRAFT_FALLBACKS) {
    const p = join(MODELS_DIR, name);
    if (cachedModelUsable(p)) return p;
  }
  return join(MODELS_DIR, LAGUNA_XS_DFLASH_DRAFT.draftFilename);
}

function poolsideRuntimeReady(): boolean {
  return Boolean(
    locatePoolsideLagunaServer() &&
      locatePoolsideLagunaRpc() &&
      cachedModelUsable(lagunaDflashDraftPath()),
  );
}

function autoProvisionPoolside(): boolean {
  // Default ON for model-based agent:auto. Opt out: LLAMA_AUTO_DFLASH=0
  return !/^(0|false|off|no)$/i.test(
    (process.env.LLAMA_AUTO_DFLASH || "1").trim(),
  );
}

function poolsideSetupScriptPath(): string {
  return join(AGENT_DIR, "..", "..", "scripts", "setup-laguna-dflash.ts");
}

async function provisionPoolsideLagunaRuntime(): Promise<void> {
  if (poolsideRuntimeReady()) return;
  const setup = poolsideSetupScriptPath();
  if (!existsSync(setup)) {
    throw new Error(`missing ${setup}`);
  }
  console.log(
    `[llama] MODEL=${activeModelKey() || "(unset)"} needs Poolside llama.cpp@laguna + DFlash draft - running bun run llama:laguna-dflash (once; LLAMA_AUTO_DFLASH=0 to skip)…`,
  );
  const args = [process.execPath, "run", setup];
  if (locatePoolsideLagunaServer() && locatePoolsideLagunaRpc()) {
    args.push("--skip-build");
  }
  if (cachedModelUsable(lagunaDflashDraftPath())) {
    args.push("--skip-convert");
  }
  const proc = Bun.spawn(args, {
    cwd: join(AGENT_DIR, "..", ".."),
    stdout: "inherit",
    stderr: "inherit",
    env: process.env,
  });
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(
      `llama:laguna-dflash failed (exit ${code}). Fix deps (git/cmake/python/torch) or set LLAMA_SPEC=0 / LLAMA_AUTO_DFLASH=0 to stay on upstream ${LLAMA_RELEASE}.`,
    );
  }
  if (!poolsideRuntimeReady()) {
    throw new Error(
      "Poolside runtime still incomplete after setup - check ~/.infer-pool/bin/llama-poolside-laguna and DFlash GGUF",
    );
  }
}

function locateLlamaServer(): string | null {
  const flavor = llamaFlavorForModel();
  const envBin = process.env.LLAMA_SERVER_BIN;
  if (envBin && existsSync(envBin) && llamaBinMatchesFlavor(envBin, flavor)) {
    return envBin;
  }
  if (flavor === "prism-bonsai") {
    const server = join(prismBonsaiDir(), "llama-server");
    return existsSync(server) ? server : null;
  }
  if (flavor === "llama-latest") {
    return locateBundledRuntimeBins(LATEST_LLAMA_RUNTIME_ID, BIN_DIR)?.llamaServer ?? null;
  }
  if (llamaFlavorForModel() === "poolside-laguna") {
    const poolside = locatePoolsideLagunaServer();
    if (poolside) return poolside;
  }
  // Prefer the pinned release over brew/PATH so every laptop shares LLAMA_RELEASE
  // (required for Laguna + consistent RPC sharding).
  const fromRelease = locateInRelease("llama-server");
  if (fromRelease) return fromRelease;
  const which = Bun.which("llama-server");
  if (which) return which;
  for (const p of [
    "/opt/homebrew/bin/llama-server",
    "/usr/local/bin/llama-server",
  ]) {
    if (existsSync(p)) return p;
  }
  return null;
}

function locateRpcServer(): string | null {
  const flavor = llamaFlavorForModel();
  const envRpc = process.env.RPC_SERVER_BIN;
  if (envRpc && existsSync(envRpc) && llamaBinMatchesFlavor(envRpc, flavor)) {
    return envRpc;
  }
  if (flavor === "prism-bonsai") {
    const dir = prismBonsaiDir();
    for (const name of ["ggml-rpc-server", "rpc-server", "llama-server"]) {
      const p = join(dir, name);
      if (existsSync(p)) return p;
    }
    return null;
  }
  if (flavor === "llama-latest") {
    return locateBundledRuntimeBins(LATEST_LLAMA_RUNTIME_ID, BIN_DIR)?.rpcServer ?? null;
  }
  if (llamaFlavorForModel() === "poolside-laguna") {
    const poolside = locatePoolsideLagunaRpc();
    if (poolside) return poolside;
  }
  for (const name of ["ggml-rpc-server", "rpc-server"]) {
    const fromRelease = locateInRelease(name);
    if (fromRelease) return fromRelease;
  }
  for (const name of ["ggml-rpc-server", "rpc-server"]) {
    const which = Bun.which(name);
    if (which) return which;
  }
  return null;
}

/** Upstream release asset for this OS (Mac Metal / Linux Vulkan-or-CPU). */
function pinnedLlamaReleaseAsset(): { asset: string; label: string } {
  const arch = process.arch === "x64" ? "x64" : "arm64";
  if (process.platform === "darwin") {
    return {
      asset: `llama-${LLAMA_RELEASE}-bin-macos-${arch}.tar.gz`,
      label: `macOS ${arch}`,
    };
  }
  if (process.platform === "linux") {
    // Official releases ship no Linux CUDA builds. Prefer Vulkan (GPU) when
    // NVIDIA is present so sidecar can offload like Mac Metal; else CPU.
    const backend = (process.env.LLAMA_LINUX_BACKEND || "auto")
      .trim()
      .toLowerCase();
    const forceCpu = backend === "cpu" || backend === "0" || backend === "off";
    const forceVulkan = backend === "vulkan";
    const nvidia = !!Bun.which("nvidia-smi");
    if (
      !forceCpu &&
      (forceVulkan || (backend === "auto" && nvidia)) &&
      (arch === "x64" || arch === "arm64")
    ) {
      return {
        asset: `llama-${LLAMA_RELEASE}-bin-ubuntu-vulkan-${arch}.tar.gz`,
        label: `Ubuntu Vulkan ${arch}`,
      };
    }
    return {
      asset: `llama-${LLAMA_RELEASE}-bin-ubuntu-${arch}.tar.gz`,
      label: `Ubuntu CPU ${arch}`,
    };
  }
  throw new Error(
    `Auto-download of llama.cpp RPC binaries only supports macOS/linux (got ${process.platform}). Set LLAMA_SERVER_BIN / RPC_SERVER_BIN.`,
  );
}

function manthanApiHost(): string {
  return (
    process.env.API_HOST ||
    process.env.MANTHAN_API_HOST ||
    ""
  )
    .trim()
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0] || "";
}

function manthanApiAuthCurlHeaders(): string[] {
  const key = apiCredential();
  const ent = (
    process.env.MANTHAN_ENTERPRISE_ID ||
    process.env.ENTERPRISE_ID ||
    ""
  ).trim();
  // Header lines for curl's stdin (`-H @-`): the key never appears on a command line.
  const headers: string[] = [];
  if (key) {
    headers.push(`Authorization: Bearer ${key}`);
  }
  if (ent) {
    headers.push(`X-Enterprise-Id: ${ent}`);
  }
  return headers;
}

function isManthanLlamaDownloadUrl(url: string): boolean {
  return /\/v1\/enterprise\/manthan-llama\/download\//i.test(url);
}

function sha256FileHex(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

/**
 * Candidate download URLs for the pinned llama asset.
 * Manthan slot-ckpt builds are not on ggml-org GitHub - prefer:
 *   1) MANTHAN_LLAMA_RELEASE_BASE
 *   2) API host /v1/enterprise/manthan-llama/download/
 *   3) stock GitHub only for upstream tags (b11146, …)
 */
function pinnedLlamaDownloadUrls(asset: string): string[] {
  const urls: string[] = [];
  const base = (process.env.MANTHAN_LLAMA_RELEASE_BASE || "").trim().replace(
    /\/$/,
    "",
  );
  if (base) urls.push(`${base}/${asset}`);

  const apiHost = manthanApiHost();
  if (apiHost && isManthanSlotCkptPin()) {
    urls.push(
      `https://${apiHost}/v1/enterprise/manthan-llama/download/${encodeURIComponent(asset)}`,
    );
  }

  // Stock upstream tags only - Manthan patch tags are not published by ggml-org.
  if (!isManthanSlotCkptPin() || LLAMA_RELEASE === LLAMA_CPP_BASELINE.upstreamBuild) {
    urls.push(
      `https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_RELEASE}/${asset}`,
    );
  }
  return urls;
}

/** Local tarballs: BIN_DIR cache, <state dir>/manthan-llama, checkout var/. */
function localPinnedLlamaTarballCandidates(asset: string): string[] {
  const out: string[] = [
    join(BIN_DIR, asset),
    join(manthanStateDir(), "manthan-llama", asset),
  ];
  const fromEnv = (process.env.MANTHAN_LLAMA_DIR || "").trim();
  if (fromEnv) out.push(join(fromEnv, asset));

  // Dev: scripts/manthan-node.ts → apps/agent/src → repo root
  try {
    const fromMeta = join(
      dirname(fileURLToPath(import.meta.url)),
      "../../../var/manthan-llama",
      asset,
    );
    out.push(fromMeta);
  } catch {
    // bunfs / odd import.meta
  }
  out.push(join(process.cwd(), "var", "manthan-llama", asset));

  const root = (process.env.INFER_POOL_ROOT || "").trim();
  if (root) out.push(join(root, "var", "manthan-llama", asset));

  return [...new Set(out)];
}

function resolveLocalPinnedLlamaTarball(asset: string): string | null {
  for (const p of localPinnedLlamaTarballCandidates(asset)) {
    try {
      if (existsSync(p) && statSync(p).isFile() && statSync(p).size > 1024) {
        return p;
      }
    } catch {
      // ignore
    }
  }
  return null;
}

/** Local mode never downloads the engine: it ships inside the release binary. */
export const LOCAL_ENGINE_DOWNLOAD_REFUSAL =
  "Local mode does not download the engine. Use the release binary (the engine is bundled with it), " +
  "or set LLAMA_SERVER_BIN to an engine binary already on this machine.";

/** Local mode refuses an engine tarball it cannot check against an embedded sha256. */
export const LOCAL_ENGINE_NO_CHECKSUM_REFUSAL =
  "Local mode only uses an engine tarball whose sha256 is embedded in this binary, and this one has none. " +
  "Use the release binary (the engine is bundled with it), or set LLAMA_SERVER_BIN to an engine binary already on this machine.";

/**
 * The sha256 this binary expects for an engine tarball, from what it embeds: the vendored runtimes
 * (release binary), else the runtime manifest of a source checkout. Never from the network.
 */
export function embeddedLlamaExpectedSha(
  asset: string,
  vendors: readonly LlamaVendor[] = LLAMA_VENDORS,
  manifestPath: string = join(import.meta.dir, "..", "llama-runtime", "manifest.json"),
): string | null {
  const v = vendors.find((x) => x.asset === asset && /^[a-f0-9]{64}$/i.test(x.sha256));
  if (v) return v.sha256.toLowerCase();
  try {
    const m = JSON.parse(readFileSync(manifestPath, "utf8")) as { runtimes?: Record<string, { asset?: string; sha256?: string }> };
    for (const r of Object.values(m.runtimes ?? {})) {
      if (r?.asset === asset && /^[a-f0-9]{64}$/i.test(String(r.sha256 ?? ""))) return String(r.sha256).toLowerCase();
    }
  } catch {
    // no manifest next to the source (a packed binary): only the vendored runtimes count
  }
  return null;
}

async function fetchManthanLlamaExpectedSha(
  asset: string,
): Promise<string | null> {
  // Local mode never asks the API (the embedded engine, or LLAMA_SERVER_BIN, is used as is).
  if (isLocalMode()) return null;
  const apiHost = manthanApiHost();
  const key = apiCredential();
  const ent = (
    process.env.MANTHAN_ENTERPRISE_ID ||
    process.env.ENTERPRISE_ID ||
    ""
  ).trim();
  if (!apiHost || !key) return null;
  const url = `https://${apiHost}/v1/enterprise/manthan-llama/releases`;
  try {
    const headers: Record<string, string> = {
      Authorization: `Bearer ${key}`,
    };
    if (ent) headers["X-Enterprise-Id"] = ent;
    const res = await fetch(url, { headers });
    if (!res.ok) return null;
    const body = (await res.json()) as {
      artifacts?: Array<{ filename?: string; sha256?: string }>;
    };
    const art = (body.artifacts || []).find((a) => a.filename === asset);
    const sha = art?.sha256?.trim();
    return sha && /^[a-f0-9]{64}$/i.test(sha) ? sha : null;
  } catch {
    return null;
  }
}

/**
 * Fetch a Manthan llama tarball (non-default bundled runtime) to `dest`.
 * Same sources as the default pin: MANTHAN_LLAMA_RELEASE_BASE, then the API host.
 * The caller verifies sha256; this returns the X-Content-Sha256 header when sent.
 */
async function downloadManthanLlamaAsset(
  asset: string,
  dest: string,
): Promise<{ ok: boolean; headerSha?: string | null; error?: string }> {
  if (isLocalMode()) return { ok: false, error: LOCAL_ENGINE_DOWNLOAD_REFUSAL };
  const urls: Array<{ url: string; auth: boolean }> = [];
  const base = (process.env.MANTHAN_LLAMA_RELEASE_BASE || "").trim().replace(/\/$/, "");
  if (base) urls.push({ url: `${base}/${asset}`, auth: false });
  const apiHost = manthanApiHost();
  if (apiHost) {
    urls.push({
      url: `https://${apiHost}/v1/enterprise/manthan-llama/download/${encodeURIComponent(asset)}`,
      auth: true,
    });
  }
  const key = apiCredential();
  const ent = (process.env.MANTHAN_ENTERPRISE_ID || process.env.ENTERPRISE_ID || "").trim();
  let error = urls.length ? "" : "no MANTHAN_LLAMA_RELEASE_BASE or API host";
  for (const { url, auth } of urls) {
    if (auth && !key) {
      error = "missing API auth for manthan-llama download";
      continue;
    }
    try {
      const headers: Record<string, string> = {};
      if (auth) {
        headers.Authorization = `Bearer ${key}`;
        if (ent) headers["X-Enterprise-Id"] = ent;
      }
      const res = await fetch(url, { headers });
      if (!res.ok) {
        error = `HTTP ${res.status} for ${url}`;
        continue;
      }
      await Bun.write(dest, res);
      const h = (res.headers.get("x-content-sha256") || "").trim();
      return { ok: true, headerSha: /^[a-f0-9]{64}$/i.test(h) ? h : null };
    } catch (err) {
      error = `${url}: ${err instanceof Error ? err.message : err}`;
    }
  }
  return { ok: false, error };
}

function resolveSlotCkptBuildScript(): string | null {
  const fromEnv = (process.env.MANTHAN_SLOTCKPT_BUILD_SCRIPT || "").trim();
  const candidates: string[] = [];
  if (fromEnv) candidates.push(fromEnv);

  try {
    const meta = fileURLToPath(import.meta.url);
    // Packed bunfs resolves to /$bunfs/root/... - ../../../scripts is useless.
    if (!meta.includes("/$bunfs/") && !meta.startsWith("/$bunfs/")) {
      candidates.push(
        join(dirname(meta), "../../../scripts/build-llama-slot-ckpt.ts"),
      );
    }
  } catch {
    // ignore
  }

  candidates.push(join(process.cwd(), "scripts", "build-llama-slot-ckpt.ts"));
  const root = (process.env.INFER_POOL_ROOT || "").trim();
  if (root) {
    candidates.push(join(root, "scripts", "build-llama-slot-ckpt.ts"));
  }

  // Walk up from cwd for a source checkout (dev convenience).
  let dir = process.cwd();
  for (let i = 0; i < 6; i++) {
    candidates.push(join(dir, "scripts", "build-llama-slot-ckpt.ts"));
    const parent = dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }

  for (const p of candidates) {
    if (p && existsSync(p)) return p;
  }
  return null;
}

async function buildManthanSlotCkptPin(): Promise<{
  llamaServer: string;
  rpcServer: string;
} | null> {
  if (!isManthanSlotCkptPin()) return null;
  if (/^(0|false|off|no)$/i.test(process.env.MANTHAN_AUTO_LLAMA_SLOTCKPT || "")) {
    return null;
  }
  const script = resolveSlotCkptBuildScript();
  if (!script) {
    console.warn(
      "[llama] slot-ckpt auto-build skipped (no scripts/build-llama-slot-ckpt.ts). " +
        "Packed manthan cannot compile llama.cpp. " +
        "From a source checkout: bun scripts/llama-runtime-release.ts builds the engine (then restart).",
    );
    return null;
  }
  console.log(
    `[llama] building ${formatLlamaCppBaseline()} locally (slot checkpoint patch)…`,
  );
  const proc = Bun.spawn(["bun", "run", script], {
    stdout: "inherit",
    stderr: "inherit",
    cwd: join(dirname(script), ".."),
  });
  const code = await proc.exited;
  if (code !== 0) {
    console.warn(`[llama] slot-ckpt build failed (exit ${code})`);
    return null;
  }
  const llamaServer = locateInRelease("llama-server");
  const rpcServer =
    locateInRelease("ggml-rpc-server") || locateInRelease("rpc-server");
  if (!llamaServer || !rpcServer) return null;
  return { llamaServer, rpcServer };
}

async function downloadPinnedLlamaRelease(opts?: {
  /** One status line instead of URLs, curl meters and paths (manthan update / run). */
  quiet?: boolean;
}): Promise<{
  llamaServer: string;
  rpcServer: string;
}> {
  const quiet = opts?.quiet === true;
  const log = (msg: string) => {
    if (!quiet) console.log(msg);
  };
  const { asset, label } = pinnedLlamaReleaseAsset();
  const urls = pinnedLlamaDownloadUrls(asset);
  const tarPath = join(BIN_DIR, asset);
  // Local mode: the expected sha256 comes only from what this binary embeds, and a tarball is never
  // used without one. Connected mode: unchanged (the authenticated API's sha256; see the handoff
  // follow-up about the X-Content-Sha256 fallback below).
  const expectedSha = isLocalMode()
    ? embeddedLlamaExpectedSha(asset)
    : isManthanSlotCkptPin()
      ? await fetchManthanLlamaExpectedSha(asset)
      : null;
  if (isLocalMode() && !expectedSha) throw new Error(LOCAL_ENGINE_NO_CHECKSUM_REFUSAL);
  const tarMatches = (path: string): boolean => {
    if (!existsSync(path) || statSync(path).size <= 1024) return false;
    if (!expectedSha) return true;
    return sha256FileHex(path).toLowerCase() === expectedSha.toLowerCase();
  };

  log(`installing ${formatLlamaCppBaseline()} (${label}, includes ggml-rpc-server)…`);
  mkdirSync(BIN_DIR, { recursive: true });

  if (!tarMatches(tarPath)) {
    if (existsSync(tarPath)) {
      try {
        unlinkSync(tarPath);
      } catch {
        // ignore
      }
    }
    const local = resolveLocalPinnedLlamaTarball(asset);
    if (local && local !== tarPath && tarMatches(local)) {
      log(`  using local tarball: ${local}`);
      copyFileSync(local, tarPath);
    }
  }

  if (!tarMatches(tarPath)) {
    if (isLocalMode()) throw new Error(LOCAL_ENGINE_DOWNLOAD_REFUSAL);
    const curl = Bun.which("curl");
    if (!curl) {
      throw new Error("curl not found - needed to download llama.cpp");
    }
    let downloaded = false;
    let lastErr = "";
    const authHeaders = manthanApiAuthCurlHeaders();
    for (const url of urls) {
      const needsAuth = isManthanLlamaDownloadUrl(url);
      if (needsAuth && authHeaders.length === 0) {
        console.warn(
          `  skip ${url} (no MANTHAN_API_KEY / MACHINE_TOKEN for enterprise download)`,
        );
        lastErr = "missing API auth for manthan-llama download";
        continue;
      }
      log(`  trying: ${url}`);
      const hdrPath = join(BIN_DIR, `${asset}.headers`);
      const args = [
        curl,
        quiet ? "-fsSL" : "-fL",
        "--retry",
        "2",
        "--retry-delay",
        "2",
        ...(needsAuth ? ["-H", "@-"] : []),
        "-D",
        hdrPath,
        "-o",
        tarPath,
        url,
      ];
      const dl = Bun.spawn(args, {
        stdin: needsAuth ? new Blob([`${authHeaders.join("\n")}\n`]) : "ignore",
        stdout: "inherit",
        stderr: "inherit",
      });
      const dlCode = await dl.exited;
      if (dlCode === 0 && existsSync(tarPath) && statSync(tarPath).size > 1024) {
        let headerSha = "";
        try {
          const hdr = readFileSync(hdrPath, "utf8");
          const m = hdr.match(/^x-content-sha256:\s*([a-f0-9]{64})/im);
          if (m) headerSha = m[1]!;
        } catch {
          // ignore
        }
        try {
          if (existsSync(hdrPath)) unlinkSync(hdrPath);
        } catch {
          // ignore
        }
        const want = expectedSha || headerSha;
        if (want) {
          const got = sha256FileHex(tarPath);
          if (got.toLowerCase() !== want.toLowerCase()) {
            lastErr = `sha256 mismatch for ${asset} (expected ${want}, got ${got})`;
            console.warn(`  ${lastErr}`);
            try {
              unlinkSync(tarPath);
            } catch {
              // ignore
            }
            continue;
          }
        }
        downloaded = true;
        log("  download complete");
        break;
      }
      lastErr = `curl exit ${dlCode} for ${url}`;
      try {
        if (existsSync(tarPath)) unlinkSync(tarPath);
        if (existsSync(hdrPath)) unlinkSync(hdrPath);
      } catch {
        // ignore
      }
    }
    if (!downloaded) {
      // Manthan pin: build from source + patch when no downloadable tarball.
      const built = await buildManthanSlotCkptPin();
      if (built) return built;
      throw new Error(
        `failed to fetch ${asset}. ${lastErr || "no urls"}. ` +
          (isManthanSlotCkptPin()
            ? `Build it from a source checkout: bun scripts/llama-runtime-release.ts (then restart).`
            : `Check network / GitHub access.`),
      );
    }
  } else {
    log(`  using cached tarball: ${tarPath}`);
  }

  log("  extracting…");
  const extract = Bun.spawn(["tar", "-xzf", tarPath, "-C", BIN_DIR], {
    stdout: "inherit",
    stderr: "inherit",
  });
  if ((await extract.exited) !== 0) {
    throw new Error("failed to extract llama.cpp release tarball");
  }

  // GitHub / Manthan packs use top-level llama-<tag>/; tolerate flat extract.
  if (!locateInRelease("llama-server")) {
    const dest = releaseDir();
    mkdirSync(dest, { recursive: true });
    for (const name of ["llama-server", "ggml-rpc-server", "rpc-server"]) {
      const src = join(BIN_DIR, name);
      if (existsSync(src) && !existsSync(join(dest, name))) {
        renameSync(src, join(dest, name));
      }
    }
    for (const name of readdirSync(BIN_DIR)) {
      if (!name.startsWith("lib") && !name.endsWith(".dylib")) continue;
      const src = join(BIN_DIR, name);
      const dst = join(dest, name);
      if (existsSync(src) && !existsSync(dst)) {
        try {
          renameSync(src, dst);
        } catch {
          // ignore
        }
      }
    }
  }

  const llamaServer = locateInRelease("llama-server");
  const rpcServer =
    locateInRelease("ggml-rpc-server") || locateInRelease("rpc-server");
  if (!llamaServer || !rpcServer) {
    throw new Error(
      `llama release extracted but binaries missing under ${releaseDir()}`,
    );
  }
  try {
    chmodSync(llamaServer, 0o755);
    chmodSync(rpcServer, 0o755);
  } catch {
    // ignore
  }
  if (expectedSha) writeInstalledPinSha(expectedSha);
  log(`llama-server: ${llamaServer}`);
  log(`rpc-server:   ${rpcServer}`);
  return { llamaServer, rpcServer };
}

export type LlamaPinSyncStatus =
  | "current"
  | "updated"
  | "available"
  | "unavailable";

/**
 * Replace <state dir>/bin/llama-<pin> when the API tarball sha differs.
 * A missing local sha counts as stale once a tarball is published.
 * No published tarball leaves the installed pin alone.
 */
export async function syncManthanLlamaPin(opts?: {
  checkOnly?: boolean;
}): Promise<{ status: LlamaPinSyncStatus; sha256?: string }> {
  if (!isManthanSlotCkptPin()) return { status: "unavailable" };
  let asset = "";
  try {
    asset = pinnedLlamaReleaseAsset().asset;
  } catch {
    return { status: "unavailable" };
  }
  // The runtime embedded in this binary wins: it is the one this binary was released
  // with, so `manthan update` updates the runtime too and a fresh Mac needs no download.
  const embedded = embeddedLlamaPinFor(asset);
  if (embedded) {
    const local = installedPinSha();
    if (!llamaPinNeedsReplace(local, embedded.sha256) && locateInRelease("llama-server")) {
      return { status: "current", sha256: embedded.sha256 };
    }
    if (opts?.checkOnly) return { status: "available", sha256: embedded.sha256 };
    await withRuntimeStatus(() => replacePinDir(() => installEmbeddedLlamaPin(embedded)));
    return { status: "updated", sha256: embedded.sha256 };
  }

  const remote = await fetchManthanLlamaExpectedSha(asset);
  if (!remote) return { status: "unavailable" };
  const local = installedPinSha();
  if (!llamaPinNeedsReplace(local, remote)) {
    return { status: "current", sha256: remote };
  }
  if (opts?.checkOnly) return { status: "available", sha256: remote };

  await withRuntimeStatus(() =>
    replacePinDir(async () => {
      await downloadPinnedLlamaRelease({ quiet: true });
    }),
  );
  return { status: "updated", sha256: remote };
}

/** "[manthan] Updating runtime… done" on one line (two lines when not a terminal). */
async function withRuntimeStatus(work: () => Promise<void>): Promise<void> {
  const tty = process.stderr.isTTY === true;
  const label = "[manthan] Updating runtime…";
  if (tty) process.stderr.write(label);
  else console.log(label);
  try {
    await work();
  } catch (err) {
    if (tty) process.stderr.write(" failed\n");
    throw err;
  }
  if (tty) process.stderr.write(" done\n");
  else console.log("[manthan] Runtime updated.");
}

/** Swap in a new pin; on failure put the previous one back. */
async function replacePinDir(install: () => Promise<void>): Promise<void> {
  const dir = releaseDir();
  const bak = `${dir}.bak`;
  if (existsSync(bak)) rmSync(bak, { recursive: true, force: true });
  if (existsSync(dir)) renameSync(dir, bak);
  try {
    await install();
    if (existsSync(bak)) rmSync(bak, { recursive: true, force: true });
  } catch (err) {
    if (existsSync(dir)) rmSync(dir, { recursive: true, force: true });
    if (existsSync(bak)) renameSync(bak, dir);
    throw err;
  }
}

/** The runtime packed into this binary, when it is the one this Mac needs. */
export function embeddedLlamaPinFor(
  asset: string,
  vendor: LlamaVendor | null = LLAMA_VENDOR,
): LlamaVendor | null {
  return vendor && vendor.asset === asset && /^[a-f0-9]{64}$/i.test(vendor.sha256) ? vendor : null;
}

/** Unpack the embedded runtime into <state dir>/bin/llama-<pin>. */
async function installEmbeddedLlamaPin(v: LlamaVendor): Promise<void> {
  mkdirSync(BIN_DIR, { recursive: true });
  const tarPath = join(BIN_DIR, v.asset);
  await Bun.write(tarPath, Bun.file(v.path));
  const got = sha256FileHex(tarPath).toLowerCase();
  if (got !== v.sha256.toLowerCase()) {
    rmSync(tarPath, { force: true });
    throw new Error(`bundled llama runtime is damaged (sha256 ${got}, expected ${v.sha256})`);
  }
  const extract = Bun.spawn(["tar", "-xzf", tarPath, "-C", BIN_DIR], { stdout: "ignore", stderr: "pipe" });
  if ((await extract.exited) !== 0) {
    throw new Error(`failed to unpack the bundled llama runtime: ${(await new Response(extract.stderr).text()).trim()}`);
  }
  const llamaServer = locateInRelease("llama-server");
  if (!llamaServer) throw new Error(`bundled llama runtime unpacked but llama-server is missing under ${releaseDir()}`);
  for (const name of ["llama-server", "ggml-rpc-server", "rpc-server"]) {
    const bin = locateInRelease(name);
    if (bin) chmodSync(bin, 0o755);
  }
  writeInstalledPinSha(v.sha256);
}

/**
 * Ensure llama-server + rpc-server match MODEL (agent:auto).
 * - Most models → upstream LLAMA_RELEASE pin (auto-download)
 * - Laguna + LLAMA_SPEC → Poolside@laguna (+ auto `llama:laguna-dflash` once)
 */
function acceptLlamaBins(
  bins: { llamaServer: string; rpcServer: string },
  label: string,
): { llamaServer: string; rpcServer: string } | null {
  const reason = darwinLlamaIncompatibleReason(bins.llamaServer);
  if (reason) {
    console.warn(`[llama] skip ${label}: ${reason}`);
    return null;
  }
  process.env.LLAMA_SERVER_BIN = bins.llamaServer;
  process.env.RPC_SERVER_BIN = bins.rpcServer;
  return bins;
}

async function ensureRpcReleaseBinaries(): Promise<{
  llamaServer: string;
  rpcServer: string;
}> {
  const model = activeModelKey();
  const flavor = llamaFlavorForModel(model);
  const envLlama = process.env.LLAMA_SERVER_BIN;
  const envRpc = process.env.RPC_SERVER_BIN;
  if (
    envLlama &&
    existsSync(envLlama) &&
    envRpc &&
    existsSync(envRpc) &&
    llamaBinMatchesFlavor(envLlama, flavor)
  ) {
    const ok = acceptLlamaBins(
      { llamaServer: envLlama, rpcServer: envRpc },
      "LLAMA_SERVER_BIN override",
    );
    if (ok) {
      console.log(
        `[llama] MODEL=${activeModelKey() || "(unset)"} using LLAMA_SERVER_BIN override`,
      );
      return ok;
    }
    console.warn(
      "[llama] clearing LLAMA_SERVER_BIN / RPC_SERVER_BIN (not loadable on this macOS)",
    );
    clearLlamaBinEnvOverrides();
  }

  console.log(
    `[llama] MODEL=${model || "(unset)"} → runtime=${flavor}` +
      (flavor === "upstream"
        ? ` (${LLAMA_RELEASE})`
        : flavor === "prism-bonsai"
          ? ` (Prism ${PRISM_LLAMA_TAG})`
          : flavor === "llama-latest"
            ? ` (bundled ${LATEST_LLAMA_RUNTIME_ID})`
            : " (poolside@laguna + DFlash)"),
  );

  if (flavor === "llama-latest") {
    const bins = await ensureBundledLlamaRuntime(LATEST_LLAMA_RUNTIME_ID, {
      binRoot: BIN_DIR,
      vendors: LLAMA_VENDORS,
      expectedSha: fetchManthanLlamaExpectedSha,
      download: downloadManthanLlamaAsset,
      log: (m) => console.log(m),
    });
    const ok = acceptLlamaBins(bins, LATEST_LLAMA_RUNTIME_ID);
    if (!ok) {
      throw new Error(
        `Bundled llama.cpp ${LATEST_LLAMA_RUNTIME_ID} is not loadable on this Mac. This model is not started on the default runtime.`,
      );
    }
    console.log(`[llama] llama-server: ${bins.llamaServer}`);
    console.log(`[llama] rpc-server:   ${bins.rpcServer}`);
    return ok;
  }

  if (flavor === "prism-bonsai") {
    const bins = await ensurePrismBonsaiBins();
    const ok = acceptLlamaBins(bins, "prism-bonsai");
    if (!ok) {
      throw new Error(
        "Prism llama.cpp is not loadable on this Mac. Bonsai 2 is not started on the default pin.",
      );
    }
    console.log(`[llama] llama-server: ${bins.llamaServer}`);
    console.log(`[llama] rpc-server:   ${bins.rpcServer}`);
    return ok;
  }

  // The DFlash build needs git, cmake, a C compiler and Python. The packed binary has no
  // setup script, and a fresh Mac has no toolchain (running one pops Apple's install dialog).
  // Either way: one line, then Laguna starts on the bundled runtime without DFlash.
  const dflashSkip =
    flavor === "poolside-laguna" && !poolsideRuntimeReady()
      ? lagunaDflashSkipReason({
          platform: process.platform,
          setupScriptExists: existsSync(poolsideSetupScriptPath()),
          devToolsInstalled: () => macDeveloperToolsInstalled(),
        })
      : null;
  if (dflashSkip) console.log(`[manthan] ${dflashSkip}`);

  if (flavor === "poolside-laguna" && !dflashSkip) {
    try {
      if (!poolsideRuntimeReady()) {
        if (!autoProvisionPoolside()) {
          throw new Error(
            "Poolside runtime missing and LLAMA_AUTO_DFLASH=0",
          );
        }
        await provisionPoolsideLagunaRuntime();
      }
      const llamaServer = locatePoolsideLagunaServer()!;
      const rpcServer = locatePoolsideLagunaRpc()!;
      const ok = acceptLlamaBins(
        { llamaServer, rpcServer },
        "poolside-laguna",
      );
      if (ok) {
        console.log(`[llama] llama-server: ${llamaServer}`);
        console.log(`[llama] rpc-server:   ${rpcServer}`);
        return ok;
      }
    } catch (err) {
      console.warn(
        `[llama] Poolside path failed (${err instanceof Error ? err.message : err}) - falling back to upstream ${LLAMA_RELEASE} (no DFlash; Laguna ngram-mod disabled)`,
      );
      // fall through to upstream pin - llamaSpecExtraArgs strips ngram for Laguna
    }
  }

  try {
    const pin = await syncManthanLlamaPin();
    if (pin.status === "updated") {
      console.log(`[llama] pin updated sha256=${pin.sha256}`);
    }
  } catch (err) {
    console.warn(
      `[llama] pin update failed: ${err instanceof Error ? err.message : err}`,
    );
  }

  let releaseLlama = locateInRelease("llama-server");
  let releaseRpc =
    locateInRelease("ggml-rpc-server") || locateInRelease("rpc-server");
  if (releaseLlama && releaseRpc) {
    const ok = acceptLlamaBins(
      { llamaServer: releaseLlama, rpcServer: releaseRpc },
      `pin ${LLAMA_RELEASE}`,
    );
    if (ok) {
      console.log(`[llama] using existing pin ${releaseDir()}`);
      return ok;
    }
  } else {
    console.log(
      `[llama] pin missing under ${releaseDir()} ` +
        `(llama-server=${releaseLlama ? "ok" : "no"} ` +
        `rpc=${releaseRpc ? "ok" : "no"})`,
    );
    // Packed manthan often has a cached tarball under ~/.infer-pool even when
    // the extracted tree was wiped - prefer that before hitting the API.
    const { asset } = pinnedLlamaReleaseAsset();
    const localTar = resolveLocalPinnedLlamaTarball(asset);
    if (localTar) {
      try {
        console.log(`[llama] restoring pin from local tarball ${localTar}`);
        const bins = await downloadPinnedLlamaRelease();
        const ok = acceptLlamaBins(bins, `pin ${LLAMA_RELEASE} local tarball`);
        if (ok) return ok;
      } catch (err) {
        console.warn(
          `[llama] local tarball restore failed: ${
            err instanceof Error ? err.message : err
          }`,
        );
      }
      releaseLlama = locateInRelease("llama-server");
      releaseRpc =
        locateInRelease("ggml-rpc-server") || locateInRelease("rpc-server");
    }
  }

  try {
    const bins = await downloadPinnedLlamaRelease();
    const ok = acceptLlamaBins(bins, `pin ${LLAMA_RELEASE} download`);
    if (ok) return ok;
  } catch (err) {
    console.error(
      "llama.cpp RPC install failed:",
      err instanceof Error ? err.message : err,
    );
  }

  // Mac / Sequoia: resolve the account-served or system runtime lane.
  const { resolveInferenceRuntime } = await import("./runtime-lane");
  const candidate =
    releaseLlama && releaseRpc
      ? { llamaServer: releaseLlama, rpcServer: releaseRpc }
      : null;
  const state = await resolveInferenceRuntime({
    apiHost: process.env.API_HOST || process.env.MANTHAN_API_HOST,
    apiKey:
      apiCredential() || undefined,
    enterpriseId:
      process.env.MANTHAN_ENTERPRISE_ID ||
      process.env.ENTERPRISE_ID ||
      undefined,
    candidateBins: candidate,
  });
  return {
    llamaServer: state.llamaServer,
    rpcServer: state.rpcServer,
  };
}

/** Ensure MODEL-appropriate llama-server exists (downloads / builds as needed). */
export async function ensureLlamaServerBin(): Promise<string> {
  const { llamaServer } = await ensureRpcReleaseBinaries();
  return llamaServer;
}

function downloadChildStdio(): {
  stdout: "inherit" | "ignore";
  stderr: "inherit" | "ignore";
} {
  // Branded UX / quiet: hide curl #### noise; we poll .partial size instead.
  return isEnterpriseUxActive() || agentQuietMode()
    ? { stdout: "ignore", stderr: "ignore" }
    : { stdout: "inherit", stderr: "inherit" };
}

/** Final Content-Length after redirects. 0 when the host does not say. */
async function probeDownloadBytes(url: string, hfToken: string): Promise<number> {
  const curl = Bun.which("curl");
  if (!curl) return 0;
  const args = ["-sI", "-L", "--http1.1", "--max-time", "25"];
  if (hfToken && isHuggingFaceHost(url)) {
    args.push("-H", `Authorization: Bearer ${hfToken}`);
  }
  args.push(url);
  const proc = Bun.spawn([curl, ...args], {
    stdout: "pipe",
    stderr: "ignore",
  });
  const text = await new Response(proc.stdout).text();
  const exit = await proc.exited;
  if (exit !== 0) return 0;
  const matches = [...text.matchAll(/^content-length:\s*(\d+)/gim)];
  const n = matches.length ? Number(matches[matches.length - 1]![1]) : 0;
  return n >= 1_000_000 ? n : 0;
}

async function withDownloadSizeWatch(
  tmp: string,
  already: number,
  run: () => Promise<number>,
  opts?: { expectedBytes?: number; kill?: () => void },
): Promise<number> {
  const expected = opts?.expectedBytes ?? 0;
  let stop = false;
  const watch = (async () => {
    while (!stop) {
      let size = already;
      try {
        if (existsSync(tmp)) size = statSync(tmp).size;
      } catch {
        size = already;
      }
      if (isEnterpriseUxActive()) {
        setUxDownloadProgress({
          bytes: size,
          totalBytes: expected > 0 ? expected : null,
          resuming: already > 0,
        });
      }
      // HF often finishes the body and leaves the HTTP/2 stream open, so curl
      // never exits and the next boot step never starts. The file is done.
      if (expected > 0 && size >= expected) {
        try {
          opts?.kill?.();
        } catch {
          // already gone
        }
        break;
      }
      await Bun.sleep(400);
    }
  })();
  try {
    const code = await run();
    let size = 0;
    try {
      if (existsSync(tmp)) size = statSync(tmp).size;
    } catch {
      size = 0;
    }
    if (expected > 0 && size >= expected) return 0;
    return code;
  } finally {
    stop = true;
    await watch;
  }
}

/**
 * Download a GGUF into MODELS_DIR. Resumes `.partial` files across restarts
 * unless MODEL_DOWNLOAD_FRESH=1 (discard partial, full re-download).
 */
/**
 * `minBytes`: below this the download is treated as an empty or error body (a model file is never
 * that small). Callers that check the exact size and sha256 afterwards (the MLX runtime and MLX
 * weight files, many of them under 1 MB) pass 1.
 */
async function downloadFile(url: string, dest: string, minBytes = 1_000_000) {
  // --offline / MANTHAN_OFFLINE=1: no weight download, in any mode.
  if (isOffline()) throw new Error(offlineRefusal(`The model file ${basename(dest)}`));
  // Public build: plain words and its own progress line (model-download.ts); the internal detail
  // goes to the debug log. The account build keeps its wording.
  const plain = plainDownloadWording();
  if (plain) {
    console.log(`[manthan] Downloading ${basename(dest)} from ${downloadSourceName(url)}`);
    console.log(`[manthan] Saving to ${dest} (kept across restarts; MANTHAN_HOME chooses another folder)`);
    downloadDebug(`from ${url}`);
  } else {
    console.log(`downloading model → ${dest}`);
    console.log(`from ${url}`);
    console.log(
      `disk cache: ${MODELS_DIR} (set MODELS_DIR to change; files are kept across restarts)`,
    );
  }
  setUxStage(
    "weights",
    "active",
    "downloading…",
  );
  const tmp = `${dest}.partial`;
  const hfToken =
    process.env.HF_TOKEN?.trim() ||
    process.env.HUGGING_FACE_HUB_TOKEN?.trim() ||
    "";
  const fresh = /^(1|true|on|yes)$/i.test(
    (process.env.MODEL_DOWNLOAD_FRESH || "").trim(),
  );
  if (fresh) {
    for (const p of [tmp, dest]) {
      if (!existsSync(p)) continue;
      try {
        unlinkSync(p);
        console.log(`MODEL_DOWNLOAD_FRESH=1 - removed ${p}`);
      } catch (err) {
        throw new Error(
          `MODEL_DOWNLOAD_FRESH=1 but could not remove ${p}: ${
            err instanceof Error ? err.message : err
          }. Stop the agent/curl and delete it manually.`,
        );
      }
    }
  }

  let already = 0;
  if (!fresh && existsSync(tmp)) {
    try {
      already = statSync(tmp).size;
    } catch {
      already = 0;
    }
  }
  // Hugging Face Xet CDN signs *per-range* URLs. aria2 split (-x/-s > 1) gets
  // HTTP 403 on most connections. Keep HF on a single stream (curl or aria2 -x1).
  const isHuggingFace = isHuggingFaceHost(url);
  const aria2 = aria2Program();
  const wantMulti = Math.min(
    32,
    Math.max(1, Number(process.env.MODEL_DOWNLOAD_CONNECTIONS || "16") || 16),
  );
  // Non-HF hosts can use multi-conn; HF must stay at 1.
  const connections = isHuggingFace ? 1 : wantMulti;
  const curl = Bun.which("curl");
  // The curl path needs the final size (progress, and the stop at a complete file).
  const expectedBytes = curl && !(aria2 && !isHuggingFace) ? await probeDownloadBytes(url, hfToken) : 0;

  if (already > 0) {
    console.log(
      plain
        ? `[manthan] Resuming partial download from ${formatBytes(already)}${expectedBytes > 0 ? ` of ${formatBytes(expectedBytes)}` : ""}`
        : `resuming partial download from ${(already / 1024 / 1024 / 1024).toFixed(2)} GB…`,
    );
  } else if (plain) {
    downloadDebug("starting clean download (no partial resume)");
  } else {
    console.log("starting clean download (no partial resume)");
  }
  if (aria2 && !isHuggingFace) {
    console.log(`using aria2c (${connections} connections)`);
    const args = [
      "--allow-overwrite=true",
      "--auto-file-renaming=false",
      fresh ? "--continue=false" : "--continue=true",
      `--max-connection-per-server=${connections}`,
      `--split=${connections}`,
      "--min-split-size=1M",
      "--file-allocation=none",
      "--max-tries=5",
      "--retry-wait=2",
      "--summary-interval=5",
      "--console-log-level=notice",
      "-d",
      dirname(tmp),
      "-o",
      tmp.split("/").pop() || "model.partial",
      url,
    ];
    const code = await withDownloadSizeWatch(tmp, already, async () => {
      const proc = Bun.spawn([aria2, ...args], downloadChildStdio());
      return proc.exited;
    });
    if (code !== 0) {
      throw new Error(
        `aria2c download failed (exit ${code}). Partial kept at ${tmp} - re-run to resume.`,
      );
    }
    if (!existsSync(tmp) || statSync(tmp).size < minBytes) {
      throw new Error(
        `download produced empty/tiny file at ${tmp}. Check HF_TOKEN / URL.`,
      );
    }
    renameSync(tmp, dest);
    if (plain) {
      const doneBytes = statSync(dest).size;
      console.log(`[manthan] Download complete: ${formatBytes(doneBytes)}`);
      setUxStage("weights", "done", `${formatBytes(doneBytes)} cached`);
      return;
    }
    const doneGb = (statSync(dest).size / 1024 / 1024 / 1024).toFixed(2);
    console.log(`download complete → ${doneGb} GB cached at ${dest}`);
    setUxStage("weights", "done", `${doneGb} GB cached`);
    return;
  }

  // Prefer curl resume (-C -) - fetch-based downloads used to wipe .partial
  // on every restart, which felt like "no cache" for multi-GB weights.
  // HF Xet: single-stream curl is the reliable path (aria2 multi → 403).
  if (curl) {
    if (isHuggingFace) {
      if (plain) {
        downloadDebug("using curl (single stream) - HF Xet CDN rejects multi-range aria2 (403)");
      } else {
        console.log(
          "using curl (single stream) - HF Xet CDN rejects multi-range aria2 (403)",
        );
      }
    } else if (!aria2) {
      if (plain) {
        downloadDebug("aria2c not found - using curl");
      } else {
        console.warn(
          "aria2c not found - using curl. For faster non-HF downloads: brew install aria2",
        );
      }
    }
    const args = [
      "-L",
      "--fail",
      "--retry",
      "5",
      "--retry-delay",
      "2",
      // HTTP/2 on the HF CDN often stays open after the body, so curl sits at
      // 100% and the boot never reaches Inference. HTTP/1.1 ends with the file.
      "--http1.1",
      "--progress-bar",
      "-o",
      tmp,
    ];
    const auth: string[] = [];
    if (hfToken && isHuggingFaceHost(url)) {
      auth.push("-H", `Authorization: Bearer ${hfToken}`);
      console.log(
        plain
          ? "[manthan] Using HF_TOKEN for an authenticated Hugging Face download"
          : "using HF_TOKEN for authenticated Hugging Face download",
      );
    }
    // Resume (-C -) a partial from an earlier run unless forcing a fresh download, and on every
    // fresh connection: a connection that stays slow is replaced (bounded, with a pause), and a
    // host that keeps the connection open after the body is stopped once the file is complete.
    const code = await curlDownload({
      curl,
      argsFor: (resume) => [...args, ...(resume ? ["-C", "-"] : []), ...auth, url],
      tmp,
      resumeFirst: !fresh && already > 0,
      expectedBytes,
      stdio: plain ? { stdout: "ignore", stderr: "ignore" } : downloadChildStdio(),
      progress: plain && !isEnterpriseUxActive() ? new DownloadProgress() : null,
      onSize: (bytes) => {
        if (!isEnterpriseUxActive()) return;
        setUxDownloadProgress({
          bytes,
          totalBytes: expectedBytes > 0 ? expectedBytes : null,
          resuming: already > 0,
        });
      },
    });
    if (code !== 0) {
      throw new Error(
        `curl download failed (exit ${code}). Partial kept at ${tmp} - re-run to resume.`,
      );
    }
    if (!existsSync(tmp) || statSync(tmp).size < minBytes) {
      throw new Error(
        `download produced empty/tiny file at ${tmp}. Check HF_TOKEN / URL.`,
      );
    }
    renameSync(tmp, dest);
    const doneBytes = statSync(dest).size;
    const doneGb = (doneBytes / 1024 / 1024 / 1024).toFixed(2);
    console.log(
      plain
        ? `[manthan] Download complete: ${formatBytes(doneBytes)}`
        : `download complete → ${doneGb} GB cached at ${dest}`,
    );
    setUxStage("weights", "done", plain ? `${formatBytes(doneBytes)} cached` : `${doneGb} GB cached`);
    return;
  }

  // Fallback: fetch with Range resume when curl is unavailable.
  let startAt = 0;
  if (!fresh && existsSync(tmp)) {
    try {
      startAt = statSync(tmp).size;
    } catch {
      startAt = 0;
    }
  }
  if (startAt > 0) {
    console.log(
      plain
        ? `[manthan] Resuming partial download from ${formatBytes(startAt)}`
        : `resuming partial download from ${(startAt / 1024 / 1024 / 1024).toFixed(2)} GB…`,
    );
  }

  const headers: Record<string, string> = {};
  if (hfToken && isHuggingFaceHost(url)) {
    headers.Authorization = `Bearer ${hfToken}`;
    if (plain) downloadDebug("using HF_TOKEN for authenticated Hugging Face download");
    else console.log("using HF_TOKEN for authenticated Hugging Face download");
  }
  if (startAt > 0) headers.Range = `bytes=${startAt}-`;

  const res = await fetch(url, { redirect: "follow", headers });
  if (startAt > 0 && res.status === 200) {
    // Server ignored Range - restart the partial.
    console.warn("server ignored Range resume; restarting partial from 0");
    startAt = 0;
  }
  if (!res.ok || !res.body) {
    throw new Error(`download failed: ${res.status} ${res.statusText}`);
  }

  const { openSync, writeSync, closeSync } = await import("node:fs");
  const fd = openSync(tmp, startAt > 0 ? "a" : "w");
  const reader = res.body.getReader();
  let downloaded = startAt;
  let lastPct = -1;
  let lastBytesLog = 0;
  const contentLen = Number(res.headers.get("content-length") || 0);
  const total =
    startAt > 0 && res.status === 206 && contentLen > 0
      ? startAt + contentLen
      : contentLen > 0
        ? contentLen
        : 0;
  if (plain) {
    downloadDebug(total > 0 ? `size: ${total} bytes` : "size: unknown (no content-length)");
  } else if (total > 0) {
    console.log(`size: ${(total / 1024 / 1024).toFixed(1)} MB`);
  } else {
    console.log("size: unknown (no content-length)");
  }
  // Public build: the same decimal progress line as the curl path.
  const fetchProgress = plain && !isEnterpriseUxActive() ? new DownloadProgress() : null;
  const fetchStartedAt = Date.now();

  const render = () => {
    if (isEnterpriseUxActive()) {
      setUxDownloadProgress({
        bytes: downloaded,
        totalBytes: total > 0 ? total : null,
        resuming: startAt > 0,
      });
      return;
    }
    if (fetchProgress) {
      const secs = (Date.now() - fetchStartedAt) / 1000;
      fetchProgress.update({ bytes: downloaded, total, bytesPerSec: secs > 0 ? (downloaded - startAt) / secs : null });
      return;
    }
    const mb = downloaded / 1024 / 1024;
    if (total > 0) {
      const pct = Math.min(100, Math.floor((downloaded / total) * 100));
      if (pct === lastPct && pct < 100) return;
      lastPct = pct;
      const barWidth = 24;
      const filled = Math.round((pct / 100) * barWidth);
      const bar = "█".repeat(filled) + "░".repeat(barWidth - filled);
      process.stdout.write(
        `\r  [${bar}] ${pct}%  ${mb.toFixed(1)} / ${(total / 1024 / 1024).toFixed(1)} MB`,
      );
    } else if (downloaded - lastBytesLog > 5 * 1024 * 1024) {
      lastBytesLog = downloaded;
      process.stdout.write(`\r  … ${mb.toFixed(1)} MB downloaded`);
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      writeSync(fd, value);
      downloaded += value.byteLength;
      render();
    }
  } finally {
    closeSync(fd);
  }

  if (fetchProgress) {
    const secs = (Date.now() - fetchStartedAt) / 1000;
    fetchProgress.update({ bytes: downloaded, total, bytesPerSec: secs > 0 ? (downloaded - startAt) / secs : null }, true);
    fetchProgress.end();
    if (total > 0 && downloaded < total) {
      throw new Error(
        `download incomplete: got ${formatBytes(downloaded)}, expected ${formatBytes(total)}. Partial kept at ${tmp} - re-run to resume.`,
      );
    }
  } else if (total > 0) {
    if (!isEnterpriseUxActive()) {
      process.stdout.write(
        `\r  [${"█".repeat(24)}] 100%  ${(downloaded / 1024 / 1024).toFixed(1)} / ${(total / 1024 / 1024).toFixed(1)} MB\n`,
      );
    }
    if (downloaded < total) {
      throw new Error(
        `download incomplete: got ${(downloaded / 1024 / 1024).toFixed(1)} MB, expected ${(total / 1024 / 1024).toFixed(1)} MB. Partial kept at ${tmp} - re-run to resume.`,
      );
    }
  } else if (!isEnterpriseUxActive()) {
    process.stdout.write(
      `\r  … ${(downloaded / 1024 / 1024).toFixed(1)} MB downloaded (done)\n`,
    );
  }
  if (downloaded < minBytes) {
    throw new Error(
      `download produced empty/tiny file (${downloaded} bytes). Check HF_TOKEN / URL.`,
    );
  }
  renameSync(tmp, dest);
  if (plain) {
    const doneBytes = statSync(dest).size;
    console.log(`[manthan] Download complete: ${formatBytes(doneBytes)}`);
    setUxStage("weights", "done", `${formatBytes(doneBytes)} cached`);
    return;
  }
  const doneGb = (statSync(dest).size / 1024 / 1024 / 1024).toFixed(2);
  console.log(`download complete → ${doneGb} GB cached at ${dest}`);
  setUxStage("weights", "done", `${doneGb} GB cached`);
}

function logCachedModel(modelPath: string) {
  // Public build: the decimal size of `pull` and the catalog (5.68 GB, not 5.29); no internal names.
  if (plainDownloadWording()) {
    let bytes = 0;
    try {
      bytes = statSync(modelPath).size;
    } catch {
      // ignore
    }
    console.log(cachedModelLine(modelPath, bytes));
    downloadDebug(`weights stay on disk under ${MODELS_DIR} - restart only reloads into RAM, no re-download`);
    setUxStage("weights", "done", bytes > 0 ? `${formatBytes(bytes)} cached` : "cached");
    return;
  }
  let size = "";
  let gbLabel = "";
  try {
    const gb = statSync(modelPath).size / 1024 / 1024 / 1024;
    size = ` (${gb.toFixed(2)} GB)`;
    gbLabel = `${gb.toFixed(2)} GB cached`;
  } catch {
    // ignore
  }
  console.log(`using cached model: ${modelPath}${size}`);
  console.log(
    `  (weights stay on disk under ${MODELS_DIR} - restart only reloads into RAM, no re-download)`,
  );
  setUxStage("weights", "done", gbLabel || "cached");
}

/** Treat tiny/corrupt cached files as missing so we re-fetch. */
function cachedModelUsable(modelPath: string): boolean {
  if (!existsSync(modelPath)) return false;
  try {
    return statSync(modelPath).size >= 1_000_000;
  } catch {
    return false;
  }
}

function readArtifactStamp(modelPath: string): ArtifactStamp | null {
  const path = artifactStampPath(modelPath);
  if (!existsSync(path)) return null;
  try {
    const parsed = JSON.parse(readFileSync(path, "utf8")) as Partial<ArtifactStamp>;
    if (!parsed.url || !parsed.source || !parsed.revision) return null;
    return { url: parsed.url, source: parsed.source, revision: parsed.revision };
  } catch {
    return null;
  }
}

function writeArtifactStamp(modelPath: string, preset: ModelPreset) {
  if (!preset.artifact) return;
  writeFileSync(
    artifactStampPath(modelPath),
    JSON.stringify({
      url: preset.url,
      source: preset.artifact.source,
      revision: preset.artifact.revision,
    }),
  );
}

/** A preset with artifact identity refuses a file whose sidecar does not match. */
function presetCacheFresh(modelPath: string, preset: ModelPreset): boolean {
  if (!cachedModelUsable(modelPath)) return false;
  if (!preset.artifact) return true;
  return artifactStampMatches(readArtifactStamp(modelPath), {
    url: preset.url,
    source: preset.artifact.source,
    revision: preset.artifact.revision,
  });
}

/** Preset catalog with runtime availability (Laguna gated by llama binary or vLLM). */
export function listModelPresetAvailability(): PresetAvailability[] {
  const ids = [
    ...new Set(Object.values(MODEL_PRESETS).map((p) => p.id)),
  ];
  try {
    const model = process.env.MODEL || "laguna-xs-2.1";
    const sel = selectInferenceRuntime(model);
    if (sel.kind === "mlx") {
      return listPresetAvailability(ids, null).map((p) => ({
        ...p,
        available: true,
        architecture: p.architecture,
      }));
    }
  } catch {
    // fall through to the llama-gated list
  }
  const bin = locateLlamaServer();
  const list = listPresetAvailability(ids, bin);
  try {
    const model = process.env.MODEL || "laguna-xs-2.1";
    const sel = selectInferenceRuntime(model);
    if (sel.kind === "sglang" || sel.kind === "vllm" || sel.kind === "vllm-omni") {
      return list.map((p) =>
        presetSupportsVllm(p.id) ||
        (sel.kind === "vllm" && hasExplicitG4VllmRecipe(p.id)) ||
        MODEL_PRESETS[p.id]?.vllm ||
        p.id === "qwen3-omni-30b-a3b"
          ? { id: p.id, available: true, architecture: p.architecture }
          : p,
      );
    }
  } catch {
    // keep llama-gated list
  }
  return list;
}

/**
 * Fail loudly if MODEL cannot load on the installed llama.cpp / vLLM / SGLang.
 * Never silently switches to another preset.
 */
export async function assertConfiguredModelSupported(
  modelInput: string,
): Promise<void> {
  const sel = selectInferenceRuntime(modelInput);
  logRuntimeSelection(sel);
  if (sel.kind === "sglang") {
    const { resolveSglangPreset } = await import("./runtimes/sglang");
    resolveSglangPreset(modelInput);
    return;
  }
  if (sel.kind === "vllm-omni") {
    const { resolveQwen3OmniVllmPreset } = await import("./runtimes/vllm-omni");
    if (!resolveQwen3OmniVllmPreset(modelInput)) {
      throw new Error(
        `Model "${modelInput}" has no vLLM-Omni recipe. Use MODEL=qwen3-omni-30b-a3b.`,
      );
    }
    return;
  }
  if (sel.kind === "mlx") {
    const { mlxPackForModel } = await loadMlxRuntime();
    const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
    mlxPackForModel(MODEL_PRESETS[key]?.id || key);
    return;
  }
  if (sel.kind === "vllm") {
    const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
    if (!presetSupportsVllm(modelInput) && !hasExplicitG4VllmRecipe(modelInput) && !MODEL_PRESETS[key]?.vllm) {
      throw new Error(
        `Model "${modelInput}" has no vLLM recipe. Use MODEL=laguna-xs-2.1 or MANTHAN_RUNTIME=llamacpp.`,
      );
    }
    return;
  }

  // Prefer pinned release pair so brew/PATH does not fake "supported" state.
  let bin: string | null = null;
  try {
    const pinned = await ensureRpcReleaseBinaries();
    bin = pinned.llamaServer;
  } catch {
    bin = await ensureLlamaServerBin();
  }
  const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
  const preset = MODEL_PRESETS[key];
  if (preset) {
    const gate = isPresetAvailableOnBinary(preset.id, bin);
    if (!gate.available) {
      throw new Error(
        `Model "${preset.id}" is unavailable: ${gate.reason || NEWER_LLAMA_RUNTIME_REASON} ` +
          `Update to a build whose llama.cpp runtime supports it (this one: ${LLAMA_RELEASE}), ` +
          `or choose another model (\`manthan models\`). Never auto-switched.`,
      );
    }
    return;
  }
  if (modelInput.endsWith(".gguf") && existsSync(modelInput)) {
    assertModelLoadable({
      modelId: modelInput.split("/").pop()?.replace(/\.gguf$/i, "") || modelInput,
      modelPath: modelInput,
      llamaBin: bin,
    });
    return;
  }
  if (/laguna/i.test(modelInput)) {
    const gate = isPresetAvailableOnBinary("laguna-xs-2.1", bin);
    if (!gate.available) {
      throw new Error(
        `Model "${modelInput}" is unavailable: ${gate.reason || NEWER_LLAMA_RUNTIME_REASON} ` +
          `Never auto-switched.`,
      );
    }
  }
}

/** The one model downloader (resume, progress, size checks), for `manthan pull`. */
export function downloadModelFile(url: string, dest: string, opts: { minBytes?: number } = {}): Promise<void> {
  return downloadFile(url, dest, opts.minBytes);
}

export async function resolveModelPath(model: string): Promise<{
  modelId: string;
  modelPath: string;
}> {
  if (model.endsWith(".gguf") && existsSync(model)) {
    const modelId = model.split("/").pop() || model;
    const modelPath = model;
    assertModelLoadable({
      modelId: modelId.replace(/\.gguf$/i, ""),
      modelPath,
      llamaBin: locateLlamaServer(),
    });
    return { modelId: modelId.replace(/\.gguf$/i, ""), modelPath };
  }

  if (model.startsWith("http://") || model.startsWith("https://")) {
    mkdirSync(MODELS_DIR, { recursive: true });
    const filename = model.split("/").pop()?.split("?")[0] || "model.gguf";
    const modelPath = join(MODELS_DIR, filename);
    // Gate before download when URL looks like Laguna.
    if (/laguna/i.test(filename) || /laguna/i.test(model)) {
      const gate = isPresetAvailableOnBinary("laguna-xs-2.1", locateLlamaServer());
      if (!gate.available) {
        throw new Error(
          `Model download blocked for Laguna: ${gate.reason || NEWER_LLAMA_RUNTIME_REASON} ` +
            `Set LLAMA_SERVER_BIN to a compatible llama-server first. Never auto-switched.`,
        );
      }
    }
    if (!cachedModelUsable(modelPath)) {
      if (existsSync(modelPath)) {
        console.warn(
          `cached file too small/corrupt - re-downloading: ${modelPath}`,
        );
      }
      await downloadFile(model, modelPath);
    } else {
      logCachedModel(modelPath);
    }
    const modelId = filename.replace(/\.gguf$/i, "");
    assertModelLoadable({
      modelId,
      modelPath,
      llamaBin: locateLlamaServer(),
    });
    return { modelId, modelPath };
  }

  const key = model.toLowerCase().replace(/-sharded$/i, "");
  const preset = MODEL_PRESETS[key];
  if (!preset) {
    const known = Object.keys(MODEL_PRESETS).join(", ");
    throw new Error(
      `Unknown MODEL="${model}". Use a preset (${known}), a .gguf path, or an https://…gguf URL.`,
    );
  }

  // Capability gate before download - never silent fallback.
  if (requiredArchitectureForPreset(preset.id)) {
    const gate = isPresetAvailableOnBinary(preset.id, locateLlamaServer());
    if (!gate.available) {
      throw new Error(
        `Model "${preset.id}" is unavailable: ${gate.reason || NEWER_LLAMA_RUNTIME_REASON} ` +
          `Set LLAMA_SERVER_BIN to a llama.cpp build that supports architecture ` +
          `"${requiredArchitectureForPreset(preset.id)}". ` +
          `Never auto-switched - use MODEL=devstral-small-2507 explicitly for Devstral.`,
      );
    }
  }

  mkdirSync(MODELS_DIR, { recursive: true });
  const modelPath = join(MODELS_DIR, preset.filename);
  // Mac catalog build (same file as the preset): pinned revision + sha256.
  const catalogBuild = macCatalogBuildForPreset(key, preset.filename);
  // Job execution metadata: only a catalog build reports weights revision + quant.
  if (!catalogBuild) setActiveMacWeights(null);
  if (catalogBuild) {
    await ensureCatalogBuild({
      entry: catalogBuild.entry,
      quant: catalogBuild.build.quant,
      modelsDir: MODELS_DIR,
      download: (url, dest) => downloadFile(url, dest),
    });
    logCachedModel(modelPath);
  } else if (!presetCacheFresh(modelPath, preset)) {
    if (existsSync(modelPath) && preset.artifact) {
      console.warn(
        `cached artifact ${preset.artifact.source}@${preset.artifact.revision} does not match - re-downloading: ${modelPath}`,
      );
    } else if (existsSync(modelPath)) {
      console.warn(
        `cached file too small/corrupt - re-downloading: ${modelPath}`,
      );
    } else {
      console.log(`model not cached - downloading preset "${preset.id}"…`);
    }
    await downloadFile(preset.url, modelPath);
    writeArtifactStamp(modelPath, preset);
  } else {
    logCachedModel(modelPath);
  }
  await ensureSpecDraftForPreset(preset);
  assertModelLoadable({
    modelId: preset.id,
    modelPath,
    llamaBin: locateLlamaServer(),
  });
  return { modelId: preset.id, modelPath };
}

/**
 * Download the preset's speculative-decoding draft (e.g. Qwen3.6 MTP head) and
 * point llama-spec at it via env defaults. Explicit LLAMA_SPEC_* env wins;
 * skipped entirely when LLAMA_SPEC is off.
 */
async function ensureSpecDraftForPreset(preset: ModelPreset): Promise<void> {
  if (!preset.draftFilename) return;
  // Unset LLAMA_SPEC is off. Do not download the IQuest 7B draft after the
  // 14B file: that second transfer resets the progress bar (7B is ~53% of 14B).
  if (!speculativeDecodingEnabled()) return;
  if (process.env.LLAMA_SPEC_DRAFT_MODEL || process.env.LLAMA_SPEC_DRAFT_HF) {
    return; // user configured their own draft
  }

  const isLagunaDflash = /draft-dflash/i.test(preset.draftSpecType || "");
  if (isLagunaDflash && !poolsideRuntimeReady()) {
    console.warn(
      `[spec] Laguna DFlash runtime not ready (Poolside bin + ${LAGUNA_XS_DFLASH_DRAFT.draftFilename}). ` +
        `agent:auto should auto-provision; or run bun run llama:laguna-dflash - continuing without draft.`,
    );
    return;
  }

  const draftPath = isLagunaDflash
    ? lagunaDflashDraftPath()
    : join(MODELS_DIR, preset.draftFilename);
  try {
    if (!cachedModelUsable(draftPath)) {
      if (!preset.draftUrl) {
        console.warn(
          `[spec] draft "${preset.draftFilename}" missing under ${MODELS_DIR}` +
            (isLagunaDflash
              ? ` (also checked ${LAGUNA_XS_DFLASH_DRAFT_FALLBACKS.join(", ")}). Run: bun run llama:laguna-dflash`
              : `. No draftUrl configured`) +
            ` - continuing without draft.`,
        );
        return;
      }
      console.log(
        `spec draft not cached - downloading "${preset.draftFilename}"…`,
      );
      await downloadFile(preset.draftUrl, draftPath);
    }

    // Refuse drafts the binary cannot load (llama-server exits fatally on
    // unknown draft arch - e.g. Lucebox `qwen35-dflash-draft` on b10223).
    const draftArch = readGgufArchitecture(draftPath);
    const llamaBin = locateLlamaServer();
    if (
      draftArch &&
      llamaBin &&
      !llamaBinarySupportsArchitecture(llamaBin, draftArch)
    ) {
      console.warn(
        `[spec] draft "${preset.draftFilename}" architecture="${draftArch}" ` +
          `is not supported by this llama-server - skipping draft. ` +
          `LLAMA_SPEC=1 still enables ngram-mod.` +
          (isLagunaDflash
            ? ` Fix: bun run llama:laguna-dflash (do not use Lucebox GGUF).`
            : ""),
      );
      return;
    }

    process.env.LLAMA_SPEC_DRAFT_MODEL = draftPath;
    const wantType = preset.draftSpecType || "draft-mtp";
    const curType = (process.env.LLAMA_SPEC_TYPE || "").trim();
    const curIsGenericOn =
      !curType || /^(1|true|on|yes)$/i.test(curType) || /ngram/i.test(curType);
    // Stale .env from another family (e.g. Laguna draft-dflash while on Gemma).
    const curMismatched =
      !!curType &&
      !curIsGenericOn &&
      !curType
        .split(",")
        .map((s) => s.trim().toLowerCase())
        .includes(wantType.toLowerCase()) &&
      /draft-/i.test(wantType);
    if (curIsGenericOn || curMismatched) {
      if (curMismatched) {
        console.warn(
          `[spec] LLAMA_SPEC_TYPE=${curType} mismatches ${preset.id} - using ${wantType}`,
        );
      }
      process.env.LLAMA_SPEC_TYPE = wantType;
    }
    // DFlash trained block is ~15 draft tokens; MTP Unsloth default is 4.
    if (
      /draft-dflash/i.test(process.env.LLAMA_SPEC_TYPE || "") &&
      !process.env.LLAMA_SPEC_DRAFT_N_MAX &&
      !process.env.LLAMA_DRAFT_N_MAX
    ) {
      process.env.LLAMA_SPEC_DRAFT_N_MAX = "15";
    }
    if (
      /draft-mtp/i.test(process.env.LLAMA_SPEC_TYPE || "") &&
      !process.env.LLAMA_SPEC_DRAFT_N_MAX &&
      !process.env.LLAMA_DRAFT_N_MAX
    ) {
      process.env.LLAMA_SPEC_DRAFT_N_MAX = "4";
    }
    console.log(
      `spec draft ready: ${draftPath}` +
        (draftArch ? ` (arch ${draftArch})` : "") +
        ` (type ${process.env.LLAMA_SPEC_TYPE})`,
    );
  } catch (err) {
    // Draft is an optimization - never block model startup on it.
    console.warn(
      `[spec] draft setup failed (${err instanceof Error ? err.message : err}) - continuing without draft`,
    );
  }
}

function loadedModelLabels(body: unknown): string[] {
  const labels: string[] = [];
  const b = body as {
    data?: Array<{ id?: string }>;
    models?: Array<{ id?: string; name?: string; model?: string }>;
  };
  for (const m of b.data || []) {
    if (m.id) labels.push(m.id);
  }
  for (const m of b.models || []) {
    if (m.id) labels.push(m.id);
    if (m.name) labels.push(m.name);
    if (m.model) labels.push(m.model);
  }
  return labels;
}

function modelMatchesPath(loaded: string[], modelPath: string): boolean {
  const expected = (modelPath.split("/").pop() || "")
    .replace(/\.gguf$/i, "")
    .toLowerCase();
  if (!expected) return true;
  const blob = loaded.join(" | ").toLowerCase();
  if (blob.includes(expected)) return true;
  const parts = expected.split("-").filter((p) => p.length > 1);
  const important = parts.slice(0, 3);
  return important.every((p) => blob.includes(p.toLowerCase()));
}

/** Last slot that was actually started. LLAMA_PARALLEL is not this number. */
export function smokeSlotId(effectiveSlots: number): number {
  const n = Math.max(1, Math.floor(effectiveSlots) || 1);
  return n - 1;
}

export async function waitForOurLlama(
  url: string,
  modelPath: string,
  child: Subprocess,
  timeoutMs = 180_000,
  opts?: {
    requireRelayBytes?: boolean;
    rpcFailed?: () => boolean;
    rpcFailKind?: () => "connect" | "hello" | "version" | null;
    /** Direct ggml: helper ids whose LAN-shim bytes are pushed over WS. */
    helperIds?: string[];
    /** Mid-ship helper expand - kill llama and rebind with the larger set. */
    shouldAbort?: () => boolean;
    /** Slots actually started after the RAM cap. Smoke uses the last of these. */
    effectiveSlots?: number;
    /** Recent llama output, read when it exits early to name the cause. */
    outputTail?: () => string;
    /**
     * Public build, local engine: the model name for the plain progress lines ("Starting the
     * inference engine for <model>…", "Loading <model> into memory…"). The internal lines then
     * print only with MANTHAN_DEBUG=1 / MANTHAN_VERBOSE=1.
     */
    modelLabel?: string;
    /** The build whose wording to use (default: this binary's). */
    distribution?: Distribution;
  },
) {
  const start = Date.now();
  const plainStart =
    opts?.modelLabel && plainEngineWording(opts.distribution) ? new EngineStartProgress(opts.modelLabel) : null;
  /** Internal status line: as is in the account build, debug only behind the plain progress. */
  const statusLine = (line: string) => (plainStart ? engineDebug(line) : console.log(line));
  plainStart?.update("starting", 0);
  let lastStatusLog = 0;
  const mb = (b: number) => (b / (1024 * 1024)).toFixed(1);
  let exited: number | null = child.exitCode;
  void child.exited.then((code) => {
    exited = code;
  });

  let upAtStart = 0;
  try {
    const { getRelayProgress } = await shardingRelay();
    upAtStart = getRelayProgress().upBytes;
  } catch {
    // ignore
  }

  let lastUp = upAtStart;
  let lastUpAt = Date.now();
  const helperIds = opts?.helperIds || [];

  const progressSuffix = async () => {
    // Full / local spawn: no RPC meter.
    if (opts?.requireRelayBytes === false && helperIds.length === 0) {
      return "";
    }
    // Direct LAN: llama owns the TCP - use helper-reported shim bytes for %.
    if (opts?.requireRelayBytes === false) {
      try {
        const { getRemoteHelperShipProgress } = await shardingRelay();
        const p = getRemoteHelperShipProgress(helperIds);
        if (p.pct != null) {
          const bar = progressBar(p.pct);
          // Overrun is normal for MoE/RPC - meter is approximate; llama may
          // still be mapping tensors after bytes plateau.
          const over =
            p.expectedBytes > 0 && p.upBytes > p.expectedBytes
              ? ` (estimate low; loading/finalizing)`
              : "";
          return ` · RPC direct ${bar} ~${p.pct}% (${mb(p.upBytes)}/${mb(p.expectedBytes)}MB)${over}`;
        }
        if (p.upBytes > 0) {
          return ` · RPC direct ↑${mb(p.upBytes)}MB (estimating…)`;
        }
      } catch {
        // fall through
      }
      const elapsed = Math.floor((Date.now() - start) / 1000);
      return ` · RPC direct/LAN (~${elapsed}s; waiting helper byte reports…)`;
    }
    try {
      const { getRelayProgress } = await shardingRelay();
      const p = getRelayProgress();
      const up = Math.max(0, p.upBytes - upAtStart);
      if (up > lastUp) {
        lastUp = up;
        lastUpAt = Date.now();
      }
      if (p.pct != null) {
        const bar = progressBar(p.pct);
        const over =
          p.expectedBytes > 0 && up > p.expectedBytes
            ? ` (estimate low; loading/finalizing)`
            : "";
        return ` · RPC ${bar} ~${p.pct}% (${mb(p.upBytes)}/${mb(p.expectedBytes)}MB)${over}`;
      }
      if (up > 0) {
        return ` · RPC ↑${mb(up)}MB (estimating…)`;
      }
      return " · RPC 0% (no tunnel bytes yet)";
    } catch {
      return "";
    }
  };

  const logTag =
    opts?.requireRelayBytes === false && helperIds.length === 0
      ? "[llama]"
      : "[leader]";

  while (Date.now() - start < timeoutMs) {
    if (opts?.shouldAbort?.()) {
      try {
        child.kill();
      } catch {
        // ignore
      }
      throw new Error("BIND_ABORT_EXPAND");
    }
    if (exited != null || child.exitCode != null) {
      const code = exited ?? child.exitCode;
      // Full/local spawn: no helpers. SIGABRT (134) is a local llama crash
      // (Metal/OOM/weights), not ggml HELLO - do not blame a helper.
      const rpcMode =
        helperIds.length > 0 || opts?.requireRelayBytes !== false;
      const rpcFailed = Boolean(opts?.rpcFailed?.());
      // SIGABRT during RPC startup is almost always a failed ggml HELLO.
      const rpcish =
        rpcMode &&
        (rpcFailed || code === 134 || code === 6 /* SIGABRT */);
      if (rpcish) {
        const kind = opts?.rpcFailKind?.() || "hello";
        if (kind === "connect") {
          throw new Error(
            `llama-server could not TCP-connect to helper RPC (code ${code}). ` +
              `Helper ggml-rpc is likely busy/wedged (single-client). ` +
              `Leader auto hard-resets the helper and retries LAN HELLO.`,
          );
        }
        throw new Error(
          `llama-server exited (code ${code}) during RPC HELLO to helper. ` +
            `Usually a wedged single-client ggml-rpc on the helper (leftover bridge), ` +
            `not a build mismatch. Leader auto hard-resets helpers and retries; ` +
            `manual last resort: bun run agent:kill && bun run agent:auto on the helper ` +
            `(same LLAMA_RELEASE=${LLAMA_RELEASE}).`,
        );
      }
      if (rpcMode) {
        throw new Error(
          `llama-server exited early (code ${code}). Check RPC/helper logs above.`,
        );
      }
      if (opts?.outputTail) {
        await Bun.sleep(150); // let the stderr reader take dyld's last lines
        const lib = missingDylibFromOutput(opts.outputTail());
        if (lib) throw new Error(runtimeLibraryMissingMessage(lib));
      }
      throw new Error(
        `RUNTIME_START_FAILED: inference process exited (code ${code}). ` +
          `Often memory pressure on this Mac. Re-run with ./manthan run --verbose.`,
      );
    }
    if (opts?.rpcFailed?.()) {
      const kind = opts?.rpcFailKind?.() || "hello";
      if (kind === "connect") {
        throw new Error(
          `llama-server Failed to connect to helper RPC. ` +
            `ggml-rpc is single-client - a prior probe/bridge can block llama. ` +
            `Leader auto hard-resets the helper and retries LAN HELLO.`,
        );
      }
      if (kind === "version") {
        throw new Error(
          `llama-server RPC version mismatch with helper. ` +
            `Both laptops must use LLAMA_RELEASE=${LLAMA_RELEASE}: ` +
            `bun run agent:kill && bun run agent:auto.`,
        );
      }
      throw new Error(
        `llama-server failed RPC HELLO to helper (malformed/crash). ` +
          `Often a wedged helper ggml (Accept/Close flap). Leader auto hard-resets helpers and retries; ` +
          `manual last resort: bun run agent:kill && bun run agent:auto ` +
          `(LLAMA_RELEASE=${LLAMA_RELEASE}).`,
      );
    }

    const elapsedSec = Math.floor((Date.now() - start) / 1000);

    // Fail fast: expected helper weight share but tunnel moved 0 bytes.
    // Skip on DIRECT - llama owns the TCP; leader counters stay 0 while shipping.
    if (opts?.requireRelayBytes !== false && elapsedSec >= 45) {
      try {
        const { getRelayProgress } = await shardingRelay();
        const p = getRelayProgress();
        if (p.expectedBytes > 0) {
          const up = Math.max(0, p.upBytes - upAtStart);
          if (up === 0 && p.downBytes === 0) {
            throw new Error(
              `RPC transferred 0 bytes for ${elapsedSec}s (expected ~${(p.expectedBytes / (1024 * 1024)).toFixed(0)}MB) - ` +
                `helper ggml-rpc bridge is not working. ` +
                `Start helper first (bun run agent:auto), confirm "[p2p] connected" / "[relay] helper bridged", then restart leader.`,
            );
          }
        }
      } catch (err) {
        if (err instanceof Error && /RPC transferred 0 bytes/.test(err.message)) {
          throw err;
        }
      }
    }

    // Stuck at ~99%: bytes stopped moving while llama still returns 503.
    if (
      opts?.requireRelayBytes !== false &&
      elapsedSec >= 60 &&
      Date.now() - lastUpAt > 45_000
    ) {
      const stuckMb = mb(Math.max(0, lastUp - upAtStart));
      throw new Error(
        `RPC stalled for 45s at ↑${stuckMb}MB while llama still loading (often wedged by extra P2P dials to single-client ggml-rpc). ` +
          `Restart helper then leader (latest agent keeps one live LAN tunnel).`,
      );
    }

    try {
      const res = await fetch(`${url}/v1/models`);
      if (res.status === 503) {
        if (Date.now() - lastStatusLog >= 2000) {
          lastStatusLog = Date.now();
          plainStart?.update("loading", elapsedSec);
          statusLine(
            `${logTag} loading model… ${elapsedSec}s${await progressSuffix()}`,
          );
          setUxStage("engine", "active", `loading · ${elapsedSec}s`);
        }
      } else if (res.ok) {
        const body = await res.json();
        const loaded = loadedModelLabels(body);
        if (modelMatchesPath(loaded, modelPath)) {
          // READY from llama health - not estimated RPC upload %.
          // Proxied paths may still be shipping a bit; a short settle + smoke
          // catch false "local-only" ready. Byte meters are logging only.
          if (opts?.requireRelayBytes) {
            const { getRelayProgress } = await shardingRelay();
            const prog = getRelayProgress();
            const up = Math.max(0, prog.upBytes - upAtStart);
            const stalledMs = Date.now() - lastUpAt;
            // Brief settle so we don't race the last weight ACK; do not wait
            // for inflated expectedBytes baselines.
            if (up > 0 && stalledMs < 3_000) {
              if (Date.now() - lastStatusLog >= 2000) {
                lastStatusLog = Date.now();
                console.log(
                  `${logTag} llama HTTP ok · settling RPC (${Math.floor(stalledMs / 1000)}s quiet, ↑${mb(up)}MB)` +
                    `${await progressSuffix()}`,
                );
              }
              await Bun.sleep(400);
              continue;
            }
            if (up > 0) {
              console.log(
                `${logTag} llama healthy · RPC ↑${mb(up)}MB (ready from health, not byte gate)`,
              );
            } else if (elapsedSec < 20) {
              // Very early 200 with 0 tunnel bytes can be a false local-only ready.
              if (Date.now() - lastStatusLog >= 2000) {
                lastStatusLog = Date.now();
                console.log(
                  `${logTag} llama HTTP ok · waiting for first RPC bytes…${await progressSuffix()}`,
                );
              }
              await Bun.sleep(500);
              continue;
            } else {
              console.warn(
                `${logTag} llama healthy with 0 metered RPC bytes after ${elapsedSec}s - continuing (DIRECT/unmetered or local)`,
              );
            }
          }
          if (plainStart && opts?.modelLabel) console.log(engineLoadedLine(opts.modelLabel, elapsedSec));
          // /v1/models names the same file under several keys: print each name once.
          statusLine(
            `${logTag} model ready in ${elapsedSec}s · ${[...new Set(loaded)].join(", ")}`,
          );
          setUxStage("engine", "done", `ready · ${elapsedSec}s`);
          try {
            const { markRelayShipComplete } = await shardingRelay();
            markRelayShipComplete();
          } catch {
            // ignore
          }
          // Readiness gate: prove the model can actually infer before READY.
          // Runs on the LAST slot so slot 0's conversation/base KV is safe.
          // Opt out with MANTHAN_SMOKE_TEST=0.
          const smokeOff = /^(0|false|off|no)$/i.test(
            (process.env.MANTHAN_SMOKE_TEST || "").trim(),
          );
          if (smokeOff) {
            statusLine(`${logTag} smoke test skipped (MANTHAN_SMOKE_TEST=0)`);
            return;
          }
          const smokeSlot = smokeSlotId(opts?.effectiveSlots ?? 1);
          let smokePassed = false;
          let lastSmokeErr = "";
          for (let smokeTry = 0; smokeTry < 3 && !smokePassed; smokeTry++) {
            try {
              const smoke = await fetch(`${url}/v1/chat/completions`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  messages: [
                    { role: "user", content: "Reply with exactly: OK" },
                  ],
                  stream: false,
                  max_tokens: 8,
                  temperature: 0,
                  id_slot: smokeSlot,
                  cache_prompt: false,
                }),
              });
              if (!smoke.ok) {
                lastSmokeErr = `HTTP ${smoke.status}`;
                await Bun.sleep(2000);
                continue;
              }
              const body = (await smoke.json()) as {
                choices?: Array<{ message?: { content?: string } }>;
              };
              const text = (body.choices?.[0]?.message?.content || "")
                .trim()
                .toLowerCase();
              const junkLib =
                /matplotlib|numpy|pandas|itertools|pylab|tensorflow|pytest|sklearn|scipy/.test(
                  text,
                );
              const junkRepeat =
                /(\b\w{2,}\b)(?:\s+\1){3,}/.test(text) ||
                /(.)\1{8,}/.test(text);
              // IQuest ngram/RPC failure mode: pure ASCII 0x1c (or other C0) spam.
              const control = [...text].filter(
                (c) => c.charCodeAt(0) < 32 && c !== "\n" && c !== "\t",
              ).length;
              const junkControl = text.length >= 4 && control / text.length > 0.5;
              if (junkLib || junkRepeat || junkControl) {
                throw new Error(
                  `shard smoke test failed - model returned junk ("${text.slice(0, 80)}"). ` +
                    `Weights may have shipped but inference is corrupt (common with same-Mac Metal+RPC, Qwen3/IQuest over RPC, or ngram-mod loops). ` +
                    `Set LLAMA_SPEC=0, run helper on a second machine, or use a single full-model agent.`,
                );
              }
              smokePassed = true;
              statusLine(
                `${logTag} smoke test ok (slot ${smokeSlot}) · "${(body.choices?.[0]?.message?.content || "").trim().slice(0, 40)}"`,
              );
              try {
                const { slotTimeline, classifyKvDrop } = await import(
                  "./slot-timeline"
                );
                slotTimeline.record({
                  ts: Date.now(),
                  slotId: smokeSlot,
                  requestType: "smoke_test",
                  kvReason: classifyKvDrop({
                    cacheBefore: null,
                    cacheAfter: null,
                    smoke: true,
                  }),
                  note: `readiness smoke test on slot ${smokeSlot}`,
                });
              } catch {
                // ignore
              }
            } catch (err) {
              if (
                err instanceof Error &&
                /shard smoke test failed/.test(err.message)
              ) {
                throw err;
              }
              lastSmokeErr = err instanceof Error ? err.message : String(err);
              await Bun.sleep(2000);
            }
          }
          if (!smokePassed) {
            // Never report READY for a model that can't answer a test prompt.
            throw new Error(
              `shard smoke test failed - no valid completion after 3 tries (${lastSmokeErr || "no response"})`,
            );
          }
          return;
        }
        console.warn(
          `  port ${url} is serving different weights:\n    expected file: ${modelPath}\n    serving: ${loaded.join(", ") || "(unknown)"}\n  retrying another port…`,
        );
        throw new Error("model mismatch on port");
      } else if (Date.now() - lastStatusLog >= 2000) {
        lastStatusLog = Date.now();
        plainStart?.update("starting", elapsedSec);
        statusLine(
          `${logTag} waiting for llama… HTTP ${res.status} · ${elapsedSec}s${await progressSuffix()}`,
        );
      }
    } catch (err) {
      if (err instanceof Error && err.message === "model mismatch on port") {
        throw err;
      }
        if (
        err instanceof Error &&
        (/RPC transferred 0 bytes/.test(err.message) ||
          /RPC stalled/.test(err.message) ||
          /RPC relay transferred 0 bytes/.test(err.message) ||
          /loaded local-only/.test(err.message) ||
          /failed to reach RPC peer/.test(err.message) ||
          /shard smoke test failed/.test(err.message))
      ) {
        throw err;
      }
      if (Date.now() - lastStatusLog >= 2000) {
        lastStatusLog = Date.now();
        plainStart?.update("starting", elapsedSec);
        statusLine(
          `${logTag} waiting for llama at ${url}… ${elapsedSec}s${await progressSuffix()}`,
        );
      }
    }
    await Bun.sleep(500);
  }

  throw new Error(
    `llama-server did not become ready with ${modelPath} at ${url}`,
  );
}

function progressBar(pct: number, width = 20): string {
  const filled = Math.round((Math.max(0, Math.min(100, pct)) / 100) * width);
  return `[${"#".repeat(filled)}${".".repeat(width - filled)}]`;
}

/** Interface for the helper's ggml-rpc-server (S-3): loopback unless direct mode names a private peer. */
export async function helperGgmlBindHost(opts: {
  relayOnly: boolean;
  p2p: boolean;
  peerHost: string;
  env?: NodeJS.ProcessEnv;
}): Promise<string> {
  const env = opts.env ?? process.env;
  const { isLoopbackHost, isPrivateRpcIpv4 } = await shardingPolicy();
  const explicit = env.RPC_BIND_HOST?.trim();
  if (explicit && (isLoopbackHost(explicit) || isPrivateRpcIpv4(explicit))) return explicit;
  if (explicit) console.warn(`[rpc] RPC_BIND_HOST=${explicit} is not loopback or a private address; ignoring it`);
  if (opts.relayOnly || opts.p2p || isLocalhostHost(opts.peerHost)) return "127.0.0.1";
  return isPrivateRpcIpv4(opts.peerHost) ? opts.peerHost : "127.0.0.1";
}

/** Helper: expose Metal/CPU via ggml-rpc-server (localhost when API relays). */
export async function ensureHelperRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  const { rpcServer } = await ensureRpcReleaseBinaries();
  const { modelId, modelPath } = await resolveModelPath(modelInput);
  const { rpcMode } = await shardingRelay();
  const mode = rpcMode();
  const relayOnly = mode === "relay";
  const p2p = mode === "p2p";
  const peerHost = relayOnly
    ? "relay"
    : p2p
      ? "p2p"
      : await shardingPeer().resolvePeerHost();
  // Apple Silicon: pin Metal only (MTL0). Defaulting to CPU made ~half the
  // 32B layers run on CPU over RPC → ~1 tok/s. Avoid exposing BLAS+CPU too -
  // a bare rpc-server advertises 0‑MiB BLAS and breaks --tensor-split.
  // Override: RPC_DEVICE=CPU | MTL0 | …
  const rpcDevice =
    process.env.RPC_DEVICE?.trim() ||
    (process.platform === "darwin" ? "MTL0" : "CPU");
  // ggml stays on loopback for P2P/relay. LAN exposure is a Bun shim (below) -
  // macOS often RST/closes HELLO to unsigned ggml-rpc on 0.0.0.0 (exit 134).
  // Direct mode binds the advertised private address only, never 0.0.0.0: ggml-rpc has no
  // authentication (security audit S-3). RPC_BIND_HOST must be loopback or private.
  const bindHost = await helperGgmlBindHost({ relayOnly, p2p, peerHost });

  console.log("starting ggml-rpc-server (helper shard)");
  console.log(`  bin:  ${rpcServer}`);
  console.log(`  model family: ${modelId} (weights loaded by leader)`);
  console.log(`  device: ${rpcDevice}`);
  console.log(`  bind:  ${bindHost}`);
  console.log(
    relayOnly
      ? `  mode:  API RPC relay (localhost only)`
      : p2p
        ? `  mode:  P2P (ggml loopback + LAN shim for leader dial)`
        : isLocalhostHost(peerHost)
          ? `  mode:  same-machine (localhost peer)`
          : `  mode:  multi-machine (advertise ${peerHost})`,
  );

  let lastErr: Error | null = null;
  const skipPorts = new Set<number>();

  for (let attempt = 0; attempt < 8; attempt++) {
    let peerPort: number;
    let child: Subprocess | null = null;
    let keptPid: number | undefined;
    const kept =
      attempt === 0 ? tryAttachHelperGgml({ modelId }) : null;
    if (kept && tcpPortListening(kept.port)) {
      peerPort = kept.port;
      keptPid = kept.pid;
      skipPorts.add(peerPort);
      console.log(
        `  host: ${peerHost}:${peerPort} (advertise) · kept ggml ${bindHost}:${peerPort}`,
      );
    } else {
      try {
        peerPort = await allocateTcpPort(RPC_PORT_BASE, bindHost, skipPorts);
      } catch (err) {
        lastErr = err instanceof Error ? err : new Error(String(err));
        break;
      }
      skipPorts.add(peerPort);
      console.log(`  host: ${peerHost}:${peerPort} (advertise) · listening ${bindHost}:${peerPort}`);

      const rpcLibDir = dylibDirForBin(rpcServer);
      child = Bun.spawn(
        [
          rpcServer,
          "--host",
          bindHost,
          "--port",
          String(peerPort),
          "--device",
          rpcDevice,
        ],
        {
          ...agentChildStdio(),
          cwd: rpcLibDir,
          env: {
            ...process.env,
            DYLD_LIBRARY_PATH: [
              rpcLibDir,
              process.env.DYLD_LIBRARY_PATH || "",
            ]
              .filter(Boolean)
              .join(":"),
          },
        },
      );
    }

    const stop = child
      ? attachLifecycle(child)
      : (opts?: { force?: boolean }) => {
          if (!keptPid) return;
          if (keepLlamaEnabled() && !opts?.force) {
            console.log(
              `[llama] MANTHAN_KEEP_LLAMA=1 - leave ggml pid ${keptPid} running`,
            );
            return;
          }
          killProcessTree(keptPid, "SIGTERM");
          killProcessTree(keptPid, "SIGKILL");
        };
    const childAlive = () =>
      keptPid != null
        ? (() => {
            try {
              process.kill(keptPid, 0);
              return true;
            } catch {
              return false;
            }
          })()
        : child!.exitCode === null;

    // Metal init on cold Macs (esp. low free RAM) often takes 15–60s.
    // Old 10s timeout abandoned a still-starting process and opened the next
    // port → multiple Metal inits fighting, never READY.
    const readyMs = Math.max(
      15_000,
      Number(process.env.HELPER_RPC_READY_MS || 90_000) || 90_000,
    );
    const pollMs = 500;
    const maxPolls = keptPid ? 1 : Math.ceil(readyMs / pollMs);
    let up = false;
    for (let i = 0; i < maxPolls; i++) {
      if (!childAlive()) break;
      // LISTEN check only - tcpReachable Accept+Close wedges ggml's single slot
      // so the LAN shim / leader HELLO hang at 0% forever.
      if (tcpPortListening(peerPort)) {
        up = true;
        break;
      }
      if (i === 0 || i % 4 === 0) {
        console.log(
          `[helper] status: starting RPC on :${peerPort}… ${(
            (i * pollMs) /
            1000
          ).toFixed(1)}s (Metal init can take ~1min)`,
        );
      }
      await Bun.sleep(pollMs);
    }

    if (!childAlive()) {
      stop();
      await Bun.sleep(400);
      lastErr = new Error(
        `ggml-rpc-server exited early on :${peerPort}. Port may be busy - trying next.`,
      );
      console.warn(`  ${lastErr.message}`);
      continue;
    }

    if (!up) {
      stop();
      await Bun.sleep(400);
      lastErr = new Error(
        `rpc port :${peerPort} not accepting after ${(readyMs / 1000).toFixed(0)}s - Metal/backend still starting or stuck (free RAM may be low)`,
      );
      console.warn(`  ${lastErr.message}`);
      continue;
    }

    // ggml is SINGLE-CLIENT: never tcpReachable for readiness (LISTEN only above).
    // Only confirm the process stayed alive briefly after bind.
    await Bun.sleep(500);
    if (!childAlive()) {
      stop();
      await Bun.sleep(400);
      lastErr = new Error(
        `ggml-rpc-server exited on :${peerPort} right after bind. Trying next port…`,
      );
      console.warn(`  ${lastErr.message}`);
      continue;
    }

    // Advertise a host the leader can actually dial - or "relay"/"p2p".
    let advertiseHost = peerHost;
    if (relayOnly || peerHost === "relay") {
      advertiseHost = "relay";
    } else if (p2p || peerHost === "p2p") {
      advertiseHost = "p2p";
    } else if (isLocalhostHost(advertiseHost)) {
      advertiseHost = "127.0.0.1";
    } else if (!(await tcpReachable(advertiseHost, peerPort))) {
      if (shardingPeer().allowLocalPeer() && (await tcpReachable("127.0.0.1", peerPort))) {
        console.warn(
          `  peer ${advertiseHost}:${peerPort} not reachable - advertising 127.0.0.1 (same-Mac POC)`,
        );
        advertiseHost = "127.0.0.1";
      } else {
        stop();
        lastErr = new Error(
          `RPC peer ${advertiseHost}:${peerPort} not reachable and ALLOW_LOCAL_PEER=0`,
        );
        console.warn(`  ${lastErr.message}`);
        continue;
      }
    }

    let p2pCandidates: Array<{ host: string; port: number; kind: string }> =
      [];
    let lanShimStop: (() => void) | undefined;
    let lanShimDrop: (() => void) | undefined;
    let advertisePort = peerPort;

    if (p2p || advertiseHost === "p2p") {
      // LAN shim: leader dials Bun (has Local Network permission) → ggml loopback.
      const { startHelperLanShim, gatherP2PCandidates } = await shardingP2p();
      const shim = await startHelperLanShim({ ggmlPort: peerPort });
      lanShimStop = shim.stop;
      lanShimDrop = shim.dropClients;
      advertisePort = shim.port;
      // Soft-reset must free ggml - drop shim clients holding the slot.
      const { registerHelperLanShimDrop } = await shardingRelay();
      registerHelperLanShimDrop(shim.dropClients);

      const cands = await gatherP2PCandidates(advertisePort, shim.host);
      p2pCandidates = cands.map((c) => ({
        host: c.host,
        port: c.port,
        kind: c.kind,
      }));
      console.log(
        `[p2p] helper candidates: ${
          p2pCandidates.map((c) => `${c.kind}/${c.host}:${c.port}`).join(", ") ||
          "(none)"
        }`,
      );
      const lanHosts = p2pCandidates.filter(
        (c) =>
          c.kind === "host" &&
          (/^10\./.test(c.host) ||
            /^192\.168\./.test(c.host) ||
            /^172\.(1[6-9]|2\d|3[0-1])\./.test(c.host)),
      );
      if (lanHosts.length === 0) {
        console.warn(
          `[p2p] no private LAN host candidates - same-Wi‑Fi DIRECT needs a 192.168/10/172 address`,
        );
      } else {
        console.log(
          `[p2p] LAN DIRECT endpoints: ${lanHosts
            .map((c) => `${c.host}:${c.port}`)
            .join(", ")} (shim → ggml :${peerPort})`,
        );
      }
    }

    console.log(
      advertiseHost === "relay"
        ? `[helper] status: RPC UP · local :${peerPort} (API relay)`
        : advertiseHost === "p2p"
          ? `[helper] status: RPC UP · ggml :${peerPort} · LAN shim :${advertisePort} · ${p2pCandidates.length} candidates`
          : `[helper] status: RPC UP · rpc://${advertiseHost}:${peerPort}`,
    );

    const stopAll = () => {
      try {
        lanShimDrop?.();
      } catch {
        // ignore
      }
      try {
        lanShimStop?.();
      } catch {
        // ignore
      }
      void Promise.resolve(shardingRelay()).then((m) => m.registerHelperLanShimDrop(null));
      stop();
    };

    const ggmlPid = keptPid ?? child?.pid;
    if (ggmlPid) {
      writeHelperState({
        role: "helper",
        pid: ggmlPid,
        ggmlPort: peerPort,
        modelId: shardedModelId(modelId),
        updatedAt: new Date().toISOString(),
      });
    }

    return {
      modelId: shardedModelId(modelId),
      modelFamily: modelId,
      llamaUrl: `rpc://${advertiseHost}:${advertisePort}`,
      modelPath,
      port: peerPort,
      shardRole: "helper",
      parallelSlots: 1,
      p2pCandidates,
      peerHost: advertiseHost,
      peerPort, // local ggml port (dial-out / relay still use 127.0.0.1:peerPort)
      stop: stopAll,
      alive: childAlive,
    };
  }

  throw (
    lastErr ||
    new Error(
      "Failed to start ggml-rpc-server. Stop other helpers: bun run agent:kill",
    )
  );
}

/** Leader: llama-server with --rpc pointing at helper Tailscale address. */
export async function ensureLeaderRuntime(
  modelInput: string,
  rpcPeers: string,
  tensorSplit?: string,
  opts?: {
    requireRelayBytes?: boolean;
    helperIds?: string[];
    shouldAbort?: () => boolean;
  },
): Promise<ManagedRuntime> {
  const { llamaServer } = await ensureRpcReleaseBinaries();
  const { modelId, modelPath } = await resolveModelPath(modelInput);
  // Coding-agent friendly defaults; Admin Context overrides when set.
  const ctx = String(await resolveLlamaSpawnCtx(modelId));
  // Prefer API capacity-based tensorSplit (auto). Optional TENSOR_SPLIT env overrides.
  // Order: leader local device, then each --rpc peer (sorted by helper machine id).
  const envSplit = process.env.TENSOR_SPLIT?.trim();
  const split =
    envSplit ||
    tensorSplit?.trim() ||
    (() => {
      const peerN = rpcPeers.split(",").filter(Boolean).length;
      console.warn(
        "leader: no tensorSplit from API - waiting for capacity-based attach",
      );
      // Last resort until attach provides free-RAM weights (N devices = local + peers).
      return Array(peerN + 1)
        .fill(1)
        .join(",");
    })();
  if (envSplit && tensorSplit?.trim() && envSplit !== tensorSplit.trim()) {
    console.warn(
      `TENSOR_SPLIT override=${envSplit} (API sent ${tensorSplit.trim()})`,
    );
  }

  if (!rpcPeers.trim()) {
    throw new Error(
      "Leader needs RPC peer(s). Wait for API shard_attach or set RPC_PEERS=100.x.x.x:50052",
    );
  }
  const resolvedPeers: string[] = [];
  const { rpcMode } = await shardingRelay();
  const mode = rpcMode();
  // Local 127.0.0.1 proxies used for both API-relay and P2P tunnels.
  const localProxyOk = mode === "relay" || mode === "p2p";
  for (const peer of rpcPeers.split(",")) {
    let host = peer.trim().split(":")[0] || "";
    const port = Number(peer.trim().split(":")[1] || "50052");
    if (!host) {
      throw new Error(`Invalid RPC peer "${peer}"`);
    }
    // Relay/P2P mode: leader dials local TCP proxies (127.0.0.1).
    if (isLocalhostHost(host) && !shardingPeer().allowLocalPeer() && !localProxyOk) {
      throw new Error(
        `RPC peer must be Tailscale (got "${peer}"). Set ALLOW_LOCAL_PEER=1 for same-Mac POC, or RPC_MODE=relay/p2p for API/P2P tunnel.`,
      );
    }
    // Local proxies are started by us - don't probe.
    if (localProxyOk && isLocalhostHost(host)) {
      resolvedPeers.push(`${host}:${port}`);
      continue;
    }
    // P2P DIRECT: ensureLeaderP2POrRelayProxy already dialed this host:port.
    // A second connect+close here races ggml-rpc (single client) and often
    // false-fails with "RPC peer not reachable" right after a good dial.
    if (mode === "p2p" && !isLocalhostHost(host)) {
      resolvedPeers.push(`${host}:${port}`);
      continue;
    }
    // Fail early - llama.cpp may otherwise load fully local and look "ready".
    if (!(await tcpReachable(host, port))) {
      // Same-Mac: helper often advertises a dead Tailscale 100.x while RPC
      // is still listening on localhost.
      if (
        shardingPeer().allowLocalPeer() &&
        !isLocalhostHost(host) &&
        (await tcpReachable("127.0.0.1", port))
      ) {
        console.warn(
          `RPC peer ${host}:${port} unreachable - falling back to 127.0.0.1:${port}`,
        );
        host = "127.0.0.1";
      } else {
        throw new Error(
          `RPC peer not reachable at ${host}:${port}. Is the helper agent running?`,
        );
      }
    }
    resolvedPeers.push(`${host}:${port}`);
  }
  rpcPeers = resolvedPeers.join(",");

  // Estimate helper-bound weight bytes from GGUF size × tensor-split share.
  try {
    const { resetRelayProgress } = await shardingRelay();
    const modelBytes = statSync(modelPath).size;
    const peerN = rpcPeers.split(",").filter(Boolean).length;
    let parts = split
      .split(",")
      .map((x) => Number(x.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);
    // Split must be leader + one weight per RPC peer. Extra parts (stale
    // 3-way after a helper left) inflate the ship estimate badly.
    const need = peerN + 1;
    if (parts.length > need) {
      console.warn(
        `[leader] tensor-split has ${parts.length} parts but ${peerN} helper(s) - trimming to ${need}`,
      );
      parts = parts.slice(0, need);
    } else if (parts.length < need) {
      const fill = parts[parts.length - 1] ?? 1;
      while (parts.length < need) parts.push(fill);
    }
    const totalW = parts.reduce((a, b) => a + b, 0);
    const remoteW = parts.slice(1).reduce((a, b) => a + b, 0);
    // Progress-only estimate (does not change --tensor-split). Layer-weight
    // fractions undercount MoE/RPC bytes (metadata, experts, shim overhead) -
    // North often ships ~1.4–1.6× the naive GGUF×share. Cap so a collapsed
    // leader reading can't claim ~90%+ of the GGUF on the meter.
    let remoteFrac = totalW > 0 && remoteW > 0 ? remoteW / totalW : 0.5;
    if (peerN === 1 && remoteFrac > 0.72) {
      console.warn(
        `[leader] remote share ${(remoteFrac * 100).toFixed(0)}% looks inflated for 1 helper - clamping to 55% for progress`,
      );
      remoteFrac = 0.55;
    } else if (peerN >= 2 && remoteFrac > 0.88) {
      remoteFrac = 0.85;
    }
    // Floor + overhead so the bar doesn't peg at 99% halfway through.
    const progressFrac =
      peerN <= 1
        ? Math.min(0.72, Math.max(remoteFrac, 0.42) * 1.45)
        : Math.min(0.9, Math.max(remoteFrac, 0.35) * 1.35);
    const expected = Math.round(modelBytes * progressFrac);
    resetRelayProgress(expected);
    console.log(
      `[leader] RPC progress baseline ~${(expected / (1024 * 1024)).toFixed(0)}MB ` +
        `(model ${(modelBytes / (1024 * 1024)).toFixed(0)}MB · split ${parts.join(",")} · ` +
        `weight share ${(remoteFrac * 100).toFixed(0)}% · progress frac ${(progressFrac * 100).toFixed(0)}%)`,
    );
  } catch {
    // ignore - progress % just won't show a denominator
  }

  const ctxNum = Number(ctx) || 16384;
  // Leader default is one slot so a chat keeps its KV. LLAMA_PARALLEL raises
  // that request, and the RAM estimate still caps it.
  const slotPlan = resolveLlamaSlotPlan({
    modelPath,
    ctx: ctxNum,
    modelId,
    requested: readRequestedParallel() ?? 1,
    localWeightFraction: localWeightFraction(split),
  });
  const parallelSlots = slotPlan.effective;
  // llama divides -c across --parallel; scale total so each slot keeps LLAMA_CTX.
  const totalCtx = ctxNum * parallelSlots;
  const budgetGb = ((totalmem() * LLAMA_MEM_FRACTION) / (1024 ** 3)).toFixed(1);
  console.log(
    `parallel slots: ${parallelSlots} (safe ${slotPlan.safe}, requested ${slotPlan.requested ?? parallelSlots})` +
      ` · ctx=${ctxNum}/slot (-c ${totalCtx}) · ≤${(LLAMA_MEM_FRACTION * 100).toFixed(0)}% RAM ≈ ${budgetGb}GB`,
  );

  {
    const attached = await tryAttachLeaderRuntime({
      modelPath,
      modelId,
      rpcPeers,
      tensorSplit: split,
      ctx: totalCtx,
      parallelSlots,
      host: LLAMA_HOST,
      port: LLAMA_PORT_BASE,
    });
    if (attached) {
      console.log(
        `leader ready with ${attached.modelId} at ${attached.llamaUrl} (rpc=${rpcPeers}) [kept]`,
      );
      recordAttachedKvTypes(attached.port);
      return attached;
    }
  }

  let lastErr: Error | null = null;

  for (let attempt = 0; attempt < 5; attempt++) {
    const port = await allocatePort(LLAMA_PORT_BASE);
    const llamaUrl = `http://${LLAMA_HOST}:${port}`;

    console.log("starting llama-server (leader shard)");
    console.log(`  bin:   ${llamaServer}`);
    console.log(`  model: ${modelPath}`);
    console.log(`  url:   ${llamaUrl}`);
    console.log(`  rpc:   ${rpcPeers}`);
    console.log(`  split: ${split}`);
    console.log(`  ctx:   ${ctxNum}/slot (-c ${totalCtx})`);
    console.log(`  parallel slots: ${parallelSlots}`);
    console.log(`  ${formatLlamaCppBaseline()}`);
    console.log(`  jinja: ${jinjaEnabledFor(modelPath) ? "on" : "off"}`);
    console.log(`  chat-template: ${chatTemplateLabel(modelPath)}`);
    console.log(`  reasoning: ${reasoningLabel()}`);
    console.log(`  perf:  ${llamaPerfLabel({ rpc: true })}`);
    console.log(`  swa-full: ${llamaSwaArgs(modelId).length ? "on" : "off"}`);
    console.log(`  spec:  ${llamaSpecLabel()}`);
    console.log(`  kv-cache: ${llamaSlotCacheLabel()}`);

    let rpcFailed = false;
    let rpcFailKind: "connect" | "hello" | "version" | null = null;
    const llamaLibDir = dylibDirForBin(llamaServer);
    const child: Subprocess = Bun.spawn(
      [
        llamaServer,
        // --rpc early: device registration / HELLO before other backend flags.
        "--rpc",
        rpcPeers,
        "--tensor-split",
        split,
        "-m",
        modelPath,
        "--host",
        LLAMA_HOST,
        "--port",
        String(port),
        "-c",
        String(totalCtx),
        "-ngl",
        LLAMA_NGL,
        "--parallel",
        String(parallelSlots),
        "--fit",
        "off",
        // Layer split across local + RPC devices (required for sensible shards).
        "-sm",
        "layer",
        ...(() => {
          const kvArgs = llamaPerfExtraArgs({ rpc: true });
          recordSpawnedKvTypes(kvArgs);
          return kvArgs;
        })(),
        ...llamaSwaArgs(modelId),
        ...llamaChatExtraArgs(modelPath),
        ...llamaSlotCacheArgs(),
        ...llamaSpecExtraArgs(process.env, { llamaBin: locateLlamaServer() }),
      ],
      {
        stdout: agentQuietMode() ? "ignore" : "inherit",
        stderr: "pipe",
        cwd: llamaLibDir,
        env: {
          ...process.env,
          DYLD_LIBRARY_PATH: [
            llamaLibDir,
            process.env.DYLD_LIBRARY_PATH || "",
          ]
            .filter(Boolean)
            .join(":"),
        },
      },
    );

    if (child.stderr) {
      const quiet = agentQuietMode();
      const dec = new TextDecoder();
      void (async () => {
        try {
          for await (const chunk of child.stderr as AsyncIterable<Uint8Array>) {
            const s = dec.decode(chunk, { stream: true });
            if (!quiet) process.stderr.write(s);
            if (/RPC server version mismatch/i.test(s)) {
              rpcFailed = true;
              rpcFailKind = "version";
            } else if (/Failed to connect/i.test(s)) {
              rpcFailed = true;
              rpcFailKind = "connect";
            } else if (
              /malformed response/i.test(s) ||
              /Remote RPC server crashed/i.test(s) ||
              /connection reset/i.test(s)
            ) {
              rpcFailed = true;
              rpcFailKind = "hello";
            }
          }
        } catch {
          // ignore
        }
      })();
    }

    const detach = attachLifecycle(child);

    try {
      // Proxied relay/WebRTC must move helper weight bytes. Direct LAN skips the
      // meter (llama owns the TCP) - handshake failure still aborts llama early.
      // 32B helper share over relay can take 15–40+ min; don't abort at 5 min.
      await waitForOurLlama(llamaUrl, modelPath, child, 45 * 60_000, {
        requireRelayBytes: opts?.requireRelayBytes !== false,
        helperIds: opts?.helperIds,
        rpcFailed: () => rpcFailed,
        rpcFailKind: () => rpcFailKind,
        shouldAbort: opts?.shouldAbort,
        effectiveSlots: parallelSlots,
      });
      await clearLlamaKvCache(llamaUrl);
      await assertChatTemplateApplied(llamaUrl, modelPath);
      console.log(
        `leader ready with ${shardedModelId(modelId)} at ${llamaUrl} (rpc=${rpcPeers})`,
      );
      if (child.pid) {
        writeLeaderState({
          role: "leader",
          pid: child.pid,
          port,
          modelPath,
          modelId: shardedModelId(modelId),
          rpcPeers,
          tensorSplit: split,
          ctx: totalCtx,
          parallelSlots,
          updatedAt: new Date().toISOString(),
        });
      }
      return {
        modelId: shardedModelId(modelId),
        modelFamily: modelId,
        llamaUrl,
        modelPath,
        port,
        shardRole: "leader",
        parallelSlots,
        requestedParallelSlots: slotPlan.requested,
        safeParallelSlots: slotPlan.safe,
        runtimeKind: "llamacpp",
        contextN: ctxNum,
        kvBytesPerSlot: kvBytesForModel(modelPath, ctxNum, modelId),
        stop: detach,
        alive: () => child.exitCode === null,
      };
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      console.warn(`  failed on :${port}: ${lastErr.message}`);
      detach();
      // Expand abort / HELLO failures - don't burn port retries.
      if (
        /BIND_ABORT_EXPAND/i.test(lastErr.message) ||
        rpcFailed ||
        /RPC HELLO|malformed response|Remote RPC server crashed/i.test(
          lastErr.message,
        )
      ) {
        throw lastErr;
      }
      await Bun.sleep(200);
    }
  }

  throwLlamaStartupFailure(lastErr || new Error("failed to start leader llama-server"));
}

/**
 * Start an engine executable at a fixed loopback URL through the same spawn and lifecycle as the
 * local engine above (own process group, recorded pid, stopped on every exit path). Only the
 * stand-in engine test seam calls it (run-mode.ts `testEngineBin`), so a test owns a real child
 * engine process without a model.
 */
export async function startOwnedEngineAt(
  bin: string,
  engineUrl: string,
  timeoutMs = 30_000,
): Promise<{ stop: (opts?: { force?: boolean }) => void; alive: () => boolean; pid: number | undefined }> {
  const u = new URL(engineUrl);
  const port = Number(u.port);
  const ownGroup = engineOwnsGroup() && !keepLlamaEnabled();
  const child: Subprocess = Bun.spawn([bin, "--host", u.hostname, "--port", String(port)], {
    stdout: "inherit",
    stderr: "inherit",
    env: { ...process.env },
    ...(ownGroup ? { detached: true } : {}),
  });
  if (ownGroup) trackEngine(child, { group: true, port });
  const detach = attachLifecycle(child, { ownGroup });
  const alive = () => child.exitCode === null && child.signalCode === null;
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline && alive()) {
    try {
      const res = await fetch(`${engineUrl}/health`, { signal: AbortSignal.timeout(1_000) });
      if (res.ok) return { stop: detach, alive, pid: child.pid };
    } catch {
      // not up yet
    }
    await Bun.sleep(100);
  }
  detach({ force: true });
  throw new Error(`the engine at ${engineUrl} did not become ready`);
}

export async function ensureLlamaCppFullRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  console.log("1/3 ensure llama-server binary");
  setUxStage("runtime", "active", "preparing runtime");
  const bin = await ensureLlamaServerBin();
  setUxStage("runtime", "done", "runtime ready");

  console.log(`2/3 ensure model (${modelInput})`);
  setUxStage("weights", "active", "resolving model");
  const { modelId, modelPath } = await resolveModelPath(modelInput);

  let lastErr: Error | null = null;
  const ctxNum = await resolveLlamaSpawnCtx(modelId);
  const explicitCtx = !!(
    process.env.LLAMA_CTX?.trim() ||
    process.env.MANTHAN_CONTEXT_LIMIT?.trim()
  );
  const ramTotalGb = totalmem() / 1024 ** 3;
  const metalPlan =
    process.platform === "darwin"
      ? planMetalMemory({
          modelId,
          ctx: ctxNum,
          ramTotalGb,
          envCacheTypeK: process.env.LLAMA_CACHE_TYPE_K,
          envCacheTypeV: process.env.LLAMA_CACHE_TYPE_V,
          explicitContext: explicitCtx,
        })
      : null;
  // Public build: engine internals only with MANTHAN_DEBUG=1 / MANTHAN_VERBOSE=1.
  const plainEngine = plainEngineWording();
  if (metalPlan) {
    for (const line of metalPlan.logLines) console.log(line);
    if (metalPlan.warning) {
      if (plainEngine) {
        console.warn(engineMemoryWarningLine(ctxNum));
        engineDebug(metalPlan.warning);
      } else {
        console.warn(metalPlan.warning);
      }
    }
  }
  const slotPlan = resolveLlamaSlotPlan({
    modelPath,
    ctx: ctxNum,
    modelId,
  });
  const parallelSlots = slotPlan.effective;
  // llama divides -c across --parallel; scale total so each slot keeps LLAMA_CTX.
  const totalCtx = ctxNum * parallelSlots;
  const budgetGb = ((totalmem() * LLAMA_MEM_FRACTION) / (1024 ** 3)).toFixed(1);
  console.log(
    `parallel slots: ${parallelSlots} (safe ${slotPlan.safe}` +
      `${slotPlan.requested != null ? `, requested ${slotPlan.requested}` : ""}` +
      `, ≤${(LLAMA_MEM_FRACTION * 100).toFixed(0)}% of RAM ≈ ${budgetGb}GB)`,
  );

  {
    const attached = await tryAttachFullRuntime({
      modelPath,
      modelId,
      ctx: totalCtx,
      parallelSlots,
      host: LLAMA_HOST,
      port: LLAMA_PORT_BASE,
    });
    if (attached) {
      const keptLine = `llama-server ready with ${modelId} at ${attached.llamaUrl} - connecting to API [kept]`;
      if (plainEngine) {
        console.log(`[manthan] ${modelId} is already loaded: reusing the running inference engine.`);
        engineDebug(keptLine);
      } else {
        console.log(keptLine);
      }
      recordAttachedKvTypes(attached.port);
      setUxStage("engine", "done", "already running");
      setUxStage("connect", "active", "reaching API");
      return { ...attached, runtimeKind: attached.runtimeKind || "llamacpp" };
    }
  }

  for (let attempt = 0; attempt < 5; attempt++) {
    const port = await allocatePort(LLAMA_PORT_BASE);
    const llamaUrl = `http://${LLAMA_HOST}:${port}`;

    const libDir = dylibDirForBin(bin);
    // Build the exact argv once. Startup "perf:" must read from this array so
    // it cannot drift from what Bun.spawn receives.
    const spawnArgv = [
      bin,
      "-m",
      modelPath,
      "--host",
      LLAMA_HOST,
      "--port",
      String(port),
      "-c",
      String(totalCtx),
      // Apple Silicon: Metal-first plan forces -ngl/--fit off when the
      // selected ctx+KV fits. Otherwise keep default fit (optional LLAMA_NGL).
      ...metalOffloadArgv(metalPlan, process.env.LLAMA_NGL),
      // Sidecar / multi-GPU: pin device (e.g. MTL1) so Laguna can keep MTL0.
      ...(() => {
        const dev =
          process.env.LLAMA_DEVICE?.trim() ||
          process.env.LLAMA_ARG_DEVICE?.trim();
        return dev ? (["--device", dev] as string[]) : [];
      })(),
      "--parallel",
      String(parallelSlots),
      ...(() => {
        const kvArgs = llamaPerfExtraArgs({
          cacheTypeK: metalPlan?.cacheTypeK,
          cacheTypeV: metalPlan?.cacheTypeV,
        });
        recordSpawnedKvTypes(kvArgs);
        return kvArgs;
      })(),
      ...llamaSwaArgs(modelId),
      ...llamaChatExtraArgs(modelPath),
      ...llamaSlotCacheArgs(),
      ...llamaSpecExtraArgs(process.env, { llamaBin: locateLlamaServer() }),
    ];

    console.log("3/3 starting llama-server");
    setUxStage("engine", "active", "starting private inference");
    console.log(`  bin:   ${bin}`);
    console.log(`  model: ${modelPath}`);
    console.log(`  url:   ${llamaUrl}`);
    console.log(`  ctx:   ${ctxNum}/slot (-c ${totalCtx})`);
    console.log(`  parallel slots: ${parallelSlots}`);
    console.log(`  ${llamaCppBaselineLabelForModel()}`);
    console.log(`  jinja: ${jinjaEnabledFor(modelPath) ? "on" : "off"}`);
    console.log(`  chat-template: ${chatTemplateLabel(modelPath)}`);
    console.log(`  reasoning: ${reasoningLabel(spawnArgv)}`);
    console.log(`  perf:  ${llamaPerfLabelFromArgv(spawnArgv)}`);
    console.log(`  launch: ${summarizeLlamaSpawnArgv(spawnArgv)}`);
    console.log(`  swa-full: ${llamaSwaArgs(modelId).length ? "on" : "off"}`);
    console.log(`  spec:  ${llamaSpecLabel()}`);
    console.log(`  kv-cache: ${llamaSlotCacheLabel()}`);

    // Darwin: pipe stdout+stderr from the first byte so load_tensors offload
    // lines are captured (b11146 logs to the default log sink early in load).
    const pipeMetalLog = process.platform === "darwin";
    const quiet = agentQuietMode();
    const offloadScan = pipeMetalLog ? createLlamaOffloadLogScanner() : null;
    // Read-only: remember the Metal budget llama prints at init (Mac fit engine).
    const metalBudgetScan = pipeMetalLog ? createMetalBudgetLogScanner() : null;
    const outputTail = createOutputTail();
    // Local mode: the engine leads its own process group and its pid is recorded, so every exit
    // path stops it without a process listing (engine-process.ts). Connected mode is unchanged.
    const ownGroup = engineOwnsGroup() && !keepLlamaEnabled();
    const child: Subprocess = Bun.spawn(spawnArgv, {
      stdout: pipeMetalLog ? "pipe" : quiet ? "ignore" : "inherit",
      stderr: pipeMetalLog ? "pipe" : quiet ? "ignore" : "inherit",
      cwd: libDir,
      env: {
        ...process.env,
        DYLD_LIBRARY_PATH: [libDir, process.env.DYLD_LIBRARY_PATH || ""]
          .filter(Boolean)
          .join(":"),
      },
      ...(ownGroup ? { detached: true } : {}),
    });
    if (ownGroup) trackEngine(child, { group: true, port });

    if (pipeMetalLog && offloadScan) {
      const attach = (
        stream: AsyncIterable<Uint8Array> | null | undefined,
        tee: NodeJS.WriteStream,
      ) => {
        if (!stream) return;
        const dec = new TextDecoder();
        void (async () => {
          try {
            for await (const chunk of stream) {
              const s = dec.decode(chunk, { stream: true });
              offloadScan.push(s);
              metalBudgetScan?.push(s);
              outputTail.push(s);
              if (!quiet) tee.write(s);
            }
          } catch {
            // process exited
          }
        })();
      };
      // Attach readers immediately after spawn, before awaiting readiness.
      attach(child.stdout as AsyncIterable<Uint8Array> | null, process.stdout);
      attach(child.stderr as AsyncIterable<Uint8Array> | null, process.stderr);
    }

    const detach = attachLifecycle(child, { ownGroup });

    try {
      // Full/local: no RPC tunnel - don't print "RPC 0%" or wait for relay bytes.
      await waitForOurLlama(llamaUrl, modelPath, child, 180_000, {
        requireRelayBytes: false,
        effectiveSlots: parallelSlots,
        outputTail: pipeMetalLog ? outputTail.text : undefined,
        // Local mode: the catalog id the user chose, never an internal preset id.
        modelLabel: engineConsoleLabel(modelId),
      });
      if (offloadScan && metalPlan) {
        const report = await offloadScan.waitForEvidence(3_000);
        let plainOffloadWarned = false;
        for (const line of metalOffloadVerifyLines({
          expectedFull: metalPlan.forceFullOffload,
          report,
        })) {
          if (!/WARNING/i.test(line)) console.log(line);
          else if (!plainEngine) console.warn(line);
          else {
            // Missing log evidence is not a fact about this Mac; a partial offload is.
            if (!plainOffloadWarned && !/could not find/i.test(line)) {
              plainOffloadWarned = true;
              console.warn(engineOffloadWarningLine());
            }
            engineDebug(line);
          }
        }
      }
      await clearLlamaKvCache(llamaUrl);
      await assertChatTemplateApplied(llamaUrl, modelPath);
      const readyLine = `llama-server ready with ${modelId} at ${llamaUrl} - connecting to API`;
      if (plainEngine) engineDebug(readyLine);
      else console.log(readyLine);
      setUxStage("connect", "active", "reaching API");
      if (child.pid) {
        writeLeaderState({
          role: "full",
          pid: child.pid,
          port,
          modelPath,
          modelId,
          ctx: totalCtx,
          parallelSlots,
          updatedAt: new Date().toISOString(),
        });
      }
      return {
        modelId,
        modelFamily: modelId,
        llamaUrl,
        modelPath,
        port,
        shardRole: "full",
        parallelSlots,
        requestedParallelSlots: slotPlan.requested,
        safeParallelSlots: slotPlan.safe,
        runtimeKind: "llamacpp",
        contextN: ctxNum,
        kvBytesPerSlot: kvBytesForModel(
          modelPath,
          ctxNum,
          modelId,
          metalPlan?.cacheTypeK,
          metalPlan?.cacheTypeV,
        ),
        stop: detach,
        alive: () => child.exitCode === null,
      };
    } catch (err) {
      lastErr = err instanceof Error ? err : new Error(String(err));
      if (plainEngine) {
        engineDebug(`failed on :${port}: ${lastErr.message}`);
        if (attempt < 4 && !isRuntimeLibraryMissing(lastErr)) console.warn(engineRetryLine(attempt + 1, 5));
      } else {
        console.warn(`  failed on :${port}: ${lastErr.message}`);
      }
      detach();
      // Another port runs the same binary: a missing library fails the same way.
      if (isRuntimeLibraryMissing(lastErr)) break;
      await Bun.sleep(200);
    }
  }

  throwLlamaStartupFailure(lastErr || new Error("failed to start llama-server"));
}

export async function ensureInferenceRuntime(
  modelInput: string,
): Promise<ManagedRuntime> {
  const { isVideoModel, videoEnabled } = await import(
    "../../../shared/video-generation"
  );
  if (isVideoModel(modelInput)) {
    if (!videoEnabled()) {
      throw new Error("video generation is disabled (set MANTHAN_VIDEO=1)");
    }
    const { ensureVideoWorkerRuntime } = await videoWorker();
    return ensureVideoWorkerRuntime(modelInput);
  }
  const sel = selectInferenceRuntime(modelInput);
  logRuntimeSelection(sel);
  if (sel.kind === "sglang") {
    const { ensureSglangFullRuntime } = await import("./runtimes/sglang");
    return ensureSglangFullRuntime(modelInput);
  }
  if (sel.kind === "vllm-omni") {
    const { ensureVllmOmniFullRuntime } = await import("./runtimes/vllm-omni");
    return ensureVllmOmniFullRuntime(modelInput);
  }
  if (sel.kind === "vllm") {
    const { ensureVllmFullRuntime } = await import("./runtimes/vllm");
    return ensureVllmFullRuntime(modelInput);
  }
  if (sel.kind === "mlx") {
    const { ensureMlxFullRuntime } = await loadMlxRuntime();
    const key = modelInput.toLowerCase().replace(/-sharded$/i, "");
    return ensureMlxFullRuntime(MODEL_PRESETS[key]?.id || key);
  }
  return ensureLlamaCppFullRuntime(modelInput);
}

/** Stable per-host id for an org-bound node (`node-<hostname>`), or null. */
export function stableFleetMachineId(
  env: NodeJS.ProcessEnv = process.env,
  host: string = hostname(),
): string | null {
  if (!(env.MANTHAN_ENTERPRISE_ID?.trim() || env.ENTERPRISE_ID?.trim())) {
    return null;
  }
  const slug = host
    .trim()
    .toLowerCase()
    .replace(/\.local$/, "")
    .replace(/[^a-z0-9-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return slug ? `node-${slug}` : null;
}

/** Unique worker id so multiple agent terminals don't clobber each other. */
export function allocateMachineIdentity(): { id: string; name: string } {
  if (process.env.MACHINE_ID) {
    return {
      id: process.env.MACHINE_ID,
      name: process.env.MACHINE_NAME || process.env.MACHINE_ID,
    };
  }

  // An org-bound node owns one fleet row, keyed by machine id. A fresh random
  // id every boot would leave a dead row on the org's fleet page per restart.
  const stable = stableFleetMachineId();
  if (stable) {
    return { id: stable, name: process.env.MACHINE_NAME || stable };
  }

  const short = crypto.randomUUID().slice(0, 8);
  const id = `worker-${process.pid}-${short}`;
  return {
    id,
    name: process.env.MACHINE_NAME || id,
  };
}
