/**
 * Apple Silicon MLX recipes and the run picker.
 *
 * A Mac model is either a tool-capable MLX pack or an explicit unavailable
 * reason. The supported Mac runtime is llama.cpp; MLX is an experimental path,
 * off by default (see macMlxEnabled). GPU server and phone ids are absent.
 */
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { manthanStateDir } from "./state-dir";

export type MlxPack = {
  hfRepo: string;
  revision: string;
  /** mlx-vlm conversion. mlx-lm load is tried first either way. */
  loader?: "vlm" | "video";
};

export type MlxUnavailable = {
  unavailable: string;
};

export type MlxDecl = MlxPack | MlxUnavailable;

export type MacRuntimeChoice = "mlx" | "llamacpp";

const REV = "main";

function pack(hfRepo: string, loader?: "vlm" | "video"): MlxPack {
  return loader ? { hfRepo, revision: REV, loader } : { hfRepo, revision: REV };
}

function none(unavailable: string): MlxUnavailable {
  return { unavailable };
}

/** Canonical Mac model id -> MLX pack or the reason there is no pack. */
export const MAC_MLX_BY_ID: Record<string, MlxDecl> = {
  "qwen3.5-4b": pack("mlx-community/Qwen3.5-4B-MLX-4bit", "vlm"),
  "qwen3.5-27b": pack("mlx-community/Qwen3.5-27B-4bit"),
  "qwen3.6-27b": pack("mlx-community/Qwen3.6-27B-4bit", "vlm"),
  "qwen3.8-27b": pack("mlx-community/Qwen3.8-27B-4bit", "vlm"),
  "qwen3.6-35b-a3b": pack("mlx-community/Qwen3.6-35B-A3B-4bit"),
  // mlx-community/gemma-4-26b-a4b-it-4bit is a post-training quant of bf16,
  // not Google's QAT weights that the Q4_0 GGUF comes from. Under Claude Code
  // it drops the <|"|> string closer, blanks the thought channel and repeats
  // the last call (Archives 68-76). An MLX conversion of the QAT checkpoint
  // has since been published (research doc section 2, finding 7) but is not
  // wired or tested here; llama.cpp runs the QAT GGUF.
  "gemma-4-26b-a4b": none("No MLX pack of Google's QAT weights is tested yet; use llama.cpp."),
  "devstral-small-2": pack("mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit"),
  "qwen3-coder-30b-a3b": pack("mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit"),
  "deepseek-coder-v2-lite": pack(
    "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit",
  ),
  "glm-4.7-flash": pack("mlx-community/GLM-4.7-Flash-4bit"),
  "qwen3-14b": pack("mlx-community/Qwen3-14B-4bit"),
  "ministral-3-14b": pack("mlx-community/Ministral-3-14B-Instruct-2512-4bit"),
  "qwen1.5b": pack("mlx-community/Qwen2.5-1.5B-Instruct-4bit"),
  "qwen3.5-2b": none("Autocomplete GGUF stays on llama.cpp."),
  "llama3.1-8b": pack("mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
  // Laguna XS MLX packs exist upstream (research doc section 2, finding 7); none is wired or tested here.
  "laguna-xs-2.1": none("No MLX pack for Poolside Laguna is tested yet; use llama.cpp."),
  "nemotron-cascade-2": pack("mlx-community/Nemotron-Cascade-2-30B-A3B-4bit"),
  "bonsai-2": none("Prism ternary MLX pack is not this runtime."),
  "north-mini-code-1.0": none("No confirmed tool-capable MLX pack."),
  "north-mini-code-1.0-iq3": none("IQ3 GGUF has no MLX twin."),
  "qwen3-coder-30b-a3b-iq3": none("IQ3 GGUF has no MLX twin."),
  "glm-4.7-flash-iq3": none("IQ3 GGUF has no MLX twin."),
  "mellum2-12b-thinking": none("No confirmed tool-capable MLX pack."),
  "iquest-coder-v1-14b-thinking": none("No confirmed tool-capable MLX pack."),
  "qwen3.6-35b-a3b-q3": none("Q3 GGUF twin stays on llama.cpp."),
  "qwen3-omni-30b-a3b": none("Omni stays on llama.cpp. No MLX pack for this runtime."),
  "wan2.2-ti2v-5b": pack("Anes1032/Wan2.2-TI2V-5B-mlx-q8", "video"),
};

export function isMlxPack(decl: MlxDecl | undefined): decl is MlxPack {
  return !!decl && "hfRepo" in decl && typeof decl.hfRepo === "string";
}

export function mlxDeclForCanonicalId(modelId: string): MlxDecl | undefined {
  return MAC_MLX_BY_ID[modelId.trim().toLowerCase()];
}

/**
 * The supported Mac runtime is llama.cpp. MLX is experimental and unsupported: it is not
 * listed in help, pickers, `manthan models` or the agent hello. The packs above, the MLX
 * server (apps/agent/mlx) and its tests are kept; this env var turns the path on, and it
 * needs the MLX payload, which release builds do not embed.
 */
export const MAC_MLX_ESCAPE_HATCH_ENV = "MANTHAN_EXPERIMENTAL_MLX";

export const MLX_NOT_AVAILABLE_NOTICE =
  "MLX is not available in this build; using llama.cpp.";

/**
 * Set by `manthan serve --backend mlx` (scripts/manthan-node.ts serveLocalMlx) only after it installed
 * the locked MLX runtime and checked every weight file by sha256; the same name as
 * apps/agent/src/mlx-runtime.ts MLX_LOCKED_RUNTIME_ENV.
 */
export const MLX_LOCKED_RUNTIME_ENV_NAME = "MANTHAN_MLX_LOCKED_RUNTIME";

/**
 * The agent may run MLX for this process: the CLI's checked MLX serve path chose it
 * (MANTHAN_LOCAL_BACKEND=mlx with the locked runtime), or the escape hatch is set. A stray
 * MANTHAN_RUNTIME=mlx alone still runs llama.cpp.
 */
export function agentMlxAllowed(env: NodeJS.ProcessEnv = process.env): boolean {
  if (macMlxEnabled(env)) return true;
  const on = (v: string | undefined) => /^(1|true|yes|on)$/i.test((v || "").trim());
  return (env.MANTHAN_LOCAL_BACKEND || "").trim().toLowerCase() === "mlx" && on(env[MLX_LOCKED_RUNTIME_ENV_NAME]);
}

/** True only when the undocumented MANTHAN_EXPERIMENTAL_MLX=1 escape hatch is set. */
export function macMlxEnabled(env: NodeJS.ProcessEnv = process.env): boolean {
  return /^(1|true|yes|on)$/i.test((env[MAC_MLX_ESCAPE_HATCH_ENV] || "").trim());
}

export function macRuntimeCatalogLine(
  decl: MlxDecl | undefined,
  mlxEnabled: boolean = macMlxEnabled(),
): string | null {
  if (!mlxEnabled || !isMlxPack(decl)) return null;
  return "llama.cpp recommended, MLX alternate";
}

export type MacRuntimeResolution = {
  runtime: MacRuntimeChoice;
  ask: boolean;
  /** One line to print when a requested runtime was replaced by llama.cpp. */
  notice?: string;
};

/**
 * MLX hidden (default build): always llama.cpp, never ask; `--runtime mlx`
 * falls back with MLX_NOT_AVAILABLE_NOTICE.
 * With the escape hatch: Apple Silicon + a pack asks every interactive run,
 * llama.cpp is the default, --runtime and --yes skip the prompt. No pack, or
 * not Apple Silicon: llama.cpp.
 */
export function resolveMacRuntimeChoice(opts: {
  appleSilicon: boolean;
  decl: MlxDecl | undefined;
  flag?: MacRuntimeChoice;
  yes?: boolean;
  remembered?: MacRuntimeChoice;
  mlxEnabled?: boolean;
}): MacRuntimeResolution {
  if (!(opts.mlxEnabled ?? macMlxEnabled())) {
    return opts.flag === "mlx" || opts.remembered === "mlx"
      ? { runtime: "llamacpp", ask: false, notice: MLX_NOT_AVAILABLE_NOTICE }
      : { runtime: "llamacpp", ask: false };
  }
  const pack = isMlxPack(opts.decl);
  if (!opts.appleSilicon || !pack) {
    if (opts.flag === "mlx") {
      throw new Error(
        opts.appleSilicon
          ? "This model has no MLX pack. Use llama.cpp."
          : "MLX is only available on Apple Silicon.",
      );
    }
    return { runtime: "llamacpp", ask: false };
  }
  if (opts.flag) return { runtime: opts.flag, ask: false };
  if (opts.yes) return { runtime: "llamacpp", ask: false };
  return { runtime: "llamacpp", ask: true };
}

export function defaultRuntimeChoicePath(
  env: NodeJS.ProcessEnv = process.env,
): string {
  return join(manthanStateDir(env), "runtime.json");
}

export function readRememberedRuntimes(
  path: string,
  mlxEnabled: boolean = macMlxEnabled(),
): Record<string, MacRuntimeChoice> {
  if (!existsSync(path)) return {};
  try {
    const raw = JSON.parse(readFileSync(path, "utf8")) as Record<string, unknown>;
    const out: Record<string, MacRuntimeChoice> = {};
    for (const [k, v] of Object.entries(raw)) {
      // A saved "mlx" from an older build starts on llama.cpp while MLX is hidden.
      if (v === "mlx") out[k] = mlxEnabled ? "mlx" : "llamacpp";
      else if (v === "llamacpp") out[k] = v;
    }
    return out;
  } catch {
    return {};
  }
}

export function writeRememberedRuntime(
  path: string,
  modelId: string,
  runtime: MacRuntimeChoice,
): void {
  const prev = readRememberedRuntimes(path);
  prev[modelId] = runtime;
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(prev, null, 2)}\n`, { mode: 0o600 });
}

/**
 * MLX launch context. The typed value is the launch size.
 * The RAM fit is only a warning, same as llama.cpp.
 */
export function planMlxContext(opts: {
  ramTotalGb: number;
  weightGb: number;
  requestedCtx: number;
  /**
   * The context was planned and reported by `serve` (local memory plan). It is used exactly: the
   * 8192 floor below would start the server with a context the plan did not budget and the client
   * was not told.
   */
  exact?: boolean;
}): { ctx: number; note: string; promptCacheBytes: number } {
  const ram = Math.max(0, opts.ramTotalGb);
  const weight = Math.max(0, opts.weightGb);
  const room = Math.max(0, ram - weight - 6);
  const kvPer32k = 2;
  const fit = Math.max(8192, Math.floor((room / kvPer32k) * 32768));
  const requested = Math.floor(opts.requestedCtx);
  const ctx = opts.exact && Number.isFinite(requested) && requested > 0 ? requested : Math.max(8192, Number.isFinite(requested) ? requested : fit);
  const over =
    ctx > fit
      ? ` This exceeds the estimated fit of ${fit} and may run out of memory.`
      : "";
  const promptCacheBytes = mlxPromptCacheBudgetBytes(room);
  return {
    ctx,
    promptCacheBytes,
    note:
      `mlx memory: weight ${weight}GB, ram ${ram}GB, ctx ${ctx}, ` +
      `prompt cache ${Math.round(promptCacheBytes / 2 ** 20)} MiB.${over}`,
  };
}

/**
 * In-RAM KV snapshots share unified memory with the weights and the live KV.
 * Half the room after weights and OS headroom goes to snapshots, the other
 * half to the live cache and prefill temporaries. Capped at llama's default
 * `--cache-ram 8192`. On a 24 GB Mac with a 14.4 GB model that is ~1.8 GiB:
 * one 34k-token snapshot, not two plus a copy (Metal "Insufficient Memory").
 */
export function mlxPromptCacheBudgetBytes(roomGb: number): number {
  const half = Math.max(0, roomGb) * 0.5 * 2 ** 30;
  const floor = 256 * 2 ** 20;
  const cap = 8192 * 2 ** 20;
  return Math.floor(Math.min(cap, Math.max(floor, half)));
}

/* ------------------------------------------------------------------ local serve: MLX qualification */

/**
 * MLX status of one model for a local `serve` (open-source Manthan Run). A model not listed is
 * "unavailable". The status moves only on recorded GPU qualification evidence:
 *
 * - qualified: pinned conversion (revision and per-file sha256), memory plan calibrated, and the
 *   chat, streaming, both APIs, prompt cache, cancel and restart checks passed on a Mac.
 * - experimental: pinned and loadable, but not every check passed; `--backend mlx` warns, auto
 *   never picks it.
 * - unavailable: `--backend mlx` refuses; auto never picks it.
 */
export type MlxStatus = "qualified" | "experimental" | "unavailable";

/**
 * One file of a pinned MLX conversion: its path in the repository, size and sha256. `sha256: null`
 * is a small git (non-LFS) file whose sha256 the Hugging Face API does not report: it is pinned by
 * the commit and checked by size until qualification records its sha256. A weight or tokenizer
 * file always has a sha256, and a "qualified" model has one for every file.
 */
export type MlxPinnedFile = { path: string; sizeBytes: number; sha256: string | null };

/** A chat template from another repository at a full commit. Always carries a sha256. */
export type MlxChatTemplatePin = { hfRepo: string; revision: string; path: string; sizeBytes: number; sha256: string };

/**
 * Where a pinned chat template is stored in the model folder. Not `chat_template.jinja`, which is
 * the conversion's own file (pinned in `files`); the server is told to use this one instead.
 */
export const MLX_CHAT_TEMPLATE_FILE = "manthan-chat-template.jinja";

export type MlxQualification = {
  status: MlxStatus;
  /** The conversion repository (Hugging Face), or null when none is chosen yet. */
  hfRepo: string | null;
  /** A full 40-character commit, never a branch name. Null until pinned. */
  revision: string | null;
  /** Every file the engine loads, with its size and sha256. Empty until pinned. */
  files: readonly MlxPinnedFile[];
  /**
   * The chat template to render instead of the conversion's own (the same template llama.cpp
   * renders, so both backends see one prompt). Null keeps the conversion's template.
   * Downloaded with the weights from its own pinned commit, checked by size and sha256, stored as
   * MLX_CHAT_TEMPLATE_FILE in the model folder, and passed to the server as --chat-template-file.
   */
  chatTemplate?: MlxChatTemplatePin | null;
  /**
   * Coding clients (Claude Code, OpenCode) passed on MLX: tool calls, multiple calls, tool
   * results, multi-turn, streaming order and stop reasons through both APIs.
   */
  toolCallQualified: boolean;
  /** The backend `auto` prefers when both pass (reliability and coding first, then speed). */
  preferred: MacRuntimeChoice;
  /**
   * Why the status is what it is: an internal engineering note for code and tests only. It is never
   * printed to users; refusals, warnings and the models table use the plain status text
   * (`mlxStatusNote`, shared/mlx-backend.ts).
   */
  note: string;
};

const MLX_NOT_QUALIFIED: MlxQualification = {
  status: "unavailable",
  hfRepo: null,
  revision: null,
  files: [],
  toolCallQualified: false,
  preferred: "llamacpp",
  note: "MLX has not been qualified for this model.",
};

function unqualified(note: string, pin?: Pick<MlxQualification, "hfRepo" | "revision" | "files" | "chatTemplate">): MlxQualification {
  return { ...MLX_NOT_QUALIFIED, ...(pin ?? {}), note };
}

/**
 * An explicit `--backend mlx` runs it with a warning; `auto` never picks it (auto needs "qualified").
 * Used once the MLX server can parse the model's tool calls and every pinned file carries a sha256,
 * while the Mac qualification (memory calibration, Claude Code, OpenCode) is still open.
 */
function experimental(note: string, pin: Pick<MlxQualification, "hfRepo" | "revision" | "files" | "chatTemplate">): MlxQualification {
  return { ...MLX_NOT_QUALIFIED, ...pin, status: "experimental", note };
}

/** The MLX server parses JSON inside <tool_call> and Gemma calls only (apps/agent/mlx). */
const NO_XML_TOOL_PARSER =
  "The MLX server cannot parse this model's tool calls yet (Qwen XML form), so coding clients would break; llama.cpp runs this model.";

/**
 * The five models of the open-source release. Pins (repository, commit, files, LFS sha256) are from
 * the Hugging Face API, 8 Dec 2026 (research/.../mlx/MLX-WEIGHTS-AND-SUPPORT.md). Every status stays
 * "unavailable" until GPU qualification records a calibrated memory plan and the coding-client
 * checks; nothing here has been loaded on a Mac by Manthan yet.
 */
export const MLX_QUALIFICATION_BY_ID: Readonly<Record<string, MlxQualification>> = {
  "qwen3.5-9b": experimental(
    "Qwen XML tool calls parse on MLX (manthan_mlx_contract.py qwen_xml_message); Mac qualification (memory, Claude Code, OpenCode) is open, so auto keeps llama.cpp.",
    {
    hfRepo: "mlx-community/Qwen3.5-9B-MLX-4bit",
    revision: "938d8919941c6e7efd3c7150eff7fe9d12afa631",
    files: [
      { path: "chat_template.jinja", sizeBytes: 7756, sha256: "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715" },
      { path: "config.json", sizeBytes: 3331, sha256: "a96942cb6a8a1d3f1d17514d81a1925d04362a6a3233b389d13012211baaa9f8" },
      { path: "model-00001-of-00002.safetensors", sizeBytes: 5349771222, sha256: "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd" },
      { path: "model-00002-of-00002.safetensors", sizeBytes: 600449850, sha256: "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d" },
      { path: "model.safetensors.index.json", sizeBytes: 123592, sha256: "dd023913fb87cfdae27fb11dcf695117c925833796ccac3c64117d6652d8ff1e" },
      { path: "preprocessor_config.json", sizeBytes: 390, sha256: "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516" },
      { path: "processor_config.json", sizeBytes: 1300, sha256: "14932921ca485d458a04dafd8069fbb0a4505622a48208d19ed247115801385b" },
      { path: "tokenizer.json", sizeBytes: 19989343, sha256: "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4" },
      { path: "tokenizer_config.json", sizeBytes: 1139, sha256: "e98f1901ac6f0adff67b1d540bfa0c36ac1a0cf59eb72ed78146ef89aafa1182" },
      { path: "video_preprocessor_config.json", sizeBytes: 385, sha256: "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13" },
      { path: "vocab.json", sizeBytes: 6722759, sha256: "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003" },
    ],
  }),
  "gpt-oss-20b": unqualified(
    "Harmony tool calls and reasoning parse on MLX (manthan_mlx_contract.py harmony_message, contract tests). Not run on a Mac: on 32 GB the MLX plan needs about 18.2 GB at 8,192 tokens (9 Dec 2026), so the live checks are open; llama.cpp runs this model.",
    {
      hfRepo: "mlx-community/gpt-oss-20b-mxfp4-bf16",
      revision: "f8c03dc936dbf66db17d3411a177f498fcdd9a87",
      files: [
        { path: "chat_template.jinja", sizeBytes: 16738, sha256: null },
        { path: "config.json", sizeBytes: 2036, sha256: null },
        { path: "generation_config.json", sizeBytes: 177, sha256: null },
        { path: "model-00001-of-00003.safetensors", sizeBytes: 5308681669, sha256: "0cdf187b97f05251d3586c1ef87678aa958151ae1ff6df345076b3bb8ec6246a" },
        { path: "model-00002-of-00003.safetensors", sizeBytes: 5245527003, sha256: "811fe818f404071ab063073f27891bd380f3a3110dea6111b1900c1cba23ed9f" },
        { path: "model-00003-of-00003.safetensors", sizeBytes: 3207117156, sha256: "4e889b7266f1df2d946e56841caabb5d1886c5503d3bc7084a24f2628e691f9e" },
        { path: "model.safetensors.index.json", sizeBytes: 46284, sha256: null },
        { path: "tokenizer.json", sizeBytes: 27868174, sha256: "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3" },
        { path: "tokenizer_config.json", sizeBytes: 351, sha256: null },
      ],
    },
  ),
  // The earlier post-training 4-bit conversion broke Claude Code tool calls (the gemma-4-26b-a4b
  // entry of MAC_MLX_BY_ID above). This conversion keeps Google's QAT grid (the numerics family of
  // the QAT Q4_0 GGUF). Every MLX conversion ships an older chat template: render Google's current
  // one (republished 2026-07-09). KV stays unquantised (MLX KV quantisation crashes on Gemma).
  "gemma-4-26b-a4b": unqualified(
    "Google's chat template is wired (--chat-template-file) with llama-style argument parsing (offline render checked). Not run on a Mac: on 32 GB the MLX plan needs about 21 GB at 8,192 tokens (9 Dec 2026), so the live Claude Code check is open; llama.cpp runs this model.",
    {
      hfRepo: "mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned",
      revision: "745a97a754ed4b7713163c7d0e9c11da41809e0c",
      files: [
        { path: "chat_template.jinja", sizeBytes: 16934, sha256: null },
        { path: "config.json", sizeBytes: 3355, sha256: null },
        { path: "generation_config.json", sizeBytes: 203, sha256: null },
        { path: "model-00001-of-00003.safetensors", sizeBytes: 5246598189, sha256: "31e30b06ceb40a8ca1b278a46c91c4e1b9051c04cc959441acd0b5e2c6c61883" },
        { path: "model-00002-of-00003.safetensors", sizeBytes: 5270046664, sha256: "170e643feedf092d46b24a8931b903ad2a79f594594946a0d1a9f1cc07aac004" },
        { path: "model-00003-of-00003.safetensors", sizeBytes: 5270069839, sha256: "aa9ee08066a28f7432240fd205134f6f910bdb5c1e620e6dee7a9b0195d013b2" },
        { path: "model.safetensors.index.json", sizeBytes: 133185, sha256: null },
        { path: "tokenizer.json", sizeBytes: 32169626, sha256: "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f" },
        { path: "tokenizer_config.json", sizeBytes: 2773, sha256: null },
      ],
      chatTemplate: {
        hfRepo: "google/gemma-4-26B-A4B-it",
        revision: "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        path: "chat_template.jinja",
        sizeBytes: 18_683,
        // Byte-identical to tokenizer.chat_template in the QAT Q4_0 GGUF llama.cpp runs
        // (research/.../mlx/GEMMA-MLX-TEMPLATE-ANALYSIS.md, 8 Dec 2026).
        sha256: "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
      },
    },
  ),
  "inkling-2-mini": unqualified(
    "No viable MLX path: no mlx-lm release supports this architecture, it needs mlx-vlm 0.8 (the pinned runtime has 0.7.6), and the MLX server has no Inkling tool parser; llama.cpp runs this model.",
  ),
  "qwen3.6-35b-a3b": unqualified(NO_XML_TOOL_PARSER, {
    hfRepo: "mlx-community/Qwen3.6-35B-A3B-4bit",
    revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
    files: [
      { path: "chat_template.jinja", sizeBytes: 7764, sha256: null },
      { path: "config.json", sizeBytes: 23591, sha256: null },
      { path: "configuration.json", sizeBytes: 58, sha256: null },
      { path: "generation_config.json", sizeBytes: 202, sha256: null },
      { path: "model-00001-of-00004.safetensors", sizeBytes: 5288196018, sha256: "09f3e6ecb0b7af6e6a38bc8169a134c821b0924c2679b2bb8f4426ad38d032b8" },
      { path: "model-00002-of-00004.safetensors", sizeBytes: 5368472749, sha256: "31dcdb1c49eebdb1505bd14e3cb33f9cf900bd2546b638f2464694ae763a033f" },
      { path: "model-00003-of-00004.safetensors", sizeBytes: 5368324139, sha256: "3e66de06a1f03dade16a612a368cfce4a4c9caa4efd7d28185454384082cec03" },
      { path: "model-00004-of-00004.safetensors", sizeBytes: 4377211365, sha256: "a5d0cf03519c26f8b506df6b0ba60526e5c08c8cea22d0c21ce92950e58a5422" },
      { path: "model.safetensors.index.json", sizeBytes: 215755, sha256: null },
      { path: "preprocessor_config.json", sizeBytes: 390, sha256: null },
      { path: "processor_config.json", sizeBytes: 1312, sha256: null },
      { path: "tokenizer.json", sizeBytes: 19989343, sha256: "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4" },
      { path: "tokenizer_config.json", sizeBytes: 1139, sha256: null },
      { path: "video_preprocessor_config.json", sizeBytes: 385, sha256: null },
      { path: "vocab.json", sizeBytes: 6722759, sha256: null },
    ],
  }),
};

export function mlxQualificationFor(modelId: string): MlxQualification {
  return MLX_QUALIFICATION_BY_ID[modelId.trim().toLowerCase()] ?? MLX_NOT_QUALIFIED;
}

const SHA256_HEX = /^[0-9a-f]{64}$/;
const COMMIT_HEX = /^[0-9a-f]{40}$/;

/** A file that must carry a sha256 even before qualification (weights and the tokenizer). */
function mustHaveSha256(path: string): boolean {
  return path.endsWith(".safetensors") || path === "tokenizer.json";
}

/**
 * Why a qualification cannot be served (null when it can): it must name its repository, a full
 * commit and at least one weight file and config.json, each with a size; weights and tokenizer.json
 * with a sha256, and every file with one once the model is "qualified".
 */
export function mlxPinProblem(q: MlxQualification): string | null {
  if (!q.hfRepo) return "no MLX conversion is chosen";
  if (!q.revision || !COMMIT_HEX.test(q.revision)) return "the MLX conversion is not pinned to a full commit";
  if (q.files.length === 0) return "the MLX conversion lists no files";
  if (!q.files.some((f) => f.path.endsWith(".safetensors"))) return "the MLX conversion lists no weight file";
  if (!q.files.some((f) => f.path === "config.json")) return "the MLX conversion does not list config.json";
  const t = q.chatTemplate;
  if (t) {
    if (!t.hfRepo) return "the chat template names no repository";
    if (!COMMIT_HEX.test(t.revision)) return "the chat template is not pinned to a full commit";
    if (!t.path || t.path.startsWith("/") || t.path.split("/").includes("..")) return `unsafe chat template path ${t.path}`;
    if (!(t.sizeBytes > 0)) return "the chat template has no size";
    if (!SHA256_HEX.test(t.sha256)) return "the chat template has no sha256";
  }
  for (const f of q.files) {
    if (!f.path || f.path.startsWith("/") || f.path.split("/").includes("..")) return `unsafe file path ${f.path}`;
    if (!(f.sizeBytes > 0)) return `${f.path} has no size`;
    if (f.sha256 == null) {
      if (mustHaveSha256(f.path) || q.status === "qualified") return `${f.path} has no sha256`;
    } else if (!SHA256_HEX.test(f.sha256)) return `${f.path} has no sha256`;
  }
  return null;
}

/** Bytes of the weight files (safetensors) of a pinned conversion. */
export function mlxWeightsBytes(q: MlxQualification): number {
  return q.files.filter((f) => f.path.endsWith(".safetensors")).reduce((n, f) => n + f.sizeBytes, 0);
}
