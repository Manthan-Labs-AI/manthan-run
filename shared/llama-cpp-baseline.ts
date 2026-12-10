/**
 * llama.cpp stable baseline.
 *
 * Upstream v0.5.0 / b11146 is commit 7fe450e.
 * Manthan ships a patched pin (`b11146-slotckpt1`) that persists context
 * checkpoints across `/slots` save/restore so hybrid SWA models (Gemma 4,
 * Qwen3.x hybrid) can reuse restored KV. Stock b11146 restores tokens+KV but
 * leaves checkpoints empty → llama forces full re-prefill (`cache_n=0`).
 *
 * See patches/llama.cpp/b11146-slot-checkpoint-persist.patch and
 * ggml-org/llama.cpp#25913. The same pin also applies
 * patches/llama.cpp/b11146-required-tool-grammar.patch so tool_choice
 * required cannot finish as ordinary prose.
 */
export const LLAMA_CPP_BASELINE = {
  release: "v0.5.0",
  /** Directory + download tag under ~/.infer-pool/bin/llama-<build>/ */
  build: "b11146-slotckpt1",
  /** Upstream commit the patch applies to. */
  commit: "7fe450e",
  /** Upstream GitHub release tag (source of the unpatched tree). */
  upstreamBuild: "b11146",
  /** Patch id under patches/llama.cpp/. */
  patch: "b11146-slot-checkpoint-persist",
} as const;

export type LlamaCppRuntimeMeta = {
  release: string;
  build: string;
  commit: string;
  upstreamBuild?: string;
  patch?: string;
};

/**
 * Identity of the llama.cpp this process downloads / builds.
 * LLAMA_RELEASE overrides the build tag. The semantic release and commit
 * stay attached only when that tag is the pinned baseline.
 */
export function llamaCppRuntimeMeta(
  env: NodeJS.ProcessEnv = process.env,
): LlamaCppRuntimeMeta {
  const build = (env.LLAMA_RELEASE || "").trim() || LLAMA_CPP_BASELINE.build;
  if (build === LLAMA_CPP_BASELINE.build) {
    return {
      release: LLAMA_CPP_BASELINE.release,
      build: LLAMA_CPP_BASELINE.build,
      commit: LLAMA_CPP_BASELINE.commit,
      upstreamBuild: LLAMA_CPP_BASELINE.upstreamBuild,
      patch: LLAMA_CPP_BASELINE.patch,
    };
  }
  // Allow reverting to stock upstream without claiming the Manthan patch.
  if (build === LLAMA_CPP_BASELINE.upstreamBuild) {
    return {
      release: LLAMA_CPP_BASELINE.release,
      build: LLAMA_CPP_BASELINE.upstreamBuild,
      commit: LLAMA_CPP_BASELINE.commit,
    };
  }
  return { release: "", build, commit: "" };
}

export function formatLlamaCppBaseline(
  meta: LlamaCppRuntimeMeta = llamaCppRuntimeMeta(),
): string {
  if (meta.release && meta.commit) {
    const patch =
      meta.patch && meta.build !== meta.upstreamBuild
        ? ` + ${meta.patch}`
        : "";
    return `llama.cpp ${meta.release} commit ${meta.commit} binaries ${meta.build}${patch}`;
  }
  return `llama.cpp binaries ${meta.build}`;
}

/** True when this pin is the Manthan slot-checkpoint patch (not stock GitHub). */
export function isManthanSlotCkptPin(
  meta: LlamaCppRuntimeMeta = llamaCppRuntimeMeta(),
): boolean {
  return (
    meta.build === LLAMA_CPP_BASELINE.build ||
    Boolean(meta.patch && meta.build.includes("slotckpt"))
  );
}
