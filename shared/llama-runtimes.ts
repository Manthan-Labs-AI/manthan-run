/**
 * Every llama.cpp runtime the Manthan Mac binary ships, keyed by runtime id.
 *
 * - `b11146-slotckpt1` is the default. It is the pin in `shared/llama-cpp-baseline.ts`,
 *   built by `scripts/build-llama-slot-ckpt.ts`, and every model without a runtime override
 *   keeps using it (slot cache, grammar pin and argv unchanged).
 * - `llama-latest` is a newer stable upstream release with the Manthan patches that are not
 *   upstream yet. A model opts in through `MacCatalogEntry.llamaRuntime` (shared/mac-catalog.ts)
 *   or a preset-level `llamaRuntime` override. Built by `scripts/build-llama-runtime.ts`.
 *
 * Prism (Bonsai 2) and Poolside (Laguna DFlash) stay special flavors in
 * apps/agent/src/prism-bonsai-runtime.ts; they are not catalog runtimes.
 *
 * The user never sees or picks a runtime. `bun run llama:release` builds and commits each one
 * under apps/agent/llama-runtime/ and the deploy embeds all of them in the arm64 `manthan`.
 */
import { LLAMA_CPP_BASELINE } from "./llama-cpp-baseline";

export const DEFAULT_LLAMA_RUNTIME_ID = LLAMA_CPP_BASELINE.build;
export const LATEST_LLAMA_RUNTIME_ID = "llama-latest";

export type LlamaRuntimeSpec = {
  /** Key used by the catalog / presets / manifest. */
  id: string;
  /** Build tag: ~/.infer-pool/bin/llama-<build>/ and llama-<build>-bin-macos-arm64.tar.gz. */
  build: string;
  /** Upstream ggml-org/llama.cpp release the tree comes from. */
  upstreamTag: string;
  /** Upstream commit of that tag (short sha). */
  commit: string;
  /** Patch ids under patches/llama.cpp/ applied in order. */
  patches: string[];
  /** Manthan patches that this upstream already contains (not applied, kept for the record). */
  upstreamed?: string[];
  /** Repo script that builds this runtime. */
  builder: string;
};

export const LLAMA_RUNTIMES: Record<string, LlamaRuntimeSpec> = {
  [DEFAULT_LLAMA_RUNTIME_ID]: {
    id: DEFAULT_LLAMA_RUNTIME_ID,
    build: LLAMA_CPP_BASELINE.build,
    upstreamTag: LLAMA_CPP_BASELINE.upstreamBuild,
    commit: LLAMA_CPP_BASELINE.commit,
    patches: [LLAMA_CPP_BASELINE.patch, "b11146-required-tool-grammar"],
    builder: "scripts/build-llama-slot-ckpt.ts",
  },
  [LATEST_LLAMA_RUNTIME_ID]: {
    id: LATEST_LLAMA_RUNTIME_ID,
    // Upstream llama.cpp v1.1.0 (b12774), released 2026-11-26: the oldest stable release with
    // the Inkling 2 architectures (inkling2 #32217, inkling2_loop #32694) plus the Inkling
    // tokenizer fix (#32799, ignore_merges) and parser fix (#32833). b12600 (2026-11-20) has
    // both architectures but tokenizes Inkling differently from the reference. No release
    // with the architectures was two weeks old on 2026-12-03, so this pin is an exception to
    // the two-week rule that still needs project sign-off.
    // Only Inkling 2 Mini opts in; every other model stays on the default pin.
    build: "v1.1.0-manthan1",
    upstreamTag: "v1.1.0",
    commit: "1715275",
    patches: ["v1.1.0-required-tool-grammar"],
    // ggml-org/llama.cpp#26004 (slot file context checkpoints) landed before v1.0.0.
    upstreamed: ["b11146-slot-checkpoint-persist"],
    builder: "scripts/build-llama-runtime.ts",
  },
};

export const LLAMA_RUNTIME_IDS: string[] = Object.keys(LLAMA_RUNTIMES);

export function llamaRuntimeSpec(id: string): LlamaRuntimeSpec | null {
  return LLAMA_RUNTIMES[id] ?? null;
}

/** Release tarball name for a runtime (same naming as GitHub llama.cpp releases). */
export function llamaRuntimeAssetName(id: string, arch: "arm64" | "x64" = "arm64"): string {
  const spec = LLAMA_RUNTIMES[id];
  if (!spec) throw new Error(`unknown llama runtime id: ${id}`);
  return `llama-${spec.build}-bin-macos-${arch}.tar.gz`;
}

/**
 * Runtime id for a model. Order: LLAMA_RUNTIME env (escape hatch), preset override,
 * Mac catalog entry, default. Unknown ids fall back to the default with no error, so a
 * catalog typo can never start a model on a runtime that is not bundled.
 */
export function resolveLlamaRuntimeId(opts: {
  presetRuntime?: string | null;
  catalogRuntime?: string | null;
  env?: NodeJS.ProcessEnv;
}): string {
  const env = opts.env ?? process.env;
  for (const cand of [env.LLAMA_RUNTIME, opts.presetRuntime, opts.catalogRuntime]) {
    const id = String(cand || "").trim();
    if (id && LLAMA_RUNTIMES[id]) return id;
  }
  return DEFAULT_LLAMA_RUNTIME_ID;
}
