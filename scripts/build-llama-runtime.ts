#!/usr/bin/env bun
/**
 * Build a non-default Manthan llama.cpp runtime from shared/llama-runtimes.ts.
 *
 *   bun scripts/build-llama-runtime.ts --runtime llama-latest           # build + install
 *   bun scripts/build-llama-runtime.ts --runtime llama-latest --pack    # also write var/manthan-llama/ tarball
 *   bun scripts/build-llama-runtime.ts --runtime llama-latest --dry-run # print the plan only
 *
 * Same cmake flags as the default pin (scripts/build-llama-slot-ckpt.ts, which stays the
 * builder for the default so its committed tarball does not change): Metal on with the shader
 * library embedded, RPC on, OpenSSL off, no tests/examples. Two hardening steps on top:
 *   - LLAMA_USE_PREBUILT_UI=OFF and LLAMA_CONNECT=OFF (NO_FETCH_CMAKE_ARGS): no network fetch of
 *     the web UI or llama-connect (Manthan serves neither); configure and build run with a
 *     refusing proxy (offlineBuildEnv) and the tree is refused if a download was enabled or
 *     happened (assertNoUpstreamFetch), so the build reads only the pinned tree and the patches.
 *   - every Mach-O gets an `@loader_path` rpath and the build-dir rpath is removed, then is
 *     ad-hoc re-signed, so the runtime loads from wherever it is unpacked.
 * The pack refuses a runtime that links anything outside macOS (otool -L).
 *
 * Neutral by construction (scripts/llama-neutral-build.ts): the upstream tree is fetched and
 * compiled under /private/tmp/manthan-llama-build/<runtime id>/src, never in a home directory,
 * with that prefix mapped to `llama.cpp` in the binaries; the tarball is deterministic (sorted,
 * upstream commit time, 0:0 root/wheel, gzip -n) and carries LICENSE, THIRD_PARTY_NOTICES and
 * MANTHAN-PATCHES.txt. MANTHAN_LLAMA_NO_INSTALL=1 builds and packs without touching
 * ~/.infer-pool/bin.
 *
 * Users never run this. `bun run llama:release` runs it when its inputs change.
 */
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { DEFAULT_LLAMA_RUNTIME_ID, llamaRuntimeAssetName, llamaRuntimeSpec, type LlamaRuntimeSpec } from "../shared/llama-runtimes";
import {
  NO_FETCH_CMAKE_ARGS,
  NO_INSTALL_ENV,
  assertNoUpstreamFetch,
  neutralBuildDirs,
  neutralBuildEnv,
  neutralCmakeArgs,
  neutralizeMachOFiles,
  offlineBuildEnv,
  packDeterministic,
  sourceDateEpoch,
  stageRuntimeFiles,
  writeRuntimeNotices,
} from "./llama-neutral-build";
import { checkPinPortable } from "./llama-portable-check";

const ROOT = join(import.meta.dir, "..");
const INFER = join(homedir(), ".infer-pool");
const MARKER = ".manthan-runtime";
/** Oldest macOS the runtime loads on (LC_BUILD_VERSION minos). */
export const MAC_DEPLOYMENT_TARGET = "14.0";

function arg(name: string): string | null {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] || null : null;
}

export type RuntimeBuildPlan = {
  spec: LlamaRuntimeSpec;
  /** Neutral fetch and build directory (outside any home directory). */
  src: string;
  /** Neutral directory holding `llama-<build>/`, the tree that is packed. */
  stage: string;
  /** Developer install target. Not written with MANTHAN_LLAMA_NO_INSTALL=1. */
  binOut: string;
  patches: string[];
  cmakeArgs: string[];
  asset: string;
  packPath: string;
};

/** Pure: everything the build will do, for --dry-run and tests. */
export function runtimeBuildPlan(id: string, root = ROOT, infer = INFER): RuntimeBuildPlan {
  const spec = llamaRuntimeSpec(id);
  if (!spec) throw new Error(`unknown llama runtime id: ${id}`);
  if (id === DEFAULT_LLAMA_RUNTIME_ID) {
    throw new Error(`${id} is built by scripts/build-llama-slot-ckpt.ts`);
  }
  const asset = llamaRuntimeAssetName(id);
  const neutral = neutralBuildDirs(id);
  return {
    spec,
    src: neutral.src,
    stage: neutral.stage,
    binOut: join(infer, "bin", `llama-${spec.build}`),
    patches: spec.patches.map((p) => join(root, "patches", "llama.cpp", `${p}.patch`)),
    cmakeArgs: [
      "-B",
      "build",
      "-DCMAKE_BUILD_TYPE=Release",
      "-DGGML_RPC=ON",
      "-DLLAMA_BUILD_TESTS=OFF",
      "-DLLAMA_BUILD_EXAMPLES=OFF",
      "-DLLAMA_BUILD_SERVER=ON",
      "-DLLAMA_OPENSSL=OFF",
      ...NO_FETCH_CMAKE_ARGS,
      "-DGGML_METAL=ON",
      "-DGGML_METAL_EMBED_LIBRARY=ON",
      `-DCMAKE_OSX_DEPLOYMENT_TARGET=${MAC_DEPLOYMENT_TARGET}`,
      // No build directory in __FILE__ strings.
      ...neutralCmakeArgs(neutral.src),
    ],
    asset,
    packPath: join(root, "var", "manthan-llama", asset),
  };
}

function run(cmd: string[], cwd?: string, allowFail = false, env: Record<string, string> = {}): boolean {
  console.log(`$ ${cmd.join(" ")}`);
  const r = Bun.spawnSync(cmd, {
    cwd,
    stdout: "inherit",
    stderr: "inherit",
    env: { ...process.env, MACOSX_DEPLOYMENT_TARGET: MAC_DEPLOYMENT_TARGET, ...env },
  });
  if (r.exitCode !== 0 && !allowFail) throw new Error(`command failed (${r.exitCode}): ${cmd.join(" ")}`);
  return r.exitCode === 0;
}

function cmakeBin(): string {
  for (const p of [Bun.which("cmake"), join(INFER, "bin", "cmake"), "/opt/homebrew/bin/cmake", "/usr/local/bin/cmake"]) {
    if (p && existsSync(p)) return p;
  }
  throw new Error("cmake not found: run bun run llama:slot-ckpt once (it fetches a portable CMake) or install cmake");
}

function ensureSource(plan: RuntimeBuildPlan): void {
  for (const p of plan.patches) if (!existsSync(p)) throw new Error(`patch missing: ${p}`);
  mkdirSync(dirname(plan.src), { recursive: true });
  if (!existsSync(join(plan.src, ".git"))) {
    run(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/ggml-org/llama.cpp.git", plan.src]);
  }
  run(["git", "fetch", "--depth", "1", "origin", "tag", plan.spec.upstreamTag], plan.src);
  run(["git", "checkout", "-f", "FETCH_HEAD"], plan.src);
  // Also drops the previous build: every build starts from the pinned tree.
  run(["git", "clean", "-fdx"], plan.src);
  run(["git", "checkout", "--", "."], plan.src);
  const head = Bun.spawnSync(["git", "rev-parse", "HEAD"], { cwd: plan.src }).stdout.toString().trim();
  if (!head.startsWith(plan.spec.commit)) {
    throw new Error(`${plan.spec.upstreamTag} is ${head}, registry pins ${plan.spec.commit}`);
  }
  for (const p of plan.patches) run(["git", "apply", "--whitespace=nowarn", p], plan.src);
}

function stageTop(plan: RuntimeBuildPlan): string {
  return join(plan.stage, `llama-${plan.spec.build}`);
}

function build(plan: RuntimeBuildPlan): void {
  const cmake = cmakeBin();
  // No wall-clock time in objects or archives; offline, so a cmake path that still tries to
  // download fails instead.
  const env = { ...neutralBuildEnv(sourceDateEpoch(plan.src)), ...offlineBuildEnv() };
  run([cmake, ...plan.cmakeArgs], plan.src, false, env);
  assertNoUpstreamFetch(join(plan.src, "build"));
  const jobs = String(Math.max(1, Number(process.env.CMAKE_BUILD_PARALLEL_LEVEL) || 4));
  run([cmake, "--build", "build", "--config", "Release", "-j", jobs, "--target", "llama-server", "ggml-rpc-server"], plan.src, false, env);
  assertNoUpstreamFetch(join(plan.src, "build"));

  // Stage a clean tree: binaries and dylibs only. Each Mach-O loads its siblings from wherever
  // the runtime is unpacked (@loader_path is its only rpath) and is ad-hoc signed.
  const top = stageTop(plan);
  stageRuntimeFiles(join(plan.src, "build", "bin"), top);
  neutralizeMachOFiles(top);
  writeFileSync(
    join(top, MARKER),
    [
      `id=${plan.spec.id}`,
      `build=${plan.spec.build}`,
      `upstream=${plan.spec.upstreamTag}`,
      `commit=${plan.spec.commit}`,
      `patches=${plan.spec.patches.join(",")}`,
      `upstreamed=${(plan.spec.upstreamed || []).join(",")}`,
      "",
    ].join("\n"),
  );
  const notices = writeRuntimeNotices(plan.src, top, plan.spec);
  console.log(`[llama-runtime] staged ${plan.spec.id} -> ${top} (notices: LICENSE + ${notices.length} third-party)`);

  if (process.env[NO_INSTALL_ENV] === "1") {
    console.log(`[llama-runtime] ${NO_INSTALL_ENV}=1: not installing into ${plan.binOut}`);
    return;
  }
  rmSync(plan.binOut, { recursive: true, force: true });
  mkdirSync(plan.binOut, { recursive: true });
  for (const f of readdirSync(top)) cpSync(join(top, f), join(plan.binOut, f), { verbatimSymlinks: true });
  console.log(`[llama-runtime] installed ${plan.spec.id} -> ${plan.binOut}`);
}

function pack(plan: RuntimeBuildPlan): void {
  const top = stageTop(plan);
  const problems = checkPinPortable(top);
  if (problems.length) {
    throw new Error(`[llama-runtime] NOT PORTABLE, not packing ${top}:\n  ${problems.join("\n  ")}`);
  }
  mkdirSync(dirname(plan.packPath), { recursive: true });
  // Bytes depend only on the contents: sorted, one mtime, 0:0 root/wheel, gzip -n.
  packDeterministic(plan.stage, `llama-${plan.spec.build}`, plan.packPath, sourceDateEpoch(plan.src));
  const digest = new Bun.CryptoHasher("sha256").update(readFileSync(plan.packPath)).digest("hex");
  writeFileSync(`${plan.packPath}.sha256`, `${digest}\n`);
  console.log(`[llama-runtime] packed ${plan.packPath} sha256=${digest}`);
}

if (import.meta.main) {
  try {
    const id = arg("--runtime");
    if (!id) throw new Error("usage: build-llama-runtime.ts --runtime <id> [--pack] [--dry-run]");
    const plan = runtimeBuildPlan(id);
    if (process.argv.includes("--dry-run")) {
      console.log(JSON.stringify(plan, null, 2));
      process.exit(0);
    }
    if (process.platform !== "darwin" || process.arch !== "arm64") {
      throw new Error("the runtime is Apple Silicon native code: run this on an Apple Silicon Mac");
    }
    ensureSource(plan);
    build(plan);
    if (process.argv.includes("--pack")) pack(plan);
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  }
}
