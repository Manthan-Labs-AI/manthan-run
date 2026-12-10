#!/usr/bin/env bun
/**
 * Build Manthan's patched llama.cpp pin (slot checkpoint persistence).
 *
 * Upstream b11146 / 7fe450e + patches/llama.cpp/b11146-slot-checkpoint-persist.patch
 * and patches/llama.cpp/b11146-required-tool-grammar.patch
 * -> ~/.infer-pool/bin/llama-b11146-slotckpt1/{llama-server,ggml-rpc-server,...}
 *
 *   bun run llama:slot-ckpt
 *   bun run llama:slot-ckpt -- --pack   # also write var/manthan-llama/ tarball
 *   MANTHAN_LLAMA_NO_INSTALL=1 bun run llama:slot-ckpt -- --pack   # tarball only, ~/.infer-pool/bin untouched
 *
 * Restart the agent after install so it picks up the new pin.
 *
 * Neutral by construction (scripts/llama-neutral-build.ts): the upstream tree is fetched and
 * compiled under /private/tmp/manthan-llama-build/b11146-slotckpt1/src, never in a home
 * directory, with that prefix mapped to `llama.cpp` in the binaries; every Mach-O keeps only an
 * `@loader_path` rpath; the tarball is deterministic (sorted, upstream commit time, 0:0
 * root/wheel, gzip -n) and carries LICENSE, THIRD_PARTY_NOTICES and MANTHAN-PATCHES.txt.
 *
 * Users do not run this. The pre-commit hook runs it through `bun run llama:release`
 * when this file, the pin or a patch changes, and commits apps/agent/llama-runtime/;
 * the deploy embeds that tarball in the Apple Silicon `manthan` binary.
 */
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import {
  LLAMA_CPP_BASELINE,
  formatLlamaCppBaseline,
} from "../shared/llama-cpp-baseline";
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
/** Fetch, build and stage outside any home directory, the same path on every build Mac. */
const NEUTRAL = neutralBuildDirs(LLAMA_CPP_BASELINE.build);
const SRC = NEUTRAL.src;
const STAGE_TOP = join(NEUTRAL.stage, `llama-${LLAMA_CPP_BASELINE.build}`);
const BIN_OUT = join(INFER, "bin", `llama-${LLAMA_CPP_BASELINE.build}`);
const BIN_DIR = join(INFER, "bin");
const TOOLS = join(INFER, "tools");
const PATCHES = [
  join(ROOT, "patches", "llama.cpp", `${LLAMA_CPP_BASELINE.patch}.patch`),
  join(ROOT, "patches", "llama.cpp", "b11146-required-tool-grammar.patch"),
];
const MARKER = ".manthan-slot-ckpt";
const CMAKE_VERSION = "3.31.6";
/**
 * sha256 of https://github.com/Kitware/CMake/releases/download/v3.31.6/cmake-3.31.6-macos-universal.tar.gz,
 * as listed in Kitware's cmake-3.31.6-SHA-256.txt for that release and checked against the
 * downloaded file on 2026-12-06. The portable CMake is refused unless it matches.
 */
const CMAKE_MACOS_UNIVERSAL_SHA256 = "330b9514f5112e5ed4fb08b8b05803b776fd9b539a6ae12927d14dcc0ee2ba8d";
/** Oldest macOS the runtime loads on (LC_BUILD_VERSION minos). */
const MAC_DEPLOYMENT_TARGET = "14.0";
if (process.platform === "darwin") process.env.MACOSX_DEPLOYMENT_TARGET = MAC_DEPLOYMENT_TARGET;

const wantPack = process.argv.includes("--pack");

async function run(
  cmd: string[],
  opts: { cwd?: string; env?: Record<string, string> } = {},
): Promise<void> {
  console.log(`$ ${cmd.join(" ")}`);
  const proc = Bun.spawn(cmd, {
    cwd: opts.cwd,
    env: { ...process.env, ...opts.env },
    stdout: "inherit",
    stderr: "inherit",
  });
  const code = await proc.exited;
  if (code !== 0) {
    throw new Error(`command failed (${code}): ${cmd.join(" ")}`);
  }
}

function need(bin: string): string {
  const p = Bun.which(bin);
  if (!p) throw new Error(`required binary not found: ${bin}`);
  return p;
}

function prependPath(dir: string): void {
  const cur = process.env.PATH || "";
  if (!cur.split(":").includes(dir)) {
    process.env.PATH = `${dir}:${cur}`;
  }
}

function findCmake(): string | null {
  const which = Bun.which("cmake");
  if (which) return which;
  for (const p of [
    join(BIN_DIR, "cmake"),
    join(TOOLS, "cmake", "CMake.app", "Contents", "bin", "cmake"),
    "/opt/homebrew/bin/cmake",
    "/usr/local/bin/cmake",
  ]) {
    if (existsSync(p)) return p;
  }
  return null;
}

async function ensureCmake(): Promise<string> {
  const existing = findCmake();
  if (existing) {
    prependPath(dirname(existing));
    return existing;
  }
  if (process.platform !== "darwin") {
    throw new Error("cmake not found - install cmake and re-run");
  }
  console.log(
    `[cmake] not on PATH - downloading portable CMake ${CMAKE_VERSION}...`,
  );
  mkdirSync(TOOLS, { recursive: true });
  mkdirSync(BIN_DIR, { recursive: true });
  const name = `cmake-${CMAKE_VERSION}-macos-universal`;
  const tgz = `${name}.tar.gz`;
  const url = `https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/${tgz}`;
  const tmpTgz = join(TOOLS, tgz);
  await run(["curl", "-fsSL", "-o", tmpTgz, url]);
  const gotSha = new Bun.CryptoHasher("sha256").update(readFileSync(tmpTgz)).digest("hex");
  if (gotSha !== CMAKE_MACOS_UNIVERSAL_SHA256) {
    rmSync(tmpTgz, { force: true });
    throw new Error(`[cmake] ${tgz} sha256 ${gotSha} does not match the pinned ${CMAKE_MACOS_UNIVERSAL_SHA256}`);
  }
  await run(["tar", "-xzf", tmpTgz, "-C", TOOLS]);
  const cmakeBin = join(
    TOOLS,
    "cmake",
    "CMake.app",
    "Contents",
    "bin",
    "cmake",
  );
  // Kitware layout uses cmake-<ver>-macos-universal/
  const alt = join(
    TOOLS,
    name,
    "CMake.app",
    "Contents",
    "bin",
    "cmake",
  );
  const resolved = existsSync(cmakeBin)
    ? cmakeBin
    : existsSync(alt)
      ? alt
      : null;
  if (!resolved) throw new Error("cmake extract failed");
  try {
    writeFileSync(join(BIN_DIR, "cmake"), "");
    rmSync(join(BIN_DIR, "cmake"));
  } catch {
    // ignore
  }
  // Symlink for next runs
  try {
    Bun.spawnSync(["ln", "-sfn", resolved, join(BIN_DIR, "cmake")]);
  } catch {
    // ignore
  }
  prependPath(dirname(resolved));
  return resolved;
}

async function ensureSource(): Promise<void> {
  need("git");
  for (const patch of PATCHES) {
    if (!existsSync(patch)) {
      throw new Error(`patch missing: ${patch}`);
    }
  }
  mkdirSync(dirname(SRC), { recursive: true });
  if (!existsSync(join(SRC, ".git"))) {
    console.log(
      `[llama] cloning ggml-org/llama.cpp @ ${LLAMA_CPP_BASELINE.upstreamBuild}...`,
    );
    await run([
      "git",
      "clone",
      "--filter=blob:none",
      "https://github.com/ggml-org/llama.cpp.git",
      SRC,
    ]);
  }
  await run(
    ["git", "fetch", "--depth", "1", "origin", "tag", LLAMA_CPP_BASELINE.upstreamBuild],
    { cwd: SRC },
  );
  await run(["git", "checkout", "-f", "FETCH_HEAD"], { cwd: SRC });
  // Clean prior patch attempts and the previous build: every build starts from the pinned tree.
  await run(["git", "clean", "-fdx"], { cwd: SRC });
  await run(["git", "checkout", "--", "."], { cwd: SRC });

  // A tag can move upstream: the fetched tree must be the pinned commit.
  const head = Bun.spawnSync(["git", "rev-parse", "HEAD"], { cwd: SRC });
  const full = head.stdout.toString().trim();
  if (!full.startsWith(LLAMA_CPP_BASELINE.commit)) {
    throw new Error(
      `[llama] ${LLAMA_CPP_BASELINE.upstreamBuild} is ${full}, baseline pins ${LLAMA_CPP_BASELINE.commit}`,
    );
  }

  for (const patch of PATCHES) {
    console.log(`[llama] applying ${patch}...`);
    const apply = Bun.spawn(
      ["git", "apply", "--whitespace=nowarn", patch],
      { cwd: SRC, stdout: "inherit", stderr: "inherit" },
    );
    if ((await apply.exited) !== 0) {
      throw new Error(`git apply failed for ${patch}`);
    }
  }
}

async function buildAndInstall(): Promise<void> {
  const cmake = await ensureCmake();
  const jobs = String(
    Math.max(1, Number(process.env.CMAKE_BUILD_PARALLEL_LEVEL) || 4),
  );
  const cmakeArgs = [
    cmake,
    "-B",
    "build",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DGGML_RPC=ON",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
    "-DLLAMA_BUILD_SERVER=ON",
    // llama.cpp turns OpenSSL on by default and links whatever the build Mac has
    // (Homebrew openssl@3). A customer Mac without it aborts in dyld. llama-server
    // only listens on 127.0.0.1 and Manthan downloads models itself: no HTTPS needed.
    "-DLLAMA_OPENSSL=OFF",
    // By default the build downloads llama's browser UI from a Hugging Face bucket at whatever
    // version is "latest" that day and embeds it in llama-server: not pinned, not reproducible,
    // and a clean b11146 build now fails on it. Manthan never serves llama's UI (same flags as
    // scripts/build-llama-runtime.ts), so the build reads only the pinned tree and the patches.
    ...NO_FETCH_CMAKE_ARGS,
  ];
  if (process.platform === "darwin") {
    cmakeArgs.push("-DGGML_METAL=ON");
    // Run on every supported Mac, not only the build Mac's macOS (minos was 26.0).
    cmakeArgs.push(`-DCMAKE_OSX_DEPLOYMENT_TARGET=${MAC_DEPLOYMENT_TARGET}`);
  }
  // No build directory in __FILE__ strings, no wall-clock time in objects or archives.
  cmakeArgs.push(...neutralCmakeArgs(SRC));
  // Offline from here on: a cmake path that still tries to download fails instead.
  const env = { ...neutralBuildEnv(sourceDateEpoch(SRC)), ...offlineBuildEnv() };
  await run(cmakeArgs, { cwd: SRC, env });
  assertNoUpstreamFetch(join(SRC, "build"));

  for (const rpcTarget of ["ggml-rpc-server", "rpc-server"]) {
    try {
      await run(
        [
          "cmake",
          "--build",
          "build",
          "--config",
          "Release",
          "-j",
          jobs,
          "--target",
          "llama-server",
          rpcTarget,
        ],
        { cwd: SRC, env },
      );
      break;
    } catch {
      if (rpcTarget === "rpc-server") throw new Error("cmake build failed");
    }
  }

  assertNoUpstreamFetch(join(SRC, "build"));
  // Stage a clean tree: binaries and dylibs only, @loader_path rpaths, marker and notices.
  stageRuntimeFiles(join(SRC, "build", "bin"), STAGE_TOP);
  neutralizeMachOFiles(STAGE_TOP);
  writeFileSync(
    join(STAGE_TOP, MARKER),
    [
      `build=${LLAMA_CPP_BASELINE.build}`,
      `upstream=${LLAMA_CPP_BASELINE.upstreamBuild}`,
      `commit=${LLAMA_CPP_BASELINE.commit}`,
      `patch=${LLAMA_CPP_BASELINE.patch},b11146-required-tool-grammar`,
      "",
    ].join("\n"),
  );
  const notices = writeRuntimeNotices(SRC, STAGE_TOP, {
    build: LLAMA_CPP_BASELINE.build,
    upstreamTag: LLAMA_CPP_BASELINE.upstreamBuild,
    patches: PATCHES.map((p) => basename(p, ".patch")),
  });
  console.log(`[llama] staged ${STAGE_TOP} (notices: LICENSE + ${notices.length} third-party)`);
  console.log(`[llama] ${formatLlamaCppBaseline()}`);

  if (process.env[NO_INSTALL_ENV] === "1") {
    console.log(`[llama] ${NO_INSTALL_ENV}=1: not installing into ${BIN_OUT}`);
    return;
  }
  mkdirSync(BIN_OUT, { recursive: true });
  // Clear stale dylibs from prior builds
  for (const f of readdirSync(BIN_OUT)) {
    if (f.endsWith(".dylib") || f.endsWith(".so") || f.startsWith("llama-") || f.startsWith("ggml-") || f === "rpc-server") {
      try {
        rmSync(join(BIN_OUT, f));
      } catch {
        // ignore
      }
    }
  }
  for (const f of readdirSync(STAGE_TOP)) {
    cpSync(join(STAGE_TOP, f), join(BIN_OUT, f), { verbatimSymlinks: true });
  }
  console.log(`[llama] installed -> ${BIN_OUT}`);
}

async function packReleaseTarball(): Promise<void> {
  const problems = checkPinPortable(STAGE_TOP);
  if (problems.length) {
    throw new Error(
      `[llama] NOT PORTABLE, not packing. ${STAGE_TOP} links libraries a customer Mac may not have:\n  ${problems.join("\n  ")}`,
    );
  }
  const arch = process.arch === "x64" ? "x64" : "arm64";
  const plat =
    process.platform === "darwin"
      ? "macos"
      : process.platform === "linux"
        ? "ubuntu"
        : process.platform;
  const asset = `llama-${LLAMA_CPP_BASELINE.build}-bin-${plat}-${arch}.tar.gz`;
  const outDir = join(ROOT, "var", "manthan-llama");
  mkdirSync(outDir, { recursive: true });
  const outPath = join(outDir, asset);
  // Top-level folder matching the GitHub extract layout; bytes depend only on the contents.
  packDeterministic(NEUTRAL.stage, `llama-${LLAMA_CPP_BASELINE.build}`, outPath, sourceDateEpoch(SRC));
  const digest = new Bun.CryptoHasher("sha256")
    .update(readFileSync(outPath))
    .digest("hex");
  writeFileSync(`${outPath}.sha256`, `${digest}\n`);
  console.log(`[llama] packed ${outPath}`);
  console.log(`[llama] sha256 ${digest}`);
}

async function main(): Promise<void> {
  console.log(`[llama] building ${formatLlamaCppBaseline()}`);
  await ensureSource();
  await buildAndInstall();
  if (wantPack) await packReleaseTarball();
  if (process.env[NO_INSTALL_ENV] === "1") return;
  console.log(
    "[llama] next: restart agent / `manthan run` so LLAMA_RELEASE pin loads this tree",
  );
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
