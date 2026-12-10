/**
 * Neutral, reproducible packaging for the Manthan llama.cpp runtimes.
 *
 * Both builders (scripts/build-llama-slot-ckpt.ts, scripts/build-llama-runtime.ts) use this so a
 * runtime tarball never depends on who built it or where:
 *
 *   - the upstream tree is fetched and compiled under NEUTRAL_BUILD_ROOT/<runtime id>/src, a fixed
 *     directory outside any home directory, and the compiler maps that prefix to `llama.cpp`
 *     (`-ffile-prefix-map`), so `__FILE__` strings read `llama.cpp/src/...`;
 *   - every Mach-O keeps exactly one rpath, `@loader_path`, has its local symbols stripped and
 *     is ad-hoc signed;
 *   - the tarball is written in sorted order with one fixed mtime (the upstream commit time, or
 *     SOURCE_DATE_EPOCH), owner 0:0 root/wheel, no extended attributes, and `gzip -n`;
 *   - LICENSE, THIRD_PARTY_NOTICES and MANTHAN-PATCHES.txt are generated from the fetched tree;
 *   - the finished tarball is read back and refused when it is not neutral.
 *
 * scripts/llama-runtime-neutral.test.ts runs the same read-back on every committed tarball.
 */
import { chmodSync, cpSync, existsSync, lstatSync, lutimesSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";

/** Fixed build root. Never under a home directory; the same on every build Mac. */
export const NEUTRAL_BUILD_ROOT = process.platform === "darwin" ? "/private/tmp/manthan-llama-build" : "/tmp/manthan-llama-build";
/** What the compiler writes in place of the source directory. */
export const NEUTRAL_SOURCE_NAME = "llama.cpp";
/** Set to 1 to build and pack only: nothing under ~/.infer-pool/bin is written. */
export const NO_INSTALL_ENV = "MANTHAN_LLAMA_NO_INSTALL";

export const NOTICE_FILES = ["LICENSE", "THIRD_PARTY_NOTICES", "MANTHAN-PATCHES.txt"] as const;
/** Tar owner names a runtime tarball may carry (numeric-only headers have empty names). */
export const NEUTRAL_OWNER_NAMES = ["root", "wheel", ""];
/** A path inside somebody's home directory, on macOS or Linux. */
export const HOME_PATH_RE = /\/(?:Users|home)\/[A-Za-z0-9._-]+\//g;

export type NeutralBuildDirs = { base: string; src: string; stage: string };

export function neutralBuildDirs(runtimeId: string, root = NEUTRAL_BUILD_ROOT): NeutralBuildDirs {
  const base = join(root, runtimeId);
  return { base, src: join(base, "src"), stage: join(base, "stage") };
}

/**
 * Compiler flags that keep the build directory out of the binaries. They change no generated
 * code: only the spelling of file names in `__FILE__`, asserts and (if ever enabled) debug info.
 */
export function neutralCmakeArgs(src: string): string[] {
  // On macOS /tmp is a link to /private/tmp and cmake hands the compiler the short spelling.
  const spellings = src.startsWith("/private/") ? [src, src.slice("/private".length)] : [src];
  const map = spellings.map((p) => `-ffile-prefix-map=${p}=${NEUTRAL_SOURCE_NAME}`).join(" ");
  return ["C", "CXX", "OBJC", "OBJCXX"].map((lang) => `-DCMAKE_${lang}_FLAGS=${map}`);
}

/**
 * cmake options that switch off every llama.cpp download a Mac build could otherwise make:
 * the browser UI from a Hugging Face bucket (resolved to "latest" on a shallow clone) and the
 * prebuilt llama-connect binary (release "latest"). Both builders pass these for every runtime.
 */
export const NO_FETCH_CMAKE_ARGS = ["-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_CONNECT=OFF"] as const;

/** Proxy that refuses every connection (discard port on loopback, nothing listens there). */
export const OFFLINE_PROXY = "http://127.0.0.1:9";

/**
 * Environment for cmake configure and build after the pinned tree is fetched: every proxy
 * variable libcurl (cmake `file(DOWNLOAD)`) and git (FetchContent / ExternalProject) honour
 * points at a refusing loopback proxy, so any download a cmake path still attempts fails.
 */
export function offlineBuildEnv(): Record<string, string> {
  const env: Record<string, string> = { no_proxy: "", NO_PROXY: "" };
  for (const k of ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"]) env[k] = OFFLINE_PROXY;
  return env;
}

/**
 * Refuse a configured or built tree in which an upstream download was enabled or happened.
 * `buildDir` is the cmake binary directory. Returns the problems; empty means clean.
 */
export function upstreamFetchProblems(buildDir: string): string[] {
  const problems: string[] = [];
  const cache = join(buildDir, "CMakeCache.txt");
  if (!existsSync(cache)) return [`${cache} missing: configure did not run`];
  const text = readFileSync(cache, "utf8");
  if (!/^LLAMA_USE_PREBUILT_UI:BOOL=OFF$/m.test(text)) problems.push("LLAMA_USE_PREBUILT_UI is not OFF in CMakeCache.txt");
  if (/^LLAMA_CONNECT:BOOL=ON$/m.test(text)) problems.push("LLAMA_CONNECT is ON in CMakeCache.txt");
  // Files the UI and llama-connect download scripts leave behind when they ran.
  const fetched = /^(?:dist\.tar\.gz(?:\.sha256)?|llama-connect(?:\.url)?|llama-connect-.*\.(?:tar\.gz|zip))$/;
  const walk = (dir: string): void => {
    for (const e of readdirSync(dir, { withFileTypes: true })) {
      const p = join(dir, e.name);
      if (e.isDirectory()) walk(p);
      else if (fetched.test(e.name)) problems.push(`downloaded upstream artifact in the build tree: ${p}`);
    }
  };
  walk(buildDir);
  return problems;
}

/** Throws when `upstreamFetchProblems` finds anything. */
export function assertNoUpstreamFetch(buildDir: string): void {
  const problems = upstreamFetchProblems(buildDir);
  if (problems.length) throw new Error(`[llama] the build fetched or enabled an unpinned download:\n  ${problems.join("\n  ")}`);
}

/** Environment for cmake and the compiler: no wall-clock time in archives or objects. */
export function neutralBuildEnv(epoch: number): Record<string, string> {
  return { SOURCE_DATE_EPOCH: String(epoch), ZERO_AR_DATE: "1", TZ: "UTC", LC_ALL: "C" };
}

/** Fixed timestamp of a build: SOURCE_DATE_EPOCH when set, else the upstream commit time. */
export function sourceDateEpoch(src: string, env: NodeJS.ProcessEnv = process.env): number {
  const fromEnv = Number(env.SOURCE_DATE_EPOCH);
  if (Number.isInteger(fromEnv) && fromEnv > 0) return fromEnv;
  const out = Bun.spawnSync(["git", "log", "-1", "--format=%ct", "HEAD"], { cwd: src }).stdout.toString().trim();
  const t = Number(out);
  if (!Number.isInteger(t) || t <= 0) throw new Error(`cannot read the upstream commit time in ${src}`);
  return t;
}

export function fullCommit(src: string): string {
  return Bun.spawnSync(["git", "rev-parse", "HEAD"], { cwd: src }).stdout.toString().trim();
}

function must(cmd: string[], what: string): string {
  const r = Bun.spawnSync(cmd, { stdout: "pipe", stderr: "pipe" });
  if (r.exitCode !== 0) throw new Error(`${what} failed (${r.exitCode}): ${cmd.join(" ")}\n${r.stderr.toString().trim()}`);
  return r.stdout.toString();
}

function isMachO(path: string): boolean {
  const res = Bun.spawnSync(["file", "-b", path]);
  return res.exitCode === 0 && /Mach-O/.test(res.stdout.toString());
}

/** LC_RPATH entries of a Mach-O file. */
export function machoRpaths(path: string): string[] {
  const out = Bun.spawnSync(["otool", "-l", path]).stdout.toString();
  const rpaths: string[] = [];
  const lines = out.split("\n");
  for (let i = 0; i < lines.length; i++) {
    if (!/cmd LC_RPATH/.test(lines[i]!)) continue;
    const m = /^\s*path (.+) \(offset \d+\)$/.exec(lines[i + 2] || "");
    if (m) rpaths.push(m[1]!);
  }
  return rpaths;
}

/**
 * Copy the runtime's loadable files out of the cmake output directory into a clean stage
 * directory. Only binaries and dylibs are taken, so nothing else from a build or an installed
 * tree can end up in the tarball.
 */
export function stageRuntimeFiles(buildBinDir: string, top: string): void {
  rmSync(top, { recursive: true, force: true });
  mkdirSync(top, { recursive: true });
  const server = join(buildBinDir, "llama-server");
  if (!existsSync(server)) throw new Error("build finished but llama-server missing under build/bin");
  cpSync(server, join(top, "llama-server"));
  const rpc = ["ggml-rpc-server", "rpc-server"].map((n) => join(buildBinDir, n)).find((p) => existsSync(p));
  // RPC is optional for a single-node Mac, but the pin locator requires the file.
  cpSync(rpc ?? server, join(top, "ggml-rpc-server"));
  for (const f of readdirSync(buildBinDir).sort()) {
    if (f.endsWith(".dylib") || f.endsWith(".so")) cpSync(join(buildBinDir, f), join(top, f), { verbatimSymlinks: true });
  }
  chmodSync(join(top, "llama-server"), 0o755);
  chmodSync(join(top, "ggml-rpc-server"), 0o755);
}

/**
 * macOS: leave `@loader_path` as the only rpath of every Mach-O in `dir` (the runtime loads its
 * siblings from wherever it is unpacked, with no DYLD_LIBRARY_PATH), strip local symbols and
 * ad-hoc sign. No build or install directory stays in a load command.
 */
export function neutralizeMachOFiles(dir: string): void {
  if (process.platform !== "darwin") return;
  for (const f of readdirSync(dir).sort()) {
    const p = join(dir, f);
    if (lstatSync(p).isSymbolicLink() || !lstatSync(p).isFile() || !isMachO(p)) continue;
    must(["strip", "-x", p], `strip ${f}`);
    for (const rp of machoRpaths(p)) {
      if (rp !== "@loader_path") must(["install_name_tool", "-delete_rpath", rp, p], `delete rpath of ${f}`);
    }
    if (!machoRpaths(p).includes("@loader_path")) must(["install_name_tool", "-add_rpath", "@loader_path", p], `add rpath to ${f}`);
    must(["codesign", "--force", "-s", "-", p], `codesign ${f}`);
    const left = machoRpaths(p);
    if (left.length !== 1 || left[0] !== "@loader_path") throw new Error(`${f}: rpaths are ${JSON.stringify(left)}, want only @loader_path`);
  }
}

// ---------------------------------------------------------------------------------------------
// License notices
// ---------------------------------------------------------------------------------------------

type NoticeSource =
  | { name: string; kind: "file"; path: string }
  /** The comment block(s) at the top of a source file, up to the first code line. */
  | { name: string; kind: "head"; path: string }
  /** From the comment that holds `marker` to the end of the file. */
  | { name: string; kind: "tail"; path: string; marker: string }
  /** Every line matching `match`, with the comment line before it. */
  | { name: string; kind: "lines"; path: string; match: RegExp };

/**
 * Third-party code that upstream llama.cpp vendors and that is compiled into llama-server,
 * ggml-rpc-server or their dylibs with Manthan's cmake options (server on, Metal and RPC on,
 * OpenSSL off, no web UI, no tests or examples). A source missing at the pinned commit is
 * skipped; a source that is present but has no notice where expected fails the build.
 */
const NOTICE_SOURCES: NoticeSource[] = [
  { name: "cpp-httplib", kind: "file", path: "vendor/cpp-httplib/LICENSE" },
  { name: "nlohmann/json (JSON for Modern C++)", kind: "file", path: "licenses/LICENSE-jsonhpp" },
  { name: "stb_image", kind: "tail", path: "vendor/stb/stb_image.h", marker: "This software is available under 2 licenses" },
  { name: "miniaudio", kind: "tail", path: "vendor/miniaudio/miniaudio.h", marker: "This software is available as a choice of the following licenses" },
  { name: "subprocess.h (sheredom)", kind: "head", path: "vendor/sheredom/subprocess.h" },
  { name: "base64.hpp", kind: "head", path: "common/base64.hpp" },
  { name: "SHA-1 in C (Steve Reid)", kind: "head", path: "vendor/hash/sha1/sha1.c" },
  { name: "sha256", kind: "file", path: "vendor/hash/sha256/LICENSE" },
  { name: "rotate-bits", kind: "file", path: "vendor/hash/rotate-bits/LICENSE.md" },
  { name: "xxHash", kind: "file", path: "vendor/hash/xxhash/LICENSE" },
  { name: "llamafile sgemm", kind: "head", path: "ggml/src/ggml-cpu/llamafile/sgemm.cpp" },
  { name: "YaRN rotary embedding", kind: "lines", path: "ggml/src/ggml-cpu/ops.cpp", match: /MIT licensed\. Copyright/ },
];

function headComment(text: string): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let inBlock = false;
  for (const line of lines) {
    const t = line.trim();
    if (inBlock) {
      out.push(line);
      if (t.includes("*/")) inBlock = false;
      continue;
    }
    if (t.startsWith("/*")) {
      out.push(line);
      inBlock = !t.includes("*/");
      continue;
    }
    if (t.startsWith("//") || t === "") {
      out.push(line);
      continue;
    }
    break;
  }
  return out.join("\n").trim();
}

function tailFromMarker(text: string, marker: string): string {
  const at = text.lastIndexOf(marker);
  if (at < 0) return "";
  const open = text.lastIndexOf("/*", at);
  return text.slice(open >= 0 ? open : at).trim();
}

function matchingLines(text: string, match: RegExp): string {
  const lines = text.split("\n");
  const out: string[] = [];
  lines.forEach((line, i) => {
    if (!match.test(line)) return;
    const prev = (lines[i - 1] || "").trim();
    if (prev.startsWith("//")) out.push(prev);
    out.push(line.trim());
  });
  return out.join("\n").trim();
}

/** Pure given a source tree: the notices text and the names it covers. */
export function thirdPartyNotices(src: string): { text: string; names: string[] } {
  const parts: string[] = [
    "Third-party notices",
    "===================",
    "",
    "This llama.cpp runtime is built from https://github.com/ggml-org/llama.cpp (MIT, see LICENSE).",
    "It includes the third-party code below, which llama.cpp vendors. Each notice is copied from",
    "the llama.cpp source tree at the commit named in MANTHAN-PATCHES.txt.",
    "",
  ];
  const names: string[] = [];
  for (const s of NOTICE_SOURCES) {
    const path = join(src, s.path);
    if (!existsSync(path)) continue;
    const raw = readFileSync(path, "utf8").replace(/\r\n/g, "\n");
    const body =
      s.kind === "file" ? raw.trim() : s.kind === "head" ? headComment(raw) : s.kind === "tail" ? tailFromMarker(raw, s.marker) : matchingLines(raw, s.match);
    if (!body) throw new Error(`third-party notice for ${s.name} not found in ${s.path}: update NOTICE_SOURCES in scripts/llama-neutral-build.ts`);
    const title = `${s.name} (${s.path})`;
    parts.push(title, "-".repeat(title.length), "", body, "", "");
    names.push(s.name);
  }
  if (names.length < 3) throw new Error(`only ${names.length} third-party notices found in ${src}: the upstream layout changed`);
  return { text: `${parts.join("\n").trimEnd()}\n`, names };
}

export type NoticeSpec = { build: string; upstreamTag: string; patches: string[]; upstreamed?: string[] };

/** Write LICENSE, THIRD_PARTY_NOTICES and MANTHAN-PATCHES.txt into the staged runtime. */
export function writeRuntimeNotices(src: string, top: string, spec: NoticeSpec): string[] {
  const license = join(src, "LICENSE");
  if (!existsSync(license)) throw new Error(`upstream LICENSE missing in ${src}`);
  const licenseText = readFileSync(license, "utf8");
  if (!/MIT License/.test(licenseText)) throw new Error("upstream LICENSE is no longer MIT: review before shipping");
  writeFileSync(join(top, "LICENSE"), licenseText);
  const notices = thirdPartyNotices(src);
  writeFileSync(join(top, "THIRD_PARTY_NOTICES"), notices.text);
  writeFileSync(
    join(top, "MANTHAN-PATCHES.txt"),
    [
      `Manthan llama.cpp runtime ${spec.build}`,
      "",
      "Upstream: https://github.com/ggml-org/llama.cpp",
      `Upstream tag: ${spec.upstreamTag}`,
      `Upstream commit: ${fullCommit(src)}`,
      "",
      "Patches applied on top of the upstream commit, in order:",
      ...(spec.patches.length ? spec.patches.map((p) => `  ${p}.patch`) : ["  (none)"]),
      ...(spec.upstreamed?.length
        ? ["", "Manthan patches this upstream already contains (not applied):", ...spec.upstreamed.map((p) => `  ${p}.patch`)]
        : []),
      "",
      "The patch files are in patches/llama.cpp/ of the Manthan source tree.",
      "",
    ].join("\n"),
  );
  return notices.names;
}

// ---------------------------------------------------------------------------------------------
// Deterministic tarball
// ---------------------------------------------------------------------------------------------

function listTree(stage: string, rel: string): string[] {
  const out = [rel];
  if (lstatSync(join(stage, rel)).isDirectory()) {
    for (const name of readdirSync(join(stage, rel))) out.push(...listTree(stage, join(rel, name)));
  }
  return out;
}

/**
 * Write `<stage>/<topName>` as a .tar.gz whose bytes depend only on the file contents:
 * byte-sorted member order, one mtime, owner 0:0 root/wheel, modes 0755/0644, no extended
 * attributes or AppleDouble members, gzip without name or time. Then read it back and refuse
 * anything that is not neutral.
 */
export function packDeterministic(stage: string, topName: string, outPath: string, epoch: number): void {
  const members = listTree(stage, topName).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const rel of members) {
    const p = join(stage, rel);
    const st = lstatSync(p);
    if (!st.isSymbolicLink()) chmodSync(p, st.isDirectory() || (st.mode & 0o111) !== 0 ? 0o755 : 0o644);
  }
  // Directories last: writing into one would move its mtime again.
  for (const rel of [...members].reverse()) lutimesSync(join(stage, rel), epoch, epoch);
  const list = join(stage, `.${topName}.members`);
  writeFileSync(list, `${members.join("\n")}\n`);
  const tarArgs =
    process.platform === "darwin"
      ? ["--no-mac-metadata", "--no-xattrs", "--no-acls", "--no-fflags", "--uid", "0", "--gid", "0", "--uname", "root", "--gname", "wheel", "--format", "ustar", "-n"]
      : ["--owner=root:0", "--group=wheel:0", "--format=ustar", "--no-recursion"];
  const env = { ...process.env, COPYFILE_DISABLE: "1", LC_ALL: "C", TZ: "UTC" };
  const tar = Bun.spawnSync(["tar", ...tarArgs, "-cf", "-", "-C", stage, "-T", list], { env, stdout: "pipe", stderr: "pipe" });
  rmSync(list, { force: true });
  if (tar.exitCode !== 0) throw new Error(`tar failed (${tar.exitCode}): ${tar.stderr.toString().trim()}`);
  const gz = Bun.spawnSync(["gzip", "-n", "-9", "-c"], { stdin: tar.stdout, env, stdout: "pipe", stderr: "pipe" });
  if (gz.exitCode !== 0) throw new Error(`gzip failed (${gz.exitCode}): ${gz.stderr.toString().trim()}`);
  writeFileSync(outPath, gz.stdout);
  const problems = runtimeTarballProblems(outPath);
  if (problems.length) {
    rmSync(outPath, { force: true });
    throw new Error(`[llama] NOT NEUTRAL, not packing:\n  ${problems.slice(0, 20).join("\n  ")}`);
  }
}

// ---------------------------------------------------------------------------------------------
// Reading a tarball back
// ---------------------------------------------------------------------------------------------

export type TarEntry = {
  name: string;
  type: string;
  mode: number;
  uid: number;
  gid: number;
  uname: string;
  gname: string;
  mtime: number;
  linkname: string;
  data: Uint8Array;
};

function field(block: Uint8Array, at: number, len: number): string {
  let end = at;
  while (end < at + len && block[end] !== 0) end++;
  return Buffer.from(block.subarray(at, end)).toString("latin1");
}

function octal(block: Uint8Array, at: number, len: number): number {
  const s = field(block, at, len).trim();
  return s ? parseInt(s, 8) : 0;
}

/** Every header in a .tar.gz, read in memory (pax and GNU extension records included). */
export function readTarGz(path: string): TarEntry[] {
  const buf = new Uint8Array(gunzipSync(readFileSync(path)));
  const entries: TarEntry[] = [];
  let off = 0;
  while (off + 512 <= buf.length) {
    const h = buf.subarray(off, off + 512);
    if (h.every((b) => b === 0)) break;
    const size = octal(h, 124, 12);
    const prefix = field(h, 345, 155);
    const name = field(h, 0, 100);
    entries.push({
      name: prefix ? `${prefix}/${name}` : name,
      type: String.fromCharCode(h[156] || 0x30),
      mode: octal(h, 100, 8),
      uid: octal(h, 108, 8),
      gid: octal(h, 116, 8),
      uname: field(h, 265, 32),
      gname: field(h, 297, 32),
      mtime: octal(h, 136, 12),
      linkname: field(h, 157, 100),
      data: buf.subarray(off + 512, off + 512 + size),
    });
    off += 512 + Math.ceil(size / 512) * 512;
  }
  return entries;
}

export type TarballInspection = {
  members: number;
  /** Home-directory path matches in member contents, names and link targets. */
  homePathHits: number;
  /** Members whose uid/gid is not 0 or whose owner names are not neutral. */
  ownerViolations: number;
  /** Distinct mtimes across members (1 for a deterministic pack). */
  distinctMtimes: number;
  /** Extended headers and AppleDouble members. */
  metadataMembers: number;
  missingNotices: string[];
  sorted: boolean;
};

export function inspectRuntimeTarball(path: string): TarballInspection {
  const entries = readTarGz(path);
  let homePathHits = 0;
  let ownerViolations = 0;
  let metadataMembers = 0;
  const mtimes = new Set<number>();
  const base = (n: string) => n.replace(/\/$/, "").split("/").pop() || "";
  for (const e of entries) {
    const text = `${e.name}\n${e.linkname}\n${Buffer.from(e.data).toString("latin1")}`;
    homePathHits += text.match(HOME_PATH_RE)?.length ?? 0;
    if (e.uid !== 0 || e.gid !== 0 || !NEUTRAL_OWNER_NAMES.includes(e.uname) || !NEUTRAL_OWNER_NAMES.includes(e.gname)) ownerViolations++;
    if (!["0", "5", "2"].includes(e.type) || base(e.name).startsWith("._")) metadataMembers++;
    mtimes.add(e.mtime);
  }
  const names = entries.map((e) => e.name.replace(/\/$/, ""));
  const missingNotices = NOTICE_FILES.filter((n) => !entries.some((e) => e.type === "0" && base(e.name) === n && e.name.split("/").length === 2 && e.data.length > 0));
  const sorted = names.every((n, i) => i === 0 || names[i - 1]! < n);
  return { members: entries.length, homePathHits, ownerViolations, distinctMtimes: mtimes.size, metadataMembers, missingNotices, sorted };
}

/** Why a tarball must not ship. Empty when neutral. Counts only: never echoes a matched path. */
export function runtimeTarballProblems(path: string): string[] {
  const i = inspectRuntimeTarball(path);
  const problems: string[] = [];
  if (i.homePathHits) problems.push(`${i.homePathHits} home-directory path(s) in member contents`);
  if (i.ownerViolations) problems.push(`${i.ownerViolations} member(s) not owned by 0:0 root/wheel`);
  if (i.metadataMembers) problems.push(`${i.metadataMembers} extended-attribute or AppleDouble member(s)`);
  if (i.distinctMtimes !== 1) problems.push(`${i.distinctMtimes} distinct mtimes, want 1`);
  if (!i.sorted) problems.push("members are not in sorted order");
  if (i.missingNotices.length) problems.push(`missing notice file(s): ${i.missingNotices.join(", ")}`);
  return problems;
}

// ---------------------------------------------------------------------------------------------
// CLI (used by scripts/pack-llama-slot-ckpt.sh)
// ---------------------------------------------------------------------------------------------

/** Files of an installed runtime that belong in a tarball. Agent state (`.manthan-pin-sha`) does not. */
function isRuntimeFile(name: string): boolean {
  return (
    name === "llama-server" ||
    name === "ggml-rpc-server" ||
    name.endsWith(".dylib") ||
    name.endsWith(".so") ||
    name === ".manthan-slot-ckpt" ||
    name === ".manthan-runtime" ||
    (NOTICE_FILES as readonly string[]).includes(name)
  );
}

/** Pack an already built runtime tree (one made by a builder) the same deterministic way. */
export function packBuiltTree(dir: string, runtimeId: string, topName: string, outPath: string): void {
  const dirs = neutralBuildDirs(runtimeId);
  const stage = join(dirs.base, "repack");
  const top = join(stage, topName);
  rmSync(stage, { recursive: true, force: true });
  mkdirSync(top, { recursive: true });
  for (const f of readdirSync(dir).sort()) {
    if (isRuntimeFile(f)) cpSync(join(dir, f), join(top, f), { verbatimSymlinks: true });
  }
  try {
    packDeterministic(stage, topName, outPath, sourceDateEpoch(dirs.src));
  } finally {
    rmSync(stage, { recursive: true, force: true });
  }
}

if (import.meta.main) {
  const [cmd, ...rest] = process.argv.slice(2);
  try {
    if (cmd === "pack" && rest.length === 4) {
      packBuiltTree(rest[0]!, rest[1]!, rest[2]!, rest[3]!);
      console.log(`[llama] packed ${rest[3]}`);
    } else if (cmd === "check" && rest.length === 1) {
      const problems = runtimeTarballProblems(rest[0]!);
      if (problems.length) {
        console.error(`[llama] NOT NEUTRAL: ${rest[0]}`);
        for (const p of problems) console.error(`  ${p}`);
        process.exit(1);
      }
      console.log(`[llama] neutral: ${rest[0]} ${JSON.stringify(inspectRuntimeTarball(rest[0]!))}`);
    } else {
      console.error("usage: bun scripts/llama-neutral-build.ts pack <built dir> <runtime id> <top name> <out.tar.gz>\n       bun scripts/llama-neutral-build.ts check <tarball>");
      process.exit(2);
    }
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    console.error("[llama] rebuild with bun run llama:release (or bun run llama:slot-ckpt -- --pack). Not packing.");
    process.exit(1);
  }
}
