# Relinking the release binary with a modified JavaScriptCore or TinyCC

> Note: for legal review. This page is engineering documentation prepared on 2026-12-07, not legal
> advice. Every step is marked VERIFIED (run, with the result) or UNVERIFIED (with the reason).
> Measurements: macOS 26.0, Apple M1 Pro, Bun 1.3.14.

## How the binary is made

- `bun build --compile` writes a copy of a Bun runtime executable with the application bundle
  added to it. In Bun 1.3.14 (`src/standalone_graph/StandaloneModuleGraph.zig`, `toExecutable`)
  the runtime is, in order: a path given with `--compile-executable-path`; for the host target,
  the running Bun itself; otherwise a Bun build downloaded from the npm registry.
- `--compile-executable-path=<path>` ("Path to a Bun executable to use for cross-compilation
  instead of downloading", `src/cli/Arguments.zig` at the tag) exists from Bun 1.3.6 and requires
  `--compile`. VERIFIED: present in `bun build --help` of 1.3.14 and 1.3.13, and used below.
- Bun offers no dynamic linking of JavaScriptCore or TinyCC in a compiled binary. Relinking means:
  build a Bun runtime with the modified library, then run the compile step of this repository
  again with that runtime as the base. The second step takes seconds and is what this page and
  `scripts/relink-public-binary.ts` automate.

## Step 1: get a Bun runtime

### 1a. An official Bun release (VERIFIED)

```sh
curl -fLO https://github.com/oven-sh/bun/releases/download/bun-v1.3.14/bun-darwin-aarch64.zip
curl -fLO https://github.com/oven-sh/bun/releases/download/bun-v1.3.14/SHASUMS256.txt.asc
curl -fsSL https://keys.openpgp.org/vks/v1/by-fingerprint/F3DCC08A8572C0749B3E18888EAB4D40A7B22B59 | gpg --import
gpg --verify SHASUMS256.txt.asc                    # Good signature from "Robobun <robobun@oven.sh>"
gpg --decrypt SHASUMS256.txt.asc 2>/dev/null | grep bun-darwin-aarch64.zip
shasum -a 256 bun-darwin-aarch64.zip               # must equal the line above
unzip bun-darwin-aarch64.zip                       # runtime: bun-darwin-aarch64/bun
```

Results on 2026-12-07: zip sha256 `d8b96221828ad6f97ac7ac0ab7e95872341af763001e8803e8267652c2652620`,
signature good (key fingerprint also hard-coded in Bun's `packages/bun-release/scripts/upload-assets.ts`
at the tag), `bun` sha256 `e0c90ec15d33363e6b70713d56bc3b2c7585c17f40a0fe0f8fd9305901d4e233`,
`--revision` `1.3.14+0d9b296af`. GitHub has no build attestation for the zip (API 404). For
1.3.13 (`bun-v1.3.13`): zip `5467e3f65dba526b9fea98f0cce04efafc0c63e169733ec27b876a3ad32da190`
(signature good), `bun` `fc0b4cae13a911098f0c61d13b7d9fd6b640bdb9f6b6a0b78bdb9d778c12bc3f`,
`--revision` `1.3.13+bf2e2cecf`.

### 1b. Bun 1.3.14 built from source with your modified library (VERIFIED for TinyCC, 2026-12-09)

VERIFIED on 2026-12-09 (macOS 26.0, Apple M1 Pro): Bun was built from the source archive of the
exact commit (`bun-0d9b296a...tar.gz`, see CORRESPONDING-SOURCE.md) with one TinyCC message changed,
and this application was rebuilt on it with step 2. Tools: LLVM/clang 21.1.8, CMake 3.31.6, Ninja
1.13.2, a Rust stable toolchain (for lol-html), Bun 1.3.14 as the bundler. Two settings were needed
because the tree came from the archive, not a git checkout: `GIT_SHA=0d9b296af33f2b851fcbf4df3e9ec89751734ba4`
(Bun's build reads the revision from git otherwise, and two version macros stay undefined), and the
change to `vendor/tinycc/tccgen.c` after the build fetched TinyCC:

```diff
-                tcc_error("'%s' undeclared", name);
+                tcc_error("'%s' undeclared (LGPL relink test: modified TinyCC)", name);
```

Results: the built runtime reports `1.3.14-canary.1+0d9b296af`; compiling C with an undeclared name
through `bun:ffi` prints the changed message, the official runtime the original. The application
rebuilt on it with `scripts/relink-public-binary.ts --allow-other-bun-version` passes every smoke
check (`--version` `manthan 0.1.0 ...`, `--help`, `licenses`, `models`, `doctor`), reports that runtime,
and `BUN_BE_BUN=1 manthan <script>` prints the changed TinyCC message; the official release binary
prints the original. Build output about 3 GB, plus about 0.8 GB of fetched dependencies.

JavaScriptCore: the WebKit source attached to the release was built separately (CORRESPONDING-SOURCE.md,
"Build verification"); linking a Bun runtime against a locally built JavaScriptCore
(`build:release:local`, below) was not run.

TinyCC only (prebuilt WebKit, `--profile=release` per `package.json` `build:release`):

```sh
curl -fL -o bun-src.tar.gz https://codeload.github.com/oven-sh/bun/tar.gz/0d9b296af33f2b851fcbf4df3e9ec89751734ba4
tar -xzf bun-src.tar.gz && cd bun-0d9b296af33f2b851fcbf4df3e9ec89751734ba4
export PATH="$(brew --prefix llvm@21)/bin:$PATH"
bun install
bun run build:release          # first run fetches oven-sh/tinycc at TINYCC_COMMIT into vendor/tinycc/
# edit vendor/tinycc/*.c; scripts/build/source.ts keeps hand edits (the identity is commit plus
# patch content, not disk content), or point TINYCC_COMMIT in scripts/build/deps/tinycc.ts at a fork
bun run build:release          # output: build/release/bun (CONTRIBUTING.md)
```

JavaScriptCore (local WebKit, `build:release:local` = `--profile=release-local
--build-dir=build/release-local`; the profile sets `webkit: "local"`, which reads
`vendor/WebKit/` or `$BUN_WEBKIT_PATH`):

```sh
git init ../WebKit && git -C ../WebKit fetch --depth 1 https://github.com/oven-sh/WebKit.git 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b
git -C ../WebKit checkout FETCH_HEAD
# edit ../WebKit/Source/JavaScriptCore
export BUN_WEBKIT_PATH="$(cd ../WebKit && pwd)"
bun run build:release:local    # configures and builds JSC (PORT=JSCOnly), then Bun
# expected output: build/release-local/bun (UNVERIFIED path, by analogy with build/release/bun)
```

Also UNVERIFIED: build time, the disk the JSC build needs, and whether the `JSCOnly` build works
from a sparse checkout (the full checkout is about 5.8 GB, see CORRESPONDING-SOURCE.md). A rebuilt
runtime is not byte-identical to Bun's official build; the licence does not ask for that.

## Step 2: rebuild this binary on that runtime

From a checkout of this repository at the release tag, after the release workflow's preparation
steps (engine runtimes and the notices module, see `docs/build.md`):

```sh
bun scripts/relink-public-binary.ts --runtime /path/to/bun \
  [--runtime-sha256 <sha256>] [--version <x.y.z>] [--outfile dist/manthan-relinked] \
  [--allow-other-bun-version] [--no-smoke]
```

The script checks the runtime (a regular executable Mach-O or ELF file, optional sha256, version
equal to `engines.bun` unless `--allow-other-bun-version`), compiles with the flags and defines of
`scripts/build-manthan-public.ts` plus `--compile-executable-path`, runs
`scripts/check-no-test-seams.ts`, then runs `--version`, `--help`, `licenses`, `models` and
`doctor` with an empty temporary HOME, and checks that `BUN_BE_BUN=1 <binary> --revision` prints
the revision of the runtime you gave. It prints a JSON summary. The equivalent single command:

```sh
SOURCE_DATE_EPOCH=<tag commit time> bun build scripts/manthan-node.ts --compile \
  --compile-executable-path=/path/to/bun \
  --no-compile-autoload-dotenv --no-compile-autoload-bunfig \
  --no-compile-autoload-tsconfig --no-compile-autoload-package-json \
  --define 'process.env.MANTHAN_BUILD_KIND="release"' --define 'MANTHAN_DISTRIBUTION="public"' \
  --define 'MANTHAN_VERSION="<x.y.z>"' --define 'MANTHAN_BUILD_STAMP="manthan-build-stamp:<epoch>:<commit or unknown>"' \
  --outfile dist/manthan-relinked
```

### Results (VERIFIED, 2026-12-07)

Inputs: the release candidate build tree of 0.1.0-rc.1 (public tree, both llama.cpp runtime
archives and the notices module embedded, `SOURCE_DATE_EPOCH=1796601600`). Reference binary: the
release candidate built with `bun run build`, sha256 `dbe2c2a0f8b239f9f6b3824ef5d3d1612c31a26209fdaa43819d07a4dfc697ae`.

| Runtime given to `--compile-executable-path` | Output sha256 | Bytes | Smoke checks | `BUN_BE_BUN=1 manthan --revision` |
|---|---|---|---|---|
| official 1.3.14 from the zip (1a) | `dbe2c2a0f8b239f9f6b3824ef5d3d1612c31a26209fdaa43819d07a4dfc697ae`, identical to the reference | 76,837,346 | all exit 0 | `1.3.14+0d9b296af` |
| official 1.3.13 (`--allow-other-bun-version`) | `8fb695a0e1e3572e2d55978f213ebfefec1428b59a3da7b434d27f207be51802` | 76,444,834 | all exit 0; outputs equal to the 1.3.14 build apart from paths and the binary's own sha256 | `1.3.13+bf2e2cecf` |
| modified 1.3.14 (below) | `799aa65cf598d4c31c2bae68b351c4cbeb0fb0bb48926968aacf6cb83d9917a4` | 76,837,346 | all exit 0 | `1.3.14+0d9b296af` |

The same results came from `scripts/relink-public-binary.ts` and from the single command above;
using the downloaded 1.3.14 also as the bundler gave the same `dbe2c2a0...` output.

The modified runtime: a copy of the official 1.3.14 `bun` with the JavaScriptCore message
"Maximum call stack size exceeded." replaced by "Maximum call stack size EXCEEDED." (same length,
4 occurrences), its signature removed and replaced by an ad hoc one (`codesign --remove-signature`,
`codesign --force --sign -`); sha256 `ec15033feb182c77346c1f6aa21ac20b799896859c85a541fae455cb5940ac9e`.
The relinked binary prints the changed message
(`BUN_BE_BUN=1 manthan -e 'function f(){f()} try{f()}catch(e){console.log(e.message)}'`), the
official build prints the original.

What this proves: the application can be recombined with any Bun runtime executable a user
supplies (a different official version, or a modified and re-signed runtime) without our help or
our private tooling; the modified bytes reach the output; and the result runs on Apple Silicon
with an ad hoc signature. What it does not prove: that a runtime rebuilt from modified JavaScriptCore
or TinyCC source builds on this machine (step 1b, not run), or that a binary-patched runtime is a
"modified library" in the LGPL sense (it only stands in for one).

### Results for 0.1.0 (VERIFIED, 2026-12-09)

Inputs: the release candidate build tree of 0.1.0 (RC18; public tree, both llama.cpp runtime
archives and the notices module embedded, `SOURCE_DATE_EPOCH=1796601600`). Reference binary: RC18,
sha256 `db9ae86cdedccbfbed81f55c3b5938dea4ef8d0ea60b24561928e7eba53277ed`. Runtime: the official
Bun 1.3.14 executable (sha256 `e0c90ec1...`, as in 1a).

| Build | Output sha256 | Bytes |
|---|---|---|
| `bun scripts/build-manthan-public.ts --outfile <dir>/manthan --version 0.1.0` (the release build, run again from the public tree) | `db9ae86c...`, identical to the reference | 77,525,024 |
| `bun scripts/relink-public-binary.ts --runtime <bun> --version 0.1.0 --outfile <dir>/manthan` | `a56815b0...`; all smoke checks exit 0; `--revision` `1.3.14+0d9b296af` | 77,960,162 |
| the relinked file after `codesign --force --sign - --identifier manthan <dir>/manthan` | `db9ae86c...`, identical to the reference | 77,525,024 |

Two details decide byte identity, not behaviour: the output file must be named `manthan` (Bun
records the output name inside the binary), and the release build replaces the signature with an
ad hoc one named `manthan` (`scripts/build-manthan-public.ts`), while the relinked file keeps the
signature data the given runtime carried. A file named differently, or not re-signed, runs the
same.

### Signatures

VERIFIED: `bun build --compile` writes an ad hoc, linker-signed signature (`codesign -dv`:
`flags=0x20002(adhoc,linker-signed)`, `Identifier=a.out`); the binaries run. The public release
build then re-signs ad hoc with the identifier `manthan` (above); the first public release carries
no Developer ID signature (minisign signs the release manifest instead). If a relinked binary does
not start, `codesign --force --sign - --identifier manthan <file>` gives it a fresh ad hoc
signature (not needed in these runs).

## Commercial binary: relink kit (for counsel)

The commercial Manthan CLI is built the same way (`bun build --compile`, `scripts/pack-manthan-node.sh`)
but from private source, so the user cannot rerun step 2 from source. A relink kit would ship,
per release, the application in object form instead:

1. `bundle/manthan-node.js`: the minified application bundle, produced by
   `bun build scripts/manthan-node.ts --target=bun --minify --external '*.tar.gz' --outdir=bundle`
   with the release defines. `--external '*.tar.gz'` keeps the embedded engine archives as
   `import ... with { type: "file" }` statements, so the compile step embeds them again.
2. The files those imports name (for the public stand-in: `llama-runtime/*.tar.gz`), at the same
   relative paths, and any other embedded asset.
3. A script that runs:
   `bun build ./bundle/manthan-node.js --compile --compile-executable-path=<runtime> --no-compile-autoload-dotenv --no-compile-autoload-bunfig --no-compile-autoload-tsconfig --no-compile-autoload-package-json --outfile manthan`
4. The notices (`LICENSES/`, `THIRD_PARTY_NOTICES.md`) and this page.

VERIFIED with the public tree as a stand-in (no private code was bundled, built or extracted):
the bundle was 1,041,836 bytes (sha256 `7ef41dc7bda2aac703c2958cbb417c490aaeaa600c7f36db50cd6402add8bd25`)
plus the two engine archives (5,095,089 and 6,609,348 bytes); the kit (bundle plus archives) is
11,957,848 bytes as a tar.gz. Compiled against official 1.3.14, official 1.3.13 and the modified
runtime above, all three outputs passed `--version`, `--help`, `licenses`, `models` and `doctor`,
reported the expected runtime revision, and `oss/check-release-binary.ts` found both engine
archives and the notices embedded (outputs 76,457,570, 76,065,058 and 76,457,570 bytes). Without
`--external '*.tar.gz'` the bundler rewrites the archive imports into plain paths and the compiled
binary silently lacks the engines (64,668,002 bytes): the kit must keep them external.

Open for counsel: whether a minified JavaScript bundle is the "object code" LGPL section 6(a)
means; whether the kit must be offered with every copy or on request; and whether the EULA must
allow modification for the customer's own use and reverse engineering for debugging (section 6).
