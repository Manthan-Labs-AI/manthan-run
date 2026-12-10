# Corresponding source for the LGPL components in the release binary

> Note: for legal review. This page is engineering documentation prepared on 2026-12-07, not legal
> advice. Every statement is marked VERIFIED (with how it was checked) or UNVERIFIED. Which of the
> options below satisfies the licences is for counsel to decide.

The release binary (`manthan`) is built with `bun build --compile`. It contains the official Bun
1.3.14 runtime for macOS arm64, which statically links two libraries under the GNU Library /
Lesser General Public License:

| Library | Licence | Exact source, including Bun's changes |
|---|---|---|
| JavaScriptCore, WTF and WebCore files (Bun's fork of WebKit) | LGPL-2.0 as stated by Bun; files carry LGPL-2.0, LGPL-2.1 or BSD-style headers | oven-sh/WebKit commit `5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b` |
| TinyCC (Bun's fork) | LGPL-2.1 | oven-sh/tinycc commit `12882eee073cfe5c7621bcfadf679e1372d4537b`, plus `patches/tinycc/tcc.h.patch` from the Bun source |

VERIFIED: Bun's `LICENSE.md` at tag `bun-v1.3.14` says "Bun statically links JavaScriptCore (and
WebKit) which is LGPL-2 licensed" and lists `tinycc` as "LGPL v2.1" (file sha256
`2c6160ec8fb853f7e8f97d9b249e756c9b0ac44860a68b6bf4f1b0bcbc5c3741`, the same bytes as
`LICENSES/bun-LICENSE.md`). The two commits are the pins in the Bun source at that tag:
`WEBKIT_VERSION` in `scripts/build/deps/webkit.ts` and `TINYCC_COMMIT` in
`scripts/build/deps/tinycc.ts`. TinyCC is enabled on macOS
(`tinycc ?? !((windows && arm64) || abi === "android" || freebsd)` in `scripts/build/config.ts`),
and the Bun build applies `patches/tinycc/tcc.h.patch` to it.

The licence texts are in `LICENSES/` (`JavaScriptCore-COPYING.LIB.txt`, `WebKit-LICENSE-LGPL-2.txt`,
`WebKit-LICENSE-LGPL-2.1.txt`, `WebKit-LICENSE-APPLE.txt`, `tinycc-COPYING.txt`,
`tinycc-RELICENSING.txt`). `THIRD_PARTY_NOTICES.md` lists every other component of the runtime.
`manthan licenses` prints the same notices and licence texts from inside the binary.

## Which runtime is inside the binary

VERIFIED on 2026-12-07 (macOS 26.0, Apple M1 Pro):

- The official `bun-darwin-aarch64.zip` of `bun-v1.3.14` has sha256
  `d8b96221828ad6f97ac7ac0ab7e95872341af763001e8803e8267652c2652620`. That value is in Bun's
  `SHASUMS256.txt` for the release, and `SHASUMS256.txt.asc` carries a good OpenPGP signature by
  key `F3DCC08A8572C0749B3E18888EAB4D40A7B22B59` ("Robobun <robobun@oven.sh>"). The same
  fingerprint is hard-coded in Bun's own release script at the tag
  (`packages/bun-release/scripts/upload-assets.ts`). The key was fetched from keys.openpgp.org into
  a throwaway keyring. GitHub reports no build attestation for the zip (API answer 404).
- The `bun` executable in that zip has sha256
  `e0c90ec15d33363e6b70713d56bc3b2c7585c17f40a0fe0f8fd9305901d4e233`, reports
  `1.3.14+0d9b296af`, and is Developer ID signed by Bun's team (TeamIdentifier `7FRXF46ZSN`).
- Compiling the release candidate inputs with `--compile-executable-path` set to that executable
  gives the release candidate binary byte for byte (sha256
  `dbe2c2a0f8b239f9f6b3824ef5d3d1612c31a26209fdaa43819d07a4dfc697ae`), and
  `BUN_BE_BUN=1 manthan --revision` prints `1.3.14+0d9b296af`. So the binary is the official
  runtime plus the application bundle. See `docs/legal/RELINKING.md`.

UNVERIFIED: which prebuilt WebKit archive Bun linked into its macOS arm64 release. By the build
configuration at the tag (macOS release builds have LTO off, `ltoDefault = release && linux && ...`),
it is `bun-webkit-macos-arm64.tar.gz` from release `autobuild-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b`
(listed below), but that was not checked against the binary.

## Source archives at the exact commits

Each archive below was downloaded on 2026-12-07 into an empty folder and checked against the
commit itself, not only against a checksum: the extracted files were added to a fresh git index
and `git write-tree` gave the commit's own tree id. GitHub does not promise that a generated
archive keeps the same bytes over time, so the sha256 values identify these copies; the commit
and tree ids are the stable identity.

| Source | Retrieval | Bytes | sha256 of the archive | Verified against |
|---|---|---|---|---|
| Bun 1.3.14 (`bun-v1.3.14`, commit `0d9b296af33f2b851fcbf4df3e9ec89751734ba4`), including the build system, the two pins and `patches/tinycc/tcc.h.patch` | `curl -fL -o bun-0d9b296a.tar.gz https://codeload.github.com/oven-sh/bun/tar.gz/0d9b296af33f2b851fcbf4df3e9ec89751734ba4` | 54,914,493 | `aa045c1f3ddd3eb41ed8452d8a73eaab3b3322386416ebb1b160a6af6978d3e5` | tree `afe6bd3443b8948a294fc6246256430a0099e511` (matches the commit; 177 MB extracted) |
| TinyCC (commit `12882eee073cfe5c7621bcfadf679e1372d4537b`) | `curl -fL -o tinycc-12882eee.tar.gz https://codeload.github.com/oven-sh/tinycc/tar.gz/12882eee073cfe5c7621bcfadf679e1372d4537b` | 998,268 | `6b50485fcbbfa90a99c56e8e2b6a92014dcd34377d5edb23e1938dc9ec96f0aa` | tree `648f0688e85f1a1db68aca90f7e3dc6bb204c6b9` (matches the commit; 5.6 MB extracted) |
| `patches/tinycc/tcc.h.patch` (inside the Bun archive) | as above | 12 lines | `5233fc1dd66f8738a8656b220d4bc3713a83594124dac6a12837ed5a9c277254` (the file) | part of the Bun tree above |
| WebKit / JavaScriptCore (commit `5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b`), full tree | GitHub refuses to generate an archive for this repository: `https://codeload.github.com/oven-sh/WebKit/tar.gz/5488984d...` answers HTTP 422 "Content creation is blocked". Use git (below). | about 5.8 GB of files (estimate, see below) | none (no archive exists) | `git ls-remote` shows the commit as tag `autobuild-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b`; commit tree `a7212e5d3aeb41afb46db3f955fb77b60900cfd6` |
| WebKit / JavaScriptCore, the part the macOS build compiles (root build files, `Source/` top-level files, `Source/JavaScriptCore`, `Source/WTF`, `Source/bmalloc`, `Source/cmake`, `Source/ThirdParty/unifdef`, `Source/ThirdParty/capstone`) | git sparse checkout, then `git archive` (below) | 17,054,722 (137,195,520 uncompressed, 6,335 files) | `4d53bcc3d219d6143bcd61c7eb7599995874e58186c97dddba83ed295ec6d04a` | every blob comes from the commit's tree through git; subset tree `e6489f6359f153d24be9a016fe70e1261b984584` |

### WebKit with git (executed)

The commands below were run on 2026-12-07 (git 2.51.0). They fetch only the commit, with file
contents on demand, then check out the part that Bun's macOS build compiles (Bun builds WebKit with
`PORT=JSCOnly`: `bmalloc`, `WTF`, `JavaScriptCore`, and `unifdef` / `capstone` when enabled, per
`Source/CMakeLists.txt` at the commit). Download: about 115 MB of git data; checkout: 254 MB.

```sh
git init WebKit && cd WebKit
git remote add origin https://github.com/oven-sh/WebKit.git
git fetch --depth 1 --filter=blob:none origin 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b
git sparse-checkout set --cone Source/JavaScriptCore Source/WTF Source/bmalloc Source/cmake \
  Source/ThirdParty/unifdef Source/ThirdParty/capstone
git checkout FETCH_HEAD
```

The deterministic archive of that part (same bytes with the same git version; `GIT_NO_LAZY_FETCH=1`
makes sure nothing outside the checkout is fetched):

```sh
export GIT_NO_LAZY_FETCH=1 GIT_INDEX_FILE=/tmp/webkit-subset.index
{ git ls-tree FETCH_HEAD | awk '$2=="blob"{print $4}'
  git ls-tree FETCH_HEAD:Source | awk '$2=="blob"{print "Source/"$4}'
  printf '%s\n' Source/JavaScriptCore Source/WTF Source/bmalloc Source/cmake \
    Source/ThirdParty/unifdef Source/ThirdParty/capstone; } > paths.txt
tr '\n' '\0' < paths.txt | xargs -0 git ls-tree -r FETCH_HEAD -- | git update-index --add --index-info
git -c tar.umask=0022 archive --format=tar \
  --prefix=WebKit-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b/ "$(git write-tree)" \
  | gzip -n -9 > WebKit-5488984d-jsconly-subset.tar.gz
```

The full tree, with every file (UNVERIFIED as a download: not run, it would not fit the disk budget
of the machine used):

```sh
git init WebKit && cd WebKit
git fetch --depth 1 https://github.com/oven-sh/WebKit.git 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b
git checkout FETCH_HEAD
```

Size of the full tree (464,897 files): `Source/` is 975 MB (summed from the GitHub tree API for each
directory: JavaScriptCore 68 MB, WTF 23 MB, bmalloc 10 MB, ThirdParty 672 MB, WebCore 122 MB,
WebKit 50 MB, others 30 MB). `Websites/` 1.47 GB, `PerformanceTests/` 587 MB, `Tools/` 139 MB,
`WebKitLibraries/` 22 MB, `JSTests/` about 290 MB (the API answer was truncated at 230 MB for 54k of
68k files). `LayoutTests/` (309,543 files) was sampled: 129k of its files hold 1.07 GB, so the
whole is estimated at 2.0 to 2.6 GB. Estimated total: 5.3 to 6.3 GB uncompressed, 1.2 to 2 GB as a
compressed archive (UNVERIFIED estimate).

### Prebuilt WebKit for the same commit

Bun's build downloads prebuilt WebKit libraries (object code, not source) from the release
`https://github.com/oven-sh/WebKit/releases/tag/autobuild-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b`
(published 2026-05-12, 39 assets). The release holds no source bundle. The macOS arm64 assets, with
the sha256 values GitHub reports for them (VERIFIED from the releases API, not downloaded):

| Asset | Bytes | sha256 |
|---|---|---|
| `bun-webkit-macos-arm64.tar.gz` (release, no LTO: the one the macOS release build uses by its configuration) | 295,237,825 | `e48c0efd6364182804ff3145706e3fde0d381d1b4c693d2ff34b34fa20a40743` |
| `bun-webkit-macos-arm64-debug.tar.gz` | 335,965,440 | `2aefc1f60b328d0f1ecc7efcf9d7dd583f89af1f9c494d8a9fc6a7b771708d5e` |
| `bun-webkit-macos-arm64-asan.tar.gz` | 425,735,775 | `2e8b1b59f4956e8b81a7073f76083699e871fd60ed7807dfcb65f207fcea9d33` |

## The rest of the binary

| Part | Source |
|---|---|
| Bun runtime (MIT) and the build system that pins the two commits | the Bun archive above |
| This application | this repository at the release tag (Apache-2.0); `docs/build.md` and `.github/workflows/release.yml` give the exact build, and `scripts/relink-public-binary.ts` rebuilds it on any Bun runtime |

## Copies attached to every release

LGPL-2.1 section 6(d) and LGPL-2.0 section 6(d) speak of "equivalent access to copy the above
specified materials from the same place". So the source does not depend on oven-sh keeping its
repositories online, every manthan-run GitHub release that carries a binary also carries these
files, and they stay attached for at least three years after the last binary built on that Bun
version:

| File | Bytes | sha256 | Checked against |
|---|---|---|---|
| `bun-0d9b296af33f2b851fcbf4df3e9ec89751734ba4.tar.gz` | 54,914,493 | `aa045c1f3ddd3eb41ed8452d8a73eaab3b3322386416ebb1b160a6af6978d3e5` | tree `afe6bd3443b8948a294fc6246256430a0099e511` (includes the TinyCC patch and Bun's WebCore-derived files) |
| `tinycc-12882eee073cfe5c7621bcfadf679e1372d4537b.tar.gz` | 998,268 | `6b50485fcbbfa90a99c56e8e2b6a92014dcd34377d5edb23e1938dc9ec96f0aa` | tree `648f0688e85f1a1db68aca90f7e3dc6bb204c6b9` |
| `WebKit-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b-full.tar.gz` (every file of the commit, 464,897 files) | 1,964,200,812 | `e75cff580acb4aba802d8217d4efb9c969751d623db12680aa578fe6ce481860` | commit tree `a7212e5d3aeb41afb46db3f955fb77b60900cfd6` |
| `WebKit-5488984d-jsconly-subset.tar.gz` (the part the build uses; a convenience copy, also inside the full archive) | 17,524,423 | `82ea5ba8287bcce1373403966992bfb3962cf685681a38e396e3e6c6119c32a4` | subset tree `32cfa0749a2e306feed090330ddd70beeb691a63` |
| `LGPL-SOURCE-SHA256SUMS` | small | | sha256 of the files above |

VERIFIED on 2026-12-09: each archive was fetched again and its contents gave the listed git tree id
(git 2.51.0; compressed bytes can differ with other git or gzip versions, the tree ids cannot).
The set changes only when the Bun pin changes.

### Build verification of the WebKit source (2026-12-09)

Configured and built from the build-set archive above, with the flags of the fork's own macOS
release build (`build.ts`: `-DPORT=JSCOnly -DENABLE_STATIC_JSC=ON -DALLOW_LINE_AND_COLUMN_NUMBER_IN_BUILTINS=ON
-DUSE_THIN_ARCHIVES=OFF -DUSE_BUN_JSC_ADDITIONS=ON -DUSE_BUN_EVENT_LOOP=ON -DENABLE_FTL_JIT=ON
-DENABLE_MEDIA_SOURCE=OFF -DENABLE_MEDIA_STREAM=OFF -DENABLE_WEB_RTC=OFF -DENABLE_REMOTE_INSPECTOR=ON
-DCMAKE_BUILD_TYPE=Release -G Ninja`, Homebrew ICU), clang 21.1.8, CMake 3.31.6, Ninja 1.13.2, target
`jsc`: all 3,080 steps succeeded and produced `libJavaScriptCore.a`, `libWTF.a`, `libbmalloc.a`
(the libraries Bun links) and the `jsc` shell, which runs.

Two findings from doing the build rather than reading the build files:

- The first subset (7 Dec) did not configure: on macOS the JSCOnly options enable the API tests,
  which need `Source/ThirdParty/gtest` (2.5 MB, test code that does not reach the binary). The
  build set above includes it; with it, configuration succeeds and a dry run finds every input.
- CMake 4 rejects an expression in this commit's `WebKitMacros.cmake`; CMake 3.31 configures it.

Because a reading of the build files alone missed a needed directory, the complete commit is
attached as well, so nothing the build might need is left to interpretation.

## Written offer template (only if counsel prefers section 6(c))

> For at least three years from the date you received this program, [LEGAL ENTITY NAME],
> [POSTAL ADDRESS], will give anyone who receives this offer, on request to [CONTACT ADDRESS],
> a complete machine-readable copy of the corresponding source code of the libraries in this
> program that are licensed under the GNU Library General Public License version 2 or the GNU
> Lesser General Public License version 2.1 (JavaScriptCore and related WebKit files at
> oven-sh/WebKit commit 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b, and TinyCC at oven-sh/tinycc
> commit 12882eee073cfe5c7621bcfadf679e1372d4537b with Bun's patch), together with the materials
> described in RELINKING.md that let you relink this program with a modified version of those
> libraries, for a charge no more than our cost of physically performing the distribution.

## Open points for review

- Whether counsel wants a written offer in addition to the attached source (every file of the
  commit is attached, so it is believed unnecessary).
- Whether a written offer should accompany the binary instead of, or in addition to, this page.

To change a library and rebuild the binary with it, see `docs/legal/RELINKING.md`.
