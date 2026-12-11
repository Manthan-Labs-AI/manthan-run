# Build from source

## Requirements

- An Apple Silicon Mac running macOS 14 or later.
- [Bun](https://bun.sh), at the exact version in `package.json` under `engines.bun`.
- For the engine: Xcode command line tools (`xcode-select --install`) and git. CMake is used when
  it is on `PATH`; otherwise the build script downloads a pinned portable CMake (exact version,
  SHA-256 checked) into the runtime's data folder (`tools/` under `~/.manthan`, or `~/.infer-pool` on older installs).
- For the MLX contract tests only: a `python3` (3.10 or later) on `PATH`.
- Network access for the first build: the package registry (`bun install`) and GitHub (the pinned
  llama.cpp tag). Model weights come from Hugging Face when you pull a model.

## Install dependencies and check the tree

```sh
bun install
bun run typecheck
bun test
```

`bun test` needs no network, no database and no model.

The MLX server's Python contract tests are not part of `bun test` (and CI does not run them yet).
Run them when you change `apps/agent/mlx/`:

```sh
cd apps/agent/mlx && python3 -m unittest test_manthan_mlx_contract
```

`bun.lock` is committed. `bun install --frozen-lockfile` installs exactly those versions and fails
when `package.json` and the lockfile disagree; CI runs it that way.

## Build the command-line tool

```sh
bun run build
./dist/manthan --version
./dist/manthan install      # optional: copy it to ~/.local/bin/manthan (prints the PATH line to add)
```

This runs `bun build scripts/manthan-node.ts --compile`, which produces one self-contained binary
that embeds the Bun runtime. The build defines `MANTHAN_BUILD_KIND=release`, which drops the
test-only `MANTHAN_TEST_*` hooks from the binary, and `scripts/check-no-test-seams.ts` refuses a
binary that still contains one. On its own it does not embed the engine: point `LLAMA_SERVER_BIN`
at an engine binary, or build the engine and embed it (below). The release workflow always embeds
the engine and the notices, so a release binary runs offline and with no account.

## Build the llama.cpp runtime

llama.cpp is built from a pinned upstream tag with this project's patches.

- Pins: `shared/llama-runtimes.ts` (upstream tag, commit, ordered patch list per runtime).
- Patches: `patches/llama.cpp/`. Each patch applies to the tag named in its file name.
- Build scripts: `scripts/build-llama-slot-ckpt.ts` and `scripts/build-llama-runtime.ts`, driven
  by `scripts/llama-runtime-release.ts`.
- Expected output: `apps/agent/llama-runtime/manifest.json` records, per runtime, the archive
  name, its SHA-256 and a hash of the build inputs.

```sh
bun scripts/llama-runtime-release.ts --check     # are the recorded builds current for these inputs?
bun scripts/llama-runtime-release.ts --dry-run   # show what would be built
MANTHAN_LLAMA_NO_INSTALL=1 bun scripts/llama-runtime-release.ts   # fetch, patch, build every runtime
```

In a fresh checkout `--check` reports every runtime as stale because the archives are missing;
that is expected. The build fetches llama.cpp from its upstream repository into the fixed folder
`/private/tmp/manthan-llama-build/<runtime id>` (fixed so that builds on different Macs match),
compiles with Metal, and writes `apps/agent/llama-runtime/<archive>.tar.gz`, its `.sha256` and an
updated `manifest.json`. Every runtime in `shared/llama-runtimes.ts` is built; the binary needs
all of them. Without `MANTHAN_LLAMA_NO_INSTALL=1` the build also installs the engine into the
fixed development folder `~/.infer-pool/bin`, whatever data folder you use. Runtime archives are build output: they are not
committed to this repository. Release archives are produced by the release workflow on a hosted
runner, with a neutral build path and neutral archive owners.

Only the pinned llama.cpp tag is fetched, and the build refuses a tree whose `HEAD` is not the
pinned commit. CMake configure and build then run offline: llama.cpp's optional downloads (the
prebuilt web UI and `llama-connect`) are switched off, every proxy variable points at a refusing
loopback address, and the build stops if a download was enabled or left a file in the build tree.

## Build a binary that carries the engine

This is the sequence the release workflow (`.github/workflows/release.yml`) runs after the runtimes
are built (previous section):

```sh
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
MANTHAN_LLAMA_NO_INSTALL=1 bun scripts/llama-runtime-release.ts      # if not built yet
bun oss/licenses.ts --root . --require-runtime-notices                 # each runtime carries its notices
bun scripts/llama-runtime-release.ts --write-vendor apps/agent/src/llama-vendor-bundle.ts
bun oss/licenses.ts --root . --write-bundle scripts/manthan-notices-bundle.ts
bun run build
bun oss/check-release-binary.ts dist/manthan --root .   # both runtimes and the notices are inside
./dist/manthan --version                                # manthan <version> (...) built ... channel=public
./dist/manthan licenses                                 # prints the embedded notices
```

`bun run build` runs `scripts/build-manthan-public.ts`: it compiles the public distribution
(`MANTHAN_DISTRIBUTION="public"`, updates only from the signed public releases), stamps the
version from `package.json` and the build time from `SOURCE_DATE_EPOCH`, re-signs the binary ad hoc
and checks it with `codesign -v`. The result runs offline, with no account, on any Apple Silicon
Mac with macOS 14 or later; it is not signed with a Developer ID and not notarized.

The two `--write-*` steps rewrite tracked files (`apps/agent/src/llama-vendor-bundle.ts` and
`scripts/manthan-notices-bundle.ts`). Restore them with `git checkout --` afterwards. In local mode
the binary never downloads an engine: without an embedded runtime it refuses and says so.

## Licences

`NOTICE`, `THIRD_PARTY_NOTICES.md` and `LICENSES/` cover the release binary: the Bun runtime and
the libraries it links (including the LGPL components JavaScriptCore and TinyCC, see
`docs/legal/CORRESPONDING-SOURCE.md` and `docs/legal/RELINKING.md`) and llama.cpp. The release
archive carries all of them next to the binary.

## Check it with a real model

`scripts/validate-local.sh` loads a real model and calls every local route. It uses the GPU and
refuses to start unless you set `MANTHAN_VALIDATE_LOCAL_OK=1`. Pull the model first, then:

```sh
MANTHAN_VALIDATE_LOCAL_OK=1 MANTHAN_BIN=./dist/manthan \
  bash scripts/validate-local.sh qwen3.5-2b
```

Without `MANTHAN_BIN` it runs the source checkout (`bun scripts/manthan-node.ts`), which then
needs `LLAMA_SERVER_BIN`.

## Checks that run in CI

```sh
bun run typecheck
bun test
bun run scan        # secrets, identity, endpoints, private code, build metadata
bun run licenses    # licence audit (dependencies, LICENSES/ sha256, llama.cpp notice, runtime archives); add --write to regenerate the notices and the SBOM
```

All of them must pass before a change can be released.

## Reproducibility

The engine archives are built with a fixed build folder, sorted archive entries, a fixed timestamp
and neutral owners. On 7 Dec 2026 both runtimes rebuilt from upstream in a fresh clone of this
tree (macOS 26.0, Xcode toolchain, M1 Pro) were byte-identical to the archives recorded in
`apps/agent/llama-runtime/manifest.json`; builds on other Macs and toolchains have not been
compared yet.

`bun run build` stamps the binary from `SOURCE_DATE_EPOCH` (the release workflow uses the tagged
commit's time). On macOS it then re-signs the binary ad hoc with the fixed identifier `manthan` and
checks it with `codesign -v` (the build fails otherwise). An ad hoc signature carries no timestamp
and no identity, so it does not break reproducibility. Two builds of the same tree with the same
`SOURCE_DATE_EPOCH` and the same output path (Bun records the output file name in the binary) on
that Mac produced byte-identical, `codesign -v`-valid binaries:

```sh
SOURCE_DATE_EPOCH=1796601600 bun run build
./dist/manthan --version     # manthan <version> (<sha256 prefix>) built 2026-12-07T00:00:00Z ... channel=public
```
