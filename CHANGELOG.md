# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Versions stay at `0.x` until the local
API and the connected-mode protocol are stable.

## [Unreleased]

## [0.1.0] - first public release (date set at publication)

First public release of manthan-run for Apple Silicon Macs. It contains everything in 0.1.0-rc.1
below, plus:

### Added

- One app for local and connected use. A bare `manthan` in a terminal asks once: run locally (no
  account, nothing leaves the Mac) or connect to a Manthan workspace. `manthan setup` asks again;
  `manthan mode local|connected` switches without reinstalling or downloading models again;
  `manthan connect` (`--code` for a single-use install code, `--key-stdin` for a key on stdin),
  `manthan disconnect` and `manthan status` (`--check` verifies the connection). Without a terminal
  (scripts, CI) nothing is asked and `manthan` prints help.
- The workspace key is kept in the macOS Keychain (written on stdin, never on a command line); an
  older plaintext settings file is migrated on the next connected run. The key is never passed to
  child processes through the environment.
- A connected Mac sends its key only over HTTPS, with no redirects, to the Manthan API host built into
  the binary; any other address is refused before a request is made.
- `manthan update` on a connected Mac falls back to the workspace's mirror of the same signed release
  files when GitHub cannot be reached; signatures and hashes are checked exactly as from GitHub.
- Optional MLX backend (`--backend auto|llamacpp|mlx`, `MANTHAN_BACKEND`, `manthan backend`).
  Experimental for Qwen3.5 9B, unavailable for the other models; `auto` runs llama.cpp for every
  model in this release. MLX downloads its own runtime (standalone CPython 3.12 and pinned wheels)
  and model files, each checked by size and SHA-256. See `docs/backends.md` and
  `docs/legal/MLX-RUNTIME.md`.
- MLX tool calls for Qwen (XML form) and gpt-oss (Harmony), and chat templates that receive
  tool-call arguments as objects, as llama.cpp renders them.
- MLX prompt-cache snapshots on disk, bounded to 2 GiB with a 16 GiB free-disk floor, written
  atomically while the server is idle.
- Coding clients: on the 0.1.0 release candidate (10 Dec 2026) Qwen3.5 9B passed Claude Code and
  OpenCode on llama.cpp and on MLX; gpt-oss 20B and Gemma 4 26B-A4B passed the API checks (clients
  only partly re-run because of free memory). Earlier release candidates (8-9 Dec) passed both clients
  with Gemma 4 26B-A4B, gpt-oss 20B and Qwen3.6 35B-A3B, and OpenCode with Inkling 2 Mini. See the
  README table.

### Changed

- `pull` and `serve` without `--quant` never choose a build the memory plan says this Mac cannot
  run: they take the largest smaller build that fits (for example Qwen3.6 35B-A3B on a 32 GB Mac).

## [0.1.0-rc.1] - release candidate, not published

First release candidate of manthan-run for Apple Silicon Macs.

### Added

- Command-line tool `manthan` with local mode: `serve`, `pull`, `rm`, `ps`, `models`, `doctor`,
  `licenses`, `migrate`, `update`, `update --rollback`. Local mode needs no account and contacts no
  Manthan service; `--offline` turns off every download.
- Local API server on `127.0.0.1:11500` with OpenAI-compatible (`/v1/chat/completions`,
  `/v1/models`) and Anthropic-compatible (`/v1/messages`, `/v1/messages/count_tokens`) routes,
  loopback-only by default, DNS-rebinding and cross-origin protection.
- Validated on 7 Dec 2026 (release candidate 4, Qwen3.5 4B, offline) with two coding clients,
  Claude Code and OpenCode: each completed a two-turn task (create a file, edit it, run it) and
  exited by itself; Claude Code reported prompt-cache reuse on the second turn.
- Two llama.cpp runtimes built from pinned upstream tags plus the patches in `patches/llama.cpp/`,
  embedded in the release binary; rebuilt from upstream byte for byte on one toolchain.
- Mac model catalog of 18 models with pinned GGUF revisions, SHA-256 checks, licences and a
  build and context plan per memory size (`docs/hardware-and-models.md`).
- Signed public releases: a minisign-signed release manifest (channel, version, build stamp,
  date, size and SHA-256 per binary), `install.sh` that verifies it, and `manthan update` that
  refuses unsigned, revoked, cross-channel and older releases and keeps the previous binary.
- Data folder `~/.manthan` for new installs; existing `~/.infer-pool` folders keep working;
  `MANTHAN_HOME` overrides; `manthan migrate` moves a folder on request.
- Release scanners (`oss/scan/`), licence audit (`oss/licenses.ts`), third-party notices, SBOM,
  licence texts for the binary in `LICENSES/` and `docs/legal/`.

### Not supported

- Linux, Windows, Intel Macs and GPU servers.
- Calls from web pages (no CORS preflight).
- Detection of a client that stays connected but stops reading; only a disconnect cancels a request.
