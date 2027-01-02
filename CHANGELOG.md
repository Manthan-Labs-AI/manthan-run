# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Versions stay at `0.x` until the local
API and the connected-mode protocol are stable.

Tags `v0.1.0` and `v0.1.1` were created while the first release was prepared and were never
published as releases. 0.1.2 is the first public release; it includes the changes listed under
those tags below.

## [Unreleased]

## [0.1.25] - 2027-01-02

### Fixed

- Whole numbers above 9,007,199,254,740,991 (2^53 - 1) in tool calls keep every digit. Before, a long record ID such as
  9007199254740993 could reach the tool, or the model on a later turn, with its last digits changed.

## [0.1.24] - 2026-12-28

### Changed

- `manthan launch` shows each hosted model once. A model that comes in more than one way opens with Right into its options,
  cheapest first for one example: name, measured speed, context and what 100 example coding requests cost. Each option is one finished choice
  with its own model ID. At most four are listed; "All options" shows the rest.
- "Fast" in the menu now means at least 100 output tokens per second and at least 1.5 times the speed of the model's ordinary ID
  in the same kind of test, for every model.
- Model IDs fixed to one revision are no longer listed; a search or `--model` still finds them. Every model ID and `--model`
  work as before.

## [0.1.23] - 2026-12-27

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.22] - 2026-12-26

### Changed

- Messages and guides say "workspace" where they said "organisation", as the Manthan console does. Commands, flags, exit codes and
  JSON fields are unchanged.

## [0.1.21] - 2026-12-26

### Changed

- `manthan launch` has a new model menu: one line per model with its context and prices in columns, grouped by how it is
  paid for, with a model's options (faster, one country only, a fixed revision) folded under it. Type to search, use the
  arrow keys, and see the exact model ID of the highlighted row. The terminal is restored when you pick or cancel. Terminals
  that cannot draw it (`TERM=dumb`, very narrow windows) get a numbered list, and `NO_COLOR` is respected.
- `manthan launch` never starts a model that cannot be used: the menu, the numbered list and `--model` give the reason
  instead. Without a default model, Enter in the menu only asks, until you have moved to a row.
  Once you have typed a search or a number, Enter also asks before a pay-as-you-go model starts.
  After you choose, the model list is read once more, and nothing starts if your choice is gone, not usable or paid for
  another way, or if the list cannot be read. Every question about starting a pay-as-you-go model is answered with a letter
  shown on screen, new each time, instead of `y`, so pasted text is very unlikely (not impossible) to accept it.
  The rest of a paste that answered the menu is not typed into the coding tool.
- `manthan launch` writes context sizes as the console does (262K, 1M) and says "input" and "cached input" for prices.
- When several OpenCode installs are found, the notice is two short lines: the one used, and the others.

## [0.1.20] - 2026-12-26

### Changed

- The Claude Code block that `manthan serve` prints, and `manthan launch claude`, set
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, so Claude Code does not send its own usage logs to Anthropic in that session.
  It also skips its auto-update there; run `claude update` yourself.
- Local mode messages say what Manthan Run does (the model runs on this Mac, local serving sends nothing to Manthan) instead
  of "nothing leaves this Mac": a coding tool you connect has its own network use.
- In OpenCode's model list, `manthan launch opencode` marks the models your plan includes "(in your plan)", beside the existing
  "(pay-as-you-go)".

### Fixed

- `manthan models` and `manthan doctor` no longer contact the workspace after `manthan mode local`. The saved connection is kept.

## [0.1.19] - 2026-12-25

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.18] - 2026-12-23

### Fixed

- The Claude Code block that `manthan serve` prints, and `manthan launch claude`, now override every cloud-provider switch
  (Bedrock, Vertex, Foundry and similar). Before, a switch left on in your shell, or for `serve` in your Claude Code
  settings, sent requests to that provider instead of the local or Manthan server.

## [0.1.16] - 2026-12-23

### Changed

- `manthan launch` lists a pinned variant of a hosted model (precision, revision or location) under its model, with a
  label that says what it pins (the grouping shipped in 0.1.14).
- `manthan launch opencode` offers only the thinking levels each hosted model accepts.

### Fixed

- `manthan launch` shows the price of each pinned variant, which can differ from its model's price.
- `manthan launch claude`, and the Claude Code block that `manthan serve` prints, no longer cause Claude Code to change a saved `opus` model to `opus[1m]` in your settings.
- `manthan launch` calls a paired model "faster" only when it is; a longer-context version is shown as a variant.
- Debug dumps leave out inline image data.

## [0.1.14] - 2026-12-21

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.13] - 2026-12-20

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.12] - 2026-12-18

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.11] - 2026-12-18

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.10] - 2026-12-18

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.9] - 2026-12-18

### Changed

- Connected mode says what to do next: `manthan connect` names the next step, a connected
  `manthan run` prints whether the Mac is shared with your workspace or private and the address to
  call it from another computer, and `manthan disconnect` says the key keeps working until it is
  revoked in the console. Help and error messages point to `manthan connect` (the key is checked
  before it is saved) instead of the older `manthan configure`.
- New [remote inference quick start](docs/guides/remote-inference.md) and a "Build your own AI cloud"
  section in the README.

## [0.1.8] - 2026-12-15

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.7] - 2026-12-14

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.5] - 2026-12-13

- Maintenance release. No user-facing changes were recorded for this version.

## [0.1.4] - 2026-12-11

### Fixed

- Saving the Manthan Cloud key to the macOS Keychain no longer asks for a password in the terminal
  ("password data for new item") during `manthan connect`, an install-code install or a connected
  `manthan run`. The key was never exposed: when the Keychain save failed it stayed in the 0600
  settings file. Now it is saved to the Keychain without a prompt, and a failed save leaves no
  Keychain item behind.

## [0.1.3] - 2026-12-11

### Fixed

- `manthan connect --key-stdin` and `manthan configure --key-stdin` read the key when standard input
  is a file (`< keyfile`). Before, the key was read as empty and the command stopped.
- Messages about an unavailable engine build or model, and about `MANTHAN_KEEP_LLAMA`, say what to do
  instead of naming development scripts.
- `install.sh --help` works when the script is piped (`curl ... | sh -s -- --help`).

### Changed

- Documentation reorganised: a quick start, guides for the launcher, connected mode and each coding
  client, a CLI reference, and the architecture with every network destination. The security policy
  publishes both release keys and the manual verification steps.
- Release notes are the version's section of this changelog, with the pinned install command.

## [0.1.2] - 2026-12-11

First public release of Manthan Run, for Apple Silicon Macs with macOS 14 or later.

### Added

- Local inference with no account: a bundled llama.cpp engine with Metal, embedded in the binary,
  hardware-aware model selection and pinned model downloads checked by SHA-256 (`serve`, `pull`,
  `rm`, `ps`, `models`, `doctor`).
- Local API on `127.0.0.1:11500`: OpenAI Chat Completions and Anthropic Messages compatible routes,
  with streaming and tool calls, and the limits listed in `docs/reference/api-compatibility.md`.
- Manual Claude Code and OpenCode setup, printed by `manthan serve`.
- Experimental, opt-in MLX backend for Qwen3.5 9B (`--backend`, `MANTHAN_BACKEND`,
  `manthan backend`); it downloads its own pinned Python runtime on first use.
- Local or connected mode in one binary: `manthan connect`, `setup`, `mode`, `status`,
  `disconnect`, with the workspace key in the macOS Keychain.
- `manthan launch claude|opencode`: starts Claude Code or OpenCode on the models of your connected
  Manthan workspace (cloud models only; a pay-as-you-go model is used only when you choose it, in the menu or with
  `--model`, and confirm it or pass `--yes`).
- Signed releases: a minisign-signed release manifest and `SHA256SUMS`, `install.sh` that verifies
  them, `manthan update`, `update --check` and `update --rollback`, an SBOM, a build provenance
  attestation and the LGPL corresponding source. Binaries are ad hoc code signed, not notarized.

### Notes

- The local-model mode of `manthan launch` (`--local`) that was in tag `v0.1.1` is not part of
  0.1.2. Compared with tag `v0.1.0`, 0.1.2 adds only a test seam that is compiled out of the release
  binary.

Model compatibility evidence comes from release-candidate builds before 0.1.2 (see the client pages
in `docs/guides/clients/`). No performance claims are made.

## [0.1.1] - tagged, not published

Release attempt. Tag `v0.1.1` exists; no release was published from it. Its changes are in 0.1.2,
except the local-model launcher, which was removed again.

## [0.1.0] - tagged, not published

Release attempt. Tag `v0.1.0` exists; no release was published from it. Its changes are in 0.1.2.
It contains everything in 0.1.0-rc.1 below, plus:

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
  and model files, each checked by size and SHA-256. See `docs/concepts/backends.md` and
  `docs/legal/MLX-RUNTIME.md`.
- MLX tool calls for Qwen (XML form) and gpt-oss (Harmony), and chat templates that receive
  tool-call arguments as objects, as llama.cpp renders them.
- MLX prompt-cache snapshots on disk, bounded to 2 GiB with a 16 GiB free-disk floor, written
  atomically while the server is idle.
- Coding clients: on the 0.1.0 release candidate (10 Dec 2026) Qwen3.5 9B passed Claude Code and
  OpenCode on llama.cpp and on MLX; gpt-oss 20B and Gemma 4 26B-A4B passed the API checks (clients
  only partly re-run because of free memory). Earlier release candidates (8-9 Dec) passed both clients
  with Gemma 4 26B-A4B, gpt-oss 20B and Qwen3.6 35B-A3B (UD-IQ3_XXS build only), and OpenCode with Inkling 2 Mini. See the
  client pages.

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
  build and context plan per memory size (`docs/guides/hardware-and-models.md`).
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
