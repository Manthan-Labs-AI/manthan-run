# Architecture

This page describes the code in this repository and what it connects to.

## Overview

```mermaid
flowchart LR
  subgraph mac["Your Mac"]
    cli["manthan CLI<br/>scripts/manthan-node.ts"]
    agent["agent<br/>apps/agent/src/index.ts"]
    local["local API server<br/>127.0.0.1:11500<br/>/v1/chat/completions, /v1/messages"]
    llama["llama-server (llama.cpp, Metal)<br/>embedded in the binary"]
    mlx["MLX server (experimental, opt-in)<br/>apps/agent/mlx/manthan_mlx_server.py"]
    disk[("data folder ~/.manthan<br/>GGUF and MLX models, slot cache")]
    clients["Claude Code, OpenCode,<br/>your programs"]
    keychain[("macOS Keychain<br/>workspace key")]
  end
  hf["Hugging Face<br/>pinned model files"]
  gh["GitHub releases<br/>signed manifest and binary"]
  py["GitHub (astral-sh) and the Python package host<br/>MLX runtime, first use only"]
  cloud["Manthan Cloud<br/>workspace API"]

  cli --> agent
  clients -->|loopback HTTP| local
  local --> agent
  agent -->|loopback| llama
  agent -->|loopback| mlx
  llama --> disk
  mlx --> disk
  cli -. "pull / first serve" .-> hf
  cli -. "manthan update" .-> gh
  cli -. "--backend mlx, once" .-> py
  agent == "connected mode only: outbound connection" ==> cloud
  cli == "connect, launch, update mirror" ==> cloud
  keychain --- cli
```

Dotted lines are downloads you start. Thick lines exist only after you connect the Mac to a
Manthan workspace; in local mode none of them is used.

**Local mode.** The agent starts the engine and a local HTTP server on the loopback interface
(`apps/agent/src/local-server.ts`) and serves local clients. It contacts no Manthan service.

**Connected mode (optional).** After `manthan connect` (install code or workspace key, kept in the
macOS Keychain), `manthan run` opens an outbound connection to the workspace, registers the Mac
and receives jobs over that connection. The service endpoint lives in one module,
`apps/agent/src/connect/defaults.ts`, which only connected mode imports; the endpoint scanner
fails the build when the host appears anywhere else. `manthan launch` (`scripts/manthan-launch.ts`)
starts a coding client against the workspace's models; it does not use the local server.

The job handler writes to a transport interface (`apps/agent/src/job-transport.ts`), so the cloud
connection and the local server share one execution path. The mode is fixed when the command starts
(`scripts/manthan-mode.ts`); neither mode can turn into the other.

The engines only listen on the loopback interface. They are never the public API of anything.

## Code map

| Path | What it is |
|---|---|
| `scripts/manthan-node.ts` | The CLI: parses commands (`serve`, `run`, `pull`, `models`, `connect`, `launch`, `backend`, `update` and the others in the [CLI reference](../reference/cli.md)), prepares the configuration and starts the agent. Compiled into one binary with `bun build --compile` (`scripts/build-manthan-public.ts`) |
| `scripts/manthan-account.ts`, `scripts/manthan-mode.ts` | Connecting a workspace, the Keychain, the local or connected choice |
| `scripts/manthan-launch.ts` | The cloud launcher |
| `scripts/manthan-self-update.ts`, `scripts/manthan-release-manifest.ts` | `manthan update` and the signed release manifest |
| `scripts/manthan-mlx-install.ts`, `apps/agent/src/mlx-runtime.ts` | The MLX runtime install (standalone Python and pinned wheels) |
| `apps/agent/src/` | The agent: hardware detection (`mac-hardware.ts`, `mac-preflight.ts`), engine control (`llama-*.ts`), the prompt cache (`llama-slot.ts`, `slot-*.ts`, `base-prefix-cache.ts`), the local server and its guards (`local-server.ts`, `local-http-guard.ts`, `local-wire.ts`) |
| `apps/agent/mlx/` | The MLX server (Python) and its contract tests |
| `shared/` | Code used by more than one part: the model catalog (`mac-catalog.ts`), memory model, context sizing, model capabilities, tool-calling and Anthropic Messages helpers, the data folder resolver (`state-dir.ts`), release trust (`manthan-release-trust.ts`) |
| `patches/llama.cpp/` | This project's llama.cpp patches |
| `oss/` | Release scanners, the licence audit and the release-binary check |

## Components

**Hardware detection.** The agent reads the chip, the unified memory and the macOS version, and
decides how much memory a model and its context cache may use on this machine.

**Model catalog.** `shared/mac-catalog.ts` lists each supported model with its pinned GGUF builds
(repository, revision, file, size, SHA-256), its licence and a plan per memory size: which build
to load and how much context to configure. The catalog is the single source for the
[hardware and model guide](../guides/hardware-and-models.md) and for `manthan models`.

**Engine control.** The agent downloads the model file (only when asked: `manthan pull`, or the
first `manthan serve` of a model), verifies the checksum of catalog builds, starts `llama-server`
with arguments derived from the model's capabilities, waits for it to become healthy and forwards
requests to it. Model-specific behaviour (chat template, tool-call parser, reasoning fields) is
gated per model in `apps/agent/src/capabilities.ts`.

**MLX backend.** Opt-in and experimental for one model in this release. The first
`serve --backend mlx` installs a private Python runtime and pinned wheels, then the agent runs
`apps/agent/mlx/manthan_mlx_server.py` on loopback. The choice of backend is in
`shared/mlx-backend.ts`; the per-model status in `shared/mac-mlx.ts`. See
[backends](backends.md).

**Prompt cache.** llama.cpp can reuse the key-value cache of a previous request only when the new
prompt starts with exactly the same tokens. The agent saves and restores slots and takes care that
the prompt prefix does not change between turns. The first patch in `patches/llama.cpp/` persists
context checkpoints across slot save and restore so that hybrid-attention models can reuse a
restored slot.

**llama.cpp runtime.** llama.cpp is not vendored. Each runtime is defined in
`shared/llama-runtimes.ts` by an upstream tag, a commit and an ordered list of patches. A build
script fetches that tag, applies the patches and builds a Metal-enabled `llama-server`.
`apps/agent/llama-runtime/manifest.json` records the expected checksum and the hash of the build
inputs for each runtime. A release binary embeds every runtime (`apps/agent/src/llama-vendor-bundle.ts`,
written by the release workflow) and, in local mode, uses a runtime archive only when its SHA-256
matches what the binary embeds. Local mode never downloads an engine.

Automated tests run the real command-line tool against a stand-in engine. Real-model runs with
coding clients are recorded on the [client pages](../guides/clients/claude-code.md#recorded-runs).

## Updates

The binary built from this repository is the public distribution (`MANTHAN_DISTRIBUTION="public"`,
`shared/release-channels.ts`). `manthan update` uses only the public channel: the release manifest
`manthan-release-manifest.json` of this repository's releases, signed offline with minisign and
verified with `PUBLIC_RELEASE_PUBKEYS` (`shared/manthan-release-trust.ts`, which holds the primary
and the backup release key; see the [security policy](../../.github/SECURITY.md#release-public-keys)).
The signature binds the channel, version, build stamp, date, and the architecture, size and SHA-256
of each artifact. Manthan's commercial builds have a separate signing key, trust list and update
channel; neither ever switches to the other. On a connected Mac, when GitHub cannot be reached,
`manthan update` fetches the same signed files from the workspace mirror; they are verified the
same way, so a connected account does not change which releases are accepted. The release workflow
refuses to build a release when the public key list is empty, and a published release without a
valid signed manifest is turned back into a draft. See [maintainers](../maintainers.md).

## Data folder

One resolver, `shared/state-dir.ts`: `MANTHAN_HOME` when set (absolute path), else `~/.manthan`
when it carries the marker file `.manthan-home`, else an existing `~/.infer-pool` (older
installs keep working in place), else a new `~/.manthan` (0700) with the marker. A `~/.manthan`
without the marker belongs to something else and is never used. On other platforms the folder is
`~/.infer-pool` as before. `manthan migrate` (`scripts/manthan-migrate.ts`) moves an existing
folder only when asked, with one rename, and `--undo` reverses it.

## What is not in this repository

- The Manthan connected service and its web console.
- Support for Linux, Windows, Intel Macs and GPU servers. Source files for GPU engines (vLLM,
  SGLang) are present because the agent shares code with them; they are not built, tested or
  supported here.
- Model weights.
- Prebuilt binaries. Release binaries are built by the release workflow and attached to releases.

## Network destinations

| Destination | When | Mode |
|---|---|---|
| Loopback | Always: agent to engine, clients to the local server | Both |
| Hugging Face (`huggingface.co`) | Downloading a model: `manthan pull`, or the first `manthan serve` of a model. MLX model conversions too | Both |
| This repository's GitHub releases (`github.com/Manthan-Labs-AI/manthan-run`) | Only when you run `manthan update` (or `install.sh`) | Both |
| `github.com/astral-sh/python-build-standalone/releases/download/` | The first `serve --backend mlx`: the standalone Python of the MLX runtime, pinned by size and SHA-256 | Both |
| `files.pythonhosted.org` | The first `serve --backend mlx`: the pinned MLX wheels, each checked by SHA-256 | Both |
| The Manthan API host built into the binary | `manthan connect` (key check, install-code redemption), `manthan status --check`, `manthan launch` (model list; the client then talks to it), and the agent's connection in a connected `manthan run` | A saved connection. `status --check` and `launch` use it after `manthan mode local` too |
| The workspace mirror on that host | `manthan update` with a saved connection, only when GitHub cannot be reached; the request carries the workspace key | A saved connection, after `manthan mode local` too |
| The workspace on that host | `manthan models` and `manthan doctor` with a saved connection (unless `--local`) | A saved connection, after `manthan mode local` too |

`--offline` (or `MANTHAN_OFFLINE=1`) turns off every download. There is no telemetry: no analytics
or usage reporting service is contacted in either mode, and serving a model locally sends nothing to any
Manthan service. Claude Code, OpenCode and other clients make their own network requests, which Manthan
Run does not control. Building from source also uses the package registry (`bun install`) and
GitHub for the pinned llama.cpp tag ([build](../build.md)).
