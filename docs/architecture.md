# Architecture

This page describes the code that is in this repository today.

## Overview

```
  manthan (CLI)                      scripts/manthan-node.ts
      |
      |  starts, configures
      v
  agent                              apps/agent/src/index.ts
      |-- hardware detection         apps/agent/src/mac-hardware.ts, mac-preflight.ts
      |-- model catalog and plan     shared/mac-catalog.ts, shared/mac-memory-model.ts
      |-- engine control             apps/agent/src/runtime.ts, llama-*.ts
      |-- prompt cache               apps/agent/src/slot-*.ts, base-prefix-cache.ts
      |
      |  spawns, talks HTTP on loopback
      v
  llama-server (llama.cpp, Metal)    built from a pinned upstream tag + patches/llama.cpp/
```

The engine only listens on the loopback interface. It is never the public API of anything.

## Components

**Command-line tool.** `scripts/manthan-node.ts` parses commands (`run`, `models`, `doctor`,
`update`, `configure` and others), prepares the configuration and starts the agent. It is compiled
into a single binary with `bun build --compile`.

**Hardware detection.** The agent reads the chip, the unified memory and the macOS version, and
decides how much memory a model and its context cache may use on this machine.

**Model catalog.** `shared/mac-catalog.ts` lists each supported model with its pinned GGUF builds
(repository, revision, file, size, SHA-256), its licence and a plan per memory size: which build
to load and how much context to configure. The catalog is the single source for the model list in
[hardware-and-models.md](hardware-and-models.md).

**Engine control.** The agent downloads the model file (only when asked: `manthan pull`, or the
first `manthan serve` of a model), verifies the checksum of catalog builds, starts
`llama-server` with arguments derived from the model's capabilities, waits for it to become
healthy and forwards requests to it. Model-specific behaviour (chat template, tool-call parser,
reasoning fields) is gated per model in `apps/agent/src/capabilities.ts`.

**Prompt cache.** llama.cpp can reuse the key-value cache of a previous request only when the new
prompt starts with exactly the same tokens. The agent saves and restores slots and takes care that the prompt prefix does not change
between turns. The first
patch in `patches/llama.cpp/` persists context checkpoints across slot save and restore so that
hybrid-attention models can reuse a restored slot.

**llama.cpp runtime.** llama.cpp is not vendored. Each runtime is defined in
`shared/llama-runtimes.ts` by an upstream tag, a commit and an ordered list of patches. A build
script fetches that tag, applies the patches and builds a Metal-enabled `llama-server`.
`apps/agent/llama-runtime/manifest.json` records the expected checksum and the hash of the build
inputs for each runtime. A release binary embeds every runtime (`apps/agent/src/llama-vendor-bundle.ts`,
written by the release workflow) and, in local mode, uses a runtime archive only when its SHA-256
matches what the binary embeds. Local mode never downloads an engine.

**Shared modules.** `shared/` holds code used by more than one part: context sizing, model
capabilities, tool-calling helpers, the catalog and its types.

## Modes

**Connected (optional).** After `manthan configure`, the agent opens an outbound connection to a
Manthan account, registers the machine and receives jobs over that connection. The service
endpoint lives in one module, `apps/agent/src/connect/defaults.ts`, which only connected mode
imports; the endpoint scanner fails the build when the host appears anywhere else.

**Local.** The agent starts the engine and a local HTTP server on the loopback interface
(`apps/agent/src/local-server.ts`), and serves requests from local clients. It contacts no Manthan
service. The job handler writes to a transport interface (`apps/agent/src/job-transport.ts`), so
the cloud connection and the local server share one execution path. The mode is fixed when the
command starts (`scripts/manthan-mode.ts`); neither mode can turn into the other. Validated on
7 Dec 2026 with Qwen3.5 4B and two coding clients ([clients/](clients/)), in addition to the
automated tests that run the real command-line tool against a stand-in engine.

## Updates

The binary built from this repository is the public distribution (`MANTHAN_DISTRIBUTION="public"`,
`shared/release-channels.ts`). `manthan update` uses only the public channel: the release manifest
`manthan-release-manifest.json` of this repository's releases, signed offline with minisign and
verified with `PUBLIC_RELEASE_PUBKEYS` (`shared/manthan-release-trust.ts`,
`scripts/manthan-release-manifest.ts`). The signature binds the channel, version, build stamp,
date, and the architecture, size and SHA-256 of each artifact. Manthan's commercial builds have a
separate signing key, trust list and update channel; neither ever switches to the other, and a
connected account does not change the channel of this build. The release workflow refuses to
build a release while the public key list is empty, and a published release without a valid
signed manifest is turned back into a draft. See `scripts/release-signing/README.md`.

## Data folder

One resolver, `shared/state-dir.ts`: `MANTHAN_HOME` when set (absolute path), else `~/.manthan`
when it carries the marker file `.manthan-home`, else an existing `~/.infer-pool` (older
installs keep working in place), else a new `~/.manthan` (0700) with the marker. A `~/.manthan`
without the marker belongs to something else and is never used. On other platforms the folder is
`~/.infer-pool` as before. `manthan migrate` (`scripts/manthan-migrate.ts`) moves an existing
folder only when asked, with one rename, and `--undo` reverses it.

## What is not in this repository

- The Manthan connected service and its web console.
- Runtimes other than llama.cpp on macOS arm64. Linux, Windows and GPU servers are not supported
  in this release. Source files for GPU engines (vLLM, SGLang) are present because the agent
  shares code with them; they are not built, tested or supported here.
- Model weights.
- Prebuilt binaries. Release binaries are built by the release workflow and attached to releases.

## Network destinations

| Destination | When | Mode |
|---|---|---|
| Loopback | Always: agent to engine, clients to the local server | Both |
| The model host (`huggingface.co`) | Downloading a model | Both |
| This repository's release page (the repository URL in `shared/manthan-release-trust.ts`) | Only when the user runs `manthan update` | Both |
| The Manthan service endpoint | Registration and jobs | Connected only |

There is no telemetry: no analytics or usage reporting service is contacted in either mode, and
local mode sends nothing to any Manthan service.
