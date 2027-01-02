<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="Manthan Run" src="docs/assets/banner-light.svg" width="420">
  </picture>
</p>

<h1 align="center">Manthan Run</h1>

<p align="center"><strong>Build your own AI cloud.</strong></p>

<p align="center">
  <a href="https://github.com/Manthan-Labs-AI/manthan-run/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Manthan-Labs-AI/manthan-run"></a>
  <a href="https://github.com/Manthan-Labs-AI/manthan-run/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Manthan-Labs-AI/manthan-run/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Platform: macOS 14+ | Apple Silicon" src="https://img.shields.io/badge/platform-macOS%2014%2B%20%7C%20Apple%20Silicon-lightgrey">
</p>

Run open-weight models on your own Apple Silicon Macs, then use them from anywhere: your other
computers, your scripts, your coding tools and your team, through the same OpenAI- and
Anthropic-compatible APIs. Fully local with no account, or connected to a Manthan workspace when you
want remote access.

- **No account.** Local inference needs no sign-up, no key and no cloud subscription.
- **Open source.** Apache-2.0, built in the open, with signed releases you can verify.
- **No telemetry in local inference.** Local inference reports nothing to Manthan, and the model answers on your
  Mac. A coding tool you connect to it has its own network use.
- **Your hardware, anywhere.** Connect your Macs to a workspace and call them from any computer, with no
  inbound ports.
- **No inference fees on hardware you own.** Requests served by your own machines are not charged.

[Download](https://github.com/Manthan-Labs-AI/manthan-run/releases/latest) ·
[Documentation](docs/README.md) · [Website](https://manthanlabs.io)

## Quick start

macOS 14 or later on Apple Silicon. Your Mac's memory decides which models fit.

### 1. Install

This repository's installer uses `minisign` to check the release signature. The first command
installs it with Homebrew; skip it if minisign is already installed, or install minisign another way.
Homebrew is needed only for this. The installer from your Manthan console (Run on your Mac) needs
nothing extra.

```sh
brew install minisign
curl -fsSL https://github.com/Manthan-Labs-AI/manthan-run/raw/v0.1.25/install.sh -o manthan-install.sh
sh manthan-install.sh --version 0.1.25
```

The installer verifies the signed release before it installs anything. See the
[installation guide](docs/install.md) for manual verification and troubleshooting.

### 2. Serve

```sh
manthan models
manthan serve qwen3.5-4b
```

`manthan models` lists the models that fit your Mac. `serve` downloads the pinned model once, asks
you to accept its licence and starts an API on `http://127.0.0.1:11500`. The server keeps running in
that terminal, so send the first request from a second terminal:

```sh
curl http://127.0.0.1:11500/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Explain a hash table in one paragraph."}]}'
```

### 3. Connect

Point your tools at the local server. `manthan serve` prints the exact settings.

| Client | Setup |
| --- | --- |
| Claude Code | [Claude Code guide](docs/guides/clients/claude-code.md) (Anthropic Messages API) |
| OpenCode | [OpenCode guide](docs/guides/clients/opencode.md) (OpenAI-compatible API) |
| Your own application | [API reference](docs/reference/api-compatibility.md) |

Step by step: [quick start](docs/quickstart.md).

## Local inference

Everything in the quick start runs on your Mac, with no Manthan account.

- **Models that fit.** Memory-aware recommendations, pinned downloads and SHA-256 checks for every
  catalog model. See the [hardware and model guide](docs/guides/hardware-and-models.md).
- **Familiar APIs.** OpenAI Chat Completions and Anthropic Messages, with streaming and tool calls.
- **A real runtime.** A pinned llama.cpp engine with Metal is built into the binary and keeps the
  prompt cache warm between requests. An experimental MLX backend is available for Qwen3.5 9B.
- **Offline.** A downloaded model serves with no network at all: `manthan serve qwen3.5-4b --offline`.

Local inference never sends prompts to Manthan. The only network use is model downloads from
Hugging Face, the optional MLX runtime download, and update checks when you run `manthan update`.
Every destination is listed in the [architecture](docs/concepts/architecture.md#network-destinations).

Qwen3.5 4B and 9B have recorded Claude Code and OpenCode runs on release-candidate builds before
0.1.2. Results vary by model; the client guides list exactly what was run.

## Build your own AI cloud (optional)

Local inference needs no account. When you also want your Macs available from other computers, or to
your team, connect them to a Manthan workspace (sign up at [manthanlabs.io](https://manthanlabs.io)).
A new Manthan account currently needs an Indian mobile number (+91) that can receive an SMS code.
Create an install code in the Manthan console (Run on your Mac), then on each Mac:

```sh
manthan connect --code <install code>   # single use, valid 15 minutes
manthan run                              # this Mac joins your workspace and serves its model
```

![Several Macs serving one workspace through the Manthan API](docs/assets/own-ai-cloud.svg)

- **Access your hardware remotely.** Any computer, script or coding tool calls your workspace's API
  at `https://api.manthanlabs.io/v1` with a workspace API key and reaches the models on your Macs (a
  connected `manthan run` prints the same base URL).
- **Connect several computers.** Add as many Macs as you like to one workspace; requests go to a Mac
  that serves the requested model.
- **Share with your team, under your rules.** A connected Mac serves workspace members whose role
  allows chat, each with their own key; `manthan run --no-share` keeps it for you alone. Removing a
  member, revoking a key or changing a role also applies to Macs that are already connected.
- **Familiar APIs.** OpenAI Chat Completions and the Anthropic Messages API, with streaming and tool
  calls. `GET /v1/models` lists your machines' models next to Manthan's hosted models, under the same
  key.
- **No inference fees on hardware you own.** Requests that run on your workspace's own machines are not
  charged. Hosted models are charged per use, and a pay-as-you-go model is used only when you choose it.
- **No inbound ports.** Each Mac opens one outbound encrypted connection (port 443). Its model server
  keeps listening on 127.0.0.1 only.

What to know:

- Connected requests pass through the Manthan API, which relays them to your Mac. They are not
  end-to-end encrypted between your client and your Mac. Prompts are removed from Manthan's job
  records when a request finishes and answers after 24 hours; usage figures are kept. See
  [connected mode](docs/guides/connected-mode.md#what-leaves-the-mac).
- A shared Mac runs your teammates' requests, so it processes their prompts. With `--debug` it saves
  only its owner's own requests.
- A Mac answers only while it is awake, online and running `manthan run`.
- Add `@byoc` to a model id to keep a request on your own machines.

Coding tools on any Mac: `manthan connect`, then `manthan launch claude` or `manthan launch opencode`
([launcher guide](docs/guides/launch.md)). Step by step:
[remote inference quick start](docs/guides/remote-inference.md).

## Commands

| Command | Purpose |
| --- | --- |
| `manthan models` | Models that fit this Mac |
| `manthan serve <model>` | Start the local API |
| `manthan pull <model>` | Download a model |
| `manthan ps` | Show the running server |
| `manthan doctor` | Support report |
| `manthan update` | Install a verified newer release (`--check` to look, `--rollback` to undo) |
| `manthan connect` | Connect this Mac to a Manthan workspace (install code or key, checked before it is saved) |
| `manthan run` | Serve a model to your workspace when connected (`--no-share` keeps the Mac for you) |
| `manthan launch claude\|opencode` | Start a coding tool on your workspace's models |
| `manthan status --check` | Mode, workspace and whether Manthan accepts the saved key |

Every command and flag: [CLI reference](docs/reference/cli.md).

## Security

Releases are signed with minisign and carry build provenance; `manthan update` installs only a release
it has verified and can roll back to the previous binary. The release keys, manual verification and
how to report a vulnerability are in the [security policy](.github/SECURITY.md).

## Learn more

- [Architecture and code map](docs/concepts/architecture.md)
- [Inference backends](docs/concepts/backends.md)
- [Build from source](docs/build.md)
- [Benchmark methodology](docs/benchmarks/METHODOLOGY.md): performance comparisons are published only
  with reproducible workloads and raw results. None are published yet.

## Contribute

Have a model request, a compatibility problem or an improvement?
[Open an issue](https://github.com/Manthan-Labs-AI/manthan-run/issues), start a
[discussion](https://github.com/Manthan-Labs-AI/manthan-run/discussions), or read
[CONTRIBUTING.md](CONTRIBUTING.md) before you send a pull request.

## Licence

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); `manthan licenses` prints the notices built into
the binary. The LGPL components of the bundled Bun runtime are covered by the
[corresponding-source](docs/legal/CORRESPONDING-SOURCE.md) and [relinking](docs/legal/RELINKING.md)
pages. The optional MLX runtime is downloaded separately; its components are listed in
[MLX-RUNTIME.md](docs/legal/MLX-RUNTIME.md). Models keep their own licences. The llama.cpp patches
in `patches/llama.cpp/` are additionally offered under the MIT License so that they can be sent
upstream. "Manthan" and the Manthan logo are trademarks and are not licensed with the code; see
[trademarks](docs/legal/TRADEMARKS.md).
