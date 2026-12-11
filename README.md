<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img alt="Manthan Run" src="docs/assets/banner-light.svg" width="640">
  </picture>
</p>

<h1 align="center">Manthan Run</h1>

<p align="center"><strong>Your Mac is an inference server.</strong></p>

<p align="center">
  <a href="https://github.com/Manthan-Labs-AI/manthan-run/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Manthan-Labs-AI/manthan-run"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Platform: macOS 14+ | Apple Silicon" src="https://img.shields.io/badge/platform-macOS%2014%2B%20%7C%20Apple%20Silicon-lightgrey">
</p>

Run open-weight AI models on Apple Silicon. Serve them through OpenAI- and Anthropic-compatible
APIs on `127.0.0.1`, use them with Claude Code and OpenCode, or connect your Mac to a Manthan
workspace.

[Download](https://github.com/Manthan-Labs-AI/manthan-run/releases/latest) ·
[Documentation](docs/README.md) · [Website](https://manthanlabs.io)

## Get started

Requires macOS 14 or later on Apple Silicon (M1 or later). Available memory and disk space decide
which models you can run. Linux, Windows and Intel Macs are not supported.

Install the signed release. The installer needs `minisign` to verify the download (available
through Homebrew):

```sh
brew install minisign
curl -fsSL https://github.com/Manthan-Labs-AI/manthan-run/raw/v0.1.2/install.sh -o manthan-install.sh
sh manthan-install.sh --version 0.1.2
```

Read the script first if you prefer. It verifies the signed release manifest, then the size and
SHA-256 of the binary, checks that the binary starts, and only then moves it into
`~/.local/bin`. It never uses sudo. If `manthan` is not found afterwards, add the `PATH` line it
prints. Details, manual verification and troubleshooting: [installation guide](docs/install.md).

Find a model that fits your Mac, then start a local server:

```sh
manthan models
manthan serve qwen3.5-4b
```

`serve` downloads the pinned model if needed (about 2.7 GB for this one), asks you to accept its
licence, checks its SHA-256 and starts on `http://127.0.0.1:11500`. Pick another model from
`manthan models` if this one does not fit.

In another terminal:

```sh
curl http://127.0.0.1:11500/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Explain a hash table in one paragraph."}]}'
```

That is your local inference endpoint. No account or cloud subscription is needed. Step by step:
[quick start](docs/quickstart.md).

## Built for developers

- **Your hardware, your models.** Memory-aware model selection, pinned GGUF downloads and SHA-256
  checks for every catalog model.
- **Use your existing tools.** OpenAI Chat Completions and Anthropic Messages routes, with
  streaming and tool calls. See [API compatibility](docs/reference/api-compatibility.md) for what
  is supported and where it differs.
- **Stay local.** No account, no telemetry. A downloaded model serves with no network at all
  (`manthan serve <model> --offline`). Local inference never sends prompts to Manthan.
- **A runtime, not another model manager.** The release binary embeds a pinned, patched
  [llama.cpp](https://github.com/ggml-org/llama.cpp) engine with Metal and keeps the prompt cache
  warm between requests. An experimental MLX backend is available for Qwen3.5 9B.
- **One binary, two modes.** Work locally, or connect the Mac to a Manthan workspace.
- **Updates you can verify.** Minisign-signed releases, updates only when you ask, and rollback to
  the previous binary.

## Use your coding tools

### Local models

Start `manthan serve` and use the client setup it prints in the terminal.

| Client | Setup |
| --- | --- |
| Claude Code | [Anthropic Messages setup](docs/guides/clients/claude-code.md) |
| OpenCode | [OpenAI-compatible provider setup](docs/guides/clients/opencode.md) |
| Your own program | [API reference](docs/reference/api-compatibility.md) |

Qwen3.5 4B and 9B have recorded two-turn Claude Code and OpenCode runs on release-candidate builds
before 0.1.2; other models have partial records. Model quality, tool use and context capacity vary.
The client pages list exactly what was run, and the [hardware and model guide](docs/guides/hardware-and-models.md)
shows the evidence level of each model.

### Manthan workspaces

If you use a Manthan workspace, `manthan launch` starts Claude Code or OpenCode on your
workspace's models:

```sh
manthan connect
manthan launch claude      # or: manthan launch opencode
```

In this release the launcher uses Manthan Cloud, not the local server. Hosted models can be
charged per use; a pay-as-you-go model is never picked without your explicit choice. See the
[launcher guide](docs/guides/launch.md) and [connected mode](docs/guides/connected-mode.md). The
local API and the manual client setup work without a workspace.

## Local by choice

After a model is downloaded you can serve it with no network access:

```sh
manthan serve qwen3.5-4b --offline
```

Network use, completely:

- model downloads come from Hugging Face (`manthan pull`, or the first `manthan serve` of a model);
- `manthan update` checks this repository's GitHub releases, only when you run it;
- the optional MLX backend downloads its own Python runtime and wheels the first time (GitHub and
  the Python package host), then the model files from Hugging Face;
- connected mode and `manthan launch` talk to Manthan Cloud; on a connected Mac, `manthan update`
  can fetch the same signed release files from the workspace mirror when GitHub cannot be reached.

Nothing else is contacted, and nothing is reported anywhere. The full table is in
[architecture](docs/concepts/architecture.md#network-destinations).

## Manage your runtime

| Command | Purpose |
| --- | --- |
| `manthan models` | Models that fit this Mac, with licences |
| `manthan pull qwen3.5-4b` | Download a model |
| `manthan ps` | Show the running local server |
| `manthan doctor` | Support report (JSON) |
| `manthan backend` | Backend status per model (llama.cpp, MLX) |
| `manthan update --check` | Check for a newer release |
| `manthan update` | Install a verified newer release |
| `manthan update --rollback` | Restore the previous binary |

Every command and flag: [CLI reference](docs/reference/cli.md).

## Under the hood

- [Architecture and code map](docs/concepts/architecture.md)
- [Inference backends](docs/concepts/backends.md)
- [Build from source](docs/build.md)
- [Benchmark methodology](docs/benchmarks/METHODOLOGY.md)

Performance comparisons are published only with reproducible workloads, hardware, model builds and
raw results under that methodology. None are published yet.

## Contribute

Have a model request, a compatibility problem or an improvement?
[Open an issue](https://github.com/Manthan-Labs-AI/manthan-run/issues). Read
[CONTRIBUTING.md](CONTRIBUTING.md) before you send a pull request (DCO sign-off, tests, scanners).
Report vulnerabilities privately, as described in the [security policy](.github/SECURITY.md).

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
