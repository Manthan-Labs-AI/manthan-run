# Documentation

Manthan Run turns an Apple Silicon Mac into a local inference endpoint, and your Macs into your own
AI cloud when you connect them to a Manthan workspace. Start here, then follow the guide for your
workflow.

## Start running

- [Quick start](quickstart.md): from a model to your first API request.
- [Installation and updates](install.md): signed releases, manual verification, data folder,
  uninstall, troubleshooting.
- [Hardware and models](guides/hardware-and-models.md): supported Macs, models, licences, memory
  fit and the evidence behind each model.

## Use your tools

- [Claude Code](guides/clients/claude-code.md)
- [OpenCode](guides/clients/opencode.md)
- [Local or connected](guides/connected-mode.md): connect a Mac to a Manthan workspace.
- [Remote inference quick start](guides/remote-inference.md): use your Macs from other computers
  and share them with your team.
- [Cloud launcher](guides/launch.md): `manthan launch` for workspace models.

## Reference

- [CLI](reference/cli.md): every command and flag.
- [API compatibility](reference/api-compatibility.md): local routes, limits and known gaps.

## Concepts

- [Architecture and code map](concepts/architecture.md), including every network destination.
- [Inference backends](concepts/backends.md): llama.cpp and the experimental MLX backend.

## Build and contribute

- [Build from source](build.md)
- [Contributing](../CONTRIBUTING.md)
- [Performance research](research/CONTRIBUTING-RESEARCH.md) and
  [benchmark methodology](benchmarks/METHODOLOGY.md)
- [Maintainers: how releases are made](maintainers.md)
- [Security policy](../.github/SECURITY.md)

## Legal

- [Corresponding source](legal/CORRESPONDING-SOURCE.md) and [relinking](legal/RELINKING.md) for
  the LGPL components of the binary
- [MLX runtime components](legal/MLX-RUNTIME.md)
- [Trademarks](legal/TRADEMARKS.md)
