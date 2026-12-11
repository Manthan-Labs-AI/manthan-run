# Backends: llama.cpp and MLX

Manthan Run has two inference backends on Apple Silicon:

- **llama.cpp** (Metal): the default for every model. A pinned, patched build is embedded in the
  release binary. Models are GGUF files.
- **MLX**: Apple's array framework, through `mlx-lm`. Opt-in, and in this release experimental for
  one model only (Qwen3.5 9B). Models are MLX safetensors conversions.

## Choosing a backend

```sh
manthan backend                        # the status of each model and what auto runs
manthan serve qwen3.5-9b --backend mlx # one serve on MLX
manthan backend mlx                    # save MLX as your default (auto, llamacpp or mlx)
manthan backend mlx --model qwen3.5-9b # save it for one model only
MANTHAN_BACKEND=llamacpp manthan serve qwen3.5-9b
```

`--backend` takes `auto` (default), `llamacpp` or `mlx`. The first of these wins: the flag,
`MANTHAN_BACKEND`, the saved choice for the model, the saved default, then `auto`.

- `auto` runs MLX only for a model whose MLX path is **qualified** and fits the memory free now.
  Being on Apple Silicon is not enough. In this release no model is qualified, so `auto` runs
  llama.cpp for every model.
- `mlx` runs an **experimental** model on MLX and prints a warning first. It refuses a model whose
  MLX path is **unavailable**, with exit code 2 and the reason. It never falls back silently.
- `llamacpp` always runs llama.cpp.

## Status per model (this release)

| Model | llama.cpp | MLX | auto runs |
|---|---|---|---|
| Qwen3.5 9B (`qwen3.5-9b`) | supported | experimental | llama.cpp |
| Gemma 4 26B-A4B (`gemma-4-26b-a4b`) | supported | unavailable | llama.cpp |
| gpt-oss 20B (`gpt-oss-20b`) | supported | unavailable | llama.cpp |
| Qwen3.6 35B-A3B (`qwen3.6-35b-a3b`) | supported | unavailable | llama.cpp |
| Inkling 2 Mini (`inkling-2-mini`) | supported (needs about 21.5 GB free) | unavailable | llama.cpp |
| Every other catalog model | supported | unavailable | llama.cpp |

What "experimental" means for Qwen3.5 9B on MLX, from one run on an M1 Pro with 32 GB with the
0.1.0 release candidate (10 Dec 2026):

- Works: both APIs, tool calls, streaming, offline restart, and two-turn coding sessions in Claude
  Code and OpenCode, with the prompt cache reused within a session.
- Speed and memory compared with llama.cpp: not published. No comparison has been measured under
  the [benchmark methodology](../benchmarks/METHODOLOGY.md) yet.
- Not the same as llama.cpp yet: `response_format` (JSON output) is not enforced on MLX, so a request
  for raw JSON can get prose; one arithmetic check that llama.cpp passed returned a wrong answer on
  MLX (the two use different 4-bit weights); and the prompt cache keeps one entry per conversation, so
  unrelated prompts that alternate without a session do not reuse it (llama.cpp's does).
- Not tested yet: sessions of several hours and contexts near the full window.

Use llama.cpp (the default) for structured output and important work.

## What MLX downloads, and where

The first `serve --backend mlx` installs the MLX runtime. It needs a network connection and
installs nothing system-wide. The runtime itself is a download of roughly 0.1 GB and about 0.5 GB
on disk (an estimate, not a measurement); the model files come on top (about 6 GB for the Qwen3.5 9B
MLX conversion):

- a standalone CPython 3.12 build from the python-build-standalone project (astral-sh), downloaded
  from its GitHub releases (`github.com/astral-sh/python-build-standalone/releases/download/`),
  pinned by size and SHA-256, into `<data folder>/python`;
- a closed set of Python wheels (`mlx`, `mlx-metal`, `mlx-lm`, `transformers`, `huggingface_hub`
  and their dependencies) from PyPI's file host `files.pythonhosted.org`, each pinned by size and
  SHA-256, into
  `<data folder>/mlx-venv`.

The model's MLX conversion is downloaded from Hugging Face at a pinned commit, and every file is
checked against a pinned size and SHA-256 before use, into `<data folder>/models/mlx/<model>`.
After that, `--offline` works for MLX the same way it works for llama.cpp. A file that does not
match its pin is not used, and the error names it.

`manthan doctor` shows the data folder. To remove MLX completely, stop the server and delete
`<data folder>/python`, `<data folder>/mlx-venv` and `<data folder>/models/mlx`.

The licences of these downloaded components are listed in
[MLX-RUNTIME.md](../legal/MLX-RUNTIME.md). They are not part of the Manthan Run binary. All
network destinations are listed in [architecture](architecture.md#network-destinations).

## Memory

Both backends use the same memory policy. Before downloading and again before loading, the plan
checks that the smallest usable configuration fits. It refuses a model that does not fit the memory
free now ("close other apps"), or that cannot fit this Mac at all. MLX keeps its cache in 16-bit
floats and runs one request at a time. Its memory estimate is deliberately conservative until more
measurements are recorded, so MLX may refuse a model that llama.cpp starts on the same Mac.

## Prompt cache on disk (MLX)

MLX saves prompt-cache snapshots to disk, so a returning conversation skips the prompt it already
processed. The snapshots are bounded:

- at most 2 GiB in total; the least recently used conversation is removed first;
- a snapshot is not written when it would leave less than 16 GiB free on the disk, counting the
  temporary file of the write;
- writes are atomic (temporary file, then rename) and happen while the server is idle, so an
  interrupted write never pairs a cache file with the wrong conversation.

A skipped or removed snapshot only costs speed on the next turn, never correctness.
`MLX_DISK_CACHE_BYTES` and `MLX_DISK_FREE_FLOOR_BYTES` change the two limits (`0` turns one off).

## Requirements

Apple Silicon, macOS 14 or later, for both backends. MLX also needs the one-time runtime download
above.
