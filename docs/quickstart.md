# Quick start: your first local inference request

You need an Apple Silicon Mac running macOS 14 or later, with enough free memory and disk for the
model you choose. Install `manthan` from the signed release first ([installation](install.md)):

```sh
brew install minisign
curl -fsSL https://github.com/Manthan-Labs-AI/manthan-run/raw/v0.1.20/install.sh -o manthan-install.sh
sh manthan-install.sh --version 0.1.20
manthan --version
```

## 1. Choose a model

```sh
manthan models
```

The list shows the models that fit this Mac, with each model's licence and a fit verdict for the
memory free now. A fit verdict is not a performance promise. `manthan models --all` also lists the
models that do not fit. The [hardware and model guide](guides/hardware-and-models.md) shows what
each model has been tested with.

## 2. Start the server

```sh
manthan serve qwen3.5-4b
```

If the model is not on disk yet, `serve` downloads it from Hugging Face after you accept its
licence, and checks its size and SHA-256. It then picks a context size that fits, starts the engine
and listens on `http://127.0.0.1:11500` (loopback only). It prints the endpoints and ready-made
settings for Claude Code and OpenCode. Keep this terminal open. To download without serving, use
`manthan pull qwen3.5-4b`.

Only one `manthan serve` runs at a time. `manthan ps` in another terminal shows the running server.

## 3. Make a request

In another terminal:

```sh
curl http://127.0.0.1:11500/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":true}'
```

You get a streamed Chat Completions response (server-sent events ending with `data: [DONE]`). The
text depends on the model. The same server answers Anthropic Messages requests on
`/v1/messages`; see [API compatibility](reference/api-compatibility.md).

## 4. Serve offline

Stop the server with Ctrl+C, then:

```sh
manthan serve qwen3.5-4b --offline
```

`--offline` (or `MANTHAN_OFFLINE=1`) refuses every download. If the model is not on disk, it says
so; pull it while online first.

Next: [Claude Code](guides/clients/claude-code.md), [OpenCode](guides/clients/opencode.md), or
the [CLI reference](reference/cli.md).
