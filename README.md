# manthan-run

manthan-run runs open-weight language models on Apple Silicon Macs and serves them to your own
tools through an OpenAI-compatible and an Anthropic-compatible API on `127.0.0.1`. It drives a
pinned, patched build of [llama.cpp](https://github.com/ggml-org/llama.cpp) that is embedded in
the release binary, picks a model build and context size that fit the machine, and keeps the
prompt cache warm between requests.

- **No account, works offline.** Local mode needs no sign-in. After a model is downloaded,
  `manthan serve --offline` runs with no network at all.
- **No telemetry.** In local mode the only outbound connections are the model download from
  Hugging Face (`manthan pull`, or the first `manthan serve` of a model) and the release check you
  start yourself with `manthan update`. Nothing else is contacted and nothing is reported anywhere.
- **Pinned and verified.** Every catalog model is a pinned GGUF revision whose SHA-256 is checked
  after download. Release binaries are signed with minisign.

**Status: release candidate.** No public release has been published yet, so `install.sh` and
`manthan update` have nothing to install until the first signed release. Building from source
works today. Linux, Windows and Intel Macs are not supported.

## Quick start

### 1. Install

From a release (once the first signed release is published):

```sh
brew install minisign      # once: install.sh checks the release signature with it
sh install.sh              # installs into ~/.local/bin; --prefix <dir> chooses another folder
```

`install.sh` is in the root of this repository. It verifies the signed release manifest, then the
size and SHA-256 of the binary, checks that the binary starts, and only then moves it into place.
It never uses sudo. See [docs/install.md](docs/install.md).

From source (works now): see [docs/build.md](docs/build.md). A plain `bun run build` gives a CLI
without the engine; the build page lists the extra commands that build llama.cpp from upstream and
embed it, exactly as the release workflow does. Then `./dist/manthan install` copies the binary to
`~/.local/bin/manthan` and prints the `PATH` line to add if that folder is not on your `PATH`; the
commands below assume `manthan` is on your `PATH`.

### 2. Pick and download a model

```sh
manthan models             # models that fit this Mac, with each model's licence
manthan pull qwen3.5-4b    # 2.7 GB; asks you to accept the model licence, then checks the SHA-256
```

### 3. Serve it

```sh
manthan serve qwen3.5-4b   # loads the model and serves http://127.0.0.1:11500
manthan ps                 # in another terminal: what is running
```

### 4. Call it

```sh
curl http://127.0.0.1:11500/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}]}'
```

(This `curl` line was not part of the recorded release-candidate run. The route is covered by the
automated tests and was exercised by both coding clients below.)

## Coding clients

What has been checked, on an M1 Pro Mac with 32 GB (real two-turn coding sessions: create a file, run
a command, check the resulting program):

| Model | 0.1.0 release candidate (10 Dec 2026) | Earlier release candidates (7-9 Dec 2026) |
|---|---|---|
| Qwen3.5 9B | API checks, Claude Code and OpenCode pass (llama.cpp); on MLX both clients pass, with the limits in [backends](docs/backends.md) | passed |
| gpt-oss 20B | API checks and reasoning pass; Claude Code first turn passes; the second turn and OpenCode did not run because other apps left too little free memory | passed both clients |
| Gemma 4 26B-A4B | API checks pass (no separate reasoning output, as before); clients not re-run (free memory) | passed both clients |
| Qwen3.6 35B-A3B | not re-run | passed both clients |
| Inkling 2 Mini | not re-run | API checks and OpenCode passed; Claude Code did not finish within the test's time limit |
| Qwen3.5 4B | not re-run | passed both clients (7 Dec) |

Large models need free memory: with other apps open, `manthan` lowers the context or refuses to
start rather than slow the Mac down, and says so. Small models are noticeably weaker at tool use than
large hosted models: expect more malformed or repeated tool calls and more turns where the model
describes an action instead of taking it.

Claude Code ([full page](docs/clients/claude-code.md)):

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:11500
export ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_API_KEY=""
export ANTHROPIC_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_OPUS_MODEL=qwen3.5-4b \
       ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3.5-4b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.5-4b \
       ANTHROPIC_SMALL_FAST_MODEL=qwen3.5-4b
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

OpenCode ([full page](docs/clients/opencode.md)), `opencode.json` in your project:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "manthan-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "manthan-run (local)",
      "options": { "baseURL": "http://127.0.0.1:11500/v1", "apiKey": "local", "includeUsage": true },
      "models": { "qwen3.5-4b": { "name": "qwen3.5-4b" } }
    }
  },
  "model": "manthan-local/qwen3.5-4b"
}
```

Routes, request fields and known gaps: [docs/api-compatibility.md](docs/api-compatibility.md).

## Backends

llama.cpp runs every model by default. MLX is an opt-in second backend: in this release it is
experimental for Qwen3.5 9B (`manthan serve qwen3.5-9b --backend mlx`) and unavailable for the other
models. `manthan backend` shows the status of each model. MLX downloads its own pinned runtime the
first time. See [docs/backends.md](docs/backends.md).

## Updates

`manthan update` runs only when you start it. It downloads the signed release manifest of the
latest public release, verifies the signature with the public key built into your binary, refuses
anything that is not newer than what is installed, checks the new binary starts, and keeps the
previous one: `manthan update --rollback` puts it back. `manthan update --check` only reports.
Nothing updates in the background.

## Uninstall

```sh
rm -f ~/.local/bin/manthan ~/.local/bin/manthan.previous   # or the folder you gave install.sh --prefix
rm -rf ~/.manthan                                          # models and settings; ~/.infer-pool on older installs
```

## Where state lives

- New installs keep models, settings and logs in `~/.manthan`.
- A Mac that already has `~/.infer-pool` from an earlier build keeps using it. Nothing is moved.
- `MANTHAN_HOME=/absolute/path` chooses another folder.
- `manthan doctor` shows which folder is in use and why.
- `manthan migrate` moves an existing `~/.infer-pool` to `~/.manthan` when you ask: without
  `--yes` it only prints the plan, and `--undo --yes` reverses it.

## Not supported in this release

- Linux, Windows, Intel Macs and GPU servers.
- Calls from a web page: the server refuses CORS preflight requests, so a browser cannot call the
  completion routes. Call it from a program.
- A client that stays connected but stops reading its stream is not detected; only a disconnect
  cancels the request.
- Local mode does not include the reliability layer that Manthan's connected service runs for
  coding agents (loop interruption, server-side compaction, server tools such as web search).
  When the context fills, the request fails with a context-length error and your client compacts.
- More than one `manthan serve` at a time: a second one is refused with a message naming the
  running one (its port and pid). Stop it, then start again.

## Local or connected

The first `manthan run` in a terminal asks once:

```
  › Run locally            Nothing leaves this Mac. No account needed.
    Connect to Manthan     Use this Mac with your Manthan workspace.
```

and remembers the answer. Local needs no account. Connected links the Mac to a Manthan workspace;
`manthan run` then takes requests from that workspace. The same binary does both, whichever way it
was installed.

```sh
manthan connect --code <install code>   # from the Manthan console; single use, expires quickly
manthan status                          # mode, workspace, where the key is kept
manthan mode local                      # switch back to local; the connection is kept
manthan mode connected
manthan disconnect                      # remove the key from this Mac; models stay
manthan setup                           # ask the first question again
```

The key is stored in the macOS Keychain, never shown, and never passed on a command line.
Scripts and servers never get a question: they run locally, or connect without one when
`MANTHAN_INSTALL_CODE` (or `MANTHAN_API_HOST`, `MANTHAN_ENTERPRISE_ID` and `MANTHAN_API_KEY`) is set;
`install.sh` accepts the same variable. A connected run never turns into a local one: if Manthan
refuses the key it stops (exit 77). Updates always come from the signed releases.

## Documentation

- [docs/install.md](docs/install.md): install, verify, update, uninstall, data folder, troubleshooting
- [docs/hardware-and-models.md](docs/hardware-and-models.md): supported Macs, models, licences, memory fit
- [docs/backends.md](docs/backends.md): llama.cpp and MLX, what `auto` runs, the MLX runtime download
- [docs/api-compatibility.md](docs/api-compatibility.md): local API routes and known gaps
- [docs/clients/claude-code.md](docs/clients/claude-code.md) and [docs/clients/opencode.md](docs/clients/opencode.md): tested client setups
- [docs/architecture.md](docs/architecture.md): how the pieces fit together
- [docs/build.md](docs/build.md): building the CLI and the engine from source
- [docs/benchmarks/METHODOLOGY.md](docs/benchmarks/METHODOLOGY.md): how performance is measured (no numbers published yet)
- [docs/research/CONTRIBUTING-RESEARCH.md](docs/research/CONTRIBUTING-RESEARCH.md): rules for performance research
- [RELEASE-CHECKLIST.md](RELEASE-CHECKLIST.md): release gates, for maintainers

## Contributing, security, licence

Read [CONTRIBUTING.md](CONTRIBUTING.md) first (DCO sign-off, tests, scanners). Report a
vulnerability privately as described in [SECURITY.md](SECURITY.md).

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); `manthan licenses` prints the notices built into
the binary. The optional MLX runtime is downloaded separately; its components and licences are
listed in [docs/legal/MLX-RUNTIME.md](docs/legal/MLX-RUNTIME.md). The llama.cpp patches in `patches/llama.cpp/` are additionally offered under the MIT
License so that they can be sent upstream. "Manthan" and the Manthan logo are trademarks and are
not licensed with the code; see [TRADEMARKS.md](TRADEMARKS.md).
