# CLI reference

This page lists every command and flag the `manthan` binary of this repository accepts, as parsed
by `parseCli` in `scripts/manthan-node.ts` (and `parseLaunchArgs` in `scripts/manthan-launch.ts`
for `manthan launch`). `manthan help` prints the short form. It was written by hand from the
0.1.24 source.

```
manthan <command> [model] [flags]
```

The parser accepts every flag after any command, but each flag only has an effect where this page
lists it. An unknown command or flag stops with exit code 2 and `Run manthan help for commands and
flags.` A bare `manthan` in a terminal, before a local or connected choice is saved, starts the
first-run choice and then `manthan run`; everywhere else it prints help.

## Commands

| Command | Aliases | What it does |
|---|---|---|
| [`serve [model]`](#serve) | | Local mode: serve a model on this Mac (same as `run --local`) |
| [`run [model]`](#run) | `start` | Run in the saved mode: local, or connected to a Manthan workspace |
| [`pull <model>`](#pull-and-rm) | | Download a catalog model (pinned revision, SHA-256 checked) |
| [`rm <model>`](#pull-and-rm) | `remove` | Delete a downloaded model, its prompt-cache folder and its MLX files |
| `ps` | | Show the running local server |
| [`models`](#models) | `list-models` | Models that fit this Mac, with licences and backend status |
| [`backend [auto\|mlx\|llamacpp]`](#backend) | | Show or save the inference backend |
| [`status`](#status) | | Mode, workspace, where the key is kept, version, then the local server |
| `setup` | | Ask the local or connected question again (terminal only; exit 2 otherwise) |
| [`connect`](#connect) | | Connect this Mac to a Manthan workspace |
| `disconnect` | | Remove the saved key and switch to local mode; models and settings stay |
| `mode local\|connected` | | Switch the saved mode; `connected` needs a saved connection (exit 2 otherwise) |
| [`launch [claude\|opencode]`](#launch) | | Start Claude Code or OpenCode on your Manthan workspace's models |
| [`configure`](#configure) | `config` | Older connected-mode setup; prefer `connect` |
| [`update`](#update) | `upgrade` | Install a newer signed release, check for one, or roll back |
| [`migrate`](#migrate) | | Move the data folder from `~/.infer-pool` to `~/.manthan` |
| `install` | | Copy this binary to `~/.local/bin/manthan` and print the `PATH` line to add |
| `doctor` | | Support report as JSON: chip, memory, macOS, data folder and why, model-fit facts. In connected mode it also asks the workspace; `--local` keeps it on this Mac |
| `licenses` | `--licenses` | Print the third-party notices and licence texts built into this binary |
| `version` | `--version`, `-V` | Print `manthan <version> (<sha256 prefix>) built <time> [<commit>] channel=public` |
| `help` | `--help`, `-h` | Print the help. `-h` or `--help` after any command does the same |

Parsed but not for users: `manthan connect claude` and `manthan workers-mcp` belong to Manthan's
commercial build. This build refuses them with "Connecting a coding client through a Manthan
account is not part of this build."

## serve

```
manthan serve [model] [flags]
```

Starts the local server on `http://127.0.0.1:11500` with the model (downloading it first, after the
licence prompt, if it is not on disk). One `serve` runs at a time. When the model is ready it prints
the endpoints and the Claude Code and OpenCode setups. Stop with Ctrl+C.

| Flag | Effect |
|---|---|
| `--model <id>`, `-m <id>` | The model, instead of the positional `[model]` |
| `--quant <q>` | A specific build, for example `Q4_K_M` (quote a name with a space: `--quant 'QAT Q4_0'`) |
| `--ctx <n>`, `--context <n>` | Context tokens. Default: the largest that fits. A typed context is never lowered; it is refused if it does not fit |
| `--max-output <n>`, `--max-tokens <n>` | Maximum generated tokens (at least 256) |
| `--offline` | No download of any kind; the model must already be on disk. Also `MANTHAN_OFFLINE=1` |
| `--port <n>` | Port, 1-65535 (default 11500) |
| `--host <addr>` | Address to bind (default `127.0.0.1`). A non-loopback address needs `--allow-remote` |
| `--allow-remote` | Accept other machines. Every request must then carry the key in `<data folder>/local-api-key` |
| `--cors-origin <origin>` | Let a web page at this origin make simple requests (repeatable). Preflight requests are still refused |
| `--allow-tight-memory` | Advanced: start a model the memory estimate refuses, with a smaller safety margin (never past the hard limits). The Mac may slow down or swap |
| `--backend <b>` | `auto` (default), `llamacpp` or `mlx`. Also `MANTHAN_BACKEND`, or a default saved with `manthan backend`. See [backends](../concepts/backends.md) |
| `--yes`, `-y` | Accept the licence prompt and the recommended context and output (for scripts) |
| `--debug`, `--debug-session` | Save each engine call in `./manthan-debug/<job-id>/` |
| `--verbose`, `-v` | Detailed logs (also `MANTHAN_VERBOSE=1`) |

## run

```
manthan run [model] [flags]
```

Runs in the saved mode. The first `run` in a terminal with nothing saved asks local or connected
([connected mode](../guides/connected-mode.md)). In local mode it behaves exactly like `serve` and
takes the same flags. In connected mode it registers this Mac with the workspace and takes its
requests; it never falls back to local mode (exit 77 when the key is refused).

| Flag | Effect |
|---|---|
| `--local` | Local mode for this run, whatever is saved |
| `--connected` | Connected mode for this run; an error when no connection is saved |
| `--model`, `--ctx`, `--max-output`, `--offline`, `--backend`, `--yes`, `--debug`, `--verbose` | As for `serve` |
| `--port`, `--host`, `--allow-remote`, `--cors-origin`, `--quant`, `--allow-tight-memory` | Local mode only, as for `serve` |
| `--no-share` | Connected mode: keep this Mac private to you (default: shared with your workspace) |
| `--sidecar` | Connected mode only: start the helper sidecar process. Ignored in local mode |

Parsed but not for users (connected mode, Manthan development only): `--runtime <mlx|llamacpp>`
(an older runtime switch; `mlx` is refused unless an internal switch is on), `--research` and
`--research-llama <path to llama-server>` (run a development engine build). Use `--backend` to
choose the backend.

## pull and rm

```
manthan pull <model> [--quant <q>] [--yes] [--offline]
manthan rm <model> [--quant <q>]
```

`pull` downloads the pinned GGUF from Hugging Face, resumes a partial file, asks you to accept the
model licence (`--yes` accepts it), and checks the size and SHA-256. Without `--quant` it never
picks a build the memory plan says this Mac cannot run. Ctrl+C keeps the partial file (exit 130;
143 on SIGTERM); the same command resumes it. `pull --offline` refuses to download.

`rm` deletes the downloaded build (all builds of the model without `--quant`), its prompt-cache
folder and its MLX files. It refuses to delete the model that is being served.

## models

```
manthan models [--all] [--backend <b>] [--local]
```

The catalog for this Mac: fit verdict for the memory free now, licence, size, and the backend
each model would run on. `--all` adds the models that do not fit and the ones not offered in this
build. In connected mode the list also comes from the workspace; `--local` keeps it on this Mac.

## backend

```
manthan backend                          # status per model and what auto runs
manthan backend <auto|mlx|llamacpp>      # save a default
manthan backend <auto|mlx|llamacpp> --model <id>   # save it for one model
manthan backend --model <id>             # status as seen for one model
```

The order that decides the backend: `--backend`, `MANTHAN_BACKEND`, the saved choice for the
model, the saved default, then `auto`. See [backends](../concepts/backends.md).

## status

```
manthan status [--check]
```

Mode, saved mode, workspace, where the key is stored (`keychain`, `file`, `missing` or `none`),
version and update channel, then the same output as `manthan ps`. `--check` also asks Manthan
whether the saved key is accepted (`ok`, `refused` or `unreachable`), after `manthan mode local` too.
Without `--check`, or with no saved connection, it contacts nobody.

## connect

```
manthan connect [--code <install code>] [--key-stdin] [--enterprise-id <id>]
```

| Flag | Effect |
|---|---|
| `--code <code>` | Redeem a single-use install code from the Manthan console (also `MANTHAN_INSTALL_CODE`) |
| `--key-stdin`, `--api-key-stdin` | Read a workspace key from standard input |
| `--enterprise-id <id>`, `--org <id>`, `-o <id>` | The workspace id; needed with a key (also `MANTHAN_ENTERPRISE_ID`) |
| `--yes`, `-y` | Never prompt (as in a script) |

Without a flag, a terminal is asked for the Workspace ID (when none is saved) and then the
install code or key, hidden. `MANTHAN_API_KEY` with `MANTHAN_ENTERPRISE_ID` connects without
prompts. The key is checked before it is saved to the Keychain. Exit codes: 0 connected, 2 nothing
given or no workspace id, 69 unreachable, 77 refused. A release build sends the credential only to
the Manthan API host built into it; `--api <host>` (`-a`, `--base-url`) and `MANTHAN_API_HOST`
cannot point it anywhere else. Details: [connected mode](../guides/connected-mode.md).

## launch

```
manthan launch [claude|opencode] [--model <id>] [--yes] [--config] [--debug] [-- <client args>]
```

Cloud models of your connected workspace only; it does not use a local server in this release.
`claude-code` is accepted for `claude`; `-m`, `--model=<id>` and `-y` work as usual. `--config`
(OpenCode only) prints the configuration and exits. A key on the command line (`--api-key`,
`--token`, `--key`, `-k`) is refused. Exit codes: the client's own, 1 cancelled, 2 usage,
69 unreachable, 77 key refused, 127 client missing. Details: [cloud launcher](../guides/launch.md).

Without `--model`, a terminal shows the [model menu](../guides/launch.md#the-model-menu). Its keys:

| Key | Effect |
|---|---|
| Up, Down, PageUp, PageDown, Home, End | Move |
| Right, Left | Open the highlighted model's options, cheapest first for the menu's example, or close them |
| Enter | Start the highlighted row. Enter only asks, and the letter shown on screen starts it, when you have no default model and have not moved yet, or when you have typed anything and the row is pay-as-you-go. A row that cannot be used shows its reason instead |
| Letters | Search by name, model ID, maker or option |
| A row's number | Move to that row. Other digits (`5.3`, `1214`) search |
| Esc | Close the options, clear the search, then cancel |
| `q` on an empty search, Ctrl+C | Cancel (`q` waits a moment, so you can still type `qwen`) |

## configure

```
manthan configure [--enterprise-id <id>] [--api <host>] [--api-key <key> | --key-stdin]
```

The older connected-mode setup. In a terminal it asks for the Workspace ID, the API host and the
key (hidden; Enter keeps a saved key). Without a terminal it takes them from the flags or from
`MANTHAN_ENTERPRISE_ID`, `MANTHAN_API_HOST` and `MANTHAN_API_KEY`. It saves them without checking
the key, and `--api-key` (`-k`, `--token`) puts the key in your shell history. Prefer
`manthan connect`, which checks the key first and never takes it as an argument. A release build
uses only its built-in API host when it connects.

## update

```
manthan update            # install a newer signed release
manthan update --check    # report whether one is available; download nothing
manthan update --rollback # put the previous binary back
```

Only when you run it. It verifies the signed release manifest with the keys built into the binary,
refuses anything not newer than what is installed, checks the new binary starts and keeps the
previous one as `<binary>.previous`. A connected Mac that cannot reach GitHub fetches the same signed
files from the workspace mirror. `--connected` is refused: this build updates only from the public
releases. See [install](../install.md#update).

## migrate

```
manthan migrate [--yes] [--undo]
```

Without `--yes` it prints the plan only. `--yes` renames `~/.infer-pool` to `~/.manthan` (same disk,
no copy) and leaves a link; `--undo --yes` reverses it. It refuses while Manthan is running, across
disks, or when `~/.manthan` already holds something else. See [install](../install.md#data-folder).

## Parsed and ignored

`--write-policy`, `--uninstall`, `--status` and `--doctor` are accepted by the parser for older
scripts and have no effect. Use the `status` and `doctor` commands.

## Environment variables

| Variable | Effect |
|---|---|
| `MANTHAN_HOME` | Data folder (absolute path) instead of `~/.manthan` |
| `MANTHAN_OFFLINE=1` | Same as `--offline` |
| `MANTHAN_BACKEND` | `auto`, `llamacpp` or `mlx` |
| `MANTHAN_VERBOSE=1` | Same as `--verbose` |
| `MANTHAN_ASSUME_YES=1`, `CI` | Never prompt, as in a script |
| `MANTHAN_INSTALL_CODE` | Install code for `connect`, `install.sh` and the first `run` |
| `MANTHAN_API_KEY`, `MANTHAN_ENTERPRISE_ID` | Workspace key and id for `connect` and the first `run` |
| `SLOT_CACHE_MAX_GB` | Cap of the prompt-cache folder (`0` keeps everything); see [install](../install.md#data-folder) |
| `MLX_DISK_CACHE_BYTES`, `MLX_DISK_FREE_FLOOR_BYTES` | MLX prompt-cache limits; see [backends](../concepts/backends.md#prompt-cache-on-disk-mlx) |
| `LLAMA_SERVER_BIN` | Source builds only: the engine to use when none is embedded ([build](../build.md)) |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | An error (the message starts with `[manthan]` and names the next step) |
| 2 | Usage error: unknown command, flag or value; a command that needs a terminal or a saved connection |
| 69 | The Manthan API could not be reached (`connect`, `launch`) |
| 77 | Manthan refused the key or install code (`connect`, connected `run`, `launch`) |
| 127 | `launch`: the client is not installed |
| 130, 143 | A download was interrupted with Ctrl+C or SIGTERM; the partial file is kept |
