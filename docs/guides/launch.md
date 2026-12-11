# Cloud launcher: coding clients on your Manthan workspace

`manthan launch` starts Claude Code or OpenCode in the current folder, pointed at the models of the
Manthan workspace this Mac is connected to. It configures the client through its environment for
that one run and writes no configuration file.

**Scope in this release.** The launcher uses Manthan Cloud only. It does not start or use a locally
served model; for local models use the manual [Claude Code](clients/claude-code.md) or
[OpenCode](clients/opencode.md) setup. Recorded on the published 0.1.2 binary (11 Dec 2026):
`manthan launch claude` and `manthan launch opencode` (OpenCode 1.19.6) each answered a prompt on a
hosted workspace model, on a freshly set up Mac; the model listing and `--config` paths on an
existing connected Mac; and the refusal when no connection is saved. These are short checks, not
long coding sessions.

## Start a session

Install the coding client yourself, connect the Mac once ([connected mode](connected-mode.md)),
then start the client from your project folder:

```sh
manthan connect                 # once: install code or workspace key
manthan launch claude           # Claude Code
manthan launch opencode         # OpenCode
manthan launch                  # in a terminal: asks which client
```

The client runs in the current folder with your terminal. Ctrl+C belongs to the client while it
runs, and `manthan launch` exits with the client's exit code.

Without a saved connection, `manthan launch` in a terminal runs the `manthan connect` flow first;
a saved choice of local mode stays as it was, so `manthan run` behaves as before. Without a terminal
(scripts, CI) it refuses: "No Manthan connection is saved on this computer. Run
`manthan connect --code <install code>` first".

If the client is not installed, the launcher prints the client's official install command and
exits with code 127. It installs nothing.

## Models and charges

The launcher lists the models your workspace key can use (the workspace's `GET /v1/models`) and
labels each one:

| Label | Meaning |
|---|---|
| included in your plan | A hosted model included in your plan |
| your organization's machines | Runs on machines of your organization |
| your organization's provider key | Uses your organization's own provider key |
| pay-as-you-go (charged per use) | A hosted model charged per use |

A pay-as-you-go model is never chosen without an explicit act:

- In the menu (terminal), the default model is never pay-as-you-go. Picking a pay-as-you-go model
  when you have a plan asks for confirmation.
- With `--model <id>`, a pay-as-you-go model asks for confirmation in a terminal; without a
  terminal it is refused unless you add `--yes`.
- Without a terminal and without `--model`, the launcher takes the default (your plan's default,
  else a model of your organization's machines, else your provider key). When every model is
  pay-as-you-go it refuses and lists them, so you choose with `--model <id> --yes`.

`--yes` can accept a chargeable model. Do not add it to scripts casually.

Use the model id your workspace lists (`--model` also accepts the `manthan/` prefix). Local catalog
ids work only when your workspace offers them.

## Options

```
manthan launch [claude|opencode] [--model <id>] [--yes] [--config] [--debug] [-- <client args>]
```

| Option | Effect |
|---|---|
| `claude` (or `claude-code`), `opencode` | The client. Without it, a terminal shows a menu; a script must name it |
| `--model <id>`, `-m <id>`, `--model=<id>` | Start with this workspace model |
| `--yes`, `-y` | Accept a pay-as-you-go model without the confirmation |
| `--config` | OpenCode only: print the OpenCode configuration and exit (0) without starting anything. It reads the key from the `MANTHAN_API_KEY` variable, so the printed text holds no key. Nothing is written |
| `--debug` | Print the client path, its arguments and the variables set for it, with the key replaced by `<hidden>` |
| `-- <client args>` | Everything after `--` goes to the client unchanged |

The launcher never takes a key on the command line: `--api-key`, `--token`, `--key` and `-k` are
refused.

## What the client gets

- **Claude Code**: the `ANTHROPIC_*` variables point at the workspace's Anthropic-compatible API
  with the saved key as the bearer token and the chosen model in every model slot;
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS` carries the model's context window when the workspace reports
  it. Settings in your own Claude Code files that would route the session elsewhere are overridden
  for this run only; the files are not changed.
- **OpenCode**: the configuration in `OPENCODE_CONFIG_CONTENT` (provider `manthan`, every model the
  key can use, the chosen model as the start) and the key in `MANTHAN_API_KEY`, both only in the
  client's environment. With no client arguments, OpenCode 2 is started with `--standalone` and
  OpenCode 1 with `--model manthan/<id>`.

The key is set only in the client's environment: never in its arguments, never printed. The
launcher sends the key only to the Manthan API host built into the binary, over HTTPS, with no
redirects. The client tools have their own network and telemetry behaviour.

## Exit codes

| Code | Meaning |
|---|---|
| the client's code | The client ran; its exit code is passed through |
| 0 | `--config` printed the configuration |
| 1 | You cancelled a menu or a confirmation; nothing was started |
| 2 | A usage error (unknown argument, missing client name in a script, no saved connection in a script, a pay-as-you-go model without `--yes`) |
| 69 | Manthan could not be reached to list the models |
| 77 | Manthan did not accept the saved key: run `manthan connect` with a new install code or key |
| 127 | The client is not installed, or could not be started |
