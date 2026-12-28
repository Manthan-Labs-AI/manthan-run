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

The launcher lists the models your workspace key can use (the workspace's `GET /v1/models`), grouped
by how they are paid for:

| Section | Meaning |
|---|---|
| Included in your plan | A hosted model included in your plan |
| Your machines | Runs on machines of your workspace |
| Your provider key | Uses your workspace's own provider key |
| Pay as you go | A hosted model charged per use, from your balance |

A pay-as-you-go model is never chosen without an explicit act:

- In the menu (terminal), the default model is never pay-as-you-go. Picking a pay-as-you-go model
  when you have a plan asks for confirmation: you press the letter shown.
- With `--model <id>`, a pay-as-you-go model asks for confirmation in a terminal; without a
  terminal it is refused unless you add `--yes`.
- Without a terminal and without `--model`, the launcher takes the default (your plan's default,
  else a model on your workspace's machines, else your provider key). When every model is
  pay-as-you-go it refuses and lists them, so you choose with `--model <id> --yes`.

### The model menu

Each model is one line with its context and its prices per 1M tokens. A model that comes in more than
one way says how many options it has. Press Right to open them, cheapest first for the example below; Left or Esc closes them.

| Column | Meaning |
|---|---|
| Name | "Standard" is the model's ordinary ID. "Fast" means at least 100 output tokens per second and at least 1.5 times the speed of Standard, in the same kind of test. It is about output speed, not the wait before the first word. An option without a comparable test shows its measured speed and no word. "India only" means the request runs only there: if India is unavailable, the request stops and is not sent to another country |
| Speed | The measured output speed. The details give the date of the test and whether reasoning was on or off. It is a benchmark, not a guarantee |
| Context | The largest context you can use with that option |
| 100 example coding requests | An estimate at that option's prices. Each request uses 7K new input, 61K cached input and 1K output tokens. It is not a bundle: you pay for the tokens you use, at the prices per 1M tokens shown in the details. This estimate assumes 1,000 output tokens per request. With reasoning on, extra tokens can increase the cost and change which option is cheapest. |

Each option is one finished choice with its own model ID, shown in the details: there is nothing to
combine. At most four are listed; "All options" shows the rest, and a search covers all of them. When you
have a plan, each option that the plan does not cover is a separate line under "Pay as you go".

A model ID that is fixed to one revision is not listed. Search for its number or ID, or name it with
`--model`; it is never replaced by the model it belongs to.

Enter starts the highlighted model or option, and nothing else is ever started in its place. When none of the
models is your default (no plan, machine or provider key), Enter only asks whether to start the
highlighted model, with its ID and how it is paid for. After you have moved with the arrow, page, Home
or End keys, one Enter starts it. Once you have typed anything, a search or a row's number, Enter asks
again before a pay-as-you-go model starts. Models your plan covers start on Enter as before.

Every question about starting a pay-as-you-go model shows a letter; press that letter to start it.
The letter is new each time. Enter does nothing while the question is open, and any other key closes
it. In a terminal that does not mark pasted text, a slowly arriving paste looks like typing: that it
hits the letter by accident is very unlikely, not impossible. What comes in the same burst as your
answer is dropped, so the rest of a paste is not typed into the coding tool.

The lines below the list show the exact model ID of the highlighted row. A model that cannot be used
now (still starting, not in your plan) can be highlighted to read why, but not started; `--model`
refuses it with the same reason. Right before the start the launcher reads your model list once
more: if the model you chose is gone, not usable or paid for another way, or the list cannot be read,
nothing is started. A row's number followed by Enter also works, with the same question. All keys:
[CLI reference](../reference/cli.md#launch).

A terminal that cannot draw the menu (`TERM=dumb`, or a window narrower than 40 columns or shorter
than 12 lines) gets a numbered list with every option and its model ID. With `NO_COLOR` set, the
menu uses no colour codes.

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

With `claude -p`, Claude Code 2.1.358 prints a notice that `CLAUDE_CODE_DISABLE_1M_CONTEXT` is set but its
200K limit is not enforced for an `anthropic.manthan...` model. It is harmless: the launcher sets that variable so
that Claude Code does not change a saved `opus` model to `opus[1m]` in your settings, and the context size comes
from the model you chose.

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
