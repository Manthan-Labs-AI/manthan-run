# Local or connected

Manthan Run is one executable for both modes. Local inference needs no account and contacts no
Manthan service. Connected mode links the Mac to a Manthan workspace: `manthan run` then registers
the Mac with that workspace and takes requests from it, so you can use it from other computers and
share it with your team. Step by step: [remote inference quick start](remote-inference.md).

## Choosing

`manthan serve` is always local. A bare `manthan` (or the first `manthan run`) in a terminal,
before any choice is saved, asks once and remembers the answer:

```
  › Run locally               Nothing leaves this Mac. No account needed.
    Connect to Manthan Cloud  Use this Mac with your Manthan workspace.
```

That is the app's own screen. Its "Nothing leaves this Mac" means only that serving a model locally sends
nothing to Manthan. Model downloads, updates and a coding tool you connect still use the network
([network destinations](../concepts/architecture.md#network-destinations)).

```sh
manthan setup                # ask again
manthan mode local           # run locally; a saved connection is kept
manthan mode connected       # back to the workspace (refused, exit 2, without a saved connection)
manthan run --local          # local for this run only
manthan run --connected      # connected for this run only; an error when nothing is saved
```

Scripts and servers never get a question. They run locally unless one of these is set in the
environment, which connects on the first `manthan run` without a question:

- `MANTHAN_INSTALL_CODE` (a single-use install code), or
- `MANTHAN_API_KEY` and `MANTHAN_ENTERPRISE_ID` (a workspace key and the workspace id).

`install.sh` accepts `MANTHAN_INSTALL_CODE` too and runs `manthan connect` after installing.

## Connect a workspace

```sh
manthan connect
```

In a terminal, `manthan connect` asks for the Organisation ID (when none is saved), then for an
install code or workspace key, typed hidden. Create either in the Manthan console. With an install
code the workspace comes from the code.

Other ways, in the order `connect` looks for a credential:

```sh
manthan connect --code <install code>                         # single use, expires quickly
manthan connect --key-stdin --enterprise-id <id> < key-file   # a key on stdin, never on the command line
MANTHAN_API_KEY=... MANTHAN_ENTERPRISE_ID=... manthan connect # unattended installs
```

`MANTHAN_INSTALL_CODE` works like `--code`. `--key-stdin` needs the workspace id
(`--enterprise-id` or `MANTHAN_ENTERPRISE_ID`); without it `connect` stops with "The workspace id is
missing". Treat install codes and keys as secrets.

The key is checked with Manthan before anything is saved. Then it is stored in the macOS Keychain
(or a file readable by you only, mode 0600, where there is no Keychain), and the mode is set to
connected. An older settings file that holds the key in plain text keeps working; the key moves into
the Keychain the next time a connected `manthan run` starts.

| Exit code | Meaning |
|---|---|
| 0 | Connected and saved |
| 2 | No install code or key was given, or the workspace id is missing |
| 69 | The Manthan API could not be reached. Nothing was saved |
| 77 | Manthan refused the install code or key. Nothing was saved |

A release build sends the credential only to the Manthan API host built into the binary, over
HTTPS, with no redirects; any other address is refused before a request is made.

`manthan configure` (alias `config`) is the older setup command: it asks for the organisation id,
the API host and the key, and writes them without checking the key first. It also accepts the key
as a command-line argument (`--api-key`), which shell history keeps. Prefer `manthan connect`. See
the [CLI reference](../reference/cli.md#configure).

## Running connected

```sh
manthan run                       # register this Mac with the workspace and take its requests
manthan run qwen3.5-9b --no-share # keep this Mac private to you
```

- By default a connected Mac is shared with your workspace: members whose role allows chat use it
  with their own keys, and it processes their prompts. `--no-share` keeps it private to you.
- At start, `manthan run` prints whether the Mac is shared or private and the address to call it
  from another computer (the API base URL `https://api.manthanlabs.io/v1`, model `<id>@byoc`).
- A connected run never turns into a local one. If Manthan cannot be reached or refuses the key, it
  stops (exit 77 for a refused key).
- `--model`, `--ctx`, `--max-output`, `--sidecar` (an optional helper process) and `--debug` apply
  to a connected run; see the [CLI reference](../reference/cli.md#run).
- With a saved connection, `manthan models` and `manthan doctor` also ask the workspace, after
  `manthan mode local` too (add `--local` to keep them on this Mac).

## Inspect or disconnect

```sh
manthan status            # mode, workspace, where the key is kept, version, then the local server
manthan status --check    # also asks Manthan whether the saved key is accepted
manthan disconnect        # remove the key from this Mac and switch to local; models and settings stay
```

`manthan disconnect` works on this Mac only: the key keeps working until you revoke it under API
keys in the Manthan console. Revoking a key there also disconnects any Mac that is using it.

## Updates on a connected Mac

`manthan update` installs signed public releases only, exactly as on a local Mac. When GitHub
cannot be reached, a connected Mac fetches the same signed files from the workspace's mirror; that
request carries the workspace key, and the files are verified the same way. Being connected never
changes which releases are accepted.

## What is on record

On 11 Dec 2026 an existing connected Mac with an older Manthan install ran `manthan update --check`
and `manthan update`, received the signed public 0.1.2 binary, and `manthan status --check` then
showed it connected to the same workspace. The connection survives the update. The cloud launcher
is covered separately in [cloud launcher](launch.md).

## What leaves the Mac

Serving a model locally sends nothing to Manthan. The connection saved on this Mac is still used, after
`manthan mode local` too, by `manthan models` and `manthan doctor` (unless you add `--local`),
`manthan status --check` and `manthan launch`. In connected mode the Mac talks to the Manthan API host
built into the binary: the key check, install-code redemption, the agent's connection (registration
and the requests the workspace sends), and the mirror fallback of `manthan update`. The full list
is in [architecture](../concepts/architecture.md#network-destinations).
