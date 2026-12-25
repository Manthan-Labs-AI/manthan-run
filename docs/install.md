# Install and update

Manthan Run supports Apple Silicon Macs running macOS 14 or later. The current release is
0.1.19; every release is listed on the
[releases page](https://github.com/Manthan-Labs-AI/manthan-run/releases). To build from source
instead, see [build.md](build.md).

## Requirements

- A Mac with Apple silicon (M1 or later) and macOS 14 or later. Intel Macs, Linux and Windows are
  not supported.
- Enough unified memory for the chosen model. See
  [hardware and models](guides/hardware-and-models.md).
- Disk space for the model file (1.4 GB to 37 GB, depending on the model and build).
- The release binary embeds the llama.cpp engine. No Xcode, Command Line Tools or Python is needed
  to run it. `install.sh` needs `minisign` to check the release signature; Homebrew is the usual way
  to get it. The optional MLX backend downloads its own private Python runtime
  ([backends](concepts/backends.md)).

## Install a release with install.sh

`install.sh` installs a release into `~/.local/bin`, or a folder you choose with `--prefix`. It
never uses sudo and refuses to run as root.

```sh
brew install minisign      # once: the signature check needs it
curl -fsSL https://github.com/Manthan-Labs-AI/manthan-run/raw/v0.1.19/install.sh -o manthan-install.sh
sh manthan-install.sh --version 0.1.19      # this release
sh manthan-install.sh                                        # or: the latest release
sh manthan-install.sh --prefix "$HOME/bin"                   # another folder you own
sh manthan-install.sh --help                                 # usage
```

You can also pipe it: `curl -fsSL <the URL above> | sh -s -- --version 0.1.19`.
Downloading it first lets you read it before it runs.

It downloads `manthan-release-manifest.json`, its signature `manthan-release-manifest.json.minisig`
and `manthan-darwin-arm64` from the GitHub release (https only), then:

1. verifies the signature with the release public key written in the script (the primary key in the
   [security policy](../.github/SECURITY.md#release-signing)), and that the signed trusted comment
   names channel `public` and the manifest's version;
2. checks the binary's size and SHA-256 against the signed manifest;
3. checks the binary starts (`--version`), moves it into place with one rename in the same folder,
   keeps the previous binary as `manthan.previous`, and checks the installed binary starts.

Any failed check stops it and nothing is installed. There is no unsigned mode. If the folder is not
on your `PATH`, the script prints the line to add.

With `MANTHAN_INSTALL_CODE` set in the environment, `install.sh` runs `manthan connect` after the
install, which connects the Mac to a Manthan workspace (see
[connected mode](guides/connected-mode.md)).

### Code signing and Gatekeeper

The binary carries an ad hoc macOS code signature. It is not signed with an Apple Developer ID and
not notarized. Its authenticity comes from the minisign signature above. `install.sh` removes the
download quarantine attribute from the file it verified. Do not turn off Gatekeeper globally.

## Install a release by hand

1. From the same release, download `manthan-darwin-arm64`, `manthan-release-manifest.json`,
   `manthan-release-manifest.json.minisig`, `SHA256SUMS` and `SHA256SUMS.minisig`.
2. Verify them with a release public key that you take from the
   [security policy](../.github/SECURITY.md#release-public-keys), not from the download location:

   ```sh
   MANTHAN_RELEASE_PUBLIC_KEY="<primary key from the security policy>"
   minisign -Vm manthan-release-manifest.json -P "$MANTHAN_RELEASE_PUBLIC_KEY"
   minisign -Vm SHA256SUMS -P "$MANTHAN_RELEASE_PUBLIC_KEY"
   shasum -a 256 -c SHA256SUMS --ignore-missing
   wc -c < manthan-darwin-arm64              # must equal the size in the manifest
   ```

   minisign prints the trusted comment. For release `<v>` it is
   `manthan-run release channel=public version=<v>` for the manifest and `manthan-run v<v>` for
   `SHA256SUMS`. Check that it names the release you downloaded.
3. `chmod 755 manthan-darwin-arm64`, rename it to `manthan` and put it on your `PATH` (or run
   `./manthan-darwin-arm64 install`, which copies it to `~/.local/bin/manthan`). A file downloaded
   with a web browser is quarantined by macOS, and an ad hoc signed binary is then blocked; after
   the checks above pass, remove the mark from that one file with
   `xattr -d com.apple.quarantine manthan-darwin-arm64`, as `install.sh` does.

Each release also carries:

- `manthan-<version>-darwin-arm64.tar.gz`: the binary with `LICENSE`, `NOTICE`,
  `THIRD_PARTY_NOTICES.md`, `LICENSES/` and the LGPL pages from `docs/legal/`;
- `sbom.cdx.json`: a CycloneDX SBOM;
- the LGPL corresponding-source archives and `LGPL-SOURCE-SHA256SUMS`
  ([corresponding source](legal/CORRESPONDING-SOURCE.md));
- a build provenance attestation for the binary and the archive (checked with
  `gh attestation verify`, see the [security policy](../.github/SECURITY.md#verifying-a-release)).

Without minisign, `shasum -a 256 manthan-darwin-arm64` compared with `SHA256SUMS` or the manifest
checks the download, not who made it. After a first verified install, `manthan update` checks the
signature of every later release itself.

## First run

```sh
manthan --version          # version, build stamp, channel
manthan doctor             # chip, memory, macOS version, data folder (JSON, for support)
manthan models             # models that fit this Mac, with licences
manthan pull qwen3.5-4b    # download one model (asks you to accept its licence)
manthan serve qwen3.5-4b   # serve it on http://127.0.0.1:11500
manthan ps                 # in another terminal: the running server
```

`manthan licenses` prints the third-party notices built into the binary. None of these needs a
sign-in. Next: the [quick start](quickstart.md), [API compatibility](reference/api-compatibility.md)
and the client pages for [Claude Code](guides/clients/claude-code.md) and
[OpenCode](guides/clients/opencode.md).

## Local or connected

`manthan serve` is always local. A bare `manthan` (or the first `manthan run`) in a terminal,
before any choice is saved, asks once:

```
  › Run locally               Nothing leaves this Mac. No account needed.
    Connect to Manthan Cloud  Use this Mac with your Manthan workspace.
```

and remembers the answer. In scripts and CI nothing is asked and a bare `manthan` prints help.
Connecting, switching modes, the Keychain and what a connected Mac shares are described in
[connected mode](guides/connected-mode.md). A connected run never falls back to local inference,
and serving a model locally sends nothing to Manthan. There is no telemetry.

That is the app's own screen. Its "Nothing leaves this Mac" means only that serving a model locally sends
nothing to Manthan. Model downloads, updates and a coding tool you connect still use the network
([network destinations](concepts/architecture.md#network-destinations)).

## Update

`manthan update` runs only when you start it. It downloads the signed release manifest of the
latest public release from GitHub and installs the new binary only when:

- the signature verifies against a public key embedded in the installed binary (the primary and
  backup release keys), and that key is not revoked;
- the manifest is for the public channel and for this Mac's architecture;
- the version, build stamp and date are newer than what is installed (no downgrade, no replay of
  an old release);
- the downloaded binary has the signed size and SHA-256 and starts.

It checks the new binary starts before and after the swap and puts the previous one back
automatically if it does not. `manthan update --check` reports without downloading the binary, and
`manthan update --rollback` restores the previous binary (kept as `<binary>.previous` by
`install.sh` or the last update). Nothing updates in the background.

A connected Mac that cannot reach GitHub falls back to the workspace's mirror of the same signed
release files; that request carries the workspace key. The files are checked exactly as from
GitHub, so being connected never changes which releases are accepted. `manthan update --connected`
is refused by this build.

## Data folder

New installs keep models and settings in `~/.manthan`. A Mac that already has `~/.infer-pool`
(from an earlier build) keeps using it; nothing is moved. `MANTHAN_HOME=/absolute/path` chooses
another folder. `manthan doctor` shows which folder is in use and why.

`manthan migrate` moves an existing `~/.infer-pool` to `~/.manthan` when you ask: on its own it
prints the plan (dry run), `manthan migrate --yes` does it with a single rename on the same disk
(models are never copied) and leaves `~/.infer-pool` as a link so older versions keep working, and
`manthan migrate --undo --yes` reverses it. It refuses while Manthan is running, when `~/.manthan`
already exists and is not an empty Manthan folder, when the folders are on different disks, or
when `~/.infer-pool` is a link to somewhere else.

`serve` saves prompt state (slot files) so a later turn or restart can reuse it, in
`slot-cache/<build>` inside the data folder, one folder per model build. The whole `slot-cache`
folder is kept under min(4 GB, 10% of the free disk); when it grows past that, the least recently
used files go first (the running model's own slot files stay). `SLOT_CACHE_MAX_GB=<n>` sets
another cap (`0` keeps everything). At each start `serve` removes the folders of builds that are no
longer downloaded, and `manthan rm <id>` removes the build's folder with the model.

Manthan never uses sudo: not to install, not to update, and not while it serves a model.

## Uninstall

```sh
rm -f ~/.local/bin/manthan ~/.local/bin/manthan.previous   # or the folder you gave --prefix
rm -rf ~/.manthan                                          # or ~/.infer-pool, or your MANTHAN_HOME
```

The second line deletes downloaded models and settings. Run `manthan doctor` first if you are not
sure which folder is in use.

## Troubleshooting

Every refusal below starts with `[manthan]` and names the next step. Add `--verbose` to the same
command for details, and attach the output of `manthan doctor` (JSON, no secrets) to an issue.

| You see | What it means | What to do |
|---|---|---|
| `<id> is not in the model catalog` | The id is not a catalog model (ids are lower case, for example `qwen3.5-4b`). | `manthan models` lists the ids; `manthan models --all` also lists the ones that do not fit this Mac. |
| `<model> (<build>) does not fit in the memory of this Mac, even with nothing else running.` | Physical memory is the limit: even at its smallest usable setting (one request at a time, no prompt cache, the smallest context the model is usable at: 8,192 tokens, more for some models) the model needs more than this Mac can give a model. Closing apps will not help. The message gives the numbers. `serve` checks this before downloading anything and again before loading. | Run the command the message suggests: a smaller build of the same model (`manthan serve <id> --quant <build>`; a build name with a space is quoted, for example `--quant 'QAT Q4_0'`, and the suggested command is copy-pasteable as printed) or a smaller model of the same family. `manthan models` marks such models "Not suitable". |
| `<model> (<build>) needs more memory than is free right now: other applications are using it.` | It fits this Mac, but other applications occupy the memory now. The message says how much is free, how much Manthan keeps for macOS, and about how much to free (rounded up, at least 0.1 GB; the need is rounded up and the room left rounded down, so the room shown is always below the need). Nothing was downloaded or loaded. | Quit large apps (or browser tabs), then run the same command again; or the smaller build or model the message suggests. `manthan models` shows "fits after closing apps: free about N GB first"; `manthan doctor` shows `fits_after_closing_apps`. |
| `Waiting for memory to settle (up to 20 s) before deciding whether <id> fits...` | Right after a model stops, macOS reads less free memory for a while (it is still releasing the model's file cache and the memory of apps it compressed). When the first reading would refuse the model as "occupied", `serve` reads again for up to 20 seconds; a start right after the same build ran also counts that build's file still in the file cache, never more than the free memory read before that run. The hard limits are never bypassed, and physical-memory refusals do not wait. | Nothing to do. If it still refuses, close apps as the message says. |
| `With the context you asked for (...)` in one of the two messages above | The context you typed with `--ctx` is what does not fit (a typed context is never lowered). | Leave out `--ctx` (Manthan picks the largest context that fits) or type a smaller one. |
| `Advanced: ... add --allow-tight-memory` | Shown only when the memory estimate refuses a model that would still fit within the hard limits. The estimate is deliberately cautious. `--allow-tight-memory` keeps a smaller safety margin; it never goes past the Metal working-set limit or leaves macOS less than max(2 GB, 8% of RAM), and it is never the default. | Use it only if you know the estimate is too cautious for your Mac. A start with it prints `Warning: starting <model> with --allow-tight-memory`: macOS may compress memory or swap, and the Mac may slow down. When it refuses even with `--allow-tight-memory`, the message says so and gives the smaller margin it used. |
| `Not enough memory for <model> on this Mac` | The model needs more unified memory than this Mac has (the older check on total RAM, after the one above). | Pick a model marked Recommended or Minimum in `manthan models`, or a smaller build with `--quant`. |
| `<id> is not offered in this build: ...` | The id is in the catalog only so older setups still start (`manthan models --all` marks it "Not offered"), or its licence is not declared. This build does not download or serve it. | Pick a model from `manthan models`. |
| `Minimum` in `manthan models`, with "fits after closing apps: free about N GB first" | With what is open right now the model does not fit: `serve` would refuse it until about N GB are free. The figure follows the memory in use at that moment. When a build other than the default one is downloaded, the row's size and verdict are of that build, and the line names it: `<build> (downloaded, start it with --quant <build>)`. | Close large apps first, or pick a Recommended model. |
| `does not fit this Mac` in a fresh install for a model that ran before | Until a model has run, Manthan does not know this Mac's measured GPU memory limit and uses macOS's usual working set: about 2/3 of the RAM on Macs with up to 36 GB, 3/4 above. | Pick the smaller build the message suggests. |
| `Could not download <id> (<build>): ...` | The download failed (network, disk full, or the host refused). A partial file is kept. | Fix the network or free disk space, then run `manthan pull <id>` again: it resumes where it stopped. |
| `Download stopped. The partial file (...) is kept` | You pressed Ctrl+C (or the process was asked to stop) during a download. | Run the same `manthan pull <id>` again: it resumes where it stopped. |
| `The download slowed to ... Reconnecting and resuming` | The connection stayed slow for 30 seconds. Manthan opens a fresh connection that resumes the partial file (at most 5 times, with a pause before each); the file is still checked against its SHA-256 at the end. | Nothing to do. After 5 reconnects the download continues on the current connection. |
| `... does not match the catalog build ... Kept as <file>.corrupt` | A file on disk is truncated or changed. It was not loaded and nothing was deleted. | Answer y (or pass `--yes`) to download it again. Delete the `.corrupt` file yourself when you no longer need it. |
| `needs a download, and this run is offline` | `--offline` (or `MANTHAN_OFFLINE=1`) forbids downloads and the model is not on disk. | Run `manthan pull <id>` while online. |
| `Port 11500 on 127.0.0.1 is already in use` | Another program, often another `manthan serve`, listens on that port. Nothing was loaded. | `manthan ps` shows a running server; stop it with Ctrl+C in its terminal, or use `--port <n>`. |
| `The configuration file ... cannot be used` | The connected-mode run found a damaged configuration file; it never switches to local mode on its own. | `manthan connect` writes the connection again; `manthan serve <model>` runs locally. |
| `This build has no release signing key` (from `manthan update`) | This binary was built without a release key (a source build). | Install the latest signed release with `install.sh` (above). |
| Exit code 77 from `manthan connect` or a connected `manthan run` | The workspace refused the key or install code. `connect` saves nothing in that case; a connected run stops and never falls back to local mode. | Create a new install code or key in the console and run `manthan connect` again. See [connected mode](guides/connected-mode.md). |
| Exit code 69 from `manthan connect` | The Manthan API could not be reached. Nothing was saved. | Check the network or VPN and try again. |
| `Unknown flag` or `Unknown command` | A typo, or a flag of another command. | `manthan help` lists commands and flags. |
