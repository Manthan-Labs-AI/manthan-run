# Install

**No public release has been published yet.** Until the first signed release, build from source as
described in [build.md](build.md). The release path below is implemented and was tested end to end
against a local test release signed with a throwaway key (7 Dec 2026); `install.sh` refuses to run
until the real release key is written into it.

## Requirements

- A Mac with Apple silicon (M1 or later) and macOS 14 or later. Intel Macs, Linux and Windows are
  not supported.
- Enough unified memory for the chosen model. See [hardware-and-models.md](hardware-and-models.md).
- Disk space for the model file (1.4 GB to 37 GB, depending on the model and build).
- No Xcode, Homebrew or Python is needed to run a release binary. `install.sh` needs `minisign`.

## Install a release with install.sh

`install.sh` (in the root of this repository) installs the latest release, or a chosen one, into
`~/.local/bin`, or a folder you choose with `--prefix`. It never uses sudo.

```sh
brew install minisign                     # once: the signature check needs it
sh install.sh                             # latest release into ~/.local/bin
sh install.sh --prefix "$HOME/bin"        # another folder you own
sh install.sh --version 0.1.0             # a specific release
```

It downloads `manthan-release-manifest.json`, its signature `manthan-release-manifest.json.minisig`
and `manthan-darwin-arm64` from the release page (https only), then:

1. verifies the signature with the public key written in the script, and that the signed trusted
   comment names channel `public` and the manifest's version;
2. checks the binary's size and SHA-256 against the signed manifest;
3. checks the binary starts (`--version`), moves it into place with one rename in the same folder,
   keeps the previous binary as `manthan.previous`, and checks the installed binary starts.

Any failed check stops it and nothing is installed. There is no unsigned mode. If the folder is not
on your `PATH`, the script prints the line to add.

## Install a release by hand

1. Download `manthan-darwin-arm64`, `manthan-release-manifest.json` and
   `manthan-release-manifest.json.minisig` from the release page.
2. Verify the manifest and compare the binary with it:

   ```sh
   minisign -Vm manthan-release-manifest.json -P "<release public key from SECURITY.md>"
   shasum -a 256 manthan-darwin-arm64        # must equal the sha256 in the manifest
   wc -c < manthan-darwin-arm64              # must equal the size in the manifest
   ```

3. `chmod 755 manthan-darwin-arm64`, rename it to `manthan` and put it on your `PATH`.

Each release also carries an archive `manthan-<version>-darwin-arm64.tar.gz` with the binary,
`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `LICENSES/` and `docs/legal/`, a `SHA256SUMS` file
(signed as `SHA256SUMS.minisig`) and a CycloneDX SBOM `sbom.cdx.json`. See [SECURITY.md](../SECURITY.md)
for checking them.

Without minisign: download `manthan-darwin-arm64`, run `shasum -a 256 manthan-darwin-arm64`, and
compare it with the SHA-256 on the release page and in the manifest. That checks the download,
not who made it. After this first install, `manthan update` checks every later release's signature
itself.

## First run

```sh
manthan --version          # version, build stamp, channel
manthan doctor             # chip, memory, macOS version, data folder (JSON, for support)
manthan models             # models that fit this Mac, with licences
manthan pull qwen3.5-4b    # download one model (asks you to accept its licence)
manthan serve qwen3.5-4b   # serve it on http://127.0.0.1:11500
manthan ps                 # in another terminal: the running server
```

`manthan licenses` prints the third-party notices built into the binary. No sign-in is needed for
any of these. See [api-compatibility.md](api-compatibility.md) and the client pages in
[clients/](clients/).

## Local or connected

Typing `manthan` on its own in a terminal, before any choice is saved, asks once:

- **Run locally**: no account, nothing leaves this Mac, works offline once a model is downloaded.
- **Connect to Manthan Cloud**: use this Mac with your Manthan workspace. Paste an install code from
  the console (or a workspace key); it is checked before anything is saved and kept in the macOS
  Keychain.

Change it at any time; models stay where they are and are never downloaded again:

```sh
manthan setup                       # ask again
manthan mode local                  # run locally; the saved connection is kept
manthan mode connected              # back to the workspace
manthan connect --code <code>       # connect with a single-use install code
manthan connect --key-stdin < key   # or a workspace key on stdin (never on the command line)
manthan disconnect                  # remove the key from this Mac; models and settings stay
manthan status --check              # mode, where the key is stored, and whether the workspace answers
```

In scripts and CI nothing is asked: `manthan` prints help, and `MANTHAN_INSTALL_CODE` with
`install.sh` (or `manthan connect`) connects without a question. A connected run never falls back to
local inference, and local mode never sends anything to Manthan Cloud. There is no telemetry.

## Update

`manthan update` (only when you run it) downloads the signed release manifest of the latest public
release and installs the new binary only when:

- the signature verifies against a public key embedded in the installed binary, and that key is
  not revoked;
- the manifest is for the public channel and for this Mac's architecture;
- the version, build stamp and date are newer than what is installed (no downgrade, no replay of
  an old release);
- the downloaded binary has the signed size and SHA-256 and starts.

It checks the new binary starts before and after the swap and puts the previous one back
automatically if it does not. `manthan update --check` reports without downloading the binary, and
`manthan update --rollback` restores the previous binary on request.

This build always updates from the public releases. Linking it to a Manthan account does not change
where it updates from.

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
| `The configuration file ... cannot be used` | The connected-mode run found a damaged configuration file; it never switches to local mode on its own. | `manthan configure` writes it again; `manthan serve <model>` runs locally. |
| `This build has no release signing key` (from `manthan update`) | This binary was built without a release key (a source build or a release candidate). | Build again from source, or install a signed release when one is published. |
| `Unknown flag` or `Unknown command` | A typo, or a flag of another command. | `manthan help` lists commands and flags. |
