# Release signing

Every public release since v0.1.2 is signed with minisign. The binary trusts two public keys, listed in
`shared/manthan-release-trust.ts` (`PUBLIC_RELEASE_PUBKEYS`) and in [SECURITY.md](../../.github/SECURITY.md):

- primary, key id `FBD6250867B8E437`: signs every release;
- backup, key id `709A287EA3B70115`: kept offline, used only to recover from a lost or compromised primary.

`install.sh` embeds the primary key. The secret keys are never in this repository.

## Channels

The channel is compiled into the binary. This repository's builds (`scripts/build-manthan-public.ts`,
`MANTHAN_DISTRIBUTION="public"`) update only from this repository's GitHub releases and only accept a manifest
signed by a key in `PUBLIC_RELEASE_PUBKEYS`. Manthan's account distribution uses a separate channel with its own
key list (`COMMERCIAL_RELEASE_PUBKEYS`). A key from one list never verifies the other channel: the list is chosen
by the channel, and the signed bytes (manifest field and trusted comment) name the channel, so even a signing
oracle on one side cannot produce a file the other side accepts. A public build connected to a Manthan workspace
stays on the public channel; on a connected Mac it may fetch the same signed files from the workspace mirror when
GitHub cannot be reached, and verifies them exactly as below.

## What is signed (public channel)

A public release carries:

- `manthan-<version>-darwin-arm64.tar.gz`, `manthan-darwin-arm64`, `sbom.cdx.json`
- `manthan-release-manifest.json`: written by the release workflow
  (`bun scripts/release-signing/release-manifest.ts write`). Fields: `schema` (2), `channel`
  ("public"), `version`, `buildStamp` (read from the binary's bytes), `createdAt` (the tag commit
  time), `revokedKeys`, and per artifact `name`, `os`, `arch`, `sha256`, `size`. Fixed layout,
  reproducible bytes.
- `manthan-release-manifest.json.minisig`: the signature, trusted comment
  `manthan-run release channel=public version=<version>`.
- `SHA256SUMS` and `SHA256SUMS.minisig` for people who check by hand. Nothing installs from them.

## How an installed public build checks an update

Only when the user runs `manthan update`:

1. No embedded public key: refuses before any network access.
2. Downloads the manifest and its signature from `<repo>/releases/latest/download/` (https only).
3. Verifies the signature (file and trusted comment) with a key of `PUBLIC_RELEASE_PUBKEYS` only.
   A key id listed twice is refused. A signer revoked by `PUBLIC_REVOKED_KEY_IDS`, by an earlier
   verified manifest (recorded in `cli.json`), or by this manifest's own `revokedKeys` is refused.
4. The manifest must say `"channel": "public"`, the trusted comment must name the public channel
   and the same version, and there must be an artifact for this machine's os and arch.
5. Replay and downgrade: the signed version, build stamp and `createdAt` must be newer than the
   running binary and the newest public release recorded on this machine.
6. Downloads the binary into its own folder, checks size, sha256 and the build stamp inside the
   bytes against the signed manifest, stages it with fsync, runs `--version`, renames it into
   place (the old binary becomes `manthan.previous`), runs `--version` again at the final path,
   and restores the previous binary automatically if that fails. `manthan update --rollback`
   restores `manthan.previous` on request.

There are no background checks and no telemetry. The verifier is TypeScript
(`shared/minisign.ts`, `scripts/manthan-release-manifest.ts`); minisign is not needed on user
machines for updates. `install.sh` uses the minisign tool for the first install.

Anyone can check a downloaded release the same way:

```sh
bun scripts/release-signing/release-manifest.ts verify --dir <folder> --pub manthan-release.pub --version <v>
```

## Compatibility vector

The TypeScript verifier is tested against a test-only signer, and the lifecycle check of
2026-12-07 used signatures made by the real minisign 0.12 tool. To repeat against another
minisign build, make a throwaway key on any machine (never the release key):

```sh
mkdir manthan-minisign-vector && cd manthan-minisign-vector
minisign -G -W -p manthan-release.pub -s throwaway.key        # -W: no passphrase, throwaway only
printf 'abc123  manthan-darwin-arm64\n' > SHA256SUMS
minisign -S -s throwaway.key -m SHA256SUMS -t "manthan 0.0.0 vector"
minisign -S -l -s throwaway.key -m SHA256SUMS -x SHA256SUMS.legacy.minisig -t "manthan 0.0.0 vector"
rm throwaway.key
MANTHAN_MINISIGN_VECTOR_DIR=$PWD bun test ./shared/minisign.test.ts
```

## How a release is signed

Releases are built by this repository's `release.yml` on GitHub-hosted runners: the stamped binary
(`SOURCE_DATE_EPOCH` = tag commit time), the archive, the SBOM, `manthan-release-manifest.json`, `SHA256SUMS`,
a build provenance attestation and the LGPL corresponding source, as a DRAFT release. Before anything is signed,
Manthan's release pipeline checks the draft:

1. the public CI passed on the release commit (macOS tests, typecheck, scans, licences, build smoke);
2. the provenance attestation of the binary and the archive (`gh attestation verify`, this repository's
   `release.yml` at that tag, GitHub-hosted runners only);
3. every file against `SHA256SUMS` and the manifest, and the LGPL source set against
   `docs/legal/LGPL-SOURCE-SHA256SUMS`.

Only then are the manifest and `SHA256SUMS` signed with the primary key, in an isolated job that holds the key and
runs no repository code. Both signatures are verified against the pinned primary public key, attached and verified
again, and the release is published. `release-verify.yml` verifies every published release once more and turns it
back into a draft when the signed manifest is missing or does not verify. There is no unsigned public release.

## Rotation (each channel's list rotates on its own)

1. Generate the new key offline.
2. Transition release N: embed `[current, new]` (keep the backup while trusted), signed with the
   current key. The new key is announced in a release signed by the old key, so installed
   runtimes learn it through a signature they already trust.
3. Wait at least two releases.
4. Release N+k: signed with the new key, embeds `[new, backup]` only.
5. Destroy the retired secret key only after release N+k is out.

Runtimes accept any listed key, so either key verifies during the transition.

## Revocation (key lost or compromised)

There is no online revocation (the runtime contacts nothing unless the user runs `manthan update`).

1. Ship the next release signed with the backup key, embedding `[backup, new backup]` only: the
   compromised key is no longer trusted by that binary. Add its key id to `PUBLIC_REVOKED_KEY_IDS`.
2. Defence in depth: list the compromised key id in the manifest's signed `revokedKeys`
   (`release-manifest.ts write --revoked <KEYID>`). An updater that verifies that manifest records
   the id in `cli.json` and refuses any later manifest signed by it, even before it installs a
   binary without the key.
3. Publish a security advisory naming the key id. Installs that never update keep trusting the old
   key until they do.
4. If every key is lost, users reinstall by hand after checking the new public key in `SECURITY.md`.
