# Release signing

Status: prepared, not active. No signing key exists yet and none is in this repository. Both trust
lists in `shared/manthan-release-trust.ts` are empty:

- `PUBLIC_RELEASE_PUBKEYS`: the public channel (this repository's GitHub releases). Empty: a
  public build's `manthan update` refuses and points at the releases page, `install.sh` refuses,
  and the release workflow fails before building.
- `COMMERCIAL_RELEASE_PUBKEYS`: the commercial channel (Manthan account builds). Empty: the
  commercial binary keeps today's sha256 checks against the authenticated releases endpoint.

Background and the threat model: `oss/PUBLISHING.md` section 6 (option B, offline signing).

## Two authorities, two channels, never mixed

| | Public | Commercial |
|---|---|---|
| Binary | `scripts/build-manthan-public.ts` (`MANTHAN_DISTRIBUTION="public"`) | `scripts/pack-manthan-node.sh` (`MANTHAN_DISTRIBUTION="commercial"`) |
| `manthan update` source | `<repo>/releases/latest/download/` only | the authenticated Manthan releases endpoint only |
| Signed object | `manthan-release-manifest.json` (schema 2) | `manthan-release.json` (schema 1, `"channel": "commercial"`) |
| Trusted comment | `manthan-run release channel=public version=<v>` | `manthan-commercial <commit>` |
| Key list | `PUBLIC_RELEASE_PUBKEYS` | `COMMERCIAL_RELEASE_PUBKEYS` |
| Key holder | the release key holder, offline (this document) | a dedicated access-controlled signing environment (separate design, not in this repository) |

The channel is compiled into the binary. A Manthan account configured on a public build does not
switch it to the commercial channel; a commercial build with no account, `--local`, or an
unusable config never falls back to the public channel. A key from one list never verifies the
other channel: the list is chosen by the channel, and the signed bytes (manifest field and
trusted comment) name the channel, so even a signing oracle on one side cannot produce a file the
other side accepts.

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

## One-time key ceremony (air-gapped machine, release key holder)

Do this once, on a machine that has never held the publishing App key and stays offline.

1. Install minisign on that machine from a source you trust (package manager, then disconnect).
2. Create the primary key and a backup key. Use a strong, different passphrase for each:

   ```sh
   minisign -G -p manthan-release.pub -s manthan-release.key
   minisign -G -p manthan-release-backup.pub -s manthan-release-backup.key
   ```

   Both public keys are embedded from the first signed release, so a lost or compromised primary
   does not strand installed runtimes.
3. Back up each secret key to two offline, encrypted media stored in separate places. Store the
   passphrases separately from the drives. The backup key's secret is never used routinely.
4. Copy out only the two `.pub` files. Never copy a `.key` file to a networked machine.
5. Put the public keys in code: the second line of each `.pub` file (starts with `RW`) goes into
   `PUBLIC_RELEASE_PUBKEYS`, primary first, and the primary goes into `MANTHAN_RELEASE_PUBKEY` in
   `oss/public/install.sh` (replacing the placeholder):

   ```ts
   export const PUBLIC_RELEASE_PUBKEYS: readonly string[] = ["RW...primary...", "RW...backup..."];
   ```

   Publish the same lines, with their key ids, in `SECURITY.md` and the release notes.
6. Never put a public-channel key in `COMMERCIAL_RELEASE_PUBKEYS`, and never put the public secret
   key on the API host, a pack host or in CI.
7. Check `MANTHAN_PUBLIC_REPO_URL` (`https://github.com/Manthan-Labs-AI/manthan-run`) and keep
   `oss/host-allowlist.json` in step.

## Compatibility vector

The TypeScript verifier is tested against a test-only signer, and the lifecycle check of
2026-12-07 used signatures made by the real minisign 0.12 tool. To repeat against the ceremony's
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

## Per release (public)

1. Tag `v<version>`. CI (`release.yml`, no signing secret in the default mode) fails at once when
   `PUBLIC_RELEASE_PUBKEYS` is empty, then builds the stamped binary (`SOURCE_DATE_EPOCH` = tag
   commit time), writes the manifest and `SHA256SUMS`, the provenance attestation and a DRAFT.
2. On an online machine without the App key, download the draft and check: the tag's tree equals
   the private export's `treeSha256`; `gh attestation verify` for the binary and tarball;
   `shasum -a 256 -c SHA256SUMS`.
3. Copy only `manthan-release-manifest.json` (and `SHA256SUMS`) to the air-gapped machine.
   Compare with step 2, then sign:

   ```sh
   minisign -S -s manthan-release.key -m manthan-release-manifest.json \
     -t "manthan-run release channel=public version=<version>"
   minisign -S -s manthan-release.key -m SHA256SUMS -t "manthan-run v<version>"
   ```

4. Copy the two `.minisig` files back and run
   `bun scripts/release-signing/release-manifest.ts verify --dir <draft folder> --version <version>`
   (it uses the keys embedded in the tagged source).
5. Attach the signatures and publish. `release-verify.yml` verifies every published release again
   and turns it back into a draft when the signed manifest is missing or does not verify. There
   is no unsigned public release. In `RELEASE_SIGNING_MODE=ci` the `sign` and `verify` jobs do
   steps 3 and 4 in CI and the release job waits for both.

## Commercial channel (rollout, no key yet)

1. Today: `COMMERCIAL_RELEASE_PUBKEYS` empty. The pack writes `manthan-release.json` with
   `"channel": "commercial"` and signs it only when `MANTHAN_MINISIGN_KEY` is set. Binaries keep
   the sha256 checks (unsigned manifest cross-check, build stamp downgrade guard). Decisions are
   identical to the release before the split.
2. Server-side signing operational: every served manifest is signed
   (`-t "manthan-commercial <commit>"`). Set `MANTHAN_REQUIRE_SIGNED_MANIFEST=1` for the
   commercial pack: it then refuses to build when signing is unavailable, and `sign-release.sh`
   refuses to write an unsigned manifest.
3. Canary: a commercial build with the commercial public key in `COMMERCIAL_RELEASE_PUBKEYS`,
   installed on a test Mac; `manthan update --check` reports the signing key.
4. Enforce: ship that build to everyone. Do not fill the list before step 2 has served signed
   manifests for at least one release.

## Rotation (either channel; each list rotates on its own)

1. Generate the new key in a new ceremony.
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
