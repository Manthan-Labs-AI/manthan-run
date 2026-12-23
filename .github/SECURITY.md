# Security policy

## Reporting a vulnerability

Report privately through GitHub:
[open a private security advisory](https://github.com/Manthan-Labs-AI/manthan-run/security/advisories/new).
You can also send a report to **hello@manthanlabs.io**.

Please do not open a public issue, pull request or discussion for a vulnerability. Include:

- the version (`manthan --version`) or commit you tested,
- macOS version and Mac model,
- what an attacker can do, and the steps to reproduce it,
- whether the issue is already public anywhere.

You will get an acknowledgement, then a status update when the report has been assessed. Fixes are
released as a new version; a published tag is never moved or deleted. Reporters are credited in
the release notes unless they ask not to be.

## Supported versions

The latest minor version receives security fixes; older versions do not. This table is kept
current.

| Version | Supported |
|---|---|
| `0.1.x` (latest: 0.1.16) | yes |
| unreleased `main` | best effort |

## Scope

In scope: the `manthan` command-line tool, the engine control code, the local API server, the model
download and verification path, the MLX runtime install (`scripts/manthan-mlx-install.ts`), the
update and install path (`manthan update`, `install.sh`), the handling of the workspace key
(`manthan connect`, the Keychain, `manthan launch`, which passes the key to a coding client through
its environment), the llama.cpp patches in this repository, and the build and release workflows.

Out of scope: vulnerabilities in upstream llama.cpp that are not caused by this project's patches
(report those upstream), the behaviour of model weights, the coding clients themselves, and
Manthan's connected service (report those to the same address; they are handled separately).

## Release signing

Releases are signed offline with minisign. The signed object is the release manifest
`manthan-release-manifest.json`: channel `public`, version, build stamp, creation date, revoked key
ids, and the name, OS, architecture, size and SHA-256 of every binary. Its signature
`manthan-release-manifest.json.minisig` carries the trusted comment
`manthan-run release channel=public version=<version>`, which is part of the signed bytes.
`SHA256SUMS` is signed too (`SHA256SUMS.minisig`, trusted comment `manthan-run v<version>`), for
people checking downloads by hand.

Two release keys exist: a primary key that signs releases, and a backup key held for rotation.

- Every binary embeds both public keys (`PUBLIC_RELEASE_PUBKEYS` in
  `shared/manthan-release-trust.ts`) and uses them for `manthan update`. A binary trusts only the
  keys embedded in it and refuses revoked keys.
- `install.sh` trusts the primary key only.
- The release workflow refuses to build a release when no public key is configured, and a published
  release without a valid signed manifest is turned back into a draft.

### Release public keys

```
Primary (signs releases), key id FBD6250867B8E437:
RWQ35LhnCCXW+yDGr9VODL4bbwp0wjYg0VwDa0pn24/Ncl5BLkYo+IRu

Backup (rotation), key id 709A287EA3B70115:
RWQVAbejfiiacFVrEHSZHOrZWAK752yGMIyBqa51RTMyvZDWO5kc+ugb
```

Compare these with the key in `install.sh` before you run it. If a key is ever rotated or revoked,
this section and the release notes say so.

The binary has an ad hoc macOS code signature. It is not signed with an Apple Developer ID and not
notarized; the minisign signature is what proves where it came from.

## Verifying a release

Each release publishes, next to the binaries: `manthan-release-manifest.json` and its `.minisig`,
`SHA256SUMS` and `SHA256SUMS.minisig`, the CycloneDX SBOM `sbom.cdx.json`, the LGPL corresponding
source with `LGPL-SOURCE-SHA256SUMS`, and a build provenance attestation for the binary and the
archive.

```sh
MANTHAN_RELEASE_PUBLIC_KEY="RWQ35LhnCCXW+yDGr9VODL4bbwp0wjYg0VwDa0pn24/Ncl5BLkYo+IRu"

# 1. The release manifest is signed by the release key; minisign prints the trusted comment.
minisign -Vm manthan-release-manifest.json -P "$MANTHAN_RELEASE_PUBLIC_KEY"

# 2. The checksum file is signed by the same key, and your downloads match it.
minisign -Vm SHA256SUMS -P "$MANTHAN_RELEASE_PUBLIC_KEY"
shasum -a 256 -c SHA256SUMS --ignore-missing

# 3. Optional: the binary was built by this repository's release workflow.
gh attestation verify manthan-darwin-arm64 --repo Manthan-Labs-AI/manthan-run
```

Check that the trusted comments name the release you downloaded:
`manthan-run release channel=public version=<v>` and `manthan-run v<v>`. Also compare the binary's
size and SHA-256 with its entry in the manifest. `install.sh` and `manthan update` perform step 1
and the size and SHA-256 check themselves. A release that does not verify must not be installed.
Step-by-step instructions, including installing minisign: [install](../docs/install.md#install-a-release-by-hand).

For release 0.1.2 (11 Dec 2026) steps 1 and 2 were checked independently against the primary key,
and the binary's SHA-256 matched both `SHA256SUMS` and the signed manifest.
