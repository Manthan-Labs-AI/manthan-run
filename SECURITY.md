# Security policy

## Reporting a vulnerability

Report privately through GitHub:
[open a private security advisory](https://github.com/Manthan-Labs-AI/manthan-run/security/advisories/new).
You can also send a report to **hello@manthanlabs.io**.

Please do not open a public issue, pull request or discussion for a vulnerability. Include:

- the version or commit you tested,
- macOS version and Mac model,
- what an attacker can do, and the steps to reproduce it,
- whether the issue is already public anywhere.

You will get an acknowledgement, then a status update when the report has been assessed. Fixes are
released as a new version; a published tag is never moved or deleted. Reporters are credited in
the release notes unless they ask not to be.

## Supported versions

No version has been released yet. From the first release on, the latest minor version receives
security fixes; older versions do not. This table is kept current.

| Version | Supported |
|---|---|
| `0.1.x` (first release candidate line) | yes, from its first release |
| unreleased `main` | best effort |

## Scope

In scope: the `manthan` command-line tool, the engine control code, the local API server, the model
download and verification path, the update and install path (`manthan update`, `install.sh`), the
llama.cpp patches in this repository, and the build and release workflows.

Out of scope: vulnerabilities in upstream llama.cpp that are not caused by this project's patches
(report those upstream), the behaviour of model weights, and Manthan's connected service (report
those to the same address; they are handled separately).

## Release signing

Releases are signed offline with [minisign](https://jedisct1.github.io/minisign/). The signed object
is the release manifest `manthan-release-manifest.json`: channel `public`, version, build stamp,
creation date, revoked key ids, and the name, OS, architecture, size and SHA-256 of every binary.
Its signature `manthan-release-manifest.json.minisig` carries the trusted comment
`manthan-run release channel=public version=<version>`, which is part of the signed bytes.
`SHA256SUMS` is signed too (`SHA256SUMS.minisig`), for people checking downloads by hand.

The same public key is printed below, written into `install.sh` and embedded in every binary, which
uses it for `manthan update`. A binary trusts only the keys embedded in it and refuses revoked keys.
The release workflow refuses to build a release while no public key is configured, and a published
release without a valid signed manifest is turned back into a draft.

```
Release public key: not generated yet (key ceremony before the first release)
```

## Verifying a release

Each release publishes, next to the binaries: `manthan-release-manifest.json` and its `.minisig`,
`SHA256SUMS` and `SHA256SUMS.minisig`, the CycloneDX SBOM `sbom.cdx.json`, and a build provenance
attestation for the binary and the archive.

```sh
# 1. The release manifest is signed by the release key (checks the trusted comment too).
minisign -Vm manthan-release-manifest.json -P "<release public key>"

# 2. The checksum file is signed by the same key, and your downloads match it.
minisign -Vm SHA256SUMS -P "<release public key>"
shasum -a 256 -c SHA256SUMS --ignore-missing

# 3. Optional: the binary was built by this repository's release workflow.
gh attestation verify manthan-darwin-arm64 --repo Manthan-Labs-AI/manthan-run
```

Steps 1 and 2 were run against a release candidate signed with a throwaway test key (7 Dec 2026);
step 3 needs a published release. `install.sh` and `manthan update` perform step 1 and the size and
SHA-256 check themselves. A release that does not verify must not be installed.
