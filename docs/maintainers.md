# Maintainers: how releases are made

Releases are automated. Nobody builds a release binary on a laptop, and there is no unsigned
public release.

## From source to tag

- This repository is generated from the project's source repository by an export tool. It writes
  only allowlisted files, runs the scanners (secrets, identity, endpoints, private code, build
  metadata) and records the file list and a tree hash in `EXPORT-MANIFEST.json`.
- An automated publisher pushes each snapshot as a commit, and each release as one tag `v<version>`.
  Only the publisher can create `v*` tags; tags are never moved or deleted. A failed release is
  never re-run from the web interface: the next version is published instead.
- `CHANGELOG.md` gets one section per version, `## [<version>] - <date>`, from its
  `## [Unreleased]` section.

## The release workflow

Pushing the tag starts `.github/workflows/release.yml` on a hosted macOS arm64 runner. It:

1. checks that the tag matches `package.json` and that `PUBLIC_RELEASE_PUBKEYS` is not empty
   (a release its own updater cannot verify is not built);
2. installs with `bun install --frozen-lockfile`, then runs `typecheck`, `bun test`, the scanners
   and the licence audit;
3. builds both llama.cpp runtimes from the pinned upstream tags and the patches in
   `patches/llama.cpp/`, and reports whether they match the committed SHA-256 byte for byte;
4. embeds the runtimes and the third-party notices, runs `bun run build`, and checks that the
   binary carries both runtimes and the notices ([build](build.md) shows the same steps);
5. writes a deterministic archive, the SBOM, the release manifest `manthan-release-manifest.json`
   and `SHA256SUMS`, and records a build provenance attestation for the binary and the archive;
6. creates a draft release with these files and attaches the LGPL corresponding source, checked
   against `docs/legal/LGPL-SOURCE-SHA256SUMS`.

## Signing and publication

- The release key never enters this repository or CI by default. The publisher verifies the draft
  (attestation, checksums, manifest, LGPL set), signs the manifest and `SHA256SUMS` with minisign
  on an offline machine, attaches the two `.minisig` files and publishes the release.
  CI signing exists only behind the repository variable `RELEASE_SIGNING_MODE=ci`, which is not used.
- `.github/workflows/release-verify.yml` re-verifies every published release and turns it back into
  a draft when the signed manifest is missing or does not verify.
- The public keys and their key ids are in the [security policy](../.github/SECURITY.md#release-public-keys);
  key creation and rotation are described in `scripts/release-signing/README.md`.
- Release binaries carry an ad hoc code signature. They are not Developer ID signed or notarized.

## Checking a published release

```sh
bun scripts/release-signing/release-manifest.ts verify --dir <folder with the release files> --version <v>
```

This checks the manifest signature with `PUBLIC_RELEASE_PUBKEYS` of the tagged source, the channel,
the trusted comment, the version, and the size and SHA-256 of every artifact. Then install the
release with `install.sh --version <v>` on a clean account and run `manthan --version`,
`manthan models` and `manthan doctor`.
