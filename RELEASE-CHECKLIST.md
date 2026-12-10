# Release checklist (maintainers)

Every gate passes, in this order, before a release is published. A failed gate stops the release:
fix the cause and start again from that gate. Never re-run a failed release workflow from the web
interface, never move or delete a published tag, and never publish an unsigned release.

`<v>` is the version without the leading `v` (for example `0.1.0-rc.1`). It must equal `version`
in `package.json`.

## 1. Export (source repository)

Generate this tree from the source repository with the export tool. It writes only allowlisted
files, refuses a stale allowlist and a target inside a source checkout, and records the file list
and one tree hash in `EXPORT-MANIFEST.json`.

## 2. Scan

```sh
bun install --frozen-lockfile
bun run scan                 # secrets, identity, endpoints, private code, build metadata
```

Zero findings. An allowlist entry needs a written reason in `oss/scan-allowlist.json`.

## 3. Verify the tree on its own

```sh
bun run typecheck            # zero errors
bun test                     # zero failures; no network, no database, no model
```

Run this in a fresh clone, with no access to the source repository and with a temporary `HOME`.

## 4. Licence audit

```sh
bun run licenses             # dependencies, LICENSES/ sha256, llama.cpp notice
```

`THIRD_PARTY_NOTICES.md`, `sbom.cdx.json` and `LICENSES/` must reproduce from the tree. Any new
dependency licence is reviewed before it ships.

## 5. Build

The release workflow (`.github/workflows/release.yml`) runs these on a hosted macOS arm64 runner
when the publisher pushes the tag `v<v>`. To rehearse it locally:

```sh
export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
MANTHAN_LLAMA_NO_INSTALL=1 bun scripts/llama-runtime-release.ts
bun oss/licenses.ts --root . --require-runtime-notices
bun scripts/llama-runtime-release.ts --write-vendor apps/agent/src/llama-vendor-bundle.ts
bun oss/licenses.ts --root . --write-bundle scripts/manthan-notices-bundle.ts
bun run build
```

Compare the rebuilt runtime sha256 with `apps/agent/llama-runtime/manifest.json`; a difference
is investigated before the release goes on.

## 6. Binary check

```sh
bun oss/check-release-binary.ts dist/manthan --root .   # both runtimes and the notices are inside
./dist/manthan --version                                # version, build stamp, channel public
./dist/manthan licenses
bun oss/scan/buildmeta.ts out                           # nothing private in what ships
```

## 7. Sign offline

The release workflow leaves a draft release with the archive, the binary, the SBOM,
`SHA256SUMS` and `manthan-release-manifest.json`. On the offline signing machine:

```sh
minisign -S -s <secret key> -m manthan-release-manifest.json \
  -t "manthan-run release channel=public version=<v>"
minisign -S -s <secret key> -m SHA256SUMS -t "manthan-run v<v>"
```

The secret key never leaves that machine and is never stored in the repository or in CI (unless
CI signing was deliberately enabled with the repository variable `RELEASE_SIGNING_MODE=ci`, which
reads the key only from the protected `release` environment).

## 8. Verify the signature

```sh
bun scripts/release-signing/release-manifest.ts verify --dir <folder with the release files> --version <v>
minisign -Vm SHA256SUMS -P "<release public key>"
shasum -a 256 -c SHA256SUMS
```

The first command checks the manifest signature with `PUBLIC_RELEASE_PUBKEYS` of the tagged source,
the channel, the trusted comment, the version, and the size and sha256 of every artifact. Then
install the draft's binary with `install.sh --version <v>` on a clean Mac account and run
`manthan --version`, `manthan models`, `manthan doctor`.

## 9. Publish

Attach `manthan-release-manifest.json.minisig` and `SHA256SUMS.minisig` to the draft, then publish
it (`gh release edit v<v> --draft=false`; this step and the attestation check need a real draft
release and were not part of the 7 Dec 2026 rehearsal, which ran gates 2 to 8 on a local release
candidate signed with a throwaway key). `release-verify.yml` re-verifies every published release
and turns it back into a draft when the signed manifest is missing or does not verify.

## Repository settings to enable when the repository becomes public

- Secret scanning and push protection.
- Private vulnerability reporting (the link in `SECURITY.md` depends on it).
- Code scanning, default setup.
- Confirm the rulesets are enforced (not "evaluate"): `main` protected, `v*` tags creatable only by
  the publisher, no force pushes, no tag deletion.
