/**
 * Release trust anchors embedded in the customer `manthan` binary and the curl installer.
 *
 * Two authorities, two lists, two channels (shared/release-channels.ts). A key in one list never
 * authorizes the other channel, even inside one binary: the list is chosen by the channel, and the
 * channel is fixed by the build.
 *
 * Both lists are empty until the release keys are created. Only public values belong here. The
 * minisign secret keys, the Developer ID .p12 and the notary key never enter the repo. The public
 * key ceremony is scripts/release-signing/README.md; the commercial signing environment is a
 * separate design.
 */

/**
 * Minisign public keys (the base64 line of the `.pub` file, starting with "RW") trusted to sign
 * the PUBLIC channel: `manthan-release-manifest.json` of a public GitHub release
 * (`manthan-release-manifest.json.minisig`). Offline key held by the release key holder.
 *
 * Empty (today): a public build's `manthan update` refuses before any network and points at the
 * releases page, and the public release workflow refuses to publish.
 * More than one entry allows rotation (see scripts/release-signing/README.md). Two entries with
 * the same key id are refused as ambiguous.
 */
export const PUBLIC_RELEASE_PUBKEYS: readonly string[] = ["RWQ35LhnCCXW+yDGr9VODL4bbwp0wjYg0VwDa0pn24/Ncl5BLkYo+IRu", "RWQVAbejfiiacFVrEHSZHOrZWAK752yGMIyBqa51RTMyvZDWO5kc+ugb"];

/**
 * Minisign key ids (16 upper-case hex characters, as minisign prints them) that are never trusted
 * on the public channel, even when an older list above still names them. Revocation ships as a
 * binary without the key; this list and the signed `revokedKeys` field of the manifest are
 * defence in depth.
 */
export const PUBLIC_REVOKED_KEY_IDS: readonly string[] = [];

/**
 * Minisign public keys trusted to sign the COMMERCIAL channel: `manthan-release.json` from the
 * authenticated releases endpoint (`/v1/enterprise/manthan-node/releases`).
 *
 * Empty (today, and until server-side signing is operational): connected `manthan update` keeps
 * the sha256 check against the authenticated releases endpoint (unsigned manifest
 * cross-check, build stamp downgrade guard). Non-empty: a release without a
 * valid signature from one of these keys over a manifest with `"channel": "commercial"` is refused.
 * Do not fill before the API has served a correctly signed manifest for at least one release.
 */
export const COMMERCIAL_RELEASE_PUBKEYS: readonly string[] = [];

/**
 * The public repository (Manthan-Labs-AI/manthan-run). Keep oss/host-allowlist.json and the
 * export tool's repository URL in step when it changes. It is the only place a public build's
 * `manthan update` learns where releases live:
 *   releases page   <repo>/releases
 *   latest assets   <repo>/releases/latest/download/<asset>
 * The URL itself is not a trust anchor: every downloaded file is checked against the release
 * manifest signed by PUBLIC_RELEASE_PUBKEYS.
 */
export const MANTHAN_PUBLIC_REPO_URL = "https://github.com/Manthan-Labs-AI/manthan-run";

/**
 * Apple Developer Team ID (10 characters) of the "Developer ID Application" certificate that
 * signs the Mac binary. Empty: the installer skips the code-signature check. Set: the installer
 * refuses a downloaded binary whose `codesign` TeamIdentifier differs or whose signature does
 * not verify.
 */
export const MANTHAN_MAC_TEAM_ID = "";
