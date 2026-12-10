/**
 * Signed release manifest, version 2 (public channel).
 *
 *   manthan-release-manifest.json          the signed object (this module renders and parses it)
 *   manthan-release-manifest.json.minisig  minisign signature; trusted comment
 *                                          "manthan-run release channel=public version=<v>"
 *
 * The signature binds the channel, the version, the build stamp, the creation time and, per
 * artifact, os, arch, sha256 and size. `manthan update` and install.sh trust only this file;
 * SHA256SUMS may still be published for people, but nothing installs from it.
 *
 * Layout is fixed so that the bytes are reproducible and install.sh can read one artifact per line
 * without a JSON parser:
 *   {
 *     "schema": 2,
 *     "channel": "public",
 *     "version": "0.2.0",
 *     "buildStamp": "<stamp>",
 *     "createdAt": "2027-01-10T08:00:00Z",
 *     "revokedKeys": [],
 *     "artifacts": [
 *       {"name":"manthan-darwin-arm64","os":"darwin","arch":"arm64","sha256":"<64 hex>","size":123}
 *     ]
 *   }
 */
import { parseBuildStamp } from "./manthan-build-stamp";
import { ReleaseVerifyError, verifyMinisign, type MinisignVerified } from "../shared/minisign";
import { publicManifestTrustedCommentPrefix, type ReleaseChannel } from "../shared/release-channels";

export const RELEASE_MANIFEST_NAME = "manthan-release-manifest.json";
export const RELEASE_MANIFEST_SIG_NAME = `${RELEASE_MANIFEST_NAME}.minisig`;
export const RELEASE_MANIFEST_SCHEMA = 2;
/** The bare Mac binary attached to every public release. */
export const PUBLIC_BINARY_ASSET_DARWIN_ARM64 = "manthan-darwin-arm64";

export type ReleaseManifestArtifact = { name: string; os: string; arch: string; sha256: string; size: number };
export type ReleaseManifest = {
  schema: 2;
  channel: ReleaseChannel;
  version: string;
  buildStamp: string;
  createdAt: string;
  revokedKeys: string[];
  artifacts: ReleaseManifestArtifact[];
};

const VERSION_RE = /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})(?:-([0-9A-Za-z.-]{1,40}))?$/;
const NAME_RE = /^[A-Za-z0-9._-]{1,128}$/;
const KEY_ID_RE = /^[0-9A-F]{16}$/;
const ISO_RE = /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/;

export function isReleaseVersion(v: unknown): v is string {
  return typeof v === "string" && VERSION_RE.test(v);
}

/** Semantic version order (pre-release before release; identifiers compared as semver does). */
export function compareReleaseVersions(a: string, b: string): number {
  const pa = VERSION_RE.exec(a);
  const pb = VERSION_RE.exec(b);
  if (!pa || !pb) throw new Error(`not a release version: ${!pa ? a : b}`);
  for (let i = 1; i <= 3; i++) {
    const d = Number(pa[i]) - Number(pb[i]);
    if (d !== 0) return Math.sign(d);
  }
  const ra = pa[4];
  const rb = pb[4];
  if (ra === rb) return 0;
  if (ra === undefined) return 1;
  if (rb === undefined) return -1;
  const xa = ra.split(".");
  const xb = rb.split(".");
  for (let i = 0; i < Math.max(xa.length, xb.length); i++) {
    const ia = xa[i];
    const ib = xb[i];
    if (ia === undefined) return -1;
    if (ib === undefined) return 1;
    const na = /^\d+$/.test(ia);
    const nb = /^\d+$/.test(ib);
    if (na && nb) {
      const d = Number(ia) - Number(ib);
      if (d !== 0) return Math.sign(d);
    } else if (na !== nb) {
      return na ? -1 : 1;
    } else if (ia !== ib) {
      return ia < ib ? -1 : 1;
    }
  }
  return 0;
}

/** Deterministic bytes of a manifest (see the layout above). */
export function renderReleaseManifest(m: ReleaseManifest): string {
  const lines = m.artifacts.map(
    (a) =>
      `    ${JSON.stringify({ name: a.name, os: a.os, arch: a.arch, sha256: a.sha256.toLowerCase(), size: a.size })}`,
  );
  return [
    "{",
    `  "schema": ${RELEASE_MANIFEST_SCHEMA},`,
    `  "channel": ${JSON.stringify(m.channel)},`,
    `  "version": ${JSON.stringify(m.version)},`,
    `  "buildStamp": ${JSON.stringify(m.buildStamp)},`,
    `  "createdAt": ${JSON.stringify(m.createdAt)},`,
    `  "revokedKeys": ${JSON.stringify(m.revokedKeys)},`,
    '  "artifacts": [',
    lines.join(",\n"),
    "  ]",
    "}",
    "",
  ].join("\n");
}

/** Strict parse. Anything unexpected is refused (fail closed). */
export function parseReleaseManifest(text: string): ReleaseManifest {
  const bad = (why: string): never => {
    throw new ReleaseVerifyError("bad_manifest", `Release manifest is invalid (${why}).`);
  };
  let raw: Record<string, unknown>;
  try {
    raw = JSON.parse(text) as Record<string, unknown>;
  } catch {
    return bad("not JSON");
  }
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) bad("not an object");
  const allowed = new Set(["schema", "channel", "version", "buildStamp", "createdAt", "revokedKeys", "artifacts"]);
  for (const k of Object.keys(raw)) if (!allowed.has(k)) bad(`unknown field ${k}`);
  if (raw.schema !== RELEASE_MANIFEST_SCHEMA) bad("schema");
  if (raw.channel !== "public" && raw.channel !== "commercial") bad("channel");
  if (!isReleaseVersion(raw.version)) bad("version");
  if (typeof raw.buildStamp !== "string" || !parseBuildStamp(raw.buildStamp)) bad("buildStamp");
  if (typeof raw.createdAt !== "string" || !ISO_RE.test(raw.createdAt) || !Number.isFinite(Date.parse(raw.createdAt))) bad("createdAt");
  if (!Array.isArray(raw.revokedKeys) || !raw.revokedKeys.every((k) => typeof k === "string" && KEY_ID_RE.test(k))) bad("revokedKeys");
  if (!Array.isArray(raw.artifacts) || raw.artifacts.length === 0 || raw.artifacts.length > 64) bad("artifacts");
  const seen = new Set<string>();
  const artifacts: ReleaseManifestArtifact[] = [];
  for (const a of raw.artifacts as unknown[]) {
    const r = a as Record<string, unknown>;
    if (!r || typeof r !== "object") bad("artifact entry");
    if (typeof r.name !== "string" || !NAME_RE.test(r.name) || /^\.+$/.test(r.name)) bad("artifact name");
    if (typeof r.os !== "string" || !/^[a-z0-9]{1,16}$/.test(r.os)) bad("artifact os");
    if (typeof r.arch !== "string" || !/^[a-z0-9_]{1,16}$/.test(r.arch)) bad("artifact arch");
    if (typeof r.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(r.sha256)) bad("artifact sha256");
    if (typeof r.size !== "number" || !Number.isSafeInteger(r.size) || r.size <= 0) bad("artifact size");
    if (seen.has(r.name as string)) bad(`artifact ${String(r.name)} listed twice`);
    seen.add(r.name as string);
    artifacts.push({ name: r.name as string, os: r.os as string, arch: r.arch as string, sha256: r.sha256 as string, size: r.size as number });
  }
  return {
    schema: 2,
    channel: raw.channel as ReleaseChannel,
    version: raw.version as string,
    buildStamp: raw.buildStamp as string,
    createdAt: raw.createdAt as string,
    revokedKeys: [...(raw.revokedKeys as string[])],
    artifacts,
  };
}

export type VerifiedReleaseManifest = MinisignVerified & {
  manifest: ReleaseManifest;
  artifact: ReleaseManifestArtifact;
};

/**
 * Verify the signed manifest for this build's channel and this machine:
 *   1. signature (file and trusted comment) by a key in `trustedKeys` (the build's own list only);
 *   2. the signer is not revoked (embedded list, list recorded on this machine, or the manifest's);
 *   3. manifest is well formed, `channel` equals the build channel, the trusted comment names the
 *      same channel and version;
 *   4. an artifact for `os` and `arch` exists.
 * Version, build stamp and creation time are compared against the installed state by the caller.
 */
export function verifyReleaseManifest(opts: {
  manifest: Uint8Array;
  signature: string | null | undefined;
  trustedKeys: readonly string[];
  revokedKeyIds?: readonly string[];
  channel: ReleaseChannel;
  os: string;
  arch: string;
}): VerifiedReleaseManifest {
  if (!opts.signature) {
    throw new ReleaseVerifyError("missing_signature", "The release manifest has no signature.");
  }
  const v = verifyMinisign(opts.manifest, opts.signature, opts.trustedKeys);
  const revokedLocal = new Set((opts.revokedKeyIds ?? []).map((k) => k.toUpperCase()));
  if (revokedLocal.has(v.keyId)) {
    throw new ReleaseVerifyError("revoked_key", `Release is signed by key ${v.keyId}, which has been revoked.`);
  }
  const manifest = parseReleaseManifest(Buffer.from(opts.manifest).toString("utf8"));
  if (manifest.revokedKeys.includes(v.keyId)) {
    throw new ReleaseVerifyError("revoked_key", `Release is signed by key ${v.keyId}, which the manifest itself lists as revoked.`);
  }
  if (manifest.channel !== opts.channel) {
    throw new ReleaseVerifyError(
      "channel_mismatch",
      `Release manifest is for the ${manifest.channel} channel; this build updates only from the ${opts.channel} channel.`,
    );
  }
  const prefix = opts.channel === "public" ? publicManifestTrustedCommentPrefix(manifest.version) : null;
  if (!prefix || (v.trustedComment !== prefix && !v.trustedComment.startsWith(`${prefix} `))) {
    throw new ReleaseVerifyError(
      "trusted_comment_mismatch",
      `Signed trusted comment ${JSON.stringify(v.trustedComment)} does not name channel ${opts.channel} and version ${manifest.version}.`,
    );
  }
  const forOs = manifest.artifacts.filter((a) => a.os === opts.os);
  const artifact = forOs.find((a) => a.arch === opts.arch);
  if (!artifact) {
    throw new ReleaseVerifyError(
      forOs.length ? "wrong_arch" : "not_in_manifest",
      `Release manifest has no ${opts.os}/${opts.arch} build (has: ${manifest.artifacts.map((a) => `${a.os}/${a.arch}`).join(", ")}).`,
    );
  }
  return { ...v, manifest, artifact };
}
