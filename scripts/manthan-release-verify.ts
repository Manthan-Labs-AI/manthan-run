/**
 * Verify the signed Mac release manifest (`manthan-release.json` + `manthan-release.json.minisig`)
 * written by scripts/mac-signing/sign-release.sh, before connected `manthan update` replaces the
 * binary. The minisign format and verifier live in shared/minisign.ts (re-exported here).
 */
import { ReleaseVerifyError, verifyMinisign } from "../shared/minisign";
import { COMMERCIAL_MANIFEST_TRUSTED_COMMENT_PREFIX } from "../shared/release-channels";

export {
  parseMinisignPublicKey,
  parseMinisignSignature,
  ReleaseVerifyError,
  verifyMinisign,
  type ReleaseVerifyReason,
} from "../shared/minisign";

export type SignedReleaseFile = { name: string; bytes: number; sha256: string };
export type SignedRelease = {
  keyId: string;
  commit: string | null;
  createdAt: string | null;
  file: SignedReleaseFile;
};

/** Shape served by `/v1/enterprise/manthan-node/releases` as `releaseManifest`. */
export type ReleaseManifestPayload = { manifest?: string | null; signature?: string | null } | null | undefined;

/**
 * Verify the manifest signature, then return the signed entry for `binaryName`.
 * The caller downloads only when the signed sha256 is known, and checks the bytes against it.
 * Channel binding: the signed manifest must say `"channel": "commercial"` and the signed trusted
 * comment must start with "manthan-commercial ", so a signature made for the public channel (or
 * by a signing oracle fed another body) is never accepted here. Reached only when the build
 * embeds commercial keys (COMMERCIAL_RELEASE_PUBKEYS); with the list empty nothing here runs.
 */
export function verifySignedRelease(opts: {
  payload: ReleaseManifestPayload;
  trustedKeys: readonly string[];
  binaryName: string;
}): SignedRelease {
  const manifest = opts.payload?.manifest;
  const signature = opts.payload?.signature;
  if (!manifest) {
    throw new ReleaseVerifyError(
      "missing_manifest",
      "The server did not send a signed release manifest, and this Manthan build requires one.",
    );
  }
  if (!signature) {
    throw new ReleaseVerifyError(
      "missing_signature",
      "The release manifest has no signature, and this Manthan build requires one.",
    );
  }
  const { keyId, trustedComment } = verifyMinisign(Buffer.from(manifest, "utf8"), signature, opts.trustedKeys);
  let parsed: { commit?: unknown; createdAt?: unknown; files?: unknown; channel?: unknown };
  try {
    parsed = JSON.parse(manifest);
  } catch {
    throw new ReleaseVerifyError("bad_manifest", "Signed release manifest is not valid JSON.");
  }
  if (parsed.channel !== "commercial") {
    throw new ReleaseVerifyError(
      "channel_mismatch",
      `Signed release manifest is for channel ${JSON.stringify(parsed.channel ?? null)}; this build updates only from the commercial channel.`,
    );
  }
  if (!trustedComment.startsWith(COMMERCIAL_MANIFEST_TRUSTED_COMMENT_PREFIX)) {
    throw new ReleaseVerifyError(
      "trusted_comment_mismatch",
      `Signed trusted comment ${JSON.stringify(trustedComment)} is not a commercial release comment.`,
    );
  }
  const files = Array.isArray(parsed.files) ? (parsed.files as Array<Record<string, unknown>>) : [];
  const hit = files.find((f) => f?.name === opts.binaryName);
  if (!hit) {
    throw new ReleaseVerifyError("not_in_manifest", `Signed release manifest has no entry for ${opts.binaryName}.`);
  }
  const sha256 = String(hit.sha256 || "").toLowerCase();
  const bytes = Number(hit.bytes);
  if (!/^[a-f0-9]{64}$/.test(sha256) || !Number.isFinite(bytes) || bytes <= 0) {
    throw new ReleaseVerifyError("bad_manifest", `Signed release manifest entry for ${opts.binaryName} is incomplete.`);
  }
  return {
    keyId,
    commit: typeof parsed.commit === "string" ? parsed.commit : null,
    createdAt: typeof parsed.createdAt === "string" ? parsed.createdAt : null,
    file: { name: opts.binaryName, bytes, sha256 },
  };
}
