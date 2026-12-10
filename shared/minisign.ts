/**
 * Minisign signature verification in TypeScript (no minisign binary, no dependencies).
 *
 * Format (minisign 0.x, as documented by the minisign project):
 *   public key  line 1 (optional) "untrusted comment: ..."
 *               line 2 base64( "Ed" | key_id[8] | ed25519_pk[32] )
 *   signature   line 1 "untrusted comment: ..."
 *               line 2 base64( "Ed" | key_id[8] | sig[64] )   sig over the file          (legacy)
 *                   or base64( "ED" | key_id[8] | sig[64] )   sig over BLAKE2b-512(file) (default)
 *               line 3 "trusted comment: <text>"
 *               line 4 base64( global_sig[64] )   sig over sig[64] | <text>
 *
 * Both signatures are checked: the file signature and the global signature that binds the trusted
 * comment. Ed25519 and BLAKE2b-512 come from node:crypto (Bun implements both).
 *
 * Used by `manthan update` (connected and local) and by scripts/release-signing/verify-release.ts.
 */
import { createHash, createPublicKey, verify as ed25519Verify, type KeyObject } from "node:crypto";

export type ReleaseVerifyReason =
  | "missing_manifest"
  | "missing_signature"
  | "bad_public_key"
  | "ambiguous_keys"
  | "bad_signature_format"
  | "untrusted_key"
  | "invalid_signature"
  | "invalid_trusted_comment"
  | "bad_manifest"
  | "bad_checksums"
  | "not_in_manifest"
  | "listing_mismatch"
  | "rollback"
  | "channel_mismatch"
  | "trusted_comment_mismatch"
  | "revoked_key"
  | "wrong_arch"
  | "no_release_key";

export class ReleaseVerifyError extends Error {
  constructor(
    readonly reason: ReleaseVerifyReason,
    message: string,
  ) {
    super(message);
    this.name = "ReleaseVerifyError";
  }
}

export type MinisignPublicKey = { keyId: Buffer; keyIdHex: string; key: KeyObject };

export type MinisignSignature = {
  prehashed: boolean;
  keyId: Buffer;
  signature: Buffer;
  trustedComment: string;
  globalSignature: Buffer;
};

export type MinisignVerified = {
  /** Key id as minisign prints it (little-endian u64, upper-case hex). */
  keyId: string;
  trustedComment: string;
  /** true for "ED" (BLAKE2b-512 prehash), false for legacy "Ed". */
  prehashed: boolean;
};

/** minisign prints the key id as the little-endian u64, upper-case hex. */
export function minisignKeyIdHex(keyId: Uint8Array): string {
  return Buffer.from(keyId).reverse().toString("hex").toUpperCase();
}

/** Strict base64: only the alphabet, correct padding, and canonical (re-encodes to itself). */
function decodeB64(s: string): Buffer | null {
  const t = s.trim();
  if (!t || t.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(t)) return null;
  const raw = Buffer.from(t, "base64");
  return raw.toString("base64") === t ? raw : null;
}

/** Accepts the whole `.pub` file or only its base64 line. Anything else is refused. */
export function parseMinisignPublicKey(text: string): MinisignPublicKey {
  const bad = () => new ReleaseVerifyError("bad_public_key", "Release public key is not a minisign Ed25519 key.");
  const lines = text.split(/\r?\n/);
  while (lines.length && lines[lines.length - 1]!.trim() === "") lines.pop();
  if (lines.length === 2) {
    if (!lines[0]!.startsWith("untrusted comment:")) throw bad();
    lines.shift();
  }
  if (lines.length !== 1) throw bad();
  const raw = decodeB64(lines[0]!);
  if (!raw || raw.length !== 42 || raw.subarray(0, 2).toString("latin1") !== "Ed") throw bad();
  const keyId = Buffer.from(raw.subarray(2, 10));
  const pk = raw.subarray(10, 42);
  const key = createPublicKey({
    key: { kty: "OKP", crv: "Ed25519", x: Buffer.from(pk).toString("base64url") },
    format: "jwk",
  });
  return { keyId, keyIdHex: minisignKeyIdHex(keyId), key };
}

/**
 * Parse a list of trusted keys (rotation: more than one is allowed). Two entries with the same
 * key id are refused: the configuration would be ambiguous.
 */
export function parseTrustedKeys(trustedKeys: readonly string[]): MinisignPublicKey[] {
  const keys = trustedKeys.map(parseMinisignPublicKey);
  const seen = new Set<string>();
  for (const k of keys) {
    if (seen.has(k.keyIdHex)) {
      throw new ReleaseVerifyError("ambiguous_keys", `Release key id ${k.keyIdHex} is listed more than once.`);
    }
    seen.add(k.keyIdHex);
  }
  return keys;
}

export function parseMinisignSignature(text: string): MinisignSignature {
  const bad = (why: string) =>
    new ReleaseVerifyError("bad_signature_format", `Release signature is malformed (${why}).`);
  const lines = text.split(/\r?\n/);
  // One trailing newline is normal; blank lines after it are tolerated, anything else is not.
  while (lines.length && lines[lines.length - 1]!.trim() === "") lines.pop();
  if (lines.length !== 4) throw bad("expected 4 lines");
  if (!lines[0]!.startsWith("untrusted comment:")) throw bad("line 1");
  const sig = decodeB64(lines[1]!);
  if (!sig || sig.length !== 74) throw bad("line 2");
  const alg = sig.subarray(0, 2).toString("latin1");
  if (alg !== "Ed" && alg !== "ED") throw bad(`algorithm ${JSON.stringify(alg)}`);
  const tcPrefix = "trusted comment: ";
  if (!lines[2]!.startsWith(tcPrefix)) throw bad("line 3");
  const globalSignature = decodeB64(lines[3]!);
  if (!globalSignature || globalSignature.length !== 64) throw bad("line 4");
  return {
    prehashed: alg === "ED",
    keyId: Buffer.from(sig.subarray(2, 10)),
    signature: Buffer.from(sig.subarray(10, 74)),
    trustedComment: lines[2]!.slice(tcPrefix.length),
    globalSignature,
  };
}

/**
 * Verify `message` against a minisign signature made by one of `trustedKeys` (any one is enough,
 * which is how rotation works). Throws ReleaseVerifyError; returns the key id and trusted comment.
 */
export function verifyMinisign(
  message: Uint8Array,
  signatureText: string,
  trustedKeys: readonly string[],
): MinisignVerified {
  const keys = parseTrustedKeys(trustedKeys);
  const sig = parseMinisignSignature(signatureText);
  const pk = keys.find((k) => k.keyId.equals(sig.keyId));
  if (!pk) {
    throw new ReleaseVerifyError(
      "untrusted_key",
      `Release is signed by key ${minisignKeyIdHex(sig.keyId)}, which is not a trusted release key.`,
    );
  }
  const signed = sig.prehashed ? createHash("blake2b512").update(message).digest() : Buffer.from(message);
  if (!ed25519Verify(null, signed, pk.key, sig.signature)) {
    throw new ReleaseVerifyError("invalid_signature", "Release signature does not verify.");
  }
  const global = Buffer.concat([sig.signature, Buffer.from(sig.trustedComment, "utf8")]);
  if (!ed25519Verify(null, global, pk.key, sig.globalSignature)) {
    throw new ReleaseVerifyError("invalid_trusted_comment", "Release trusted comment does not verify.");
  }
  return { keyId: pk.keyIdHex, trustedComment: sig.trustedComment, prehashed: sig.prehashed };
}

/**
 * Parse a `SHA256SUMS` file as written by `shasum -a 256` / `sha256sum`:
 * `<64 hex>  <name>` (text mode) or `<64 hex> *<name>` (binary mode), one per line.
 * Malformed lines, path separators in names, and duplicate names are refused.
 */
export function parseSha256Sums(text: string): Map<string, string> {
  const out = new Map<string, string>();
  const lines = text.split(/\r?\n/);
  while (lines.length && lines[lines.length - 1] === "") lines.pop();
  if (lines.length === 0) throw new ReleaseVerifyError("bad_checksums", "SHA256SUMS is empty.");
  for (const [i, line] of lines.entries()) {
    const m = /^([a-fA-F0-9]{64}) [ *]([A-Za-z0-9._+-]{1,200})$/.exec(line);
    if (!m || /^\.+$/.test(m[2]!)) {
      throw new ReleaseVerifyError("bad_checksums", `SHA256SUMS line ${i + 1} is malformed.`);
    }
    if (out.has(m[2]!)) {
      throw new ReleaseVerifyError("bad_checksums", `SHA256SUMS lists ${m[2]} more than once.`);
    }
    out.set(m[2]!, m[1]!.toLowerCase());
  }
  return out;
}

/**
 * Verify a signed `SHA256SUMS` and return its entries plus the signer. The checksum file is the
 * signed object; each artefact is then checked against the sha256 listed here.
 */
export function verifySignedChecksums(opts: {
  sums: Uint8Array;
  signature: string;
  trustedKeys: readonly string[];
}): MinisignVerified & { sums: Map<string, string> } {
  const v = verifyMinisign(opts.sums, opts.signature, opts.trustedKeys);
  const sums = parseSha256Sums(Buffer.from(opts.sums).toString("utf8"));
  return { ...v, sums };
}
