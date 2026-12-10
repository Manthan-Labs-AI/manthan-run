/**
 * TEST ONLY. A tiny minisign-format signer for throwaway keys generated inside a test.
 * Never imported by shipped code; never used for a real release (real releases are signed with
 * the minisign tool on an offline machine, see scripts/release-signing/README.md).
 */
import { createHash, generateKeyPairSync, randomBytes, sign as edSign, type KeyObject } from "node:crypto";

export type TestMinisignKey = {
  /** The base64 public key line ("RW..."), the value PUBLIC_RELEASE_PUBKEYS holds. */
  pub: string;
  /** A whole `.pub` file (untrusted comment + key line). */
  pubFile: string;
  privateKey: KeyObject;
  keyId: Buffer;
};

export function makeTestMinisignKey(keyId: Buffer = randomBytes(8)): TestMinisignKey {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const raw = Buffer.from(String(publicKey.export({ format: "jwk" }).x), "base64url");
  const pub = Buffer.concat([Buffer.from("Ed"), keyId, raw]).toString("base64");
  const idHex = Buffer.from(keyId).reverse().toString("hex").toUpperCase();
  return { pub, pubFile: `untrusted comment: minisign public key ${idHex}\n${pub}\n`, privateKey, keyId };
}

/** Same layout `minisign -S` writes: prehashed "ED" by default, legacy "Ed" with prehash false. */
export function testMinisignSign(
  message: string | Uint8Array,
  key: TestMinisignKey,
  opts?: { prehash?: boolean; comment?: string; keyId?: Buffer },
): string {
  const prehash = opts?.prehash ?? true;
  const comment = opts?.comment ?? "manthan 0.0.0-test";
  const msg = Buffer.from(message);
  const data = prehash ? createHash("blake2b512").update(msg).digest() : msg;
  const sig = edSign(null, data, key.privateKey);
  const line2 = Buffer.concat([Buffer.from(prehash ? "ED" : "Ed"), opts?.keyId ?? key.keyId, sig]).toString("base64");
  const global = edSign(null, Buffer.concat([sig, Buffer.from(comment, "utf8")]), key.privateKey).toString("base64");
  return `untrusted comment: signature from minisign secret key\n${line2}\ntrusted comment: ${comment}\n${global}\n`;
}

/** A `SHA256SUMS` body in `shasum -a 256` text-mode layout. */
export function testSha256Sums(files: Array<{ name: string; data: Uint8Array }>): string {
  return files.map((f) => `${createHash("sha256").update(f.data).digest("hex")}  ${f.name}\n`).join("");
}
