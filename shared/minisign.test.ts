/**
 * Minisign verifier. Every key is a throwaway Ed25519 pair generated in this process by the
 * test-only signer; no real release key exists in the repo.
 *
 * Cross-tool vector: set MANTHAN_MINISIGN_VECTOR_DIR to a folder made with the real minisign tool
 * (see scripts/release-signing/README.md, "Compatibility vector"). Without it that test only
 * records that the vector is absent.
 */
import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { makeTestMinisignKey, testMinisignSign, testSha256Sums } from "./testing/minisign-test-signer";
import {
  minisignKeyIdHex,
  parseMinisignPublicKey,
  parseMinisignSignature,
  parseSha256Sums,
  parseTrustedKeys,
  ReleaseVerifyError,
  verifyMinisign,
  verifySignedChecksums,
} from "./minisign";

function reasonOf(fn: () => unknown): string {
  try {
    fn();
  } catch (err) {
    if (err instanceof ReleaseVerifyError) return err.reason;
    throw err;
  }
  return "accepted";
}

/** Replace line `i` (0-based) of a signature file. */
function withLine(sig: string, i: number, value: string): string {
  const lines = sig.split("\n");
  lines[i] = value;
  return lines.join("\n");
}

const FILE = Buffer.from("0123456789abcdef".repeat(4096));

describe("node:crypto primitives the verifier relies on", () => {
  test("BLAKE2b-512 matches the RFC 7693 test vector for \"abc\"", () => {
    expect(createHash("blake2b512").update("abc").digest("hex")).toBe(
      "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923",
    );
  });
});

describe("minisign verify", () => {
  const key = makeTestMinisignKey();

  test("prehashed ED signature verifies and exposes the trusted comment", () => {
    const sig = testMinisignSign(FILE, key, { comment: "manthan 1.2.3 2026-12-06" });
    const v = verifyMinisign(FILE, sig, [key.pub]);
    expect(v).toEqual({ keyId: minisignKeyIdHex(key.keyId), trustedComment: "manthan 1.2.3 2026-12-06", prehashed: true });
  });

  test("legacy Ed signature over the raw file verifies", () => {
    const v = verifyMinisign(FILE, testMinisignSign(FILE, key, { prehash: false }), [key.pub]);
    expect(v.prehashed).toBe(false);
  });

  test("CRLF line endings verify the same", () => {
    const sig = testMinisignSign(FILE, key).replace(/\n/g, "\r\n");
    expect(reasonOf(() => verifyMinisign(FILE, sig, [key.pub]))).toBe("accepted");
  });

  test("key id is printed as minisign does (little-endian u64, upper-case hex)", () => {
    expect(minisignKeyIdHex(Buffer.from([0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0xab]))).toBe("AB07060504030201");
  });

  test("a whole .pub file parses like its key line; extra lines are refused", () => {
    expect(parseMinisignPublicKey(key.pubFile).keyIdHex).toBe(parseMinisignPublicKey(key.pub).keyIdHex);
    expect(reasonOf(() => parseMinisignPublicKey(`${key.pubFile}garbage\n`))).toBe("bad_public_key");
    expect(reasonOf(() => parseMinisignPublicKey(`not a comment\n${key.pub}\n`))).toBe("bad_public_key");
  });

  test("public key rejection: wrong algorithm, wrong length, non-canonical base64", () => {
    const raw = Buffer.from(key.pub, "base64");
    const wrongAlg = Buffer.concat([Buffer.from("XX"), raw.subarray(2)]).toString("base64");
    expect(reasonOf(() => parseMinisignPublicKey(wrongAlg))).toBe("bad_public_key");
    expect(reasonOf(() => parseMinisignPublicKey(raw.subarray(0, 41).toString("base64")))).toBe("bad_public_key");
    expect(reasonOf(() => parseMinisignPublicKey(`${key.pub}AAAA`))).toBe("bad_public_key");
    expect(reasonOf(() => parseMinisignPublicKey(key.pub.slice(0, -1)))).toBe("bad_public_key");
  });

  test("non-canonical base64 (unused low bits set) in the signature is refused", () => {
    const sig = testMinisignSign(FILE, key);
    const g = sig.split("\n")[3]!; // 64 bytes: ends with "==", the last data char has 4 unused bits
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const c = g[g.length - 3]!;
    const flipped = alphabet[alphabet.indexOf(c) ^ 1]!;
    const nonCanonical = `${g.slice(0, -3)}${flipped}==`;
    expect(Buffer.from(nonCanonical, "base64").equals(Buffer.from(g, "base64"))).toBe(true);
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 3, nonCanonical), [key.pub]))).toBe("bad_signature_format");
  });

  test("tampered file is refused (ED and Ed)", () => {
    const bad = Buffer.from(FILE);
    bad[100] ^= 1;
    expect(reasonOf(() => verifyMinisign(bad, testMinisignSign(FILE, key), [key.pub]))).toBe("invalid_signature");
    expect(reasonOf(() => verifyMinisign(bad, testMinisignSign(FILE, key, { prehash: false }), [key.pub]))).toBe("invalid_signature");
  });

  test("tampered trusted comment is refused", () => {
    const sig = testMinisignSign(FILE, key, { comment: "manthan 1.2.3" });
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 2, "trusted comment: manthan 9.9.9"), [key.pub]))).toBe(
      "invalid_trusted_comment",
    );
  });

  test("switching ED to Ed (or back) on a valid signature is refused", () => {
    const sig = testMinisignSign(FILE, key);
    const raw = Buffer.from(sig.split("\n")[1]!, "base64");
    raw.write("Ed", 0, "latin1");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 1, raw.toString("base64")), [key.pub]))).toBe("invalid_signature");
  });

  test("unknown algorithm is refused", () => {
    const sig = testMinisignSign(FILE, key);
    const raw = Buffer.from(sig.split("\n")[1]!, "base64");
    raw.write("EX", 0, "latin1");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 1, raw.toString("base64")), [key.pub]))).toBe("bad_signature_format");
  });

  test("signature by an untrusted key id is refused", () => {
    const other = makeTestMinisignKey();
    expect(reasonOf(() => verifyMinisign(FILE, testMinisignSign(FILE, other), [key.pub]))).toBe("untrusted_key");
  });

  test("wrong key with the trusted key id is refused", () => {
    const impostor = makeTestMinisignKey(key.keyId);
    expect(reasonOf(() => verifyMinisign(FILE, testMinisignSign(FILE, impostor), [key.pub]))).toBe("invalid_signature");
  });

  test("signature line claiming another key id is refused", () => {
    const sig = testMinisignSign(FILE, key, { keyId: Buffer.alloc(8, 7) });
    expect(reasonOf(() => verifyMinisign(FILE, sig, [key.pub]))).toBe("untrusted_key");
  });

  test("bad global signature (replaced with another valid-length value) is refused", () => {
    const sig = testMinisignSign(FILE, key);
    const other = testMinisignSign(Buffer.from("x"), key).split("\n")[3]!;
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 3, other), [key.pub]))).toBe("invalid_trusted_comment");
  });

  test("trailing garbage and malformed lines are refused", () => {
    const sig = testMinisignSign(FILE, key);
    expect(reasonOf(() => verifyMinisign(FILE, `${sig}extra line\n`, [key.pub]))).toBe("bad_signature_format");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 1, `${sig.split("\n")[1]}AAAA`), [key.pub]))).toBe("bad_signature_format");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 3, `${sig.split("\n")[3]} x`), [key.pub]))).toBe("bad_signature_format");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 0, "comment"), [key.pub]))).toBe("bad_signature_format");
    expect(reasonOf(() => verifyMinisign(FILE, withLine(sig, 2, "trusted: x"), [key.pub]))).toBe("bad_signature_format");
    expect(reasonOf(() => parseMinisignSignature(""))).toBe("bad_signature_format");
  });

  test("rotation: any listed key verifies; duplicate key ids are refused as ambiguous", () => {
    const next = makeTestMinisignKey();
    expect(verifyMinisign(FILE, testMinisignSign(FILE, next), [key.pub, next.pub]).keyId).toBe(minisignKeyIdHex(next.keyId));
    expect(verifyMinisign(FILE, testMinisignSign(FILE, key), [key.pub, next.pub]).keyId).toBe(minisignKeyIdHex(key.keyId));
    expect(reasonOf(() => parseTrustedKeys([key.pub, key.pub]))).toBe("ambiguous_keys");
    const sameId = makeTestMinisignKey(key.keyId);
    expect(reasonOf(() => verifyMinisign(FILE, testMinisignSign(FILE, key), [key.pub, sameId.pub]))).toBe("ambiguous_keys");
  });

  test("empty trusted list verifies nothing", () => {
    expect(reasonOf(() => verifyMinisign(FILE, testMinisignSign(FILE, key), []))).toBe("untrusted_key");
  });
});

describe("SHA256SUMS", () => {
  const a = Buffer.from("a");
  const sha = (b: Buffer) => createHash("sha256").update(b).digest("hex");

  test("text and binary mode lines parse; hex is lower-cased", () => {
    const m = parseSha256Sums(`${sha(a).toUpperCase()}  manthan-darwin-arm64\n${sha(a)} *sbom.cdx.json\n`);
    expect(m.get("manthan-darwin-arm64")).toBe(sha(a));
    expect(m.get("sbom.cdx.json")).toBe(sha(a));
  });

  test("malformed, path, dot-only, duplicate and empty are refused", () => {
    expect(reasonOf(() => parseSha256Sums(`${sha(a)} manthan\n`))).toBe("bad_checksums");
    expect(reasonOf(() => parseSha256Sums(`${sha(a)}  ../manthan\n`))).toBe("bad_checksums");
    expect(reasonOf(() => parseSha256Sums(`${sha(a)}  ..\n`))).toBe("bad_checksums");
    expect(reasonOf(() => parseSha256Sums(`${sha(a)}  x\n${sha(a)}  x\n`))).toBe("bad_checksums");
    expect(reasonOf(() => parseSha256Sums(`${sha(a)}  x\n\n${sha(a)}  y\n`))).toBe("bad_checksums");
    expect(reasonOf(() => parseSha256Sums(""))).toBe("bad_checksums");
  });

  test("verifySignedChecksums: signature first, then the entries", () => {
    const key = makeTestMinisignKey();
    const sums = testSha256Sums([{ name: "manthan-darwin-arm64", data: a }]);
    const v = verifySignedChecksums({ sums: Buffer.from(sums), signature: testMinisignSign(sums, key), trustedKeys: [key.pub] });
    expect(v.sums.get("manthan-darwin-arm64")).toBe(sha(a));
    const swapped = sums.replace(sha(a), sha(Buffer.from("b")));
    expect(reasonOf(() => verifySignedChecksums({ sums: Buffer.from(swapped), signature: testMinisignSign(sums, key), trustedKeys: [key.pub] }))).toBe(
      "invalid_signature",
    );
  });
});

describe("cross-tool vector from the real minisign tool", () => {
  // Files: manthan-release.pub, SHA256SUMS, SHA256SUMS.minisig (default, prehashed) and
  // optionally SHA256SUMS.legacy.minisig (`minisign -S -l`).
  test("verifies when MANTHAN_MINISIGN_VECTOR_DIR is set; tampering then fails", () => {
    const dir = process.env.MANTHAN_MINISIGN_VECTOR_DIR?.trim();
    if (!dir) {
      // Compatibility with the real tool is unproven until a vector from the real tool is supplied.
      expect(dir ?? "").toBe("");
      return;
    }
    const pub = readFileSync(join(dir, "manthan-release.pub"), "utf8");
    const sums = readFileSync(join(dir, "SHA256SUMS"));
    const v = verifyMinisign(sums, readFileSync(join(dir, "SHA256SUMS.minisig"), "utf8"), [pub]);
    expect(v.prehashed).toBe(true);
    expect(v.trustedComment.length).toBeGreaterThan(0);
    const legacy = join(dir, "SHA256SUMS.legacy.minisig");
    if (existsSync(legacy)) expect(verifyMinisign(sums, readFileSync(legacy, "utf8"), [pub]).prehashed).toBe(false);
    const bad = Buffer.from(sums);
    bad[0] ^= 1;
    expect(reasonOf(() => verifyMinisign(bad, readFileSync(join(dir, "SHA256SUMS.minisig"), "utf8"), [pub]))).toBe("invalid_signature");
  });
});
