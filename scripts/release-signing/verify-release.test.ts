/**
 * Standalone release verifier. Throwaway test keys only; everything in a temp folder.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ReleaseVerifyError } from "../../shared/minisign";
import { makeTestMinisignKey, testMinisignSign, testSha256Sums } from "../../shared/testing/minisign-test-signer";
import { runVerifyReleaseCli, verifyReleaseDir } from "./verify-release";

const FILES = [
  { name: "manthan-1.2.3-darwin-arm64.tar.gz", data: Buffer.from("tarball bytes") },
  { name: "manthan-darwin-arm64", data: Buffer.from("binary bytes") },
  { name: "sbom.cdx.json", data: Buffer.from("{}") },
];

let dir = "";
const key = makeTestMinisignKey();

function writeRelease(signWith = key): void {
  for (const f of FILES) writeFileSync(join(dir, f.name), f.data);
  const sums = testSha256Sums(FILES);
  writeFileSync(join(dir, "SHA256SUMS"), sums);
  writeFileSync(join(dir, "SHA256SUMS.minisig"), testMinisignSign(sums, signWith, { comment: "manthan 1.2.3 2026-12-06" }));
}

function reasonOf(fn: () => unknown): string {
  try {
    fn();
  } catch (err) {
    if (err instanceof ReleaseVerifyError) return err.reason;
    throw err;
  }
  return "accepted";
}

function cli(args: string[]): { code: number; out: string[]; err: string[] } {
  const out: string[] = [];
  const err: string[] = [];
  const code = runVerifyReleaseCli(args, (s) => out.push(s), (s) => err.push(s));
  return { code, out, err };
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "manthan-verify-release-"));
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));

describe("verify-release", () => {
  test("good release: every listed file checked, signer and trusted comment reported", () => {
    writeRelease();
    const r = verifyReleaseDir({ dir, trustedKeys: [key.pub] });
    expect(r.checked.map((c) => c.name).sort()).toEqual(FILES.map((f) => f.name).sort());
    expect(r.trustedComment).toBe("manthan 1.2.3 2026-12-06");
    expect(r.missing).toEqual([]);
  });

  test("tampered file: refused", () => {
    writeRelease();
    writeFileSync(join(dir, "manthan-darwin-arm64"), "evil");
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [key.pub] }))).toBe("listing_mismatch");
  });

  test("tampered SHA256SUMS: refused", () => {
    writeRelease();
    writeFileSync(join(dir, "SHA256SUMS"), testSha256Sums([{ name: "manthan-darwin-arm64", data: Buffer.from("evil") }]));
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [key.pub] }))).toBe("invalid_signature");
  });

  test("wrong key: refused", () => {
    writeRelease(makeTestMinisignKey());
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [key.pub] }))).toBe("untrusted_key");
  });

  test("missing listed file fails unless --allow-missing; missing signature fails", () => {
    writeRelease();
    unlinkSync(join(dir, "sbom.cdx.json"));
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [key.pub] }))).toBe("not_in_manifest");
    expect(verifyReleaseDir({ dir, trustedKeys: [key.pub], allowMissing: true }).missing).toEqual(["sbom.cdx.json"]);
    unlinkSync(join(dir, "SHA256SUMS.minisig"));
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [key.pub] }))).toBe("missing_signature");
  });

  test("no key given and none embedded: refused", () => {
    writeRelease();
    expect(reasonOf(() => verifyReleaseDir({ dir, trustedKeys: [] }))).toBe("bad_public_key");
    expect(cli([dir]).code).toBe(1);
  });

  test("CLI: --pub as a .pub file path or as the key line; exit codes", () => {
    writeRelease();
    const pubPath = join(dir, "manthan-release.pub");
    writeFileSync(pubPath, key.pubFile);
    const ok = cli(["--pub", pubPath, dir]);
    expect(ok.code).toBe(0);
    expect(ok.out[0]).toStartWith("signature OK  key ");
    expect(ok.out).toContain("trusted comment: manthan 1.2.3 2026-12-06");
    expect(cli(["--pub", key.pub, dir]).code).toBe(0);
    const other = makeTestMinisignKey();
    const bad = cli(["--pub", other.pub, dir]);
    expect(bad.code).toBe(1);
    expect(bad.err[0]).toStartWith("FAILED (untrusted_key)");
    expect(cli([]).code).toBe(2);
    expect(cli(["--pub"]).code).toBe(2);
  });
});
