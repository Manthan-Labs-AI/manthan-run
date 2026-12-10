#!/usr/bin/env bun
/**
 * Verify downloaded Manthan release files, offline, with the same verifier `manthan update` uses.
 *
 *   bun scripts/release-signing/verify-release.ts --pub manthan-release.pub <dir>
 *   bun scripts/release-signing/verify-release.ts --pub RWQ... --pub RWR... <dir> [--allow-missing]
 *
 * <dir> holds SHA256SUMS, SHA256SUMS.minisig and the release files. The script:
 *   1. verifies the minisign signature of SHA256SUMS (file signature and trusted comment) against
 *      the given public keys (any one; with no --pub, the keys embedded in this source tree);
 *   2. checks the sha256 of every file SHA256SUMS lists. A listed file that is missing fails,
 *      unless --allow-missing (then only the files present are checked, at least one).
 * Exit 0 only when everything verifies. Prints the signing key id and the trusted comment.
 * No network. Nothing is written.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { PUBLIC_RELEASE_PUBKEYS } from "../../shared/manthan-release-trust";
import { ReleaseVerifyError, verifySignedChecksums } from "../../shared/minisign";

export type VerifyReleaseResult = {
  keyId: string;
  trustedComment: string;
  checked: Array<{ name: string; sha256: string }>;
  missing: string[];
};

/** A `--pub` value: a path to a `.pub` file, or the base64 key line itself. */
export function readPublicKeyArg(arg: string): string {
  if (/^RW[A-Za-z0-9+/=]+$/.test(arg.trim()) && !existsSync(arg)) return arg.trim();
  return readFileSync(arg, "utf8");
}

export function verifyReleaseDir(opts: { dir: string; trustedKeys: readonly string[]; allowMissing?: boolean }): VerifyReleaseResult {
  if (opts.trustedKeys.length === 0) {
    throw new ReleaseVerifyError("bad_public_key", "No release public key given (use --pub).");
  }
  const sumsPath = join(opts.dir, "SHA256SUMS");
  const sigPath = join(opts.dir, "SHA256SUMS.minisig");
  if (!existsSync(sumsPath)) throw new ReleaseVerifyError("missing_manifest", `${sumsPath} not found.`);
  if (!existsSync(sigPath)) throw new ReleaseVerifyError("missing_signature", `${sigPath} not found.`);
  const v = verifySignedChecksums({
    sums: readFileSync(sumsPath),
    signature: readFileSync(sigPath, "utf8"),
    trustedKeys: opts.trustedKeys,
  });
  const checked: VerifyReleaseResult["checked"] = [];
  const missing: string[] = [];
  for (const [name, want] of v.sums) {
    const p = join(opts.dir, name);
    if (!existsSync(p)) {
      missing.push(name);
      continue;
    }
    const got = createHash("sha256").update(readFileSync(p)).digest("hex");
    if (got !== want) {
      throw new ReleaseVerifyError("listing_mismatch", `${name}: sha256 ${got} does not match the signed SHA256SUMS (${want}).`);
    }
    checked.push({ name, sha256: got });
  }
  if (missing.length && !opts.allowMissing) {
    throw new ReleaseVerifyError("not_in_manifest", `Listed in SHA256SUMS but not in ${opts.dir}: ${missing.join(", ")}.`);
  }
  if (checked.length === 0) throw new ReleaseVerifyError("not_in_manifest", "No listed release file was found to check.");
  return { keyId: v.keyId, trustedComment: v.trustedComment, checked, missing };
}

export function runVerifyReleaseCli(argv: string[], log: (s: string) => void = console.log, err: (s: string) => void = console.error): number {
  const pubs: string[] = [];
  let dir = "";
  let allowMissing = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--pub") {
      const v = argv[++i];
      if (!v) {
        err("--pub needs a value");
        return 2;
      }
      pubs.push(v);
    } else if (a === "--allow-missing") {
      allowMissing = true;
    } else if (a === "-h" || a === "--help") {
      log("usage: bun scripts/release-signing/verify-release.ts [--pub <file|RW...>]... [--allow-missing] <dir>");
      return 0;
    } else if (!dir && !a.startsWith("-")) {
      dir = a;
    } else {
      err(`unexpected argument ${a}`);
      return 2;
    }
  }
  if (!dir) {
    err("usage: bun scripts/release-signing/verify-release.ts [--pub <file|RW...>]... [--allow-missing] <dir>");
    return 2;
  }
  try {
    const keys = pubs.length ? pubs.map(readPublicKeyArg) : [...PUBLIC_RELEASE_PUBKEYS];
    const r = verifyReleaseDir({ dir, trustedKeys: keys, allowMissing });
    log(`signature OK  key ${r.keyId}`);
    log(`trusted comment: ${r.trustedComment}`);
    for (const c of r.checked) log(`OK       ${c.name}  ${c.sha256}`);
    for (const m of r.missing) log(`MISSING  ${m} (not checked)`);
    return 0;
  } catch (e) {
    if (e instanceof ReleaseVerifyError) {
      err(`FAILED (${e.reason}): ${e.message}`);
      return 1;
    }
    err(`FAILED: ${e instanceof Error ? e.message : String(e)}`);
    return 1;
  }
}

if (import.meta.main) {
  process.exit(runVerifyReleaseCli(process.argv.slice(2)));
}
