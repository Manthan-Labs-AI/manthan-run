#!/usr/bin/env bun
/**
 * Write and verify the signed public release manifest (scripts/manthan-release-manifest.ts).
 *
 *   bun scripts/release-signing/release-manifest.ts write --out <file> --version <v> \
 *       --created-at <ISO> --artifact <path>:<os>:<arch> [--artifact ...] [--revoked <KEYID> ...]
 *   bun scripts/release-signing/release-manifest.ts verify --dir <dir> [--pub <file|RW...> ...] \
 *       [--version <v>] [--allow-missing]
 *   bun scripts/release-signing/release-manifest.ts check-trust
 *
 * write   The build stamp is read from the first artifact's bytes (exactly one stamp required), so
 *         the signed manifest names the stamp the binary really carries. The channel is always
 *         "public": this tool never writes a commercial manifest. Nothing is signed here; the
 *         signature is made with minisign and the trusted comment printed by `write`.
 * verify  <dir> holds manthan-release-manifest.json, its .minisig and the artifacts. Checks the
 *         signature with the given keys, or with PUBLIC_RELEASE_PUBKEYS of this source tree (refused
 *         when that list is empty), channel "public", the trusted comment, the version (when
 *         given), and the size and sha256 of every artifact present (all, unless --allow-missing).
 * check-trust  Exit 1 when PUBLIC_RELEASE_PUBKEYS is empty (the release workflow fails closed).
 *
 * No network. `verify` and `check-trust` write nothing.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { PUBLIC_RELEASE_PUBKEYS, PUBLIC_REVOKED_KEY_IDS } from "../../shared/manthan-release-trust";
import { parseTrustedKeys, ReleaseVerifyError, verifyMinisign } from "../../shared/minisign";
import { publicManifestTrustedCommentPrefix } from "../../shared/release-channels";
import { readBuildStampFromBytes } from "../manthan-build-stamp";
import {
  isReleaseVersion,
  parseReleaseManifest,
  RELEASE_MANIFEST_NAME,
  RELEASE_MANIFEST_SIG_NAME,
  renderReleaseManifest,
  type ReleaseManifest,
  type ReleaseManifestArtifact,
} from "../manthan-release-manifest";
import { readPublicKeyArg } from "./verify-release";

export function buildPublicManifest(opts: {
  version: string;
  createdAt: string;
  artifacts: Array<{ path: string; os: string; arch: string }>;
  revokedKeys?: string[];
}): { manifest: ReleaseManifest; text: string; trustedComment: string } {
  if (!isReleaseVersion(opts.version)) throw new Error(`--version ${opts.version} is not a release version`);
  if (opts.artifacts.length === 0) throw new Error("at least one --artifact is required");
  const first = readBuildStampFromBytes(readFileSync(opts.artifacts[0]!.path));
  if (first.ambiguous || !first.stamp) throw new Error(`${opts.artifacts[0]!.path} must carry exactly one build stamp`);
  const buildStamp = `${["manthan", "build", "stamp"].join("-")}:${first.stamp.epoch}:${first.stamp.commit}`;
  const artifacts: ReleaseManifestArtifact[] = opts.artifacts.map((a) => {
    const bytes = readFileSync(a.path);
    return { name: basename(a.path), os: a.os, arch: a.arch, sha256: createHash("sha256").update(bytes).digest("hex"), size: bytes.byteLength };
  });
  const manifest: ReleaseManifest = {
    schema: 2,
    channel: "public",
    version: opts.version,
    buildStamp,
    createdAt: opts.createdAt,
    revokedKeys: [...new Set([...(opts.revokedKeys ?? []), ...PUBLIC_REVOKED_KEY_IDS])].sort(),
    artifacts,
  };
  const text = renderReleaseManifest(manifest);
  parseReleaseManifest(text); // the writer never produces what the reader refuses
  return { manifest, text, trustedComment: publicManifestTrustedCommentPrefix(opts.version) };
}

export function verifyPublicReleaseDir(opts: {
  dir: string;
  trustedKeys: readonly string[];
  version?: string;
  allowMissing?: boolean;
}): { keyId: string; trustedComment: string; manifest: ReleaseManifest; checked: string[] } {
  if (opts.trustedKeys.length === 0) {
    throw new ReleaseVerifyError("no_release_key", "No public release key: PUBLIC_RELEASE_PUBKEYS is empty and no --pub was given.");
  }
  parseTrustedKeys(opts.trustedKeys);
  const mPath = join(opts.dir, RELEASE_MANIFEST_NAME);
  const sPath = join(opts.dir, RELEASE_MANIFEST_SIG_NAME);
  if (!existsSync(mPath)) throw new ReleaseVerifyError("missing_manifest", `${mPath} not found.`);
  if (!existsSync(sPath)) throw new ReleaseVerifyError("missing_signature", `${sPath} not found.`);
  const bytes = readFileSync(mPath);
  const v = verifyMinisign(bytes, readFileSync(sPath, "utf8"), opts.trustedKeys);
  const manifest = parseReleaseManifest(bytes.toString("utf8"));
  if (manifest.revokedKeys.includes(v.keyId) || PUBLIC_REVOKED_KEY_IDS.includes(v.keyId)) {
    throw new ReleaseVerifyError("revoked_key", `Signed by revoked key ${v.keyId}.`);
  }
  if (manifest.channel !== "public") throw new ReleaseVerifyError("channel_mismatch", `Manifest channel is ${manifest.channel}, not public.`);
  const prefix = publicManifestTrustedCommentPrefix(manifest.version);
  if (v.trustedComment !== prefix && !v.trustedComment.startsWith(`${prefix} `)) {
    throw new ReleaseVerifyError("trusted_comment_mismatch", `Trusted comment ${JSON.stringify(v.trustedComment)} does not start with ${JSON.stringify(prefix)}.`);
  }
  if (opts.version && manifest.version !== opts.version) {
    throw new ReleaseVerifyError("bad_manifest", `Manifest version ${manifest.version} is not ${opts.version}.`);
  }
  const checked: string[] = [];
  for (const a of manifest.artifacts) {
    const p = join(opts.dir, a.name);
    if (!existsSync(p)) {
      if (opts.allowMissing) continue;
      throw new ReleaseVerifyError("not_in_manifest", `${a.name} is listed but missing from ${opts.dir}.`);
    }
    const size = statSync(p).size;
    const sha = createHash("sha256").update(readFileSync(p)).digest("hex");
    if (size !== a.size || sha !== a.sha256) {
      throw new ReleaseVerifyError("listing_mismatch", `${a.name}: ${size} bytes sha256 ${sha} does not match the signed manifest (${a.size} bytes, ${a.sha256}).`);
    }
    checked.push(a.name);
  }
  if (checked.length === 0) throw new ReleaseVerifyError("not_in_manifest", "No listed artifact was found to check.");
  return { keyId: v.keyId, trustedComment: v.trustedComment, manifest, checked };
}

export function runReleaseManifestCli(argv: string[], log = console.log, err = console.error): number {
  const [cmd, ...rest] = argv;
  const multi = (name: string) => rest.flatMap((a, i) => (a === name && rest[i + 1] ? [rest[i + 1]!] : []));
  const one = (name: string) => multi(name)[0];
  try {
    if (cmd === "check-trust") {
      if (PUBLIC_RELEASE_PUBKEYS.length === 0) {
        err("PUBLIC_RELEASE_PUBKEYS is empty: a public release cannot be verified by its own updater, so it is not published.");
        return 1;
      }
      parseTrustedKeys(PUBLIC_RELEASE_PUBKEYS);
      log(`public release keys: ${PUBLIC_RELEASE_PUBKEYS.length}`);
      return 0;
    }
    if (cmd === "write") {
      const out = one("--out");
      const version = one("--version");
      const createdAt = one("--created-at");
      if (!out || !version || !createdAt) {
        err("write needs --out, --version and --created-at");
        return 2;
      }
      const artifacts = multi("--artifact").map((spec) => {
        const m = /^(.+):([a-z0-9]+):([a-z0-9_]+)$/.exec(spec);
        if (!m) throw new Error(`--artifact ${spec}: expected <path>:<os>:<arch>`);
        return { path: m[1]!, os: m[2]!, arch: m[3]! };
      });
      const r = buildPublicManifest({ version, createdAt, artifacts, revokedKeys: multi("--revoked") });
      writeFileSync(out, r.text);
      log(`wrote ${out}`);
      log(`trusted comment: ${r.trustedComment}`);
      return 0;
    }
    if (cmd === "verify") {
      const dir = one("--dir");
      if (!dir) {
        err("verify needs --dir");
        return 2;
      }
      const pubs = multi("--pub");
      const keys = pubs.length ? pubs.map(readPublicKeyArg) : [...PUBLIC_RELEASE_PUBKEYS];
      const r = verifyPublicReleaseDir({ dir, trustedKeys: keys, version: one("--version"), allowMissing: rest.includes("--allow-missing") });
      log(`OK: release ${r.manifest.version} (channel ${r.manifest.channel}) signed by key ${r.keyId}`);
      log(`trusted comment: ${r.trustedComment}`);
      for (const n of r.checked) log(`  ${n}`);
      return 0;
    }
    err("usage: release-manifest.ts write|verify|check-trust ...");
    return 2;
  } catch (e) {
    err(e instanceof ReleaseVerifyError ? `REFUSED (${e.reason}): ${e.message}` : `error: ${e instanceof Error ? e.message : String(e)}`);
    return 1;
  }
}

if (import.meta.main) process.exit(runReleaseManifestCli(process.argv.slice(2)));
