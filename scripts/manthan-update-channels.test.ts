/**
 * Release channels: public and commercial binaries have separate trust roots and update channels,
 * and neither ever switches. Also: the commercial connected decisions are unchanged while
 * COMMERCIAL_RELEASE_PUBKEYS is empty, the public manifest format, the build defines, and the
 * fail-closed signing modes. Throwaway keys only; temp folders only.
 */
import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ManthanUserError } from "../shared/manthan-cli-errors";
import { COMMERCIAL_RELEASE_PUBKEYS, PUBLIC_RELEASE_PUBKEYS, PUBLIC_REVOKED_KEY_IDS } from "../shared/manthan-release-trust";
import { distributionForBuild, isDevBuild, publicManifestTrustedCommentPrefix, releaseChannelForBuild } from "../shared/release-channels";
import { makeTestMinisignKey, testMinisignSign } from "../shared/testing/minisign-test-signer";
import { commercialNoAccountMessage, formatVersionLine, planUpdate } from "./manthan-node";
import {
  compareReleaseVersions,
  parseReleaseManifest,
  renderReleaseManifest,
  verifyReleaseManifest,
  type ReleaseManifest,
} from "./manthan-release-manifest";
import { resolveTrustedRelease, type ManthanReleaseArtifact } from "./manthan-self-update";
import { buildPublicManifest, runReleaseManifestCli, verifyPublicReleaseDir } from "./release-signing/release-manifest";
import { adhocSignMacBinary, PUBLIC_ADHOC_SIGN_IDENTIFIER, publicBuildDefines } from "./build-manthan-public";

const sha = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");
const STAMP = ["manthan", "build", "stamp"].join("-");

describe("channel is fixed by the build", () => {
  test("no define (source checkout) is commercial and a development build; defines win", () => {
    expect(distributionForBuild(null)).toBe("commercial");
    expect(releaseChannelForBuild(null)).toBe("commercial");
    expect(isDevBuild(null)).toBe(true);
    expect(releaseChannelForBuild("public")).toBe("public");
    expect(releaseChannelForBuild("commercial")).toBe("commercial");
    expect(isDevBuild("public")).toBe(false);
  });

  test("public build: always the public channel, a connected config never switches it", () => {
    for (const configState of ["valid", "absent", "invalid"] as const) {
      for (const local of [false, true]) {
        expect(planUpdate({ distribution: "public", local, connected: false, configState })).toEqual({ kind: "public" });
      }
      expect(planUpdate({ distribution: "public", local: false, connected: true, configState })).toEqual({ kind: "public-refuse-connected" });
    }
  });

  test("commercial build: never the public channel (no config, --local, invalid config)", () => {
    expect(planUpdate({ distribution: "commercial", local: false, connected: false, configState: "valid" })).toEqual({ kind: "commercial" });
    expect(planUpdate({ distribution: "commercial", local: false, connected: false, configState: "invalid" })).toEqual({ kind: "commercial" });
    expect(planUpdate({ distribution: "commercial", local: false, connected: true, configState: "absent" })).toEqual({ kind: "commercial" });
    expect(planUpdate({ distribution: "commercial", local: false, connected: false, configState: "absent" })).toEqual({ kind: "commercial-no-account", reason: "absent" });
    for (const configState of ["valid", "absent", "invalid"] as const) {
      const p = planUpdate({ distribution: "commercial", local: true, connected: false, configState });
      expect(p.kind).toBe("commercial-no-account");
    }
    const msg = commercialNoAccountMessage();
    expect(msg).not.toMatch(/github|releases\/latest|manthan-run/i);
    expect(msg).toContain("manthan configure");
  });

  test("public list: primary and backup keys; commercial list empty until its ceremony (enforcement stays off)", () => {
    expect(PUBLIC_RELEASE_PUBKEYS.length).toBe(2);
    expect(COMMERCIAL_RELEASE_PUBKEYS.length).toBe(0);
    expect(PUBLIC_REVOKED_KEY_IDS.length).toBe(0);
  });

  test("--version: commercial line unchanged; public prints version, stamp and channel", () => {
    expect(formatVersionLine("abc123", { distribution: "commercial" })).toBe("manthan 0.1.1 (abc123)");
    expect(formatVersionLine("abc123", { distribution: "public", version: "0.2.0", stamp: `${STAMP}:1800000000:abcdef1` })).toBe(
      "manthan 0.2.0 (abc123) built 2027-01-15T08:00:00Z abcdef1 channel=public",
    );
    // A build from an exported tree (no git) stamps the commit as "unknown": no commit is printed.
    expect(formatVersionLine("abc123", { distribution: "public", version: "0.1.0", stamp: `${STAMP}:1800000000:unknown` })).toBe(
      "manthan 0.1.0 (abc123) built 2027-01-15T08:00:00Z channel=public",
    );
    expect(formatVersionLine("abc123", { distribution: "commercial", stamp: `${STAMP}:1800000000:unknown` })).toBe("manthan 0.1.1 (abc123)");
  });
});

describe("commercial connected decisions are unchanged while COMMERCIAL_RELEASE_PUBKEYS is empty", () => {
  const BIN = Buffer.from("binary-bytes");
  const art = (over?: Partial<ManthanReleaseArtifact>): ManthanReleaseArtifact => ({
    id: "manthan-darwin-arm64",
    label: "Mac",
    arch: "arm64",
    os: "darwin",
    filename: "manthan-darwin-arm64",
    binaryName: "manthan-darwin-arm64",
    bytes: BIN.length,
    sha256: sha(BIN),
    downloadPath: "/x",
    ...over,
  });
  const manifest = (files: unknown[], extra: Record<string, unknown> = {}) => JSON.stringify({ schema: 1, commit: "c", createdAt: "2026-12-01T00:00:00Z", files, ...extra });
  const entry = { name: "manthan-darwin-arm64", bytes: BIN.length, sha256: sha(BIN) };
  const key = makeTestMinisignKey();
  const decide = (keys: readonly string[], a: ManthanReleaseArtifact, payload: { manifest?: string | null; signature?: string | null } | null) => {
    try {
      const r = resolveTrustedRelease({ artifact: a, releaseManifest: payload, trustedKeys: keys, lastVerifiedCreatedAt: "2026-12-05T00:00:00Z" });
      return `install sha256=${r.sha256} signed=${r.signed ? "yes" : "no"}`;
    } catch (err) {
      return err instanceof ManthanUserError ? `refuse ${err.manthan.detail}` : `throw ${String(err)}`;
    }
  };
  // Expected outcomes recorded from the release tree before the channel split (S-6 checks).
  const cases: Array<[string, ManthanReleaseArtifact, { manifest?: string | null; signature?: string | null } | null, string]> = [
    ["no manifest", art(), null, `install sha256=${sha(BIN)} signed=no`],
    ["unsigned matching manifest", art(), { manifest: manifest([entry]) }, `install sha256=${sha(BIN)} signed=no`],
    ["manifest with the new channel field", art(), { manifest: manifest([entry], { channel: "commercial" }) }, `install sha256=${sha(BIN)} signed=no`],
    ["signature present is ignored", art(), { manifest: manifest([entry]), signature: testMinisignSign(manifest([entry]), key) }, `install sha256=${sha(BIN)} signed=no`],
    ["sha mismatch", art(), { manifest: manifest([{ ...entry, sha256: sha("other") }]) }, "refuse release_verify:listing_mismatch"],
    ["size mismatch", art(), { manifest: manifest([{ ...entry, bytes: 1 }]) }, "refuse release_verify:listing_mismatch"],
    ["missing entry", art(), { manifest: manifest([]) }, "refuse release_verify:not_in_manifest"],
    ["malformed manifest", art(), { manifest: "not json" }, "refuse release_verify:bad_manifest"],
    ["unsafe binary name", art({ binaryName: "../x" }), null, "refuse release_verify:bad_manifest"],
    ["listing without sha", art({ sha256: "zz" }), null, "refuse release_verify:bad_manifest"],
  ];
  for (const [name, a, payload, want] of cases) {
    test(name, () => {
      const viaDefault = decide(COMMERCIAL_RELEASE_PUBKEYS, a, payload);
      const viaEmpty = decide([], a, payload);
      expect(viaDefault).toBe(viaEmpty);
      expect(viaDefault.replace(/ release_verify:(\w+).*/, " release_verify:$1")).toBe(want);
    });
  }
});

describe("public release manifest", () => {
  const BIN = Buffer.from(`bin ${STAMP}:1800000000:abcdef1`);
  const m: ReleaseManifest = {
    schema: 2,
    channel: "public",
    version: "0.2.0",
    buildStamp: `${STAMP}:1800000000:abcdef1`,
    createdAt: "2027-01-15T08:00:00Z",
    revokedKeys: [],
    artifacts: [{ name: "manthan-darwin-arm64", os: "darwin", arch: "arm64", sha256: sha(BIN), size: BIN.length }],
  };

  test("render is deterministic, one artifact per line, and parses back", () => {
    const t = renderReleaseManifest(m);
    expect(renderReleaseManifest(m)).toBe(t);
    expect(t).toContain(`    {"name":"manthan-darwin-arm64","os":"darwin","arch":"arm64","sha256":"${sha(BIN)}","size":${BIN.length}}\n`);
    expect(parseReleaseManifest(t)).toEqual(m);
  });

  test("strict parse refuses unknown fields, bad versions, bad stamps, duplicates", () => {
    const t = renderReleaseManifest(m);
    const bad = (x: string) => () => parseReleaseManifest(x);
    expect(bad(t.replace('"schema": 2', '"schema": 1'))).toThrow();
    expect(bad(t.replace('"version": "0.2.0"', '"version": "v0.2"'))).toThrow();
    expect(bad(t.replace(`${STAMP}:1800000000`, "x:1"))).toThrow();
    expect(bad(t.replace('"revokedKeys": []', '"revokedKeys": [], "extra": 1'))).toThrow();
    expect(bad(renderReleaseManifest({ ...m, artifacts: [m.artifacts[0]!, m.artifacts[0]!] }))).toThrow();
  });

  test("version order is semantic", () => {
    expect(compareReleaseVersions("0.10.0", "0.9.9")).toBe(1);
    expect(compareReleaseVersions("1.0.0-rc.1", "1.0.0")).toBe(-1);
    expect(compareReleaseVersions("1.0.0-rc.2", "1.0.0-rc.10")).toBe(-1);
    expect(compareReleaseVersions("1.2.3", "1.2.3")).toBe(0);
  });

  test("verify: right channel only, prefix binds the version, the build's own key list only", () => {
    const pub = makeTestMinisignKey();
    const com = makeTestMinisignKey();
    const t = renderReleaseManifest(m);
    const sig = testMinisignSign(t, pub, { comment: publicManifestTrustedCommentPrefix("0.2.0") });
    const base = { manifest: Buffer.from(t), trustedKeys: [pub.pub], os: "darwin", arch: "arm64" } as const;
    expect(verifyReleaseManifest({ ...base, signature: sig, channel: "public" }).artifact.sha256).toBe(sha(BIN));
    const reason = (f: () => unknown) => {
      try {
        f();
        return "accepted";
      } catch (e) {
        return (e as { reason?: string }).reason;
      }
    };
    expect(reason(() => verifyReleaseManifest({ ...base, signature: sig, channel: "commercial" }))).toBe("channel_mismatch");
    expect(reason(() => verifyReleaseManifest({ ...base, signature: sig, channel: "public", trustedKeys: [com.pub] }))).toBe("untrusted_key");
    expect(reason(() => verifyReleaseManifest({ ...base, signature: null, channel: "public" }))).toBe("missing_signature");
    expect(reason(() => verifyReleaseManifest({ ...base, signature: sig, channel: "public", arch: "x64" }))).toBe("wrong_arch");
  });

  test("release-manifest.ts write reads the stamp from the binary; verify checks everything; empty key list refused", () => {
    const dir = mkdtempSync(join(tmpdir(), "manthan-relman-"));
    try {
      const bin = join(dir, "manthan-darwin-arm64");
      writeFileSync(bin, BIN);
      const built = buildPublicManifest({ version: "0.2.0", createdAt: "2027-01-15T08:00:00Z", artifacts: [{ path: bin, os: "darwin", arch: "arm64" }] });
      expect(built.manifest.buildStamp).toBe(`${STAMP}:1800000000:abcdef1`);
      expect(built.trustedComment).toBe("manthan-run release channel=public version=0.2.0");
      writeFileSync(join(dir, "manthan-release-manifest.json"), built.text);
      const k = makeTestMinisignKey();
      writeFileSync(join(dir, "manthan-release-manifest.json.minisig"), testMinisignSign(built.text, k, { comment: built.trustedComment }));
      expect(verifyPublicReleaseDir({ dir, trustedKeys: [k.pub], version: "0.2.0" }).checked).toEqual(["manthan-darwin-arm64"]);
      expect(() => verifyPublicReleaseDir({ dir, trustedKeys: [] })).toThrow(/PUBLIC_RELEASE_PUBKEYS is empty/);
      writeFileSync(bin, Buffer.concat([BIN, Buffer.from("x")]));
      expect(() => verifyPublicReleaseDir({ dir, trustedKeys: [k.pub] })).toThrow(/does not match/);
      const err: string[] = [];
      expect(runReleaseManifestCli(["check-trust"], () => {}, (s) => err.push(s))).toBe(0); // primary and backup embedded
      expect(err.join()).not.toContain("PUBLIC_RELEASE_PUBKEYS is empty");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("build defines and fail-closed signing", () => {
  const root = join(import.meta.dir, "..");

  test("the commercial pack defines commercial; the public build defines public, version and stamp", () => {
    const pack = readFileSync(join(root, "scripts/pack-manthan-node.sh"), "utf8");
    expect(pack).toContain(`DISTRIBUTION_DEFINE=(--define 'MANTHAN_DISTRIBUTION="commercial"')`);
    expect(pack).toContain('"${DISTRIBUTION_DEFINE[@]}" "${RELEASE_DEFINE[@]}" --outfile');
    const d = publicBuildDefines({ version: "0.2.0", epoch: 1800000000, commit: "abcdef1" });
    expect(d).toContain('MANTHAN_DISTRIBUTION="public"');
    expect(d).toContain('MANTHAN_VERSION="0.2.0"');
    expect(d).toContain(`MANTHAN_BUILD_STAMP="${STAMP}:1800000000:abcdef1"`);
    expect(d).toContain('process.env.MANTHAN_BUILD_KIND="release"');
    expect(() => publicBuildDefines({ version: "0.2", epoch: 1800000000, commit: "a" })).toThrow();
    if (existsSync(join(root, "oss/export.ts"))) {
      expect(readFileSync(join(root, "oss/export.ts"), "utf8")).toContain('scripts.build = "bun scripts/build-manthan-public.ts"');
    } else {
      expect(JSON.parse(readFileSync(join(root, "package.json"), "utf8")).scripts.build).toBe("bun scripts/build-manthan-public.ts");
    }
  });

  test("the public release workflow fails closed: trust check, signed manifest, verify before release, re-verify on publish", () => {
    const wf = join(root, "oss/public/.github/workflows");
    if (!existsSync(wf)) return; // public tree: the workflows live at .github/workflows
    const rel = readFileSync(join(wf, "release.yml"), "utf8");
    expect(rel).toContain("release-manifest.ts check-trust");
    expect(rel).toContain("release-manifest.ts write");
    expect(rel).toContain('-t "manthan-run release channel=public version=${VERSION}"');
    expect(rel).toContain("needs: [build, sign, verify]");
    const ver = readFileSync(join(wf, "release-verify.yml"), "utf8");
    expect(ver).toContain("types: [published]");
    expect(ver).toContain("--draft=true");
  });

  test("sign-release.sh: MANTHAN_REQUIRE_SIGNED_MANIFEST=1 without a key fails and writes nothing; default unchanged", () => {
    const sign = join(root, "scripts/mac-signing/sign-release.sh");
    if (!existsSync(sign)) return; // not in the public tree
    const dir = mkdtempSync(join(tmpdir(), "manthan-signreq-"));
    try {
      const bin = join(dir, "manthan-darwin-arm64");
      writeFileSync(bin, "x");
      const env = { ...process.env, MANTHAN_MINISIGN_KEY: "" };
      const ok = Bun.spawnSync(["bash", sign, "manifest", dir, bin], { env });
      expect(ok.exitCode).toBe(0);
      expect(JSON.parse(readFileSync(join(dir, "manthan-release.json"), "utf8")).channel).toBe("commercial");
      rmSync(join(dir, "manthan-release.json"));
      const req = Bun.spawnSync(["bash", sign, "manifest", dir, bin], { env: { ...env, MANTHAN_REQUIRE_SIGNED_MANIFEST: "1" } });
      expect(req.exitCode).toBe(1);
      expect(existsSync(join(dir, "manthan-release.json"))).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("public build: ad hoc signature", () => {
  test("off macOS nothing runs", () => {
    expect(adhocSignMacBinary("/nonexistent/manthan", "linux")).toBeNull();
  });

  test.if(process.platform === "darwin")("re-signs ad hoc with a fixed identifier, verifies, and is deterministic", () => {
    const dir = mkdtempSync(join(tmpdir(), "manthan-adhoc-"));
    try {
      const a = join(dir, "manthan");
      const b = join(dir, "other-name");
      // A Mach-O whose existing signature is broken after an append, like a compiled Bun binary.
      for (const f of [a, b]) {
        writeFileSync(f, readFileSync("/usr/bin/true"));
        require("node:fs").chmodSync(f, 0o755);
      }
      expect(adhocSignMacBinary(a)).toBeNull();
      expect(adhocSignMacBinary(b)).toBeNull();
      const { spawnSync } = require("node:child_process") as typeof import("node:child_process");
      expect(spawnSync("codesign", ["-v", a]).status).toBe(0);
      const info = spawnSync("codesign", ["-dv", a], { encoding: "utf8" }).stderr;
      expect(info).toContain(`Identifier=${PUBLIC_ADHOC_SIGN_IDENTIFIER}`);
      expect(info).toContain("Signature=adhoc");
      expect(sha(readFileSync(a))).toBe(sha(readFileSync(b)));
      // (System binaries are arm64e and do not run ad hoc signed; the compiled binary is run by the build check.)
      expect(adhocSignMacBinary(join(dir, "missing"))).toContain("codesign --sign - failed");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
