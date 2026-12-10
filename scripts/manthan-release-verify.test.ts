/**
 * Signed release manifest verification for `manthan update`.
 * Every key here is a throwaway Ed25519 pair generated in the test; nothing is read from disk
 * and no real release key exists in the repo.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { createHash, generateKeyPairSync, randomBytes, sign as edSign, type KeyObject } from "node:crypto";
import { existsSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ManthanUserError } from "../shared/manthan-cli-errors";
import { COMMERCIAL_RELEASE_PUBKEYS, PUBLIC_RELEASE_PUBKEYS } from "../shared/manthan-release-trust";
import {
  parseMinisignPublicKey,
  ReleaseVerifyError,
  verifyMinisign,
  verifySignedRelease,
} from "./manthan-release-verify";
import {
  releaseVerificationNote,
  runManthanSelfUpdate,
  smokeCheckManthanBinary,
  type ManthanReleaseArtifact,
  type ReplaceFs,
} from "./manthan-self-update";

type TestKey = { pub: string; privateKey: KeyObject; keyId: Buffer };

function makeKey(keyId: Buffer = randomBytes(8)): TestKey {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const raw = Buffer.from(String(publicKey.export({ format: "jwk" }).x), "base64url");
  const pub = Buffer.concat([Buffer.from("Ed"), keyId, raw]).toString("base64");
  return { pub, privateKey, keyId };
}

/** Same layout minisign -S writes (prehashed "ED" by default, legacy "Ed" with prehash false). */
function minisign(message: string | Buffer, key: TestKey, opts?: { prehash?: boolean; comment?: string }): string {
  const prehash = opts?.prehash ?? true;
  const comment = opts?.comment ?? "manthan-commercial 0123abcd";
  const msg = Buffer.from(message);
  const data = prehash ? createHash("blake2b512").update(msg).digest() : msg;
  const sig = edSign(null, data, key.privateKey);
  const line2 = Buffer.concat([Buffer.from(prehash ? "ED" : "Ed"), key.keyId, sig]).toString("base64");
  const global = edSign(null, Buffer.concat([sig, Buffer.from(comment)]), key.privateKey).toString("base64");
  return `untrusted comment: signature from minisign secret key\n${line2}\ntrusted comment: ${comment}\n${global}\n`;
}

const sha = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

function manifestFor(files: Array<{ name: string; data: Buffer }>, createdAt = "2026-11-27T06:00:00Z"): string {
  return `${JSON.stringify(
    {
      schema: 1,
      channel: "commercial",
      commit: "0123abcd",
      createdAt,
      files: files.map((f) => ({ name: f.name, bytes: f.data.length, sha256: sha(f.data) })),
    },
    null,
    2,
  )}\n`;
}

const NAME = "manthan-darwin-arm64";
const NEW_BIN = Buffer.from("#!/bin/sh\necho manthan-new\n".repeat(64));
const OLD_BIN = Buffer.from("#!/bin/sh\necho manthan-old\n");

function reasonOf(fn: () => unknown): string {
  try {
    fn();
  } catch (err) {
    if (err instanceof ReleaseVerifyError) return err.reason;
    throw err;
  }
  return "accepted";
}

describe("minisign verification (unit)", () => {
  const key = makeKey();
  const manifest = manifestFor([{ name: NAME, data: NEW_BIN }]);

  test("valid prehashed (ED) signature is accepted and returns the signed entry", () => {
    const r = verifySignedRelease({ payload: { manifest, signature: minisign(manifest, key) }, trustedKeys: [key.pub], binaryName: NAME });
    expect(r.file).toEqual({ name: NAME, bytes: NEW_BIN.length, sha256: sha(NEW_BIN) });
    expect(r.createdAt).toBe("2026-11-27T06:00:00Z");
    expect(r.keyId).toBe(Buffer.from(key.keyId).reverse().toString("hex").toUpperCase());
  });

  test("legacy (Ed) signature over the raw file is accepted", () => {
    expect(verifyMinisign(Buffer.from(manifest), minisign(manifest, key, { prehash: false }), [key.pub]).trustedComment).toBe(
      "manthan-commercial 0123abcd",
    );
  });

  test("a full .pub file (with untrusted comment line) parses like the bare key line", () => {
    const file = `untrusted comment: minisign public key ${parseMinisignPublicKey(key.pub).keyIdHex}\n${key.pub}\n`;
    expect(parseMinisignPublicKey(file).keyIdHex).toBe(parseMinisignPublicKey(key.pub).keyIdHex);
  });

  test("rotation: any trusted key with the matching key id verifies", () => {
    const other = makeKey();
    expect(verifyMinisign(Buffer.from(manifest), minisign(manifest, key), [other.pub, key.pub]).keyId).toBeTruthy();
  });

  test("primary and backup are independent authorities: either alone verifies, neither replaces the other", () => {
    const primary = makeKey();
    const backup = makeKey();
    const trust = [primary.pub, backup.pub];
    const byPrimary = minisign(manifest, primary);
    const byBackup = minisign(manifest, backup);
    expect(verifyMinisign(Buffer.from(manifest), byPrimary, trust).keyId).toBe(parseMinisignPublicKey(primary.pub).keyIdHex);
    expect(verifyMinisign(Buffer.from(manifest), byBackup, trust).keyId).toBe(parseMinisignPublicKey(backup.pub).keyIdHex);
    // A signature by one key is never accepted on the strength of the other.
    expect(() => verifyMinisign(Buffer.from(manifest), byPrimary, [backup.pub])).toThrow();
    expect(() => verifyMinisign(Buffer.from(manifest), byBackup, [primary.pub])).toThrow();
  });

  test("rejection matrix", () => {
    const sig = minisign(manifest, key);
    const tamperedManifest = manifest.replace(sha(NEW_BIN), sha(OLD_BIN));
    const stranger = makeKey();
    const impostor = makeKey(key.keyId); // same key id, different secret key
    const lines = sig.split("\n");
    const badComment = [lines[0], lines[1], "trusted comment: manthan evil", lines[3], ""].join("\n");
    const run = (payload: { manifest?: string | null; signature?: string | null } | null, keys = [key.pub], name = NAME) =>
      reasonOf(() => verifySignedRelease({ payload, trustedKeys: keys, binaryName: name }));

    expect(run({ manifest: tamperedManifest, signature: sig })).toBe("invalid_signature");
    expect(run({ manifest, signature: minisign(manifest, stranger) })).toBe("untrusted_key");
    expect(run({ manifest, signature: minisign(manifest, impostor) })).toBe("invalid_signature");
    expect(run({ manifest, signature: null })).toBe("missing_signature");
    expect(run({ manifest, signature: "" })).toBe("missing_signature");
    expect(run(null)).toBe("missing_manifest");
    expect(run({ manifest: null, signature: sig })).toBe("missing_manifest");
    expect(run({ manifest, signature: badComment })).toBe("invalid_trusted_comment");
    expect(run({ manifest, signature: "untrusted comment: x\nnot base64!\n" })).toBe("bad_signature_format");
    expect(run({ manifest, signature: sig }, [key.pub], "manthan-darwin-x64")).toBe("not_in_manifest");
    expect(run({ manifest, signature: sig }, ["RWQ="])).toBe("bad_public_key");
    const notJson = "not json";
    expect(run({ manifest: notJson, signature: minisign(notJson, key) })).toBe("bad_manifest");
  });

  test("channel binding: only a commercial manifest with a commercial trusted comment is accepted", () => {
    const run = (m: string, comment?: string) =>
      reasonOf(() => verifySignedRelease({ payload: { manifest: m, signature: minisign(m, key, { comment }) }, trustedKeys: [key.pub], binaryName: NAME }));
    const noChannel = manifest.replace('  "channel": "commercial",\n', "");
    expect(noChannel).not.toContain("channel");
    expect(run(noChannel)).toBe("channel_mismatch");
    expect(run(manifest.replace('"channel": "commercial"', '"channel": "public"'))).toBe("channel_mismatch");
    expect(run(manifest, "manthan 0123abcd")).toBe("trusted_comment_mismatch");
    expect(run(manifest, "manthan-run release channel=public version=1.0.0")).toBe("trusted_comment_mismatch");
    expect(run(manifest)).toBe("accepted");
  });

  test("cross-channel: a manifest signed by a public-channel key is refused by the commercial list", () => {
    const publicKey = makeKey();
    const r = reasonOf(() =>
      verifySignedRelease({ payload: { manifest, signature: minisign(manifest, publicKey) }, trustedKeys: [key.pub], binaryName: NAME }),
    );
    expect(r).toBe("untrusted_key");
  });

  test("the manifest sign-release.sh writes is the shape the verifier reads", () => {
    const dir = mkdtempSync(join(tmpdir(), "manthan-manifest-"));
    try {
      const bin = join(dir, NAME);
      writeFileSync(bin, NEW_BIN);
      const env = { ...process.env, MANTHAN_MINISIGN_KEY: "" };
      const r = Bun.spawnSync(["bash", join(import.meta.dir, "mac-signing/sign-release.sh"), "manifest", dir, bin], { env });
      expect(r.exitCode).toBe(0);
      const written = readFileSync(join(dir, "manthan-release.json"), "utf8");
      expect(existsSync(join(dir, "manthan-release.json.minisig"))).toBe(false);
      const out = verifySignedRelease({ payload: { manifest: written, signature: minisign(written, key) }, trustedKeys: [key.pub], binaryName: NAME });
      expect(out.file).toEqual({ name: NAME, bytes: NEW_BIN.length, sha256: sha(NEW_BIN) });
      expect(out.createdAt).toMatch(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("every key embedded in this build parses (guards a bad paste)", () => {
    for (const k of [...PUBLIC_RELEASE_PUBKEYS, ...COMMERCIAL_RELEASE_PUBKEYS]) expect(parseMinisignPublicKey(k).keyIdHex).toMatch(/^[0-9A-F]{16}$/);
  });
});

describe("runManthanSelfUpdate with a signed manifest", () => {
  let dir = "";
  let selfPath = "";
  let statePath = "";
  const realFetch = globalThis.fetch;
  let downloads = 0;

  function serve(opts: {
    listingSha?: string;
    served?: Buffer;
    releaseManifest?: { manifest?: string | null; signature?: string | null } | null;
    artifacts?: ManthanReleaseArtifact[];
  }) {
    downloads = 0;
    const served = opts.served ?? NEW_BIN;
    const artifact: ManthanReleaseArtifact = {
      id: "darwin-arm64",
      label: "Apple Silicon",
      arch: "arm64",
      os: "darwin",
      filename: `${NAME}.zip`,
      binaryName: NAME,
      bytes: served.length,
      sha256: opts.listingSha ?? sha(NEW_BIN),
      downloadPath: `/v1/enterprise/manthan-node/download/${NAME}.zip`,
    };
    globalThis.fetch = (async (input: string | URL | Request) => {
      const url = String(input instanceof Request ? input.url : input);
      if (url.endsWith("/v1/enterprise/manthan-node/releases")) {
        return Response.json({ ok: true, artifacts: opts.artifacts ?? [artifact], releaseManifest: opts.releaseManifest ?? null });
      }
      if (url.includes("/v1/enterprise/manthan-node/download/")) {
        downloads++;
        return new Response(new Uint8Array(served), { headers: { "content-length": String(served.length) } });
      }
      return new Response("not found", { status: 404 });
    }) as typeof fetch;
  }

  const update = (
    trustedKeys: readonly string[],
    extra?: { arch?: string; smokeCheck?: (p: string) => string | null; replaceFs?: ReplaceFs },
  ) =>
    runManthanSelfUpdate({
      apiHost: "api.test.invalid",
      apiKey: "test-key",
      enterpriseId: "ent-test",
      selfPath,
      statePath,
      trustedKeys,
      arch: extra?.arch ?? "arm64",
      smokeCheck: extra?.smokeCheck,
      replaceFs: extra?.replaceFs,
    });

  async function rejected(p: Promise<unknown>): Promise<string> {
    try {
      await p;
    } catch (err) {
      if (err instanceof ManthanUserError) return err.manthan.detail || err.manthan.title;
      throw err;
    }
    return "accepted";
  }

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "manthan-signed-update-"));
    selfPath = join(dir, "manthan");
    statePath = join(dir, "cli.json");
    writeFileSync(selfPath, OLD_BIN, { mode: 0o755 });
  });
  afterEach(() => {
    globalThis.fetch = realFetch;
    rmSync(dir, { recursive: true, force: true });
  });

  const key = makeKey();
  const manifest = manifestFor([{ name: NAME, data: NEW_BIN }]);
  const signature = minisign(manifest, key);

  test("valid signature and matching binary: installed, key id and createdAt recorded", async () => {
    serve({ releaseManifest: { manifest, signature } });
    const r = await update([key.pub]);
    expect(r.status).toBe("updated");
    expect(r.verification.kind).toBe("signed");
    expect(readFileSync(selfPath).equals(NEW_BIN)).toBe(true);
    expect(JSON.parse(readFileSync(statePath, "utf8")).releaseCreatedAt).toBe("2026-11-27T06:00:00Z");
  });

  test("modified binary (served bytes differ from the signed sha256): rejected, installed binary unchanged", async () => {
    serve({ releaseManifest: { manifest, signature }, served: Buffer.from("evil") });
    expect(await rejected(update([key.pub]))).toContain("expected=");
    expect(downloads).toBe(1);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("modified binary with the listing changed to match it: rejected before download", async () => {
    const evil = Buffer.from("evil");
    serve({ releaseManifest: { manifest, signature }, served: evil, listingSha: sha(evil) });
    expect(await rejected(update([key.pub]))).toContain("release_verify:listing_mismatch");
    expect(downloads).toBe(0);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("modified manifest (sha256 swapped after signing): rejected before download", async () => {
    const evil = Buffer.from("evil");
    const tampered = manifest.replace(sha(NEW_BIN), sha(evil));
    serve({ releaseManifest: { manifest: tampered, signature }, served: evil, listingSha: sha(evil) });
    expect(await rejected(update([key.pub]))).toContain("release_verify:invalid_signature");
    expect(downloads).toBe(0);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("manifest signed by an untrusted key: rejected", async () => {
    serve({ releaseManifest: { manifest, signature: minisign(manifest, makeKey()) } });
    expect(await rejected(update([key.pub]))).toContain("release_verify:untrusted_key");
    expect(downloads).toBe(0);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("missing signature while a key is embedded: rejected (also for check-only)", async () => {
    serve({ releaseManifest: { manifest, signature: null } });
    expect(await rejected(update([key.pub]))).toContain("release_verify:missing_signature");
    serve({ releaseManifest: null }); // older API host that serves no manifest
    expect(await rejected(update([key.pub]))).toContain("release_verify:missing_manifest");
    await expect(
      runManthanSelfUpdate({ apiHost: "api.test.invalid", apiKey: "k", enterpriseId: "e", selfPath, statePath, trustedKeys: [key.pub], arch: "arm64", checkOnly: true }),
    ).rejects.toBeInstanceOf(ManthanUserError);
    expect(downloads).toBe(0);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("rollback: a validly signed but older manifest is rejected", async () => {
    writeFileSync(statePath, JSON.stringify({ sha256: sha(OLD_BIN), binaryPath: selfPath, updatedAt: "x", releaseCreatedAt: "2026-12-01T00:00:00Z" }));
    serve({ releaseManifest: { manifest, signature } });
    expect(await rejected(update([key.pub]))).toContain("release_verify:rollback");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("no key embedded (today): sha256 from the releases endpoint, manifest ignored", async () => {
    serve({ releaseManifest: null });
    const r = await update([]);
    expect(r.status).toBe("updated");
    expect(r.verification.kind).toBe("sha256_only");
    expect(readFileSync(selfPath).equals(NEW_BIN)).toBe(true);
  });

  test("no key embedded: a modified binary still fails the sha256 check", async () => {
    serve({ releaseManifest: null, served: Buffer.from("evil") });
    expect(await rejected(update([]))).toContain("expected=");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("Intel Mac: told it is not supported (no x64 build is offered)", async () => {
    serve({ releaseManifest: { manifest, signature } });
    const msg = await (async () => {
      try {
        await update([key.pub], { arch: "x64" });
      } catch (err) {
        return err instanceof ManthanUserError ? err.manthan.title : String(err);
      }
      return "accepted";
    })();
    expect(msg).toBe("Manthan needs a Mac with Apple silicon.");
    expect(existsSync(selfPath)).toBe(true);
  });
});

/**
 * Upgrade and restore behavior of `manthan update` (replaceBinaryAtomic). The old binary stays in
 * place until the new one is checked; a failure after the swap puts the old one back.
 */
describe("manthan update: upgrade keeps the previous binary until the new one is proven", () => {
  let dir = "";
  let selfPath = "";
  let statePath = "";
  const realFetch = globalThis.fetch;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "manthan-upgrade-"));
    selfPath = join(dir, "manthan");
    statePath = join(dir, "cli.json");
    writeFileSync(selfPath, OLD_BIN, { mode: 0o755 });
    globalThis.fetch = (async (input: string | URL | Request) => {
      const url = String(input instanceof Request ? input.url : input);
      if (url.endsWith("/v1/enterprise/manthan-node/releases")) {
        return Response.json({
          ok: true,
          artifacts: [
            {
              id: "darwin-arm64",
              label: "Apple Silicon",
              arch: "arm64",
              os: "darwin",
              filename: `${NAME}.zip`,
              binaryName: NAME,
              bytes: NEW_BIN.length,
              sha256: sha(NEW_BIN),
              downloadPath: `/v1/enterprise/manthan-node/download/${NAME}.zip`,
            },
          ],
          releaseManifest: null,
        });
      }
      return new Response(new Uint8Array(NEW_BIN), { headers: { "content-length": String(NEW_BIN.length) } });
    }) as typeof fetch;
  });
  afterEach(() => {
    globalThis.fetch = realFetch;
    rmSync(dir, { recursive: true, force: true });
  });

  const run = (extra?: { smokeCheck?: (p: string) => string | null; replaceFs?: ReplaceFs }) =>
    runManthanSelfUpdate({
      apiHost: "api.test.invalid",
      apiKey: "k",
      enterpriseId: "e",
      selfPath,
      statePath,
      trustedKeys: [],
      arch: "arm64",
      ...extra,
    });

  async function failure(p: Promise<unknown>): Promise<{ title: string; detail: string }> {
    try {
      await p;
    } catch (err) {
      if (err instanceof ManthanUserError) return { title: err.manthan.title, detail: err.manthan.detail || "" };
      throw err;
    }
    return { title: "accepted", detail: "" };
  }
  const leftovers = () => readdirSync(dir).filter((n) => n !== "manthan" && n !== "cli.json");

  test("upgrade: the staged binary is started before the swap, then installed; no .bak or .new left", async () => {
    const seen: string[] = [];
    const r = await run({ smokeCheck: (p) => (seen.push(p), null) });
    expect(r.status).toBe("updated");
    expect(seen).toEqual([`${selfPath}.new`]);
    expect(readFileSync(selfPath).equals(NEW_BIN)).toBe(true);
    expect(leftovers()).toEqual([]);
  });

  test("the default check really runs the staged binary with --version", async () => {
    // NEW_BIN is a shell script that prints a manthan line, so the real check passes.
    const r = await run();
    expect(r.status).toBe("updated");
    expect(smokeCheckManthanBinary(selfPath)).toBeNull();
    writeFileSync(join(dir, "broken"), "#!/bin/sh\nexit 3\n", { mode: 0o755 });
    expect(smokeCheckManthanBinary(join(dir, "broken"))).toContain("exited 3");
  });

  test("new binary does not start: nothing installed, previous binary untouched", async () => {
    const f = await failure(run({ smokeCheck: () => "--version exited 137" }));
    expect(f.title).toBe("The new Manthan did not start, so nothing was installed.");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(leftovers()).toEqual([]);
  });

  test("previous binary cannot be moved aside: nothing installed", async () => {
    const fs: ReplaceFs = {
      rename: (from, to) => {
        if (from === selfPath) throw new Error("EACCES");
        renameSync(from, to);
      },
    };
    const f = await failure(run({ smokeCheck: () => null, replaceFs: fs }));
    expect(f.detail).toContain("EACCES");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(leftovers()).toEqual([]);
  });

  test("promote fails after the old binary was moved aside: previous binary restored", async () => {
    const fs: ReplaceFs = {
      rename: (from, to) => {
        if (from.endsWith(".new")) throw new Error("EIO");
        renameSync(from, to);
      },
    };
    const f = await failure(run({ smokeCheck: () => null, replaceFs: fs }));
    expect(f.title).toBe("The Manthan update could not be installed; the previous version was restored.");
    expect(f.detail).toContain("promote: EIO");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(leftovers()).toEqual([]);
  });

  test("installed file does not hash to the trusted sha256: previous binary restored", async () => {
    const fs: ReplaceFs = {
      rename: (from, to) => {
        renameSync(from, to);
        if (from.endsWith(".new")) writeFileSync(to, "corrupted on disk");
      },
    };
    const f = await failure(run({ smokeCheck: () => null, replaceFs: fs }));
    expect(f.title).toBe("The Manthan update could not be installed; the previous version was restored.");
    expect(f.detail).toContain(`installed expected=${sha(NEW_BIN)}`);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(leftovers()).toEqual([]);
  });

  test("a failed update leaves the update state as it was", async () => {
    await failure(run({ smokeCheck: () => "no" }));
    expect(existsSync(statePath)).toBe(false);
  });
});

describe("empty trust list (today)", () => {
  test("the build ships with no release key, so updates are sha256-checked, never reported as verified", () => {
    expect(COMMERCIAL_RELEASE_PUBKEYS.length).toBe(0);
    expect(PUBLIC_RELEASE_PUBKEYS.length).toBe(2); // primary and backup (0.1.0 key ceremony)
    const note = releaseVerificationNote({ kind: "sha256_only" });
    expect(note).toBe("release checked by sha256 (no release signing key in this build)");
    expect(note).not.toMatch(/verified|signed by|signature ok/i);
    expect(releaseVerificationNote({ kind: "signed", keyId: "ABCD", createdAt: null })).toBe("release signature verified (key ABCD)");
  });
});
