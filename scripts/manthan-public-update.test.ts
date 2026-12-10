/**
 * Public channel `manthan update`: the signed release manifest of the public releases.
 * Fully offline: a fixture server on 127.0.0.1 plays the releases host. HOME and the state folder
 * are temp folders for every test, so nothing touches the real home. Keys are throwaway test keys.
 */
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ManthanUserError } from "../shared/manthan-cli-errors";
import { makeTestMinisignKey, testMinisignSign, type TestMinisignKey } from "../shared/testing/minisign-test-signer";
import { renderReleaseManifest, type ReleaseManifest } from "./manthan-release-manifest";
import {
  cliStatePath,
  isAllowedReleaseUrl,
  noReleaseKeyRefusal,
  previousBinaryPath,
  PUBLIC_BINARY_ASSET_DARWIN_ARM64,
  publicLatestAssetUrl,
  publicReleasesPageUrl,
  replaceBinaryAtomic,
  rollbackManthanBinary,
  runManthanPublicSelfUpdate,
  type ReleaseFetcher,
} from "./manthan-self-update";

const ASSET = PUBLIC_BINARY_ASSET_DARWIN_ARM64;
const STAMP = ["manthan", "build", "stamp"].join("-");
const NEW_STAMP = `${STAMP}:1800000000:abcdef1`;
const NEW_BIN = Buffer.from(`#!/bin/sh\necho manthan-new\n# ${NEW_STAMP}\n`.repeat(8));
const OLD_BIN = Buffer.from("#!/bin/sh\necho manthan-old\n");
const sha = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");
const keyIdOf = (k: TestMinisignKey) => Buffer.from(k.keyId).reverse().toString("hex").toUpperCase();

type Release = { files: Record<string, Buffer | string>; status?: Record<string, number> };
let release: Release = { files: {} };
const hits: string[] = [];
let server: ReturnType<typeof Bun.serve>;
let repoUrl = "";

beforeAll(() => {
  server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(req) {
      const path = new URL(req.url).pathname;
      hits.push(path);
      const m = /^\/owner\/repo\/releases\/latest\/download\/([^/]+)$/.exec(path);
      if (!m) return new Response("not found", { status: 404 });
      const name = decodeURIComponent(m[1]!);
      const status = release.status?.[name];
      if (status) return new Response("error", { status });
      const body = release.files[name];
      if (body === undefined) return new Response("not found", { status: 404 });
      return new Response(typeof body === "string" ? body : new Uint8Array(body));
    },
  });
  repoUrl = `http://127.0.0.1:${server.port}/owner/repo`;
});
afterAll(() => server.stop(true));

function manifestOf(over?: Partial<ReleaseManifest> & { bin?: Buffer }): ReleaseManifest {
  const bin = over?.bin ?? NEW_BIN;
  return {
    schema: 2,
    channel: "public",
    version: "1.2.3",
    buildStamp: NEW_STAMP,
    createdAt: "2027-01-10T08:00:00Z",
    revokedKeys: [],
    artifacts: [{ name: ASSET, os: "darwin", arch: "arm64", sha256: sha(bin), size: bin.length }],
    ...over,
  };
}

function publish(
  key: TestMinisignKey,
  opts?: { manifest?: ReleaseManifest; bin?: Buffer; prehash?: boolean; comment?: string; noSig?: boolean },
): void {
  const m = opts?.manifest ?? manifestOf({ bin: opts?.bin });
  const text = renderReleaseManifest(m);
  release = {
    files: {
      "manthan-release-manifest.json": text,
      ...(opts?.noSig
        ? {}
        : {
            "manthan-release-manifest.json.minisig": testMinisignSign(text, key, {
              prehash: opts?.prehash,
              comment: opts?.comment ?? `manthan-run release channel=${m.channel} version=${m.version}`,
            }),
          }),
      [ASSET]: opts?.bin ?? NEW_BIN,
    },
  };
}

let home = "";
let selfPath = "";
let statePath = "";
const saved = { HOME: process.env.HOME, MANTHAN_CLI_STATE: process.env.MANTHAN_CLI_STATE, MANTHAN_HOME: process.env.MANTHAN_HOME };

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "manthan-public-update-"));
  process.env.HOME = home;
  process.env.MANTHAN_HOME = join(home, "state");
  delete process.env.MANTHAN_CLI_STATE;
  selfPath = join(home, "bin", "manthan");
  statePath = join(home, "state", "cli.json");
  mkdirSync(join(home, "bin"), { recursive: true });
  writeFileSync(selfPath, OLD_BIN, { mode: 0o755 });
  hits.length = 0;
});
afterEach(() => {
  for (const [k, v] of Object.entries(saved)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  rmSync(home, { recursive: true, force: true });
});

const update = (trustedKeys: readonly string[], extra?: Partial<Parameters<typeof runManthanPublicSelfUpdate>[0]>) =>
  runManthanPublicSelfUpdate({
    trustedKeys,
    revokedKeyIds: [],
    repoUrl,
    selfPath,
    statePath,
    arch: "arm64",
    os: "darwin",
    smokeCheck: () => null,
    currentBuildStamp: null,
    currentVersion: null,
    ...extra,
  });

async function refused(p: Promise<unknown>): Promise<{ title: string; action: string; detail: string }> {
  try {
    await p;
  } catch (err) {
    if (err instanceof ManthanUserError) {
      return { title: err.manthan.title, action: err.manthan.action, detail: err.manthan.detail || "" };
    }
    throw err;
  }
  throw new Error("expected the update to be refused");
}

function unchanged(): void {
  expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  expect(readdirSync(join(home, "bin")).sort()).toEqual(["manthan"]);
}

describe("public channel manthan update", () => {
  const key = makeTestMinisignKey();

  test("no embedded key (today): refuses before any network and names the releases page", async () => {
    let fetched = 0;
    const fetcher: ReleaseFetcher = async () => {
      fetched++;
      throw new Error("must not fetch");
    };
    const r = await refused(update([], { fetcher }));
    expect(fetched).toBe(0);
    expect(hits).toEqual([]);
    expect(r.title).toContain("no release signing key");
    expect(r.action).toContain(`${repoUrl}/releases`);
    expect(r.detail).toBe("release_verify:no_release_key");
    unchanged();
    expect(noReleaseKeyRefusal().manthan.action).toContain(publicReleasesPageUrl());
  });

  test("valid signed manifest: installed, previous kept, state written, only the three files fetched", async () => {
    publish(key);
    const r = await update([key.pub]);
    expect(r.status).toBe("updated");
    expect(r.keyId).toBe(keyIdOf(key));
    expect(r.version).toBe("1.2.3");
    expect(r.trustedComment).toBe("manthan-run release channel=public version=1.2.3");
    expect(readFileSync(selfPath).equals(NEW_BIN)).toBe(true);
    expect(readFileSync(previousBinaryPath(selfPath)).equals(OLD_BIN)).toBe(true);
    expect(readdirSync(join(home, "bin")).sort()).toEqual(["manthan", "manthan.previous"]);
    const state = JSON.parse(readFileSync(statePath, "utf8"));
    expect(state.sha256).toBe(sha(NEW_BIN));
    expect(state.buildStampEpoch).toBe(1800000000);
    expect(state.publicRelease).toEqual({ version: "1.2.3", createdAt: "2027-01-10T08:00:00Z" });
    expect(hits).toEqual([
      "/owner/repo/releases/latest/download/manthan-release-manifest.json",
      "/owner/repo/releases/latest/download/manthan-release-manifest.json.minisig",
      `/owner/repo/releases/latest/download/${ASSET}`,
    ]);
  });

  test("releaseCreatedAt (commercial rollback floor) is kept in cli.json", async () => {
    mkdirSync(join(home, "state"), { recursive: true });
    writeFileSync(statePath, JSON.stringify({ sha256: sha(OLD_BIN), binaryPath: selfPath, updatedAt: "x", releaseCreatedAt: "2026-12-01T00:00:00Z" }));
    publish(key);
    await update([key.pub]);
    expect(JSON.parse(readFileSync(statePath, "utf8")).releaseCreatedAt).toBe("2026-12-01T00:00:00Z");
  });

  test("default state path is under the resolved state folder (MANTHAN_HOME, a temp folder)", async () => {
    publish(key);
    expect(cliStatePath()).toBe(join(home, "state", "cli.json"));
    await update([key.pub], { statePath: undefined });
    expect(existsSync(join(home, "state", "cli.json"))).toBe(true);
  });

  test("the real --version smoke check runs before and after the swap", async () => {
    publish(key);
    expect((await update([key.pub], { smokeCheck: undefined })).status).toBe("updated");
  });

  test("legacy Ed signature is accepted; rotation: the second embedded key signs", async () => {
    publish(key, { prehash: false });
    expect((await update([key.pub])).status).toBe("updated");
    writeFileSync(selfPath, OLD_BIN);
    rmSync(statePath, { force: true });
    const next = makeTestMinisignKey();
    publish(next);
    const r = await update([key.pub, next.pub]);
    expect(r.keyId).toBe(keyIdOf(next));
  });

  test("already current: up to date, no binary download", async () => {
    publish(key);
    writeFileSync(selfPath, NEW_BIN);
    expect((await update([key.pub])).status).toBe("up_to_date");
    expect(hits.some((h) => h.endsWith(`/${ASSET}`))).toBe(false);
  });

  test("--check: reports, downloads only the manifest and signature, changes nothing", async () => {
    publish(key);
    const r = await update([key.pub], { checkOnly: true });
    expect(r.status).toBe("check_only");
    expect(hits.some((h) => h.endsWith(`/${ASSET}`))).toBe(false);
    unchanged();
    expect(existsSync(statePath)).toBe(false);
  });

  test("missing signature: refused", async () => {
    publish(key, { noSig: true });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:missing_signature");
    unchanged();
  });

  test("tampered manifest (changed after signing): refused before the binary is downloaded", async () => {
    publish(key);
    const evil = Buffer.from(`evil ${NEW_STAMP}`);
    release.files["manthan-release-manifest.json"] = String(release.files["manthan-release-manifest.json"]).replace(sha(NEW_BIN), sha(evil));
    release.files[ASSET] = evil;
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:invalid_signature");
    expect(hits.some((h) => h.endsWith(`/${ASSET}`))).toBe(false);
    unchanged();
  });

  test("tampered artifact (bytes differ from the signed sha256): refused, binary untouched", async () => {
    publish(key);
    // Same size, different bytes: only the sha256 check can catch it.
    const evil = Buffer.from(NEW_BIN);
    evil[evil.length - 1] = evil[evil.length - 1]! ^ 0xff;
    release.files[ASSET] = evil;
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:listing_mismatch");
    unchanged();
    expect(existsSync(statePath)).toBe(false);
  });

  test("oversized artifact: the download stops past the signed size, binary untouched, no partial file", async () => {
    publish(key);
    release.files[ASSET] = Buffer.concat([NEW_BIN, Buffer.alloc(64 * 1024, 0x41)]);
    expect((await refused(update([key.pub]))).detail).toContain("larger than the");
    unchanged();
    expect(readdirSync(join(home, "bin")).filter((n) => n.includes(".download-"))).toEqual([]);
  });

  test("tampered trusted comment: refused", async () => {
    publish(key);
    release.files["manthan-release-manifest.json.minisig"] = String(release.files["manthan-release-manifest.json.minisig"]).replace("version=1.2.3", "version=9.9.9");
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:invalid_trusted_comment");
    unchanged();
  });

  test("cross-channel: signed by a key of the other (commercial) list: refused", async () => {
    const commercial = makeTestMinisignKey();
    publish(commercial);
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:untrusted_key");
    unchanged();
  });

  test("cross-channel: a commercial-channel manifest signed by the public key: refused", async () => {
    publish(key, { manifest: manifestOf({ channel: "commercial" }) });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:channel_mismatch");
    unchanged();
  });

  test("trusted comment that does not name the public channel and version: refused", async () => {
    publish(key, { comment: "manthan-run v1.2.3" });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:trusted_comment_mismatch");
    publish(key, { comment: "manthan-run release channel=public version=1.2.4" });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:trusted_comment_mismatch");
    unchanged();
  });

  test("wrong arch: only an x64 build in the manifest is refused on arm64", async () => {
    const m = manifestOf();
    publish(key, { manifest: { ...m, artifacts: [{ ...m.artifacts[0]!, arch: "x64" }] } });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:wrong_arch");
    unchanged();
  });

  test("downgrade and replay: older or equal version, older stamp, older createdAt are refused", async () => {
    publish(key);
    expect((await refused(update([key.pub], { currentVersion: "1.2.3" }))).detail).toStartWith("release_verify:rollback");
    expect((await refused(update([key.pub], { currentVersion: "2.0.0" }))).detail).toStartWith("release_verify:rollback");
    expect((await refused(update([key.pub], { currentBuildStamp: `${STAMP}:1900000000:abcdef2` }))).detail).toStartWith("release_verify:rollback");
    mkdirSync(join(home, "state"), { recursive: true });
    writeFileSync(statePath, JSON.stringify({ sha256: "x", binaryPath: selfPath, updatedAt: "x", publicRelease: { version: "1.2.3", createdAt: "2027-01-10T08:00:00Z" } }));
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:rollback");
    writeFileSync(statePath, JSON.stringify({ sha256: "x", binaryPath: selfPath, updatedAt: "x", publicRelease: { version: "1.0.0", createdAt: "2027-02-01T00:00:00Z" } }));
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:rollback");
    unchanged();
    expect(hits.some((h) => h.endsWith(`/${ASSET}`))).toBe(false);
  });

  test("the build stamp inside the binary must be the signed one", async () => {
    const other = Buffer.from(`#!/bin/sh\necho manthan\n# ${STAMP}:1800000001:abcdef1\n`);
    publish(key, { bin: other, manifest: manifestOf({ bin: other }) });
    expect((await refused(update([key.pub]))).detail).toStartWith("release_verify:listing_mismatch");
    unchanged();
  });

  test("revocation: a key revoked in the embedded list, or by an earlier verified manifest, is refused", async () => {
    publish(key);
    expect((await refused(update([key.pub], { revokedKeyIds: [keyIdOf(key)] }))).detail).toStartWith("release_verify:revoked_key");
    const next = makeTestMinisignKey();
    publish(next, { manifest: manifestOf({ revokedKeys: [keyIdOf(key)] }) });
    expect((await update([key.pub, next.pub])).status).toBe("updated");
    expect(JSON.parse(readFileSync(statePath, "utf8")).revokedKeyIds).toEqual([keyIdOf(key)]);
    // A later manifest signed by the revoked (maybe stolen) key is refused on this machine.
    writeFileSync(selfPath, OLD_BIN);
    publish(key, { manifest: manifestOf({ version: "1.2.4", createdAt: "2027-02-01T00:00:00Z" }) });
    expect((await refused(update([key.pub, next.pub]))).detail).toStartWith("release_verify:revoked_key");
    // A manifest that lists its own signer as revoked is refused.
    publish(next, { manifest: manifestOf({ version: "1.2.5", createdAt: "2027-03-01T00:00:00Z", revokedKeys: [keyIdOf(next)] }) });
    expect((await refused(update([next.pub]))).detail).toStartWith("release_verify:revoked_key");
  });

  test("duplicate key ids in the embedded list: refused before any network", async () => {
    publish(key);
    expect((await refused(update([key.pub, key.pub]))).detail).toStartWith("release_verify:ambiguous_keys");
    expect(hits).toEqual([]);
  });

  test("interrupted download (connection drops mid-body): refused, binary untouched, no partial file", async () => {
    publish(key);
    const fetcher: ReleaseFetcher = async (url, init) => {
      if (!url.endsWith(`/${ASSET}`)) return fetch(url, init);
      const body = new ReadableStream<Uint8Array>({
        start(c) {
          c.enqueue(new Uint8Array(NEW_BIN.subarray(0, 10)));
          c.error(new Error("connection reset"));
        },
      });
      return new Response(body, { headers: { "content-length": String(NEW_BIN.length) } });
    };
    const r = await refused(update([key.pub], { fetcher }));
    expect(r.title).toContain("Couldn't download the update");
    unchanged();
  });

  test("failed smoke check before the swap: nothing installed", async () => {
    publish(key);
    const r = await refused(update([key.pub], { smokeCheck: () => "--version exited 1" }));
    expect(r.title).toContain("did not start");
    unchanged();
  });

  test("failed smoke check after the swap: the previous binary is restored automatically", async () => {
    publish(key);
    const r = await refused(update([key.pub], { smokeCheck: (p) => (p === selfPath ? "--version exited 1" : null) }));
    expect(r.title).toContain("previous version was restored");
    expect(r.detail).toContain("smoke_check_after_install");
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(existsSync(statePath)).toBe(false);
  });

  test("permission error: the binary's folder is not writable, refused before download", async () => {
    publish(key);
    chmodSync(join(home, "bin"), 0o555);
    try {
      const r = await refused(update([key.pub]));
      expect(r.title).toContain("cannot write");
      expect(hits.some((h) => h.endsWith(`/${ASSET}`))).toBe(false);
    } finally {
      chmodSync(join(home, "bin"), 0o755);
    }
    unchanged();
  });

  test("disk full while staging (write error): refused, binary untouched", async () => {
    publish(key);
    const r = await refused(
      update([key.pub], {
        replaceFs: {
          rename: (a, b) => require("node:fs").renameSync(a, b),
          copy: () => {
            throw Object.assign(new Error("ENOSPC: no space left on device, write"), { code: "ENOSPC" });
          },
        },
      }),
    );
    expect(r.detail).toContain("ENOSPC");
    unchanged();
  });

  test("network error and 404: binary untouched", async () => {
    const r = await refused(update([key.pub], { fetcher: async () => { throw new Error("offline"); } }));
    expect(r.detail).toContain("offline");
    release = { files: {} };
    expect((await refused(update([key.pub]))).title).toContain("No signed release was found");
    unchanged();
  });

  test("a non-https release host is refused (loopback http only); Intel refused", async () => {
    expect(isAllowedReleaseUrl("http://example.com/x")).toBe(false);
    expect(isAllowedReleaseUrl("https://example.com/x")).toBe(true);
    expect(isAllowedReleaseUrl("http://127.0.0.1:9/x")).toBe(true);
    let fetched = 0;
    const r = await refused(update([key.pub], { repoUrl: "http://example.com/owner/repo", fetcher: async () => { fetched++; return new Response(""); } }));
    expect(fetched).toBe(0);
    expect(r.detail).toContain("refused non-https");
    expect((await refused(update([key.pub], { arch: "x64" }))).title).toContain("Apple silicon");
  });

  test("asset URLs come from the single repository constant", () => {
    expect(publicLatestAssetUrl("x", "https://example.com/o/r/")).toBe("https://example.com/o/r/releases/latest/download/x");
    expect(publicReleasesPageUrl("https://example.com/o/r")).toBe("https://example.com/o/r/releases");
  });
});

describe("manthan update --rollback", () => {
  const key = makeTestMinisignKey();

  test("restores <bin>.previous explicitly and keeps the rolled-back build as the new previous", async () => {
    publish(key);
    await update([key.pub]);
    const r = rollbackManthanBinary({ selfPath, smokeCheck: () => null, statePath });
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
    expect(readFileSync(previousBinaryPath(selfPath)).equals(NEW_BIN)).toBe(true);
    expect(r.restoredSha256).toBe(sha(OLD_BIN));
    const state = JSON.parse(readFileSync(statePath, "utf8"));
    expect(state.sha256).toBe(sha(OLD_BIN));
    expect(state.buildStampEpoch).toBe(1800000000); // floor kept: the rolled-back build is not re-offered
  });

  test("no previous binary, or a previous that does not start: refused, nothing changed", () => {
    expect(() => rollbackManthanBinary({ selfPath, smokeCheck: () => null, statePath })).toThrow(ManthanUserError);
    writeFileSync(previousBinaryPath(selfPath), NEW_BIN);
    expect(() => rollbackManthanBinary({ selfPath, smokeCheck: () => "exit 1", statePath })).toThrow(ManthanUserError);
    expect(readFileSync(selfPath).equals(OLD_BIN)).toBe(true);
  });

  test("the commercial swap (no keepPrevious) still leaves no .previous behind", () => {
    const nb = join(home, "new");
    writeFileSync(nb, NEW_BIN);
    replaceBinaryAtomic({ currentPath: selfPath, newBinaryPath: nb, expectedSha256: sha(NEW_BIN), smokeCheck: () => null });
    expect(readdirSync(join(home, "bin")).sort()).toEqual(["manthan"]);
  });
});

describe("unified runtime: platform mirror of the same signed release (U7)", () => {
  test("GitHub unreachable: the mirror serves the same files with the workspace headers; GitHub HTTP errors are not retried", async () => {
    const { withReleaseMirror } = await import("./manthan-self-update");
    const seen: { url: string; auth?: string }[] = [];
    const base = (async (url: string, init?: RequestInit) => {
      seen.push({ url, auth: (init?.headers as Record<string, string> | undefined)?.authorization });
      if (url.startsWith("https://github.com/Manthan-Labs-AI/manthan-run/")) throw new TypeError("fetch failed");
      return new Response("ok");
    }) as unknown as import("./manthan-self-update").ReleaseFetcher;
    const f = withReleaseMirror(base, "https://github.com/Manthan-Labs-AI/manthan-run/releases/latest/download/", { baseUrl: "https://api.example/v1/enterprise/manthan-node/signed", headers: { authorization: "Bearer k" } });
    const r = await f("https://github.com/Manthan-Labs-AI/manthan-run/releases/latest/download/manthan-release-manifest.json");
    expect(await r.text()).toBe("ok");
    expect(seen[1]).toEqual({ url: "https://api.example/v1/enterprise/manthan-node/signed/manthan-release-manifest.json", auth: "Bearer k" });
    const http404 = withReleaseMirror((async () => new Response("no", { status: 404 })) as unknown as import("./manthan-self-update").ReleaseFetcher, "https://github.com/Manthan-Labs-AI/manthan-run/releases/latest/download/", { baseUrl: "https://mirror.example.com", headers: {} });
    expect((await http404("https://github.com/Manthan-Labs-AI/manthan-run/releases/latest/download/x")).status).toBe(404);
    expect(withReleaseMirror(base, "p", null)).toBe(base);
  });
});
