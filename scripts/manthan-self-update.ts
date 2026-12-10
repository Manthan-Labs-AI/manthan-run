/**
 * Self-update for the packed `manthan` Mac CLI.
 *
 * Two channels, chosen by the build and never at run time (shared/release-channels.ts):
 *   commercial  runManthanSelfUpdate: the authenticated releases endpoint; sha256 from the API
 *               while COMMERCIAL_RELEASE_PUBKEYS is empty (today), signed manifest once filled.
 *   public      runManthanPublicSelfUpdate: the signed release manifest of the public GitHub
 *               releases, verified with PUBLIC_RELEASE_PUBKEYS.
 * Both install with replaceBinaryAtomic.
 */
import { createHash } from "node:crypto";
import {
  accessSync,
  chmodSync,
  closeSync,
  constants as fsConstants,
  copyFileSync,
  fsyncSync,
  openSync,
  rmSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { spawnSync } from "node:child_process";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import {
  ManthanUserError,
  manthanError,
} from "../shared/manthan-cli-errors";
import {
  COMMERCIAL_RELEASE_PUBKEYS,
  MANTHAN_PUBLIC_REPO_URL,
  PUBLIC_RELEASE_PUBKEYS,
  PUBLIC_REVOKED_KEY_IDS,
} from "../shared/manthan-release-trust";
import { parseTrustedKeys } from "../shared/minisign";
import { productText } from "../shared/product-text";
import { DEFINED_VERSION, type ReleaseChannel } from "../shared/release-channels";
import {
  CURRENT_BUILD_STAMP,
  checkBuildStampUpgrade,
  parseBuildStamp,
  readBuildStampFromBytes,
} from "./manthan-build-stamp";
import {
  compareReleaseVersions,
  isReleaseVersion,
  PUBLIC_BINARY_ASSET_DARWIN_ARM64,
  RELEASE_MANIFEST_NAME,
  RELEASE_MANIFEST_SIG_NAME,
  verifyReleaseManifest,
  type VerifiedReleaseManifest,
} from "./manthan-release-manifest";
import {
  ReleaseVerifyError,
  verifySignedRelease,
  type ReleaseManifestPayload,
  type SignedRelease,
} from "./manthan-release-verify";
import { manthanStateDir } from "../shared/state-dir";

export type ManthanReleaseArtifact = {
  id: string;
  label: string;
  arch: "arm64" | "x64" | "unknown";
  os: "darwin" | "linux" | "unknown";
  filename: string;
  binaryName: string;
  bytes: number;
  sha256: string;
  downloadPath: string;
};

export type CliUpdateState = {
  sha256: string;
  binaryPath: string;
  updatedAt: string;
  artifactId?: string;
  /** createdAt of the last signed release manifest verified on this Mac (rollback guard). */
  releaseCreatedAt?: string;
  /** Build stamp (unix seconds) of the newest binary installed by `manthan update` (downgrade guard, S-6). */
  buildStampEpoch?: number;
  /** Public channel: version and createdAt of the newest signed manifest installed (replay guard). */
  publicRelease?: { version: string; createdAt: string };
  /** Public channel: key ids revoked by a verified manifest; never trusted again on this machine. */
  revokedKeyIds?: string[];
};

/** A release binary name is a bare file name: no separators, no dot-only names (S-6). */
export function isSafeReleaseBinaryName(name: unknown): name is string {
  return typeof name === "string" && /^[A-Za-z0-9._-]{1,128}$/.test(name) && !/^\.+$/.test(name);
}

/**
 * Cross-check the listing against an unsigned `manthan-release.json` when the server sends one
 * (no release key embedded yet). Fails closed on a malformed manifest, a missing entry, or a
 * sha256/size that disagrees with the listing.
 */
export function checkUnsignedManifest(art: ManthanReleaseArtifact, payload: ReleaseManifestPayload): void {
  const manifest = payload?.manifest;
  if (!manifest) return;
  let parsed: { files?: unknown };
  try {
    parsed = JSON.parse(manifest);
  } catch {
    throw new ReleaseVerifyError("bad_manifest", "Release manifest is not valid JSON.");
  }
  const files = Array.isArray(parsed.files) ? (parsed.files as Array<Record<string, unknown>>) : [];
  const hit = files.find((f) => f?.name === art.binaryName);
  if (!hit) {
    throw new ReleaseVerifyError("not_in_manifest", `Release manifest has no entry for ${art.binaryName}.`);
  }
  if (String(hit.sha256 || "").toLowerCase() !== art.sha256.toLowerCase() || Number(hit.bytes) !== Number(art.bytes)) {
    throw new ReleaseVerifyError(
      "listing_mismatch",
      `Published ${art.binaryName} (sha256 ${art.sha256}, ${art.bytes} bytes) does not match the release manifest.`,
    );
  }
}

/**
 * Update state file. Resolved at call time (MANTHAN_CLI_STATE, else `<state dir>/cli.json`,
 * shared/state-dir.ts), so a test that points HOME or MANTHAN_HOME at a temp folder never touches
 * the real one.
 */
export function cliStatePath(): string {
  return process.env.MANTHAN_CLI_STATE?.trim() || join(manthanStateDir(), "cli.json");
}

export function sha256File(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

export function pickManthanNodeArtifact(
  artifacts: ManthanReleaseArtifact[],
  arch: string = process.arch,
): ManthanReleaseArtifact | null {
  const want = arch === "x64" || arch === "x86_64" ? "x64" : "arm64";
  return (
    artifacts.find((a) => a.arch === want && a.os === "darwin") ||
    artifacts.find((a) => a.arch === want) ||
    null
  );
}

/** Path of the running packed binary, or null when running under `bun` from source. */
export function resolveSelfBinaryPath(
  execPath: string = process.execPath,
  argv: string[] = process.argv,
): string | null {
  const base = basename(execPath);
  if (/^manthan/i.test(base)) return execPath;
  // bun --compile: real binary is execPath, virtual entry under /$bunfs/
  if (argv.some((a) => a.includes("/$bunfs/"))) return execPath;
  return null;
}

export function loadCliUpdateState(
  path = cliStatePath(),
): CliUpdateState | null {
  try {
    if (!existsSync(path)) return null;
    const raw = JSON.parse(readFileSync(path, "utf8")) as CliUpdateState;
    if (!raw?.sha256 || !raw?.binaryPath) return null;
    return raw;
  } catch {
    return null;
  }
}

export function saveCliUpdateState(
  state: CliUpdateState,
  path = cliStatePath(),
): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(state, null, 2)}\n`, { mode: 0o600 });
}

export function clearQuarantine(path: string): void {
  if (process.platform !== "darwin") return;
  spawnSync("xattr", ["-d", "com.apple.quarantine", path], {
    encoding: "utf8",
    timeout: 5000,
  });
}

/** Default user-local bin (no sudo). */
export function defaultManthanInstallDir(): string {
  const fromEnv = (process.env.MANTHAN_INSTALL_DIR || "").trim();
  if (fromEnv) return fromEnv;
  return join(homedir(), ".local", "bin");
}

export function defaultManthanInstallPath(): string {
  return join(defaultManthanInstallDir(), "manthan");
}

/** True if `dir` appears on PATH. */
export function dirOnPath(
  dir: string,
  pathEnv: string = process.env.PATH || "",
): boolean {
  const want = dir.replace(/\/+$/, "");
  return pathEnv.split(":").some((p) => p.replace(/\/+$/, "") === want);
}

export type InstallResult = {
  path: string;
  alreadyThere: boolean;
  onPath: boolean;
  pathHint: string | null;
};

/**
 * Copy the running packed binary to ~/.local/bin/manthan so `manthan` works
 * without `./` from Downloads.
 */
export function installManthanToPath(opts?: {
  sourcePath?: string | null;
  destPath?: string;
  /** Where the install record is written. Default: the real CLI state file. Tests pass a temp path. */
  statePath?: string;
}): InstallResult {
  const source =
    opts?.sourcePath !== undefined
      ? opts.sourcePath
      : resolveSelfBinaryPath();
  if (!source || !existsSync(source)) {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "Couldn't install Manthan on this Mac.",
        action:
          "Run install from the packed binary (e.g. after unzip in Downloads): ./manthan install",
      }),
    );
  }

  const dest = opts?.destPath || defaultManthanInstallPath();
  const dir = dirname(dest);
  mkdirSync(dir, { recursive: true });

  let alreadyThere = false;
  if (existsSync(dest)) {
    try {
      alreadyThere = sha256File(dest) === sha256File(source);
    } catch {
      alreadyThere = false;
    }
  }

  if (!alreadyThere) {
    if (source === dest) {
      alreadyThere = true;
    } else {
      // Same atomic replace pattern as update (safe if overwriting older install).
      const staged = join(dir, "manthan.install-new");
      copyFileSync(source, staged);
      chmodSync(staged, 0o755);
      clearQuarantine(staged);
      try {
        if (existsSync(dest)) {
          const bak = join(dir, "manthan.install-bak");
          try {
            if (existsSync(bak)) unlinkSync(bak);
          } catch {
            // ignore
          }
          renameSync(dest, bak);
          try {
            unlinkSync(bak);
          } catch {
            // ignore
          }
        }
        renameSync(staged, dest);
      } catch (err) {
        try {
          unlinkSync(staged);
        } catch {
          // ignore
        }
        throw new ManthanUserError(
          manthanError("CLI_UPDATE_FAILED", {
            title: "Couldn't install Manthan into your PATH folder.",
            action: `Check write access to ${dir}, then try again.`,
            detail: err instanceof Error ? err.message : String(err),
          }),
        );
      }
      chmodSync(dest, 0o755);
      clearQuarantine(dest);
    }
  }

  const onPath = dirOnPath(dir);
  const pathHint = onPath
    ? null
    : `Add to your shell profile:\n  export PATH="${dir}:$PATH"\nThen open a new terminal (or run: source ~/.zshrc).`;

  saveCliUpdateState(
    {
      sha256: sha256File(dest),
      binaryPath: dest,
      updatedAt: new Date().toISOString(),
    },
    opts?.statePath ?? cliStatePath(),
  );

  return { path: dest, alreadyThere, onPath, pathHint };
}

/**
 * Default pre-install check: the staged binary must start and print its version. Run with a
 * minimal env so the child never sees MACHINE_TOKEN / MODEL and starts an agent instead.
 * Returns null when it runs, else the reason.
 */
export function smokeCheckManthanBinary(path: string): string | null {
  const r = spawnSync(path, ["--version"], {
    env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: process.env.HOME || homedir() },
    encoding: "utf8",
    timeout: 60_000,
  });
  if (r.error) return `could not start: ${r.error.message}`;
  if (r.status !== 0) return `--version exited ${r.status ?? r.signal}`;
  if (!/manthan/i.test(String(r.stdout || ""))) return "--version printed no manthan version line";
  return null;
}

/** File operations replaceBinaryAtomic uses; tests inject failures here. */
export type ReplaceFs = {
  rename: (from: string, to: string) => void;
  /** Default copyFileSync. Tests inject a write error (disk full). */
  copy?: (from: string, to: string) => void;
};
const REAL_FS: ReplaceFs = { rename: renameSync };

/** Flush a file's bytes to disk before it is renamed into place. */
function fsyncFile(path: string): void {
  const fd = openSync(path, "r");
  try {
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
}

/** Name of the previous binary kept by the public channel's update (`manthan update --rollback`). */
export function previousBinaryPath(binaryPath: string): string {
  return join(dirname(binaryPath), `${basename(binaryPath)}.previous`);
}

/**
 * Replace a running binary, keeping the previous one until the new one is proven:
 *
 *   1. copy the new binary to `<name>.new`, chmod 755, clear quarantine (and fsync, keepPrevious);
 *   2. when `expectedSha256` is given, the staged copy must hash to it;
 *   3. when `smokeCheck` is given, the staged copy must start (`--version`);
 *   4. rename the current binary to `<name>.bak` (`<name>.previous` with keepPrevious);
 *   5. rename `<name>.new` to `<name>`;
 *   6. the installed file must hash to `expectedSha256` (when given);
 *   7. keepPrevious only: the installed file must pass `smokeCheck` again, at its final path;
 *   8. delete `<name>.bak` (keepPrevious: `<name>.previous` stays for `manthan update --rollback`).
 *
 * Steps 2 and 3 fail before the installed binary is touched. A failure at 5, 6 or 7 renames the
 * previous binary back, so it is restored automatically. Safe on macOS while the current
 * process still holds the old inode.
 *
 * The commercial channel calls this without keepPrevious: its behaviour is unchanged.
 */
export function replaceBinaryAtomic(opts: {
  currentPath: string;
  newBinaryPath: string;
  expectedSha256?: string;
  smokeCheck?: (stagedPath: string) => string | null;
  fs?: ReplaceFs;
  /** Public channel: keep `<name>.previous`, fsync the staged copy, smoke-test after the swap too. */
  keepPrevious?: boolean;
}): void {
  const fs = opts.fs ?? REAL_FS;
  const dest = opts.currentPath;
  const dir = dirname(dest);
  const staged = join(dir, `${basename(dest)}.new`);
  const bak = opts.keepPrevious ? previousBinaryPath(dest) : join(dir, `${basename(dest)}.bak`);
  const dropStaged = () => {
    try {
      if (existsSync(staged)) unlinkSync(staged);
    } catch {
      // ignore
    }
  };
  const fail = (title: string, detail: string): never => {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title,
        action: productText().update.swapFailed,
        detail,
      }),
    );
  };

  if (opts.keepPrevious) {
    try {
      (fs.copy ?? copyFileSync)(opts.newBinaryPath, staged);
      chmodSync(staged, 0o755);
      fsyncFile(staged);
    } catch (err) {
      dropStaged();
      fail(
        "The Manthan update could not be written next to the installed binary, so nothing was installed.",
        `stage ${staged}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  } else {
    copyFileSync(opts.newBinaryPath, staged);
    chmodSync(staged, 0o755);
  }
  clearQuarantine(staged);

  const want = opts.expectedSha256?.toLowerCase();
  if (want) {
    const got = sha256File(staged);
    if (got !== want) {
      dropStaged();
      fail("The staged Manthan update did not match the expected checksum, so nothing was installed.", `staged expected=${want} got=${got}`);
    }
  }
  if (opts.smokeCheck) {
    const why = opts.smokeCheck(staged);
    if (why) {
      dropStaged();
      fail("The new Manthan did not start, so nothing was installed.", `smoke_check ${why}`);
    }
  }

  try {
    if (existsSync(bak)) unlinkSync(bak);
  } catch {
    // ignore
  }

  try {
    fs.rename(dest, bak);
  } catch (err) {
    dropStaged();
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        detail: err instanceof Error ? err.message : String(err),
        action: productText().update.moveAsideFailed,
      }),
    );
  }

  const restore = (reason: string): never => {
    let restored = false;
    try {
      if (existsSync(bak)) {
        if (existsSync(dest)) unlinkSync(dest);
        fs.rename(bak, dest);
        restored = true;
      }
    } catch {
      // fall through: report that the restore failed
    }
    dropStaged();
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: restored
          ? "The Manthan update could not be installed; the previous version was restored."
          : "The Manthan update could not be installed and the previous version could not be restored.",
        action: restored
          ? "Your previous Manthan is back in place. Try `manthan update` again later."
          : productText().update.restoreFailed(bak),
        detail: reason,
      }),
    );
  };

  try {
    fs.rename(staged, dest);
  } catch (err) {
    restore(`promote: ${err instanceof Error ? err.message : String(err)}`);
  }

  if (want) {
    let got = "";
    try {
      got = sha256File(dest);
    } catch (err) {
      got = `unreadable (${err instanceof Error ? err.message : String(err)})`;
    }
    if (got !== want) restore(`installed expected=${want} got=${got}`);
  }

  if (opts.keepPrevious) {
    if (opts.smokeCheck) {
      const why = opts.smokeCheck(dest);
      if (why) restore(`smoke_check_after_install ${why}`);
    }
    clearQuarantine(dest);
    return;
  }

  try {
    if (existsSync(bak)) unlinkSync(bak);
  } catch {
    // leave .bak if unlink fails (still on disk; next update cleans)
  }
  clearQuarantine(dest);
}

export type RollbackResult = { path: string; restoredSha256: string; previousSha256: string };

/**
 * `manthan update --rollback`: put `<bin>.previous` back (explicit, never automatic). The binary
 * being replaced becomes the new `<bin>.previous`, so a rollback can itself be rolled back.
 * The previous binary must start (`--version`) before anything is swapped. The downgrade floor
 * recorded on this machine is kept, so the build that was rolled back is not offered again; the
 * next newer release installs normally.
 */
export function rollbackManthanBinary(opts?: {
  selfPath?: string | null;
  smokeCheck?: (path: string) => string | null;
  statePath?: string;
  fs?: ReplaceFs;
}): RollbackResult {
  const selfPath = opts?.selfPath !== undefined ? opts.selfPath : resolveSelfBinaryPath();
  const fail = (title: string, action: string, detail?: string): never => {
    throw new ManthanUserError(manthanError("CLI_UPDATE_FAILED", { title, action, ...(detail ? { detail } : {}) }));
  };
  if (!selfPath || !existsSync(selfPath)) {
    return fail("This Manthan install can't roll back.", "Run the installed `manthan` binary, not a source checkout.");
  }
  const fs = opts?.fs ?? REAL_FS;
  const prev = previousBinaryPath(selfPath);
  if (!existsSync(prev)) {
    return fail("There is no previous Manthan to roll back to.", `Nothing was changed. (${prev} does not exist.)`);
  }
  const why = (opts?.smokeCheck ?? smokeCheckManthanBinary)(prev);
  if (why) return fail("The previous Manthan does not start, so nothing was changed.", "Your current Manthan is unchanged.", `smoke_check ${why}`);
  const previousSha256 = sha256File(selfPath);
  const hold = join(dirname(selfPath), `${basename(selfPath)}.rollback`);
  try {
    if (existsSync(hold)) unlinkSync(hold);
    fs.rename(selfPath, hold);
  } catch (err) {
    return fail("Couldn't roll back.", "Your current Manthan is unchanged.", err instanceof Error ? err.message : String(err));
  }
  try {
    fs.rename(prev, selfPath);
  } catch (err) {
    try {
      fs.rename(hold, selfPath);
    } catch {
      // reported below
    }
    return fail("Couldn't roll back; the current Manthan was put back.", "Nothing was changed.", err instanceof Error ? err.message : String(err));
  }
  try {
    fs.rename(hold, prev);
  } catch {
    // the rolled-back binary stays at <bin>.rollback
  }
  const restoredSha256 = sha256File(selfPath);
  const statePath = opts?.statePath ?? cliStatePath();
  const prior = loadCliUpdateState(statePath);
  saveCliUpdateState({ ...(prior ?? {}), sha256: restoredSha256, binaryPath: selfPath, updatedAt: new Date().toISOString() }, statePath);
  return { path: selfPath, restoredSha256, previousSha256 };
}

export async function fetchManthanNodeReleaseIndex(opts: {
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
}): Promise<{ artifacts: ManthanReleaseArtifact[]; releaseManifest: ReleaseManifestPayload }> {
  const host = opts.apiHost
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0]!;
  const url = `https://${host}/v1/enterprise/manthan-node/releases`;
  let res: Response;
  try {
    res = await fetch(url, {
      headers: {
        Authorization: `Bearer ${opts.apiKey}`,
        "X-Enterprise-Id": opts.enterpriseId,
      },
    });
  } catch (err) {
    throw new ManthanUserError(
      manthanError("API_UNREACHABLE", {
        detail: err instanceof Error ? err.message : String(err),
      }),
    );
  }
  if (res.status === 401 || res.status === 403) {
    throw new ManthanUserError(manthanError("AUTH_FAILED"));
  }
  if (!res.ok) {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        detail: `releases HTTP ${res.status}`,
      }),
    );
  }
  const body = (await res.json()) as {
    artifacts?: ManthanReleaseArtifact[];
    available?: boolean;
    releaseManifest?: ReleaseManifestPayload;
  };
  return { artifacts: body.artifacts || [], releaseManifest: body.releaseManifest ?? null };
}

export async function fetchManthanNodeReleases(opts: {
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
}): Promise<ManthanReleaseArtifact[]> {
  return (await fetchManthanNodeReleaseIndex(opts)).artifacts;
}

export type TrustedRelease = {
  sha256: string;
  bytes: number;
  /** null: no release key is embedded, so the sha256 comes from the authenticated releases endpoint. */
  signed: SignedRelease | null;
};

/**
 * Decide which sha256 the update may install.
 *
 * No embedded key (today): the releases endpoint's sha256, fetched over TLS with the member key.
 * Embedded key: the manifest must carry a valid minisign signature from a trusted key, list this
 * binary, agree with the listing, and not be older than the last verified release on this Mac.
 * Any failure throws before anything is downloaded or replaced.
 */
export function resolveTrustedRelease(opts: {
  artifact: ManthanReleaseArtifact;
  releaseManifest: ReleaseManifestPayload;
  trustedKeys: readonly string[];
  lastVerifiedCreatedAt?: string | null;
}): TrustedRelease {
  const art = opts.artifact;
  try {
    if (!isSafeReleaseBinaryName(art.binaryName)) {
      throw new ReleaseVerifyError("bad_manifest", `Release binary name ${JSON.stringify(art.binaryName)} is not a plain file name.`);
    }
    if (!/^[a-f0-9]{64}$/i.test(String(art.sha256 || ""))) {
      throw new ReleaseVerifyError("bad_manifest", `Release listing for ${art.binaryName} has no valid sha256.`);
    }
    if (opts.trustedKeys.length === 0) {
      checkUnsignedManifest(art, opts.releaseManifest);
      return { sha256: art.sha256.toLowerCase(), bytes: art.bytes, signed: null };
    }
    const signed = verifySignedRelease({
      payload: opts.releaseManifest,
      trustedKeys: opts.trustedKeys,
      binaryName: art.binaryName,
    });
    if (signed.file.sha256 !== art.sha256.toLowerCase()) {
      throw new ReleaseVerifyError(
        "listing_mismatch",
        `Published ${art.binaryName} (sha256 ${art.sha256}) is not the one in the signed manifest (sha256 ${signed.file.sha256}).`,
      );
    }
    const prev = opts.lastVerifiedCreatedAt ? Date.parse(opts.lastVerifiedCreatedAt) : NaN;
    const next = signed.createdAt ? Date.parse(signed.createdAt) : NaN;
    if (Number.isFinite(prev) && (!Number.isFinite(next) || next < prev)) {
      throw new ReleaseVerifyError(
        "rollback",
        `Signed release manifest (${signed.createdAt ?? "no date"}) is older than the release already verified on this Mac (${opts.lastVerifiedCreatedAt}).`,
      );
    }
    return { sha256: signed.file.sha256, bytes: signed.file.bytes, signed };
  } catch (err) {
    if (err instanceof ReleaseVerifyError) {
      throw new ManthanUserError(
        manthanError("CLI_UPDATE_FAILED", {
          title: "This Manthan update could not be verified, so nothing was installed.",
          action: productText().update.verifyFailed,
          detail: `release_verify:${err.reason} ${err.message}`,
        }),
      );
    }
    throw err;
  }
}

function writeDownloadPercent(pct: number, tty: boolean, last: { pct: number }): void {
  if (pct === last.pct) return;
  if (!tty && pct % 10 !== 0 && pct !== 100) return;
  last.pct = pct;
  const line = `[manthan] Downloading latest Manthan… ${pct}%`;
  if (tty) process.stderr.write(`\r${line}`);
  else console.log(line);
}

async function downloadWithPercent(opts: {
  url: string;
  dest: string;
  headers: Record<string, string>;
  expectedBytes?: number;
  /** Default: global fetch. Local update passes its injectable fetcher. */
  fetcher?: ReleaseFetcher;
  /** Default: CLI_UPDATE_FAILED with the last error as detail. */
  onFail?: (lastErr: string) => never;
}): Promise<void> {
  const tty = process.stderr.isTTY === true;
  const last = { pct: -1 };
  let lastErr = "";
  const doFetch = opts.fetcher ?? fetch;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await doFetch(opts.url, {
        headers: opts.headers,
        signal: AbortSignal.timeout(10 * 60_000),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }
      const headerLen = Number(res.headers.get("content-length"));
      const total =
        Number.isFinite(headerLen) && headerLen > 0
          ? headerLen
          : opts.expectedBytes && opts.expectedBytes > 0
            ? opts.expectedBytes
            : 0;
      const writer = Bun.file(opts.dest).writer();
      const reader = res.body.getReader();
      let received = 0;
      writeDownloadPercent(0, tty, last);
      try {
        while (true) {
          const chunk = await reader.read();
          if (chunk.done) break;
          received += chunk.value.byteLength;
          // The verified size is known: a host sending more is wrong, and must not fill the disk
          // beside the binary before the sha256 check would refuse the file anyway.
          if (opts.expectedBytes && opts.expectedBytes > 0 && received > opts.expectedBytes) {
            throw new Error(`the download is larger than the ${opts.expectedBytes} bytes the signed manifest lists`);
          }
          writer.write(chunk.value);
          if (total > 0) {
            writeDownloadPercent(Math.min(99, Math.floor((received / total) * 100)), tty, last);
          }
        }
        await writer.end();
      } catch (err) {
        try {
          await writer.end();
        } catch {
          // ignore a writer close after a failed read
        }
        throw err;
      }
      writeDownloadPercent(100, tty, last);
      if (tty) process.stderr.write("\n");
      return;
    } catch (err) {
      if (tty && last.pct >= 0) process.stderr.write("\n");
      lastErr = err instanceof Error ? err.message : String(err);
      try {
        unlinkSync(opts.dest);
      } catch {
        // ignore a missing partial file
      }
      last.pct = -1;
    }
  }
  if (opts.onFail) opts.onFail(lastErr || "download failed");
  throw new ManthanUserError(
    manthanError("CLI_UPDATE_FAILED", {
      detail: lastErr || "download failed",
    }),
  );
}

export async function downloadManthanNodeBinary(opts: {
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
  /** Prefer bare binary name (not .zip) for simpler install. */
  binaryName: string;
  expectedSha256: string;
  expectedBytes?: number;
}): Promise<string> {
  const host = opts.apiHost
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0]!;
  if (!isSafeReleaseBinaryName(opts.binaryName)) {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", { detail: `release_verify:bad_manifest unsafe binary name` }),
    );
  }
  const url = `https://${host}/v1/enterprise/manthan-node/download/${encodeURIComponent(opts.binaryName)}`;
  const dir = mkdtempSync(join(tmpdir(), "manthan-update-"));
  const dest = join(dir, opts.binaryName);

  await downloadWithPercent({
    url,
    dest,
    headers: {
      Authorization: `Bearer ${opts.apiKey}`,
      "X-Enterprise-Id": opts.enterpriseId,
    },
    expectedBytes: opts.expectedBytes,
  });

  const got = sha256File(dest);
  if (got.toLowerCase() !== opts.expectedSha256.toLowerCase()) {
    try {
      unlinkSync(dest);
    } catch {
      // ignore
    }
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "Downloaded Manthan did not match the expected checksum.",
        action: productText().update.checksumMismatch,
        detail: `expected=${opts.expectedSha256} got=${got}`,
      }),
    );
  }
  chmodSync(dest, 0o755);
  return dest;
}

/** How the installed or offered binary was checked. */
export type UpdateVerification =
  | { kind: "signed"; keyId: string; createdAt: string | null }
  | { kind: "sha256_only" };

/**
 * The line `manthan update` prints about how the release was checked. With no embedded key
 * (today) it must not say "verified" or "signed": the sha256 only proves the bytes match what
 * the authenticated releases endpoint listed, not who built them.
 */
export function releaseVerificationNote(v: UpdateVerification): string {
  return v.kind === "signed"
    ? `release signature verified (key ${v.keyId})`
    : "release checked by sha256 (no release signing key in this build)";
}

export type UpdateResult = (
  | {
      status: "up_to_date";
      sha256: string;
      path: string;
      remoteSha256: string;
      artifactId: string;
      apiHost: string;
    }
  | {
      status: "updated";
      sha256: string;
      path: string;
      artifactId: string;
      bytes: number;
      apiHost: string;
    }
  | {
      status: "check_only";
      current: string;
      remote: string;
      path: string;
      artifactId: string;
      apiHost: string;
    }
) & { verification: UpdateVerification };

export async function runManthanSelfUpdate(opts: {
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
  /** When true, only report whether an update is available. */
  checkOnly?: boolean;
  arch?: string;
  selfPath?: string | null;
  /** Tests only. Default: COMMERCIAL_RELEASE_PUBKEYS (empty today). */
  trustedKeys?: readonly string[];
  /** Tests only. Default: cliStatePath(). */
  statePath?: string;
  /** Tests only. Default: run the staged binary with `--version` before installing it. */
  smokeCheck?: (stagedPath: string) => string | null;
  /** Tests only. File operations used to swap the binary. */
  replaceFs?: ReplaceFs;
  /** Tests only. Default: the build stamp compiled into this binary (null from source). */
  currentBuildStamp?: string | null;
}): Promise<UpdateResult> {
  const selfPath =
    opts.selfPath !== undefined
      ? opts.selfPath
      : resolveSelfBinaryPath();
  if (!selfPath || !existsSync(selfPath)) {
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "This Manthan install can't self-update.",
        action: productText().update.notSelfUpdatable,
      }),
    );
  }

  const apiHost = opts.apiHost
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0]!;
  const statePath = opts.statePath || cliStatePath();
  const index = await fetchManthanNodeReleaseIndex({
    apiHost: opts.apiHost,
    apiKey: opts.apiKey,
    enterpriseId: opts.enterpriseId,
  });
  const arch = opts.arch || process.arch;
  const art = pickManthanNodeArtifact(index.artifacts, arch);
  if (!art) {
    if (arch === "x64" || arch === "x86_64") {
      throw new ManthanUserError(
        manthanError("CLI_UPDATE_FAILED", {
          title: "Manthan needs a Mac with Apple silicon.",
          action: "Intel Macs are not supported: the bundled llama.cpp model server is built for Apple silicon only.",
        }),
      );
    }
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "No Manthan build is published for this Mac yet.",
        action: productText().update.noBuildPublished,
      }),
    );
  }

  // Verify before comparing, downloading or replacing: with an embedded key, an unsigned or
  // badly signed release stops here and the installed binary is not touched.
  const prior = loadCliUpdateState(statePath);
  const trusted = resolveTrustedRelease({
    artifact: art,
    releaseManifest: index.releaseManifest,
    trustedKeys: opts.trustedKeys ?? COMMERCIAL_RELEASE_PUBKEYS,
    lastVerifiedCreatedAt: prior?.releaseCreatedAt ?? null,
  });
  const verification: UpdateVerification = trusted.signed
    ? { kind: "signed", keyId: trusted.signed.keyId, createdAt: trusted.signed.createdAt }
    : { kind: "sha256_only" };
  const releaseCreatedAt = trusted.signed?.createdAt ?? prior?.releaseCreatedAt;

  const currentSha = sha256File(selfPath);
  if (currentSha.toLowerCase() === trusted.sha256) {
    saveCliUpdateState(
      {
        sha256: currentSha,
        binaryPath: selfPath,
        updatedAt: new Date().toISOString(),
        artifactId: art.id,
        ...(releaseCreatedAt ? { releaseCreatedAt } : {}),
        ...(prior?.buildStampEpoch ? { buildStampEpoch: prior.buildStampEpoch } : {}),
      },
      statePath,
    );
    return {
      status: "up_to_date",
      sha256: currentSha,
      remoteSha256: trusted.sha256,
      path: selfPath,
      artifactId: art.id,
      apiHost,
      verification,
    };
  }

  if (opts.checkOnly) {
    return {
      status: "check_only",
      current: currentSha,
      remote: trusted.sha256,
      path: selfPath,
      artifactId: art.id,
      apiHost,
      verification,
    };
  }

  // downloadManthanNodeBinary deletes the file and throws when its sha256 is not the trusted one.
  const downloaded = await downloadManthanNodeBinary({
    apiHost: opts.apiHost,
    apiKey: opts.apiKey,
    enterpriseId: opts.enterpriseId,
    binaryName: art.binaryName,
    expectedSha256: trusted.sha256,
    expectedBytes: trusted.bytes,
  });

  // Downgrade guard (S-6): the stamp inside the downloaded bytes must be newer than this binary's
  // and than the newest one installed on this Mac. Read from bytes; nothing is executed first.
  const verdict = checkBuildStampUpgrade({
    current: opts.currentBuildStamp !== undefined ? opts.currentBuildStamp : CURRENT_BUILD_STAMP,
    recordedEpoch: prior?.buildStampEpoch ?? null,
    offered: readBuildStampFromBytes(readFileSync(downloaded)),
  });
  if (!verdict.ok) {
    try {
      unlinkSync(downloaded);
    } catch {
      // ignore
    }
    throw new ManthanUserError(
      manthanError("CLI_UPDATE_FAILED", {
        title: "This Manthan update is older than the one installed, so nothing was installed.",
        action: productText().update.olderBuild,
        detail: `release_verify:${verdict.reason} ${verdict.message}`,
      }),
    );
  }
  const buildStampEpoch = verdict.offeredEpoch ?? prior?.buildStampEpoch;

  console.log("[manthan] Installing update…");
  try {
    replaceBinaryAtomic({
      currentPath: selfPath,
      newBinaryPath: downloaded,
      expectedSha256: trusted.sha256,
      smokeCheck: opts.smokeCheck ?? smokeCheckManthanBinary,
      fs: opts.replaceFs,
    });
  } finally {
    try {
      unlinkSync(downloaded);
    } catch {
      // ignore
    }
  }

  const installedSha = sha256File(selfPath);
  saveCliUpdateState(
    {
      sha256: installedSha,
      binaryPath: selfPath,
      updatedAt: new Date().toISOString(),
      artifactId: art.id,
      ...(releaseCreatedAt ? { releaseCreatedAt } : {}),
      ...(buildStampEpoch ? { buildStampEpoch } : {}),
    },
    statePath,
  );

  return {
    status: "updated",
    sha256: installedSha,
    path: selfPath,
    artifactId: art.id,
    bytes: trusted.bytes,
    apiHost,
    verification,
  };
}

// ---------------------------------------------------------------------------------------------
// Public channel update: public GitHub releases, verified with the signed release manifest
// (scripts/manthan-release-manifest.ts). Used only by the public build, and only when the user
// types `manthan update`. No background checks, no telemetry, no account.
// ---------------------------------------------------------------------------------------------

/** Fetch used by the public update. Tests inject one; the default is the global fetch. */
export type ReleaseFetcher = (url: string, init?: RequestInit) => Promise<Response>;

export { PUBLIC_BINARY_ASSET_DARWIN_ARM64, RELEASE_MANIFEST_NAME, RELEASE_MANIFEST_SIG_NAME };

const MAX_MANIFEST_BYTES = 64 * 1024;
const MAX_SIG_BYTES = 4 * 1024;

function trimRepoUrl(repoUrl: string): string {
  return repoUrl.trim().replace(/\/+$/, "");
}

/**
 * A fetcher that tries GitHub first and, only when that request fails at the network level (no
 * answer at all), asks the platform mirror for the same file name. HTTP answers from GitHub (404,
 * 5xx) are returned as they are: the mirror is a path around a blocked network, not a second opinion.
 */
export function withReleaseMirror(base: ReleaseFetcher, githubPrefix: string, mirror: { baseUrl: string; headers: Record<string, string> } | null): ReleaseFetcher {
  if (!mirror) return base;
  return (async (url: string, init?: RequestInit) => {
    try {
      return await base(url, init);
    } catch (err) {
      if (!String(url).startsWith(githubPrefix)) throw err;
      const name = String(url).slice(githubPrefix.length);
      const headers = { ...((init?.headers as Record<string, string>) ?? {}), ...mirror.headers };
      // The mirror request carries the workspace key: no redirects.
      return base(`${mirror.baseUrl.replace(/\/+$/, "")}/${name}`, { ...init, headers, redirect: "error" });
    }
  }) as ReleaseFetcher;
}

/** Human releases page for manual downloads. *//** Human releases page for manual downloads. */
export function publicReleasesPageUrl(repoUrl: string = MANTHAN_PUBLIC_REPO_URL): string {
  return `${trimRepoUrl(repoUrl)}/releases`;
}

/** Asset of the latest published (non-draft) release. */
export function publicLatestAssetUrl(name: string, repoUrl: string = MANTHAN_PUBLIC_REPO_URL): string {
  return `${trimRepoUrl(repoUrl)}/releases/latest/download/${encodeURIComponent(name)}`;
}

/** https only; plain http is allowed for loopback (the offline test fixture server). */
export function isAllowedReleaseUrl(url: string): boolean {
  let u: URL;
  try {
    u = new URL(url);
  } catch {
    return false;
  }
  if (u.protocol === "https:") return true;
  return u.protocol === "http:" && (u.hostname === "127.0.0.1" || u.hostname === "localhost" || u.hostname === "[::1]");
}

export type PublicUpdateResult = (
  | { status: "up_to_date"; path: string; sha256: string }
  | { status: "check_only"; path: string; current: string; remote: string }
  | { status: "updated"; path: string; sha256: string; bytes: number; previousPath: string }
) & {
  releasesPage: string;
  asset: string;
  version: string;
  /** Signing key id (minisign format) and the signed trusted comment. */
  keyId: string;
  trustedComment: string;
};

function localFail(title: string, action: string, detail?: string): never {
  throw new ManthanUserError(manthanError("CLI_UPDATE_FAILED", { title, action, ...(detail ? { detail } : {}) }));
}

/** The refusal printed while this build embeds no public release key (today). */
export function noReleaseKeyRefusal(repoUrl: string = MANTHAN_PUBLIC_REPO_URL): ManthanUserError {
  return new ManthanUserError(
    manthanError("CLI_UPDATE_FAILED", {
      title: "This build has no release signing key, so it cannot verify an update and will not install one.",
      action: `Download releases manually from ${publicReleasesPageUrl(repoUrl)} and check them with minisign against the published public key.`,
      detail: "release_verify:no_release_key",
    }),
  );
}

async function fetchSmallReleaseFile(opts: {
  fetcher: ReleaseFetcher;
  url: string;
  maxBytes: number;
  releasesPage: string;
  /** Default: "No signed release was found". */
  on404?: () => never;
}): Promise<Uint8Array> {
  const unreachable = (detail: string): never =>
    localFail(
      "Couldn't download the release files, so nothing was installed.",
      `Your current Manthan is unchanged. Check your network and run \`manthan update\` again, or download from ${opts.releasesPage}`,
      detail,
    );
  if (!isAllowedReleaseUrl(opts.url)) unreachable(`refused non-https release url ${opts.url}`);
  let res: Response;
  try {
    res = await opts.fetcher(opts.url, { redirect: "follow", signal: AbortSignal.timeout(60_000) });
  } catch (err) {
    return unreachable(`${opts.url}: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (res.status === 404) {
    if (opts.on404) opts.on404();
    localFail(
      "No signed release was found, so nothing was installed.",
      `Your current Manthan is unchanged. See ${opts.releasesPage}`,
      `${opts.url}: HTTP 404`,
    );
  }
  if (!res.ok) unreachable(`${opts.url}: HTTP ${res.status}`);
  const declared = Number(res.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > opts.maxBytes) unreachable(`${opts.url}: ${declared} bytes is too large`);
  let body: Uint8Array;
  try {
    body = new Uint8Array(await res.arrayBuffer());
  } catch (err) {
    return unreachable(`${opts.url}: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (body.byteLength > opts.maxBytes) unreachable(`${opts.url}: ${body.byteLength} bytes is too large`);
  return body;
}

function mergeIds(...lists: Array<readonly string[] | undefined>): string[] {
  return [...new Set(lists.flatMap((l) => (l ?? []).map((k) => k.toUpperCase())))].sort();
}

/**
 * `manthan update` of a public build.
 *
 *   1. No embedded public key (today): refuse before any network, pointing at the releases page.
 *   2. Download `manthan-release-manifest.json` and its `.minisig` from the latest public release.
 *   3. Verify (scripts/manthan-release-manifest.ts): signature by a key of this build's public list
 *      only, signer not revoked, channel "public" in the manifest and the trusted comment, an
 *      artifact for this os and arch.
 *   4. Same sha256 as the running binary: up to date.
 *   5. Replay and downgrade: the signed version, build stamp and creation time must be newer than
 *      the running binary and the newest public release recorded on this machine.
 *   6. Download into the binary's own folder, check size, sha256 and the build stamp inside the
 *      bytes against the signed manifest, then replaceBinaryAtomic with keepPrevious (smoke test
 *      before and after the swap, automatic restore, `<bin>.previous` kept for --rollback).
 * Every failure before the swap leaves the installed binary untouched.
 */
export async function runManthanPublicSelfUpdate(opts: {
  checkOnly?: boolean;
  arch?: string;
  /** Tests only. Default: process.platform. */
  os?: string;
  selfPath?: string | null;
  /** Tests only. Default: PUBLIC_RELEASE_PUBKEYS (this build's list; never the commercial one). */
  trustedKeys?: readonly string[];
  /** Tests only. Default: PUBLIC_REVOKED_KEY_IDS. */
  revokedKeyIds?: readonly string[];
  /** Tests only. Default: MANTHAN_PUBLIC_REPO_URL. */
  repoUrl?: string;
  /** Tests only. Default: global fetch. */
  fetcher?: ReleaseFetcher;
  /** Tests only. Default: cliStatePath(). */
  statePath?: string;
  /** Tests only. Default: run the binary with `--version` before and after installing it. */
  smokeCheck?: (path: string) => string | null;
  /** Tests only. File operations used to swap the binary. */
  replaceFs?: ReplaceFs;
  /** Tests only. Default: the build stamp compiled into this binary (null from source). */
  currentBuildStamp?: string | null;
  /** Tests only. Default: the version compiled into this binary (null from source). */
  currentVersion?: string | null;
  /** Tests only. Default: "public". The channel is fixed by the build. */
  channel?: ReleaseChannel;
  /**
   * Unified runtime (U7): a Mac connected to Manthan Cloud that cannot reach GitHub reads the same
   * signed release files from the platform mirror. Used only when the GitHub request fails at the
   * network level; every check below (signature, channel, version, size, sha256, build stamp,
   * floors) is the same, so the mirror cannot make an unsigned or older binary acceptable.
   */
  mirror?: { baseUrl: string; headers: Record<string, string> } | null;
}): Promise<PublicUpdateResult> {
  const repoUrl = opts.repoUrl ?? MANTHAN_PUBLIC_REPO_URL;
  const releasesPage = publicReleasesPageUrl(repoUrl);
  const trustedKeys = opts.trustedKeys ?? PUBLIC_RELEASE_PUBKEYS;
  if (trustedKeys.length === 0) throw noReleaseKeyRefusal(repoUrl);

  const notVerified = (err: ReleaseVerifyError): never =>
    localFail(
      "This Manthan update could not be verified, so nothing was installed.",
      `Your current Manthan is unchanged. Download the release from ${releasesPage} and check it with minisign against the published public key.`,
      `release_verify:${err.reason} ${err.message}`,
    );
  try {
    parseTrustedKeys(trustedKeys);
  } catch (err) {
    if (err instanceof ReleaseVerifyError) notVerified(err);
    throw err;
  }

  const selfPath = opts.selfPath !== undefined ? opts.selfPath : resolveSelfBinaryPath();
  if (!selfPath || !existsSync(selfPath)) {
    return localFail(
      "This Manthan install can't self-update.",
      `Use the packed binary (not a source checkout), or download a release from ${releasesPage}`,
    );
  }
  const arch = opts.arch || process.arch;
  if (arch === "x64" || arch === "x86_64") {
    localFail(
      "Manthan needs a Mac with Apple silicon.",
      "Intel Macs are not supported: the bundled llama.cpp model server is built for Apple silicon only.",
    );
  }
  const os = opts.os || process.platform;
  const fetcher = withReleaseMirror(opts.fetcher ?? fetch, `${trimRepoUrl(repoUrl)}/releases/latest/download/`, opts.mirror ?? null);
  const statePath = opts.statePath || cliStatePath();
  const prior = loadCliUpdateState(statePath);

  const manifestBytes = await fetchSmallReleaseFile({
    fetcher,
    url: publicLatestAssetUrl(RELEASE_MANIFEST_NAME, repoUrl),
    maxBytes: MAX_MANIFEST_BYTES,
    releasesPage,
  });
  const sigBytes = await fetchSmallReleaseFile({
    fetcher,
    url: publicLatestAssetUrl(RELEASE_MANIFEST_SIG_NAME, repoUrl),
    maxBytes: MAX_SIG_BYTES,
    releasesPage,
    on404: () => notVerified(new ReleaseVerifyError("missing_signature", "The release has no manifest signature.")),
  });

  let v: VerifiedReleaseManifest;
  try {
    v = verifyReleaseManifest({
      manifest: manifestBytes,
      signature: Buffer.from(sigBytes).toString("utf8"),
      trustedKeys,
      revokedKeyIds: mergeIds(opts.revokedKeyIds ?? PUBLIC_REVOKED_KEY_IDS, prior?.revokedKeyIds),
      channel: opts.channel ?? "public",
      os,
      arch,
    });
  } catch (err) {
    if (err instanceof ReleaseVerifyError) return notVerified(err);
    throw err;
  }
  const asset = v.artifact.name;
  const want = v.artifact.sha256;
  const signer = { keyId: v.keyId, trustedComment: v.trustedComment, releasesPage, asset, version: v.manifest.version };
  const revokedKeyIds = mergeIds(prior?.revokedKeyIds, v.manifest.revokedKeys);

  const currentSha = sha256File(selfPath);
  if (currentSha === want) {
    if (prior && revokedKeyIds.join() !== mergeIds(prior.revokedKeyIds).join()) {
      saveCliUpdateState({ ...prior, revokedKeyIds }, statePath);
    }
    return { status: "up_to_date", path: selfPath, sha256: currentSha, ...signer };
  }

  // Replay and downgrade guards, on signed values, before anything is downloaded.
  const rollback = (message: string): never =>
    localFail(
      "This Manthan update is not newer than the one installed, so nothing was installed.",
      "Your current Manthan is unchanged.",
      `release_verify:rollback ${message}`,
    );
  const currentVersion = opts.currentVersion !== undefined ? opts.currentVersion : DEFINED_VERSION;
  for (const [label, floor] of [
    ["running", currentVersion],
    ["installed", prior?.publicRelease?.version ?? null],
  ] as const) {
    if (floor && isReleaseVersion(floor) && compareReleaseVersions(v.manifest.version, floor) <= 0) {
      rollback(`release ${v.manifest.version} is not newer than the ${label} version ${floor}`);
    }
  }
  const priorCreated = prior?.publicRelease?.createdAt ? Date.parse(prior.publicRelease.createdAt) : NaN;
  if (Number.isFinite(priorCreated) && Date.parse(v.manifest.createdAt) <= priorCreated) {
    rollback(`release created ${v.manifest.createdAt} is not newer than the installed release (${prior?.publicRelease?.createdAt})`);
  }
  const signedStamp = parseBuildStamp(v.manifest.buildStamp);
  const stampVerdict = checkBuildStampUpgrade({
    current: opts.currentBuildStamp !== undefined ? opts.currentBuildStamp : CURRENT_BUILD_STAMP,
    recordedEpoch: prior?.buildStampEpoch ?? null,
    offered: { stamp: signedStamp, ambiguous: false },
  });
  if (!stampVerdict.ok) rollback(stampVerdict.message);

  if (opts.checkOnly) {
    return { status: "check_only", path: selfPath, current: currentSha, remote: want, ...signer };
  }

  const dir = dirname(selfPath);
  try {
    accessSync(dir, fsConstants.W_OK);
  } catch (err) {
    localFail(
      `Manthan cannot write to ${dir}, so nothing was installed.`,
      `Your current Manthan is unchanged. Give your user write access to ${dir}, or reinstall into a folder you own (install.sh --prefix). Never use sudo.`,
      err instanceof Error ? err.message : String(err),
    );
  }
  // Same folder as the binary: the final rename never crosses a volume.
  const downloaded = join(dir, `.${basename(selfPath)}.download-${process.pid}`);
  try {
    await downloadWithPercent({
      url: publicLatestAssetUrl(asset, repoUrl),
      dest: downloaded,
      headers: {},
      fetcher,
      expectedBytes: v.artifact.size,
      onFail: (lastErr) =>
        localFail(
          "Couldn't download the update, so nothing was installed.",
          `Your current Manthan is unchanged. Check your network and run \`manthan update\` again, or download from ${releasesPage}`,
          lastErr,
        ),
    });
    const bytes = readFileSync(downloaded);
    if (bytes.byteLength !== v.artifact.size) {
      notVerified(
        new ReleaseVerifyError("listing_mismatch", `Downloaded ${asset} is ${bytes.byteLength} bytes; the signed manifest says ${v.artifact.size}.`),
      );
    }
    const got = sha256File(downloaded);
    if (got !== want) {
      notVerified(new ReleaseVerifyError("listing_mismatch", `Downloaded ${asset} (sha256 ${got}) is not the one in the signed manifest (sha256 ${want}).`));
    }
    const inBytes = readBuildStampFromBytes(bytes);
    if (inBytes.ambiguous || !inBytes.stamp || !signedStamp || inBytes.stamp.epoch !== signedStamp.epoch || inBytes.stamp.commit !== signedStamp.commit) {
      notVerified(new ReleaseVerifyError("listing_mismatch", `The build stamp inside ${asset} is not the one in the signed manifest.`));
    }
    console.log("[manthan] Installing update…");
    replaceBinaryAtomic({
      currentPath: selfPath,
      newBinaryPath: downloaded,
      expectedSha256: want,
      smokeCheck: opts.smokeCheck ?? smokeCheckManthanBinary,
      fs: opts.replaceFs,
      keepPrevious: true,
    });
    const installedSha = sha256File(selfPath);
    const buildStampEpoch = stampVerdict.ok ? (stampVerdict.offeredEpoch ?? prior?.buildStampEpoch) : prior?.buildStampEpoch;
    saveCliUpdateState(
      {
        sha256: installedSha,
        binaryPath: selfPath,
        updatedAt: new Date().toISOString(),
        artifactId: asset,
        // The commercial channel's rollback floor is kept as it was (never dropped here).
        ...(prior?.releaseCreatedAt ? { releaseCreatedAt: prior.releaseCreatedAt } : {}),
        ...(buildStampEpoch ? { buildStampEpoch } : {}),
        publicRelease: { version: v.manifest.version, createdAt: v.manifest.createdAt },
        ...(revokedKeyIds.length ? { revokedKeyIds } : {}),
      },
      statePath,
    );
    return { status: "updated", path: selfPath, sha256: installedSha, bytes: bytes.byteLength, previousPath: previousBinaryPath(selfPath), ...signer };
  } finally {
    try {
      rmSync(downloaded, { force: true });
    } catch {
      // ignore
    }
  }
}
