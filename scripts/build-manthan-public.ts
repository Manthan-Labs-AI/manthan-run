#!/usr/bin/env bun
/**
 * Public build of the `manthan` binary (`bun run build` in the public repository; the release
 * workflow runs it). The commercial pack is a separate script, not in the public repository.
 *
 *   bun scripts/build-manthan-public.ts [--outfile dist/manthan] [--version <v>]
 *
 * Defines compiled into the binary:
 *   MANTHAN_DISTRIBUTION="public"   it updates only from the public channel (shared/release-channels.ts)
 *   MANTHAN_VERSION="<v>"           package.json version (or --version)
 *   MANTHAN_BUILD_STAMP="<stamp>"   from SOURCE_DATE_EPOCH (the release workflow sets it to the tag
 *                                   commit time) and the commit; the updater's downgrade guard and
 *                                   the signed manifest both use it. Without SOURCE_DATE_EPOCH the
 *                                   last commit time is used, so the build stays reproducible.
 *                                   Without git (source archive), MANTHAN_BUILD_COMMIT gives the commit.
 *   process.env.MANTHAN_BUILD_KIND="release"   test seams dropped; checked afterwards.
 * Same compile safety flags as the commercial pack (no autoload of .env, bunfig, tsconfig,
 * package.json from the folder the binary is started in).
 *
 * On macOS the compiled binary is re-signed ad hoc (`codesign --force --sign - --identifier manthan`)
 * and checked with `codesign -v`: the signature Bun writes is reported invalid once the payload is
 * appended. The ad hoc signature has no timestamp or identity, so two builds stay byte-identical.
 */
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { isReleaseVersion } from "./manthan-release-manifest";

export const PUBLIC_COMPILE_SAFETY_FLAGS = [
  "--no-compile-autoload-dotenv",
  "--no-compile-autoload-bunfig",
  "--no-compile-autoload-tsconfig",
  "--no-compile-autoload-package-json",
];

const ROOT = resolve(import.meta.dir, "..");

function git(args: string[]): string | null {
  const r = spawnSync("git", ["-C", ROOT, ...args], { encoding: "utf8" });
  return r.status === 0 ? String(r.stdout).trim() : null;
}

export function publicBuildDefines(opts: { version: string; epoch: number; commit: string }): string[] {
  if (!isReleaseVersion(opts.version)) throw new Error(`version ${opts.version} is not a release version (x.y.z[-pre])`);
  if (!Number.isInteger(opts.epoch) || opts.epoch < 1_000_000_000 || opts.epoch > 9_999_999_999) {
    throw new Error(`SOURCE_DATE_EPOCH ${opts.epoch} is not a 10-digit unix time`);
  }
  const commit = /^[0-9a-f]{7,40}$/.test(opts.commit) ? opts.commit : "unknown";
  const stamp = `${["manthan", "build", "stamp"].join("-")}:${opts.epoch}:${commit}`;
  return [
    "--define",
    'process.env.MANTHAN_BUILD_KIND="release"',
    "--define",
    'MANTHAN_DISTRIBUTION="public"',
    "--define",
    `MANTHAN_VERSION=${JSON.stringify(opts.version)}`,
    "--define",
    `MANTHAN_BUILD_STAMP=${JSON.stringify(stamp)}`,
  ];
}

/** Identifier of the ad hoc signature; fixed so the bytes do not depend on the output file name. */
export const PUBLIC_ADHOC_SIGN_IDENTIFIER = "manthan";

/** Ad hoc re-sign and verify a macOS binary. Returns null on success, else the reason. No-op off macOS. */
export function adhocSignMacBinary(file: string, platform: NodeJS.Platform = process.platform): string | null {
  if (platform !== "darwin") return null;
  const s = spawnSync("codesign", ["--force", "--sign", "-", "--identifier", PUBLIC_ADHOC_SIGN_IDENTIFIER, file], { encoding: "utf8" });
  if (s.status !== 0) return `codesign --sign - failed: ${String(s.stderr || s.error?.message || "").trim()}`;
  const v = spawnSync("codesign", ["-v", file], { encoding: "utf8" });
  if (v.status !== 0) return `codesign -v failed: ${String(v.stderr || v.error?.message || "").trim()}`;
  return null;
}

function main(argv: string[]): number {
  const arg = (n: string) => {
    const i = argv.indexOf(n);
    return i >= 0 ? argv[i + 1] : undefined;
  };
  const outfile = resolve(ROOT, arg("--outfile") ?? "dist/manthan");
  const version = arg("--version") ?? String(JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8")).version ?? "");
  const epochText = (process.env.SOURCE_DATE_EPOCH ?? "").trim() || git(["log", "-1", "--format=%ct"]) || "";
  if (!/^\d{10}$/.test(epochText)) {
    console.error("[build] SOURCE_DATE_EPOCH is not set and there is no commit to take the time from; refusing an unstamped build.");
    return 1;
  }
  // From git; a build from the source archive (no .git) takes it from MANTHAN_BUILD_COMMIT, so the
  // published binary can be reproduced byte for byte: SOURCE_DATE_EPOCH and MANTHAN_BUILD_COMMIT are
  // the two values in the signed manifest's buildStamp ("...:<epoch>:<commit>").
  const commit = git(["rev-parse", "--short=12", "HEAD"]) ?? ((process.env.MANTHAN_BUILD_COMMIT ?? "").trim() || "unknown");
  const defines = publicBuildDefines({ version, epoch: Number(epochText), commit });
  mkdirSync(dirname(outfile), { recursive: true });
  const b = spawnSync("bun", ["build", "scripts/manthan-node.ts", "--compile", ...PUBLIC_COMPILE_SAFETY_FLAGS, ...defines, `--outfile=${outfile}`], {
    cwd: ROOT,
    stdio: "inherit",
  });
  if (b.status !== 0) return b.status ?? 1;
  const c = spawnSync("bun", ["scripts/check-no-test-seams.ts", outfile], { cwd: ROOT, stdio: "inherit" });
  if (c.status !== 0) return c.status ?? 1;
  const signError = adhocSignMacBinary(outfile);
  if (signError) {
    console.error(`[build] ${signError}`);
    return 1;
  }
  console.log(`[build] ${outfile} version ${version} stamp epoch ${epochText} commit ${commit} channel public`);
  return 0;
}

if (import.meta.main) process.exit(main(process.argv.slice(2)));
