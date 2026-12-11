/**
 * Build stamp embedded in the compiled `manthan` binary (security audit S-6, downgrade refusal).
 *
 * The release build (scripts/build-manthan-public.ts, and the commercial pack) compiles with
 *   --define MANTHAN_BUILD_STAMP="manthan-build-stamp:<unix seconds>:<commit>"
 * so the literal sits in the binary's bytes. `manthan update` reads the stamp from the downloaded
 * bytes (after the sha256 check, before anything runs or is installed) and refuses a binary that
 * is not strictly newer than the running one or the newest one this Mac has installed. No new
 * infrastructure: the stamp travels inside the binary, so an older genuine build cannot be passed
 * off as new by editing the listing.
 */

declare const MANTHAN_BUILD_STAMP: string | undefined;

/** The running binary's stamp; null under `bun` from source and in binaries built before this. */
export const CURRENT_BUILD_STAMP: string | null =
  typeof MANTHAN_BUILD_STAMP === "string" ? MANTHAN_BUILD_STAMP : null;

export type BuildStamp = { epoch: number; commit: string };

// Built from parts so this module's own source never matches the scan below.
const STAMP_RE = new RegExp(["manthan", "build", "stamp"].join("-") + ":(\\d{10}):([0-9a-f]{7,40}|unknown)(?![0-9a-z])", "g");

export function parseBuildStamp(text: string | null | undefined): BuildStamp | null {
  if (!text) return null;
  STAMP_RE.lastIndex = 0;
  const m = STAMP_RE.exec(text);
  if (!m || m.index !== 0 || m[0].length !== text.length) return null;
  return { epoch: Number(m[1]), commit: m[2]! };
}

/**
 * Stamp found in a binary's bytes. `ambiguous` when more than one distinct stamp is present
 * (refused: an honest build carries exactly one).
 */
export function readBuildStampFromBytes(bytes: Uint8Array): { stamp: BuildStamp | null; ambiguous: boolean } {
  const text = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("latin1");
  const seen = new Map<string, BuildStamp>();
  STAMP_RE.lastIndex = 0;
  for (let m = STAMP_RE.exec(text); m; m = STAMP_RE.exec(text)) {
    seen.set(m[0], { epoch: Number(m[1]), commit: m[2]! });
  }
  if (seen.size > 1) return { stamp: null, ambiguous: true };
  return { stamp: seen.values().next().value ?? null, ambiguous: false };
}

export type StampVerdict =
  | { ok: true; offeredEpoch: number | null }
  | { ok: false; reason: "rollback" | "ambiguous_stamp"; message: string };

/**
 * Allow the offered binary only when it is strictly newer than both the running binary and the
 * newest stamp recorded on this Mac. With no floor (an older, unstamped binary is running and
 * nothing is recorded) any offered binary is allowed, so existing installs can move onto stamped
 * builds. Once a floor exists, an unstamped binary is refused.
 */
export function checkBuildStampUpgrade(opts: {
  current: string | null;
  recordedEpoch?: number | null;
  offered: { stamp: BuildStamp | null; ambiguous: boolean };
}): StampVerdict {
  if (opts.offered.ambiguous) {
    return { ok: false, reason: "ambiguous_stamp", message: "The downloaded Manthan carries more than one build stamp." };
  }
  const currentEpoch = parseBuildStamp(opts.current)?.epoch ?? 0;
  const recorded = Number.isFinite(opts.recordedEpoch) ? Number(opts.recordedEpoch) : 0;
  const floor = Math.max(currentEpoch, recorded);
  const offered = opts.offered.stamp;
  if (floor > 0) {
    if (!offered) {
      return { ok: false, reason: "rollback", message: "The downloaded Manthan has no build stamp, so it is older than the one installed." };
    }
    if (offered.epoch <= floor) {
      return {
        ok: false,
        reason: "rollback",
        message: `The downloaded Manthan (built ${new Date(offered.epoch * 1000).toISOString()}) is not newer than the one installed (built ${new Date(floor * 1000).toISOString()}).`,
      };
    }
  }
  return { ok: true, offeredEpoch: offered?.epoch ?? null };
}
