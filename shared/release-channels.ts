/**
 * Which distribution this binary is, and therefore which update channel it may use.
 *
 * Two distributions, two signing authorities, two update channels. Neither ever switches:
 *   public      built by the public repository (manthan-run) release workflow. `manthan update`
 *               uses only the public channel: the signed release manifest of the public GitHub
 *               releases, verified with PUBLIC_RELEASE_PUBKEYS. A connected account does not
 *               change that.
 *   commercial  built by Manthan's commercial pack (not in the public repository). `manthan update` uses only the commercial
 *               channel: the authenticated Manthan releases endpoint, verified with
 *               COMMERCIAL_RELEASE_PUBKEYS once that list is filled. It never downloads from the
 *               public releases.
 *
 * The build defines MANTHAN_DISTRIBUTION ("public" or "commercial"). Unset (running from source,
 * or an old pack script) is treated as commercial, so existing behaviour is kept, and is reported
 * as a development build.
 */

declare const MANTHAN_DISTRIBUTION: string | undefined;
declare const MANTHAN_VERSION: string | undefined;

export type Distribution = "public" | "commercial";
export type ReleaseChannel = Distribution;

/** The define as compiled in, or null when the build did not set one (source checkout). */
export const DEFINED_DISTRIBUTION: Distribution | null =
  typeof MANTHAN_DISTRIBUTION === "string" && (MANTHAN_DISTRIBUTION === "public" || MANTHAN_DISTRIBUTION === "commercial")
    ? MANTHAN_DISTRIBUTION
    : null;

/** Version compiled into the binary (the public build defines it from package.json), else null. */
export const DEFINED_VERSION: string | null =
  typeof MANTHAN_VERSION === "string" && MANTHAN_VERSION.trim() ? MANTHAN_VERSION.trim() : null;

/** The distribution this binary belongs to. Unset define: commercial (existing behaviour). */
export function distributionForBuild(defined: Distribution | null = DEFINED_DISTRIBUTION): Distribution {
  return defined ?? "commercial";
}

/** The only update channel this binary uses. Fixed at build time; nothing at run time changes it. */
export function releaseChannelForBuild(defined: Distribution | null = DEFINED_DISTRIBUTION): ReleaseChannel {
  return distributionForBuild(defined);
}

/** True when no distribution was compiled in (running from source). */
export function isDevBuild(defined: Distribution | null = DEFINED_DISTRIBUTION): boolean {
  return defined === null;
}

/** Trusted comment prefix of a public release manifest signature (signed bytes). */
export function publicManifestTrustedCommentPrefix(version: string): string {
  return `manthan-run release channel=public version=${version}`;
}

/** Trusted comment prefix of a commercial manifest signature (signed bytes). */
export const COMMERCIAL_MANIFEST_TRUSTED_COMMENT_PREFIX = "manthan-commercial ";
