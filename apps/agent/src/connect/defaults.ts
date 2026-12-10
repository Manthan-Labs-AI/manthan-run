import { createHash } from "node:crypto";

/**
 * Defaults for the optional cloud link. This is the only module that names Manthan Cloud hosts.
 * Nothing here is used unless the user links this machine to Manthan Cloud.
 */
export const DEFAULT_API_HOST = "api.manthanlabs.io";

/**
 * The only hosts a release build sends a Manthan credential to (key check, install-code redemption,
 * the signed mirror, the agent's connection). A valid DNS name over HTTPS is not enough: anything
 * else is refused before a request is made. Development builds may also use a local API.
 */
export const TRUSTED_API_HOSTS: readonly string[] = [DEFAULT_API_HOST];

/**
 * Retired host names that settings files written by older commercial builds may still hold. The open
 * tree does not spell them: they are matched by the SHA-256 of the lower-cased name and replaced by
 * the current host before any request (backward compatibility for the unified binary).
 */
const LEGACY_API_HOST_SHA256: Readonly<Record<string, string>> = {
  "fcfff72dca5ce8d6b54ad5a22407958e229bd64fcf7f7c64b799d1ce98936916": DEFAULT_API_HOST,
};

/** The current host for a retired one, or null. */
export function legacyApiHostReplacement(host: string): string | null {
  const h = host.trim().toLowerCase();
  if (!h) return null;
  return LEGACY_API_HOST_SHA256[createHash("sha256").update(h).digest("hex")] ?? null;
}

export function isTrustedApiHost(host: string): boolean {
  return TRUSTED_API_HOSTS.includes(host.trim().toLowerCase());
}
