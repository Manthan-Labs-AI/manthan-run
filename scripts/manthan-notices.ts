/**
 * `manthan licenses`: prints the third-party notices and licence texts embedded in this binary.
 *
 * A release build writes scripts/manthan-notices-bundle.ts before it compiles (the open-source
 * release workflow with `bun oss/licenses.ts --write-bundle`, the Mac pack script with its notices
 * step) and restores the empty stub afterwards. A development build has no embedded notices and
 * says where to find them instead. Read-only: no network, no files written.
 */
import { EMBEDDED_NOTICES } from "./manthan-notices-bundle";

export const NO_EMBEDDED_NOTICES =
  "This build carries no embedded third-party notices (development build). " +
  "See NOTICE, THIRD_PARTY_NOTICES.md and LICENSES/ in the source tree, or run `manthan licenses` on a release binary.";

/** The text `manthan licenses` prints. */
export function licensesText(embedded: string = EMBEDDED_NOTICES): string {
  return embedded.trim() ? (embedded.endsWith("\n") ? embedded : `${embedded}\n`) : `${NO_EMBEDDED_NOTICES}\n`;
}

export function cmdLicenses(write: (s: string) => void = (s) => process.stdout.write(s)): void {
  write(licensesText());
}
