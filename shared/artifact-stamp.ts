/**
 * Cache identity for a downloaded model file.
 * Filename alone is not enough: the same quant name can hide an older
 * conversion. A preset that sets `artifact` is refused unless the sidecar
 * matches source, revision, and URL.
 */

export type ArtifactIdentity = {
  source: string;
  revision: string;
};

export type ArtifactStamp = ArtifactIdentity & {
  url: string;
};

export function artifactStampPath(modelPath: string): string {
  return `${modelPath}.manthan-artifact.json`;
}

export function artifactStampMatches(
  actual: ArtifactStamp | null,
  expected: ArtifactStamp,
): boolean {
  if (!actual) return false;
  return (
    actual.url === expected.url &&
    actual.source === expected.source &&
    actual.revision === expected.revision
  );
}
