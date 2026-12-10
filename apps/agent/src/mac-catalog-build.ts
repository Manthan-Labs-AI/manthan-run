/**
 * Catalog build selection for `manthan run` on a Mac: the CLI picks the build
 * (quant) for this Mac and sets MANTHAN_MODEL_BUILD; the agent resolves it here.
 *
 * The CLI picks the build for this Mac and starts the preset id that downloads
 * exactly that build (`macPresetIdForBuild`). Here, for such a preset:
 * - A file already on disk keeps working; nobody is forced to re-download and a
 *   multi-GB file is never hashed just to start. A recorded hash that disagrees
 *   with the catalog only warns.
 * - A new download comes from the pinned upstream revision (never `main`) and
 *   the first file must match the catalog sha256 before it is used.
 * - macOS only, and only when the preset's file name is the catalog file, so
 *   Linux agents and presets that point at a different artifact are unchanged.
 */
import { existsSync, statSync, unlinkSync } from "node:fs";
import { join } from "node:path";
import { getMacCatalogEntry, macBuildForPresetId } from "../../../shared/mac-catalog";
import type { MacCatalogEntry, MacGgufBuild } from "../../../shared/mac-catalog-types";
import { buildFiles, recordedSha256, rememberSha256, setActiveMacWeights, sha256FileStream } from "./mac-hardware";

export const MODEL_BUILD_ENV = "MANTHAN_MODEL_BUILD";

/** Catalog entry + build behind a preset, or null (preset path unchanged). */
export function macCatalogBuildForPreset(
  presetId: string,
  presetFilename: string,
  platform: NodeJS.Platform = process.platform,
): { entry: MacCatalogEntry; build: MacGgufBuild } | null {
  if (platform !== "darwin") return null;
  if (/^(0|false|off|no)$/i.test((process.env.MANTHAN_CATALOG_DOWNLOAD || "").trim())) return null;
  const hit = macBuildForPresetId(presetId);
  if (!hit || hit.build.file !== presetFilename || !isPinnedRevision(hit.build.revision)) return null;
  const entry = getMacCatalogEntry(hit.entryId);
  return entry ? { entry, build: hit.build } : null;
}

export function isPinnedRevision(rev: string | null | undefined): boolean {
  return /^[0-9a-f]{40}$/i.test(String(rev || ""));
}

/** `https://huggingface.co/<repo>/resolve/<sha>/<file>`. */
export function catalogBuildUrl(b: Pick<MacGgufBuild, "hfRepo" | "revision">, file: string): string {
  if (!isPinnedRevision(b.revision)) {
    throw new Error(`catalog build ${b.hfRepo} is not pinned to a commit (revision=${b.revision})`);
  }
  const path = file.split("/").map(encodeURIComponent).join("/");
  return `https://huggingface.co/${b.hfRepo}/resolve/${b.revision}/${path}`;
}

export function findBuild(entry: MacCatalogEntry, quant: string | null | undefined): MacGgufBuild | null {
  const q = String(quant || "").trim().toLowerCase();
  if (!q) return null;
  return entry.builds.find((b) => b.quant.toLowerCase() === q) ?? null;
}

function sizeOf(path: string): number {
  try {
    return statSync(path).size;
  } catch {
    return -1;
  }
}

export type CatalogBuildPlan =
  /** Use the preset's existing file (same build under its older name). */
  | { kind: "legacy"; path: string }
  /** All build files are present. */
  | { kind: "cached"; build: MacGgufBuild; path: string }
  /** Download these files (pinned URLs), then verify. */
  | { kind: "download"; build: MacGgufBuild; path: string; files: Array<{ url: string; dest: string }> };

/**
 * Decide what to load for `entry` + requested quant. Pure apart from `exists`
 * and `size`, which tests stub.
 */
export function planCatalogBuild(opts: {
  entry: MacCatalogEntry;
  quant: string;
  modelsDir: string;
  presetFilename?: string | null;
  exists?: (p: string) => boolean;
  size?: (p: string) => number;
  /** A file smaller than this is a broken leftover, not a download (default 1 MB). */
  minBytes?: number;
}): CatalogBuildPlan | null {
  const build = findBuild(opts.entry, opts.quant);
  if (!build) return null;
  const exists = opts.exists ?? existsSync;
  const size = opts.size ?? sizeOf;
  const files = buildFiles(build);
  const path = join(opts.modelsDir, build.file);
  const minBytes = opts.minBytes ?? 1_000_000;
  const usable = (f: string) => exists(join(opts.modelsDir, f)) && size(join(opts.modelsDir, f)) >= minBytes;
  const present = files.every(usable);
  // Same file name as the preset: one file, present means usable (sha checked below).
  if (present) return { kind: "cached", build, path };
  // Older name on disk for the same build (single-file builds only, same size).
  if (opts.presetFilename && files.length === 1 && opts.presetFilename !== build.file) {
    const legacy = join(opts.modelsDir, opts.presetFilename);
    if (exists(legacy) && build.sizeBytes > 0 && size(legacy) === build.sizeBytes) {
      return { kind: "legacy", path: legacy };
    }
  }
  return {
    kind: "download",
    build,
    path,
    files: files
      .filter((f) => !usable(f))
      .map((f) => ({ url: catalogBuildUrl(build, f), dest: join(opts.modelsDir, f) })),
  };
}

/**
 * sha256 check of the build's first file. Uses a recorded hash for the same
 * size + mtime when there is one; hashes (streamed) otherwise and records it.
 */
export async function verifyBuildSha256(
  build: MacGgufBuild,
  path: string,
  hash: (p: string) => Promise<string> = sha256FileStream,
): Promise<{ ok: boolean; got: string }> {
  const want = build.sha256.toLowerCase();
  const recorded = recordedSha256(path);
  if (recorded) return { ok: recorded === want, got: recorded };
  const got = (await hash(path)).toLowerCase();
  rememberSha256(path, got);
  return { ok: got === want, got };
}

/**
 * Ensure the requested build is on disk and verified. Returns the path to load,
 * or null when the request does not name a catalog build of this entry.
 */
export async function ensureCatalogBuild(opts: {
  entry: MacCatalogEntry;
  quant: string;
  modelsDir: string;
  presetFilename?: string | null;
  minBytes?: number;
  download: (url: string, dest: string) => Promise<void>;
  log?: (line: string) => void;
}): Promise<{ path: string; build: MacGgufBuild | null; legacy: boolean } | null> {
  const plan = planCatalogBuild(opts);
  setActiveMacWeights(null);
  if (!plan) return null;
  const log = opts.log ?? ((l: string) => console.log(l));
  if (plan.kind === "legacy") {
    log(`using the model already downloaded at ${plan.path}`);
    // Same build under its older name (same size); the hash was not checked.
    const same = findBuild(opts.entry, opts.quant);
    if (same) setActiveMacWeights(activeWeightsFor(opts.entry, same, opts.presetFilename || same.file, null));
    return { path: plan.path, build: null, legacy: true };
  }
  if (plan.kind === "cached") {
    const recorded = recordedSha256(plan.path);
    const want = plan.build.sha256.toLowerCase();
    if (recorded && recorded !== want) {
      log(
        `note: ${plan.path} differs from the current ${opts.entry.displayName} ${plan.build.quant} build; ` +
          "it keeps working. Delete it to get the current build.",
      );
    }
    setActiveMacWeights(activeWeightsFor(opts.entry, plan.build, plan.build.file, recorded ? recorded === want : null));
    return { path: plan.path, build: plan.build, legacy: false };
  }
  log(`downloading ${opts.entry.displayName} (${plan.build.quant}) from revision ${plan.build.revision.slice(0, 12)}`);
  for (const f of plan.files) await opts.download(f.url, f.dest);
  log("checking the download (sha256)...");
  const v = await verifyBuildSha256(plan.build, plan.path);
  if (!v.ok) {
    try {
      unlinkSync(plan.path);
    } catch {
      /* keep going to the error */
    }
    throw new Error(
      `${opts.entry.displayName} ${plan.build.quant}: sha256 mismatch (expected ${plan.build.sha256}, got ${v.got}). ` +
        "The file was removed; run again to re-download.",
    );
  }
  setActiveMacWeights(activeWeightsFor(opts.entry, plan.build, plan.build.file, true));
  return { path: plan.path, build: plan.build, legacy: false };
}

/** Job execution metadata for the loaded build (weights revision + quant). */
function activeWeightsFor(entry: MacCatalogEntry, build: MacGgufBuild, file: string, sha256Verified: boolean | null) {
  return { modelId: entry.id, quant: build.quant, revision: build.revision, file, sha256Verified };
}
