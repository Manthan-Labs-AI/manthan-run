/**
 * Quiet preflight for the Mac CLI before private inference starts.
 */
import { existsSync, mkdirSync, statfsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import {
  ManthanUserError,
  manthanError,
} from "../../../shared/manthan-cli-errors";
import { detectMachineCapabilities } from "./capabilities";
import {
  darwinProductVersion,
  userFacingRuntimeLabel,
} from "./runtime-lane";
import { manthanStateDir } from "../../../shared/state-dir";
import { distributionForBuild, type Distribution } from "../../../shared/release-channels";
import { formatBytes } from "./model-download";

export type PreflightReport = {
  ok: boolean;
  arch: string;
  macOS: string | null;
  ramTotalGb: number;
  ramFreeGb: number;
  diskFreeGb: number;
  runtimeLabel: string;
  warnings: string[];
};

function diskFreeBytes(path: string): number {
  try {
    mkdirSync(path, { recursive: true });
    const s = statfsSync(path);
    return Math.max(0, Number(s.bavail) * Number(s.bsize));
  } catch {
    return 0;
  }
}

/** Detail of the low-disk refusal. Public build: the decimal size (as Finder and the catalog). */
export function diskLowDetail(bytes: number, path: string, distribution: Distribution = distributionForBuild()): string {
  if (distribution === "public") return `${formatBytes(bytes)} free in ${path}`;
  return `free=${Math.round((bytes / 1024 ** 3) * 10) / 10}GB path=${path}`;
}

export async function runMacPreflight(opts?: {
  apiHost?: string;
  /** Skip network probe. */
  skipApi?: boolean;
  quiet?: boolean;
}): Promise<PreflightReport> {
  const quiet = opts?.quiet !== false;
  if (quiet) console.log("[manthan] Checking this Mac…");

  const caps = detectMachineCapabilities({ force: true });
  const macOS = darwinProductVersion();
  const cacheDir = manthanStateDir();
  const diskBytes = diskFreeBytes(cacheDir);
  const diskFree = Math.round((diskBytes / 1024 ** 3) * 10) / 10;
  const warnings: string[] = [];

  if (process.platform !== "darwin") {
    throw new ManthanUserError(
      manthanError("RUNTIME_INSTALL_FAILED", {
        title: "Manthan on this path supports macOS only.",
      }),
    );
  }

  if (diskFree > 0 && diskFree < 3) {
    throw new ManthanUserError(
      manthanError("DISK_LOW", {
        detail: diskLowDetail(diskBytes, cacheDir),
      }),
    );
  }
  if (caps.ramTotalGb > 0 && caps.ramTotalGb < 6) {
    warnings.push("This Mac has limited memory; smaller models work best.");
  }
  if (caps.ramFreeGb > 0 && caps.ramFreeGb < 2) {
    warnings.push("Little free memory; close other apps before starting.");
  }

  if (!opts?.skipApi && opts?.apiHost?.trim()) {
    const host = opts.apiHost
      .replace(/^https?:\/\//, "")
      .replace(/\/$/, "")
      .split("/")[0]!;
    try {
      const ctrl = new AbortController();
      const t = setTimeout(() => ctrl.abort(), 8000);
      const res = await fetch(`https://${host}/health`, {
        signal: ctrl.signal,
      });
      clearTimeout(t);
      if (!res.ok) {
        warnings.push("Manthan API health check did not succeed.");
      }
    } catch {
      // Don't hard-fail preflight on network; start may still work via VPN later.
      warnings.push("Could not reach Manthan yet (check network / VPN).");
    }
  }

  const runtimeLabel = userFacingRuntimeLabel({
    hostVersion: macOS || "15.0",
    arch: caps.arch,
    ramTotalGb: caps.ramTotalGb,
  });

  if (quiet) {
    console.log(`[manthan] ${runtimeLabel}`);
    for (const w of warnings) console.log(`[manthan] ${w}`);
  }

  return {
    ok: true,
    arch: caps.arch,
    macOS,
    ramTotalGb: caps.ramTotalGb,
    ramFreeGb: caps.ramFreeGb,
    diskFreeGb: diskFree,
    runtimeLabel,
    warnings,
  };
}

export function ensureInferPoolHome(): string {
  const dir = manthanStateDir();
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  return dir;
}
