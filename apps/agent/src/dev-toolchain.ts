/**
 * Optional accelerators that need a developer toolchain must never pop Apple's
 * "install command line developer tools" dialog on a customer's Mac.
 *
 * On a Mac without the Command Line Tools, /usr/bin/{git,cc,clang,make,python3,pip3,otool,...}
 * are stubs that open that dialog when run. Only `xcode-select -p` is safe to ask: it prints
 * an error and exits non-zero, no dialog.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";

type Runner = (cmd: string, args: string[]) => { status: number | null; stdout: string };

const defaultRunner: Runner = (cmd, args) => {
  try {
    const r = spawnSync(cmd, args, { encoding: "utf8", timeout: 5000 });
    return { status: r.status, stdout: r.stdout || "" };
  } catch {
    return { status: null, stdout: "" };
  }
};

/** True when Xcode or the Command Line Tools are installed (never triggers the install dialog). */
export function macDeveloperToolsInstalled(
  run: Runner = defaultRunner,
  exists: (p: string) => boolean = existsSync,
): boolean {
  if (process.platform !== "darwin") return true;
  const r = run("xcode-select", ["-p"]);
  const dir = (r.stdout || "").trim();
  return r.status === 0 && !!dir && exists(dir);
}

/**
 * Why the Laguna DFlash build (Poolside llama.cpp from source + a Python convert) is skipped,
 * as one customer line, or null when it may run. Laguna then starts on the bundled runtime.
 */
export function lagunaDflashSkipReason(opts: {
  platform: NodeJS.Platform;
  /** scripts/setup-laguna-dflash.ts is present (source checkout). Never true in the packed binary. */
  setupScriptExists: boolean;
  devToolsInstalled: () => boolean;
}): string | null {
  if (!opts.setupScriptExists) {
    return "Laguna DFlash speedup is not part of this build. Starting Laguna without it.";
  }
  if (opts.platform === "darwin" && !opts.devToolsInstalled()) {
    return "Laguna DFlash speedup skipped (it needs Apple developer tools). Starting Laguna without it.";
  }
  return null;
}
