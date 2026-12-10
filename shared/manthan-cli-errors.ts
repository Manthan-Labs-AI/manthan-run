/**
 * Manthan CLI errors: human titles + actions.
 * Quiet mode never names engines (llama / brew / dyld / GGUF).
 */
import { productText } from "./product-text";
import { type Distribution, distributionForBuild } from "./release-channels";

export type ManthanErrorCode =
  | "RUNTIME_OS_MISMATCH"
  | "RUNTIME_INSTALL_FAILED"
  | "RUNTIME_START_FAILED"
  | "RUNTIME_LIBRARY_MISSING"
  | "MEMORY_TOO_LOW"
  | "MODEL_UNSUPPORTED"
  | "AUTH_FAILED"
  | "API_UNREACHABLE"
  | "CONFIG_MISSING"
  | "DISK_LOW"
  | "CLI_UPDATE_FAILED"
  | "UNKNOWN";

export type ManthanCliError = {
  code: ManthanErrorCode;
  title: string;
  action: string;
  /** Support / verbose only. */
  detail?: string;
};

/**
 * Titles and default actions. Actions that name where to get help or updates depend on the build
 * and come from `productText` (`errorActions`); the action here is used when it has none.
 */
const CATALOG: Record<
  ManthanErrorCode,
  { title: string; action: string }
> = {
  RUNTIME_OS_MISMATCH: {
    title: "This Mac needs a different Manthan runtime for its macOS version.",
    action:
      "Re-run ./manthan run so Manthan can install the matching runtime, or update macOS.",
  },
  RUNTIME_INSTALL_FAILED: {
    title: "Couldn't install Manthan runtime on this Mac.",
    action: "Check network access and try again.",
  },
  RUNTIME_START_FAILED: {
    title: "Couldn't start private inference on this Mac.",
    action:
      "Free memory, pick a smaller model (`./manthan models`), then try again. For support logs: ./manthan run --verbose",
  },
  RUNTIME_LIBRARY_MISSING: {
    title: "Manthan's runtime on this Mac is missing a system component.",
    action:
      "This is not a memory problem. Run ./manthan run again later to get the fixed runtime. For support logs: ./manthan run --verbose",
  },
  MEMORY_TOO_LOW: {
    title: "Not enough memory for this model on this Mac.",
    action:
      "Close other apps or choose a smaller model from `./manthan models`.",
  },
  MODEL_UNSUPPORTED: {
    title: "That model isn't available on this Mac.",
    action: "Run `./manthan models` and pick one listed for this machine.",
  },
  AUTH_FAILED: {
    title: "Sign-in or organization access failed.",
    action: "Run `./manthan configure` and paste a valid account API key.",
  },
  API_UNREACHABLE: {
    title: "Can't reach Manthan from this Mac.",
    action: "Check network / VPN, then confirm the API host in `./manthan configure`.",
  },
  CONFIG_MISSING: {
    title: "Manthan isn't configured on this Mac yet.",
    action: "Run `./manthan configure`, then `./manthan run`.",
  },
  DISK_LOW: {
    title: "Not enough free disk space for Manthan on this Mac.",
    action: "Free space under your home folder (models cache), then try again.",
  },
  CLI_UPDATE_FAILED: {
    title: "Couldn't update Manthan on this Mac.",
    action: "Check network access and try `manthan update` again.",
  },
  UNKNOWN: {
    title: "Something went wrong starting Manthan.",
    action: "Try again. For support: ./manthan doctor or ./manthan run --verbose",
  },
};

export function manthanError(
  code: ManthanErrorCode,
  opts?: { detail?: string; title?: string; action?: string },
): ManthanCliError {
  const base = CATALOG[code];
  const action = productText().errorActions[code] ?? base.action;
  return {
    code,
    title: opts?.title || base.title,
    action: opts?.action || action,
    ...(opts?.detail ? { detail: opts.detail } : {}),
  };
}

/**
 * Default action of CLI_UPDATE_FAILED. A public build points at the public releases page; a build
 * with an account service registers its own wording (`productText`).
 */
export function cliUpdateFailedAction(distribution: Distribution = distributionForBuild()): string {
  return productText(distribution).errorActions.CLI_UPDATE_FAILED ?? CATALOG.CLI_UPDATE_FAILED.action;
}

export function formatManthanError(
  err: ManthanCliError,
  verbose = false,
): string {
  const lines = [err.title, `What to do: ${err.action}`];
  if (verbose) {
    lines.push(`Code: ${err.code}`);
    if (err.detail) lines.push(`Detail: ${err.detail}`);
  }
  return lines.join("\n");
}

export class ManthanUserError extends Error {
  readonly manthan: ManthanCliError;

  constructor(err: ManthanCliError) {
    super(err.title);
    this.name = "ManthanUserError";
    this.manthan = err;
  }
}

/** Map noisy engine / network failures into user-facing errors. */
export function mapUnknownToManthanError(
  err: unknown,
  opts?: { verbose?: boolean },
): ManthanCliError {
  if (err instanceof ManthanUserError) return err.manthan;
  const msg = err instanceof Error ? err.message : String(err);
  const detail = opts?.verbose ? msg : undefined;

  if (
    /requires macOS|minos 26|newer than running OS|posix_spawn_file_actions_addchdir|RUNTIME_OS/i.test(
      msg,
    )
  ) {
    return manthanError("RUNTIME_OS_MISMATCH", { detail });
  }
  if (
    /brew install|No loadable|RUNTIME_INSTALL|curl failed.*runtime|runtime tarball/i.test(
      msg,
    )
  ) {
    return manthanError("RUNTIME_INSTALL_FAILED", { detail });
  }
  // Before RUNTIME_START: a missing library also exits 134, but memory advice is wrong for it.
  if (/RUNTIME_LIBRARY_MISSING|Library not loaded/i.test(msg)) {
    return manthanError("RUNTIME_LIBRARY_MISSING", { detail });
  }
  if (
    /exited early|Local full-node|SIGABRT|code 134|RUNTIME_START|failed to start/i.test(
      msg,
    )
  ) {
    return manthanError("RUNTIME_START_FAILED", { detail });
  }
  if (/memory|RAM|MEMORY_TOO_LOW|OOM/i.test(msg)) {
    return manthanError("MEMORY_TOO_LOW", { detail });
  }
  if (
    /G4\/NVIDIA|MODEL_UNSUPPORTED|not available on this Mac|Unknown model/i.test(
      msg,
    )
  ) {
    return manthanError("MODEL_UNSUPPORTED", { detail });
  }
  if (
    /unauthorized|invalid.*api.?key|AUTH_FAILED|member API key|401|403/i.test(
      msg,
    )
  ) {
    return manthanError("AUTH_FAILED", { detail });
  }
  if (
    /ECONNREFUSED|ENOTFOUND|API_UNREACHABLE|fetch failed|network/i.test(msg)
  ) {
    return manthanError("API_UNREACHABLE", { detail });
  }
  if (/No config|CONFIG_MISSING|configure/i.test(msg)) {
    return manthanError("CONFIG_MISSING", { detail });
  }
  if (/disk|ENOSPC|DISK_LOW|No space/i.test(msg)) {
    return manthanError("DISK_LOW", { detail });
  }
  if (/CLI_UPDATE|self-update|checksum/i.test(msg)) {
    return manthanError("CLI_UPDATE_FAILED", { detail });
  }
  return manthanError("UNKNOWN", { detail });
}
