/**
 * macOS `purge` at agent start - drops reclaimable file cache so model load
 * has more headroom. Does not kill other apps.
 *
 * Asks for the sudo password once (`sudo -v`), then runs `sudo -n purge`.
 * Call this *before* the caffeinate re-exec so the child does not prompt again
 * (set INFER_POOL_PURGED=1 in the caffeinated env).
 *
 * Opt out: NO_PURGE=1
 * Passwordless across restarts (optional, once): NOPASSWD for /usr/sbin/purge
 * in sudoers - see docs note in .env.example.
 */
/**
 * Absolute paths only (security audit S-11). Resolving `purge` or `sudo` through PATH let any
 * earlier PATH entry (a repo `bin/`, a user-writable dir) run as root with the cached sudo ticket.
 */
import { isLocalMode } from "./run-mode";

export const PURGE_BIN = "/usr/sbin/purge";
export const SUDO_BIN = "/usr/bin/sudo";

/** The two commands purgeMacMemory runs, in order. */
export function purgeMacCommands(): { auth: string[]; purge: string[] } {
  return { auth: [SUDO_BIN, "-v"], purge: [SUDO_BIN, "-n", PURGE_BIN] };
}

/**
 * Local mode (`manthan serve`, `manthan run` without an account) never runs sudo: a user runtime
 * asks for no password and takes no privilege (verbose release-candidate runs logged the purge attempt
 * and its "a password is required" errors). Only a connected Mac agent may purge, as before.
 */
export function purgeAllowed(env: NodeJS.ProcessEnv = process.env): boolean {
  return !isLocalMode(env);
}

export async function purgeMacMemory(): Promise<void> {
  if (process.platform !== "darwin") return;
  if (!purgeAllowed()) return;
  if (/^(1|true|on|yes)$/i.test((process.env.NO_PURGE || "").trim())) {
    return;
  }
  // Caffeinated child: outer process already purged (or prompted).
  if (/^(1|true|on|yes)$/i.test((process.env.INFER_POOL_PURGED || "").trim())) {
    return;
  }

  const cmds = purgeMacCommands();
  console.log(
    "[agent] reclaiming purgeable RAM (sudo purge); NO_PURGE=1 to skip",
  );

  try {
    // Cache credentials once for this TTY (default ~5 minutes on macOS).
    const auth = Bun.spawn(cmds.auth, {
      stdout: "inherit",
      stderr: "inherit",
      stdin: "inherit",
    });
    const authCode = await auth.exited;
    if (authCode !== 0) {
      console.warn(
        `[agent] sudo auth exited ${authCode} - continuing without purge`,
      );
      return;
    }

    const child = Bun.spawn(cmds.purge, {
      stdout: "inherit",
      stderr: "inherit",
      stdin: "ignore",
    });
    const code = await child.exited;
    if (code === 0) {
      console.log("[agent] purge ok - inactive file cache reclaimed");
      process.env.INFER_POOL_PURGED = "1";
      return;
    }
    console.warn(`[agent] purge exited ${code} - continuing without it`);
  } catch (e) {
    console.warn(
      `[agent] purge failed: ${e instanceof Error ? e.message : e}`,
    );
  }
}
