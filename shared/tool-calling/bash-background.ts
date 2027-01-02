/**
 * Claude Code Bash already has `run_in_background`. Keep that contract short
 * and in front of the tool text the model actually reads.
 *
 * Finite work stays in the foreground. A command that stays alive is its own
 * call with run_in_background=true. A chain of both is refused so setup can
 * finish before the long-running process starts.
 */
import { parseJsonExact } from "../exact-json-numbers";

export const BASH_BACKGROUND_CONTRACT =
  "Bash runs on the user's machine. A localhost service started here is on that machine. A background job stays alive across later turns.\n" +
  "Commands that should exit (install, build, test, typecheck, migrations) run in the foreground. Do not set run_in_background for those.\n" +
  "Commands that stay running (dev servers, watchers, local services, tail/follow) are their own Bash call with run_in_background=true. Do not wait for them to exit. Do not append shell & when this parameter exists. Do not chain a finite command and a stay-running command with &&. Run the finite command in the foreground, then start the stay-running command with run_in_background=true.\n" +
  "After a background start, read the task output before saying it is running. A launch is not success: confirm the process is still alive and act on any startup error.";

export const BASH_RUN_IN_BACKGROUND_FIELD =
  "true only for a command that stays running (dev server, watcher, local service, tail/follow). " +
  "Leave unset for install, build, test, typecheck, and migrations. " +
  "Do not use shell & instead. After it returns, read the output and confirm the process is alive before saying it is running.";

const STAY_ALIVE = new Set(["dev", "serve", "server", "start", "watch"]);

export type BashSegmentKind = "cwd" | "persistent" | "finite";
export type BashRunPlan = "finite" | "persistent" | "mixed";

export function bashCommandSegments(command: string): string[] {
  return command
    .split(/\s*(?:&&|\|\||;|\n)\s*/g)
    .map((s) => s.trim())
    .filter(Boolean);
}

function stripTrailingAmp(segment: string): string {
  return segment.replace(/\s*&\s*$/, "").trim();
}

function positionals(segment: string): string[] {
  const tokens = stripTrailingAmp(segment).match(/"[^"]*"|'[^']*'|\S+/g) || [];
  return tokens
    .map((t) => t.replace(/^['"]|['"]$/g, ""))
    .filter((t) => t && !t.startsWith("-"));
}

export function bashSegmentKind(segment: string): BashSegmentKind {
  const body = stripTrailingAmp(segment);
  if (/^cd(\s|$)/.test(body)) return "cwd";
  if (/\btail\b/.test(body) && /(?:^|\s)(?:-f|-F|--follow)\b/.test(body)) {
    return "persistent";
  }
  if (/\bless\b/.test(body) && /(?:^|\s)\+F\b/.test(body)) return "persistent";
  if (/(?:^|\s)--watch(?:\s|=|$)/.test(body)) return "persistent";
  const pos = positionals(body);
  if (pos[0] === "watch") return "persistent";
  const last = pos[pos.length - 1] || "";
  if (STAY_ALIVE.has(last) || /server$/i.test(last)) return "persistent";
  return "finite";
}

/** cwd-only prefixes may sit in front of a stay-running command. Other finite work may not. */
export function bashRunPlan(command: string): BashRunPlan {
  const kinds = bashCommandSegments(command).map(bashSegmentKind);
  const persistent = kinds.some((k) => k === "persistent");
  const finite = kinds.some((k) => k === "finite");
  if (persistent && finite) return "mixed";
  if (persistent) return "persistent";
  return "finite";
}

export function adjustBashBackgroundArgs(argsRaw: string): {
  argsRaw: string;
  blockReason: "foreground_persistent_chain" | null;
} {
  let obj: Record<string, unknown>;
  try {
    const parsed = parseJsonExact(argsRaw || "{}");
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { argsRaw, blockReason: null };
    }
    obj = parsed as Record<string, unknown>;
  } catch {
    return { argsRaw, blockReason: null };
  }
  if (typeof obj.command !== "string" || !obj.command.trim()) {
    return { argsRaw, blockReason: null };
  }
  const plan = bashRunPlan(obj.command);
  if (plan === "mixed") {
    return { argsRaw, blockReason: "foreground_persistent_chain" };
  }
  let command = obj.command;
  let changed = false;
  if (plan === "persistent") {
    const stripped = stripTrailingAmp(command);
    if (stripped !== command) {
      command = stripped;
      changed = true;
    }
    if (obj.run_in_background !== true) {
      obj.run_in_background = true;
      changed = true;
    }
  } else if (/\s*&\s*$/.test(command)) {
    command = stripTrailingAmp(command);
    changed = true;
    if (obj.run_in_background === true) delete obj.run_in_background;
  }
  if (!changed) return { argsRaw, blockReason: null };
  obj.command = command;
  return { argsRaw: JSON.stringify(obj), blockReason: null };
}
