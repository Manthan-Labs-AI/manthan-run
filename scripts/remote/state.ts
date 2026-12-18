/**
 * Manthan Remote files in the Manthan data folder (`<data>/remote/`, 0700). Every file is 0600:
 *   bridge-token          the page's bearer token (random per start, deleted on stop)
 *   bridge.json           pid, port, url of the running bridge (no secret)
 *   opencode-server.json  url and password of the bridge's OpenCode server, read by `manthan launch opencode --remote`
 *   projects.json         the owner's project allowlist (`manthan remote projects add <path>`)
 *   trusted-projects.json folders whose own agent settings the owner trusted, with their content hash
 *   run/                  per-session MCP configs of the Claude Code driver (deleted when the session closes)
 */

import { createHash, createHmac } from "node:crypto";
import { chmodSync, existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, readlinkSync, realpathSync, rmSync, statSync, writeFileSync, type Stats } from "node:fs";
import { basename, dirname, join } from "node:path";
import { obj, str } from "./types";

export type RemotePaths = { dir: string; token: string; bridge: string; opencodeServer: string; projects: string; trusted: string; runDir: string; log: string };

export function remotePaths(stateDir: string): RemotePaths {
  const dir = join(stateDir, "remote");
  return {
    dir,
    token: join(dir, "bridge-token"),
    bridge: join(dir, "bridge.json"),
    opencodeServer: join(dir, "opencode-server.json"),
    projects: join(dir, "projects.json"),
    trusted: join(dir, "trusted-projects.json"),
    runDir: join(dir, "run"),
    log: join(dir, "bridge.log"),
  };
}

export function ensurePrivateDir(dir: string): void {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  chmodSync(dir, 0o700);
}

/** Writes a file readable by this user only (0600), also when it already existed with other bits. */
export function writePrivateFile(path: string, data: string): void {
  writeFileSync(path, data, { mode: 0o600 });
  chmodSync(path, 0o600);
}

export function readPrivateJson(path: string): Record<string, unknown> | null {
  try {
    const st = statSync(path);
    if ((st.mode & 0o077) !== 0) return null; // refuse a file others can read or write
    return obj(JSON.parse(readFileSync(path, "utf8")));
  } catch {
    return null;
  }
}

export function readPrivateText(path: string): string | null {
  try {
    const st = statSync(path);
    if ((st.mode & 0o077) !== 0) return null;
    return readFileSync(path, "utf8").trim() || null;
  } catch {
    return null;
  }
}

export function removeFiles(...paths: string[]): void {
  for (const p of paths) rmSync(p, { force: true });
}

/**
 * The token a remote-enabled Claude Code launch puts on its hooks: an HMAC of the bridge token, bound to
 * one launch tag. The launcher derives it from the 0600 token file; the bridge recomputes it. The bridge
 * token itself never leaves the bridge and the owner's files.
 */
export function hookToken(bridgeToken: string, tag: string): string {
  return createHmac("sha256", bridgeToken).update(`manthan-remote-claude-hook:${tag}`).digest("base64url");
}

// ------------------------------------------------------------------------------------------------
// Projects: the only folders a remote client may start a session in (picked by id, never by path).
// ------------------------------------------------------------------------------------------------

export type RemoteProject = { id: string; label: string; path: string };

export function projectId(realPath: string): string {
  return "p" + createHash("sha256").update(realPath).digest("hex").slice(0, 10);
}

export function projectFor(path: string): RemoteProject {
  const real = realpathSync(path);
  if (!statSync(real).isDirectory()) throw new Error(`${path} is not a folder`);
  return { id: projectId(real), label: basename(real) || real, path: real };
}

/**
 * Agent configuration a project folder carries for itself (security acceptance 15 Dec 2026, hostile repository;
 * decision 16 Dec 2026: refuse unless trusted). OpenCode and Claude Code honour a repository's
 * own settings: OpenCode's opencode.json(c) and .opencode/ (agents, commands, plugins: code that runs when OpenCode
 * starts; OpenCode also reads them from the folders above, up to the git root), Claude Code's .claude/settings*.json
 * (allow rules, hooks), .claude/hooks, .claude/agents and .claude/commands (tool grants), plugins (.claude/plugins,
 * .claude-plugin) and .mcp.json (MCP servers it starts). The bridge's own "edits and commands ask" rules do not
 * override a plugin, a hook or a per-agent rule, so a remote session never starts in a folder that has any of these
 * until the owner trusts it on the Mac (`manthan remote projects trust <folder>`). Trust records a hash of the
 * files' content: a changed file needs trust again. The phone can neither trust a folder nor name a path.
 */
export const REPO_AGENT_CONFIG_FILES = [
  "opencode.json",
  "opencode.jsonc",
  ".opencode",
  ".claude/settings.json",
  ".claude/settings.local.json",
  ".claude/hooks",
  ".claude/agents",
  ".claude/commands",
  ".claude/plugins",
  ".claude-plugin",
  ".mcp.json",
] as const;
/** The subset OpenCode also reads from the folders above the project (up to the git root). */
const ANCESTOR_CONFIG_FILES = ["opencode.json", "opencode.jsonc", ".opencode"] as const;

const SCAN_MAX_ENTRIES = 2000;
const SCAN_MAX_DEPTH = 8;
const SCAN_MAX_FILE_BYTES = 1024 * 1024;
const SCAN_MAX_TOTAL_BYTES = 16 * 1024 * 1024;
const SCAN_MAX_ANCESTORS = 12;

export type RepoAgentConfigScan = {
  /** Paths relative to the project (`../opencode.json` for a folder above), sorted; printable (control characters escaped). */
  files: string[];
  /** sha256 over every entry's kind, path and content (links: their target and the content they lead to). */
  hash: string;
  /** Why the folder cannot be trusted at all (too many or too large files, a linked folder, a special file). */
  unverifiable: string | null;
};

/** A path safe to print on a terminal or a phone: control characters shown as \xNN. */
export function printablePath(p: string): string {
  // eslint-disable-next-line no-control-regex
  return p.replace(/[\u0000-\u001f\u007f-\u009f]/g, (c) => `\\x${c.charCodeAt(0).toString(16).padStart(2, "0")}`);
}

/** The folders OpenCode walks: the project and its parents up to the git root (or none when not in a repo). */
function ancestorsToGitRoot(projectPath: string): string[] {
  const out: string[] = [];
  let dir = projectPath;
  if (existsSync(join(dir, ".git"))) return out;
  for (let i = 0; i < SCAN_MAX_ANCESTORS; i++) {
    const up = dirname(dir);
    if (up === dir) return [];
    dir = up;
    out.push(dir);
    if (existsSync(join(dir, ".git"))) return out;
  }
  return [];
}

/**
 * Every agent configuration file the folder (and, for OpenCode, its parents up to the git root) carries, with a
 * content hash. Never follows a linked folder, never reads a special file (a FIFO would block), and stops at fixed
 * limits; anything it cannot read completely makes the folder unverifiable (it cannot be trusted).
 */
export function scanRepoAgentConfig(projectPath: string): RepoAgentConfigScan {
  const h = createHash("sha256");
  const files: string[] = [];
  let entries = 0;
  let total = 0;
  let unverifiable: string | null = null;
  const fail = (why: string) => {
    unverifiable ??= why;
  };

  const record = (label: string, kind: string, content: Buffer | string) => {
    files.push(printablePath(label));
    h.update(`${kind}\0${label}\0`);
    h.update(content);
    h.update("\0");
  };

  const visit = (abs: string, label: string, depth: number) => {
    if (unverifiable) return;
    if (++entries > SCAN_MAX_ENTRIES) return fail(`more than ${SCAN_MAX_ENTRIES} files`);
    let st: Stats;
    try {
      st = lstatSync(abs);
    } catch {
      return;
    }
    if (st.isSymbolicLink()) {
      let target = "";
      try {
        target = readlinkSync(abs);
      } catch {
        return fail(`${printablePath(label)} cannot be read`);
      }
      let to: Stats;
      try {
        to = statSync(abs);
      } catch {
        return record(label, "dangling-link", target);
      }
      if (to.isDirectory()) return fail(`${printablePath(label)} is a link to a folder`);
      if (!to.isFile()) return fail(`${printablePath(label)} is a link to a special file`);
      if (to.size > SCAN_MAX_FILE_BYTES) return fail(`${printablePath(label)} is larger than 1 MB`);
      total += to.size;
      if (total > SCAN_MAX_TOTAL_BYTES) return fail("more than 16 MB of agent settings");
      return record(label, `link:${target}`, readFileSync(abs));
    }
    if (st.isDirectory()) {
      if (depth >= SCAN_MAX_DEPTH) return fail(`${printablePath(label)} is nested too deep`);
      let names: string[];
      try {
        names = readdirSync(abs).sort();
      } catch {
        return fail(`${printablePath(label)} cannot be read`);
      }
      h.update(`dir\0${label}\0`);
      for (const n of names) visit(join(abs, n), `${label}/${n}`, depth + 1);
      return;
    }
    if (!st.isFile()) return fail(`${printablePath(label)} is a special file`);
    if (st.size > SCAN_MAX_FILE_BYTES) return fail(`${printablePath(label)} is larger than 1 MB`);
    total += st.size;
    if (total > SCAN_MAX_TOTAL_BYTES) return fail("more than 16 MB of agent settings");
    let body: Buffer;
    try {
      body = readFileSync(abs);
    } catch {
      return fail(`${printablePath(label)} cannot be read`);
    }
    record(label, "file", body);
  };

  for (const f of REPO_AGENT_CONFIG_FILES) visit(join(projectPath, f), f, 0);
  let up = "";
  for (const dir of ancestorsToGitRoot(projectPath)) {
    up += "../";
    for (const f of ANCESTOR_CONFIG_FILES) visit(join(dir, f), `${up}${f}`, 0);
  }
  return { files, hash: h.digest("hex"), unverifiable };
}

/** Names of the top-level agent configuration entries a folder has (used by the notice). */
export function repoAgentConfig(projectPath: string): string[] {
  return REPO_AGENT_CONFIG_FILES.filter((f) => {
    try {
      lstatSync(join(projectPath, f));
      return true;
    } catch {
      return false;
    }
  });
}

export type ProjectTrust =
  | { state: "clean" }
  | { state: "trusted"; files: string[] }
  | { state: "untrusted"; files: string[]; reason: "not_trusted" | "changed" | "unverifiable"; detail?: string };

type TrustRecord = { hash: string; files: string[]; trustedAt: number };

function readTrust(paths: RemotePaths): Record<string, TrustRecord> {
  const j = readPrivateJson(paths.trusted);
  const out: Record<string, TrustRecord> = {};
  const raw = obj(j?.folders);
  for (const [k, v] of Object.entries(raw)) {
    const r = obj(v);
    if (typeof r.hash === "string" && /^[0-9a-f]{64}$/.test(r.hash)) out[k] = { hash: r.hash, files: Array.isArray(r.files) ? r.files.map(String) : [], trustedAt: Number(r.trustedAt) || 0 };
  }
  return out;
}

function writeTrust(paths: RemotePaths, all: Record<string, TrustRecord>): void {
  ensurePrivateDir(paths.dir);
  writePrivateFile(paths.trusted, JSON.stringify({ folders: all }, null, 2) + "\n");
}

/** Whether a remote session may start in `p` now (recomputed on every start: a changed file needs trust again). */
export function projectTrust(paths: RemotePaths, p: RemoteProject): ProjectTrust {
  const scan = scanRepoAgentConfig(p.path);
  if (scan.unverifiable) return { state: "untrusted", files: scan.files, reason: "unverifiable", detail: scan.unverifiable };
  if (!scan.files.length) return { state: "clean" };
  const rec = readTrust(paths)[p.path];
  if (!rec) return { state: "untrusted", files: scan.files, reason: "not_trusted" };
  if (rec.hash !== scan.hash) return { state: "untrusted", files: scan.files, reason: "changed" };
  return { state: "trusted", files: scan.files };
}

/** `manthan remote projects trust <folder>`: records the current content hash. Refuses an unverifiable folder. */
export function trustProject(paths: RemotePaths, p: RemoteProject, now = Date.now()): { ok: true; files: string[] } | { ok: false; error: string } {
  const scan = scanRepoAgentConfig(p.path);
  if (scan.unverifiable) return { ok: false, error: `cannot be trusted: ${scan.unverifiable}` };
  const all = readTrust(paths);
  all[p.path] = { hash: scan.hash, files: scan.files, trustedAt: now };
  writeTrust(paths, all);
  return { ok: true, files: scan.files };
}

/** Drops the trust record of a folder (`projects remove`). */
export function untrustProject(paths: RemotePaths, realPath: string): void {
  const all = readTrust(paths);
  if (!(realPath in all)) return;
  delete all[realPath];
  writeTrust(paths, all);
}

export function repoAgentConfigNotice(p: RemoteProject, trust: ProjectTrust): string | null {
  if (trust.state === "clean") return null;
  const files = trust.files;
  const list = files.slice(0, 12).join(", ") + (files.length > 12 ? `, and ${files.length - 12} more` : "");
  if (trust.state === "trusted") return `[manthan] ${p.label} has its own agent settings (${list}); you trusted them. Remote sessions there follow them.`;
  if (trust.reason === "unverifiable") return `[manthan] ${p.label} has agent settings Manthan cannot check (${trust.detail}). Remote sessions there are refused.`;
  const changed = trust.reason === "changed" ? " They changed since you trusted them." : "";
  return `[manthan] ${p.label} has its own agent settings (${list}). They can pre-approve tools or run code, so remote sessions there are refused.${changed} If you trust this folder, run: manthan remote projects trust ${JSON.stringify(p.path)}`;
}

export function readProjects(paths: RemotePaths): RemoteProject[] {
  const j = readPrivateJson(paths.projects);
  const list = Array.isArray(j?.projects) ? j.projects : [];
  const out: RemoteProject[] = [];
  for (const raw of list) {
    const p = obj(raw);
    const path = str(p.path);
    if (!path || !existsSync(path)) continue;
    try {
      out.push(projectFor(path));
    } catch {
      /* gone or not a folder */
    }
  }
  return out;
}

export function writeProjects(paths: RemotePaths, projects: RemoteProject[]): void {
  ensurePrivateDir(paths.dir);
  writePrivateFile(paths.projects, JSON.stringify({ projects: projects.map((p) => ({ path: p.path })) }, null, 2) + "\n");
}

/** Saved projects plus extra ones (for example the folder `manthan remote` runs in), without duplicates. */
export function mergeProjects(...lists: RemoteProject[][]): RemoteProject[] {
  const seen = new Set<string>();
  const out: RemoteProject[] = [];
  for (const l of lists) for (const p of l) if (!seen.has(p.id)) (seen.add(p.id), out.push(p));
  return out;
}

/** True when `path` is one of the projects or inside one. */
export function insideProjects(projects: RemoteProject[], path: string): RemoteProject | null {
  let real: string;
  try {
    real = realpathSync(path);
  } catch {
    return null;
  }
  return projects.find((p) => real === p.path || real.startsWith(p.path.endsWith("/") ? p.path : p.path + "/")) ?? null;
}
