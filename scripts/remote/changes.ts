/**
 * Read-only change summaries for Manthan Remote (overnight M2 item): which files a session changed and their diff.
 *
 * Two sources, merged:
 * - the agent's own tool calls (a write or edit tool's path argument), recorded by the bridge as events arrive;
 * - `git status` and `git diff` of the session's project, run by the bridge itself with a FIXED argv.
 *
 * Never a shell. The client never sends a path: it gets a numbered list and asks for an entry by number. Git runs
 * with every repository-controlled hook or helper that could execute code switched off (fsmonitor, hooks, external
 * diff, textconv, pager), no system or global config, no prompts, a 10 s timeout and an output cap.
 */

import { spawn } from "node:child_process";
import { existsSync, realpathSync } from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import type { ChangedFile } from "../../shared/remote-protocol";

export const DIFF_MAX_BYTES = 256 * 1024;
const MAX_FILES = 500;

/** Path argument names agents use for file-writing tools (Claude Code Write/Edit, OpenCode write/edit/patch). */
const PATH_KEYS = ["file_path", "filePath", "path", "notebook_path"];
const WRITE_TOOL = /^(write|edit|multiedit|multi_edit|patch|apply_patch|notebookedit|str_replace|create)$/i;

/** `p` with symlinks resolved in its longest existing prefix (/var -> /private/var on macOS; the file may not exist yet). */
function realish(p: string): string {
  let head = p;
  const tail: string[] = [];
  while (!existsSync(head) && dirname(head) !== head) {
    tail.unshift(basename(head));
    head = dirname(head);
  }
  try {
    return join(realpathSync(head), ...tail);
  } catch {
    return p;
  }
}

/** The project-relative path a tool call writes, or null (not a write tool, no path, or outside the project). */
export function toolWritePath(toolName: string | undefined, input: unknown, projectRoot: string | null): string | null {
  if (!toolName || !WRITE_TOOL.test(toolName.replace(/^mcp__\w+__/, "")) || !input || typeof input !== "object") return null;
  const rec = input as Record<string, unknown>;
  for (const k of PATH_KEYS) {
    const v = rec[k];
    if (typeof v !== "string" || !v) continue;
    if (!projectRoot) return v.length > 300 ? null : v;
    const abs = realish(isAbsolute(v) ? resolve(v) : resolve(projectRoot, v));
    const rel = relative(projectRoot, abs);
    if (!rel || rel.startsWith("..") || isAbsolute(rel)) return null;
    return rel.split(sep).join("/");
  }
  return null;
}

/** Paths an approval request names (OpenCode lists `files[].file` and `resources`; others a path argument). */
export function requestWritePaths(input: unknown, projectRoot: string | null): string[] {
  if (!input || typeof input !== "object") return [];
  const rec = input as Record<string, unknown>;
  const raw: string[] = [];
  for (const k of PATH_KEYS) if (typeof rec[k] === "string") raw.push(rec[k] as string);
  for (const k of ["files", "resources"]) {
    const v = rec[k];
    if (!Array.isArray(v)) continue;
    for (const x of v) {
      if (typeof x === "string") raw.push(x);
      else if (x && typeof x === "object" && typeof (x as Record<string, unknown>).file === "string") raw.push((x as Record<string, unknown>).file as string);
    }
  }
  const out = new Set<string>();
  for (const p of raw) {
    const rel = toolWritePath("write", { path: p }, projectRoot);
    if (rel) out.add(rel);
  }
  return [...out];
}

/** The fixed git argv. Repository config cannot make it run a program. */
export function gitArgv(project: string, args: string[]): string[] {
  return [
    "git",
    "-C",
    project,
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    "-c", "diff.external=",
    "-c", "core.pager=cat",
    "-c", "core.untrackedCache=false",
    "-c", "protocol.allow=never",
    "--no-pager",
    ...args,
  ];
}

const GIT_ENV: Record<string, string> = {
  GIT_CONFIG_NOSYSTEM: "1",
  GIT_CONFIG_GLOBAL: "/dev/null",
  GIT_TERMINAL_PROMPT: "0",
  GIT_OPTIONAL_LOCKS: "0",
  GIT_PAGER: "cat",
  LC_ALL: "C",
};

export function runGit(project: string, args: string[], maxBytes = DIFF_MAX_BYTES, timeoutMs = 10_000): Promise<{ ok: boolean; out: string; truncated: boolean }> {
  return new Promise((done) => {
    const argv = gitArgv(project, args);
    const child = spawn(argv[0]!, argv.slice(1), { env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: "/nonexistent", ...GIT_ENV }, stdio: ["ignore", "pipe", "ignore"] });
    const chunks: Buffer[] = [];
    let size = 0;
    let truncated = false;
    const timer = setTimeout(() => child.kill("SIGKILL"), timeoutMs);
    child.stdout.on("data", (b: Buffer) => {
      if (truncated) return;
      if (size + b.length > maxBytes) {
        chunks.push(b.subarray(0, maxBytes - size));
        size = maxBytes;
        truncated = true;
        child.kill("SIGKILL");
        return;
      }
      chunks.push(b);
      size += b.length;
    });
    child.on("error", () => {
      clearTimeout(timer);
      done({ ok: false, out: "", truncated: false });
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      done({ ok: code === 0 || truncated, out: Buffer.concat(chunks).toString("utf8"), truncated });
    });
  });
}

type GitFile = { path: string; status: string };

/** `git status --porcelain=v1 -z`: changed and untracked files (renames as the new path). */
export function parsePorcelainZ(out: string): GitFile[] {
  const parts = out.split("\0");
  const files: GitFile[] = [];
  for (let i = 0; i < parts.length; i++) {
    const rec = parts[i]!;
    if (rec.length < 4) continue;
    const xy = rec.slice(0, 2);
    const path = rec.slice(3);
    if (xy[0] === "R" || xy[0] === "C") i++; // the next field is the old path
    const status = xy === "??" ? "added" : xy.includes("D") ? "deleted" : xy.includes("A") ? "added" : xy[0] === "R" ? "renamed" : "modified";
    files.push({ path, status });
  }
  return files;
}

/** `git diff --numstat -z HEAD` (or against the empty tree): added and removed line counts per path. */
export function parseNumstatZ(out: string): Map<string, { added?: number; removed?: number }> {
  const m = new Map<string, { added?: number; removed?: number }>();
  for (const rec of out.split("\0")) {
    const t = rec.split("\t");
    if (t.length < 3) continue;
    const added = t[0] === "-" ? undefined : Number(t[0]);
    const removed = t[1] === "-" ? undefined : Number(t[1]);
    m.set(t.slice(2).join("\t").trim(), { added, removed });
  }
  return m;
}

async function hasHead(project: string): Promise<boolean> {
  return (await runGit(project, ["rev-parse", "--verify", "--quiet", "HEAD"], 4096)).ok;
}

const EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904";

/** Files changed in the project (git) merged with the files the agent's tools wrote. */
export async function collectChanges(project: string | null, agentPaths: string[]): Promise<{ git: boolean; files: ChangedFile[]; truncated: boolean }> {
  const byPath = new Map<string, Omit<ChangedFile, "entry">>();
  for (const p of agentPaths) byPath.set(p, { path: p, source: "agent", status: "written" });
  let git = false;
  if (project) {
    const st = await runGit(project, ["status", "--porcelain=v1", "-z", "--untracked-files=all"], 512 * 1024);
    if (st.ok) {
      git = true;
      const base = (await hasHead(project)) ? "HEAD" : EMPTY_TREE;
      const counts = parseNumstatZ((await runGit(project, ["diff", "--no-color", "--no-ext-diff", "--no-textconv", "--numstat", "-z", base], 512 * 1024)).out);
      for (const f of parsePorcelainZ(st.out)) {
        const prior = byPath.get(f.path);
        byPath.set(f.path, { path: f.path, source: prior ? "both" : "git", status: f.status, ...(counts.get(f.path) ?? {}) });
      }
    }
  }
  const all = [...byPath.values()].sort((a, b) => a.path.localeCompare(b.path));
  return { git, files: all.slice(0, MAX_FILES).map((f, i) => ({ entry: i, ...f })), truncated: all.length > MAX_FILES };
}

/** Diff of the whole project, or of one listed file (an untracked file shows as all-new). Bounded. */
export async function projectDiff(project: string, file: ChangedFile | null): Promise<{ diff: string; truncated: boolean }> {
  const base = (await hasHead(project)) ? "HEAD" : EMPTY_TREE;
  const common = ["diff", "--no-color", "--no-ext-diff", "--no-textconv", "--find-renames", base];
  if (!file) {
    const r = await runGit(project, common);
    return { diff: r.out, truncated: r.truncated };
  }
  // A literal pathspec: no glob or magic from a file name.
  const spec = `:(literal)${file.path}`;
  if (file.status === "added" && file.source !== "agent") {
    const tracked = await runGit(project, [...common, "--", spec]);
    if (tracked.out) return { diff: tracked.out, truncated: tracked.truncated };
    const r = await runGit(project, ["diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-index", "--", "/dev/null", file.path]);
    return { diff: r.out, truncated: r.truncated };
  }
  const r = await runGit(project, [...common, "--", spec]);
  return { diff: r.out, truncated: r.truncated };
}
