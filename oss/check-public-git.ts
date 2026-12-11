#!/usr/bin/env bun
/**
 * Checks a local clone (or fresh `git init`) of the public repository before anything is pushed.
 *
 *   bun oss/check-public-git.ts <repo> [options]
 *
 *   --allow-identity "Name <email>"   an author/committer/sign-off identity that may appear (repeat).
 *                                     With at least one, every identity must be on the list.
 *   --allow-history                   accept more than one commit (later pushes; the first push is
 *                                     one commit)
 *   --manifest <file>                 the export manifest to compare with (default:
 *                                     <repo>/.github/EXPORT-MANIFEST.json as written by the export)
 *   --denylist <file>                 extra forbidden identities (default oss/denylist.private.json
 *                                     next to this file, when present: its `forbiddenIdentities`)
 *   --json                            print the findings as JSON
 *
 * Refuses (exit 1) when any of these fails:
 *   remotes      only https://github.com/Manthan-Labs-AI/manthan-run.git or
 *                git@github.com:Manthan-Labs-AI/manthan-run.git (none yet is fine)
 *   credentials  no user:token@ in any URL of .git/config, no token-shaped strings, no
 *                http.extraHeader, no credential helper other than the system keychains, no
 *                include/includeIf, no core.hooksPath, core.sshCommand or core.askPass override
 *   hooks        .git/hooks holds only *.sample files
 *   history      exactly one commit on every ref, reflog and stash together (unless
 *                --allow-history); no stash, no replace refs, no grafts, no shallow file, no
 *                alternates; every object in the repository is reachable from that history
 *   identities   author, committer and Signed-off-by of every commit: on the allowlist, or (with
 *                no allowlist) not a personal webmail address, not this machine's user name, not
 *                the global git identity, not on the denylist; no commit signature (it names a
 *                key); for the first push, author and committer dates in UTC
 *   tags         only v* tags
 *   tree         HEAD's tree is exactly the export: same paths, modes and sha256 as the export
 *                manifest, plus the manifest itself, nothing else (no .DS_Store); the tree hash
 *                recomputes to the manifest's treeSha256; no untracked files in the work tree
 *   objects      `git count-objects -v` reports no garbage
 *
 * Never changes the repository. Prints counts and file names, never the content of a config value.
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync, statSync } from "node:fs";
import { userInfo } from "node:os";
import { join, resolve } from "node:path";
import { isPersonalWebmail } from "./scan/identity";

export const ALLOWED_REMOTE_URLS = ["https://github.com/Manthan-Labs-AI/manthan-run.git", "git@github.com:Manthan-Labs-AI/manthan-run.git"] as const;
export const EXPORT_MANIFEST = ".github/EXPORT-MANIFEST.json";
const ALLOWED_CREDENTIAL_HELPERS = new Set(["osxkeychain", "manager", "manager-core", "wincred", "libsecret"]);
const TOKEN_RE = /\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_-]{20,}|xox[abpr]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})\b/;

export type Finding = { check: string; detail: string };
export type CheckOptions = {
  allowIdentities?: string[];
  allowHistory?: boolean;
  manifestPath?: string;
  denylistPath?: string | null;
  /** Identities of this machine that must never appear (default: OS user and global git identity). */
  localIdentities?: { names: string[]; emails: string[] };
};
export type CheckResult = { ok: boolean; findings: Finding[]; commits: number; objects: { reachable: number; stored: number }; files: number };

/**
 * The environment for a git child without what a git hook exports (GIT_DIR, GIT_INDEX_FILE, GIT_WORK_TREE,
 * GIT_AUTHOR_*, GIT_COMMITTER_*, ...). Run from a pre-commit hook, those would point the child at the
 * outer repository or give its commits the outer commit's identity and date.
 */
export function gitChildEnv(base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const out: NodeJS.ProcessEnv = {};
  for (const [k, v] of Object.entries(base)) {
    if (/^GIT_(AUTHOR_|COMMITTER_)/.test(k) || /^GIT_(DIR|INDEX_FILE|WORK_TREE|PREFIX|COMMON_DIR|OBJECT_DIRECTORY|ALTERNATE_OBJECT_DIRECTORIES|NAMESPACE|QUARANTINE_PATH)$/.test(k)) continue;
    out[k] = v;
  }
  return out;
}

function git(repo: string, args: string[], env?: Record<string, string>): { status: number; out: string; err: string } {
  const r = spawnSync("git", ["-C", repo, ...args], { encoding: "utf8", maxBuffer: 256 * 1024 * 1024, env: { ...gitChildEnv(), GIT_TERMINAL_PROMPT: "0", ...env } });
  return { status: r.status ?? 1, out: r.stdout ?? "", err: r.stderr ?? "" };
}

/** user.name / user.email of the global and system git config of this machine. */
export function machineIdentities(): { names: string[]; emails: string[] } {
  const names = new Set<string>();
  const emails = new Set<string>();
  for (const scope of ["--global", "--system"]) {
    const n = spawnSync("git", ["config", scope, "--get", "user.name"], { encoding: "utf8" });
    const e = spawnSync("git", ["config", scope, "--get", "user.email"], { encoding: "utf8" });
    if (n.status === 0 && n.stdout.trim()) names.add(n.stdout.trim());
    if (e.status === 0 && e.stdout.trim()) emails.add(e.stdout.trim().toLowerCase());
  }
  try {
    const u = userInfo().username.trim();
    if (u) names.add(u);
  } catch {
    // no user record: nothing to add
  }
  return { names: [...names], emails: [...emails] };
}

/** Parses `Name <email>`. */
export function parseIdentity(s: string): { name: string; email: string } | null {
  const m = /^\s*(.*?)\s*<([^<>\s]+)>\s*$/.exec(s);
  return m ? { name: m[1]!, email: m[2]!.toLowerCase() } : null;
}

/** Why an identity is refused, or null when it passes. */
export function identityProblem(id: { name: string; email: string }, opts: { allow: { name: string; email: string }[]; deny: string[]; local: { names: string[]; emails: string[] } }): string | null {
  const email = id.email.toLowerCase();
  for (const d of opts.deny) if (d && (email === d.toLowerCase() || id.name.toLowerCase() === d.toLowerCase())) return "is on the denylist";
  if (opts.allow.length) return opts.allow.some((a) => a.email === email && a.name === id.name) ? null : "is not on the --allow-identity list";
  if (isPersonalWebmail(email)) return `uses a personal webmail domain (${email.split("@")[1] ?? ""})`;
  if (opts.local.emails.includes(email)) return "is this machine's global git email";
  for (const n of opts.local.names) {
    const low = n.toLowerCase();
    if (!low) continue;
    if (id.name.toLowerCase() === low || id.name.toLowerCase().includes(low) && low.length >= 4) return "matches this machine's user or global git name";
    if (low.length >= 4 && email.split("@")[0]!.includes(low.replace(/\s+/g, ""))) return "contains this machine's user name";
  }
  return null;
}

function remoteProblems(cfg: { key: string; value: string }[]): Finding[] {
  const out: Finding[] = [];
  const allowed = new Set<string>(ALLOWED_REMOTE_URLS);
  const remotes = new Set(cfg.filter((c) => c.key.startsWith("remote.")).map((c) => c.key.split(".").slice(1, -1).join(".")));
  for (const r of remotes) {
    const urls = cfg.filter((c) => c.key === `remote.${r}.url` || c.key === `remote.${r}.pushurl`);
    if (!urls.length) out.push({ check: "remotes", detail: `remote "${r}" has no url` });
    for (const u of urls) if (!allowed.has(u.value)) out.push({ check: "remotes", detail: `remote "${r}" ${u.key.endsWith("pushurl") ? "pushurl" : "url"} is not ${ALLOWED_REMOTE_URLS.join(" or ")}` });
  }
  if (remotes.size > 1) out.push({ check: "remotes", detail: `${remotes.size} remotes configured; expected at most one` });
  for (const c of cfg) if (/^url\..*\.(insteadof|pushinsteadof)$/.test(c.key)) out.push({ check: "remotes", detail: `${c.key} rewrites remote URLs` });
  return out;
}

function credentialProblems(cfg: { key: string; value: string }[], raw: string): Finding[] {
  const out: Finding[] = [];
  if (/[a-z][a-z0-9+.-]*:\/\/[^/\s@]+@/i.test(raw)) out.push({ check: "credentials", detail: ".git/config contains a URL with user information (user:token@)" });
  if (TOKEN_RE.test(raw)) out.push({ check: "credentials", detail: ".git/config contains a token-shaped string" });
  for (const c of cfg) {
    if (/^http\..*extraheader$/.test(c.key)) out.push({ check: "credentials", detail: `${c.key} is set (an Authorization header in the config)` });
    if (c.key.startsWith("credential.")) {
      if (c.key.endsWith(".helper")) {
        const helper = c.value.trim();
        const base = helper.split(/\s+/)[0] ?? "";
        if (helper && !ALLOWED_CREDENTIAL_HELPERS.has(base) && !(base === "cache" && /^cache(\s+--timeout[= ]\d+)?$/.test(helper))) out.push({ check: "credentials", detail: `${c.key} is not a system keychain helper (inline or file-based secrets are refused)` });
      } else if (/\.(username|password|token)$/.test(c.key)) out.push({ check: "credentials", detail: `${c.key} is set in the repository config` });
    }
    if (c.key === "include.path" || c.key.startsWith("includeif.")) out.push({ check: "credentials", detail: `${c.key} pulls another config file into this repository` });
    if (c.key === "core.hookspath") out.push({ check: "hooks", detail: "core.hooksPath points hooks at another folder" });
    if (c.key === "core.sshcommand" || c.key === "core.askpass") out.push({ check: "credentials", detail: `${c.key} is overridden in the repository config` });
  }
  return out;
}

/** sha256 of every blob in HEAD, with its mode and path. */
function headTree(repo: string): { path: string; mode: string; sha256: string; type: string }[] {
  const ls = git(repo, ["ls-tree", "-r", "-z", "--full-tree", "HEAD"]);
  if (ls.status !== 0) return [];
  const entries = ls.out.split("\0").filter(Boolean).map((l) => {
    const [meta, path] = l.split("\t") as [string, string];
    const [mode, type, oid] = meta.split(" ") as [string, string, string];
    return { mode, type, oid, path };
  });
  const blobs = entries.filter((e) => e.type === "blob");
  const batch = spawnSync("git", ["-C", repo, "cat-file", "--batch"], { env: gitChildEnv(), input: blobs.map((b) => b.oid).join("\n") + "\n", maxBuffer: 1024 * 1024 * 1024 });
  const buf = batch.stdout as Buffer;
  const out: { path: string; mode: string; sha256: string; type: string }[] = entries.filter((e) => e.type !== "blob").map((e) => ({ path: e.path, mode: e.mode, sha256: "", type: e.type }));
  let off = 0;
  for (const b of blobs) {
    const nl = buf.indexOf(10, off);
    const header = buf.subarray(off, nl).toString("utf8").split(" ");
    const size = Number(header[2]);
    const body = buf.subarray(nl + 1, nl + 1 + size);
    off = nl + 1 + size + 1;
    out.push({ path: b.path, mode: b.mode, sha256: createHash("sha256").update(body).digest("hex"), type: "blob" });
  }
  return out;
}

type ExportManifest = { treeSha256: string; files: { path: string; mode: string; sha256: string }[] };

export function checkPublicGit(repoArg: string, opts: CheckOptions = {}): CheckResult {
  const findings: Finding[] = [];
  const repo = resolve(repoArg);
  const gitDir = join(repo, ".git");
  const result = (commits = 0, objects = { reachable: 0, stored: 0 }, files = 0): CheckResult => ({ ok: findings.length === 0, findings, commits, objects, files });
  if (!existsSync(gitDir) || !statSync(gitDir).isDirectory()) {
    findings.push({ check: "repository", detail: `${repo} has no .git directory (a .git file or a worktree link is refused)` });
    return result();
  }
  const top = git(repo, ["rev-parse", "--show-toplevel"]);
  if (top.status !== 0 || realpathSync(top.out.trim()) !== realpathSync(repo)) findings.push({ check: "repository", detail: "the folder is not the top of its own git repository" });

  // Config, remotes, credentials. Only the repository's own config file is read.
  const rawConfig = existsSync(join(gitDir, "config")) ? readFileSync(join(gitDir, "config"), "utf8") : "";
  const list = git(repo, ["config", "--file", join(gitDir, "config"), "--list", "-z"]);
  const cfg = list.out.split("\0").filter(Boolean).map((l) => {
    const i = l.indexOf("\n");
    return i < 0 ? { key: l.toLowerCase(), value: "" } : { key: l.slice(0, i).toLowerCase(), value: l.slice(i + 1) };
  });
  findings.push(...remoteProblems(cfg), ...credentialProblems(cfg, rawConfig));

  // Hooks.
  const hooksDir = join(gitDir, "hooks");
  if (existsSync(hooksDir)) for (const h of readdirSync(hooksDir).sort()) if (!h.endsWith(".sample")) findings.push({ check: "hooks", detail: `.git/hooks/${h} is not a sample hook` });

  // Objects from elsewhere.
  for (const [rel, what] of [["objects/info/alternates", "alternates (objects borrowed from another repository)"], ["info/grafts", "grafts"], ["shallow", "a shallow history"], ["objects/info/http-alternates", "http alternates"]] as const) {
    if (existsSync(join(gitDir, rel))) findings.push({ check: "history", detail: `.git/${rel} exists: ${what}` });
  }

  // Refs and history.
  const refs = git(repo, ["for-each-ref", "--format=%(refname)"]).out.split("\n").filter(Boolean);
  for (const r of refs) {
    if (r.startsWith("refs/tags/") && !/^refs\/tags\/v[^/]+$/.test(r)) findings.push({ check: "tags", detail: `tag ${r.slice("refs/tags/".length)} is not a v* tag` });
    if (r === "refs/stash") findings.push({ check: "history", detail: "a stash exists" });
    if (r.startsWith("refs/replace/")) findings.push({ check: "history", detail: `replace ref ${r}` });
    if (r.startsWith("refs/notes/")) findings.push({ check: "history", detail: `notes ref ${r}` });
    if (r.startsWith("refs/heads/") && r !== "refs/heads/main") findings.push({ check: "history", detail: `branch ${r.slice("refs/heads/".length)}: only main is pushed` });
  }
  const head = git(repo, ["rev-parse", "--verify", "-q", "HEAD^{commit}"]);
  if (head.status !== 0) {
    findings.push({ check: "history", detail: "HEAD has no commit yet" });
    return result();
  }
  const commitIds = new Set(git(repo, ["rev-list", "--all", "--reflog", "HEAD"]).out.split("\n").filter(Boolean));
  if (commitIds.size !== 1 && !opts.allowHistory) findings.push({ check: "history", detail: `${commitIds.size} commits across all refs, the reflog and the stash; the first push is exactly one commit (pass --allow-history for later pushes)` });
  const reachable = new Set(git(repo, ["rev-list", "--objects", "--all", "--reflog", "--indexed-objects", "HEAD"]).out.split("\n").filter(Boolean).map((l) => l.split(" ")[0]!));
  const stored = git(repo, ["cat-file", "--batch-all-objects", "--batch-check=%(objectname)"]).out.split("\n").filter(Boolean);
  const stray = stored.filter((o) => !reachable.has(o));
  if (stray.length) findings.push({ check: "history", detail: `${stray.length} object(s) in the repository are not reachable from the commit history (earlier adds or commits): re-create the repository` });

  // Identities, including Signed-off-by trailers.
  const allow = (opts.allowIdentities ?? []).map((a) => parseIdentity(a)).filter((a): a is { name: string; email: string } => !!a);
  if ((opts.allowIdentities ?? []).length !== allow.length) findings.push({ check: "identities", detail: "an --allow-identity value is not of the form \"Name <email>\"" });
  let deny: string[] = [];
  const denyPath = opts.denylistPath === undefined ? join(import.meta.dir, "denylist.private.json") : opts.denylistPath;
  if (denyPath && existsSync(denyPath)) {
    const d = JSON.parse(readFileSync(denyPath, "utf8")) as { forbiddenIdentities?: string[] };
    deny = (d.forbiddenIdentities ?? []).map((s) => s.trim()).filter(Boolean);
  }
  const local = opts.localIdentities ?? machineIdentities();
  const log = git(repo, ["log", "--all", "--reflog", "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%ai%x00%ci%x00%B%x01"]);
  let n = 0;
  for (const rec of log.out.split("\x01").map((r) => r.replace(/^\n/, "")).filter(Boolean)) {
    const [sha, an, ae, cn, ce, ad, cd, body] = rec.split("\0") as [string, string, string, string, string, string, string, string];
    n++;
    // A commit signature names the signing key (often a personal one). Releases are signed with minisign instead.
    const raw = git(repo, ["cat-file", "commit", sha]).out;
    const headerEnd = raw.indexOf("\n\n");
    if (/^gpgsig(-sha256)? /m.test(headerEnd >= 0 ? raw.slice(0, headerEnd) : raw)) findings.push({ check: "identities", detail: `commit ${sha.slice(0, 12)} carries a commit signature (it can name a personal key): commit with commit.gpgsign=false` });
    // The first push: a time-zone offset other than +0000 tells where the commit was made.
    if (!opts.allowHistory) for (const [role, date] of [["author", ad], ["committer", cd]] as const) if (!/ \+0000$/.test(date ?? "")) findings.push({ check: "identities", detail: `commit ${sha.slice(0, 12)}: the ${role} date is not in UTC (commit with TZ=UTC)` });
    const ids: [string, { name: string; email: string }][] = [["author", { name: an, email: ae }], ["committer", { name: cn, email: ce }]];
    for (const line of (body ?? "").split("\n")) {
      const m = /^Signed-off-by:\s*(.+)$/i.exec(line.trim());
      if (!m) continue;
      const id = parseIdentity(m[1]!);
      if (id) ids.push(["Signed-off-by", id]);
      else findings.push({ check: "identities", detail: `commit ${sha.slice(0, 12)}: a Signed-off-by line is not "Name <email>"` });
    }
    for (const [role, id] of ids) {
      const why = identityProblem(id, { allow, deny, local });
      if (why) findings.push({ check: "identities", detail: `commit ${sha.slice(0, 12)}: the ${role} identity ${why}` });
    }
  }
  if (!n) findings.push({ check: "identities", detail: "no commit could be read" });

  // Tree equals the export.
  const manifestPath = opts.manifestPath ?? join(repo, EXPORT_MANIFEST);
  let files = 0;
  if (!existsSync(manifestPath)) findings.push({ check: "tree", detail: `${EXPORT_MANIFEST} not found: the tree cannot be compared with the export` });
  else {
    const manifestText = readFileSync(manifestPath, "utf8");
    const manifest = JSON.parse(manifestText) as ExportManifest;
    const tree = headTree(repo);
    files = tree.length;
    const want = new Map(manifest.files.map((f) => [f.path, f]));
    const recomputed = createHash("sha256").update(manifest.files.map((f) => `${f.mode} ${f.sha256} ${f.path}\n`).join("")).digest("hex");
    if (recomputed !== manifest.treeSha256) findings.push({ check: "tree", detail: "the export manifest's treeSha256 does not match its own file list" });
    const gitMode = (m: string) => (m === "755" ? "100755" : m === "644" ? "100644" : m);
    for (const t of tree) {
      if (t.type !== "blob") {
        findings.push({ check: "tree", detail: `${t.path}: a ${t.type} entry (submodule or other) is not part of the export` });
        continue;
      }
      if (t.path === EXPORT_MANIFEST) {
        if (t.sha256 !== createHash("sha256").update(manifestText).digest("hex")) findings.push({ check: "tree", detail: `the committed ${EXPORT_MANIFEST} differs from the export's` });
        continue;
      }
      const w = want.get(t.path);
      if (!w) findings.push({ check: "tree", detail: `${t.path} is committed but not part of the export` });
      else {
        if (w.sha256 !== t.sha256) findings.push({ check: "tree", detail: `${t.path} differs from the export` });
        if (gitMode(w.mode) !== t.mode) findings.push({ check: "tree", detail: `${t.path} has mode ${t.mode}, the export says ${w.mode}` });
      }
    }
    const committed = new Set(tree.map((t) => t.path));
    for (const p of want.keys()) if (!committed.has(p)) findings.push({ check: "tree", detail: `${p} is in the export but not committed` });
    if (!committed.has(EXPORT_MANIFEST)) findings.push({ check: "tree", detail: `${EXPORT_MANIFEST} is not committed` });
  }
  const status = git(repo, ["status", "--porcelain", "-z", "--untracked-files=all"]);
  const dirty = status.out.split("\0").filter(Boolean);
  if (dirty.length) findings.push({ check: "tree", detail: `${dirty.length} uncommitted or untracked path(s) in the work tree (for example ${dirty[0]!.slice(3)})` });

  // Object store sanity.
  const co = git(repo, ["count-objects", "-v"]).out;
  const num = (k: string) => Number(new RegExp(`^${k}: (\\d+)`, "m").exec(co)?.[1] ?? "0");
  if (num("garbage") > 0 || num("size-garbage") > 0) findings.push({ check: "objects", detail: `git count-objects reports ${num("garbage")} garbage file(s)` });
  if (num("count") + num("in-pack") !== stored.length) findings.push({ check: "objects", detail: `git count-objects counts ${num("count") + num("in-pack")} object(s), the object store lists ${stored.length}` });

  return result(commitIds.size, { reachable: reachable.size, stored: stored.length }, files);
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  const allowIdentities: string[] = [];
  let manifestPath: string | undefined;
  let denylistPath: string | undefined;
  let repo: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--allow-identity") allowIdentities.push(argv[++i] ?? "");
    else if (a === "--manifest") manifestPath = argv[++i];
    else if (a === "--denylist") denylistPath = argv[++i];
    else if (a === "--allow-history" || a === "--json") continue;
    else if (a === "-h" || a === "--help") {
      console.log('usage: bun oss/check-public-git.ts <repo> [--allow-identity "Name <email>"]... [--allow-history] [--manifest <file>] [--denylist <file>] [--json]');
      process.exit(0);
    } else if (!repo) repo = a;
  }
  if (!repo) {
    console.error("check-public-git: name the repository folder");
    process.exit(2);
  }
  const res = checkPublicGit(repo, { allowIdentities, allowHistory: argv.includes("--allow-history"), manifestPath, denylistPath });
  if (argv.includes("--json")) console.log(JSON.stringify(res, null, 2));
  else {
    for (const f of res.findings) console.error(`check-public-git: ${f.check}: ${f.detail}`);
    console.log(`check-public-git: ${res.commits} commit(s), ${res.objects.stored} object(s) (${res.objects.reachable} reachable), ${res.files} file(s) in HEAD`);
    console.log(res.ok ? "check-public-git: ok, safe to push" : `check-public-git: REFUSED, ${res.findings.length} finding(s)`);
  }
  process.exit(res.ok ? 0 : 1);
}
