/**
 * oss/check-public-git.ts against throwaway fixture repositories in a temp folder, with neutral
 * identities and no global or system git config.
 */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, chmodSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { type CheckOptions, checkPublicGit, gitChildEnv, identityProblem } from "./check-public-git";

const work = mkdtempSync(join(realpathSync(tmpdir()), "oss-public-git-"));
const savedEnv: Record<string, string | undefined> = {};
const ISOLATED_ENV: Record<string, string> = {
  GIT_CONFIG_GLOBAL: join(work, "empty-global-gitconfig"),
  GIT_CONFIG_NOSYSTEM: "1",
  GIT_TERMINAL_PROMPT: "0",
};
beforeAll(() => {
  writeFileSync(ISOLATED_ENV.GIT_CONFIG_GLOBAL!, "");
  for (const [k, v] of Object.entries(ISOLATED_ENV)) {
    savedEnv[k] = process.env[k];
    process.env[k] = v;
  }
});
afterAll(() => {
  for (const [k, v] of Object.entries(savedEnv)) {
    if (v === undefined) delete process.env[k];
    else process.env[k] = v;
  }
  rmSync(work, { recursive: true, force: true });
});

const BOT = { name: "Release Bot", email: "release-bot@example.org" };
const BOT_ID = `${BOT.name} <${BOT.email}>`;
const LOCAL = { names: ["fixture-user"], emails: ["fixture-user@example.net"] };
const OPTS: CheckOptions = { allowIdentities: [BOT_ID], denylistPath: null, localIdentities: LOCAL };
const webmail = (local: string) => `${local}@${["gmail", "com"].join(".")}`;

function run(cwd: string, args: string[], env: Record<string, string> = {}): string {
  const r = spawnSync("git", args, { cwd, encoding: "utf8", env: { ...gitChildEnv(), ...ISOLATED_ENV, TZ: "UTC", ...env } });
  if (r.status !== 0) throw new Error(`git ${args.join(" ")} failed: ${r.stderr}`);
  return r.stdout;
}

function sha256(s: string | Buffer): string {
  return createHash("sha256").update(s).digest("hex");
}

/** An export-shaped folder: a few files and .github/EXPORT-MANIFEST.json written the way oss/export.ts writes it. */
function makeExport(name: string): string {
  const dir = join(work, name);
  const files: Record<string, { body: string; exec?: boolean }> = {
    "README.md": { body: "# fixture\n" },
    "LICENSE": { body: "Apache License\n" },
    "scripts/run.sh": { body: "#!/bin/sh\necho ok\n", exec: true },
    "shared/a.ts": { body: "export const a = 1;\n" },
  };
  for (const [p, f] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, p)), { recursive: true });
    writeFileSync(join(dir, p), f.body);
    chmodSync(join(dir, p), f.exec ? 0o755 : 0o644);
  }
  const list = Object.entries(files)
    .map(([path, f]) => ({ path, bytes: Buffer.byteLength(f.body), mode: f.exec ? "755" : "644", sha256: sha256(f.body) }))
    .sort((a, b) => (a.path < b.path ? -1 : 1));
  const treeSha256 = sha256(list.map((f) => `${f.mode} ${f.sha256} ${f.path}\n`).join(""));
  mkdirSync(join(dir, ".github"), { recursive: true });
  writeFileSync(join(dir, ".github/EXPORT-MANIFEST.json"), `${JSON.stringify({ schema: 1, fileCount: list.length, treeSha256, files: list }, null, 2)}\n`);
  return dir;
}

function initRepo(name: string, who = BOT, opts?: { signoff?: string }): string {
  const dir = makeExport(name);
  run(dir, ["init", "-q", "-b", "main"]);
  run(dir, ["config", "user.name", who.name]);
  run(dir, ["config", "user.email", who.email]);
  run(dir, ["add", "-A"]);
  const msg = `Initial public release\n\nSigned-off-by: ${opts?.signoff ?? `${who.name} <${who.email}>`}\n`;
  run(dir, ["commit", "-q", "-m", msg]);
  return dir;
}

const details = (dir: string, opts: CheckOptions = OPTS) => checkPublicGit(dir, opts).findings.map((f) => `${f.check}: ${f.detail}`);

describe("a clean single-commit repository", () => {
  test("passes with the bot on the allowlist, and with the default identity rules", () => {
    const dir = initRepo("clean");
    const res = checkPublicGit(dir, OPTS);
    expect(res.findings).toEqual([]);
    expect(res.ok).toBe(true);
    expect(res.commits).toBe(1);
    expect(res.objects.stored).toBe(res.objects.reachable);
    expect(details(dir, { denylistPath: null, localIdentities: LOCAL })).toEqual([]);
  });

  test("the allowed remote in either form passes", () => {
    const dir = initRepo("remote-ok");
    run(dir, ["remote", "add", "origin", "https://github.com/Manthan-Labs-AI/manthan-run.git"]);
    expect(details(dir)).toEqual([]);
    run(dir, ["remote", "set-url", "origin", "git@github.com:Manthan-Labs-AI/manthan-run.git"]);
    expect(details(dir)).toEqual([]);
  });

  test("a v* tag passes, any other tag is refused", () => {
    const dir = initRepo("tags");
    run(dir, ["tag", "v0.1.0"]);
    expect(details(dir)).toEqual([]);
    run(dir, ["tag", "release-1"]);
    expect(details(dir)).toEqual(["tags: tag release-1 is not a v* tag"]);
  });
});

describe("remotes and credentials", () => {
  test("another remote, a second remote and a URL rewrite are refused", () => {
    const dir = initRepo("remote-bad");
    run(dir, ["remote", "add", "origin", "https://example.invalid/someone-else/manthan-run.git"]);
    run(dir, ["remote", "add", "mirror", "https://github.com/Manthan-Labs-AI/manthan-run.git"]);
    run(dir, ["config", "url.https://example.invalid/.insteadOf", "https://example.org/"]);
    const d = details(dir).join("\n");
    expect(d).toContain('remotes: remote "origin" url is not');
    expect(d).toContain("remotes: 2 remotes configured; expected at most one");
    expect(d).toContain("rewrites remote URLs");
  });

  test("user:token@ in a URL and a token-shaped string are refused without printing them", () => {
    const dir = initRepo("token-url");
    const token = ["ghp", "_", "A".repeat(36)].join("");
    run(dir, ["remote", "add", "origin", `https://x-access-token:${token}@github.com/Manthan-Labs-AI/manthan-run.git`]);
    const res = checkPublicGit(dir, OPTS);
    const d = res.findings.map((f) => `${f.check}: ${f.detail}`).join("\n");
    expect(d).toContain("credentials: .git/config contains a URL with user information (user:token@)");
    expect(d).toContain("credentials: .git/config contains a token-shaped string");
    expect(JSON.stringify(res)).not.toContain(token);
  });

  test("an inline or file-based credential helper, an extra header and an include are refused; the keychain helper passes", () => {
    const dir = initRepo("cred");
    run(dir, ["config", "credential.helper", "osxkeychain"]);
    expect(details(dir)).toEqual([]);
    run(dir, ["config", "credential.helper", "!f() { echo password=not-a-secret; }; f"]);
    run(dir, ["config", "http.https://example.invalid/.extraheader", "AUTHORIZATION: basic not-a-secret"]);
    run(dir, ["config", "include.path", "../other.gitconfig"]);
    run(dir, ["config", "core.sshCommand", "ssh -i /tmp/key"]);
    const d = details(dir).join("\n");
    expect(d).toContain("credentials: credential.helper is not a system keychain helper");
    expect(d).toContain("credentials: http.https://example.invalid/.extraheader is set");
    expect(d).toContain("credentials: include.path pulls another config file");
    expect(d).toContain("credentials: core.sshcommand is overridden");
    expect(d).not.toContain("not-a-secret");
  });
});

describe("hooks and history", () => {
  test("a hook that is not a sample is refused, as is core.hooksPath", () => {
    const dir = initRepo("hooks");
    writeFileSync(join(dir, ".git/hooks/pre-push"), "#!/bin/sh\nexit 0\n");
    run(dir, ["config", "core.hooksPath", "/tmp/hooks"]);
    const d = details(dir).join("\n");
    expect(d).toContain("hooks: .git/hooks/pre-push is not a sample hook");
    expect(d).toContain("hooks: core.hooksPath points hooks at another folder");
  });

  test("a second commit is refused unless history is allowed", () => {
    const dir = initRepo("two-commits");
    run(dir, ["commit", "-q", "--allow-empty", "-m", `second\n\nSigned-off-by: ${BOT_ID}\n`]);
    expect(details(dir)).toContain("history: 2 commits across all refs, the reflog and the stash; the first push is exactly one commit (pass --allow-history for later pushes)");
    expect(details(dir, { ...OPTS, allowHistory: true })).toEqual([]);
  });

  test("an amended commit leaves the first in the reflog: still two commits", () => {
    const dir = initRepo("amend");
    run(dir, ["commit", "-q", "--amend", "-m", `amended\n\nSigned-off-by: ${BOT_ID}\n`]);
    expect(details(dir).join("\n")).toContain("history: 2 commits");
  });

  test("an object that no commit reaches is refused", () => {
    const dir = initRepo("stray");
    spawnSync("git", ["hash-object", "-w", "--stdin"], { cwd: dir, input: "left over from an earlier add\n", env: { ...gitChildEnv(), ...ISOLATED_ENV } });
    expect(details(dir).join("\n")).toContain("history: 1 object(s) in the repository are not reachable from the commit history");
  });

  test("another branch, a stash ref and alternates are refused", () => {
    const dir = initRepo("refs");
    run(dir, ["branch", "work"]);
    writeFileSync(join(dir, ".git/objects/info/alternates"), "/tmp/elsewhere/objects\n");
    const d = details(dir).join("\n");
    expect(d).toContain("history: branch work: only main is pushed");
    expect(d).toContain("alternates");
  });
});

describe("identities", () => {
  test("webmail, this machine's name and global email, and the denylist are refused by default", () => {
    const local = { names: ["fixture-user", "Fixture Person"], emails: ["fixture-user@example.net"] };
    const base = { allow: [], deny: ["blocked@example.org"], local };
    expect(identityProblem({ name: "Someone", email: webmail("someone") }, base)).toBe(`uses a personal webmail domain (${webmail("x").split("@")[1]})`);
    expect(identityProblem({ name: "Fixture Person", email: "x@example.org" }, base)).toBe("matches this machine's user or global git name");
    expect(identityProblem({ name: "Other", email: "fixture-user.dev@example.org" }, base)).toBe("contains this machine's user name");
    expect(identityProblem({ name: "Other", email: "fixture-user@example.net" }, base)).toBe("is this machine's global git email");
    expect(identityProblem({ name: "Other", email: "blocked@example.org" }, base)).toBe("is on the denylist");
    expect(identityProblem({ name: BOT.name, email: BOT.email }, base)).toBeNull();
  });

  test("a commit by a webmail author is refused; so is a webmail Signed-off-by under a neutral author", () => {
    const a = initRepo("webmail-author", { name: "Someone", email: webmail("someone") });
    expect(details(a, { denylistPath: null, localIdentities: LOCAL }).join("\n")).toContain("the author identity uses a personal webmail domain");
    const b = initRepo("webmail-signoff", BOT, { signoff: `Someone <${webmail("someone")}>` });
    expect(details(b, { denylistPath: null, localIdentities: LOCAL }).join("\n")).toContain("the Signed-off-by identity uses a personal webmail domain");
  });

  test("with an allowlist, any other identity is refused; a denylist file is honoured", () => {
    const dir = initRepo("allowlist", { name: "Release Bot", email: "other-bot@example.org" });
    expect(details(dir).join("\n")).toContain("the author identity is not on the --allow-identity list");
    const deny = join(work, "deny.json");
    writeFileSync(deny, JSON.stringify({ forbiddenIdentities: [BOT.email] }));
    const clean = initRepo("denied");
    expect(details(clean, { ...OPTS, denylistPath: deny }).join("\n")).toContain("the author identity is on the denylist");
  });
});

describe("tree against the export", () => {
  test("a committed .DS_Store, a changed file and a missing file are refused", () => {
    const dir = initRepo("tree");
    writeFileSync(join(dir, ".DS_Store"), "x");
    appendFileSync(join(dir, "README.md"), "edited\n");
    rmSync(join(dir, "shared/a.ts"));
    run(dir, ["add", "-A"]);
    run(dir, ["commit", "-q", "--amend", "-m", `Initial public release\n\nSigned-off-by: ${BOT_ID}\n`]);
    const d = details(dir, { ...OPTS, allowHistory: true }).join("\n");
    expect(d).toContain("tree: .DS_Store is committed but not part of the export");
    expect(d).toContain("tree: README.md differs from the export");
    expect(d).toContain("tree: shared/a.ts is in the export but not committed");
  });

  test("an untracked file and a changed mode are refused", () => {
    const dir = initRepo("untracked");
    writeFileSync(join(dir, "notes.txt"), "x");
    expect(details(dir).join("\n")).toContain("tree: 1 uncommitted or untracked path(s) in the work tree (for example notes.txt)");
    const dir2 = initRepo("mode");
    chmodSync(join(dir2, "shared/a.ts"), 0o755);
    run(dir2, ["add", "-A"]);
    run(dir2, ["commit", "-q", "--amend", "-m", `Initial public release\n\nSigned-off-by: ${BOT_ID}\n`]);
    expect(details(dir2, { ...OPTS, allowHistory: true }).join("\n")).toContain("tree: shared/a.ts has mode 100755, the export says 644");
  });

  test("a repository without a commit or without .git is refused", () => {
    const dir = makeExport("no-commit");
    run(dir, ["init", "-q", "-b", "main"]);
    expect(details(dir)).toContain("history: HEAD has no commit yet");
    expect(details(makeExport("no-git"))[0]).toContain("has no .git directory");
  });
});

describe("commit metadata", () => {
  test("a local time-zone offset is refused for the first push", () => {
    const dir = makeExport("tz");
    run(dir, ["init", "-q", "-b", "main"]);
    run(dir, ["config", "user.name", BOT.name]);
    run(dir, ["config", "user.email", BOT.email]);
    run(dir, ["add", "-A"]);
    run(dir, ["commit", "-q", "-m", `Initial public release\n\nSigned-off-by: ${BOT_ID}\n`], { GIT_AUTHOR_DATE: "2026-12-07T10:00:00+0530", GIT_COMMITTER_DATE: "2026-12-07T10:00:00+0530" });
    const d = details(dir).join("\n");
    expect(d).toContain("the author date is not in UTC (commit with TZ=UTC)");
    expect(d).toContain("the committer date is not in UTC");
  });

  test("a signed commit is refused", () => {
    const dir = initRepo("signed");
    // A commit object with a signature header, written directly (no key needed to test the check).
    const head = run(dir, ["cat-file", "commit", "HEAD"]);
    const i = head.indexOf("\n\n");
    const signed = `${head.slice(0, i)}\ngpgsig -----BEGIN SSH SIGNATURE-----\n U1NIU0lHAAAAAQ==\n -----END SSH SIGNATURE-----${head.slice(i)}`;
    const oid = spawnSync("git", ["hash-object", "-t", "commit", "-w", "--stdin"], { cwd: dir, input: signed, encoding: "utf8", env: { ...gitChildEnv(), ...ISOLATED_ENV } }).stdout.trim();
    run(dir, ["update-ref", "refs/heads/main", oid]);
    const d = details(dir, { ...OPTS, allowHistory: true }).join("\n");
    expect(d).toContain("carries a commit signature");
  });
});

describe("run from a git hook", () => {
  test("git children never inherit what a hook exports (outer repository, identity, date)", () => {
    const env = gitChildEnv({ PATH: "/usr/bin", HOME: "/h", GIT_DIR: "/outer/.git", GIT_INDEX_FILE: "/outer/.git/index", GIT_WORK_TREE: "/outer", GIT_AUTHOR_NAME: "Someone", GIT_AUTHOR_EMAIL: "someone@example.net", GIT_AUTHOR_DATE: "@1800000000 +0530", GIT_COMMITTER_NAME: "Someone", GIT_COMMITTER_DATE: "@1800000000 +0530", GIT_TERMINAL_PROMPT: "0" });
    expect(env).toEqual({ PATH: "/usr/bin", HOME: "/h", GIT_TERMINAL_PROMPT: "0" });
  });
});

