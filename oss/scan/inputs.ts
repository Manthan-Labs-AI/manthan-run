/**
 * Loads what the scanners compare a tree against.
 *
 * In the source repository this includes private inputs: secret values from env files, the git
 * identity, the private denylist and the private commit ids. They are held in memory only. In the
 * public repository those inputs do not exist; the pattern rules and the host allowlist still run.
 */
import { spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import { homedir, userInfo } from "node:os";
import { join, resolve } from "node:path";
import { type AllowEntry, type DenylistInput, type HostAllowlist, type ScanInputs, EMPTY_DENYLIST, emptyInputs } from "./tree";

export const TOOL_ROOT = resolve(import.meta.dir, "../..");

const SECRET_KEY_RE = /KEY|SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|PWD|CREDENTIAL|PRIVATE|DSN|DATABASE_URL|WEBHOOK|SALT|SIGNING|COOKIE|AUTH/i;

function git(root: string, args: string[]): string | null {
  const r = spawnSync("git", ["-C", root, ...args], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  return r.status === 0 ? r.stdout : null;
}

/** Values of secret-looking keys in one env file. The caller must never print them. */
export function secretValuesFromEnv(text: string): string[] {
  const out: string[] = [];
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const m = /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/.exec(line);
    if (!m) continue;
    if (!SECRET_KEY_RE.test(m[1]!)) continue;
    let value = m[2]!.trim();
    const quoted = /^(["'])(.*)\1$/.exec(value);
    if (quoted) value = quoted[2]!;
    else value = value.replace(/\s+#.*$/, "");
    if (value.length < 8) continue;
    out.push(value);
    // The password of a connection string is a secret on its own.
    const cred = /:\/\/[^\s:@\/]+:([^\s@\/]{8,})@/.exec(value);
    if (cred) out.push(cred[1]!);
  }
  return out;
}

export function loadDenylist(file: string): DenylistInput | null {
  if (!existsSync(file)) return null;
  const raw = JSON.parse(readFileSync(file, "utf8")) as Record<string, unknown>;
  const strs = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);
  const patterns = Array.isArray(raw.forbiddenPatterns)
    ? raw.forbiddenPatterns.flatMap((p) => {
        const o = p as { name?: unknown; regex?: unknown };
        return typeof o.name === "string" && typeof o.regex === "string" ? [{ name: o.name, regex: o.regex }] : [];
      })
    : [];
  const host = raw.allowedCloudHost as { host?: unknown; onlyIn?: unknown; docsOnlyIn?: unknown } | undefined;
  return {
    strings: strs(raw.forbiddenStrings),
    patterns,
    paths: strs(raw.forbiddenPaths),
    pathPatterns: strs(raw.forbiddenPathPatterns),
    importRoots: strs(raw.forbiddenImportRoots),
    allowedHost: host && typeof host.host === "string" ? { host: host.host, onlyIn: strs(host.onlyIn), docsOnlyIn: strs(host.docsOnlyIn) } : undefined,
  };
}

function readJson<T>(file: string, fallback: T): T {
  return existsSync(file) ? (JSON.parse(readFileSync(file, "utf8")) as T) : fallback;
}

export function loadPublicConfig(toolRoot: string = TOOL_ROOT): { hostAllowlist: HostAllowlist; allowlist: AllowEntry[] } {
  const hostAllowlist = readJson<HostAllowlist>(join(toolRoot, "oss/host-allowlist.json"), { hosts: [], ipv4: [], notHosts: [] });
  const allow = readJson<{ entries: AllowEntry[] }>(join(toolRoot, "oss/scan-allowlist.json"), { entries: [] });
  return { hostAllowlist: { hosts: hostAllowlist.hosts ?? [], ipv4: hostAllowlist.ipv4 ?? [], notHosts: hostAllowlist.notHosts ?? [] }, allowlist: allow.entries ?? [] };
}

export function isSourceRepository(toolRoot: string = TOOL_ROOT): boolean {
  return existsSync(join(toolRoot, "oss/export.ts"));
}

export function loadScanInputs(toolRoot: string = TOOL_ROOT): ScanInputs {
  const inputs = emptyInputs();
  const cfg = loadPublicConfig(toolRoot);
  inputs.hostAllowlist = cfg.hostAllowlist;
  inputs.allowlist = cfg.allowlist;
  if (!cfg.hostAllowlist.hosts.length) inputs.warnings.push("host allowlist is empty or missing: every host will fail");

  const source = isSourceRepository(toolRoot);
  if (!source) {
    inputs.warnings.push("public repository scan: private denylist, env secret values and private commit ids are not available here; the release scan runs from the source repository");
    return inputs;
  }

  const info = userInfo();
  inputs.identity = { username: info.username, home: homedir() };
  const gitName = git(toolRoot, ["config", "user.name"])?.trim();
  const gitEmail = git(toolRoot, ["config", "user.email"])?.trim();
  if (gitName) inputs.identity.gitName = gitName;
  if (gitEmail) inputs.identity.gitEmail = gitEmail;

  const deny = loadDenylist(join(toolRoot, "oss/denylist.private.json"));
  if (deny) inputs.denylist = deny;
  else {
    inputs.denylist = { ...EMPTY_DENYLIST };
    inputs.warnings.push("WARNING: oss/denylist.private.json is missing. Private denylist terms (vendor names, internal hosts) are NOT being checked.");
  }

  const envFiles = new Set<string>([".env", ".env.local"]);
  const tracked = git(toolRoot, ["ls-files"]);
  if (tracked) {
    for (const f of tracked.split("\n")) {
      const base = f.split("/").pop() ?? "";
      if ((base.startsWith(".env") || base.endsWith(".env")) && !base.endsWith(".example")) envFiles.add(f);
    }
  }
  let envRead = 0;
  for (const f of envFiles) {
    const abs = join(toolRoot, f);
    if (!existsSync(abs)) continue;
    envRead++;
    inputs.secretLiterals.push(...secretValuesFromEnv(readFileSync(abs, "utf8")));
  }
  inputs.secretLiterals = [...new Set(inputs.secretLiterals)];
  if (!envRead) inputs.warnings.push("no env file found in the source repository: the env-literal rule has nothing to match");

  const commits = git(toolRoot, ["rev-list", "--all"]);
  if (commits) inputs.privateCommits = commits.split("\n").filter(Boolean);
  else inputs.warnings.push("could not list source repository commits: the private-commit-id rule has nothing to match");
  return inputs;
}
