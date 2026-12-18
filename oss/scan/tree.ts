/**
 * Shared types and helpers for the release scanners.
 *
 * A scanner is a pure function `(tree, inputs) => Finding[]`. It never prints, never exits and
 * never writes. A finding carries the rule, the file and the line. The matched value is never
 * stored: `detail` holds a masked form only, so scan output is safe to keep in a log.
 */
import { createHash } from "node:crypto";
import { lstatSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

export type Finding = {
  scanner: string;
  rule: string;
  file: string;
  /** 1-based line, or 0 when the finding is about the file as a whole. */
  line: number;
  /** Masked description. Never the matched secret or identifier. */
  detail: string;
};

export type DenylistInput = {
  /** Case-insensitive literal terms (vendor names, internal hosts, cloud project markers). */
  strings: string[];
  patterns: { name: string; regex: string }[];
  /** Exact file paths, or directory prefixes ending in "/". */
  paths: string[];
  /** Case-insensitive substrings of a path. */
  pathPatterns: string[];
  importRoots: string[];
  /**
   * One host that the patterns may match inside the listed files only. `docsOnlyIn`: markdown files (globs) where the
   * same host may appear as documentation (the public API base URL); a non-markdown file never matches it.
   */
  allowedHost?: { host: string; onlyIn: string[]; docsOnlyIn?: string[] };
};

export type HostRule = {
  host: string;
  /** Also allow every subdomain. */
  subdomains?: boolean;
  /** When set, the host is allowed only as a URL whose path starts with one of these. */
  pathPrefixes?: string[];
  /** When set, the host is allowed only in files matching one of these globs. */
  onlyIn?: string[];
  reason: string;
};

export type HostAllowlist = {
  hosts: HostRule[];
  ipv4: { cidr: string; reason: string }[];
  /** Tokens that look like a hostname but are not one (file names, identifiers). */
  notHosts: { token: string; reason: string }[];
};

export type AllowEntry = {
  scanner: string;
  /** Exact rule id, or a prefix ending in "*". */
  rule: string;
  /** Glob over the file path. */
  path: string;
  /** Optional: the line must contain this text. */
  contains?: string;
  reason: string;
};

export type ScanInputs = {
  /** Literal secret values. Held in memory only; never printed or written. */
  secretLiterals: string[];
  identity: { username?: string; home?: string; gitName?: string; gitEmail?: string };
  denylist: DenylistInput;
  hostAllowlist: HostAllowlist;
  allowlist: AllowEntry[];
  /** Full commit ids of the private source repository. */
  privateCommits: string[];
  /**
   * Denylist terms to ignore inside binaries, because the stock JavaScript runtime that a compiled
   * binary embeds already contains them. Set by the caller that knows the stock runtime.
   */
  binaryDenylistBaseline?: string[];
  /** Human-readable notes about inputs that were missing. */
  warnings: string[];
};

export const EMPTY_DENYLIST: DenylistInput = { strings: [], patterns: [], paths: [], pathPatterns: [], importRoots: [] };

export function emptyInputs(): ScanInputs {
  return {
    secretLiterals: [],
    identity: {},
    denylist: { ...EMPTY_DENYLIST },
    hostAllowlist: { hosts: [], ipv4: [], notHosts: [] },
    allowlist: [],
    privateCommits: [],
    warnings: [],
  };
}

export type ScanFile = { path: string; abs: string; size: number; mode: number; symlink: boolean };

const SKIP_DIRS = new Set([".git", "node_modules"]);

/** Every file under `root`, sorted by path. `.git` and `node_modules` are not part of a tree. */
export function listTree(root: string): ScanFile[] {
  const out: ScanFile[] = [];
  const walk = (rel: string) => {
    const dir = rel ? join(root, rel) : root;
    for (const name of readdirSync(dir).sort()) {
      const childRel = rel ? `${rel}/${name}` : name;
      const abs = join(root, childRel);
      const st = lstatSync(abs);
      if (st.isDirectory()) {
        if (!SKIP_DIRS.has(name)) walk(childRel);
      } else {
        out.push({ path: childRel, abs, size: st.size, mode: st.mode & 0o777, symlink: st.isSymbolicLink() });
      }
    }
  };
  walk("");
  return out.sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0));
}

export function looksBinary(buf: Uint8Array): boolean {
  const n = Math.min(buf.length, 8192);
  for (let i = 0; i < n; i++) if (buf[i] === 0) return true;
  return false;
}

export class ScanTree {
  readonly root: string;
  readonly files: ScanFile[];
  private cache = new Map<string, Buffer>();
  private lineCache = new Map<string, string[] | null>();
  private verbatim: Set<string> | null = null;

  constructor(root: string, files?: ScanFile[]) {
    this.root = root;
    this.files = files ?? listTree(root);
  }

  bytes(file: ScanFile): Buffer {
    let b = this.cache.get(file.path);
    if (!b) {
      b = file.symlink ? Buffer.alloc(0) : readFileSync(file.abs);
      this.cache.set(file.path, b);
    }
    return b;
  }

  /**
   * Verbatim third-party licence texts: `LICENSES/<file>` listed in `LICENSES/README.md` with a
   * sha256 that the file's bytes match. Upstream text cannot be edited, so the host scanner and the
   * webmail rule skip exactly these files; any edit makes the sha256 differ and the file is scanned.
   */
  verbatimLicenseTexts(): Set<string> {
    if (this.verbatim) return this.verbatim;
    const out = new Set<string>();
    const index = this.files.find((f) => f.path === "LICENSES/README.md");
    const text = index ? this.lines(index) : null;
    if (text) {
      for (const line of text) {
        const m = /^\|\s*([^|\s/]+)\s*\|\s*`([0-9a-f]{64})`\s*\|/.exec(line);
        if (!m) continue;
        const f = this.files.find((x) => x.path === `LICENSES/${m[1]}` && !x.symlink);
        if (f && createHash("sha256").update(this.bytes(f)).digest("hex") === m[2]) out.add(f.path);
      }
    }
    this.verbatim = out;
    return out;
  }

  /** Lines of a text file, or null when the file is binary. */
  lines(file: ScanFile): string[] | null {
    if (this.lineCache.has(file.path)) return this.lineCache.get(file.path) ?? null;
    const b = this.bytes(file);
    const lines = looksBinary(b) ? null : b.toString("utf8").split("\n");
    this.lineCache.set(file.path, lines);
    return lines;
  }
}

/** `[masked len=N]`: enough to tell two findings apart, nothing to copy. */
export function maskValue(value: string): string {
  return `[masked len=${value.length}]`;
}

/** Keeps the first two and last three characters. For values that are sensitive but not secret. */
export function maskMiddle(value: string): string {
  if (value.length <= 7) return `${value.slice(0, 1)}***`;
  return `${value.slice(0, 2)}***${value.slice(-3)}`;
}

export function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Minimal glob: `**` crosses directories, `*` and `?` stay inside one path segment. */
export function globToRegExp(glob: string): RegExp {
  let re = "";
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i]!;
    if (c === "*") {
      if (glob[i + 1] === "*") {
        if (glob[i + 2] === "/") {
          re += "(?:.*/)?";
          i += 2;
        } else {
          re += ".*";
          i += 1;
        }
      } else re += "[^/]*";
    } else if (c === "?") re += "[^/]";
    else re += escapeRegExp(c);
  }
  return new RegExp(`^${re}$`);
}

const globCache = new Map<string, RegExp>();
export function globMatch(glob: string, path: string): boolean {
  let re = globCache.get(glob);
  if (!re) {
    re = globToRegExp(glob);
    globCache.set(glob, re);
  }
  return re.test(path);
}

export function shannonEntropy(s: string): number {
  if (!s.length) return 0;
  const counts = new Map<string, number>();
  for (const ch of s) counts.set(ch, (counts.get(ch) ?? 0) + 1);
  let h = 0;
  for (const n of counts.values()) {
    const p = n / s.length;
    h -= p * Math.log2(p);
  }
  return h;
}

/** User names that carry no identity: CI runners and documentation placeholders. */
export const NEUTRAL_USERS = new Set([
  "runner",
  "administrator",
  "shared",
  "user",
  "username",
  "you",
  "example",
  "test",
  "ubuntu",
  "root",
  "builder",
  "build",
  "manthan",
]);

/** Home-directory paths with a concrete user segment. Placeholders such as `$USER` do not match. */
export const HOME_PATH_RE = /(?:\/Users\/|\/home\/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]+)/g;

export function validateAllowlist(entries: AllowEntry[], file: string): Finding[] {
  const out: Finding[] = [];
  entries.forEach((e, i) => {
    const bad =
      e.scanner !== "proprietary" || typeof e.rule !== "string" || typeof e.path !== "string" || typeof e.reason !== "string" || e.reason.trim().length < 12;
    if (bad) out.push({ scanner: "allowlist", rule: "allowlist-entry-invalid", file, line: 0, detail: `entry ${i} needs scanner "proprietary", a rule, a path and a written reason` });
  });
  return out;
}

export function isAllowed(allow: AllowEntry[], f: Finding, lineText: string | null): boolean {
  for (const e of allow) {
    if (e.scanner !== f.scanner) continue;
    if (!(e.rule === f.rule || (e.rule.endsWith("*") && f.rule.startsWith(e.rule.slice(0, -1))))) continue;
    if (!globMatch(e.path, f.file)) continue;
    if (e.contains !== undefined && !(lineText ?? "").includes(e.contains)) continue;
    if (typeof e.reason !== "string" || e.reason.trim().length < 12) continue;
    return true;
  }
  return false;
}
