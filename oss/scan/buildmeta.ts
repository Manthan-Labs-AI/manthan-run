#!/usr/bin/env bun
/**
 * Build-metadata scanner for binaries and archives.
 *
 * Rules:
 *   private-commit-id        a commit id (or a prefix of 7 or more hex digits) of the private source
 *                            repository, in any file, text or binary
 *   binary-home-path         a home-directory path with a concrete user inside a binary
 *   binary-identity:<rule>   the build machine's user, home directory or git identity inside a binary
 *   binary-denylist          a private denylist term inside a binary
 *   tar-owner                a tar entry whose owner or group is not neutral (uid/gid 0, empty or root)
 *   tar-entry-home-path      a tar entry name that contains a home-directory path
 *   tar-mtime-mixed          a tar whose entries do not all share one modification time. A release
 *                            archive is written with one fixed time, so a second value is a build
 *                            timestamp that leaked in and makes the archive irreproducible
 *   archive-unreadable       an archive that could not be parsed; it cannot be shown clean
 *   archive-unsupported      an archive format this scanner cannot open (zip, 7z, xz)
 *
 * `.tar.gz`, `.tgz` and `.tar` are parsed in memory; every entry is then scanned like a binary.
 * There is no allowlist for this scanner.
 */
import { gunzipSync } from "node:zlib";
import { denylistMatchers, identityMatchers } from "./identity";
import { type Finding, type ScanInputs, type ScanTree, HOME_PATH_RE, NEUTRAL_USERS, looksBinary } from "./tree";

const SCANNER = "build-metadata";
const NEUTRAL_TAR_USERS = new Set(["", "root", "manthan"]);
const NEUTRAL_TAR_GROUPS = new Set(["", "root", "wheel", "manthan"]);
const HEX_TOKEN_RE = /(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])/g;

export type TarEntry = { name: string; uname: string; gname: string; uid: number; gid: number; mtime: number; type: string; data: Buffer };

function cstr(buf: Buffer, start: number, len: number): string {
  let end = start;
  while (end < start + len && buf[end] !== 0) end++;
  return buf.toString("utf8", start, end);
}

function octal(buf: Buffer, start: number, len: number): number {
  const s = cstr(buf, start, len).trim();
  return s ? Number.parseInt(s, 8) : 0;
}

function parsePax(data: Buffer): Record<string, string> {
  const out: Record<string, string> = {};
  let i = 0;
  while (i < data.length) {
    const sp = data.indexOf(32, i);
    if (sp < 0) break;
    const len = Number.parseInt(data.toString("utf8", i, sp), 10);
    if (!Number.isFinite(len) || len <= 0) break;
    const rec = data.toString("utf8", sp + 1, i + len - 1);
    const eq = rec.indexOf("=");
    if (eq > 0) out[rec.slice(0, eq)] = rec.slice(eq + 1);
    i += len;
  }
  return out;
}

/** Parses a ustar/pax/GNU tar held in memory. Throws on a malformed archive. */
export function parseTar(buf: Buffer): TarEntry[] {
  const entries: TarEntry[] = [];
  let off = 0;
  let pax: Record<string, string> = {};
  let longName: string | null = null;
  while (off + 512 <= buf.length) {
    const header = buf.subarray(off, off + 512);
    if (header.every((b) => b === 0)) break;
    const size = octal(header, 124, 12);
    if (!Number.isFinite(size) || size < 0 || off + 512 + size > buf.length) throw new Error("tar entry runs past the end of the archive");
    const type = String.fromCharCode(header[156] || 48);
    const data = buf.subarray(off + 512, off + 512 + size);
    off += 512 + Math.ceil(size / 512) * 512;
    if (type === "x") {
      pax = parsePax(data);
      continue;
    }
    if (type === "g") continue;
    if (type === "L") {
      longName = cstr(data, 0, data.length);
      continue;
    }
    const prefix = cstr(header, 345, 155);
    const baseName = cstr(header, 0, 100);
    entries.push({
      name: pax.path ?? longName ?? (prefix ? `${prefix}/${baseName}` : baseName),
      uname: pax.uname ?? cstr(header, 265, 32),
      gname: pax.gname ?? cstr(header, 297, 32),
      uid: pax.uid !== undefined ? Number(pax.uid) : octal(header, 108, 8),
      gid: pax.gid !== undefined ? Number(pax.gid) : octal(header, 116, 8),
      mtime: pax.mtime !== undefined && Number.isFinite(Number(pax.mtime)) ? Math.floor(Number(pax.mtime)) : octal(header, 136, 12),
      type,
      data: Buffer.from(data),
    });
    pax = {};
    longName = null;
  }
  if (!entries.length) throw new Error("no tar entries found");
  return entries;
}

function commitPrefixSet(commits: string[]): Set<string> {
  const set = new Set<string>();
  for (const c of commits) {
    const id = c.trim().toLowerCase();
    if (!/^[0-9a-f]{40}$/.test(id)) continue;
    for (let n = 7; n <= 40; n++) set.add(id.slice(0, n));
  }
  return set;
}

function lineOf(text: string, at: number): number {
  let line = 1;
  for (let i = 0; i < at; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

export function scanBuildMetadata(tree: ScanTree, inputs: ScanInputs): Finding[] {
  const out: Finding[] = [];
  const commits = commitPrefixSet(inputs.privateCommits);
  const idm = identityMatchers(inputs.identity);
  const deny = denylistMatchers(inputs);
  const baseline = new Set((inputs.binaryDenylistBaseline ?? []).map((t) => t.toLowerCase()));
  const binaryTerms = deny.strings.filter((t) => !baseline.has(t));

  const scanBlob = (file: string, label: string, buf: Buffer, binary: boolean) => {
    const text = buf.toString("latin1");
    const where = label ? ` in ${label}` : "";
    if (commits.size) {
      HEX_TOKEN_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = HEX_TOKEN_RE.exec(text))) {
        if (commits.has(m[0])) out.push({ scanner: SCANNER, rule: "private-commit-id", file, line: binary ? 0 : lineOf(text, m.index), detail: `commit id prefix of ${m[0].length} hex digits${where}` });
      }
    }
    if (!binary) return; // text files are covered by the identity scanner
    HOME_PATH_RE.lastIndex = 0;
    let hm: RegExpExecArray | null;
    let homeHits = 0;
    while ((hm = HOME_PATH_RE.exec(text))) if (!NEUTRAL_USERS.has(hm[1]!.toLowerCase())) homeHits++;
    if (homeHits) out.push({ scanner: SCANNER, rule: "binary-home-path", file, line: 0, detail: `${homeHits} home path(s) with a concrete user${where}` });
    for (const m of idm) {
      m.re.lastIndex = 0;
      const hits = text.match(m.re)?.length ?? 0;
      if (hits) out.push({ scanner: SCANNER, rule: `binary-identity:${m.rule}`, file, line: 0, detail: `${hits} occurrence(s)${where}` });
    }
    if (binaryTerms.length) {
      const lower = text.toLowerCase();
      let hits = 0;
      for (const s of binaryTerms) if (lower.includes(s)) hits++;
      if (hits) out.push({ scanner: SCANNER, rule: "binary-denylist", file, line: 0, detail: `${hits} denylist term(s)${where}` });
    }
  };

  for (const file of tree.files) {
    const buf = tree.bytes(file);
    const lower = file.path.toLowerCase();
    const isTarGz = lower.endsWith(".tar.gz") || lower.endsWith(".tgz");
    const isTar = lower.endsWith(".tar");
    if (isTarGz || isTar) {
      let entries: TarEntry[];
      try {
        entries = parseTar(isTarGz ? gunzipSync(buf) : buf);
      } catch {
        out.push({ scanner: SCANNER, rule: "archive-unreadable", file: file.path, line: 0, detail: "archive could not be parsed" });
        continue;
      }
      let badOwners = 0;
      for (const e of entries) {
        if (!NEUTRAL_TAR_USERS.has(e.uname) || !NEUTRAL_TAR_GROUPS.has(e.gname) || e.uid !== 0 || e.gid !== 0) badOwners++;
        HOME_PATH_RE.lastIndex = 0;
        if (HOME_PATH_RE.test(e.name)) out.push({ scanner: SCANNER, rule: "tar-entry-home-path", file: file.path, line: 0, detail: "entry name contains a home path" });
        if (e.data.length) scanBlob(file.path, "an archive entry", e.data, true);
      }
      if (badOwners) out.push({ scanner: SCANNER, rule: "tar-owner", file: file.path, line: 0, detail: `${badOwners} of ${entries.length} entries have a non-neutral owner, group, uid or gid` });
      const mtimes = new Set(entries.map((e) => e.mtime));
      if (mtimes.size > 1) out.push({ scanner: SCANNER, rule: "tar-mtime-mixed", file: file.path, line: 0, detail: `${mtimes.size} different modification times across ${entries.length} entries` });
      continue;
    }
    if (/\.(zip|7z|xz|bz2|zst|whl|jar)$/.test(lower)) {
      out.push({ scanner: SCANNER, rule: "archive-unsupported", file: file.path, line: 0, detail: "archive format is not inspected" });
      continue;
    }
    if (lower.endsWith(".gz")) {
      try {
        scanBlob(file.path, "the decompressed stream", gunzipSync(buf), true);
      } catch {
        out.push({ scanner: SCANNER, rule: "archive-unreadable", file: file.path, line: 0, detail: "gzip stream could not be read" });
      }
      continue;
    }
    scanBlob(file.path, "", buf, looksBinary(buf));
  }
  // One finding per file, rule and line is enough.
  const seen = new Set<string>();
  return out.filter((f) => {
    const k = `${f.rule}\0${f.file}\0${f.line}\0${f.detail}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
}

if (import.meta.main) {
  const { runScannerCli } = await import("./cli");
  await runScannerCli(["build-metadata"]);
}
