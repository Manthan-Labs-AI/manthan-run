#!/usr/bin/env bun
/**
 * Endpoint scanner: every URL, hostname and IPv4 literal must be on the public allowlist
 * (`oss/host-allowlist.json`). Anything else fails.
 *
 * Rules:
 *   host-not-allowlisted        a host that is not on the allowlist
 *   internal-host               a host under an internal suffix (.internal, .local, .lan, .corp)
 *   host-outside-allowed-file   an allowlisted host used outside the files it is allowed in
 *   host-path-not-allowlisted   an allowlisted host with a URL path that is not allowed
 *   private-ip                  RFC 1918, link-local or carrier-grade NAT address
 *   ip-not-allowlisted          any other IPv4 literal outside the allowlisted ranges
 *
 * Hostname detection without a scheme is a heuristic: lower-case labels ending in a known
 * top-level domain. In code files a bare candidate counts only inside a string or a comment.
 * A token that is not a host is listed under `notHosts` in the allowlist, with a reason.
 * Verbatim upstream licence texts (LICENSES/<file>, sha256 listed in LICENSES/README.md) are not
 * scanned: their URLs are part of the licence and cannot be edited.
 */
import { type Finding, type HostAllowlist, type HostRule, type ScanInputs, type ScanTree, globMatch, maskMiddle } from "./tree";

const SCANNER = "hosts";
/** The allowlist names hosts by definition, so it is not scanned by this scanner. */
export const HOST_ALLOWLIST_PATH = "oss/host-allowlist.json";

const TLDS =
  "com|org|net|io|ai|dev|app|co|cloud|in|xyz|tech|info|me|us|uk|de|eu|gg|so|to|sh|internal|local|lan|corp|test|example|invalid|localhost|localdomain";
const INTERNAL_SUFFIX_RE = /\.(?:internal|local|lan|corp|localdomain)$/;
const URL_RE = /\b([a-z][a-z0-9+.-]*):\/\/([^\s"'`<>()\[\]{}|\\^]+)/gi;
const BARE_HOST_RE = new RegExp(`(?<![A-Za-z0-9_.$-])((?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\\.)+(?:${TLDS}))(?![A-Za-z0-9_-]|\\.[a-z0-9])(\\/[^\\s"'\`<>()\\[\\]{}|\\\\^]*)?`, "g");
const IPV4_RE = /(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d]|\.\d)/g;
const CODE_FILE_RE = /\.(ts|tsx|mts|cts|js|mjs|cjs|py|sh|bash|zsh)$/;
const CODE_ROOTS = new Set(["this", "self", "process", "window", "globalthis", "import", "module", "exports", "console"]);
/** Schemes whose authority is not a network host. */
const NON_NETWORK_SCHEMES = new Set(["file", "data", "blob", "about", "node", "bun", "npm", "pkg", "urn", "mailto", "javascript"]);
/** `sh` only counts inside a URL; bare `build.sh` is a file name. */
const URL_ONLY_TLDS = new Set(["sh", "so", "to", "me", "in", "app", "dev"]);

function ipToInt(a: number, b: number, c: number, d: number): number {
  return ((a << 24) >>> 0) + (b << 16) + (c << 8) + d;
}

function inCidr(ip: number, cidr: string): boolean {
  const [base, bitsRaw] = cidr.split("/");
  const parts = (base ?? "").split(".").map(Number);
  if (parts.length !== 4 || parts.some((p) => !Number.isInteger(p) || p < 0 || p > 255)) return false;
  const bits = Number(bitsRaw ?? "32");
  const mask = bits === 0 ? 0 : (0xffffffff << (32 - bits)) >>> 0;
  return ((ip & mask) >>> 0) === ((ipToInt(parts[0]!, parts[1]!, parts[2]!, parts[3]!) & mask) >>> 0);
}

/** RFC 1918, link-local and carrier-grade NAT ranges, as [a, b, c, d, prefix bits]. */
const PRIVATE_RANGES: [number, number, number, number, number][] = [
  [10, 0, 0, 0, 8],
  [172, 16, 0, 0, 12],
  [192, 168, 0, 0, 16],
  [169, 254, 0, 0, 16],
  [100, 64, 0, 0, 10],
];

function inRange(ip: number, r: [number, number, number, number, number]): boolean {
  const mask = (0xffffffff << (32 - r[4])) >>> 0;
  return ((ip & mask) >>> 0) === ((ipToInt(r[0], r[1], r[2], r[3]) & mask) >>> 0);
}

function findRule(allow: HostAllowlist, host: string): HostRule[] {
  return allow.hosts.filter((r) => host === r.host || (r.subdomains === true && host.endsWith(`.${r.host}`)));
}

/** Null when the host (and path, when given) is allowed in this file; otherwise the rule that failed. */
export function classifyHost(allow: HostAllowlist, host: string, path: string | null, file: string): string | null {
  const rules = findRule(allow, host);
  if (!rules.length) return INTERNAL_SUFFIX_RE.test(host) ? "internal-host" : "host-not-allowlisted";
  // A host can have several rules (one per repository path, some limited to one file). The
  // failure names the closest miss: a rule that covers this file but not this path wins over
  // a rule for another file.
  let pathMiss = false;
  for (const r of rules) {
    if (r.onlyIn && !r.onlyIn.some((g) => globMatch(g, file))) continue;
    if (r.pathPrefixes && !r.pathPrefixes.some((p) => (path ?? "").startsWith(p))) {
      pathMiss = true;
      continue;
    }
    return null;
  }
  return pathMiss ? "host-path-not-allowlisted" : "host-outside-allowed-file";
}

export function classifyIp(allow: HostAllowlist, a: number, b: number, c: number, d: number): string | null {
  const ip = ipToInt(a, b, c, d);
  if (allow.ipv4.some((r) => inCidr(ip, r.cidr))) return null;
  return PRIVATE_RANGES.some((r) => inRange(ip, r)) ? "private-ip" : "ip-not-allowlisted";
}

function inCommentOrString(text: string, at: number): boolean {
  const before = text.slice(0, at);
  const trimmed = before.trimStart();
  if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*") || trimmed.startsWith("#")) return true;
  if (before.includes("//") || before.includes("/*")) return true;
  // Odd number of quotes before the match: inside a string literal on this line.
  for (const q of ['"', "'", "`"]) {
    let n = 0;
    for (const ch of before) if (ch === q) n++;
    if (n % 2 === 1) return true;
  }
  return false;
}

export function scanHosts(tree: ScanTree, inputs: ScanInputs): Finding[] {
  const out: Finding[] = [];
  const allow = inputs.hostAllowlist;
  const notHosts = new Set(allow.notHosts.map((n) => n.token.toLowerCase()));
  const verbatim = tree.verbatimLicenseTexts();
  for (const file of tree.files) {
    if (file.path === HOST_ALLOWLIST_PATH) continue;
    if (verbatim.has(file.path)) continue; // upstream licence text, sha256-pinned (LICENSES/README.md)
    const lines = tree.lines(file);
    if (!lines) continue;
    const isCode = CODE_FILE_RE.test(file.path);
    for (let i = 0; i < lines.length; i++) {
      const text = lines[i]!;
      if (text.length > 20000) continue; // minified or data line; covered by the denylist and secret scanners
      const add = (rule: string, shown: string) => out.push({ scanner: SCANNER, rule, file: file.path, line: i + 1, detail: shown });
      const spans: [number, number][] = [];
      URL_RE.lastIndex = 0;
      let m: RegExpExecArray | null;
      while ((m = URL_RE.exec(text))) {
        spans.push([m.index, m.index + m[0].length]);
        const scheme = m[1]!.toLowerCase();
        if (NON_NETWORK_SCHEMES.has(scheme)) continue;
        const rest = m[2]!;
        const authority = rest.split(/[\/?#]/)[0]!;
        const pathStart = rest.indexOf("/");
        const path = pathStart >= 0 ? rest.slice(pathStart) : "/";
        let host = authority.includes("@") ? authority.slice(authority.lastIndexOf("@") + 1) : authority;
        if (host.startsWith("[")) {
          const v6 = host.slice(1, host.indexOf("]"));
          if (v6 !== "::1") add("ip-not-allowlisted", "ipv6 literal");
          continue;
        }
        host = host.replace(/:\d*$/, "").replace(/[.,;:]+$/, "").toLowerCase();
        if (!host || /[$*%]/.test(host) || !/^[a-z0-9.-]+$/.test(host)) continue; // template or placeholder
        if (/^\d{1,3}(?:\.\d{1,3}){3}$/.test(host)) continue; // handled by the IPv4 pass
        if (notHosts.has(host)) continue;
        const rule = classifyHost(allow, host, path, file.path);
        if (rule) add(rule, `${scheme}://${maskMiddle(host)}`);
      }
      BARE_HOST_RE.lastIndex = 0;
      while ((m = BARE_HOST_RE.exec(text))) {
        const at = m.index;
        if (spans.some(([s, e]) => at >= s && at < e)) continue;
        const host = m[1]!;
        if (notHosts.has(host)) continue;
        const after = text[at + m[0].length] ?? "";
        if (after === "(") continue;
        const labels = host.split(".");
        const tld = labels[labels.length - 1]!;
        const isEmail = text[at - 1] === "@";
        if (URL_ONLY_TLDS.has(tld) && !isEmail && !m[2] && labels.length < 3) continue;
        if (isCode) {
          if (CODE_ROOTS.has(labels[0]!)) continue;
          if (!inCommentOrString(text, at)) continue;
        }
        if (/^\d+$/.test(labels[0]!) && labels.length === 2) continue; // "1.io"-like fragments of numbers
        const rule = classifyHost(allow, host, m[2] ?? null, file.path);
        if (rule) add(rule, maskMiddle(host));
      }
      IPV4_RE.lastIndex = 0;
      while ((m = IPV4_RE.exec(text))) {
        const octets = [m[1], m[2], m[3], m[4]].map(Number) as [number, number, number, number];
        if (octets.some((o) => o > 255)) continue;
        const before = text.slice(Math.max(0, m.index - 2), m.index);
        if (/[A-Za-z]\/$/.test(before) || /[vV]$/.test(before)) continue; // product/1.2.3.4 or v1.2.3.4 version strings
        const rule = classifyIp(allow, ...octets);
        if (rule) add(rule, `${octets[0]}.***.***.${octets[3]}`);
      }
    }
  }
  return out;
}

if (import.meta.main) {
  const { runScannerCli } = await import("./cli");
  await runScannerCli(["hosts"]);
}
