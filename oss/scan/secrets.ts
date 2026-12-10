#!/usr/bin/env bun
/**
 * Secret scanner.
 *
 * Rules:
 *   private-key-block      PEM or OpenSSH private key header, minisign secret key
 *   token:<kind>           known credential shapes (source host tokens, cloud keys, API keys, JWT)
 *   bearer-token           `Bearer <opaque value>`
 *   db-url-credentials     database URL with an inline password
 *   generic-assignment     high-entropy literal assigned to a name containing key/secret/token/password
 *   high-entropy-literal   any opaque token of 32+ base64 or base64url characters with mixed case,
 *                          digits and high Shannon entropy, whatever name it is assigned to (an
 *                          integrity hash such as `sha512-...`, plain hex digests and minisign public
 *                          key lines are not secrets)
 *   env-literal            a value of a secret-looking key from the source repository's env files,
 *                          found as a literal (values come in through ScanInputs.secretLiterals)
 *
 * There is no allowlist for this scanner. A finding is fixed in the source.
 */
import { type Finding, type ScanInputs, type ScanTree, maskValue, shannonEntropy } from "./tree";

const SCANNER = "secrets";

const PRIVATE_KEY_RES = [/-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----/, /untrusted comment: (?:minisign|rsign) encrypted secret key/i];

const TOKEN_RULES: { kind: string; re: RegExp }[] = [
  { kind: "source-host-token", re: /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b/g },
  { kind: "source-host-pat", re: /\bgithub_pat_[A-Za-z0-9_]{40,}\b/g },
  { kind: "cloud-access-key-id", re: /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/g },
  { kind: "cloud-api-key", re: /\bAIza[0-9A-Za-z_-]{35}\b/g },
  { kind: "chat-workspace-token", re: /\bxox[abprs]-[A-Za-z0-9-]{10,}\b/g },
  { kind: "api-secret-key", re: /\bsk-(?:[a-z]{2,6}-)?[A-Za-z0-9_-]{24,}\b/g },
  { kind: "model-hub-token", re: /\bhf_[A-Za-z0-9]{30,}\b/g },
  { kind: "live-processor-key", re: /\b[rs]k_live_[A-Za-z0-9]{16,}\b/g },
  { kind: "jwt", re: /\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}/g },
  { kind: "service-account-key", re: /"private_key_id"\s*:\s*"[0-9a-f]{16,}"/g },
];

const BEARER_RE = /\bBearer\s+([A-Za-z0-9._~+\/-]{24,}=*)/g;
const DB_URL_RE = /\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|rediss?|amqps?):\/\/([^\s:@\/"'`]+):([^\s@\/"'`]+)@/g;
const DB_PLACEHOLDER_PASSWORDS = new Set(["password", "pass", "pw", "secret", "changeme", "example", "xxx", "xxxx"]);
const ASSIGN_RE = /([A-Za-z0-9_.-]*(?:key|secret|token|passw(?:or)?d|credential)[A-Za-z0-9_]*)["']?\s*[:=]\s*["'`]([^"'`\s]{20,})["'`]/gi;

const ENTROPY_TOKEN_RE = /(?<![A-Za-z0-9+\/_-])[A-Za-z0-9+\/_-]{32,}={0,2}(?![A-Za-z0-9+\/_-])/g;
/** Subresource-integrity and digest prefixes: the value after them is a hash of public content. */
const DIGEST_PREFIX_RE = /(?:sha(?:1|256|384|512)|md5|blake2b?)[-:]$/i;
const DIGEST_TOKEN_RE = /^(?:sha(?:1|256|384|512)|md5|blake2b?)-/i;
export const HIGH_ENTROPY_MIN_LENGTH = 32;
export const HIGH_ENTROPY_MIN_BITS = 4.3;

/**
 * True when the token at `at` sits in the host or path of a URL (scheme, colon, two slashes): a repository
 * path or a pinned commit. Not for user info (`user:pass@`), a query string or a fragment, where credentials go.
 */
export function inUrlPath(line: string, at: number): boolean {
  let start = at;
  while (start > 0 && !/[\s"'`(<>\[\]]/.test(line[start - 1]!)) start--;
  const before = line.slice(start, at);
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(line.slice(start)) && !/[?#@]/.test(before);
}

/** Share of the token (hex digest segments removed) that sits in word-like letter runs. */
export function wordShare(value: string): number {
  const rest = value.split(/[\/_.-]/).filter((seg) => !(seg.length >= 7 && /^[0-9a-f]+$/i.test(seg))).join("");
  if (!rest.length) return 1;
  let inWords = 0;
  for (const m of rest.matchAll(/[A-Z]?[a-z]{3,}|[A-Z]{3,}(?![a-z])/g)) inWords += m[0].length;
  return inWords / rest.length;
}

/** True for a token that has the shape of a random credential rather than a word, a path or a digest. */
export function isHighEntropyToken(token: string): boolean {
  const value = token.replace(/=+$/, "");
  if (value.length < HIGH_ENTROPY_MIN_LENGTH) return false;
  if (/^[0-9a-f]+$/i.test(value)) return false; // hex digests and commit ids
  if (!/[a-z]/.test(value) || !/[A-Z]/.test(value) || !/[0-9]/.test(value)) return false;
  // Identifiers and paths are made of words (camelCase, SNAKE_CASE, path segments); hex segments in
  // them are commit ids. A random token has few runs of three or more letters of one case.
  if (wordShare(value) >= 0.65) return false;
  // Names built from four or more short parts (model files such as Name-V1-14B-Q4_K_M, repository
  // paths). A random base64url token looks like this about 0.5% of the time.
  const parts = value.split(/[\/_.-]/).filter(Boolean);
  if (parts.length >= 4 && parts.every((p) => p.length <= 12)) return false;
  // A character-set literal (a few ascending runs, such as A-Z a-z 0-9) is an alphabet, not a value.
  // A random token of this length has about one descent every other character.
  let descents = 0;
  for (let i = 1; i < value.length; i++) if (value.charCodeAt(i) < value.charCodeAt(i - 1)) descents++;
  if (descents <= 4) return false;
  return shannonEntropy(value) >= HIGH_ENTROPY_MIN_BITS;
}

/**
 * A minisign public key line: "RW" plus base64 of exactly 42 bytes starting with the algorithm id
 * "Ed" (2 bytes algorithm, 8 bytes key id, 32 bytes Ed25519 public key). Public by design (it is
 * embedded so installed builds can verify releases); a minisign secret key is a different, longer
 * encoding and is still caught by private-key-block and this rule.
 */
export function isMinisignPublicKey(token: string): boolean {
  if (!/^RW[A-Za-z0-9+\/]{54}$/.test(token)) return false;
  const raw = Buffer.from(token, "base64");
  return raw.length === 42 && raw[0] === 0x45 && raw[1] === 0x64;
}

function looksOpaque(value: string): boolean {
  if (!/[0-9]/.test(value) || !/[A-Za-z]/.test(value)) return false;
  if (/[${}<>]/.test(value)) return false;
  // Words joined by separators, paths and URLs are names, not credentials.
  if (/^[A-Za-z]+(?:[_.:\/-][A-Za-z0-9]+)*$/.test(value) && shannonEntropy(value) < 4.2) return false;
  if (/^[a-z]+:\/\//i.test(value) || value.includes("/") && value.includes(".")) return false;
  return shannonEntropy(value) >= 3.5;
}

export function scanSecrets(tree: ScanTree, inputs: ScanInputs): Finding[] {
  const out: Finding[] = [];
  const literals = [...new Set(inputs.secretLiterals.filter((v) => v.length >= 8))];
  for (const file of tree.files) {
    const lines = tree.lines(file);
    if (lines) {
      for (let i = 0; i < lines.length; i++) {
        const text = lines[i]!;
        const add = (rule: string, value: string) => out.push({ scanner: SCANNER, rule, file: file.path, line: i + 1, detail: maskValue(value) });
        for (const re of PRIVATE_KEY_RES) if (re.test(text)) add("private-key-block", "");
        for (const t of TOKEN_RULES) {
          t.re.lastIndex = 0;
          let m: RegExpExecArray | null;
          while ((m = t.re.exec(text))) add(`token:${t.kind}`, m[0]);
        }
        BEARER_RE.lastIndex = 0;
        let m: RegExpExecArray | null;
        while ((m = BEARER_RE.exec(text))) if (/[0-9]/.test(m[1]!) && shannonEntropy(m[1]!) >= 3.2) add("bearer-token", m[1]!);
        DB_URL_RE.lastIndex = 0;
        while ((m = DB_URL_RE.exec(text))) {
          const pw = m[2]!;
          if (/[${}<>*]/.test(pw) || DB_PLACEHOLDER_PASSWORDS.has(pw.toLowerCase())) continue;
          add("db-url-credentials", pw);
        }
        ASSIGN_RE.lastIndex = 0;
        while ((m = ASSIGN_RE.exec(text))) {
          if (/pub(?:lic)?/i.test(m[1]!)) continue;
          if (looksOpaque(m[2]!)) add("generic-assignment", m[2]!);
        }
        ENTROPY_TOKEN_RE.lastIndex = 0;
        while ((m = ENTROPY_TOKEN_RE.exec(text))) {
          if (DIGEST_PREFIX_RE.test(text.slice(Math.max(0, m.index - 8), m.index)) || DIGEST_TOKEN_RE.test(m[0])) continue;
          if (inUrlPath(text, m.index)) continue;
          if (isMinisignPublicKey(m[0])) continue;
          if (isHighEntropyToken(m[0])) add("high-entropy-literal", m[0]);
        }
      }
    }
    if (literals.length) {
      // Literal env values are matched against the raw bytes, so binaries are covered too.
      const raw = tree.bytes(file).toString("latin1");
      for (const value of literals) {
        const at = raw.indexOf(value);
        if (at < 0) continue;
        let line = 1;
        for (let i = 0; i < at; i++) if (raw.charCodeAt(i) === 10) line++;
        out.push({ scanner: SCANNER, rule: "env-literal", file: file.path, line, detail: maskValue(value) });
      }
    }
  }
  return out;
}

if (import.meta.main) {
  const { runScannerCli } = await import("./cli");
  await runScannerCli(["secrets"]);
}
