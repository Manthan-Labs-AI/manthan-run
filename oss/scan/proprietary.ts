#!/usr/bin/env bun
/**
 * Proprietary-content scanner: files and words that belong to the private platform.
 *
 * Path rules (line 0):
 *   path:private-area      control plane, console or hosted-gateway client directories
 *   path:env-file          any `.env*` file
 *   path:tls-material      certificates and key files
 *   path:private-docs      internal documents
 *   path:agent-rule-file   assistant rule files
 *   path:compiled          compiled Python and caches
 *   path:archive           tarballs, zips and model weights
 *   path:private-tooling   the private half of the publishing tools
 *   path:word:<term>       a path that contains a platform term
 *   path:denylist          a path or path pattern from the private denylist
 * Content rules:
 *   private-import         an import that reaches into a private directory
 *   word:<term>            a platform term in code, comments or docs
 *   private-doc-ref        a reference to an internal document
 *   agent-rule-ref         a reference to an assistant rule file
 *
 * False positives go into `oss/scan-allowlist.json`. Every entry needs a written reason.
 */
import { importRefs, SOURCE_EXT_RE } from "./imports";
import { type Finding, type ScanInputs, type ScanTree, globMatch, isAllowed } from "./tree";

const SCANNER = "proprietary";
/** The allowlist quotes the lines it excuses, so it is not scanned by this scanner. */
export const SCAN_ALLOWLIST_PATH = "oss/scan-allowlist.json";

const PRIVATE_AREAS = ["apps/api/", "apps/web/", "apps/workers/"];

const PATH_RULES: { rule: string; globs: string[] }[] = [
  { rule: "path:private-area", globs: PRIVATE_AREAS.map((p) => `${p}**`) },
  { rule: "path:env-file", globs: ["**/.env", "**/.env.*", "**/*.env"] },
  { rule: "path:tls-material", globs: ["ssl/**", "**/*.pem", "**/*.key", "**/*.p12", "**/*.pfx", "**/*.crt"] },
  { rule: "path:private-docs", globs: ["docs/manthan-*", "docs/manthan-*/**", "reports/**"] },
  { rule: "path:agent-rule-file", globs: ["**/CLAUDE.md", "**/AGENTS.md", ".cursor/**", "**/.cursor/**", ".claude/**", "**/.cursorrules", "**/*.mdc"] },
  { rule: "path:compiled", globs: ["**/*.pyc", "**/*.pyo", "**/__pycache__/**"] },
  { rule: "path:archive", globs: ["**/*.tar.gz", "**/*.tgz", "**/*.tar", "**/*.zip", "**/*.gguf", "**/*.safetensors", "**/*.whl"] },
  {
    rule: "path:private-tooling",
    globs: [
      "oss/denylist.private.json",
      "oss/overrides/**",
      "oss/public/**",
      "oss/PUBLISHING.md",
      "oss/manifest.json",
      "oss/manifest.ts",
      "oss/export.ts",
      "oss/verify.ts",
      "oss/closure.ts",
      "oss/boundary.test.ts",
    ],
  },
];

/** Platform terms. Payment-provider and supplier names are private and come from the denylist. */
const WORDS = ["billing", "wallet", "payment", "refund", "invoice", "lease", "supplier", "pricing", "founder"];

function wordRegExp(word: string): RegExp {
  const cap = word[0]!.toUpperCase() + word.slice(1);
  // Word start, or a camelCase boundary. "release" does not contain the term "lease".
  return new RegExp(`(?:(?<![A-Za-z])(?:${word}|${cap}|${word.toUpperCase()})|(?<=[a-z0-9])${cap})(?:s|es|d|ed)?(?![a-z])`, "g");
}

const WORD_RES = WORDS.map((w) => ({ word: w, re: wordRegExp(w) }));
const PRIVATE_IMPORT_RE = /(?:^|\/)apps\/(?:api|web|workers)(?:\/|$)|^@infer-pool\//;
const PRIVATE_DOC_RE = /docs\/manthan-[a-z0-9]/;
const AGENT_RULE_RE = /\.cursor\/rules|\bCLAUDE\.md\b|\bAGENTS\.md\b|\.mdc\b/;

export function scanProprietary(tree: ScanTree, inputs: ScanInputs): Finding[] {
  const raw: { f: Finding; text: string | null }[] = [];
  const deny = inputs.denylist;
  const importRoots = [...new Set([...PRIVATE_AREAS, ...deny.importRoots])];
  for (const file of tree.files) {
    const p = file.path;
    const lowerPath = p.toLowerCase();
    const addPath = (rule: string, detail: string) => raw.push({ f: { scanner: SCANNER, rule, file: p, line: 0, detail }, text: null });
    for (const r of PATH_RULES) if (r.globs.some((g) => globMatch(g, p))) addPath(r.rule, "path is not publishable");
    for (const root of importRoots) if (p.startsWith(root) && !PRIVATE_AREAS.includes(root)) addPath("path:private-area", "path is under a private directory");
    for (const w of WORD_RES) {
      w.re.lastIndex = 0;
      if (w.re.test(p)) addPath(`path:word:${w.word}`, "path contains a platform term");
    }
    if (deny.paths.some((d) => (d.endsWith("/") ? p.startsWith(d) : p === d)) || deny.pathPatterns.some((d) => lowerPath.includes(d.toLowerCase()))) {
      addPath("path:denylist", "path is on the private denylist");
    }
    if (p === SCAN_ALLOWLIST_PATH) continue;
    const lines = tree.lines(file);
    if (!lines) continue;
    const add = (rule: string, line: number, detail: string) => raw.push({ f: { scanner: SCANNER, rule, file: p, line, detail }, text: lines[line - 1] ?? null });
    if (SOURCE_EXT_RE.test(p)) {
      for (const ref of importRefs(lines.join("\n"))) {
        const spec = ref.specifier;
        const resolved = spec.startsWith(".") ? normalizeJoin(p, spec) : spec;
        if (PRIVATE_IMPORT_RE.test(spec) || importRoots.some((root) => resolved.startsWith(root))) add("private-import", ref.line, "import reaches a private directory");
      }
    }
    for (let i = 0; i < lines.length; i++) {
      const text = lines[i]!;
      for (const w of WORD_RES) {
        w.re.lastIndex = 0;
        if (w.re.test(text)) add(`word:${w.word}`, i + 1, `term "${w.word}"`);
      }
      if (PRIVATE_DOC_RE.test(text)) add("private-doc-ref", i + 1, "reference to an internal document");
      if (AGENT_RULE_RE.test(text)) add("agent-rule-ref", i + 1, "reference to an assistant rule file");
    }
  }
  return raw.filter(({ f, text }) => !isAllowed(inputs.allowlist, f, text)).map(({ f }) => f);
}

/** Repo-relative target of a relative specifier, without touching the file system. */
function normalizeJoin(fromFile: string, spec: string): string {
  const parts = fromFile.split("/").slice(0, -1);
  for (const seg of spec.split("/")) {
    if (seg === "." || seg === "") continue;
    if (seg === "..") parts.pop();
    else parts.push(seg);
  }
  return parts.join("/");
}

if (import.meta.main) {
  const { runScannerCli } = await import("./cli");
  await runScannerCli(["proprietary"]);
}
