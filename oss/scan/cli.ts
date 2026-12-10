/**
 * Runs scanners over a directory and prints `file:line rule detail`. Exit code 1 on any finding.
 * The output never contains a matched secret, identifier or denylist term.
 */
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { scanBuildMetadata } from "./buildmeta";
import { scanHosts } from "./hosts";
import { scanIdentity } from "./identity";
import { loadScanInputs } from "./inputs";
import { SCAN_ALLOWLIST_PATH, scanProprietary } from "./proprietary";
import { scanSecrets } from "./secrets";
import { type Finding, type ScanInputs, ScanTree, validateAllowlist } from "./tree";

export type ScannerName = "secrets" | "identity" | "hosts" | "proprietary" | "build-metadata";

export const SCANNERS: Record<ScannerName, (tree: ScanTree, inputs: ScanInputs) => Finding[]> = {
  secrets: scanSecrets,
  identity: scanIdentity,
  hosts: scanHosts,
  proprietary: scanProprietary,
  "build-metadata": scanBuildMetadata,
};

export const ALL_SCANNERS = Object.keys(SCANNERS) as ScannerName[];

export function sortFindings(findings: Finding[]): Finding[] {
  return [...findings].sort((a, b) => a.scanner.localeCompare(b.scanner) || a.rule.localeCompare(b.rule) || a.file.localeCompare(b.file) || a.line - b.line);
}

/** Runs the named scanners over `dir`. Pure apart from reading the tree. */
export function scanDirectory(dir: string, inputs: ScanInputs, names: ScannerName[] = ALL_SCANNERS): Finding[] {
  const tree = new ScanTree(dir);
  const findings: Finding[] = validateAllowlist(inputs.allowlist, SCAN_ALLOWLIST_PATH);
  for (const name of names) findings.push(...SCANNERS[name](tree, inputs));
  for (const f of tree.files) if (f.symlink) findings.push({ scanner: "tree", rule: "symlink", file: f.path, line: 0, detail: "symbolic links are not publishable" });
  return sortFindings(findings);
}

export function summarize(findings: Finding[]): { rule: string; count: number; files: number }[] {
  const by = new Map<string, { count: number; files: Set<string> }>();
  for (const f of findings) {
    const key = `${f.scanner}/${f.rule}`;
    const e = by.get(key) ?? { count: 0, files: new Set<string>() };
    e.count++;
    e.files.add(f.file);
    by.set(key, e);
  }
  return [...by.entries()].map(([rule, e]) => ({ rule, count: e.count, files: e.files.size })).sort((a, b) => a.rule.localeCompare(b.rule));
}

export async function runScannerCli(names: ScannerName[]): Promise<void> {
  const argv = process.argv.slice(2);
  let dir: string | null = null;
  let report: string | null = null;
  let quiet = false;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]!;
    if (a === "--report") report = argv[++i] ?? null;
    else if (a === "--summary") quiet = true;
    else if (a === "--help" || a === "-h") {
      console.log("usage: bun oss/scan.ts <dir> [--summary] [--report <file.json>]");
      return;
    } else if (!a.startsWith("--")) dir = a;
  }
  if (!dir) {
    console.error("usage: bun oss/scan.ts <dir> [--summary] [--report <file.json>]");
    process.exit(2);
  }
  const root = resolve(dir);
  if (!existsSync(root)) {
    console.error(`scan: directory not found: ${dir}`);
    process.exit(2);
  }
  const inputs = loadScanInputs();
  for (const w of inputs.warnings) console.error(`scan: ${w}`);
  const findings = scanDirectory(root, inputs, names);
  if (!quiet) for (const f of findings) console.log(`${f.file}:${f.line} ${f.scanner}/${f.rule} ${f.detail}`);
  const summary = summarize(findings);
  for (const s of summary) console.error(`  ${String(s.count).padStart(5)}  ${s.rule}  (${s.files} file${s.files === 1 ? "" : "s"})`);
  if (report) {
    const abs = resolve(report);
    mkdirSync(dirname(abs), { recursive: true });
    writeFileSync(abs, `${JSON.stringify({ scanners: names, warnings: inputs.warnings, summary, findings }, null, 2)}\n`);
    console.error(`scan: report written to ${report}`);
  }
  console.error(findings.length ? `scan: FAILED, ${findings.length} finding(s) across ${names.join(", ")}` : `scan: clean (${names.join(", ")})`);
  if (findings.length) process.exit(1);
}
