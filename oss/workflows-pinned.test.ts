/**
 * Supply-chain rules for the GitHub Actions workflows of the public repository.
 *
 * - Every `uses:` names a full 40-character commit SHA, followed by a `# <tag>` comment.
 * - Every workflow starts with no token permissions (`permissions: {}` or `contents: read` at the
 *   top level); a job asks for what it needs.
 * - No workflow runs on `pull_request_target` or `workflow_run` (both run with a privileged token
 *   in the context of code a contributor controls).
 *
 * In the monorepo the workflows live in oss/public/.github/workflows; in the public tree they are
 * at .github/workflows. The test runs in both.
 */
import { describe, expect, test } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const monorepoDir = join(import.meta.dir, "public", ".github", "workflows");
const WORKFLOW_DIR = existsSync(monorepoDir) ? monorepoDir : join(import.meta.dir, "..", ".github", "workflows");

const USES_RE = /^\s*(?:-\s+)?uses:\s*(\S+)(.*)$/;
const PINNED_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_./-]+)?@[0-9a-f]{40}$/;
const TAG_COMMENT_RE = /^\s+#\s+v\d+(?:\.\d+){0,2}\s*$/;

export type PinFinding = { file: string; line: number; problem: string };

/** Findings for one workflow file's text. Exported for the planted-violation tests below. */
export function workflowFindings(file: string, text: string): PinFinding[] {
  const out: PinFinding[] = [];
  const lines = text.split("\n");
  lines.forEach((l, i) => {
    const m = USES_RE.exec(l);
    if (!m) return;
    const ref = m[1]!.replace(/^["']|["']$/g, "");
    if (ref.startsWith("./")) out.push({ file, line: i + 1, problem: "local action: code from the repository would run with the job's token" });
    else if (ref.startsWith("docker://")) {
      if (!/@sha256:[0-9a-f]{64}$/.test(ref)) out.push({ file, line: i + 1, problem: "docker action not pinned to a sha256 digest" });
    } else if (!PINNED_RE.test(ref)) out.push({ file, line: i + 1, problem: `not pinned to a 40-character commit SHA: ${ref}` });
    else if (!TAG_COMMENT_RE.test(m[2] ?? "")) out.push({ file, line: i + 1, problem: "pinned SHA has no trailing `# vX.Y.Z` tag comment" });
  });
  const top = /^permissions:[ \t]*(.*)$/m.exec(text);
  if (!top) out.push({ file, line: 0, problem: "no top-level permissions: the default token permissions would apply" });
  else {
    const inline = top[1]!.trim();
    const idx = lines.findIndex((l) => /^permissions:/.test(l));
    const block: string[] = [];
    for (let j = idx + 1; j < lines.length && /^\s+\S/.test(lines[j]!); j++) block.push(lines[j]!.trim());
    const ok = inline === "{}" || inline === "{ contents: read }" || (inline === "" && block.length === 1 && /^contents:\s*read$/.test(block[0]!));
    if (!ok) out.push({ file, line: idx + 1, problem: "top-level permissions must be {} or contents: read" });
  }
  if (/^\s*pull_request_target\s*:/m.test(text) || /^on:\s*\[?[^\n]*\bpull_request_target\b/m.test(text)) out.push({ file, line: 0, problem: "pull_request_target trigger" });
  if (/^\s*workflow_run\s*:/m.test(text)) out.push({ file, line: 0, problem: "workflow_run trigger" });
  return out;
}

const files = existsSync(WORKFLOW_DIR) ? readdirSync(WORKFLOW_DIR).filter((f) => /\.ya?ml$/.test(f)).sort() : [];

describe("public workflows", () => {
  test("the workflow folder exists and holds workflows", () => {
    expect(files.length).toBeGreaterThan(0);
  });

  for (const f of files) {
    test(`${f}: every action pinned to a commit SHA, least-privilege token, no privileged PR trigger`, () => {
      expect(workflowFindings(f, readFileSync(join(WORKFLOW_DIR, f), "utf8"))).toEqual([]);
    });
  }

  test("dependabot keeps the action pins current", () => {
    const dependabot = join(WORKFLOW_DIR, "..", "dependabot.yml");
    expect(existsSync(dependabot)).toBe(true);
    expect(readFileSync(dependabot, "utf8")).toMatch(/package-ecosystem:\s*github-actions/);
  });
});

describe("planted violations are caught", () => {
  const head = "name: x\non:\n  pull_request:\npermissions: {}\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n";
  const sha = "0123456789abcdef0123456789abcdef01234567";
  const findings = (steps: string, header = head) => workflowFindings("planted.yml", header + steps).map((f) => f.problem);

  test("a pinned action with a tag comment passes", () => {
    expect(findings(`      - uses: actions/checkout@${sha} # v4.4.0\n      - uses: github/codeql-action/init@${sha} # v3.39.5\n`)).toEqual([]);
  });
  test("a tag, a branch, a short SHA, a placeholder and a missing comment fail", () => {
    expect(findings("      - uses: actions/checkout@v4\n")).toHaveLength(1);
    expect(findings("      - uses: actions/checkout@main\n")).toHaveLength(1);
    expect(findings("      - uses: actions/checkout@0123456\n")).toHaveLength(1);
    expect(findings("      - uses: actions/checkout@TODO_PIN_FULL_SHA # pin: actions/checkout@v4\n")).toHaveLength(1);
    expect(findings(`      - uses: actions/checkout@${sha}\n`)[0]).toMatch(/tag comment/);
  });
  test("local and unpinned docker actions fail", () => {
    expect(findings("      - uses: ./.github/actions/x\n")[0]).toMatch(/local action/);
    expect(findings(`      - uses: ${["docker", "//alpine:3"].join(":")}\n`)[0]).toMatch(/digest/);
  });
  test("write-all, missing top-level permissions and pull_request_target fail", () => {
    expect(findings("", head.replace("permissions: {}", "permissions: write-all"))[0]).toMatch(/top-level permissions/);
    expect(findings("", head.replace("permissions: {}\n", ""))[0]).toMatch(/no top-level permissions/);
    expect(findings("", head.replace("pull_request:", "pull_request_target:"))).toContain("pull_request_target trigger");
  });
  test("top-level contents: read is accepted, contents: write is not", () => {
    expect(findings("", head.replace("permissions: {}", "permissions:\n  contents: read"))).toEqual([]);
    expect(findings("", head.replace("permissions: {}", "permissions:\n  contents: write"))[0]).toMatch(/top-level permissions/);
  });
});
