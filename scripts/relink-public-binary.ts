#!/usr/bin/env bun
/**
 * Rebuild the `manthan` binary on top of a Bun runtime executable of your choice (docs/legal/RELINKING.md).
 *
 *   bun scripts/relink-public-binary.ts --runtime /path/to/bun [--outfile dist/manthan-relinked]
 *       [--runtime-sha256 <hex>] [--version <x.y.z>] [--allow-other-bun-version] [--no-smoke]
 *
 * `bun build --compile` copies a Bun runtime executable and appends the application bundle to it.
 * `--compile-executable-path=<file>` (Bun 1.3.6 and later) names that runtime instead of the Bun that
 * runs the build. This script:
 *
 *   1. checks the runtime: a regular, executable Mach-O or ELF file, optional sha256 match, and the
 *      version it reports equal to `engines.bun` in package.json (unless --allow-other-bun-version);
 *   2. builds with the flags and defines of scripts/build-manthan-public.ts (imported, not copied),
 *      plus --compile-executable-path, then runs scripts/check-no-test-seams.ts when present;
 *   3. runs smoke checks with an empty temporary HOME: --version, --help, licenses, models, doctor
 *      must exit 0, and `BUN_BE_BUN=1 <binary> --revision` must print the runtime's own revision,
 *      which shows that the runtime you gave is the one inside the output.
 *
 * It prints one JSON summary on stdout. No network: the compile uses the given runtime and never
 * downloads one. The output carries Bun's ad hoc signature, not the project's release signature.
 */
import { spawnSync } from "node:child_process";
import { accessSync, constants, existsSync, mkdirSync, mkdtempSync, openSync, readFileSync, readSync, closeSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";

export const SMOKE_COMMANDS = ["--version", "--help", "licenses", "models", "doctor"] as const;

export class RelinkError extends Error {}

const MACHO_MAGICS = new Set(["cffaedfe", "feedfacf", "cafebabe", "bebafeca"]);
const ELF_MAGIC = "7f454c46";

/** Checks the runtime file itself. Returns its sha256. Throws RelinkError on a bad input. */
export function checkRuntimeFile(path: string, expectedSha256?: string): { sha256: string; format: "mach-o" | "elf"; bytes: number } {
  if (!existsSync(path)) throw new RelinkError(`runtime ${path} does not exist`);
  const st = statSync(path);
  if (!st.isFile()) throw new RelinkError(`runtime ${path} is not a regular file`);
  try {
    accessSync(path, constants.X_OK);
  } catch {
    throw new RelinkError(`runtime ${path} is not executable (chmod +x it)`);
  }
  const fd = openSync(path, "r");
  const head = Buffer.alloc(4);
  try {
    readSync(fd, head, 0, 4, 0);
  } finally {
    closeSync(fd);
  }
  const magic = head.toString("hex");
  const format = MACHO_MAGICS.has(magic) ? "mach-o" : magic === ELF_MAGIC ? "elf" : null;
  if (!format) throw new RelinkError(`runtime ${path} is not a Mach-O or ELF executable (magic ${magic})`);
  const sha256 = new Bun.CryptoHasher("sha256").update(readFileSync(path)).digest("hex");
  if (expectedSha256 !== undefined && sha256 !== expectedSha256.toLowerCase()) {
    throw new RelinkError(`runtime ${path} has sha256 ${sha256}, expected ${expectedSha256}`);
  }
  return { sha256, format, bytes: st.size };
}

function run(cmd: string, args: string[], opts: { cwd?: string; env?: Record<string, string | undefined>; timeoutMs?: number } = {}) {
  const r = spawnSync(cmd, args, { cwd: opts.cwd, env: opts.env as NodeJS.ProcessEnv | undefined, encoding: "utf8", timeout: opts.timeoutMs ?? 120_000, maxBuffer: 64 * 1024 * 1024 });
  return { status: r.status, stdout: String(r.stdout ?? ""), stderr: String(r.stderr ?? ""), error: r.error };
}

/** Version and revision the runtime reports (`bun --version`, `bun --revision`). */
export function runtimeIdentity(path: string): { version: string; revision: string } {
  const env = { PATH: process.env.PATH, HOME: process.env.HOME };
  const v = run(path, ["--version"], { env, timeoutMs: 30_000 });
  const r = run(path, ["--revision"], { env, timeoutMs: 30_000 });
  const version = v.stdout.trim();
  const revision = r.stdout.trim();
  if (v.status !== 0 || !/^\d+\.\d+\.\d+/.test(version)) throw new RelinkError(`runtime ${path} --version failed: ${(v.stderr || v.stdout || String(v.error)).trim()}`);
  if (r.status !== 0 || !revision.startsWith(version)) throw new RelinkError(`runtime ${path} --revision failed: ${(r.stderr || r.stdout || String(r.error)).trim()}`);
  return { version, revision };
}

/** `--compile-executable-path` exists from Bun 1.3.6 (the bundler side). */
export function bundlerSupportsExecutablePath(version: string): boolean {
  const m = /^(\d+)\.(\d+)\.(\d+)/.exec(version);
  if (!m) return false;
  const [a, b, c] = [Number(m[1]), Number(m[2]), Number(m[3])];
  return a > 1 || (a === 1 && (b > 3 || (b === 3 && c >= 6)));
}

export interface RelinkOptions {
  root: string;
  runtime: string;
  outfile: string;
  runtimeSha256?: string;
  version?: string;
  allowOtherBunVersion?: boolean;
  smoke?: boolean;
  /** Bun used as the bundler. Defaults to the Bun running this script. */
  bundler?: string;
}

export interface RelinkSummary {
  runtime: { path: string; sha256: string; bytes: number; format: string; version: string; revision: string };
  bundler: { path: string; version: string };
  output: { path: string; sha256: string; bytes: number; signature: string | null };
  seamCheck: "passed" | "skipped (scripts/check-no-test-seams.ts not present)";
  smoke: { command: string; status: number | null; firstLine: string }[] | "skipped";
  embeddedRevision: string | null;
}

function git(root: string, args: string[]): string | null {
  const r = run("git", ["-C", root, ...args], { timeoutMs: 30_000 });
  return r.status === 0 ? r.stdout.trim() : null;
}

export async function relink(opts: RelinkOptions): Promise<RelinkSummary> {
  const root = resolve(opts.root);
  for (const f of ["package.json", "scripts/manthan-node.ts", "scripts/build-manthan-public.ts"]) {
    if (!existsSync(join(root, f))) throw new RelinkError(`${root} is not a manthan-run checkout: ${f} is missing`);
  }
  const bundler = opts.bundler ?? process.execPath;
  const bundlerVersion = bundler === process.execPath ? Bun.version : runtimeIdentity(bundler).version;
  if (!bundlerSupportsExecutablePath(bundlerVersion)) throw new RelinkError(`the Bun that builds (${bundlerVersion}) has no --compile-executable-path; use Bun 1.3.6 or later`);

  const runtimePath = resolve(opts.runtime);
  const file = checkRuntimeFile(runtimePath, opts.runtimeSha256);
  const id = runtimeIdentity(runtimePath);
  const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8")) as { version?: string; engines?: { bun?: string } };
  const pinned = pkg.engines?.bun;
  if (pinned && id.version !== pinned && !opts.allowOtherBunVersion) {
    throw new RelinkError(`runtime reports Bun ${id.version}, package.json pins ${pinned}; pass --allow-other-bun-version to build anyway`);
  }

  const build = (await import(join(root, "scripts/build-manthan-public.ts"))) as {
    PUBLIC_COMPILE_SAFETY_FLAGS: string[];
    publicBuildDefines: (o: { version: string; epoch: number; commit: string }) => string[];
  };
  const version = opts.version ?? String(pkg.version ?? "");
  const epochText = (process.env.SOURCE_DATE_EPOCH ?? "").trim() || git(root, ["log", "-1", "--format=%ct"]) || "";
  if (!/^\d{10}$/.test(epochText)) throw new RelinkError("SOURCE_DATE_EPOCH is not set and there is no commit to take the time from");
  const commit = git(root, ["rev-parse", "--short=12", "HEAD"]) ?? "unknown";
  let defines: string[];
  try {
    defines = build.publicBuildDefines({ version, epoch: Number(epochText), commit });
  } catch (e) {
    throw new RelinkError(e instanceof Error ? e.message : String(e));
  }

  const outfile = resolve(root, opts.outfile);
  mkdirSync(dirname(outfile), { recursive: true });
  const args = ["build", "scripts/manthan-node.ts", "--compile", `--compile-executable-path=${runtimePath}`, ...build.PUBLIC_COMPILE_SAFETY_FLAGS, ...defines, `--outfile=${outfile}`];
  const b = run(bundler, args, { cwd: root, timeoutMs: 600_000 });
  if (b.status !== 0 || !existsSync(outfile)) throw new RelinkError(`bun build failed (exit ${b.status}): ${(b.stderr || b.stdout).trim()}`);

  let seamCheck: RelinkSummary["seamCheck"] = "skipped (scripts/check-no-test-seams.ts not present)";
  if (existsSync(join(root, "scripts/check-no-test-seams.ts"))) {
    const c = run(bundler, ["scripts/check-no-test-seams.ts", outfile], { cwd: root });
    if (c.status !== 0) throw new RelinkError(`check-no-test-seams refused ${outfile}: ${(c.stderr || c.stdout).trim()}`);
    seamCheck = "passed";
  }

  let signature: string | null = null;
  if (process.platform === "darwin") {
    const s = run("codesign", ["-dv", outfile], { timeoutMs: 30_000 });
    signature = /Signature=(\S+)/.exec(s.stderr)?.[1] ?? (s.stderr.includes("not signed") ? "none" : null);
  }

  let smoke: RelinkSummary["smoke"] = "skipped";
  let embeddedRevision: string | null = null;
  if (opts.smoke !== false) {
    const home = mkdtempSync(join(tmpdir(), "manthan-relink-home-"));
    try {
      const env = { HOME: home, PATH: process.env.PATH, TMPDIR: process.env.TMPDIR };
      smoke = [];
      for (const command of SMOKE_COMMANDS) {
        const r = run(outfile, [command], { env, timeoutMs: 120_000 });
        smoke.push({ command, status: r.status, firstLine: (r.stdout || r.stderr).split("\n")[0]!.slice(0, 200) });
        if (r.status !== 0) throw new RelinkError(`smoke check \`manthan ${command}\` exited ${r.status}: ${(r.stderr || r.stdout).trim().slice(0, 500)}`);
        if (command === "--version" && !r.stdout.startsWith("manthan ")) throw new RelinkError(`smoke check \`manthan --version\` printed: ${r.stdout.trim()}`);
      }
      const rev = run(outfile, ["--revision"], { env: { ...env, BUN_BE_BUN: "1" }, timeoutMs: 30_000 });
      embeddedRevision = rev.stdout.trim() || null;
      if (embeddedRevision !== id.revision) {
        throw new RelinkError(`the output reports runtime revision ${embeddedRevision ?? "(none)"}, expected ${id.revision} from ${runtimePath}`);
      }
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  }

  const out = readFileSync(outfile);
  return {
    runtime: { path: runtimePath, sha256: file.sha256, bytes: file.bytes, format: file.format, version: id.version, revision: id.revision },
    bundler: { path: bundler, version: bundlerVersion },
    output: { path: outfile, sha256: new Bun.CryptoHasher("sha256").update(out).digest("hex"), bytes: out.length, signature },
    seamCheck,
    smoke,
    embeddedRevision,
  };
}

export function parseArgs(argv: string[]): RelinkOptions {
  const value = (name: string): string | undefined => {
    const i = argv.indexOf(name);
    if (i < 0) return undefined;
    const v = argv[i + 1];
    if (v === undefined || v.startsWith("--")) throw new RelinkError(`${name} needs a value`);
    return v;
  };
  const known = new Set(["--runtime", "--outfile", "--runtime-sha256", "--version", "--root", "--allow-other-bun-version", "--no-smoke"]);
  for (const a of argv) if (a.startsWith("--") && !known.has(a)) throw new RelinkError(`unknown option ${a}`);
  const runtime = value("--runtime");
  if (!runtime) throw new RelinkError("--runtime <path to a Bun executable> is required");
  return {
    root: value("--root") ?? resolve(import.meta.dir, ".."),
    runtime,
    outfile: value("--outfile") ?? "dist/manthan-relinked",
    runtimeSha256: value("--runtime-sha256"),
    version: value("--version"),
    allowOtherBunVersion: argv.includes("--allow-other-bun-version"),
    smoke: !argv.includes("--no-smoke"),
  };
}

if (import.meta.main) {
  try {
    const summary = await relink(parseArgs(process.argv.slice(2)));
    console.log(JSON.stringify(summary, null, 2));
  } catch (e) {
    console.error(`[relink] ${e instanceof Error ? e.message : String(e)}`);
    process.exit(1);
  }
}
