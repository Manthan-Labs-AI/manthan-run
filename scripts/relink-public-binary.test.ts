/**
 * Relinking against another Bun runtime (docs/legal/RELINKING.md). Builds a small stand-in
 * application with the real compile flags and defines of scripts/build-manthan-public.ts, using
 * the local Bun executable as the runtime given to --compile-executable-path. No network.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { RelinkError, SMOKE_COMMANDS, bundlerSupportsExecutablePath, checkRuntimeFile, parseArgs, relink, runtimeIdentity } from "./relink-public-binary";

const work = mkdtempSync(join(realpathSync(tmpdir()), "relink-test-"));
const savedEpoch = process.env.SOURCE_DATE_EPOCH;
afterAll(() => {
  rmSync(work, { recursive: true, force: true });
  if (savedEpoch === undefined) delete process.env.SOURCE_DATE_EPOCH;
  else process.env.SOURCE_DATE_EPOCH = savedEpoch;
});

// The real build script: next to this file in the public tree, under scripts/ at the monorepo root.
const BUILD_SCRIPT = [join(import.meta.dir, "build-manthan-public.ts"), join(import.meta.dir, "../../../scripts/build-manthan-public.ts")].find((p) => existsSync(p))!;
const SCRIPT = join(import.meta.dir, "relink-public-binary.ts");

const APP = `declare const MANTHAN_VERSION: string;
declare const MANTHAN_DISTRIBUTION: string;
const cmd = process.argv[2];
if (cmd === "--version") console.log(\`manthan \${MANTHAN_VERSION} channel=\${MANTHAN_DISTRIBUTION} kind=\${process.env.MANTHAN_BUILD_KIND}\`);
else if (cmd === "--help") console.log("usage: manthan <command>");
else if (cmd === "licenses") console.log("JavaScriptCore LGPL-2.0, TinyCC LGPL-2.1");
else if (cmd === "models" || cmd === "doctor") console.log(JSON.stringify({ cmd, home: process.env.HOME }));
else process.exit(2);
`;

function fixture(name: string, bunPin = Bun.version): string {
  const root = join(work, name);
  mkdirSync(join(root, "scripts"), { recursive: true });
  writeFileSync(join(root, "package.json"), JSON.stringify({ name: "manthan-run", version: "1.2.3", engines: { bun: bunPin } }));
  writeFileSync(join(root, "scripts/manthan-node.ts"), APP);
  writeFileSync(join(root, "scripts/build-manthan-public.ts"), `export * from ${JSON.stringify(BUILD_SCRIPT)};\n`);
  return root;
}

const ENV_EPOCH = "1796601600";

describe("relink against a given Bun runtime", () => {
  test("builds with --compile-executable-path, passes the smoke checks, and the output embeds that runtime", async () => {
    process.env.SOURCE_DATE_EPOCH = ENV_EPOCH;
    const root = fixture("ok");
    const summary = await relink({ root, runtime: process.execPath, outfile: "dist/manthan-relinked" });
    expect(summary.runtime.version).toBe(Bun.version);
    expect(summary.runtime.revision).toBe(runtimeIdentity(process.execPath).revision);
    expect(summary.runtime.revision.startsWith(`${Bun.version}+`)).toBe(true);
    expect(summary.embeddedRevision).toBe(summary.runtime.revision);
    expect(summary.smoke).not.toBe("skipped");
    expect((summary.smoke as { command: string; status: number | null }[]).map((s) => `${s.command}:${s.status}`)).toEqual(SMOKE_COMMANDS.map((c) => `${c}:0`));
    const version = (summary.smoke as { command: string; firstLine: string }[]).find((s) => s.command === "--version")!.firstLine;
    expect(version).toBe("manthan 1.2.3 channel=public kind=release");
    expect(summary.output.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(summary.output.bytes).toBeGreaterThan(summary.runtime.bytes);
    expect(summary.seamCheck).toBe("skipped (scripts/check-no-test-seams.ts not present)");
  }, 120_000);

  test("the command line runs end to end and prints a JSON summary", () => {
    const root = fixture("cli");
    const r = spawnSync(process.execPath, [SCRIPT, "--root", root, "--runtime", process.execPath, "--outfile", "out/m"], { encoding: "utf8", env: { ...process.env, SOURCE_DATE_EPOCH: ENV_EPOCH } });
    expect(r.status).toBe(0);
    const summary = JSON.parse(r.stdout) as { output: { path: string }; embeddedRevision: string };
    expect(summary.output.path).toBe(join(root, "out/m"));
    expect(existsSync(summary.output.path)).toBe(true);
    expect(summary.embeddedRevision.startsWith(Bun.version)).toBe(true);
  }, 120_000);

  test("a runtime whose version differs from engines.bun is refused unless allowed", async () => {
    process.env.SOURCE_DATE_EPOCH = ENV_EPOCH;
    const root = fixture("pin", "0.0.1");
    await expect(relink({ root, runtime: process.execPath, outfile: "d/m", smoke: false })).rejects.toThrow(`runtime reports Bun ${Bun.version}, package.json pins 0.0.1`);
    const summary = await relink({ root, runtime: process.execPath, outfile: "d/m", smoke: false, allowOtherBunVersion: true });
    expect(summary.smoke).toBe("skipped");
    expect(existsSync(join(root, "d/m"))).toBe(true);
  }, 120_000);

  test("bad runtime inputs are refused before anything is built", () => {
    const missing = join(work, "nope");
    expect(() => checkRuntimeFile(missing)).toThrow("does not exist");
    const notExec = join(work, "not-exec");
    copyFileSync(process.execPath, notExec);
    chmodSync(notExec, 0o644);
    expect(() => checkRuntimeFile(notExec)).toThrow("is not executable");
    const script = join(work, "script.sh");
    writeFileSync(script, "#!/bin/sh\necho 1.3.14\n");
    chmodSync(script, 0o755);
    expect(() => checkRuntimeFile(script)).toThrow("is not a Mach-O or ELF executable");
    expect(() => checkRuntimeFile(process.execPath, "0".repeat(64))).toThrow("expected " + "0".repeat(64));
    const ok = checkRuntimeFile(process.execPath);
    expect(checkRuntimeFile(process.execPath, ok.sha256.toUpperCase()).sha256).toBe(ok.sha256);
    expect(() => checkRuntimeFile(work)).toThrow("is not a regular file");
  });

  test("a folder that is not a manthan-run checkout is refused", async () => {
    const root = join(work, "empty");
    mkdirSync(root, { recursive: true });
    await expect(relink({ root, runtime: process.execPath, outfile: "x" })).rejects.toBeInstanceOf(RelinkError);
  });

  test("argument parsing and the bundler version gate", () => {
    expect(() => parseArgs([])).toThrow("--runtime <path to a Bun executable> is required");
    expect(() => parseArgs(["--runtime"])).toThrow("--runtime needs a value");
    expect(() => parseArgs(["--runtime", "/b", "--bogus"])).toThrow("unknown option --bogus");
    const o = parseArgs(["--runtime", "/b", "--no-smoke", "--allow-other-bun-version", "--runtime-sha256", "ab", "--version", "1.0.0"]);
    expect(o).toMatchObject({ runtime: "/b", smoke: false, allowOtherBunVersion: true, runtimeSha256: "ab", version: "1.0.0", outfile: "dist/manthan-relinked" });
    expect(bundlerSupportsExecutablePath("1.3.5")).toBe(false);
    expect(bundlerSupportsExecutablePath("1.3.6")).toBe(true);
    expect(bundlerSupportsExecutablePath("1.3.14")).toBe(true);
    expect(bundlerSupportsExecutablePath("1.4.0")).toBe(true);
    expect(bundlerSupportsExecutablePath("2.0.0")).toBe(true);
    expect(bundlerSupportsExecutablePath("1.2.21")).toBe(false);
  });
});
