/**
 * Licence audit: a package with no licence file fails, except a development-only package that
 * declares one licence from the short allowlist. That case is recorded, not hidden.
 * The vendored licence texts, the llama.cpp notice and the Bun component list are checked below.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  BUN_NOTICES,
  DEV_TEXT_OPTIONAL_LICENSES,
  LLAMA_LICENSE,
  LLAMA_VENDORED_NOTICES,
  auditLicenseTexts,
  checkRuntimeTarballNotices,
  collectDependencyTree,
  declaredComponents,
  licenseTextOptional,
  licensesDir,
  noticeFile,
  noticesBundleSource,
  readLlamaLicense,
  renderEmbeddedNotices,
  renderNotices,
  renderSbom,
} from "./licenses";

const work = mkdtempSync(join(realpathSync(tmpdir()), "oss-licenses-"));
afterAll(() => rmSync(work, { recursive: true, force: true }));

function pkg(root: string, name: string, manifest: Record<string, unknown>, licenseText?: string): void {
  const dir = join(root, "node_modules", name);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "package.json"), JSON.stringify({ name, version: "1.0.0", ...manifest }));
  if (licenseText !== undefined) writeFileSync(join(dir, "LICENSE"), licenseText);
}

function tree(name: string): string {
  const root = join(work, name);
  mkdirSync(root, { recursive: true });
  return root;
}

describe("licence text of development-only packages", () => {
  test("a dev package with an allowlisted SPDX licence and no licence file passes and is recorded", () => {
    const root = tree("dev-ok");
    pkg(root, "types-only", { license: "MIT" });
    pkg(root, "with-text", { license: "ISC" }, "ISC text");
    const manifest = { name: "app", version: "0.0.1", devDependencies: { "types-only": "1.0.0", "with-text": "1.0.0" } };
    const { packages, findings } = collectDependencyTree(manifest, [root]);
    expect(findings).toEqual([]);
    const notices = renderNotices(packages, []);
    expect(notices).toContain("- types-only 1.0.0 (MIT; license_text: missing, the package ships no licence file)");
    expect(notices).toContain("- with-text 1.0.0 (ISC)");
    const sbom = JSON.parse(renderSbom(manifest, packages, [])) as { components: { name: string; scope: string; hashes?: unknown; properties?: { name: string; value: string }[] }[] };
    const missing = sbom.components.find((c) => c.name === "types-only")!;
    expect(missing.scope).toBe("excluded");
    expect(missing.properties).toEqual([{ name: "license_text", value: "missing" }]);
    expect(missing.hashes).toBeUndefined();
    const present = sbom.components.find((c) => c.name === "with-text")!;
    expect(present.properties).toBeUndefined();
    expect(present.hashes).toBeDefined();
  });

  test("a runtime package with no licence file still fails", () => {
    const root = tree("runtime-missing");
    pkg(root, "lib", { license: "MIT" });
    const { findings } = collectDependencyTree({ dependencies: { lib: "1.0.0" } }, [root]);
    expect(findings.map((f) => `${f.rule} ${f.pkg}`)).toEqual(["license-text-missing lib@1.0.0"]);
  });

  test("a package reached from both a dev and a runtime dependency counts as runtime", () => {
    const root = tree("promoted");
    pkg(root, "shared-lib", { license: "MIT" });
    pkg(root, "dev-tool", { license: "MIT", dependencies: { "shared-lib": "1.0.0" } }, "MIT text");
    const { findings } = collectDependencyTree({ dependencies: { "shared-lib": "1.0.0" }, devDependencies: { "dev-tool": "1.0.0" } }, [root]);
    expect(findings.map((f) => `${f.rule} ${f.pkg}`)).toEqual(["license-text-missing shared-lib@1.0.0"]);
  });

  test("the exception needs one licence from the short list: no expression, no other licence, no missing licence", () => {
    const root = tree("dev-bad");
    pkg(root, "expr", { license: "MIT OR Apache-2.0" });
    pkg(root, "mpl", { license: "MPL-2.0" });
    pkg(root, "none", {});
    pkg(root, "gpl", { license: "GPL-3.0-only" });
    const { findings } = collectDependencyTree({ devDependencies: { expr: "1.0.0", mpl: "1.0.0", none: "1.0.0", gpl: "1.0.0" } }, [root]);
    expect(findings.map((f) => `${f.rule} ${f.pkg}`).sort()).toEqual([
      "license-missing none@1.0.0",
      "license-not-allowed gpl@1.0.0",
      "license-text-missing expr@1.0.0",
      "license-text-missing gpl@1.0.0",
      "license-text-missing mpl@1.0.0",
      "license-text-missing none@1.0.0",
    ]);
    expect([...DEV_TEXT_OPTIONAL_LICENSES].sort()).toEqual(["Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MIT"]);
    expect(licenseTextOptional({ scope: "runtime", license: "MIT", licenseText: null })).toBe(false);
    expect(licenseTextOptional({ scope: "dev", license: "MIT", licenseText: null })).toBe(true);
  });
});

describe("vendored licence texts, llama.cpp notice and Bun components", () => {
  const ROOT = join(import.meta.dir, "..");

  test("every file in LICENSES/ is listed with its sha256 and source, and every cited file is listed", () => {
    const { entries, problems } = auditLicenseTexts(licensesDir(ROOT));
    expect(problems).toEqual([]);
    expect(entries.length).toBeGreaterThan(30);
    expect(entries.find((e) => e.file === LLAMA_LICENSE.file)?.sha256).toBe(LLAMA_LICENSE.sha256);
  });

  test("a changed, missing or unlisted licence file fails the audit", () => {
    const dir = join(work, "licenses-copy");
    cpSync(licensesDir(ROOT), dir, { recursive: true });
    writeFileSync(join(dir, "zstd-LICENSE.txt"), "edited\n");
    rmSync(join(dir, "brotli-LICENSE.txt"));
    writeFileSync(join(dir, "stray.txt"), "x\n");
    const problems = auditLicenseTexts(dir).problems.join("\n");
    expect(problems).toContain("LICENSES/zstd-LICENSE.txt does not match its listed sha256");
    expect(problems).toContain("LICENSES/brotli-LICENSE.txt is listed but missing");
    expect(problems).toContain("LICENSES/stray.txt is not listed");
  });

  test("the llama.cpp notice is the upstream LICENSE verbatim, and NOTICE carries its copyright line", async () => {
    const llama = readLlamaLicense(ROOT);
    expect(llama.problems).toEqual([]);
    expect(llama.copyright).toBe("Copyright (c) 2023-2026 The ggml authors");
    const { components, problems } = await declaredComponents(ROOT);
    expect(problems).toEqual([]);
    const notices = renderNotices([], components);
    const llamaComponents = components.filter((c) => c.name.startsWith("llama.cpp"));
    expect(llamaComponents.length).toBeGreaterThan(0);
    for (const c of llamaComponents) expect(c.notice).toBe(llama.text!);
    expect(notices).toContain(llama.text!.trimEnd());
    expect(notices).not.toContain("Copyright (c) The ggml authors");
    expect(readFileSync(noticeFile(ROOT)!, "utf8")).toContain(llama.copyright!);
  });

  test("every LICENSE inside a committed runtime tarball equals the vendored upstream file", () => {
    const res = checkRuntimeTarballNotices(ROOT);
    expect(res.problems).toEqual([]);
    expect(res.tarballs.filter((t) => t.license === "differs")).toEqual([]);
  });

  test("a runtime tarball with another LICENSE or other vendored notices fails; one without notices warns, and fails when notices are required", () => {
    const root = join(work, "tarballs");
    cpSync(licensesDir(ROOT), join(root, "LICENSES"), { recursive: true });
    const rt = join(root, "apps/agent/llama-runtime");
    const license = readLlamaLicense(ROOT).text!;
    const vendored = readFileSync(join(licensesDir(ROOT), LLAMA_VENDORED_NOTICES.file), "utf8");
    const cases = [
      ["llama-good", license, vendored],
      ["llama-bad", "MIT License\n\nCopyright (c) someone else\n", vendored],
      ["llama-oldnotices", license, "Third-party notices\n\nan older list\n"],
      ["llama-bare", null, null],
    ] as const;
    for (const [name, lic, notices] of cases) {
      const top = join(root, "stage", name);
      mkdirSync(top, { recursive: true });
      writeFileSync(join(top, "llama-server"), "bin\n");
      if (lic !== null && notices !== null) for (const [f, body] of [["LICENSE", lic], ["THIRD_PARTY_NOTICES", notices], ["MANTHAN-PATCHES.txt", "p\n"]]) writeFileSync(join(top, f), body);
      mkdirSync(rt, { recursive: true });
      expect(spawnSync("tar", ["-czf", join(rt, `${name}.tar.gz`), "-C", join(root, "stage"), name]).status).toBe(0);
    }
    writeFileSync(join(rt, "manifest.json"), JSON.stringify({ runtimes: Object.fromEntries(cases.map(([name]) => [name, { asset: `${name}.tar.gz` }])) }));
    const soft = checkRuntimeTarballNotices(root);
    expect(soft.tarballs.map((t) => `${t.asset}:${t.license}:${t.vendoredNotices ?? "-"}`)).toEqual([
      "llama-bad.tar.gz:differs:match",
      "llama-bare.tar.gz:absent:-",
      "llama-good.tar.gz:match:match",
      "llama-oldnotices.tar.gz:match:differs",
    ]);
    expect(soft.problems).toEqual([
      "llama-bad.tar.gz: its LICENSE differs from LICENSES/llama.cpp-LICENSE.txt",
      `llama-oldnotices.tar.gz: its THIRD_PARTY_NOTICES differs from LICENSES/${LLAMA_VENDORED_NOTICES.file} (copy the archive's file there and list it in LICENSES/README.md)`,
    ]);
    expect(soft.warnings.join("\n")).toContain("llama-bare.tar.gz: carries no LICENSE, THIRD_PARTY_NOTICES, MANTHAN-PATCHES.txt");
    const strict = checkRuntimeTarballNotices(root, { requireNotices: true });
    expect(strict.problems.length).toBe(3);
  });

  test("the vendored llama.cpp notices are listed, cited by every llama.cpp component, and embedded", async () => {
    const { entries } = auditLicenseTexts(licensesDir(ROOT));
    expect(entries.find((e) => e.file === LLAMA_VENDORED_NOTICES.file)?.sha256).toBe("f414a7cfdb708ebb696b33c46a62a093270b50bd35098cfdf387f490570f68ba");
    const { components } = await declaredComponents(ROOT);
    const llama = components.filter((c) => c.name.startsWith("llama.cpp"));
    for (const c of llama) expect(c.section).toContain(`LICENSES/${LLAMA_VENDORED_NOTICES.file}`);
    const embedded = renderEmbeddedNotices("# n\n", licensesDir(ROOT));
    expect(embedded).toContain(`==== LICENSES/${LLAMA_VENDORED_NOTICES.file}`);
    expect(embedded).toContain("cpp-httplib (vendor/cpp-httplib/LICENSE)");
  });

  test("the Bun section names both LGPL components with the licence Bun states and cites every licence file", async () => {
    const { components } = await declaredComponents(ROOT);
    const bun = components.find((c) => c.name.startsWith("Bun"))!;
    expect(bun.version).toContain(BUN_NOTICES.version);
    expect(bun.license).toContain("LGPL-2.0 (JavaScriptCore/WebKit");
    expect(bun.license).toContain("LGPL-2.1 (TinyCC)");
    const notices = renderNotices([], components);
    expect(notices).toContain("oven-sh/WebKit 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b");
    expect(notices).toContain("oven-sh/tinycc 12882eee073cfe5c7621bcfadf679e1372d4537b");
    for (const c of [...BUN_NOTICES.lgpl, ...BUN_NOTICES.linked]) for (const f of c.files) expect(notices).toContain(`LICENSES/${f}`);
    expect(notices).not.toContain("LGPL-2.1 for JavaScriptCore");
  });

  test("another Bun version in package.json is a problem until the component list is re-read", async () => {
    const { problems } = await declaredComponents(ROOT, { engines: { bun: "1.3.15" } });
    expect(problems.join("\n")).toContain("package.json pins Bun 1.3.15, but the Bun component notices were prepared for 1.3.14");
  });

  test("the embedded notices carry the notices document and every licence text, as a module", () => {
    const text = renderEmbeddedNotices("# Third-party notices\n", licensesDir(ROOT), [{ title: "extra", text: "extra body" }]);
    expect(text.startsWith("# Third-party notices")).toBe(true);
    expect(text).toContain(`==== LICENSES/${LLAMA_LICENSE.file}`);
    expect(text).toContain("GNU LIBRARY GENERAL PUBLIC LICENSE");
    expect(text).toContain("==== extra ====\n\nextra body");
    const src = noticesBundleSource(text);
    expect(src).toContain("export const EMBEDDED_NOTICES: string = ");
    const literal = src.slice(src.indexOf("= ") + 2, src.lastIndexOf(";"));
    expect(JSON.parse(literal)).toBe(text);
  });
});
