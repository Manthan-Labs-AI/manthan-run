#!/usr/bin/env bun
/**
 * Licence audit, third-party notices and SBOM.
 *
 *   bun oss/licenses.ts                  audit the dependency tree of ./package.json
 *   bun oss/licenses.ts --root <dir>     audit another tree
 *   bun oss/licenses.ts --write          also rewrite THIRD_PARTY_NOTICES.md and sbom.cdx.json
 *   bun oss/licenses.ts --write-bundle <file>   write the notices module the release binary embeds
 *                                        (`manthan licenses` prints it; see scripts/manthan-notices.ts)
 *   bun oss/licenses.ts --require-runtime-notices   also fail when a committed llama runtime
 *                                        tarball carries no LICENSE, THIRD_PARTY_NOTICES or MANTHAN-PATCHES.txt
 *
 * The audit walks the installed dependency tree (node_modules, no network), reads each package's
 * declared licence and licence text, and fails on a licence outside the allowlist, a package with
 * no licence text, or a declared dependency that is not installed.
 *
 * One exception: a development-only package that ships no licence file passes when its
 * package.json declares exactly one licence from DEV_TEXT_OPTIONAL_LICENSES. It is not part of a
 * release artifact. The notices and the SBOM record that its licence text is missing. A runtime
 * package always needs the text.
 *
 * Declared components are things the release ships that no package manager knows about: the
 * llama.cpp engine (pins read from shared/llama-runtimes.ts) and the Bun runtime that
 * `bun build --compile` embeds (version read from package.json).
 *
 * Licence texts of those components live in LICENSES/ (oss/public/LICENSES in the monorepo), each
 * a verbatim upstream file whose source URL and sha256 are listed in LICENSES/README.md. The audit
 * fails when a listed file is missing or changed, or when the folder holds an unlisted file. The
 * llama.cpp notice is that upstream LICENSE file, reproduced byte for byte, never a template.
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

export const ALLOWED_LICENSES = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "ISC", "Unlicense", "PSF-2.0", "MPL-2.0"] as const;
/**
 * A development-only package may ship no licence file when it declares exactly one of these.
 * Narrower than ALLOWED_LICENSES on purpose, and never applied to an expression.
 */
export const DEV_TEXT_OPTIONAL_LICENSES = new Set(["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"]);
/** Allowed only when the package is redistributed unmodified. */
export const UNMODIFIED_ONLY = new Set(["MPL-2.0"]);

export type PackageManifest = {
  name?: string;
  version?: string;
  license?: string | { type?: string };
  licenses?: { type?: string }[];
  dependencies?: Record<string, string>;
  devDependencies?: Record<string, string>;
  optionalDependencies?: Record<string, string>;
  engines?: Record<string, string>;
};

export type PackageRecord = {
  name: string;
  version: string;
  license: string | null;
  licenseFile: string | null;
  licenseText: string | null;
  noticeText: string | null;
  scope: "runtime" | "dev";
  dir: string;
};

export type DeclaredComponent = {
  name: string;
  version: string;
  license: string;
  source: string;
  /** Licence or notice text, rendered verbatim in a code block. */
  notice: string;
  /** Markdown rendered after the notice (component tables). */
  section?: string;
};

export type LicenseFinding = { rule: "license-not-allowed" | "license-missing" | "license-text-missing" | "dependency-not-installed"; pkg: string; detail: string };

function readManifest(dir: string): PackageManifest | null {
  const f = join(dir, "package.json");
  return existsSync(f) ? (JSON.parse(readFileSync(f, "utf8")) as PackageManifest) : null;
}

function declaredLicense(m: PackageManifest): string | null {
  if (typeof m.license === "string" && m.license.trim()) return m.license.trim();
  if (m.license && typeof m.license === "object" && typeof m.license.type === "string") return m.license.type;
  const many = (m.licenses ?? []).map((l) => l.type).filter((t): t is string => typeof t === "string");
  return many.length ? many.join(" OR ") : null;
}

/** True when an SPDX expression can be satisfied with allowed licences only. */
export function licenseAllowed(expr: string): boolean {
  const allowed = new Set<string>(ALLOWED_LICENSES);
  const clean = expr.replace(/[()]/g, " ").trim();
  if (!clean) return false;
  return clean.split(/\s+OR\s+/i).some((branch) => {
    const parts = branch.split(/\s+AND\s+/i).map((p) => p.trim()).filter(Boolean);
    return parts.length > 0 && parts.every((p) => allowed.has(p));
  });
}

/** True when a missing licence text is recorded instead of failing the audit. */
export function licenseTextOptional(p: Pick<PackageRecord, "scope" | "license" | "licenseText">): boolean {
  return p.scope === "dev" && !p.licenseText && typeof p.license === "string" && DEV_TEXT_OPTIONAL_LICENSES.has(p.license);
}

function findText(dir: string, re: RegExp): { file: string; text: string } | null {
  for (const name of readdirSync(dir).sort()) {
    if (re.test(name)) return { file: name, text: readFileSync(join(dir, name), "utf8") };
  }
  return null;
}

/** Node resolution on real paths: works for hoisted and for isolated (symlinked store) layouts. */
function resolvePackageDir(name: string, fromDir: string): string | null {
  let dir = fromDir;
  for (;;) {
    const candidate = join(dir, "node_modules", name);
    if (existsSync(join(candidate, "package.json"))) return realpathSync(candidate);
    const parent = dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

export type TreeResult = { packages: PackageRecord[]; findings: LicenseFinding[] };

/**
 * Walks the dependency tree of `manifest`. `searchRoots` are directories that contain a
 * `node_modules` folder for the top-level packages, tried in order.
 */
export function collectDependencyTree(manifest: PackageManifest, searchRoots: string[]): TreeResult {
  const findings: LicenseFinding[] = [];
  const byDir = new Map<string, PackageRecord>();
  const visit = (name: string, fromDirs: string[], scope: "runtime" | "dev", requiredBy: string, optional: boolean) => {
    let dir: string | null = null;
    for (const from of fromDirs) {
      dir = resolvePackageDir(name, from);
      if (dir) break;
    }
    if (!dir) {
      if (!optional) findings.push({ rule: "dependency-not-installed", pkg: name, detail: `required by ${requiredBy}` });
      return;
    }
    const known = byDir.get(dir);
    if (known) {
      if (scope === "runtime" && known.scope === "dev") {
        known.scope = "runtime";
        const m = readManifest(dir);
        for (const dep of Object.keys(m?.dependencies ?? {}).sort()) visit(dep, [dir], "runtime", known.name, false);
      }
      return;
    }
    const m = readManifest(dir) ?? {};
    const license = findText(dir, /^(LICEN[SC]E|COPYING|UNLICEN[SC]E)(\.|-|$)/i);
    const notice = findText(dir, /^NOTICE(\.|$)/i);
    const rec: PackageRecord = {
      name: m.name ?? name,
      version: m.version ?? "0.0.0",
      license: declaredLicense(m),
      licenseFile: license?.file ?? null,
      licenseText: license?.text ?? null,
      noticeText: notice?.text ?? null,
      scope,
      dir,
    };
    byDir.set(dir, rec);
    for (const dep of Object.keys(m.dependencies ?? {}).sort()) visit(dep, [dir], scope, rec.name, false);
    for (const dep of Object.keys(m.optionalDependencies ?? {}).sort()) visit(dep, [dir], scope, rec.name, true);
  };
  for (const dep of Object.keys(manifest.dependencies ?? {}).sort()) visit(dep, searchRoots, "runtime", "package.json", false);
  for (const dep of Object.keys(manifest.devDependencies ?? {}).sort()) visit(dep, searchRoots, "dev", "package.json", false);
  const packages = [...byDir.values()].sort((a, b) => a.name.localeCompare(b.name) || a.version.localeCompare(b.version));
  for (const p of packages) {
    const id = `${p.name}@${p.version}`;
    if (!p.license) findings.push({ rule: "license-missing", pkg: id, detail: "package.json declares no licence" });
    else if (!licenseAllowed(p.license)) findings.push({ rule: "license-not-allowed", pkg: id, detail: p.license });
    if (!p.licenseText && !licenseTextOptional(p)) findings.push({ rule: "license-text-missing", pkg: id, detail: "no LICENSE, LICENCE, COPYING or UNLICENSE file in the package" });
  }
  return { packages, findings };
}

type LlamaRuntimeSpec = { id: string; build: string; upstreamTag: string; commit: string; patches: string[] };

/** llama.cpp pins and the Bun version, read from the tree itself. */
export async function declaredComponents(
  root: string,
  manifest?: PackageManifest,
  /** Tree whose shared/llama-runtimes.ts holds the pins (the export passes the written public tree, overrides applied). */
  pinsRoot: string = root,
): Promise<{ components: DeclaredComponent[]; problems: string[] }> {
  const components: DeclaredComponent[] = [];
  const problems: string[] = [];
  const pinsFile = join(pinsRoot, "shared/llama-runtimes.ts");
  const llama = readLlamaLicense(root);
  problems.push(...llama.problems);
  if (existsSync(pinsFile)) {
    const mod = (await import(pinsFile)) as { LLAMA_RUNTIMES?: Record<string, LlamaRuntimeSpec> };
    for (const spec of Object.values(mod.LLAMA_RUNTIMES ?? {}).sort((a, b) => a.id.localeCompare(b.id))) {
      if (!LLAMA_LICENSE.verifiedCommits.some((c) => c.startsWith(spec.commit))) {
        problems.push(`llama.cpp runtime ${spec.id} pins commit ${spec.commit}, but LICENSES/${LLAMA_LICENSE.file} was compared only at ${LLAMA_LICENSE.verifiedCommits.map((c) => c.slice(0, 7)).join(", ")}: compare the upstream LICENSE at the new commit and update LLAMA_LICENSE`);
      }
      components.push({
        name: `llama.cpp (runtime ${spec.id})`,
        version: `${spec.upstreamTag} (commit ${spec.commit}), build ${spec.build}, patches: ${spec.patches.length ? spec.patches.join(", ") : "none"}`,
        license: "MIT",
        source: "https://github.com/ggml-org/llama.cpp",
        notice: llama.text ?? `(LICENSES/${LLAMA_LICENSE.file} is missing)`,
        section: `Third-party code that llama.cpp vendors (cpp-httplib, nlohmann/json, stb_image, miniaudio, subprocess.h, base64.hpp, SHA-1, sha256, rotate-bits, xxHash, llamafile sgemm, YaRN): notices in LICENSES/${LLAMA_VENDORED_NOTICES.file}, the same file as THIRD_PARTY_NOTICES inside the runtime archive.`,
      });
    }
  } else problems.push("shared/llama-runtimes.ts not found: llama.cpp pins are not declared");
  const bun = (manifest ?? readManifest(root))?.engines?.bun;
  if (bun) {
    components.push(bunComponent(bun));
    if (bun !== BUN_NOTICES.version) problems.push(`package.json pins Bun ${bun}, but the Bun component notices were prepared for ${BUN_NOTICES.version}: re-read Bun's LICENSE.md and scripts/build/deps at the new tag, then update BUN_NOTICES and LICENSES/`);
  } else problems.push("package.json has no engines.bun: the Bun version is not declared");
  problems.push(...auditLicenseTexts(licensesDir(root)).problems);
  const notice = noticeFile(root);
  if (notice && llama.copyright && !readFileSync(notice, "utf8").includes(llama.copyright)) problems.push(`NOTICE does not carry the llama.cpp copyright line "${llama.copyright}" from LICENSES/${LLAMA_LICENSE.file}`);
  const template = join(root, "apps/agent/chat-templates/devstral-small-2507.jinja");
  if (existsSync(template)) {
    components.push({
      name: "Devstral chat template (apps/agent/chat-templates/devstral-small-2507.jinja)",
      version: "as committed",
      license: "Apache-2.0",
      source: "apps/agent/chat-templates/devstral-small-2507.jinja",
      notice: "Copyright 2025-present the Unsloth team. Licensed under the Apache License, Version 2.0. The file keeps its original header. See LICENSE for the licence text.",
    });
  }
  return { components, problems };
}

export function renderNotices(packages: PackageRecord[], components: DeclaredComponent[]): string {
  const runtime = packages.filter((p) => p.scope === "runtime");
  const out: string[] = [];
  out.push("# Third-party notices", "");
  out.push("Generated by `oss/licenses.ts`. Do not edit by hand.", "");
  out.push("This file lists the third-party software that a release of this project contains or builds on,");
  out.push("with the licence of each. Model weights are not part of a release. They are downloaded by the");
  out.push("user from the model host, under the licence of each model (see docs/guides/hardware-and-models.md).", "");
  out.push("## Declared components", "");
  for (const c of components) {
    out.push(`### ${c.name}`, "", `- Version: ${c.version}`, `- Licence: ${c.license}`, `- Source: ${c.source}`, "", "```", c.notice.trimEnd(), "```", "");
    if (c.section) out.push(c.section.trimEnd(), "");
  }
  out.push("## Runtime packages", "");
  if (!runtime.length) out.push("None. The runtime has no third-party package dependencies.", "");
  for (const p of runtime) {
    out.push(`### ${p.name} ${p.version}`, "", `- Licence: ${p.license ?? "not declared"}${p.license && [...UNMODIFIED_ONLY].some((l) => p.license!.includes(l)) ? " (redistributed unmodified)" : ""}`, "");
    if (p.licenseText) out.push("```", p.licenseText.trimEnd(), "```", "");
    if (p.noticeText) out.push("NOTICE:", "", "```", p.noticeText.trimEnd(), "```", "");
  }
  const dev = packages.filter((p) => p.scope === "dev");
  out.push("## Development-only packages", "", "Used to build and test. Not part of a release artifact.", "");
  if (!dev.length) out.push("None.", "");
  for (const p of dev) out.push(`- ${p.name} ${p.version} (${p.license ?? "not declared"}${p.licenseText ? "" : "; license_text: missing, the package ships no licence file"})`);
  if (dev.length) out.push("");
  return `${out.join("\n").replace(/[ \t]+$/gm, "").trimEnd()}\n`;
}

/** CycloneDX 1.5 JSON. Deterministic: no timestamp, serial number derived from the content. */
export function renderSbom(root: PackageManifest, packages: PackageRecord[], components: DeclaredComponent[]): string {
  const comps = [
    ...components.map((c) => ({
      type: c.name.startsWith("Bun") ? "platform" : "library",
      name: c.name,
      version: c.version,
      scope: "required",
      licenses: [{ license: { name: c.license } }],
      externalReferences: c.source.startsWith("http") ? [{ type: "vcs", url: c.source }] : undefined,
    })),
    ...packages.map((p) => ({
      type: "library",
      "bom-ref": `pkg:npm/${p.name.replace("@", "%40")}@${p.version}`,
      name: p.name,
      version: p.version,
      scope: p.scope === "runtime" ? "required" : "excluded",
      purl: `pkg:npm/${p.name.replace("@", "%40")}@${p.version}`,
      licenses: p.license ? [{ expression: p.license }] : [],
      hashes: p.licenseText ? [{ alg: "SHA-256", content: createHash("sha256").update(p.licenseText).digest("hex") }] : undefined,
      properties: p.licenseText ? undefined : [{ name: "license_text", value: "missing" }],
    })),
  ];
  const body = {
    bomFormat: "CycloneDX",
    specVersion: "1.5",
    version: 1,
    metadata: {
      component: { type: "application", name: root.name ?? "unknown", version: root.version ?? "0.0.0", licenses: typeof root.license === "string" ? [{ expression: root.license }] : [] },
      tools: [{ name: "oss/licenses.ts" }],
    },
    components: comps,
  };
  const digest = createHash("sha256").update(JSON.stringify(body)).digest("hex");
  const serialNumber = `urn:uuid:${digest.slice(0, 8)}-${digest.slice(8, 12)}-5${digest.slice(13, 16)}-8${digest.slice(17, 20)}-${digest.slice(20, 32)}`;
  return `${JSON.stringify({ bomFormat: body.bomFormat, specVersion: body.specVersion, serialNumber, version: body.version, metadata: body.metadata, components: body.components }, null, 2)}\n`;
}

export type LicenseReport = { packages: PackageRecord[]; findings: LicenseFinding[]; components: DeclaredComponent[]; problems: string[]; notices: string; sbom: string };

export async function licenseReport(opts: { root: string; manifest?: PackageManifest; searchRoots?: string[]; pinsRoot?: string }): Promise<LicenseReport> {
  const manifest = opts.manifest ?? readManifest(opts.root);
  if (!manifest) throw new Error(`no package.json in ${opts.root}`);
  const { packages, findings } = collectDependencyTree(manifest, opts.searchRoots ?? [opts.root]);
  const { components, problems } = await declaredComponents(opts.root, manifest, opts.pinsRoot);
  return { packages, findings, components, problems, notices: renderNotices(packages, components), sbom: renderSbom(manifest, packages, components) };
}

/** Where the verbatim licence texts live: LICENSES/ in the public tree, oss/public/LICENSES in the monorepo. */
export function licensesDir(root: string): string {
  const pub = join(root, "LICENSES");
  return existsSync(join(pub, "README.md")) ? pub : join(root, "oss", "public", "LICENSES");
}

/** NOTICE of the public tree (oss/public/NOTICE in the monorepo), or null. */
export function noticeFile(root: string): string | null {
  for (const f of [join(root, "NOTICE"), join(root, "oss", "public", "NOTICE")]) if (existsSync(f)) return f;
  return null;
}

/**
 * The upstream llama.cpp LICENSE, vendored as LICENSES/llama.cpp-LICENSE.txt (source URL and sha256
 * in LICENSES/README.md). Byte-identical at every commit below (compared 2026-12-07). A new pin
 * fails the audit until its upstream LICENSE has been compared and its commit added here.
 */
export const LLAMA_LICENSE = {
  file: "llama.cpp-LICENSE.txt",
  sha256: "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
  sourceUrl: "https://github.com/ggml-org/llama.cpp/blob/7fe450e19305b828c199d602c23a8337aaa1f03b/LICENSE",
  // 1715275 (v1.1.0, the public build's llama-latest): the LICENSE inside the runtime archive built
  // from that commit is byte-identical (sha256 above), compared 2026-12-07.
  verifiedCommits: ["7fe450e19305b828c199d602c23a8337aaa1f03b", "b1b770d90d94cad9e9ea5b993bdbc383a522fb28", "171527522610996f5f0acf12334e185156ca8f44"],
} as const;

/** Reads the vendored llama.cpp LICENSE and its copyright line (taken from the text, never typed in). */
export function readLlamaLicense(root: string): { text: string | null; copyright: string | null; problems: string[] } {
  const f = join(licensesDir(root), LLAMA_LICENSE.file);
  if (!existsSync(f)) return { text: null, copyright: null, problems: [`LICENSES/${LLAMA_LICENSE.file} is missing: the llama.cpp notice cannot be reproduced`] };
  const buf = readFileSync(f);
  const problems: string[] = [];
  if (createHash("sha256").update(buf).digest("hex") !== LLAMA_LICENSE.sha256) problems.push(`LICENSES/${LLAMA_LICENSE.file} differs from the upstream LICENSE (sha256 ${LLAMA_LICENSE.sha256})`);
  const text = buf.toString("utf8");
  const copyright = text.split("\n").find((l) => /^Copyright\b/.test(l.trim()))?.trim() ?? null;
  if (!copyright) problems.push(`LICENSES/${LLAMA_LICENSE.file} has no copyright line`);
  return { text, copyright, problems };
}

/**
 * Notices of the code llama.cpp vendors, as the runtime builder (scripts/build-llama-runtime.ts,
 * scripts/build-llama-slot-ckpt.ts) writes them into THIRD_PARTY_NOTICES inside each runtime archive.
 * Vendored as LICENSES/llama.cpp-vendored-THIRD_PARTY_NOTICES.txt so the notices are readable without
 * unpacking the binary; every committed runtime archive must carry this exact file.
 */
export const LLAMA_VENDORED_NOTICES = { file: "llama.cpp-vendored-THIRD_PARTY_NOTICES.txt" } as const;

export type LicenseTextEntry = { file: string; sha256: string; source: string };

/** Parses the `| File | sha256 | Source URL |` table of LICENSES/README.md. */
export function parseLicenseIndex(text: string): LicenseTextEntry[] {
  const out: LicenseTextEntry[] = [];
  for (const line of text.split("\n")) {
    const m = /^\|\s*([^|\s]+)\s*\|\s*`([0-9a-f]{64})`\s*\|\s*(.+?)\s*\|\s*$/.exec(line);
    if (m) out.push({ file: m[1]!, sha256: m[2]!, source: m[3]! });
  }
  return out;
}

/** Every listed licence text exists with its sha256; no unlisted file; every file a notice cites is listed. */
export function auditLicenseTexts(dir: string): { entries: LicenseTextEntry[]; problems: string[] } {
  const problems: string[] = [];
  const index = join(dir, "README.md");
  if (!existsSync(index)) return { entries: [], problems: ["LICENSES/README.md is missing: the licence texts are not indexed"] };
  const entries = parseLicenseIndex(readFileSync(index, "utf8"));
  const listed = new Set<string>();
  for (const e of entries) {
    if (listed.has(e.file)) problems.push(`LICENSES/README.md lists ${e.file} twice`);
    listed.add(e.file);
    const f = join(dir, e.file);
    if (!existsSync(f)) problems.push(`LICENSES/${e.file} is listed but missing`);
    else if (createHash("sha256").update(readFileSync(f)).digest("hex") !== e.sha256) problems.push(`LICENSES/${e.file} does not match its listed sha256 (it must stay a verbatim upstream copy)`);
    if (!/^(https:\/\/|lines \d+-\d+ of https:\/\/)/.test(e.source)) problems.push(`LICENSES/README.md: ${e.file} has no source URL`);
  }
  for (const name of readdirSync(dir).sort()) if (name !== "README.md" && !listed.has(name)) problems.push(`LICENSES/${name} is not listed in LICENSES/README.md`);
  const cited = new Set<string>([LLAMA_LICENSE.file, LLAMA_VENDORED_NOTICES.file, ...BUN_NOTICES.lgpl.flatMap((c) => c.files), ...BUN_NOTICES.linked.flatMap((c) => c.files), ...BUN_NOTICES.mitText]);
  for (const f of [...cited].sort()) if (!listed.has(f)) problems.push(`the notices cite LICENSES/${f}, which LICENSES/README.md does not list`);
  return { entries, problems };
}

export type BunNoticeComponent = { name: string; pin: string; license: string; copyright: string; files: string[] };

/**
 * Components of the Bun runtime that a macOS arm64 `bun build --compile` binary contains. Pins from
 * oven-sh/bun `scripts/build/deps/*.ts` at the tag; licences as Bun's LICENSE.md states them and as
 * the upstream file at the pin shows. For legal review (docs/legal/).
 */
export const BUN_NOTICES = {
  version: "1.3.14",
  tag: "bun-v1.3.14",
  commit: "0d9b296af33f2b851fcbf4df3e9ec89751734ba4",
  /** Bun's LICENSE.md and the MIT text it refers to (Bun's file has no MIT text of its own). */
  mitText: ["bun-LICENSE.md", "SPDX-MIT.txt"],
  lgpl: [
    {
      name: "JavaScriptCore, WTF and WebCore files (Bun's fork of WebKit)",
      pin: "oven-sh/WebKit 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b (release tag autobuild-5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b)",
      license: "LGPL-2.0 as stated by Bun (\"Bun statically links JavaScriptCore (and WebKit) which is LGPL-2 licensed\"); the fork carries the LGPL-2.0 and LGPL-2.1 texts, and individual files are under LGPL-2.0, LGPL-2.1 or BSD-style terms per their headers",
      copyright: "Apple Inc. and the WebKit contributors (per-file headers)",
      files: ["JavaScriptCore-COPYING.LIB.txt", "WebKit-LICENSE-LGPL-2.txt", "WebKit-LICENSE-LGPL-2.1.txt", "WebKit-LICENSE-APPLE.txt"],
    },
    {
      name: "TinyCC (Bun's fork; C compiler behind bun:ffi)",
      pin: "oven-sh/tinycc 12882eee073cfe5c7621bcfadf679e1372d4537b",
      license: "LGPL-2.1",
      copyright: "Fabrice Bellard and the TinyCC contributors (per-file headers; RELICENSING lists the contributors who agreed to an MIT relicence, not all did)",
      files: ["tinycc-COPYING.txt", "tinycc-RELICENSING.txt"],
    },
  ] as BunNoticeComponent[],
  linked: [
    { name: "BoringSSL (Bun fork)", pin: "oven-sh/boringssl 0c5fce43b7ed5eb6001487ee48ac65766f5ddcd1", license: "Apache-2.0 (file at the pin; Bun: several licenses)", copyright: "no single copyright line in the licence file", files: ["boringssl-LICENSE.txt"] },
    { name: "Brotli", pin: "google/brotli v1.1.0", license: "MIT", copyright: "Copyright (c) 2009, 2010, 2013-2016 by the Brotli Authors.", files: ["brotli-LICENSE.txt"] },
    { name: "c-ares", pin: "c-ares/c-ares 3ac47ee46edd8ea40370222f91613fc16c434853", license: "MIT", copyright: "Copyright (c) 1998 Massachusetts Institute of Technology; Copyright (c) 2007 - 2023 Daniel Stenberg with many contributors", files: ["c-ares-LICENSE.md"] },
    { name: "HdrHistogram_c (built by Bun, not listed in Bun's LICENSE.md)", pin: "HdrHistogram/HdrHistogram_c be60a9987ee48d0abf0d7b6a175bad8d6c1585d1", license: "BSD-2-Clause or CC0-1.0 (see file)", copyright: "Gil Tene, Michael Barker, Matt Warren (see file)", files: ["hdrhistogram-LICENSE.txt"] },
    { name: "Highway", pin: "google/highway 2607d3b5b0113992fe84d3848859eae13b3b52c1", license: "Apache-2.0", copyright: "no copyright line in the licence file", files: ["highway-LICENSE.txt"] },
    { name: "libarchive", pin: "libarchive/libarchive ded82291ab41d5e355831b96b0e1ff49e24d8939", license: "BSD-2-Clause and others (see file)", copyright: "Tim Kientzle and the libarchive contributors (per-file notices)", files: ["libarchive-COPYING.txt"] },
    { name: "libdeflate", pin: "ebiggers/libdeflate c8c56a20f8f621e6a966b716b31f1dedab6a41e3", license: "MIT", copyright: "Copyright 2016 Eric Biggers; Copyright 2024 Google LLC", files: ["libdeflate-COPYING.txt"] },
    { name: "libjpeg-turbo 3.1.4", pin: "libjpeg-turbo/libjpeg-turbo e352b02f794f701407b39af08576035ba3360d60", license: "BSD-3-Clause, IJG and Zlib", copyright: "D. R. Commander, Viktor Szathmary; IJG: Thomas G. Lane, Guido Vollbeding (see files)", files: ["libjpeg-turbo-LICENSE.md", "libjpeg-turbo-README.ijg.txt"] },
    { name: "libspng 0.7.4", pin: "randy408/libspng fb768002d4288590083a476af628e51c3f1d47cd", license: "BSD-2-Clause", copyright: "Copyright (c) 2018-2023, Randy", files: ["libspng-LICENSE.txt"] },
    { name: "libwebp 1.6.0", pin: "webmproject/libwebp v1.6.0 (commit 4fa21912338357f89e4fd51cf2368325b59e9bd9)", license: "BSD-3-Clause plus patent grant", copyright: "Copyright (c) 2010, Google Inc.", files: ["libwebp-COPYING.txt", "libwebp-PATENTS.txt"] },
    { name: "lol-html", pin: "cloudflare/lol-html 77127cd2b8545998756e8d64e36ee2313c4bb312", license: "BSD-3-Clause", copyright: "Copyright (C) 2019, Cloudflare, Inc.", files: ["lol-html-LICENSE.txt"] },
    { name: "ls-hpack", pin: "litespeedtech/ls-hpack 8905c024b6d052f083a3d11d0a169b3c2735c8a1", license: "MIT", copyright: "Copyright (c) 2018 - 2023 LiteSpeed Technologies Inc", files: ["ls-hpack-LICENSE.txt"] },
    { name: "ls-qpack", pin: "litespeedtech/ls-qpack 1e9c5b8e59f8161c54f168a570c8bfdc59ded0c3", license: "MIT", copyright: "Copyright (c) 2018 - 2022 LiteSpeed Technologies Inc", files: ["ls-qpack-LICENSE.txt"] },
    { name: "lsquic", pin: "litespeedtech/lsquic 3181911301b1aa4f54c1ed690901abc674ee08fb", license: "MIT, portions BSD-3-Clause (Chromium)", copyright: "Copyright (c) 2017 - 2026 LiteSpeed Technologies Inc; Copyright 2015 The Chromium Authors", files: ["lsquic-LICENSE.txt", "lsquic-LICENSE.chrome.txt"] },
    { name: "mimalloc (Bun fork)", pin: "oven-sh/mimalloc f15aecb94fc8096008bf87b90c53ed682026914a", license: "MIT", copyright: "Copyright (c) 2018-2025 Microsoft Corporation, Daan Leijen", files: ["mimalloc-LICENSE.txt"] },
    { name: "picohttpparser", pin: "h2o/picohttpparser 066d2b1e9ab820703db0837a7255d92d30f0c9f5", license: "MIT (dual MIT or Perl licence; MIT elected)", copyright: "Copyright (c) 2009-2014 Kazuho Oku, Tokuhiro Matsuno, Daisuke Murase, Shigeo Mitsunari", files: ["picohttpparser-LICENSE-header.txt"] },
    { name: "zlib-ng 2.3.3", pin: "zlib-ng/zlib-ng 12731092979c6d07f42da27da673a9f6c7b13586", license: "Zlib", copyright: "(C) 1995-2024 Jean-loup Gailly and Mark Adler", files: ["zlib-ng-LICENSE.md"] },
    { name: "zstd", pin: "facebook/zstd f8745da6ff1ad1e7bab384bd1f9d742439278e99", license: "BSD-3-Clause (dual BSD or GPLv2; BSD elected)", copyright: "Copyright (c) Meta Platforms, Inc. and affiliates.", files: ["zstd-LICENSE.txt"] },
    { name: "simdutf (vendored in the WebKit fork, Source/WTF/wtf/simdutf)", pin: "oven-sh/WebKit 5488984d20e0dbfe4be2c3ba8fb18eb81a5e0e8b", license: "MIT (vendored licence file; Bun's LICENSE.md says Apache-2.0)", copyright: "Copyright 2021 The simdutf authors", files: ["simdutf-LICENSE-WebKit-vendored.txt"] },
    { name: "uSockets (Bun fork, packages/bun-usockets)", pin: "oven-sh/bun bun-v1.3.14", license: "Apache-2.0", copyright: "no copyright line in the licence file", files: ["bun-usockets-LICENSE.txt"] },
    { name: "uWebSockets (Bun fork, packages/bun-uws)", pin: "oven-sh/bun bun-v1.3.14", license: "Apache-2.0", copyright: "no copyright line in the licence file", files: ["bun-uws-LICENSE.txt"] },
    { name: "uucode (src/unicode/uucode_lib)", pin: "oven-sh/bun bun-v1.3.14", license: "MIT", copyright: "Copyright (c) 2025 Jacob Sandlund", files: ["uucode-LICENSE.md"] },
    { name: "libbase64 (in-tree copy under src/base64; upstream commit not identified)", pin: "aklomp/base64 (copy inside oven-sh/bun bun-v1.3.14)", license: "BSD-2-Clause", copyright: "Nick Galbreath, Wojciech Mula, Matthieu Darbois (from the upstream file)", files: ["libbase64-LICENSE.txt"] },
    { name: "zig-clap (src/clap; not listed in Bun's LICENSE.md)", pin: "oven-sh/bun bun-v1.3.14", license: "Unlicense", copyright: "public domain dedication", files: ["bun-clap-LICENSE.txt"] },
    { name: "esbuild-derived transpiler, CSS lexer and module resolver (Zig port inside oven-sh/bun)", pin: "oven-sh/bun bun-v1.3.14 (port of evanw/esbuild; licence text from esbuild v0.25.12)", license: "MIT", copyright: "Copyright (c) 2020 Evan Wallace", files: ["esbuild-LICENSE.md"] },
    { name: "Node.js compatibility packages Bun injects only when imported (src/node-fallbacks: assert, buffer, crypto-browserify, events, stream-browserify, url, util and their dependencies, 127 packages)", pin: "oven-sh/bun bun-v1.3.14 src/node-fallbacks/bun.lock", license: "MIT for most; ISC, BSD-3-Clause, Zlib and Artistic-2.0 (domain-browser 4.23.0) for some, per package in the file", copyright: "per package in the file", files: ["bun-node-fallbacks-LICENSES.txt"] },
  ] as BunNoticeComponent[],
  /** Listed by Bun but not linked into the macOS arm64 binary (verified from Bun's build config at the tag). */
  notLinked: ["ICU (macOS uses the system ICU)", "SQLite (macOS loads the system library at run time)", "libuv (Windows only)"],
};

function bunComponent(version: string): DeclaredComponent {
  const row = (c: BunNoticeComponent) => `| ${c.name} | ${c.pin} | ${c.license} | ${c.copyright} | ${c.files.map((f) => `LICENSES/${f}`).join(", ")} |`;
  const section = [
    `This section lists the components of the Bun ${BUN_NOTICES.version} runtime (oven-sh/bun tag \`${BUN_NOTICES.tag}\`, commit \`${BUN_NOTICES.commit}\`) as prepared for legal review.`,
    "",
    "#### Components under the GNU Library / Lesser General Public License",
    "",
    "The binary contains these libraries, statically linked by Bun. Their complete corresponding source, including Bun's changes, is at the pinned commits (docs/legal/CORRESPONDING-SOURCE.md). You may modify them and relink the binary as described in docs/legal/RELINKING.md.",
    "",
    "| Component | Pinned source | Licence | Copyright | Licence texts |",
    "|---|---|---|---|---|",
    ...BUN_NOTICES.lgpl.map(row),
    "",
    "#### Other statically linked components (macOS arm64)",
    "",
    "| Component | Pinned source | Licence | Copyright | Licence texts |",
    "|---|---|---|---|---|",
    ...BUN_NOTICES.linked.map(row),
    "",
    "#### Listed by Bun but not linked into the macOS arm64 binary",
    "",
    ...BUN_NOTICES.notLinked.map((p) => `- ${p}`),
  ].join("\n");
  return {
    name: "Bun (JavaScript runtime embedded in the compiled binary)",
    version: version === BUN_NOTICES.version ? `${version} (tag ${BUN_NOTICES.tag}, commit ${BUN_NOTICES.commit})` : version,
    license: "MIT for Bun itself; statically linked components under their own licences, including LGPL-2.0 (JavaScriptCore/WebKit, as stated by Bun) and LGPL-2.1 (TinyCC)",
    source: `https://github.com/oven-sh/bun/tree/${BUN_NOTICES.tag}`,
    notice: `Bun's LICENSE.md: "Bun itself is MIT-licensed." Bun's LICENSE.md is reproduced in LICENSES/${BUN_NOTICES.mitText[0]} and the MIT text in LICENSES/${BUN_NOTICES.mitText[1]}.`,
    section,
  };
}

export type RuntimeTarballNotice = { asset: string; license: "match" | "differs" | "absent"; thirdPartyNotices: boolean; patchRecord: boolean; vendoredNotices?: "match" | "differs" };

/**
 * Notices inside the committed llama runtime tarballs (apps/agent/llama-runtime/). A LICENSE in a
 * tarball must equal LICENSES/llama.cpp-LICENSE.txt byte for byte, and a THIRD_PARTY_NOTICES must
 * equal LICENSES/llama.cpp-vendored-THIRD_PARTY_NOTICES.txt. A tarball without notices is
 * returned, and is a problem only with `requireNotices`.
 */
export function checkRuntimeTarballNotices(root: string, opts?: { requireNotices?: boolean }): { tarballs: RuntimeTarballNotice[]; problems: string[]; warnings: string[] } {
  const dir = join(root, "apps", "agent", "llama-runtime");
  const problems: string[] = [];
  const warnings: string[] = [];
  const tarballs: RuntimeTarballNotice[] = [];
  const manifestPath = join(dir, "manifest.json");
  if (!existsSync(manifestPath)) return { tarballs, problems, warnings };
  const manifest = JSON.parse(readFileSync(manifestPath, "utf8")) as { runtimes?: Record<string, { asset?: string }> };
  const expected = readLlamaLicense(root).text;
  const vendoredFile = join(licensesDir(root), LLAMA_VENDORED_NOTICES.file);
  const expectedVendored = existsSync(vendoredFile) ? readFileSync(vendoredFile, "utf8") : null;
  const assets = [...new Set(Object.values(manifest.runtimes ?? {}).map((r) => r.asset).filter((a): a is string => typeof a === "string"))].sort();
  for (const asset of assets) {
    const tar = join(dir, asset);
    if (!existsSync(tar)) continue;
    const list = spawnSync("tar", ["-tzf", tar], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
    if (list.status !== 0) {
      problems.push(`${asset}: tar cannot list it`);
      continue;
    }
    const names = list.stdout.split("\n").map((l) => l.trim()).filter(Boolean);
    const top = (n: string) => n.split("/").filter(Boolean).length === 2;
    const licenseEntry = names.find((n) => top(n) && n.endsWith("/LICENSE"));
    const rec: RuntimeTarballNotice = {
      asset,
      license: "absent",
      thirdPartyNotices: names.some((n) => top(n) && n.endsWith("/THIRD_PARTY_NOTICES")),
      patchRecord: names.some((n) => top(n) && n.endsWith("/MANTHAN-PATCHES.txt")),
    };
    if (licenseEntry) {
      const body = spawnSync("tar", ["-xzOf", tar, licenseEntry], { maxBuffer: 16 * 1024 * 1024 });
      rec.license = body.status === 0 && expected !== null && Buffer.from(body.stdout).toString("utf8") === expected ? "match" : "differs";
      if (rec.license === "differs") problems.push(`${asset}: its LICENSE differs from LICENSES/${LLAMA_LICENSE.file}`);
    }
    const noticesEntry = names.find((n) => top(n) && n.endsWith("/THIRD_PARTY_NOTICES"));
    if (noticesEntry) {
      const body = spawnSync("tar", ["-xzOf", tar, noticesEntry], { maxBuffer: 16 * 1024 * 1024 });
      rec.vendoredNotices = body.status === 0 && expectedVendored !== null && Buffer.from(body.stdout).toString("utf8") === expectedVendored ? "match" : "differs";
      if (rec.vendoredNotices === "differs") problems.push(`${asset}: its THIRD_PARTY_NOTICES differs from LICENSES/${LLAMA_VENDORED_NOTICES.file} (copy the archive's file there and list it in LICENSES/README.md)`);
    }
    const missing = [rec.license === "absent" ? "LICENSE" : "", rec.thirdPartyNotices ? "" : "THIRD_PARTY_NOTICES", rec.patchRecord ? "" : "MANTHAN-PATCHES.txt"].filter(Boolean);
    if (missing.length) (opts?.requireNotices ? problems : warnings).push(`${asset}: carries no ${missing.join(", ")} (rebuild it with the neutral builder)`);
    tarballs.push(rec);
  }
  return { tarballs, problems, warnings };
}

/** Plain-text notices for a binary: the notices document followed by every licence text it cites. */
export function renderEmbeddedNotices(notices: string, dir: string, extra: { title: string; text: string }[] = []): string {
  const parts = [notices.trimEnd()];
  for (const e of parseLicenseIndex(readFileSync(join(dir, "README.md"), "utf8"))) {
    const f = join(dir, e.file);
    if (existsSync(f)) parts.push(`==== LICENSES/${e.file} (source: ${e.source}) ====\n\n${readFileSync(f, "utf8").trimEnd()}`);
  }
  for (const e of extra) parts.push(`==== ${e.title} ====\n\n${e.text.trimEnd()}`);
  return `${parts.join("\n\n")}\n`;
}

/** Source of scripts/manthan-notices-bundle.ts with the notices embedded. */
export function noticesBundleSource(text: string): string {
  return [
    "/** Written by the release build (oss/licenses.ts --write-bundle or the commercial pack step). Empty in dev. */",
    `export const EMBEDDED_NOTICES: string = ${JSON.stringify(text)};`,
    "",
  ].join("\n");
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  const argOf = (name: string): string | undefined => {
    const i = argv.indexOf(name);
    return i >= 0 ? argv[i + 1] : undefined;
  };
  const root = resolve(argOf("--root") ?? ".");
  const report = await licenseReport({ root });
  for (const p of report.packages) console.log(`${p.scope.padEnd(7)} ${p.name}@${p.version}  ${p.license ?? "NO LICENCE"}`);
  for (const c of report.components) console.log(`declared ${c.name}  ${c.version}  ${c.license}`);
  for (const f of report.findings) console.error(`licenses: ${f.rule} ${f.pkg} (${f.detail})`);
  for (const p of report.problems) console.error(`licenses: ${p}`);
  const runtimes = checkRuntimeTarballNotices(root, { requireNotices: argv.includes("--require-runtime-notices") });
  for (const t of runtimes.tarballs) console.log(`runtime ${t.asset}  LICENSE ${t.license}, THIRD_PARTY_NOTICES ${t.thirdPartyNotices ? (t.vendoredNotices ?? "yes") : "no"}, MANTHAN-PATCHES.txt ${t.patchRecord ? "yes" : "no"}`);
  for (const w of runtimes.warnings) console.error(`licenses: warning: ${w}`);
  for (const p of runtimes.problems) console.error(`licenses: ${p}`);
  if (argv.includes("--write")) {
    writeFileSync(join(root, "THIRD_PARTY_NOTICES.md"), report.notices);
    writeFileSync(join(root, "sbom.cdx.json"), report.sbom);
    console.error("licenses: wrote THIRD_PARTY_NOTICES.md and sbom.cdx.json");
  }
  const bundleOut = argOf("--write-bundle");
  if (bundleOut) {
    writeFileSync(resolve(bundleOut), noticesBundleSource(renderEmbeddedNotices(report.notices, licensesDir(root))));
    console.error(`licenses: wrote the embedded notices module ${bundleOut}`);
  }
  const failed = report.findings.length + report.problems.length + runtimes.problems.length;
  console.error(failed ? `licenses: FAILED, ${failed} problem(s)` : `licenses: ok, ${report.packages.length} package(s), ${report.components.length} declared component(s)`);
  if (failed) process.exit(1);
}
