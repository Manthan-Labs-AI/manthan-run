/**
 * Planted-violation tests for the release scanners.
 *
 * Each test builds a small tree in a temp folder and asserts that a scanner FAILS on a planted
 * leak and PASSES on a clean tree. Planted values are assembled at run time from pieces, so this
 * file never contains a secret-shaped, identity-shaped or host-shaped literal of its own.
 */
import { afterAll, describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir, userInfo } from "node:os";
import { dirname, join, resolve } from "node:path";
import { gzipSync } from "node:zlib";
import { parseTar, scanBuildMetadata } from "./scan/buildmeta";
import { ALL_SCANNERS, scanDirectory } from "./scan/cli";
import { scanHosts } from "./scan/hosts";
import { scanIdentity } from "./scan/identity";
import { loadDenylist, loadPublicConfig, secretValuesFromEnv } from "./scan/inputs";
import { scanProprietary } from "./scan/proprietary";
import { isHighEntropyToken, scanSecrets } from "./scan/secrets";
import { type Finding, type ScanInputs, NEUTRAL_USERS, ScanTree, emptyInputs, globMatch } from "./scan/tree";

const OSS_DIR = import.meta.dir;
const temps: string[] = [];
afterAll(() => {
  for (const t of temps) rmSync(t, { recursive: true, force: true });
});

function makeTree(files: Record<string, string | Buffer>): string {
  const dir = mkdtempSync(join(tmpdir(), "oss-scan-"));
  temps.push(dir);
  for (const [rel, data] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, rel)), { recursive: true });
    writeFileSync(join(dir, rel), data);
  }
  return dir;
}

// Run-time identity. On a CI runner the login name is neutral, so a synthetic one stands in.
const realUser = userInfo().username;
const plantedUser = NEUTRAL_USERS.has(realUser.toLowerCase()) || realUser.length < 3 ? ["zq", "planted", "login"].join("") : realUser;
const plantedHome = NEUTRAL_USERS.has(realUser.toLowerCase()) ? ["", "Users", plantedUser].join("/") : homedir();
const plantedGitName = ["Planted", "Personname"].join(" ");
const plantedGitEmail = ["planted.personname", ["corp", "invalid"].join(".")].join("@");

// A vendor term: the first entry of the private denylist when it exists, else a test-only entry.
const realDeny = loadDenylist(join(OSS_DIR, "denylist.private.json"));
const testOnlyTerm = ["acme", "gpu", "rental"].join("");
const denyTerm = realDeny?.strings.find((s) => s.length >= 5) ?? testOnlyTerm;

function inputs(over: Partial<ScanInputs> = {}): ScanInputs {
  const base = emptyInputs();
  const cfg = loadPublicConfig(resolve(OSS_DIR, ".."));
  base.hostAllowlist = cfg.hostAllowlist;
  base.identity = { username: plantedUser, home: plantedHome, gitName: plantedGitName, gitEmail: plantedGitEmail };
  base.denylist = realDeny ?? { strings: [testOnlyTerm], patterns: [], paths: [], pathPatterns: [], importRoots: [] };
  return { ...base, ...over };
}

const rules = (fs: Finding[]) => fs.map((f) => f.rule);
const tree = (dir: string) => new ScanTree(dir);
const hex = (n: number, seed: number) => Array.from({ length: n }, (_, i) => ((i * 7 + seed * 13 + 5) % 16).toString(16)).join("");
/** Deterministic token with the entropy of a real random credential (base64url of a digest). */
const strong = (n: number, seed: string) => createHash("sha512").update(seed).digest("base64url").slice(0, n);
const opaque = (n: number, seed: number) => {
  const abc = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789";
  return Array.from({ length: n }, (_, i) => abc[(i * 31 + seed * 17 + i * i) % abc.length]).join("");
};

function oct(n: number, width: number): string {
  return n.toString(8).padStart(width, "0");
}

function tarFile(entries: { name: string; data: Buffer; uname: string; gname: string; uid: number; gid: number; mtime?: number }[]): Buffer {
  const blocks: Buffer[] = [];
  for (const e of entries) {
    const h = Buffer.alloc(512);
    h.write(e.name, 0, 100, "utf8");
    h.write(`${oct(0o644, 7)}\0`, 100);
    h.write(`${oct(e.uid, 7)}\0`, 108);
    h.write(`${oct(e.gid, 7)}\0`, 116);
    h.write(`${oct(e.data.length, 11)}\0`, 124);
    h.write(`${oct(e.mtime ?? 0, 11)}\0`, 136);
    h.fill(" ", 148, 156);
    h.write("0", 156);
    h.write("ustar\0", 257);
    h.write("00", 263);
    h.write(e.uname, 265, 32, "utf8");
    h.write(e.gname, 297, 32, "utf8");
    let sum = 0;
    for (const b of h) sum += b;
    h.write(`${oct(sum, 6)}\0 `, 148);
    blocks.push(h, e.data, Buffer.alloc((512 - (e.data.length % 512)) % 512));
  }
  blocks.push(Buffer.alloc(1024));
  return Buffer.concat(blocks);
}

const loopback = ["127", "0", "0", "1"].join(".");
const modelHost = ["huggingface", "co"].join(".");
const neutralTar = gzipSync(tarFile([{ name: "bin/tool", data: Buffer.from("\0\0neutral build\0"), uname: "root", gname: "wheel", uid: 0, gid: 0 }]));
const CLEAN: Record<string, string | Buffer> = {
  "README.md": "# Sample\n\nRuns a model on the local machine.\n",
  "src/server.ts": `export const base = "http://${loopback}:8080/v1";\nexport const weights = "https://${modelHost}/org/model/resolve/abc/file.gguf";\n`,
  "src/config.ts": 'export const cacheKey = "prefix-cache";\nexport function token(env: Record<string, string>) {\n  return env.API_TOKEN ?? "";\n}\n',
};

describe("clean tree", () => {
  test("every scanner passes", () => {
    const dir = makeTree(CLEAN);
    expect(scanDirectory(dir, inputs(), ALL_SCANNERS)).toEqual([]);
  });
});

describe("secrets scanner", () => {
  const keyHeader = ["-----BEGIN", "RSA", "PRIVATE", "KEY-----"].join(" ");
  const hostToken = ["gh", "p_"].join("") + opaque(36, 1);
  const assigned = opaque(40, 2);
  const bearer = opaque(40, 3);
  const dbPassword = opaque(18, 4);
  const envValue = opaque(32, 5);

  test("fails on a private key block", () => {
    const dir = makeTree({ ...CLEAN, "deploy/id": `${keyHeader}\n${opaque(64, 9)}\n` });
    expect(rules(scanSecrets(tree(dir), inputs()))).toContain("private-key-block");
  });

  test("fails on a token, a bearer value, a database URL and a high-entropy assignment", () => {
    const dir = makeTree({
      ...CLEAN,
      "src/a.ts": `const t = "${hostToken}";\n`,
      "src/b.ts": `const apiKey = "${assigned}";\n`,
      "src/c.sh": `curl -H "Authorization: Bearer ${bearer}" http://${loopback}/\n`,
      "src/d.ts": `const url = "${["postgres", "//"].join(":")}app:${dbPassword}@${loopback}:5432/db";\n`,
    });
    const found = scanSecrets(tree(dir), inputs());
    expect(rules(found)).toContain("token:source-host-token");
    expect(rules(found)).toContain("generic-assignment");
    expect(rules(found)).toContain("bearer-token");
    expect(rules(found)).toContain("db-url-credentials");
    const printed = JSON.stringify(found);
    for (const secret of [hostToken, assigned, bearer, dbPassword]) expect(printed).not.toContain(secret);
  });

  test("fails on a high-entropy literal under any name, and never prints it", () => {
    const random = strong(48, "planted-a");
    const dir = makeTree({ ...CLEAN, "src/e.ts": `const config = { endpointOptions: "${random}" };\n`, "deploy/run.env.example": `OPTS=${strong(40, "planted-b")}\n` });
    const found = scanSecrets(tree(dir), inputs()).filter((f) => f.rule === "high-entropy-literal");
    expect(found.map((f) => `${f.file}:${f.line}`).sort()).toEqual(["deploy/run.env.example:1", "src/e.ts:1"]);
    expect(JSON.stringify(found)).not.toContain(random);
  });

  test("a minisign public key line is not a secret; a lookalike token and a secret key still fail", async () => {
    const { makeTestMinisignKey } = await import("../shared/testing/minisign-test-signer");
    const { isMinisignPublicKey } = await import("./scan/secrets");
    const pub = makeTestMinisignKey().pub;
    expect(isMinisignPublicKey(pub)).toBe(true);
    // A fixed lookalike (shape of a minisign key, different algorithm id). It used to be derived from the random
    // test key, and a random base64 value fails the high-entropy rule about 0.5% of the time (e.g. four short
    // "/"-separated parts), which made this test flaky (release validation, 19 Dec 2026).
    // Built at run time from fixed bytes (0x45 0x60, not the 0x45 0x64 "Ed" algorithm id): deterministic, so not
    // flaky, and no random-looking literal sits in the exported source for the release scan to flag.
    const lookalike = Buffer.from([0x45, 0x60, ...Array.from({ length: 40 }, (_, i) => (i * 97 + 13) & 255)]).toString("base64");
    expect(isMinisignPublicKey(lookalike)).toBe(false);
    const dir = makeTree({
      ...CLEAN,
      "shared/trust.ts": `export const PUBLIC_RELEASE_PUBKEYS: readonly string[] = ["${pub}"];\n`,
      "install.sh": `MANTHAN_RELEASE_PUBKEY="${pub}"\n`,
      "src/other.ts": `export const v = "${lookalike}";\n`,
      "keys/release.key": `${["untrusted comment: minisign", "encrypted secret key"].join(" ")}\nRWRTY0Iy\n`,
    });
    const found = scanSecrets(tree(dir), inputs());
    expect(found.filter((f) => f.file === "shared/trust.ts" || f.file === "install.sh")).toEqual([]);
    expect(found.some((f) => f.file === "src/other.ts" && f.rule === "high-entropy-literal")).toBe(true);
    expect(found.some((f) => f.file === "keys/release.key" && f.rule === "private-key-block")).toBe(true);
  });

  test("the high-entropy rule passes digests, integrity hashes, URLs with commit ids, paths and alphabets", () => {
    const sri = `sha512-${Buffer.from(hex(128, 3), "hex").toString("base64")}`;
    const dir = makeTree({
      ...CLEAN,
      "bun.lock": `    "x": ["x@1.0.0", "", {}, "${sri}"],\n`,
      "src/pins.ts": [
        `const commit = "${hex(40, 1)}";`,
        `const digest = "${hex(64, 2)}";`,
        `const url = "https://example.com/Org/Model-35B-A3B-GGUF/resolve/${hex(40, 4)}/Model-35B-A3B-Q8_0.gguf";`,
        `const ident = "LLAMA_ARG_SLOT_SAVE_PATH_FOR_THE_RUNTIME_V2";`,
        `const abc = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789";`,
        "",
      ].join("\n"),
    });
    expect(scanSecrets(tree(dir), inputs()).filter((f) => f.rule === "high-entropy-literal")).toEqual([]);
    expect(isHighEntropyToken(strong(32, "planted-c"))).toBe(true);
    expect(isHighEntropyToken(strong(24, "planted-c"))).toBe(false);
  });

  test("fails on a literal value taken from an env file, and never prints it", () => {
    const literals = secretValuesFromEnv(`# comment\nPLAIN_SETTING=${opaque(30, 6)}\nSERVICE_API_KEY="${envValue}"\nSHORT_TOKEN=abc\n`);
    expect(literals).toEqual([envValue]);
    const dir = makeTree({ ...CLEAN, "src/leak.ts": `// pasted while debugging\nconst x = "${envValue}";\n` });
    const found = scanSecrets(tree(dir), inputs({ secretLiterals: literals }));
    expect(found.filter((f) => f.rule === "env-literal").map((f) => `${f.file}:${f.line}`)).toEqual(["src/leak.ts:2"]);
    expect(JSON.stringify(found)).not.toContain(envValue);
    expect(scanSecrets(tree(dir), inputs()).filter((f) => f.rule === "env-literal")).toEqual([]);
  });
});

describe("identity scanner", () => {
  test("fails on a home path and on the login name", () => {
    const dir = makeTree({
      ...CLEAN,
      "notes/build.md": `Built in ${["", "Users", plantedUser, "work", "llama"].join("/")}\n`,
      "src/author.ts": `// written by ${plantedUser}\n`,
    });
    const found = scanIdentity(tree(dir), inputs());
    expect(found.filter((f) => f.rule === "home-path").map((f) => f.file)).toEqual(["notes/build.md"]);
    expect(found.filter((f) => f.rule === "os-username").map((f) => f.file).sort()).toEqual(["notes/build.md", "src/author.ts"]);
    expect(JSON.stringify(found).toLowerCase()).not.toContain(plantedUser.toLowerCase());
  });

  test("fails on the git identity and on a personal webmail address", () => {
    const webmail = ["someone.private", ["gmail", "com"].join(".")].join("@");
    const dir = makeTree({
      ...CLEAN,
      "package.json": JSON.stringify({ name: "x", author: `${plantedGitName} <${plantedGitEmail}>` }),
      "AUTHORS": `${webmail}\n`,
    });
    const found = rules(scanIdentity(tree(dir), inputs()));
    expect(found).toContain("git-user-name");
    expect(found).toContain("git-user-email");
    expect(found).toContain("personal-webmail");
  });

  test("fails on a vendor name from the denylist, in content and in a file name", () => {
    const dir = makeTree({
      ...CLEAN,
      "src/launch.ts": `// machines come from ${denyTerm.toUpperCase()}\n`,
      [`src/${denyTerm}-client.ts`]: "export {};\n",
    });
    const found = scanIdentity(tree(dir), inputs());
    expect(rules(found)).toContain("denylist-string");
    expect(rules(found)).toContain("denylist-string-in-path");
    expect(found.map((f) => f.detail).join(" ").toLowerCase()).not.toContain(denyTerm.toLowerCase());
    // With the term off the denylist, the same tree is clean: the finding comes from the denylist alone.
    const without = inputs({ denylist: { strings: [], patterns: [], paths: [], pathPatterns: [], importRoots: [] } });
    expect(rules(scanIdentity(tree(dir), without)).filter((r) => r.startsWith("denylist"))).toEqual([]);
  });

  test("the cloud host pattern: the API base URL is allowed in the README and markdown docs only (decision D3)", () => {
    const cloud = ["api", "manthanlabs", "io"].join(".");
    const other = ["console", "manthanlabs", "io"].join(".");
    const defaults = "apps/agent/src/connect/defaults.ts";
    const docsOnlyIn = ["README.md", "docs/**/*.md"];
    // The private denylist (monorepo only) carries exactly this exception; the public tree runs the same test
    // with an equivalent denylist built here.
    if (realDeny) {
      expect(realDeny.allowedHost).toEqual({ host: cloud, onlyIn: [defaults], docsOnlyIn });
      expect(realDeny.patterns.some((p) => p.name === "manthan-host-outside-defaults")).toBe(true);
    }
    const hostPattern = realDeny?.patterns.find((p) => p.name === "manthan-host-outside-defaults") ?? {
      name: "manthan-host-outside-defaults",
      regex: `\\b[a-z0-9-]+\\.${["manthanlabs", "io"].join("\\.")}\\b`,
    };
    const deny = (docs: string[]) => ({ strings: [], patterns: [hostPattern], paths: [], pathPatterns: [], importRoots: [], allowedHost: { host: cloud, onlyIn: [defaults], docsOnlyIn: docs } });
    const base = `https://${cloud}/v1`;
    const dir = makeTree({
      ...CLEAN,
      [defaults]: `export const DEFAULT_API_HOST = "${cloud}";\n`,
      "README.md": `Call ${base} (host ${cloud}).\n`,
      "docs/guides/remote.md": `export MANTHAN_BASE_URL=${base}\n`,
      "docs/index.md": `The API host is ${cloud}.\n`,
      "README-other.md": `${base}\n`,
      "CHANGELOG.md": `${base}\n`,
      "apps/x/README.md": `${base}\n`,
      "docs/guides/setup.ts": `const u = "${base}";\n`,
      "docs/guides/notes.txt": `${base}\n`,
      "docs/other.md": `https://${other}/v1\n`,
      "src/client.ts": `const u = "${base}";\n`,
    });
    const flagged = (found: Finding[]) => [...new Set(found.filter((f) => f.rule === "denylist-pattern:manthan-host-outside-defaults").map((f) => f.file))].sort();
    const refused = ["CHANGELOG.md", "README-other.md", "apps/x/README.md", "docs/guides/notes.txt", "docs/guides/setup.ts", "docs/other.md", "src/client.ts"];
    expect(flagged(scanIdentity(tree(dir), inputs({ denylist: deny(docsOnlyIn) })))).toEqual(refused);
    // Without the exception every public markdown mention is refused again: the exception is the only way in.
    expect(flagged(scanIdentity(tree(dir), inputs({ denylist: deny([]) })))).toEqual(["README.md", "docs/guides/remote.md", "docs/index.md", ...refused].sort());
    // A glob that would also cover code still lets in markdown only.
    expect(flagged(scanIdentity(tree(dir), inputs({ denylist: deny(["**"]) })))).toEqual(["docs/guides/notes.txt", "docs/guides/setup.ts", "docs/other.md", "src/client.ts"]);
  });
});

describe("hosts scanner", () => {
  const internalHost = ["build-cache", "infra", "internal"].join(".");
  const privateIp = ["10", "20", "30", "40"].join(".");
  const vendorHost = ["telemetry", "somevendor", "io"].join(".");
  const cloudHost = ["api", "manthanlabs", "io"].join(".");
  const forge = ["github", "com"].join(".");

  test("fails on an internal hostname and a private IP", () => {
    const dir = makeTree({ ...CLEAN, "src/cache.ts": `const a = "https://${internalHost}/v1";\nconst b = "http://${privateIp}:9000";\n` });
    const found = scanHosts(tree(dir), inputs());
    expect(found.map((f) => `${f.rule}@${f.line}`)).toEqual(["internal-host@1", "private-ip@2"]);
    expect(JSON.stringify(found)).not.toContain(internalHost);
    expect(JSON.stringify(found)).not.toContain(privateIp);
  });

  test("fails on any host that is not on the allowlist, with or without a scheme", () => {
    const dir = makeTree({ ...CLEAN, "src/t.ts": `fetch("https://${vendorHost}/collect");\n`, "docs/setup.md": `Reports go to ${vendorHost} every hour.\n` });
    expect(scanHosts(tree(dir), inputs()).map((f) => `${f.rule} ${f.file}`)).toEqual(["host-not-allowlisted docs/setup.md", "host-not-allowlisted src/t.ts"]);
  });

  test("the cloud endpoint is allowed in the connected-defaults module only", () => {
    const cfg = inputs();
    const rule = cfg.hostAllowlist.hosts.find((h) => h.host === cloudHost);
    expect(rule?.onlyIn?.length).toBe(1);
    const allowedFile = rule!.onlyIn![0]!;
    expect(globMatch(allowedFile, allowedFile)).toBe(true);
    const dir = makeTree({ ...CLEAN, [allowedFile]: `export const DEFAULT_API = "https://${cloudHost}";\n`, "src/other.ts": `const api = "https://${cloudHost}";\n` });
    expect(scanHosts(tree(dir), cfg).map((f) => `${f.rule} ${f.file}`)).toEqual(["host-outside-allowed-file src/other.ts"]);
  });

  test("the cloud host as the API base URL: README and markdown docs only, no other host, no code (decision D3)", () => {
    const cfg = inputs();
    const cloudRules = cfg.hostAllowlist.hosts.filter((h) => h.host === cloudHost);
    expect(cloudRules.map((r) => r.onlyIn)).toEqual([["apps/agent/src/connect/defaults.ts"], ["README.md", "docs/**/*.md"]]);
    for (const r of cloudRules) {
      expect(r.subdomains).toBeUndefined();
      expect(r.pathPrefixes).toBeUndefined();
    }
    const other = ["console", "manthanlabs", "io"].join(".");
    const base = `https://${cloudHost}/v1`;
    const dir = makeTree({
      ...CLEAN,
      "README.md": `Call ${base} (host ${cloudHost}).\n`,
      "docs/guides/remote.md": `export MANTHAN_BASE_URL=${base}\n`,
      "docs/index.md": `The API host is ${cloudHost}.\n`,
      "README-other.md": `${base}\n`,
      "CHANGELOG.md": `${base}\n`,
      "apps/x/README.md": `${base}\n`,
      "docs/guides/setup.ts": `const u = "${base}";\n`,
      "docs/guides/notes.txt": `${base}\n`,
      "docs/other.md": `https://${other}/v1\n`,
      "src/client.ts": `const u = "${base}";\n`,
    });
    expect(scanHosts(tree(dir), cfg).map((f) => `${f.rule} ${f.file}`).sort()).toEqual([
      "host-not-allowlisted docs/other.md",
      "host-outside-allowed-file CHANGELOG.md",
      "host-outside-allowed-file README-other.md",
      "host-outside-allowed-file apps/x/README.md",
      "host-outside-allowed-file docs/guides/notes.txt",
      "host-outside-allowed-file docs/guides/setup.ts",
      "host-outside-allowed-file src/client.ts",
    ]);
  });

  test("a source host is allowed for the engine repository only", () => {
    const dir = makeTree({ ...CLEAN, "a.md": `See https://${forge}/ggml-org/llama.cpp/pull/1 and https://${forge}/someone/private-repo\n` });
    expect(rules(scanHosts(tree(dir), inputs()))).toEqual(["host-path-not-allowlisted"]);
  });

  test("a repository path that is allowed in one file is refused in every other file", () => {
    const cfg = inputs();
    const scoped = cfg.hostAllowlist.hosts.find((h) => h.host === forge && h.onlyIn?.length === 1 && h.pathPrefixes?.length === 1);
    expect(scoped).toBeDefined();
    const url = `https://${forge}${scoped!.pathPrefixes![0]}x`;
    const dir = makeTree({ ...CLEAN, [scoped!.onlyIn![0]!]: `const u = "${url}";\n`, "src/other.ts": `const u = "${url}";\n` });
    expect(scanHosts(tree(dir), cfg).map((f) => `${f.rule} ${f.file}`)).toEqual(["host-path-not-allowlisted src/other.ts"]);
  });
});

describe("proprietary scanner", () => {
  const privateDir = ["apps", "api"].join("/");
  const term = ["bil", "ling"].join("");
  const term2 = ["wal", "let"].join("");

  test("fails on an env file", () => {
    const dir = makeTree({ ...CLEAN, ".env": "MODE=dev\n", "deploy/.env.local": "MODE=dev\n" });
    expect(scanProprietary(tree(dir), inputs()).filter((f) => f.rule === "path:env-file").map((f) => f.file)).toEqual([".env", "deploy/.env.local"]);
  });

  test("fails on an import of the private control plane", () => {
    const dir = makeTree({ ...CLEAN, "shared/x.ts": `import { db } from "../${privateDir}/src/database";\nexport const y = db;\n` });
    expect(scanProprietary(tree(dir), inputs()).map((f) => `${f.rule} ${f.file}:${f.line}`)).toEqual(["private-import shared/x.ts:1"]);
  });

  test("fails on private paths, platform terms and internal document references", () => {
    const dir = makeTree({
      ...CLEAN,
      [`${privateDir}/src/index.ts`]: "export {};\n",
      "src/meter.ts": `// charge the ${term} account\nexport const ${term2}Balance = 0;\n`,
      "src/note.ts": `// see ${["docs", "manthan-plan.md"].join("/")}\n`,
      "cache/x.pyc": Buffer.from([0, 1, 2]),
    });
    const found = rules(scanProprietary(tree(dir), inputs()));
    for (const r of ["path:private-area", `word:${term}`, `word:${term2}`, "private-doc-ref", "path:compiled"]) expect(found).toContain(r);
  });

  test("an allowlist entry needs a written reason", () => {
    const dir = makeTree({ ...CLEAN, "src/meter.ts": `export const release = "a ${term} word";\n` });
    const withReason = inputs({ allowlist: [{ scanner: "proprietary", rule: `word:${term}`, path: "src/meter.ts", reason: "Fixture sentence, not platform code." }] });
    expect(scanProprietary(tree(dir), withReason)).toEqual([]);
    const noReason = inputs({ allowlist: [{ scanner: "proprietary", rule: `word:${term}`, path: "src/meter.ts", reason: "" }] });
    expect(rules(scanProprietary(tree(dir), noReason))).toEqual([`word:${term}`]);
    expect(rules(scanDirectory(dir, noReason, ["proprietary"]))).toContain("allowlist-entry-invalid");
  });
});

describe("build-metadata scanner", () => {
  const owned = (uname: string, uid: number, data = "payload") => gzipSync(tarFile([{ name: "bin/llama-server", data: Buffer.from(data), uname, gname: "staff", uid, gid: 20 }]));

  test("the tar parser reads owner fields", () => {
    const entries = parseTar(tarFile([{ name: "a/b", data: Buffer.from("xyz"), uname: "someone", gname: "staff", uid: 501, gid: 20 }]));
    expect(entries.map((e) => [e.name, e.uname, e.gname, e.uid, e.gid, e.data.toString()])).toEqual([["a/b", "someone", "staff", 501, 20, "xyz"]]);
  });

  test("passes on a tarball with a neutral owner and clean contents", () => {
    const dir = makeTree({ ...CLEAN, "dist/runtime.tar.gz": neutralTar });
    expect(scanBuildMetadata(tree(dir), inputs({ privateCommits: [hex(40, 3)] }))).toEqual([]);
  });

  test("fails on a tarball with a non-neutral owner", () => {
    const dir = makeTree({ ...CLEAN, "dist/engine.tar.gz": owned(plantedUser, 501) });
    const found = scanBuildMetadata(tree(dir), inputs());
    expect(found.filter((f) => f.rule === "tar-owner").map((f) => f.file)).toEqual(["dist/engine.tar.gz"]);
    expect(JSON.stringify(found).toLowerCase()).not.toContain(plantedUser.toLowerCase());
  });

  test("fails on a tarball whose entries do not share one modification time", () => {
    const member = (name: string, mtime: number) => ({ name, data: Buffer.from("\0\0neutral build\0"), uname: "root", gname: "wheel", uid: 0, gid: 0, mtime });
    const fixed = 1_700_000_000;
    expect(parseTar(tarFile([member("bin/tool", fixed)])).map((e) => e.mtime)).toEqual([fixed]);
    const dir = makeTree({
      ...CLEAN,
      "dist/uniform.tar.gz": gzipSync(tarFile([member("bin/tool", fixed), member("lib/libtool.dylib", fixed), member("LICENSE", fixed)])),
      "dist/planted.tar.gz": gzipSync(tarFile([member("bin/tool", fixed), member("lib/libtool.dylib", fixed), member("LICENSE", fixed + 61)])),
      "dist/planted.tar": tarFile([member("bin/tool", 0), member("LICENSE", fixed)]),
    });
    const found = scanBuildMetadata(tree(dir), inputs());
    expect(found.map((f) => `${f.rule} ${f.file}`).sort()).toEqual(["tar-mtime-mixed dist/planted.tar", "tar-mtime-mixed dist/planted.tar.gz"]);
    expect(found.find((f) => f.file === "dist/planted.tar.gz")!.detail).toBe("2 different modification times across 3 entries");
  });

  test("fails on a home path and the login name inside an archived binary", () => {
    const rpath = `\0\0${["", "Users", plantedUser, "build", "llama.cpp", "bin"].join("/")}\0\0`;
    const dir = makeTree({ ...CLEAN, "dist/engine.tar.gz": gzipSync(tarFile([{ name: "bin/llama-server", data: Buffer.from(rpath), uname: "root", gname: "wheel", uid: 0, gid: 0 }])) });
    const found = rules(scanBuildMetadata(tree(dir), inputs()));
    expect(found).toContain("binary-home-path");
    expect(found).toContain("binary-identity:os-username");
    expect(found).not.toContain("tar-owner");
  });

  test("fails on a private commit id, a denylist term in a binary and an unreadable archive", () => {
    const commit = hex(40, 3);
    const dir = makeTree({
      ...CLEAN,
      "build-stamp.json": JSON.stringify({ commit: commit.slice(0, 12) }),
      "bin/tool": Buffer.concat([Buffer.from([0, 0, 1]), Buffer.from(`built for ${denyTerm}`), Buffer.from([0])]),
      "dist/broken.tar.gz": Buffer.from("not a gzip stream"),
    });
    const found = scanBuildMetadata(tree(dir), inputs({ privateCommits: [commit] }));
    expect(found.filter((f) => f.rule === "private-commit-id").map((f) => f.file)).toEqual(["build-stamp.json"]);
    expect(rules(found)).toContain("binary-denylist");
    expect(rules(found)).toContain("archive-unreadable");
    expect(JSON.stringify(found)).not.toContain(commit.slice(0, 12));
  });
});

describe("command line", () => {
  test("exits 1 on a planted leak without printing it, and 0 on a clean tree", () => {
    const secret = ["gh", "p_"].join("") + opaque(36, 8);
    const dirty = makeTree({ ...CLEAN, "src/a.ts": `const t = "${secret}";\n` });
    const bad = spawnSync("bun", [join(OSS_DIR, "scan.ts"), dirty], { encoding: "utf8" });
    expect(bad.status).toBe(1);
    expect(bad.stdout).toContain("src/a.ts:1 secrets/token:source-host-token");
    expect(bad.stdout + bad.stderr).not.toContain(secret);
    const clean = makeTree(CLEAN);
    const ok = spawnSync("bun", [join(OSS_DIR, "scan.ts"), clean], { encoding: "utf8" });
    expect(ok.status).toBe(0);
  });
});

describe("verbatim licence texts", () => {
  const licence = ["Copyright (c) 2018 Upstream Author <author@", ["proton", "me"].join("."), ">", `\nSee https://${["upstream-project", "licence-host", "com"].join(".")}/terms\n`].join("");
  const index = (sha: string) => `| File | sha256 | Source URL |\n|---|---|---|\n| upstream-LICENSE.txt | \`${sha}\` | https://${["raw", "githubusercontent", "com"].join(".")}/upstream/project/0000000/LICENSE |\n`;
  const sha = createHash("sha256").update(licence).digest("hex");

  test("a sha256-pinned upstream licence text is skipped by the host scanner and the webmail rule only", () => {
    const dir = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": `${licence}${plantedUser} wrote this\n` });
    // The planted login makes the sha256 differ: the file is scanned in full.
    expect(rules(scanHosts(tree(dir), inputs()))).toContain("host-not-allowlisted");
    const pinned = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": licence });
    expect(scanHosts(tree(pinned), inputs())).toEqual([]);
    expect(rules(scanIdentity(tree(pinned), inputs()))).toEqual([]);
  });

  test("an edited or unlisted licence file is scanned like any other file", () => {
    const edited = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": `${licence} ` });
    expect(rules(scanIdentity(tree(edited), inputs()))).toContain("personal-webmail");
    expect(rules(scanHosts(tree(edited), inputs()))).toContain("host-not-allowlisted");
    const unlisted = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/other.txt": licence });
    expect(rules(scanIdentity(tree(unlisted), inputs()))).toContain("personal-webmail");
  });

  test("the generated notices module passes only the addresses of verified licence texts", () => {
    const other = ["someone.private", ["gmail", "com"].join(".")].join("@");
    const bundle = (extra: string) => `export const EMBEDDED_NOTICES: string = ${JSON.stringify(`${licence}${extra}`)};\n`;
    const ok = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": licence, "scripts/manthan-notices-bundle.ts": bundle("") });
    expect(rules(scanIdentity(tree(ok), inputs()))).toEqual([]);
    // A personal address outside the licence texts is still caught, in the bundle and elsewhere.
    const planted = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": licence, "scripts/manthan-notices-bundle.ts": bundle(`\nContact ${other}\n`) });
    expect(scanIdentity(tree(planted), inputs()).filter((f) => f.rule === "personal-webmail").map((f) => f.file)).toEqual(["scripts/manthan-notices-bundle.ts"]);
    const elsewhere = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": licence, "scripts/other.ts": bundle("") });
    expect(rules(scanIdentity(tree(elsewhere), inputs()))).toContain("personal-webmail");
    // Without a verified licence text (edited copy) the bundle address is a finding.
    const unverified = makeTree({ "LICENSES/README.md": index(sha), "LICENSES/upstream-LICENSE.txt": `${licence} `, "scripts/manthan-notices-bundle.ts": bundle("") });
    expect(scanIdentity(tree(unverified), inputs()).some((f) => f.rule === "personal-webmail" && f.file === "scripts/manthan-notices-bundle.ts")).toBe(true);
  });

  test("the identity rules other than webmail still apply inside a pinned licence text", () => {
    const body = `${licence}${plantedUser}\n`;
    const dir = makeTree({ "LICENSES/README.md": index(createHash("sha256").update(body).digest("hex")), "LICENSES/upstream-LICENSE.txt": body });
    expect(rules(scanIdentity(tree(dir), inputs()))).toContain("os-username");
  });
});
