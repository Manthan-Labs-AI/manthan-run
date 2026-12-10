import { afterEach, describe, expect, test } from "bun:test";
import { chmodSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  INSTALL_IDENTITY_FILE,
  installIdentityHelloFields,
  loadOrCreateInstallIdentity,
  resetInstallIdentityCacheForTests,
} from "./install-identity";

const dirs: string[] = [];
function tmp(): string {
  const d = mkdtempSync(join(tmpdir(), "manthan-install-id-"));
  dirs.push(d);
  return d;
}
afterEach(() => {
  resetInstallIdentityCacheForTests();
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true });
});

describe("install identity", () => {
  test("created once with 0600 perms and stable across loads", () => {
    const dir = join(tmp(), "state");
    const a = loadOrCreateInstallIdentity(dir);
    expect(a.installId).toMatch(/^inst_[0-9a-f]{32}$/);
    expect(a.secret).toMatch(/^[A-Za-z0-9_-]{43}$/);
    const path = join(dir, INSTALL_IDENTITY_FILE);
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(loadOrCreateInstallIdentity(dir)).toEqual(a);
  });

  test("two installations never share an identity", () => {
    const a = loadOrCreateInstallIdentity(tmp());
    const b = loadOrCreateInstallIdentity(tmp());
    expect(a.installId).not.toBe(b.installId);
    expect(a.secret).not.toBe(b.secret);
  });

  test("loose permissions are tightened; a corrupt file is replaced", () => {
    const dir = tmp();
    const a = loadOrCreateInstallIdentity(dir);
    const path = join(dir, INSTALL_IDENTITY_FILE);
    chmodSync(path, 0o644);
    expect(loadOrCreateInstallIdentity(dir)).toEqual(a);
    expect(statSync(path).mode & 0o777).toBe(0o600);
    writeFileSync(path, "not json");
    const b = loadOrCreateInstallIdentity(dir);
    expect(b.installId).not.toBe(a.installId);
    expect(JSON.parse(readFileSync(path, "utf8")).installId).toBe(b.installId);
    expect(statSync(path).mode & 0o777).toBe(0o600);
  });

  test("hello fields: sent with a member key, never with an instance token, omitted on failure", () => {
    const dir = tmp();
    const load = () => loadOrCreateInstallIdentity(dir);
    expect(installIdentityHelloFields("mia_abc", load)).toEqual({});
    const f = installIdentityHelloFields("member-key", load);
    expect(f.installId).toMatch(/^inst_/);
    expect(f.installSecret).toBeTruthy();
    resetInstallIdentityCacheForTests();
    expect(installIdentityHelloFields("member-key", () => { throw new Error("read-only home"); })).toEqual({});
  });
});
