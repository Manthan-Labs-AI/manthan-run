import { describe, expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { machineTokenOrEmpty, resolveMachineCredential } from "./machine-credential";

/** The historical development default. Assembled here so no file carries it as one literal. */
const HISTORICAL_DEFAULT = ["dev", "machine", "token"].join("-");

describe("agent machine credential", () => {
  test("nothing configured is an explicit error, not a default", () => {
    for (const env of [{}, { MACHINE_TOKEN: "" }, { MACHINE_TOKEN: "   " }]) {
      const c = resolveMachineCredential(env);
      expect(c).toMatchObject({ ok: false, reason: "missing" });
      if (!c.ok) expect(c.message).toContain("MACHINE_TOKEN is not set");
      expect(machineTokenOrEmpty(env)).toBe("");
    }
  });

  test("a well-known placeholder is refused, in any case", () => {
    for (const v of [HISTORICAL_DEFAULT, HISTORICAL_DEFAULT.toUpperCase(), " changeme ", "Machine-Token"]) {
      const c = resolveMachineCredential({ MACHINE_TOKEN: v });
      expect(c).toMatchObject({ ok: false, reason: "placeholder" });
      expect(machineTokenOrEmpty({ MACHINE_TOKEN: v })).toBe("");
    }
  });

  test("an instance token and a member API key are passed through unchanged", () => {
    const instance = `mia_${"a".repeat(43)}`;
    expect(resolveMachineCredential({ MACHINE_TOKEN: instance })).toEqual({ ok: true, token: instance });
    expect(resolveMachineCredential({ MACHINE_TOKEN: " mk_live_member_key_123 " })).toEqual({ ok: true, token: "mk_live_member_key_123" });
  });

  test("no agent source file carries a built-in machine token", () => {
    // Every agent source file next to this one, so the check holds in any build of the tree.
    const files = readdirSync(import.meta.dir).filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts"));
    expect(files).toContain("index.ts");
    for (const file of files) {
      const src = readFileSync(join(import.meta.dir, file), "utf8");
      expect(src.toLowerCase().includes(HISTORICAL_DEFAULT)).toBe(false);
    }
  });

  test("the agent refuses to start without a credential", () => {
    const src = readFileSync(join(import.meta.dir, "index.ts"), "utf8");
    const main = src.slice(src.indexOf("async function main() {"), src.indexOf("async function main() {") + 400);
    expect(main).toContain("resolveMachineCredential()");
    expect(main).toContain("process.exit(1)");
  });
});

describe("unified runtime: the key never travels through the environment on a Mac", () => {
  test("MANTHAN_CREDENTIAL_FROM=config reads the stored key; MACHINE_TOKEN (provisioned machines) still wins", async () => {
    const { mkdtempSync, writeFileSync, rmSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const { resolveMachineCredential, apiCredential } = await import("./machine-credential");
    const { resetStoredCredentialCache } = await import("../../../shared/stored-credential");
    const dir = mkdtempSync(join(tmpdir(), "cred-"));
    try {
      const cfg = join(dir, "manthan.json");
      writeFileSync(cfg, JSON.stringify({ apiHost: "api.example", enterpriseId: "e1", apiKey: "mk_stored_123", apiKeyStorage: "file" }), { mode: 0o600 });
      resetStoredCredentialCache();
      const env = { MANTHAN_CREDENTIAL_FROM: "config", MANTHAN_CONFIG: cfg } as Record<string, string>;
      expect(resolveMachineCredential(env)).toEqual({ ok: true, token: "mk_stored_123" });
      expect(apiCredential(env)).toBe("mk_stored_123");
      expect(Object.values(env)).not.toContain("mk_stored_123");
      expect(resolveMachineCredential({ ...env, MACHINE_TOKEN: "mt_provisioned" })).toEqual({ ok: true, token: "mt_provisioned" });
      resetStoredCredentialCache();
      expect(resolveMachineCredential({ MANTHAN_CONFIG: cfg }).ok).toBe(false); // no marker: nothing read
    } finally {
      rmSync(dir, { recursive: true, force: true });
      resetStoredCredentialCache();
    }
  });
});
