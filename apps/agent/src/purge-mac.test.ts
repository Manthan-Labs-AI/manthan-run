import { afterEach, describe, expect, test } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { purgeMacCommands } from "./purge-mac";

// Security audit S-11: `sudo purge` must not resolve either binary through PATH.
describe("purge-mac uses absolute paths", () => {
  const prevPath = process.env.PATH;
  let dir = "";
  afterEach(() => {
    process.env.PATH = prevPath;
    if (dir) rmSync(dir, { recursive: true, force: true });
  });

  test("a purge or sudo earlier on PATH is never used", () => {
    dir = mkdtempSync(join(tmpdir(), "manthan-purge-path-"));
    for (const name of ["purge", "sudo"]) {
      const f = join(dir, name);
      writeFileSync(f, "#!/bin/sh\nexit 0\n");
      chmodSync(f, 0o755);
    }
    process.env.PATH = `${dir}:${prevPath}`;
    const cmds = purgeMacCommands();
    expect(cmds.auth).toEqual(["/usr/bin/sudo", "-v"]);
    expect(cmds.purge).toEqual(["/usr/bin/sudo", "-n", "/usr/sbin/purge"]);
    expect(JSON.stringify(cmds)).not.toContain(dir);
  });
});
