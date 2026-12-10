import { describe, expect, test } from "bun:test";
import {
  mkdirSync,
  writeFileSync,
  chmodSync,
  readFileSync,
  rmSync,
  existsSync,
} from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  dirOnPath,
  installManthanToPath,
  pickManthanNodeArtifact,
  replaceBinaryAtomic,
  resolveSelfBinaryPath,
  sha256File,
  type ManthanReleaseArtifact,
} from "./manthan-self-update";

function art(
  partial: Partial<ManthanReleaseArtifact> & { arch: "arm64" | "x64" },
): ManthanReleaseArtifact {
  return {
    id: partial.id || `darwin-${partial.arch}`,
    label: partial.label || partial.arch,
    arch: partial.arch,
    os: "darwin",
    filename: partial.filename || `manthan-darwin-${partial.arch}.zip`,
    binaryName: partial.binaryName || `manthan-darwin-${partial.arch}`,
    bytes: partial.bytes || 100,
    sha256: partial.sha256 || "abc",
    downloadPath:
      partial.downloadPath ||
      `/v1/enterprise/manthan-node/download/manthan-darwin-${partial.arch}.zip`,
  };
}

describe("pickManthanNodeArtifact", () => {
  test("picks arch match", () => {
    const list = [art({ arch: "x64" }), art({ arch: "arm64" })];
    expect(pickManthanNodeArtifact(list, "arm64")?.arch).toBe("arm64");
    expect(pickManthanNodeArtifact(list, "x64")?.arch).toBe("x64");
    expect(pickManthanNodeArtifact(list, "x86_64")?.arch).toBe("x64");
  });

  test("null when empty", () => {
    expect(pickManthanNodeArtifact([], "arm64")).toBeNull();
  });
});

describe("resolveSelfBinaryPath", () => {
  test("accepts manthan-named execPath", () => {
    expect(
      resolveSelfBinaryPath("/opt/tester/bin/manthan", ["manthan", "update"]),
    ).toBe("/opt/tester/bin/manthan");
    expect(
      resolveSelfBinaryPath("/tmp/manthan-darwin-arm64", ["x"]),
    ).toBe("/tmp/manthan-darwin-arm64");
  });

  test("accepts bun --compile bunfs entry", () => {
    expect(
      resolveSelfBinaryPath("/opt/tester/manthan", [
        "/opt/tester/manthan",
        "/$bunfs/root/manthan-darwin-arm64",
        "update",
      ]),
    ).toBe("/opt/tester/manthan");
  });

  test("rejects plain bun source runs", () => {
    expect(
      resolveSelfBinaryPath("/opt/tester/.bun/bin/bun", [
        "bun",
        "scripts/manthan-node.ts",
        "update",
      ]),
    ).toBeNull();
  });
});

describe("replaceBinaryAtomic", () => {
  test("replaces file and keeps executable", () => {
    const dir = join(tmpdir(), `manthan-upd-${Date.now()}`);
    mkdirSync(dir, { recursive: true });
    const current = join(dir, "manthan");
    const next = join(dir, "incoming");
    try {
      writeFileSync(current, "old-bin\n");
      chmodSync(current, 0o755);
      writeFileSync(next, "new-bin\n");
      chmodSync(next, 0o755);
      replaceBinaryAtomic({ currentPath: current, newBinaryPath: next });
      expect(readFileSync(current, "utf8")).toBe("new-bin\n");
      expect(existsSync(`${current}.bak`)).toBe(false);
      expect(existsSync(`${current}.new`)).toBe(false);
      expect(sha256File(current).length).toBe(64);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("dirOnPath", () => {
  test("matches exact PATH entry", () => {
    expect(dirOnPath("/opt/tester/.local/bin", "/usr/bin:/opt/tester/.local/bin")).toBe(
      true,
    );
    expect(dirOnPath("/opt/tester/.local/bin", "/usr/bin")).toBe(false);
  });
});

describe("installManthanToPath", () => {
  test("copies binary to dest", () => {
    const dir = join(tmpdir(), `manthan-inst-${Date.now()}`);
    mkdirSync(dir, { recursive: true });
    const src = join(dir, "manthan-src");
    const dest = join(dir, "bin", "manthan");
    try {
      writeFileSync(src, "#!/bin/sh\necho manthan\n");
      chmodSync(src, 0o755);
      // The install record goes to a temp file: a test run must never touch the real ~/.infer-pool/cli.json.
      const statePath = join(dir, "cli.json");
      const r = installManthanToPath({ sourcePath: src, destPath: dest, statePath });
      expect(JSON.parse(readFileSync(statePath, "utf8")).binaryPath).toBe(dest);
      expect(r.path).toBe(dest);
      expect(JSON.parse(readFileSync(statePath, "utf8")).binaryPath).toBe(dest);
      expect(existsSync(dest)).toBe(true);
      expect(readFileSync(dest, "utf8")).toContain("manthan");
      expect(r.alreadyThere).toBe(false);
      const r2 = installManthanToPath({ sourcePath: src, destPath: dest, statePath });
      expect(r2.alreadyThere).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
