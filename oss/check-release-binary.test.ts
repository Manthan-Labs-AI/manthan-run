import { afterAll, describe, expect, test } from "bun:test";
import { cpSync, mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { checkReleaseBinary } from "./check-release-binary";
import { licensesDir, readLlamaLicense } from "./licenses";

const work = mkdtempSync(join(realpathSync(tmpdir()), "oss-check-binary-"));
afterAll(() => rmSync(work, { recursive: true, force: true }));
const ROOT = join(import.meta.dir, "..");

function fixture(): string {
  const root = join(work, `root-${Math.random().toString(36).slice(2)}`);
  cpSync(licensesDir(ROOT), join(root, "LICENSES"), { recursive: true });
  const rt = join(root, "apps/agent/llama-runtime");
  mkdirSync(rt, { recursive: true });
  writeFileSync(join(rt, "a.tar.gz"), Buffer.from("runtime-a-bytes-0123456789"));
  writeFileSync(join(rt, "b.tar.gz"), Buffer.from("runtime-b-bytes-9876543210"));
  writeFileSync(join(rt, "manifest.json"), JSON.stringify({ runtimes: { a: { asset: "a.tar.gz" }, b: { asset: "b.tar.gz" } } }));
  return root;
}

describe("release binary check", () => {
  const copyright = readLlamaLicense(ROOT).copyright!;
  const notices = `prefix ${copyright} ... ==== LICENSES/llama.cpp-LICENSE.txt (source) ====`;

  test("passes when every runtime tarball and the notices are inside the binary", () => {
    const root = fixture();
    const bin = join(root, "manthan");
    writeFileSync(bin, Buffer.concat([Buffer.from("HEAD"), Buffer.from("runtime-a-bytes-0123456789"), Buffer.from(notices), Buffer.from("runtime-b-bytes-9876543210")]));
    const res = checkReleaseBinary(bin, root);
    expect(res.problems).toEqual([]);
    expect(res.runtimes).toEqual([{ asset: "a.tar.gz", embedded: true }, { asset: "b.tar.gz", embedded: true }]);
    expect(res.notices).toBe(true);
  });

  test("a binary built without the vendor step or without the notices fails, naming the step", () => {
    const root = fixture();
    const bin = join(root, "manthan");
    writeFileSync(bin, Buffer.concat([Buffer.from("runtime-a-bytes-0123456789"), Buffer.from("no notices")]));
    const res = checkReleaseBinary(bin, root);
    expect(res.runtimes).toEqual([{ asset: "a.tar.gz", embedded: true }, { asset: "b.tar.gz", embedded: false }]);
    expect(res.problems.join("\n")).toContain("b.tar.gz is not embedded in the binary (run bun scripts/llama-runtime-release.ts --write-vendor");
    expect(res.problems.join("\n")).toContain("the third-party notices are not embedded");
  });

  test("an unbuilt runtime is reported, not skipped", () => {
    const root = fixture();
    rmSync(join(root, "apps/agent/llama-runtime/b.tar.gz"));
    const bin = join(root, "manthan");
    writeFileSync(bin, Buffer.from(`runtime-a-bytes-0123456789${notices}`));
    expect(checkReleaseBinary(bin, root).problems).toEqual(["b.tar.gz is not built (run bun scripts/llama-runtime-release.ts first)"]);
  });
});
