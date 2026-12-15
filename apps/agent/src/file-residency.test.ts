import { afterAll, describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileResidentBytes, filesResidentBytes } from "./file-residency";

const dir = mkdtempSync(join(tmpdir(), "manthan-residency-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("page-cache residency of a model file (mincore, read-only)", () => {
  test("a file just written and read is resident, up to its size; a missing or empty file is unknown", () => {
    const f = join(dir, "w.bin");
    const size = 3 * 1024 * 1024 + 123;
    writeFileSync(f, Buffer.alloc(size, 7));
    readFileSync(f);
    const r = fileResidentBytes(f);
    if (process.platform !== "darwin") {
      expect(r).toBeNull();
      return;
    }
    expect(r).not.toBeNull();
    expect(r!).toBeGreaterThan(0);
    expect(r!).toBeLessThanOrEqual(size);
    expect(fileResidentBytes(join(dir, "missing.bin"))).toBeNull();
    const empty = join(dir, "empty.bin");
    writeFileSync(empty, "");
    expect(fileResidentBytes(empty)).toBeNull();
    // A split model sums its files; any unknown file makes the whole unknown (no credit).
    expect(filesResidentBytes([f, f])).toBe(2 * r!);
    expect(filesResidentBytes([f, join(dir, "missing.bin")])).toBeNull();
    // Probing does not change the file and can be repeated (the mapping is released each time).
    for (let i = 0; i < 50; i++) expect(fileResidentBytes(f)).toBe(r);
    expect(readFileSync(f).length).toBe(size);
  });

  test("never probes off macOS", () => {
    expect(fileResidentBytes(join(dir, "w.bin"), "linux")).toBeNull();
    expect(filesResidentBytes([join(dir, "w.bin")], "linux")).toBeNull();
  });
});
