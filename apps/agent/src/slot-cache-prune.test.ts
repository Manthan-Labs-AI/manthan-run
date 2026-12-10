import { describe, expect, test } from "bun:test";
import { mkdtempSync, writeFileSync, utimesSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  planSlotCacheEvictions,
  pruneSlotCacheDir,
  slotCacheMaxBytes,
} from "./slot-cache-prune";

describe("slot cache prune", () => {
  test("default cap is 20 GB; 0 disables", () => {
    expect(slotCacheMaxBytes({})).toBe(20 * 1024 * 1024 * 1024);
    expect(slotCacheMaxBytes({ SLOT_CACHE_MAX_GB: "0" })).toBeNull();
    expect(slotCacheMaxBytes({ SLOT_CACHE_MAX_GB: "4" })).toBe(
      4 * 1024 * 1024 * 1024,
    );
  });

  test("drops oldest prefix bins and keeps main slots and the file just saved", () => {
    const drop = planSlotCacheEvictions(
      [
        { name: "main-slot-0.bin", size: 100, mtimeMs: 1 },
        { name: "shared-prefix-old.bin", size: 80, mtimeMs: 1 },
        { name: "shared-prefix-new.bin", size: 80, mtimeMs: 3 },
        { name: "cline-base-abc.bin", size: 50, mtimeMs: 2 },
      ],
      { maxBytes: 200, keep: ["shared-prefix-new.bin"] },
    );
    expect(drop).toEqual(["shared-prefix-old.bin", "cline-base-abc.bin"]);
  });

  test("pruneSlotCacheDir deletes only the planned files", () => {
    const dir = mkdtempSync(join(tmpdir(), "slot-prune-"));
    const touch = (name: string, bytes: number, mtime: number) => {
      const p = join(dir, name);
      writeFileSync(p, "x".repeat(bytes));
      const t = new Date(mtime);
      utimesSync(p, t, t);
    };
    touch("main-slot-0.bin", 10, 1_000);
    touch("shared-prefix-a.bin", 10, 2_000);
    touch("shared-prefix-b.bin", 10, 3_000);
    const result = pruneSlotCacheDir(dir, {
      maxBytes: 15,
      keep: ["shared-prefix-b.bin"],
    });
    expect(result.deleted).toEqual(["shared-prefix-a.bin"]);
    expect(existsSync(join(dir, "main-slot-0.bin"))).toBe(true);
    expect(existsSync(join(dir, "shared-prefix-b.bin"))).toBe(true);
    expect(existsSync(join(dir, "shared-prefix-a.bin"))).toBe(false);
  });
});
