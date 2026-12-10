import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { MacCatalogEntry, MacGgufBuild } from "../../../shared/mac-catalog-types";
import { catalogBuildUrl, ensureCatalogBuild, isPinnedRevision, macCatalogBuildForPreset, planCatalogBuild } from "./mac-catalog-build";
import { getActiveMacWeights, rememberSha256 } from "./mac-hardware";
import { MAC_CATALOG } from "../../../shared/mac-catalog";

const REV = "0123456789abcdef0123456789abcdef01234567";
const body = Buffer.from("fake model bytes");
const SHA = createHash("sha256").update(body).digest("hex");

function build(quant: string, over: Partial<MacGgufBuild> = {}): MacGgufBuild {
  return {
    quant,
    hfRepo: "org/repo-GGUF",
    revision: REV,
    file: `m-${quant}.gguf`,
    sizeBytes: body.length,
    sha256: SHA,
    ...over,
  };
}

const ENTRY = {
  id: "m",
  displayName: "Model M",
  builds: [build("Q4_K_M"), build("Q8_0"), build("Q2_K", { file: "Q2/m-00001-of-00002.gguf", extraFiles: ["Q2/m-00002-of-00002.gguf"] })],
} as unknown as MacCatalogEntry;

let dir = "";
let prevState: string | undefined;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "mac-build-"));
  prevState = process.env.MANTHAN_STATE_DIR;
  process.env.MANTHAN_STATE_DIR = join(dir, "state");
  mkdirSync(process.env.MANTHAN_STATE_DIR, { recursive: true });
});
afterAll(() => {
  if (prevState == null) delete process.env.MANTHAN_STATE_DIR;
  else process.env.MANTHAN_STATE_DIR = prevState;
  rmSync(dir, { recursive: true, force: true });
});

describe("pinned URLs", () => {
  test("resolve/<sha>, never main", () => {
    expect(isPinnedRevision(REV)).toBe(true);
    expect(isPinnedRevision("main")).toBe(false);
    expect(catalogBuildUrl(build("Q4_K_M"), "m-Q4_K_M.gguf")).toBe(
      `https://huggingface.co/org/repo-GGUF/resolve/${REV}/m-Q4_K_M.gguf`,
    );
    expect(() => catalogBuildUrl(build("Q4_K_M", { revision: "main" }), "x.gguf")).toThrow(/not pinned/);
  });
});

describe("planCatalogBuild", () => {
  const none = () => false;
  test("a tiny leftover is not a download", () => {
    const p = planCatalogBuild({ entry: ENTRY, quant: "Q4_K_M", modelsDir: "/m", exists: () => true, size: () => 10 });
    expect(p?.kind).toBe("download");
  });
  test("unknown quant: null (preset path unchanged)", () => {
    expect(planCatalogBuild({ entry: ENTRY, quant: "Q5_K_M", modelsDir: "/m", exists: none })).toBeNull();
  });
  test("older preset file of the same size is reused, no re-download", () => {
    const p = planCatalogBuild({
      entry: ENTRY,
      quant: "Q4_K_M",
      modelsDir: "/m",
      presetFilename: "legacy-name.gguf",
      exists: (f) => f === "/m/legacy-name.gguf",
      size: () => body.length,
    });
    expect(p).toEqual({ kind: "legacy", path: "/m/legacy-name.gguf" });
  });
  test("older preset file of a different size is not a match: download", () => {
    const p = planCatalogBuild({
      entry: ENTRY,
      quant: "Q8_0",
      modelsDir: "/m",
      presetFilename: "legacy-name.gguf",
      exists: (f) => f === "/m/legacy-name.gguf",
      size: () => 1,
    });
    expect(p?.kind).toBe("download");
  });
  test("split build downloads only missing shards", () => {
    const p = planCatalogBuild({
      entry: ENTRY,
      quant: "q2_k",
      modelsDir: "/m",
      exists: (f) => f === "/m/Q2/m-00001-of-00002.gguf",
      size: () => 5_000_000,
    });
    expect(p?.kind).toBe("download");
    if (p?.kind === "download") {
      expect(p.files).toEqual([
        { url: `https://huggingface.co/org/repo-GGUF/resolve/${REV}/Q2/m-00002-of-00002.gguf`, dest: "/m/Q2/m-00002-of-00002.gguf" },
      ]);
    }
  });
});

describe("ensureCatalogBuild", () => {
  test("downloads from the pinned URL, verifies sha256, then reuses the record", async () => {
    const urls: string[] = [];
    const download = async (url: string, dest: string) => {
      urls.push(url);
      writeFileSync(dest, body);
    };
    const r = await ensureCatalogBuild({ entry: ENTRY, quant: "Q4_K_M", modelsDir: dir, minBytes: 1, download, log: () => {} });
    expect(r?.path).toBe(join(dir, "m-Q4_K_M.gguf"));
    expect(urls).toEqual([`https://huggingface.co/org/repo-GGUF/resolve/${REV}/m-Q4_K_M.gguf`]);
    const again = await ensureCatalogBuild({ entry: ENTRY, quant: "Q4_K_M", modelsDir: dir, minBytes: 1, download, log: () => {} });
    expect(again?.path).toBe(r!.path);
    expect(urls).toHaveLength(1);
    // Job execution metadata: the loaded build's revision and quant.
    expect(getActiveMacWeights()).toEqual({ modelId: "m", quant: "Q4_K_M", revision: REV, file: "m-Q4_K_M.gguf", sha256Verified: true });
  });

  test("a failed download clears the active weights", async () => {
    const bad = { ...ENTRY, builds: [build("Q5_K", { sha256: "c".repeat(64) })] } as MacCatalogEntry;
    const download = async (_u: string, dest: string) => writeFileSync(dest, body);
    await expect(
      ensureCatalogBuild({ entry: bad, quant: "Q5_K", modelsDir: dir, minBytes: 1, download, log: () => {} }),
    ).rejects.toThrow(/sha256 mismatch/);
    expect(getActiveMacWeights()).toBeNull();
  });

  test("sha mismatch on a fresh download removes the file and throws", async () => {
    const bad = { ...ENTRY, builds: [build("Q6_K", { sha256: "b".repeat(64) })] } as MacCatalogEntry;
    const download = async (_u: string, dest: string) => writeFileSync(dest, body);
    await expect(
      ensureCatalogBuild({ entry: bad, quant: "Q6_K", modelsDir: dir, minBytes: 1, download, log: () => {} }),
    ).rejects.toThrow(/sha256 mismatch/);
    expect(existsSync(join(dir, "m-Q6_K.gguf"))).toBe(false);
  });
});

describe("existing files keep working", () => {
  test("a cached file is used without hashing; a disagreeing record only warns", async () => {
    const p = join(dir, "m-Q8_0.gguf");
    writeFileSync(p, Buffer.from("older revision bytes"));
    const logs: string[] = [];
    const download = async () => {
      throw new Error("must not download");
    };
    const r = await ensureCatalogBuild({ entry: ENTRY, quant: "Q8_0", modelsDir: dir, minBytes: 1, download, log: (l) => logs.push(l) });
    expect(r?.path).toBe(p);
    expect(logs.join("\n")).not.toContain("sha256");
    rememberSha256(p, "d".repeat(64));
    const r2 = await ensureCatalogBuild({ entry: ENTRY, quant: "Q8_0", modelsDir: dir, minBytes: 1, download, log: (l) => logs.push(l) });
    expect(r2?.path).toBe(p);
    expect(logs.join("\n")).toContain("keeps working");
  });
});

describe("macCatalogBuildForPreset", () => {
  const withPreset = MAC_CATALOG.flatMap((e) => e.builds).find((b) => b.presetIds?.length)!;
  test("macOS + same file name: catalog build", () => {
    const hit = macCatalogBuildForPreset(withPreset.presetIds![0]!, withPreset.file, "darwin");
    expect(hit?.build.sha256).toBe(withPreset.sha256);
  });
  test("Linux, a different file name, or an unknown preset: null (preset path unchanged)", () => {
    expect(macCatalogBuildForPreset(withPreset.presetIds![0]!, withPreset.file, "linux")).toBeNull();
    expect(macCatalogBuildForPreset(withPreset.presetIds![0]!, "other.gguf", "darwin")).toBeNull();
    expect(macCatalogBuildForPreset("devstral-small-2507", "x.gguf", "darwin")).toBeNull();
  });
  test("every catalog build is pinned to a commit", () => {
    for (const e of MAC_CATALOG) for (const b of e.builds) expect(isPinnedRevision(b.revision)).toBe(true);
  });
});
