/**
 * scripts/pack-manthan-node.sh: the Bun version guard runs before anything is written, and every
 * pack writes the third-party notices into the binary and restores the empty stub afterwards.
 */
import { describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";

const SCRIPT = join(import.meta.dir, "pack-manthan-node.sh");
const text = readFileSync(SCRIPT, "utf8");

describe("pack-manthan-node.sh guards", () => {
  test("refuses another Bun version before touching anything, and names the override", () => {
    const out = join(import.meta.dir, "..", "var", "pack-guard-test-never-written");
    const r = spawnSync("bash", [SCRIPT], { encoding: "utf8", env: { ...process.env, MANTHAN_PACK_BUN_VERSION: "0.0.0-not-installed", MANTHAN_NODE_OUT: out } });
    expect(r.status).toBe(1);
    expect(r.stderr).toContain(`refusing to pack: bun --version is ${Bun.version}, expected 0.0.0-not-installed`);
    expect(r.stderr).toContain(`MANTHAN_PACK_BUN_VERSION=${Bun.version}`);
    expect(require("node:fs").existsSync(out)).toBe(false);
  });

  test("the expected version defaults to package.json engines.bun and the guard precedes every write", () => {
    expect(text).toContain('EXPECTED_BUN="${MANTHAN_PACK_BUN_VERSION:-$(bun -e');
    expect(text).toContain("p.engines?.bun");
    const guard = text.indexOf('if [ -z "$EXPECTED_BUN" ] || [ "$ACTUAL_BUN" != "$EXPECTED_BUN" ]; then');
    expect(guard).toBeGreaterThan(0);
    expect(guard).toBeLessThan(text.indexOf('mkdir -p "$OUT_DIR"'));
    const pkg = JSON.parse(readFileSync(join(import.meta.dir, "..", "package.json"), "utf8")) as { engines?: { bun?: string } };
    expect(pkg.engines?.bun).toBe("1.3.14");
  });

  test("notices are written before the compile, a failure stops the pack, and the stub is restored", () => {
    const notices = text.indexOf("if ! vendor_notices; then");
    expect(notices).toBeGreaterThan(0);
    expect(notices).toBeLessThan(text.indexOf('bun "${args[@]}"'));
    expect(text).toContain('bun "$ROOT/oss/pack-notices.ts" --write-bundle "$ROOT/scripts/manthan-notices-bundle.ts"');
    expect(text).toContain('bun "$ROOT/oss/licenses.ts" --root "$ROOT" --write-bundle "$ROOT/scripts/manthan-notices-bundle.ts"');
    const restore = text.slice(text.indexOf("restore_vendor_stub() {"), text.indexOf("vendor_notices() {"));
    expect(restore).toContain('cat >"$ROOT/scripts/manthan-notices-bundle.ts"');
    expect(restore).toContain('export const EMBEDDED_NOTICES: string = "";');
  });

  test("darwin binaries are re-signed ad hoc and verified after the test-seam check, before Developer ID signing", () => {
    const seams = text.indexOf('bun "$ROOT/scripts/check-no-test-seams.ts" "$OUT_DIR/$name"');
    const adhoc = text.indexOf('codesign --force --sign - --identifier manthan "$OUT_DIR/$name"');
    const devid = text.indexOf('sign-release.sh" sign "$OUT_DIR/$name"');
    expect(seams).toBeGreaterThan(0);
    expect(adhoc).toBeGreaterThan(seams);
    expect(devid).toBeGreaterThan(adhoc);
    expect(text).toContain('! codesign -v "$OUT_DIR/$name"');
    expect(adhoc).toBeLessThan(text.indexOf('shasum -a 256 "$OUT_DIR/$name"'));
  });
});

