#!/usr/bin/env bun
/**
 * Fail the pack when a test-only seam survived into a compiled `manthan` binary.
 *
 *   bun scripts/check-no-test-seams.ts <binary> [<binary> ...]
 *
 * Every release build (scripts/build-manthan-public.ts, and the commercial pack) compiles with
 * `--define process.env.MANTHAN_BUILD_KIND="release"` and runs this on the result before signing. Any `MANTHAN_TEST_` name in the bytes means a seam
 * branch was not dropped (apps/agent/src/test-seams.ts explains the pattern); exit 1.
 */
import { existsSync, readFileSync } from "node:fs";
import { TEST_SEAM_PREFIX } from "../apps/agent/src/test-seams";

/** Distinct `MANTHAN_TEST_*` names found in the bytes (empty when clean). */
export function testSeamNamesIn(bytes: Uint8Array): string[] {
  const text = Buffer.from(bytes).toString("latin1");
  const re = new RegExp(`${TEST_SEAM_PREFIX}[A-Z0-9_]*`, "g");
  return [...new Set(text.match(re) ?? [])].sort();
}

if (import.meta.main) {
  const files = process.argv.slice(2);
  if (!files.length) {
    console.error("usage: bun scripts/check-no-test-seams.ts <binary> [<binary> ...]");
    process.exit(2);
  }
  let bad = false;
  for (const f of files) {
    if (!existsSync(f)) {
      console.error(`[manthan:pack] ${f}: missing`);
      bad = true;
      continue;
    }
    const names = testSeamNamesIn(readFileSync(f));
    if (names.length) {
      console.error(`[manthan:pack] ${f}: test-only seams compiled into the binary: ${names.join(", ")}`);
      bad = true;
    } else {
      console.log(`[manthan:pack] ${f}: no test-only seams`);
    }
  }
  process.exit(bad ? 1 : 0);
}
