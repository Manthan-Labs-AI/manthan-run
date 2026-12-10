/**
 * TEST ONLY (bun test preload). Points the Manthan state directory at a fresh temp folder for the
 * whole test process, so no test can read or write the real `~/.manthan` or `~/.infer-pool`
 * through shared/state-dir.ts. A test that needs another layout passes its own env to the
 * resolver, or sets HOME and MANTHAN_HOME itself.
 */
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.MANTHAN_HOME = mkdtempSync(join(tmpdir(), "manthan-test-home-"));
process.env.MANTHAN_CLI_STATE ||= join(process.env.MANTHAN_HOME, "cli.json");
