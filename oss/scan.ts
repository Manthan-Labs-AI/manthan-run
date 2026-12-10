#!/usr/bin/env bun
/**
 * Runs every release scanner over a directory tree.
 *
 *   bun oss/scan.ts <dir>                      print every finding as file:line scanner/rule
 *   bun oss/scan.ts <dir> --summary            counts per rule only
 *   bun oss/scan.ts <dir> --report out.json    also write a machine-readable report
 *
 * Scanners: secrets, identity, hosts, proprietary, build-metadata (see oss/scan/*.ts).
 * Exit code 1 on any finding. Output never contains a matched value.
 */
import { ALL_SCANNERS, runScannerCli } from "./scan/cli";

if (import.meta.main) await runScannerCli(ALL_SCANNERS);
