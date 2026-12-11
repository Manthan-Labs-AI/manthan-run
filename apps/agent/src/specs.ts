import { testMachineMemory } from "./test-memory-seam";
import { freemem, totalmem } from "node:os";
import { spawnSync } from "node:child_process";
import {
  parseVmStatAvailableBytes,
  type MacHardwareFacts,
} from "../../../shared/mac-hardware";
import { detectMacHardware } from "./mac-hardware";

export type MachineSpecs = {
  /** Physical RAM in GiB (rounded). */
  ramTotalGb: number;
  /** Best-effort available RAM in GiB (rounded). */
  ramFreeGb: number;
};

function bytesToGb(bytes: number): number {
  return Math.max(0, Math.round((bytes / 1024 / 1024 / 1024) * 10) / 10);
}

/** macOS: free + inactive + speculative + purgeable pages ≈ usable. */
function macAvailableBytes(): number | null {
  try {
    const r = spawnSync("vm_stat", [], { encoding: "utf8", timeout: 2000 });
    if (r.status !== 0 || !r.stdout) return null;
    return parseVmStatAvailableBytes(r.stdout);
  } catch {
    return null;
  }
}

/** Snapshot of this laptop for capacity-aware tensor-split. */
export function getMachineSpecs(): MachineSpecs {
  const fake = testMachineMemory();
  if (fake) return { ramTotalGb: fake.ramGb, ramFreeGb: Math.min(fake.freeGb ?? fake.ramGb, fake.ramGb) };
  const ramTotalGb = bytesToGb(totalmem());
  const macAvail = process.platform === "darwin" ? macAvailableBytes() : null;
  const ramFreeGb = bytesToGb(macAvail ?? freemem());
  return {
    ramTotalGb,
    ramFreeGb: Math.min(ramFreeGb, ramTotalGb),
  };
}

/**
 * Optional Apple Silicon facts for hello / heartbeat (chip, GPU cores, GPU
 * budget, pressure, swap). undefined off macOS, so the Linux vLLM payload is
 * unchanged.
 */
export function getMacHardwareFacts(opts?: {
  platform?: NodeJS.Platform;
}): MacHardwareFacts | undefined {
  const platform = opts?.platform ?? process.platform;
  if (platform !== "darwin") return undefined;
  return detectMacHardware({ platform }) ?? undefined;
}
