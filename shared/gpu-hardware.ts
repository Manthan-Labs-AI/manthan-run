/**
 * GPU SKUs by explicit identity, not by memory size (review 29 Nov 2026).
 *
 * Memory size does not identify a GPU: 24 GB is an L4 or RTX 4090 (Ada, FP8) or an RTX 3090
 * (Ampere, no FP8); 48 GB is an L40S (Ada, FP8) or an RTX A6000 (Ampere, no FP8); 80 GB is an
 * A100 (Ampere, no FP8) or an H100 (Hopper, FP8); 94 GB is an H100 NVL (Hopper), not an
 * RTX PRO 6000. A recipe's precision decides which of them can run it, so capacity checks take
 * the SKU from the identified GPU, and treat an unidentified GPU as unknown.
 *
 * Figures are the vendors' published specifications: architecture, CUDA compute capability,
 * native FP8 / FP4 tensor-core support, and the GPU-to-GPU link of the multi-GPU machine shapes each
 * SKU comes in.
 */

export type GpuArch = "ampere" | "ada" | "hopper" | "blackwell";
export type GpuInterconnect = "nvlink" | "pcie_p2p" | "pcie";

export type GpuSkuId =
  | "rtx_3090"
  | "rtx_4090"
  | "l4"
  | "rtx_a6000"
  | "l40s"
  | "a100_80"
  | "h100_80"
  | "h100_nvl"
  | "h200"
  | "rtx_pro_6000"
  | "b200"
  | "b300";

export type GpuSku = {
  id: GpuSkuId;
  name: string;
  arch: GpuArch;
  /** CUDA compute capability, e.g. 8.9 (Ada), 12.0 (RTX PRO 6000), 10.3 (B300). */
  computeCapability: number;
  /** Nominal memory per GPU, GB. */
  memoryGb: number;
  /** Native FP8 tensor cores (Ada, Hopper, Blackwell). */
  fp8: boolean;
  /** Native FP4 / NVFP4 tensor cores (Blackwell). */
  fp4: boolean;
  /** GPU-to-GPU link on the multi-GPU shapes this SKU comes in. */
  interconnect: GpuInterconnect;
};

export const GPU_SKUS: Record<GpuSkuId, GpuSku> = {
  rtx_3090: { id: "rtx_3090", name: "RTX 3090", arch: "ampere", computeCapability: 8.6, memoryGb: 24, fp8: false, fp4: false, interconnect: "pcie" },
  rtx_4090: { id: "rtx_4090", name: "RTX 4090", arch: "ada", computeCapability: 8.9, memoryGb: 24, fp8: true, fp4: false, interconnect: "pcie" },
  l4: { id: "l4", name: "L4", arch: "ada", computeCapability: 8.9, memoryGb: 24, fp8: true, fp4: false, interconnect: "pcie" },
  rtx_a6000: { id: "rtx_a6000", name: "RTX A6000", arch: "ampere", computeCapability: 8.6, memoryGb: 48, fp8: false, fp4: false, interconnect: "pcie_p2p" },
  l40s: { id: "l40s", name: "L40S", arch: "ada", computeCapability: 8.9, memoryGb: 48, fp8: true, fp4: false, interconnect: "pcie_p2p" },
  a100_80: { id: "a100_80", name: "A100 80GB", arch: "ampere", computeCapability: 8.0, memoryGb: 80, fp8: false, fp4: false, interconnect: "nvlink" },
  h100_80: { id: "h100_80", name: "H100 80GB", arch: "hopper", computeCapability: 9.0, memoryGb: 80, fp8: true, fp4: false, interconnect: "nvlink" },
  h100_nvl: { id: "h100_nvl", name: "H100 NVL", arch: "hopper", computeCapability: 9.0, memoryGb: 94, fp8: true, fp4: false, interconnect: "nvlink" },
  h200: { id: "h200", name: "H200", arch: "hopper", computeCapability: 9.0, memoryGb: 141, fp8: true, fp4: false, interconnect: "nvlink" },
  rtx_pro_6000: { id: "rtx_pro_6000", name: "RTX PRO 6000 Blackwell", arch: "blackwell", computeCapability: 12.0, memoryGb: 96, fp8: true, fp4: true, interconnect: "pcie_p2p" },
  b200: { id: "b200", name: "B200", arch: "blackwell", computeCapability: 10.0, memoryGb: 180, fp8: true, fp4: true, interconnect: "nvlink" },
  b300: { id: "b300", name: "B300", arch: "blackwell", computeCapability: 10.3, memoryGb: 288, fp8: true, fp4: true, interconnect: "nvlink" },
};

/** Can this SKU run a recipe with this precision natively? */
export function skuSupportsPrecision(sku: GpuSkuId, needs: { fp8?: boolean; fp4?: boolean }): boolean {
  const g = GPU_SKUS[sku];
  return (!needs.fp8 || g.fp8) && (!needs.fp4 || g.fp4);
}

/**
 * The GPU SKU from the name nvidia-smi reports (`--query-gpu=name`), or null when the name does
 * not identify one. Order matters: "H100 NVL" before "H100", "RTX A6000" before "A6000"-like names,
 * "L40S" before "L4". The worker uses it to size the same capacity table the deploy options use.
 */
export function gpuSkuFromName(name: string | null | undefined): GpuSkuId | null {
  const n = String(name ?? "").toUpperCase();
  if (!n) return null;
  if (/RTX\s*PRO\s*6000/.test(n)) return "rtx_pro_6000";
  if (/\bB300\b/.test(n)) return "b300";
  if (/\bB200\b/.test(n)) return "b200";
  if (/\bH200\b/.test(n)) return "h200";
  if (/\bH100\b.*\bNVL\b/.test(n)) return "h100_nvl";
  if (/\bH100\b/.test(n)) return "h100_80";
  if (/\bA100\b.*80\s*GB/.test(n)) return "a100_80";
  if (/\bL40S\b/.test(n)) return "l40s";
  if (/RTX\s*A6000/.test(n)) return "rtx_a6000";
  if (/\bL4\b/.test(n)) return "l4";
  if (/RTX\s*4090/.test(n)) return "rtx_4090";
  if (/RTX\s*3090/.test(n)) return "rtx_3090";
  return null;
}
