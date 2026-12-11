/** Written by the release build for the Apple Silicon binary (llama-runtime-release.ts --write-vendor). Empty in dev. */
export type LlamaVendor = { asset: string; sha256: string; path: string; id?: string };
export const LLAMA_VENDORS: LlamaVendor[] = [];
export const LLAMA_VENDOR: LlamaVendor | null = null;
