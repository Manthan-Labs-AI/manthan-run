/**
 * Detect GGUF architectures and whether the installed llama.cpp binary can load them.
 * Used to gate presets (e.g. Laguna) without silently falling back to another model.
 */

import {
  existsSync,
  openSync,
  readSync,
  closeSync,
  statSync,
  readdirSync,
} from "node:fs";
import { dirname, join } from "node:path";

const GGUF_MAGIC = 0x46554747; // "GGUF" little-endian

const GGUF_TYPE = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

/** Preset id → required GGUF `general.architecture` (when gated). */
export const PRESET_REQUIRED_ARCHITECTURE: Record<string, string> = {
  "north-mini-code-1.0": "cohere2moe",
  "north-mini-code": "cohere2moe",
  "north-mini-code-1.0-iq3": "cohere2moe",
  "north-mini-code-iq3": "cohere2moe",
  "laguna-xs-2.1": "laguna",
  "laguna-xs": "laguna",
  "laguna-xs-2": "laguna",
  "laguna-xs.2": "laguna",
  "qwen3-coder-30b-a3b-iq3": "qwen3moe",
  "qwen3-coder-30b-iq3": "qwen3moe",
  "deepseek-coder-v2-lite": "deepseek2",
  "deepseek-coder-v2-lite-instruct": "deepseek2",
  "qwen3.6-35b-a3b": "qwen35moe",
  "qwen3.6-35b-a3b-q3": "qwen35moe",
  "qwen3.6": "qwen35moe",
  "qwen3.6-27b": "qwen35",
  "qwen3.8-27b": "qwen35",
  "qwen3.5-4b": "qwen35",
  "qwen3.5-4b-sidecar": "qwen35",
  "qwen3.5-27b": "qwen35",
  "qwen3.5": "qwen35",
  // Only in the llama-latest runtime (v1.1.0); the default pin lacks it.
  "inkling-2-mini": "inkling2_loop",
  "devstral-small-2": "mistral3",
  "devstral-small-2-24b": "mistral3",
  "devstral-small-2-2512": "mistral3",
  "ministral-3-14b": "mistral3",
  "ministral-3-14b-instruct": "mistral3",
  "ministral-3-14b-instruct-2512": "mistral3",
  "ministral3-14b": "mistral3",
  "mellum2-12b-thinking": "mellum",
  "mellum2-12b-a2.5b-thinking": "mellum",
  "mellum2-thinking": "mellum",
  "gemma-4-26b-a4b": "gemma4",
  "gemma-4-26b": "gemma4",
  "gemma4-26b-a4b": "gemma4",
  "gemma-4": "gemma4",
  "glm-4.7-flash": "deepseek2",
  "glm-4.7": "deepseek2",
  "glm4.7-flash": "deepseek2",
  "glm-4.7-flash-iq3": "deepseek2",
  "glm-4.7-iq3": "deepseek2",
  "nemotron-cascade-2": "nemotron_h_moe",
  "nemotron-cascade-2-30b-a3b": "nemotron_h_moe",
  "cascade-2": "nemotron_h_moe",
  // Mac catalog (shared/mac-catalog.ts): `general.architecture` read from each pinned GGUF's
  // Hugging Face metadata; every name is present in llama.cpp 7fe450e src/llama-arch.cpp.
  // GLM-4.7-Flash GGUFs declare deepseek2 (MLA), not glm4moe.
  "qwen3.5-2b": "qwen35",
  "qwen3.5-9b": "qwen35",
  "qwen3.6-35b-a3b-iq3": "qwen35moe",
  "qwen3.6-35b-a3b-iq4": "qwen35moe",
  "qwen3.6-35b-a3b-q5": "qwen35moe",
  "qwen3.6-35b-a3b-q6": "qwen35moe",
  "qwen3.6-35b-a3b-q8": "qwen35moe",
  "qwen3-coder-30b-a3b": "qwen3moe",
  "qwen3-coder-30b": "qwen3moe",
  "qwen3-coder-30b-a3b-instruct": "qwen3moe",
  "qwen3-coder-next": "qwen3next",
  "qwen3-coder-next-fp8": "qwen3next",
  "qwen3.coder-next": "qwen3next",
  "gemma-4-e4b": "gemma4",
  "gemma-4-12b": "gemma4",
  "gemma-4-31b": "gemma4",
  "gpt-oss-20b": "gpt-oss",
  "mellum2.1-12b-thinking": "mellum",
  "mellum2.1-thinking": "mellum",
  "qwen3-14b": "qwen3",
  "qwen3.14b": "qwen3",
  "qwen-3-14b": "qwen3",
  "llama3.1-8b": "llama",
  "qwen1.5b": "qwen2",
  "iquest-coder-v1-14b-thinking": "qwen2",
  "iquest-coder-v1-14b": "qwen2",
  "iquest-14b-thinking": "qwen2",
  "bonsai-2": "qwen35",
  "bonsai-2-27b": "qwen35",
  "ternary-bonsai-2": "qwen35",
  "qwen3-omni-30b-a3b": "qwen3vlmoe",
  "qwen3-omni": "qwen3vlmoe",
  "qwen3-omni-30b-a3b-instruct": "qwen3vlmoe",
  "devstral-small-24b": "mistral3",
};

export const NEWER_LLAMA_RUNTIME_REASON =
  "Requires a newer llama.cpp runtime.";

export type PresetAvailability = {
  id: string;
  available: boolean;
  /** GGUF architecture when known / required */
  architecture?: string | null;
  reason?: string;
};

class BufReader {
  constructor(
    private buf: Buffer,
    private off = 0,
  ) {}

  get offset() {
    return this.off;
  }

  remaining() {
    return this.buf.length - this.off;
  }

  require(n: number) {
    if (this.off + n > this.buf.length) {
      throw new Error("GGUF metadata truncated");
    }
  }

  u8() {
    this.require(1);
    return this.buf.readUInt8(this.off++);
  }

  u32() {
    this.require(4);
    const v = this.buf.readUInt32LE(this.off);
    this.off += 4;
    return v;
  }

  u64() {
    this.require(8);
    const v = Number(this.buf.readBigUInt64LE(this.off));
    this.off += 8;
    return v;
  }

  i32() {
    this.require(4);
    const v = this.buf.readInt32LE(this.off);
    this.off += 4;
    return v;
  }

  f32() {
    this.require(4);
    const v = this.buf.readFloatLE(this.off);
    this.off += 4;
    return v;
  }

  bool() {
    return this.u8() !== 0;
  }

  string(): string {
    const len = this.u64();
    if (len > 1_000_000) throw new Error("GGUF string too large");
    this.require(len);
    const s = this.buf.toString("utf8", this.off, this.off + len);
    this.off += len;
    return s;
  }

  skipValue(type: number) {
    switch (type) {
      case GGUF_TYPE.UINT8:
      case GGUF_TYPE.INT8:
      case GGUF_TYPE.BOOL:
        this.off += 1;
        break;
      case GGUF_TYPE.UINT16:
      case GGUF_TYPE.INT16:
        this.off += 2;
        break;
      case GGUF_TYPE.UINT32:
      case GGUF_TYPE.INT32:
      case GGUF_TYPE.FLOAT32:
        this.off += 4;
        break;
      case GGUF_TYPE.UINT64:
      case GGUF_TYPE.INT64:
      case GGUF_TYPE.FLOAT64:
        this.off += 8;
        break;
      case GGUF_TYPE.STRING: {
        const len = this.u64();
        this.off += len;
        break;
      }
      case GGUF_TYPE.ARRAY: {
        const et = this.u32();
        const n = this.u64();
        for (let i = 0; i < n; i++) this.skipValue(et);
        break;
      }
      default:
        throw new Error(`unknown GGUF type ${type}`);
    }
  }

  readValue(type: number): unknown {
    switch (type) {
      case GGUF_TYPE.UINT8:
        return this.u8();
      case GGUF_TYPE.INT8:
        this.require(1);
        return this.buf.readInt8(this.off++);
      case GGUF_TYPE.UINT16:
        this.require(2);
        {
          const v = this.buf.readUInt16LE(this.off);
          this.off += 2;
          return v;
        }
      case GGUF_TYPE.INT16:
        this.require(2);
        {
          const v = this.buf.readInt16LE(this.off);
          this.off += 2;
          return v;
        }
      case GGUF_TYPE.UINT32:
        return this.u32();
      case GGUF_TYPE.INT32:
        return this.i32();
      case GGUF_TYPE.FLOAT32:
        return this.f32();
      case GGUF_TYPE.BOOL:
        return this.bool();
      case GGUF_TYPE.STRING:
        return this.string();
      case GGUF_TYPE.UINT64:
        return this.u64();
      case GGUF_TYPE.INT64:
        this.require(8);
        {
          const v = Number(this.buf.readBigInt64LE(this.off));
          this.off += 8;
          return v;
        }
      case GGUF_TYPE.FLOAT64:
        this.require(8);
        {
          const v = this.buf.readDoubleLE(this.off);
          this.off += 8;
          return v;
        }
      case GGUF_TYPE.ARRAY: {
        const et = this.u32();
        const n = this.u64();
        const arr: unknown[] = [];
        for (let i = 0; i < n; i++) arr.push(this.readValue(et));
        return arr;
      }
      default:
        throw new Error(`unknown GGUF type ${type}`);
    }
  }
}

/**
 * Read `general.architecture` from a GGUF header (metadata only).
 * Returns null if the file is missing, truncated, or not GGUF.
 */
export function readGgufArchitecture(modelPath: string): string | null {
  if (!existsSync(modelPath)) return null;
  let st;
  try {
    st = statSync(modelPath);
  } catch {
    return null;
  }
  // Metadata is near the start; 8MB is enough for typical headers.
  const n = Math.min(st.size, 8 * 1024 * 1024);
  const buf = Buffer.alloc(n);
  const fd = openSync(modelPath, "r");
  try {
    readSync(fd, buf, 0, n, 0);
  } finally {
    closeSync(fd);
  }

  try {
    const r = new BufReader(buf);
    if (r.u32() !== GGUF_MAGIC) return null;
    const version = r.u32();
    if (version < 2 || version > 3) {
      // Still try - some writers use nearby versions
    }
    r.u64(); // tensor_count
    const kvCount = r.u64();
    for (let i = 0; i < kvCount; i++) {
      const key = r.string();
      const vtype = r.u32();
      if (key === "general.architecture") {
        const val = r.readValue(vtype);
        return typeof val === "string" ? val : String(val);
      }
      r.skipValue(vtype);
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Probe a llama.cpp binary for support of a model architecture name.
 * Looks for the architecture identifier in the binary and sibling libraries
 * (modern macOS releases ship a tiny `llama-server` stub; arch strings live in
 * `libllama*.dylib` / `libllama-common*.dylib`).
 * This is capability detection - not a release-tag check.
 */
export function llamaBinarySupportsArchitecture(
  llamaBin: string,
  architecture: string,
): boolean {
  if (!llamaBin || !existsSync(llamaBin) || !architecture) return false;
  const arch = architecture.toLowerCase().trim();
  if (!arch) return false;

  const needle = Buffer.from(arch, "utf8");
  const isIdent = (b: number) =>
    (b >= 0x30 && b <= 0x39) ||
    (b >= 0x41 && b <= 0x5a) ||
    (b >= 0x61 && b <= 0x7a) ||
    b === 0x5f;

  const fileHasArchToken = (path: string): boolean => {
    let st;
    try {
      st = statSync(path);
    } catch {
      return false;
    }
    if (!st.isFile() && !st.isSymbolicLink()) {
      // stat follows symlinks on most platforms for isFile; keep reading anyway.
    }
    // Scan up to 64MB per artifact.
    const n = Math.min(st.size, 64 * 1024 * 1024);
    if (n <= 0) return false;
    const buf = Buffer.alloc(n);
    const fd = openSync(path, "r");
    try {
      readSync(fd, buf, 0, n, 0);
    } finally {
      closeSync(fd);
    }
    let idx = buf.indexOf(needle);
    while (idx >= 0) {
      const beforeOk = idx === 0 || !isIdent(buf[idx - 1]!);
      const after = idx + needle.length;
      const afterOk = after >= buf.length || !isIdent(buf[after]!);
      if (beforeOk && afterOk) return true;
      idx = buf.indexOf(needle, idx + 1);
    }
    return false;
  };

  if (fileHasArchToken(llamaBin)) return true;

  // Thin launcher stubs: also scan release-dir shared libraries.
  const dir = dirname(llamaBin);
  let names: string[] = [];
  try {
    names = readdirSync(dir);
  } catch {
    return false;
  }
  const interesting = names.filter((name) => {
    const lower = name.toLowerCase();
    return (
      lower.startsWith("libllama") ||
      lower.startsWith("libggml") ||
      /^llama-.*\.(dylib|so(\.\d+)*)$/i.test(name)
    );
  });
  // Prefer larger / versioned libs first (stubs are tiny).
  interesting.sort((a, b) => {
    try {
      return statSync(join(dir, b)).size - statSync(join(dir, a)).size;
    } catch {
      return 0;
    }
  });
  for (const name of interesting) {
    if (fileHasArchToken(join(dir, name))) return true;
  }
  return false;
}

export function requiredArchitectureForPreset(
  presetId: string,
): string | null {
  const key = presetId.toLowerCase().replace(/-sharded$/i, "");
  return PRESET_REQUIRED_ARCHITECTURE[key] ?? null;
}

/**
 * Whether a preset can run on the given llama-server binary.
 * Ungated presets (no required arch) are always available.
 */
export function isPresetAvailableOnBinary(
  presetId: string,
  llamaBin: string | null,
): PresetAvailability {
  const id = presetId.toLowerCase().replace(/-sharded$/i, "");
  const arch = requiredArchitectureForPreset(id);
  if (!arch) {
    return { id, available: true, architecture: null };
  }
  if (!llamaBin || !existsSync(llamaBin)) {
    return {
      id,
      available: false,
      architecture: arch,
      reason: NEWER_LLAMA_RUNTIME_REASON,
    };
  }
  const ok = llamaBinarySupportsArchitecture(llamaBin, arch);
  if (ok) {
    return { id, available: true, architecture: arch };
  }
  return {
    id,
    available: false,
    architecture: arch,
    reason: NEWER_LLAMA_RUNTIME_REASON,
  };
}

/**
 * Throw if the model path / preset cannot load on this llama binary.
 * Never falls back to another model.
 */
export function assertModelLoadable(opts: {
  modelId: string;
  modelPath: string;
  llamaBin: string | null;
}): void {
  const presetArch = requiredArchitectureForPreset(opts.modelId);
  const fileArch = readGgufArchitecture(opts.modelPath);
  // Gate Laguna (preset or GGUF). Other arches use llama's native errors.
  const needArch =
    presetArch ||
    (fileArch && fileArch.toLowerCase() === "laguna" ? "laguna" : null);
  if (!needArch) return;

  if (
    opts.llamaBin &&
    llamaBinarySupportsArchitecture(opts.llamaBin, needArch)
  ) {
    return;
  }

  const detail = fileArch ? ` GGUF architecture="${fileArch}".` : "";
  throw new Error(
    `Model "${opts.modelId}" is unavailable: ${NEWER_LLAMA_RUNTIME_REASON}${detail} ` +
      `Install a llama.cpp build that supports "${needArch}" and set LLAMA_SERVER_BIN ` +
      `(keep Manthan's pinned LLAMA_RELEASE unchanged until that release is validated). ` +
      `Never auto-switched - set MODEL=devstral-small-2507 explicitly to use Devstral.`,
  );
}

/** Availability map for all known gated + listed presets. */
export function listPresetAvailability(
  presetIds: string[],
  llamaBin: string | null,
): PresetAvailability[] {
  return presetIds.map((id) => isPresetAvailableOnBinary(id, llamaBin));
}
