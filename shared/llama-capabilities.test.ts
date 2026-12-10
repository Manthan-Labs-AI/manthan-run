import { describe, expect, test } from "bun:test";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import {
  assertModelLoadable,
  isPresetAvailableOnBinary,
  llamaBinarySupportsArchitecture,
  NEWER_LLAMA_RUNTIME_REASON,
  readGgufArchitecture,
  requiredArchitectureForPreset,
} from "./llama-capabilities";

/** Minimal GGUF v3 header with general.architecture = arch. */
function writeTinyGguf(path: string, arch: string) {
  const parts: Buffer[] = [];
  const pushU32 = (n: number) => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n);
    parts.push(b);
  };
  const pushU64 = (n: number) => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(n));
    parts.push(b);
  };
  const pushStr = (s: string) => {
    const raw = Buffer.from(s, "utf8");
    pushU64(raw.length);
    parts.push(raw);
  };

  pushU32(0x46554747); // GGUF
  pushU32(3); // version
  pushU64(0); // tensor_count
  pushU64(1); // kv_count
  pushStr("general.architecture");
  pushU32(8); // STRING
  pushStr(arch);

  writeFileSync(path, Buffer.concat(parts));
}

describe("llama-capabilities", () => {
  test("requiredArchitectureForPreset gates North + Laguna", () => {
    expect(requiredArchitectureForPreset("north-mini-code-1.0")).toBe(
      "cohere2moe",
    );
    expect(requiredArchitectureForPreset("north-mini-code-1.0-iq3")).toBe(
      "cohere2moe",
    );
    expect(requiredArchitectureForPreset("laguna-xs-2.1")).toBe("laguna");
    expect(requiredArchitectureForPreset("laguna-xs")).toBe("laguna");
    expect(requiredArchitectureForPreset("glm-4.7-flash")).toBe("deepseek2");
    expect(requiredArchitectureForPreset("glm-4.7-flash-iq3")).toBe("deepseek2");
    expect(requiredArchitectureForPreset("devstral-small-2507")).toBeNull();
  });

  test("readGgufArchitecture reads general.architecture", () => {
    const dir = mkdtempSync(join(tmpdir(), "gguf-"));
    const path = join(dir, "m.gguf");
    try {
      writeTinyGguf(path, "laguna");
      expect(readGgufArchitecture(path)).toBe("laguna");
      writeTinyGguf(path, "llama");
      expect(readGgufArchitecture(path)).toBe("llama");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("llamaBinarySupportsArchitecture finds token boundaries", () => {
    const dir = mkdtempSync(join(tmpdir(), "bin-"));
    const path = join(dir, "fake-llama");
    try {
      writeFileSync(path, Buffer.from("xx\0laguna\0yy lagunafake zz"));
      expect(llamaBinarySupportsArchitecture(path, "laguna")).toBe(true);
      writeFileSync(path, Buffer.from("only lagunafake here"));
      expect(llamaBinarySupportsArchitecture(path, "laguna")).toBe(false);
      writeFileSync(path, Buffer.from("nope"));
      expect(llamaBinarySupportsArchitecture(path, "laguna")).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("llamaBinarySupportsArchitecture scans sibling libllama dylibs", () => {
    const dir = mkdtempSync(join(tmpdir(), "bin-"));
    const stub = join(dir, "llama-server");
    const lib = join(dir, "libllama.0.dylib");
    try {
      writeFileSync(stub, Buffer.from("thin launcher stub"));
      writeFileSync(lib, Buffer.from("xx\0laguna\0yy"));
      expect(llamaBinarySupportsArchitecture(stub, "laguna")).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("isPresetAvailableOnBinary disables Laguna without arch support", () => {
    const dir = mkdtempSync(join(tmpdir(), "bin-"));
    const path = join(dir, "fake-llama");
    try {
      writeFileSync(path, Buffer.from("llama cpp without the arch"));
      const gated = isPresetAvailableOnBinary("laguna-xs-2.1", path);
      expect(gated.available).toBe(false);
      expect(gated.reason).toBe(NEWER_LLAMA_RUNTIME_REASON);

      writeFileSync(path, Buffer.from("supports\0laguna\0arch"));
      expect(isPresetAvailableOnBinary("laguna-xs-2.1", path).available).toBe(
        true,
      );
      expect(isPresetAvailableOnBinary("devstral-small-2507", path).available).toBe(
        true,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("assertModelLoadable never falls back - throws for Laguna", () => {
    const dir = mkdtempSync(join(tmpdir(), "assert-"));
    const modelPath = join(dir, "Laguna.gguf");
    const binPath = join(dir, "llama-server");
    try {
      writeTinyGguf(modelPath, "laguna");
      writeFileSync(binPath, Buffer.from("old binary"));
      expect(() =>
        assertModelLoadable({
          modelId: "laguna-xs-2.1",
          modelPath,
          llamaBin: binPath,
        }),
      ).toThrow(NEWER_LLAMA_RUNTIME_REASON);
      expect(() =>
        assertModelLoadable({
          modelId: "laguna-xs-2.1",
          modelPath,
          llamaBin: binPath,
        }),
      ).not.toThrow(/devstral-small-2507\.gguf/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
