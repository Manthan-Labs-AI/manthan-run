import { describe, expect, test } from "bun:test";
import { mapUnknownToManthanError } from "../../../shared/manthan-cli-errors";
import { nonPortableLibs } from "../../../scripts/llama-portable-check";
import {
  createOutputTail,
  isRuntimeLibraryMissing,
  missingDylibFromOutput,
  runtimeLibraryMissingMessage,
} from "./llama-startup-diagnosis";

// What a Mac without Homebrew openssl@3 printed for the b11146-slotckpt1 pin.
const DYLD = `[llama] waiting for llama at http://127.0.0.1:8081… 0s
dyld[61185]: Library not loaded: /opt/homebrew/opt/openssl@3/lib/libssl.3.dylib
  Referenced from: <BFBFDB1D-FA4C-308C-A083-AC8C4A775674> /opt/tester/.infer-pool/bin/llama-b11146-slotckpt1/llama-server
  Reason: tried: '/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib' (no such file)`;

describe("llama startup diagnosis", () => {
  test("names the missing library from dyld output", () => {
    expect(missingDylibFromOutput(DYLD)).toBe("/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib");
    expect(missingDylibFromOutput("ggml_metal_init: error: failed to allocate buffer")).toBeNull();
  });

  test("a missing library is its own error, not memory advice, and is not retried", () => {
    const err = new Error(runtimeLibraryMissingMessage("/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib"));
    expect(isRuntimeLibraryMissing(err)).toBe(true);
    expect(isRuntimeLibraryMissing(new Error("RUNTIME_START_FAILED: inference process exited (code 134)"))).toBe(false);
    const mapped = mapUnknownToManthanError(err, { verbose: true });
    expect(mapped.code).toBe("RUNTIME_LIBRARY_MISSING");
    expect(mapped.action).not.toMatch(/Free memory|smaller model/);
    // Quiet mode names no engine internals.
    expect(mapUnknownToManthanError(err).title).not.toMatch(/dyld|llama|brew|openssl/i);
  });

  test("a plain exit 134 still maps to the start failure", () => {
    expect(mapUnknownToManthanError(new Error("RUNTIME_START_FAILED: inference process exited (code 134)")).code).toBe("RUNTIME_START_FAILED");
  });

  test("output tail keeps only the most recent text", () => {
    const t = createOutputTail(10);
    t.push("0123456789");
    t.push("abc");
    expect(t.text()).toBe("3456789abc");
  });
});

describe("pin portability check", () => {
  test("flags Homebrew and other non-system links, allows system and own files", () => {
    const otool = `/x/llama-server:
	@rpath/libllama.0.dylib (compatibility version 0.0.0, current version 0.0.0)
	@loader_path/libggml.0.dylib (compatibility version 0.0.0, current version 0.0.0)
	/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib (compatibility version 3.0.0, current version 3.0.0)
	/usr/local/lib/libfoo.dylib (compatibility version 1.0.0, current version 1.0.0)
	/System/Library/Frameworks/Metal.framework/Versions/A/Metal (compatibility version 1.0.0, current version 1.0.0)
	/usr/lib/libc++.1.dylib (compatibility version 1.0.0, current version 1.0.0)`;
    expect(nonPortableLibs(otool)).toEqual(["/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib", "/usr/local/lib/libfoo.dylib"]);
  });
});
