import { describe, expect, test } from "bun:test";
import {
  checksumMatches,
  pickRuntimeLaneId,
  userFacingRuntimeLabel,
  versionProbeIndicatesLoadable,
} from "./runtime-lane";

describe("pickRuntimeLaneId", () => {
  test("Sequoia 15 → macos15 lane", () => {
    expect(pickRuntimeLaneId("15.6.1", "arm64")).toBe(
      "manthan-macos15-arm64",
    );
    expect(pickRuntimeLaneId("15.0", "x64")).toBe("manthan-macos15-x64");
  });

  test("macOS 26 → macos26 lane", () => {
    expect(pickRuntimeLaneId("26.0", "arm64")).toBe("manthan-macos26-arm64");
    expect(pickRuntimeLaneId("26.1", "x64")).toBe("manthan-macos26-x64");
  });
});

describe("userFacingRuntimeLabel", () => {
  test("enterprise copy has no engine brands", () => {
    const label = userFacingRuntimeLabel({
      hostVersion: "15.6",
      arch: "arm64",
      ramTotalGb: 8,
    });
    expect(label).toContain("macOS 15");
    expect(label).toContain("Apple Silicon");
    expect(label).toContain("8GB");
    expect(label.toLowerCase()).not.toContain("llama");
    expect(label.toLowerCase()).not.toContain("brew");
    expect(label.toLowerCase()).not.toContain("metal");
  });
});

describe("versionProbeIndicatesLoadable", () => {
  test("exit 0 is loadable", () => {
    expect(versionProbeIndicatesLoadable(0, "version: 1.2.3")).toBe(true);
  });

  test("dyld OS mismatch is not loadable even if path mentions binary", () => {
    expect(
      versionProbeIndicatesLoadable(
        134,
        "dyld[123]: /opt/tester/.infer-pool/runtime/llama-server: built for macOS 26.0 which is newer than running OS",
      ),
    ).toBe(false);
  });

  test("non-zero exit with binary path in stderr is not loadable", () => {
    expect(
      versionProbeIndicatesLoadable(
        1,
        "failed to exec /opt/homebrew/bin/llama-server",
      ),
    ).toBe(false);
  });
});

describe("checksumMatches", () => {
  test("case-insensitive hex equality", () => {
    const a = "a".repeat(64);
    expect(checksumMatches(a, a.toUpperCase())).toBe(true);
    expect(checksumMatches(a, "b".repeat(64))).toBe(false);
    expect(checksumMatches("", a)).toBe(false);
  });
});
