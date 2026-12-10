import { describe, expect, test } from "bun:test";
import {
  cliUpdateFailedAction,
  formatManthanError,
  mapUnknownToManthanError,
  manthanError,
  ManthanUserError,
} from "./manthan-cli-errors";
import { productText } from "./product-text";

describe("manthanError catalog", () => {
  test("CLI_UPDATE_FAILED: a public build points at the public releases", () => {
    const pub = cliUpdateFailedAction("public");
    expect(pub).toContain("github.com/Manthan-Labs-AI/manthan-run/releases");
    expect(pub).not.toMatch(new RegExp(["Enterprise", ["My", "computers"].join(" ")].join("|")));
    // The default follows this build's text (a source checkout is a development build).
    expect(manthanError("CLI_UPDATE_FAILED").action).toBe(cliUpdateFailedAction());
  });

  test("actions that name where to get help come from the build's product text", () => {
    for (const code of ["RUNTIME_INSTALL_FAILED", "RUNTIME_LIBRARY_MISSING", "AUTH_FAILED", "CLI_UPDATE_FAILED"] as const) {
      expect(manthanError(code).action).toBe(productText().errorActions[code] ?? "");
    }
    expect(manthanError("AUTH_FAILED", { action: "custom" }).action).toBe("custom");
  });

  test("MEMORY_TOO_LOW has title + action", () => {
    const e = manthanError("MEMORY_TOO_LOW");
    expect(e.code).toBe("MEMORY_TOO_LOW");
    expect(e.title.toLowerCase()).toContain("memory");
    expect(e.action.length).toBeGreaterThan(10);
  });

  test("quiet format omits code/detail", () => {
    const e = manthanError("RUNTIME_OS_MISMATCH", { detail: "minos 26" });
    const quiet = formatManthanError(e, false);
    expect(quiet).not.toContain("RUNTIME_OS_MISMATCH");
    expect(quiet).not.toContain("minos");
    expect(quiet).toContain("What to do:");
  });

  test("verbose format includes code + detail", () => {
    const e = manthanError("RUNTIME_OS_MISMATCH", { detail: "host=15.6" });
    const v = formatManthanError(e, true);
    expect(v).toContain("Code: RUNTIME_OS_MISMATCH");
    expect(v).toContain("host=15.6");
  });
});

describe("mapUnknownToManthanError", () => {
  test("maps OS mismatch strings", () => {
    const e = mapUnknownToManthanError(
      new Error("built for macOS 26.0 newer than running OS"),
    );
    expect(e.code).toBe("RUNTIME_OS_MISMATCH");
  });

  test("maps start failures", () => {
    const e = mapUnknownToManthanError(
      new Error("RUNTIME_START_FAILED: inference process exited (code 134)"),
    );
    expect(e.code).toBe("RUNTIME_START_FAILED");
  });

  test("passes through ManthanUserError", () => {
    const orig = manthanError("AUTH_FAILED");
    const e = mapUnknownToManthanError(new ManthanUserError(orig));
    expect(e.code).toBe("AUTH_FAILED");
  });

  test("never leaks brew/llama in quiet titles", () => {
    const e = mapUnknownToManthanError(
      new Error("brew install llama.cpp failed"),
    );
    expect(e.title.toLowerCase()).not.toContain("brew");
    expect(e.title.toLowerCase()).not.toContain("llama");
  });
});
