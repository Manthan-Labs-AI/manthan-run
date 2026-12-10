import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { EMBEDDED_NOTICES } from "./manthan-notices-bundle";
import { NO_EMBEDDED_NOTICES, cmdLicenses, licensesText } from "./manthan-notices";
import { parseCli } from "./manthan-node";

describe("manthan licenses", () => {
  test("the committed bundle is the empty development stub", () => {
    expect(EMBEDDED_NOTICES).toBe("");
    expect(readFileSync(join(import.meta.dir, "manthan-notices-bundle.ts"), "utf8")).toContain('export const EMBEDDED_NOTICES: string = "";');
  });

  test("a development build says where the notices are", () => {
    expect(licensesText("")).toBe(`${NO_EMBEDDED_NOTICES}\n`);
    let out = "";
    cmdLicenses((s) => (out += s));
    expect(out).toBe(`${NO_EMBEDDED_NOTICES}\n`);
  });

  test("a release build prints the embedded notices unchanged", () => {
    expect(licensesText("# Third-party notices\n\nbody\n")).toBe("# Third-party notices\n\nbody\n");
    expect(licensesText("no trailing newline")).toBe("no trailing newline\n");
  });

  test("`licenses` and `--licenses` parse to the licenses command; other commands are unchanged", () => {
    expect(parseCli(["licenses"]).command).toBe("licenses");
    expect(parseCli(["--licenses"]).command).toBe("licenses");
    expect(parseCli(["doctor"]).command).toBe("doctor");
    expect(parseCli(["--version"]).command).toBe("version");
    expect(() => parseCli(["licence"])).toThrow(/Unknown command/);
  });
});
