import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { agentVersionHelloFields } from "./agent-version";

describe("agent version in the hello", () => {
  test("a released build reports its compiled version", () => {
    expect(agentVersionHelloFields("0.1.10")).toEqual({ agentVersion: "0.1.10" });
    expect(agentVersionHelloFields(" 0.1.10-rc.1 ")).toEqual({ agentVersion: "0.1.10-rc.1" });
  });

  test("a source checkout (no compiled version) sends no field", () => {
    expect(agentVersionHelloFields(null)).toEqual({});
    expect(agentVersionHelloFields("")).toEqual({});
    // Running these tests from source: nothing is compiled in.
    expect(agentVersionHelloFields()).toEqual({});
  });

  test("the hello spreads the version fields; nothing else uses them", () => {
    const src = readFileSync(join(import.meta.dir, "index.ts"), "utf8");
    const hello = src.slice(src.indexOf("function helloPayload()"), src.indexOf("function stopRuntime("));
    expect(hello).toContain("...agentVersionHelloFields(),");
    expect(src.split("agentVersionHelloFields(").length - 1).toBe(1);
  });
});
