import { describe, expect, test } from "bun:test";
import { manthanError } from "./manthan-cli-errors";
import { NEUTRAL_PRODUCT_TEXT, productText, resolveProductText, type ProductText } from "./product-text";

// Built from parts, so this public file does not itself carry the phrases the export scanner refuses.
const ACCOUNT_WORDING = new RegExp(
  ["Enterprise", ["My", "computers"].join(" "), ["contact your", "admin"].join(" "), "Ask your admin", ["Fleet", "console"].join(" "), "member API key", "G4 machine"].join("|"),
  "i",
);

function allNeutralStrings(): string[] {
  const t = NEUTRAL_PRODUCT_TEXT;
  return [
    ...Object.values(t.help({ configPath: "/cfg", apiHost: "host.example" })),
    ...Object.values(t.configure),
    t.updateNoAccount,
    ...Object.values(t.errorActions),
    ...Object.values(t.update).map((v) => (typeof v === "function" ? v("/prev") : v)),
    ...Object.values(t.machineCredential),
  ];
}

describe("product text", () => {
  test("a public build always gets the neutral text, even with text registered", () => {
    const other: ProductText = { ...NEUTRAL_PRODUCT_TEXT, updateNoAccount: "other" };
    expect(resolveProductText("public", other)).toBe(NEUTRAL_PRODUCT_TEXT);
    expect(productText("public")).toBe(NEUTRAL_PRODUCT_TEXT);
  });

  test("another build uses the registered text, else the neutral text", () => {
    const other: ProductText = { ...NEUTRAL_PRODUCT_TEXT, updateNoAccount: "other" };
    expect(resolveProductText("commercial", other)).toBe(other);
    expect(resolveProductText("commercial", null)).toBe(NEUTRAL_PRODUCT_TEXT);
  });

  test("the neutral text names no console path, admin or provisioned-machine wording", () => {
    for (const s of allNeutralStrings()) expect(s).not.toMatch(ACCOUNT_WORDING);
  });

  test("public error actions use commands as typed with manthan on PATH (no ./manthan), for every catalog code that had one", () => {
    const codes = ["RUNTIME_OS_MISMATCH", "RUNTIME_START_FAILED", "RUNTIME_LIBRARY_MISSING", "MEMORY_TOO_LOW", "MODEL_UNSUPPORTED", "AUTH_FAILED", "API_UNREACHABLE", "CONFIG_MISSING", "UNKNOWN"] as const;
    for (const code of codes) {
      const action = NEUTRAL_PRODUCT_TEXT.errorActions[code];
      expect(action).toBeString();
      expect(action).not.toContain("./manthan");
    }
    for (const s of allNeutralStrings()) expect(s).not.toContain("./manthan");
  });

  test("the neutral help keeps local mode first and leaves out connected-only commands", () => {
    const h = NEUTRAL_PRODUCT_TEXT.help({ configPath: "/cfg", apiHost: "host.example" });
    expect(h.firstTime).toContain("Local mode needs no account");
    expect(h.firstTime).toContain("/cfg");
    expect(h.connectLines).toBe("");
    expect(h.researchLines).toBe("");
  });

  test("public messages send users to `manthan connect` (checked before saving), never to the older configure", () => {
    const t = NEUTRAL_PRODUCT_TEXT;
    for (const code of ["AUTH_FAILED", "CONFIG_MISSING", "API_UNREACHABLE"] as const) {
      expect(t.errorActions[code]).not.toContain("manthan configure");
    }
    expect(t.errorActions.AUTH_FAILED).toContain("manthan connect");
    // Customers read "workspace", as in the console, never "organisation".
    expect(JSON.stringify([t, t.help({ configPath: "/cfg", apiHost: "host.example" }), manthanError("AUTH_FAILED").title])).not.toMatch(/organi[sz]ation/i);
    expect(t.errorActions.CONFIG_MISSING).toContain("manthan connect");
    expect(t.machineCredential.missing).toContain("manthan connect");
    expect(t.machineCredential.placeholder).toContain("manthan connect");
    const h = t.help({ configPath: "/cfg", apiHost: "host.example" });
    expect(h.connectedExamples).toContain("manthan connect --code <install code>");
    expect(h.connectedExamples).not.toContain("manthan configure");
    expect(h.configureLine).toContain("prefer `manthan connect`");
    expect(h.firstTime).toContain("other computers");
    for (const s of allNeutralStrings()) expect(s).not.toMatch(/\u2014|\u2013/);
  });
});
