import { describe, expect, test } from "bun:test";
import {
  formatCtxTokens,
  formatParamsLabel,
  mergeModelProduct,
  normalizeModelProduct,
  productDisplayName,
} from "./model-product";

describe("model-product", () => {
  test("normalize drops junk and keeps enums", () => {
    const p = normalizeModelProduct({
      displayName: " Qwen ",
      architectureType: "moe",
      lifecycle: "stable",
      claudeTested: true,
      nonsense: 1,
      categories: ["Coding", "", "Agents"],
    });
    expect(p.displayName).toBe("Qwen");
    expect(p.architectureType).toBe("moe");
    expect(p.lifecycle).toBe("stable");
    expect(p.claudeTested).toBe(true);
    expect(p.categories).toEqual(["Coding", "Agents"]);
    expect((p as { nonsense?: unknown }).nonsense).toBeUndefined();
  });

  test("merge patches without wiping unset keys", () => {
    const base = normalizeModelProduct({
      claudeCompatible: true,
      nativeTools: true,
      lifecycle: "stable",
    });
    const next = mergeModelProduct(base, { claudeTested: true });
    expect(next.claudeCompatible).toBe(true);
    expect(next.nativeTools).toBe(true);
    expect(next.claudeTested).toBe(true);
    expect(next.lifecycle).toBe("stable");
  });

  test("merge clears fields with null, empty string, or empty array", () => {
    const base = normalizeModelProduct({
      lifecycle: "stable",
      architectureType: "moe",
      categories: ["Coding", "Agents"],
      description: "hello",
      claudeTested: true,
    });
    const cleared = mergeModelProduct(base, {
      lifecycle: null,
      architectureType: "",
      categories: [],
      description: null,
    });
    expect(cleared.lifecycle).toBeUndefined();
    expect(cleared.architectureType).toBeUndefined();
    expect(cleared.categories).toBeUndefined();
    expect(cleared.description).toBeUndefined();
    expect(cleared.claudeTested).toBe(true);
  });

  test("format helpers", () => {
    expect(formatCtxTokens(131072)).toBe("128K");
    expect(
      formatParamsLabel({
        totalParamsB: 30,
        activeParamsB: 3,
        architectureType: "moe",
      }),
    ).toBe("30B MoE · ~3B active");
    expect(productDisplayName({ displayName: "Nice" }, "fallback")).toBe(
      "Nice",
    );
  });
});
