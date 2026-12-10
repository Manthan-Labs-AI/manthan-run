import { describe, expect, test } from "bun:test";
import {
  keepLlamaEnabled,
  normalizePeerList,
  normalizeSplit,
  parseLlamaArgs,
  perSlotContextTokens,
} from "./keep-llama";

describe("keep-llama helpers", () => {
  test("normalizePeerList trims and drops empties", () => {
    expect(normalizePeerList(" 192.0.2.8:1 , ,198.51.100.1:2 ")).toBe(
      "192.0.2.8:1,198.51.100.1:2",
    );
  });

  test("normalizeSplit", () => {
    expect(normalizeSplit("30.4, 17")).toBe("30.4,17");
  });

  test("parseLlamaArgs extracts flags", () => {
    const a = parseLlamaArgs(
      "/bin/llama-server --rpc 192.0.2.8:62664 --tensor-split 30.4,17 -m /models/Laguna.gguf --port 8080 -c 16384",
    );
    expect(a).toEqual({
      modelPath: "/models/Laguna.gguf",
      port: 8080,
      rpcPeers: "192.0.2.8:62664",
      tensorSplit: "30.4,17",
      ctx: 16384,
      parallel: undefined,
    });
  });

  test("per-slot context is -c divided by --parallel, default 1", () => {
    const launched = parseLlamaArgs(
      "/bin/llama-server -m /models/qwen.gguf -c 131072 --parallel 1",
    );
    expect(launched.ctx).toBe(131_072);
    expect(launched.parallel).toBe(1);
    expect(perSlotContextTokens(launched.ctx!, launched.parallel)).toBe(131_072);
    expect(perSlotContextTokens(131_072, 2)).toBe(65_536);
    expect(perSlotContextTokens(131_072, undefined)).toBe(131_072);
  });

  test("keepLlamaEnabled reads env", () => {
    const prev = process.env.MANTHAN_KEEP_LLAMA;
    delete process.env.MANTHAN_KEEP_LLAMA;
    delete process.env.LLAMA_KEEP;
    expect(keepLlamaEnabled()).toBe(false);
    process.env.MANTHAN_KEEP_LLAMA = "1";
    expect(keepLlamaEnabled()).toBe(true);
    process.env.MANTHAN_KEEP_LLAMA = "0";
    expect(keepLlamaEnabled()).toBe(false);
    if (prev === undefined) delete process.env.MANTHAN_KEEP_LLAMA;
    else process.env.MANTHAN_KEEP_LLAMA = prev;
  });
});
