import { describe, expect, test } from "bun:test";
import { isHuggingFaceHost } from "./hf-host";

describe("isHuggingFaceHost (download token is attached on this check)", () => {
  test("accepts Hugging Face hosts and their subdomains", () => {
    for (const url of [
      "https://huggingface.co/org/repo/resolve/main/model.gguf",
      "https://hf.co/org/repo",
      "https://cdn-lfs.huggingface.co/repos/aa/bb/file",
      "https://cas-bridge.xethub.hf.co/xet-bridge-us/abc",
      "https://cdn.hf.co/x",
      "https://HuggingFace.co/org/repo",
    ]) {
      expect(isHuggingFaceHost(url)).toBe(true);
    }
  });

  test("refuses look-alike hosts and names that only appear in the path or query", () => {
    for (const url of [
      "https://hf.co.example.org/org/repo/model.gguf",
      "https://huggingface.co.example.org/x",
      "https://nothf.co/x",
      "https://evilhuggingface.co/x",
      "https://example.org/huggingface.co/model.gguf",
      "https://example.org/x?mirror=hf.co",
      "https://user@example.org/hf.co",
      "not a url",
      "",
    ]) {
      expect(isHuggingFaceHost(url)).toBe(false);
    }
  });
});
