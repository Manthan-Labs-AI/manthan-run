import { describe, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  downloadChecked,
  MLX_RUNTIME_LOCK,
  mlxChatTemplateUrl,
  mlxFileUrl,
  mlxPipInstallArgv,
  mlxRequirementsText,
  mlxWeightsVerified,
  pullMlxWeights,
  wheelNameVersion,
  wheelUrl,
} from "./manthan-mlx-install";
import { MLX_CHAT_TEMPLATE_FILE, type MlxQualification } from "../shared/mac-mlx";
import { MLX_PIP_PINS, mlxChatTemplateArgs, mlxServeArgv, mlxCacheLimitArgs } from "../apps/agent/src/mlx-runtime";

const sha = (b: string) => createHash("sha256").update(b).digest("hex");

describe("runtime lock", () => {
  test("the lock holds the product pins and only pinned wheels with sha256", () => {
    const byName = new Map(MLX_RUNTIME_LOCK.wheels.map((w) => [wheelNameVersion(w.file).name.toLowerCase().replace(/_/g, "-"), wheelNameVersion(w.file).version]));
    expect(byName.get("mlx")).toBe(MLX_PIP_PINS.mlx);
    expect(byName.get("mlx-metal")).toBe(MLX_PIP_PINS["mlx-metal"]);
    expect(byName.get("mlx-lm")).toBe(MLX_PIP_PINS["mlx-lm"]);
    expect(byName.get("huggingface-hub")).toBe(MLX_PIP_PINS.huggingface_hub);
    expect(MLX_RUNTIME_LOCK.wheels.length).toBe(38);
    for (const w of MLX_RUNTIME_LOCK.wheels) {
      expect(w.sha256, w.file).toMatch(/^[0-9a-f]{64}$/);
      expect(w.file.endsWith(".whl")).toBe(true);
      // macOS 14+ arm64, Python 3.12, or pure: nothing for another platform.
      expect(/none-any|macosx_\d+_\d+_(arm64|universal2)/.test(w.file), w.file).toBe(true);
    }
    expect(MLX_RUNTIME_LOCK.python.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(MLX_RUNTIME_LOCK.python.url).toContain("cpython-3.12.15+20261009-aarch64-apple-darwin-install_only.tar.gz");
  });

  test("pip installs only the checked folder, by hash, with no resolver", () => {
    const text = mlxRequirementsText();
    expect(text.split("\n").filter(Boolean).length).toBe(38);
    expect(text).toContain("mlx-lm==0.32.0 --hash=sha256:9a0f3843135fd88d36ad791f0d82210cdc4130c5c1cb5416f5f0c4b56a135778");
    expect(mlxPipInstallArgv("/py", "/w", "/r.txt")).toEqual(["/py", "-m", "pip", "install", "--no-index", "--find-links", "/w", "--require-hashes", "--no-deps", "--only-binary", ":all:", "-r", "/r.txt"]);
  });

  test("wheel address by python tag, first letter and project", () => {
    expect(wheelUrl("mlx_lm-0.32.0-py3-none-any.whl")).toBe("https://files.pythonhosted.org/packages/py3/m/mlx-lm/mlx_lm-0.32.0-py3-none-any.whl");
    expect(wheelUrl("mlx-0.32.3-cp312-cp312-macosx_14_0_arm64.whl")).toBe("https://files.pythonhosted.org/packages/cp312/m/mlx/mlx-0.32.3-cp312-cp312-macosx_14_0_arm64.whl");
  });
});

describe("checked downloads", () => {
  test("a match is moved into place; a mismatch keeps nothing", async () => {
    const dir = mkdtempSync(join(tmpdir(), "mlx-dl-"));
    const dest = join(dir, "f.bin");
    await downloadChecked("u", dest, { sizeBytes: 5, sha256: sha("hello") }, async (_u, d) => writeFileSync(d, "hello"));
    expect(readFileSync(dest, "utf8")).toBe("hello");
    const bad = join(dir, "g.bin");
    await expect(downloadChecked("u", bad, { sizeBytes: 5, sha256: sha("hello") }, async (_u, d) => writeFileSync(d, "HELLO"))).rejects.toThrow("did not match its pinned size and sha256");
    expect(existsSync(bad)).toBe(false);
    expect(existsSync(`${bad}.partial`)).toBe(false);
  });

  const q: MlxQualification = {
    status: "experimental",
    hfRepo: "org/repo",
    revision: "0123456789abcdef0123456789abcdef01234567",
    files: [
      { path: "config.json", sizeBytes: 2, sha256: null },
      { path: "model.safetensors", sizeBytes: 7, sha256: sha("weights") },
    ],
    toolCallQualified: false,
    preferred: "llamacpp",
    note: "test",
  };

  test("weights come from the pinned commit and are checked; offline refuses a missing file", async () => {
    const home = mkdtempSync(join(tmpdir(), "mlx-home-"));
    const env = { MANTHAN_HOME: home } as NodeJS.ProcessEnv;
    const urls: string[] = [];
    const body: Record<string, string> = { "config.json": "{}", "model.safetensors": "weights" };
    const dir = await pullMlxWeights({
      id: "m",
      qualification: q,
      env,
      log: () => {},
      download: async (url, dest) => {
        urls.push(url);
        writeFileSync(dest, body[url.split("/").pop()!]!);
      },
    });
    expect(urls).toEqual([mlxFileUrl(q, "config.json"), mlxFileUrl(q, "model.safetensors")]);
    expect(urls[1]).toBe("https://huggingface.co/org/repo/resolve/0123456789abcdef0123456789abcdef01234567/model.safetensors");
    expect(await mlxWeightsVerified(dir, q)).toEqual({ ok: true });
    // Present and checked: nothing is downloaded again, even offline.
    await pullMlxWeights({ id: "m", qualification: q, env: { ...env, MANTHAN_OFFLINE: "1" }, log: () => {}, download: async () => { throw new Error("no download"); } });
    const home2 = mkdtempSync(join(tmpdir(), "mlx-home-"));
    await expect(pullMlxWeights({ id: "m", qualification: q, env: { MANTHAN_HOME: home2, MANTHAN_OFFLINE: "1" }, log: () => {}, download: async () => {} })).rejects.toThrow("needs a download");
    // A changed (tampered) file offline: refused, and the message names the file.
    writeFileSync(join(dir, "model.safetensors"), "WEIGHTS");
    await expect(
      pullMlxWeights({ id: "m", qualification: q, env: { ...env, MANTHAN_OFFLINE: "1" }, log: () => {}, download: async () => { throw new Error("no download"); } }),
    ).rejects.toThrow("m (MLX): model.safetensors does not match its pinned size and sha256, so it was not used.");
  });

  test("a pinned chat template comes from its own commit, is checked, and is stored apart from the conversion's", async () => {
    const tpl = "{{ bos_token }}google";
    const qt: MlxQualification = {
      ...q,
      chatTemplate: { hfRepo: "google/m", revision: "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", path: "chat_template.jinja", sizeBytes: tpl.length, sha256: sha(tpl) },
    };
    const home = mkdtempSync(join(tmpdir(), "mlx-home-"));
    const urls: string[] = [];
    const body: Record<string, string> = { "config.json": "{}", "model.safetensors": "weights", "chat_template.jinja": tpl };
    const dir = await pullMlxWeights({
      id: "m",
      qualification: qt,
      env: { MANTHAN_HOME: home } as NodeJS.ProcessEnv,
      log: () => {},
      download: async (url, dest) => {
        urls.push(url);
        writeFileSync(dest, body[url.split("/").pop()!]!);
      },
    });
    expect(urls[2]).toBe("https://huggingface.co/google/m/resolve/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/chat_template.jinja");
    expect(urls[2]).toBe(mlxChatTemplateUrl(qt.chatTemplate!));
    expect(readFileSync(join(dir, MLX_CHAT_TEMPLATE_FILE), "utf8")).toBe(tpl);
    expect(existsSync(join(dir, "chat_template.jinja"))).toBe(false);
    expect(await mlxWeightsVerified(dir, qt)).toEqual({ ok: true });
    writeFileSync(join(dir, MLX_CHAT_TEMPLATE_FILE), tpl.replace("google", "GOOGLE"));
    expect(await mlxWeightsVerified(dir, qt)).toEqual({ ok: false, reason: `${MLX_CHAT_TEMPLATE_FILE} is missing or does not match its pinned sha256` });
    // A wrong download keeps nothing.
    const home2 = mkdtempSync(join(tmpdir(), "mlx-home-"));
    await expect(
      pullMlxWeights({
        id: "m",
        qualification: qt,
        env: { MANTHAN_HOME: home2 } as NodeJS.ProcessEnv,
        log: () => {},
        download: async (url, dest) => writeFileSync(dest, url.endsWith("chat_template.jinja") ? "tampered!!!!!!!!!!!" : body[url.split("/").pop()!]!),
      }),
    ).rejects.toThrow("did not match its pinned size and sha256");
  });

  test("an unpinned model is never downloaded", async () => {
    await expect(pullMlxWeights({ id: "m", qualification: { ...q, revision: "main" }, download: async () => {}, log: () => {} })).rejects.toThrow("MLX weights for m cannot be downloaded: the MLX conversion is not pinned to a full commit.");
  });
});

describe("agent MLX argv", () => {
  test("no cache-limit flag unless a local plan set one (account build unchanged)", () => {
    expect(mlxCacheLimitArgs({})).toEqual([]);
    expect(mlxCacheLimitArgs({ MANTHAN_MLX_CACHE_LIMIT_BYTES: "1073741824" })).toEqual(["--cache-limit-bytes", "1073741824"]);
    const argv = mlxServeArgv({ python: "/py", modelId: "m", modelPath: "/m", host: "127.0.0.1", port: 8080, ctx: 8192, pack: { hfRepo: "r", revision: "main" }, env: { MANTHAN_HOME: "/tmp/x" } });
    expect(argv).not.toContain("--cache-limit-bytes");
  });

  test("only a model whose pin names a chat template gets --chat-template-file", () => {
    const base = { python: "/py", host: "127.0.0.1", port: 8080, ctx: 8192, pack: { hfRepo: "r", revision: "main" }, env: { MANTHAN_HOME: "/tmp/x" } };
    const gemma = mlxServeArgv({ ...base, modelId: "gemma-4-26b-a4b", modelPath: "/m/gemma" });
    const i = gemma.indexOf("--chat-template-file");
    expect(gemma.slice(i, i + 4)).toEqual([
      "--chat-template-file",
      join("/m/gemma", MLX_CHAT_TEMPLATE_FILE),
      "--chat-template-sha256",
      "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    ]);
    for (const id of ["qwen3.5-9b", "qwen3.6-35b-a3b", "gpt-oss-20b", "qwen3-coder-30b-a3b", "m"]) {
      expect(mlxChatTemplateArgs(id, "/m"), id).toEqual([]);
      expect(mlxServeArgv({ ...base, modelId: id, modelPath: "/m" }).join(" "), id).not.toContain("--chat-template");
    }
  });
});
