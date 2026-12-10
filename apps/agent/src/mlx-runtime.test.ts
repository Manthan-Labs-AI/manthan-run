import { describe, expect, test } from "bun:test";
import { MLX_LOCKED_RUNTIME_ENV_NAME } from "../../../shared/mac-mlx";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  ensureMlxScripts,
  MLX_PIP_PINS,
  MLX_PYTHON,
  mlxPythonAsset,
  mlxPythonUrl,
  mlxPackForModel,
  mlxDiskCacheArgs,
  mlxPromptCacheArgs,
  mlxServeArgv,
  mlxServerScriptPath,
  mlxDownloadBytes,
  mlxWeightDownloadArgv,
  mlxWeightsReady,
} from "./mlx-runtime";

describe("mlx serve argv", () => {
  test("starts the mlx server with an in-RAM prompt cache and does not use llama-server", () => {
    const pack = mlxPackForModel("qwen3.5-4b");
    const argv = mlxServeArgv({
      python: "/var/tmp/mlx-home/.infer-pool/mlx-venv/bin/python",
      modelId: "qwen3.5-4b",
      modelPath: "/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3.5-4b",
      host: "127.0.0.1",
      port: 8080,
      ctx: 32768,
      pack,
      env: { HOME: "/var/tmp/mlx-home" },
    });
    expect(argv[0]).toContain("mlx-venv");
    expect(argv.join(" ")).toContain("manthan_mlx_server.py");
    expect(mlxServerScriptPath({ HOME: "/var/tmp/mlx-home" })).not.toContain("/$bunfs/");
    expect(argv).toContain("--prompt-cache-bytes");
    expect(argv).toContain("--loader");
    expect(argv).toContain("vlm");
    expect(argv).toContain("--model-id");
    expect(argv).toContain("qwen3.5-4b");
    expect(argv).toContain("/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3.5-4b");
    expect(argv.join(" ")).not.toContain("llama-server");
    const textOnly = mlxServeArgv({
      python: "/var/tmp/mlx-home/.infer-pool/mlx-venv/bin/python",
      modelId: "qwen3-coder-30b-a3b",
      modelPath: "/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3-coder-30b-a3b",
      host: "127.0.0.1",
      port: 8080,
      ctx: 32768,
      pack: mlxPackForModel("qwen3-coder-30b-a3b"),
      env: { HOME: "/var/tmp/mlx-home" },
    });
    expect(textOnly).not.toContain("--loader");
    const download = mlxWeightDownloadArgv(
      "/var/tmp/mlx-home/.infer-pool/mlx-venv/bin/python",
      pack,
      "/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3.5-4b",
    );
    expect(download).toContain("mlx-community/Qwen3.5-4B-MLX-4bit");
    expect(download).toContain("/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3.5-4b");
    expect(mlxPromptCacheArgs({ MLX_PROMPT_CACHE_SIZE: "4" })).toContain("4");
    // The planner's machine-sized budget is the default; the env still wins.
    expect(mlxPromptCacheArgs({}, 1_900_000_000)).toContain("1900000000");
    expect(mlxPromptCacheArgs({ MLX_PROMPT_CACHE_BYTES: "123" }, 1_900_000_000)).toContain("123");
  });

  test("bounds the on-disk prompt cache and keeps a free-disk floor", () => {
    const argv = mlxServeArgv({
      python: "/var/tmp/mlx-home/.infer-pool/mlx-venv/bin/python",
      modelId: "qwen3.5-4b",
      modelPath: "/var/tmp/mlx-home/.infer-pool/models/mlx/qwen3.5-4b",
      host: "127.0.0.1",
      port: 8080,
      ctx: 32768,
      pack: mlxPackForModel("qwen3.5-4b"),
      env: { HOME: "/var/tmp/mlx-home" },
    });
    const at = argv.indexOf("--disk-cache-bytes");
    expect(at).toBeGreaterThan(0);
    expect(argv[at + 1]).toBe(String(2 * 1024 ** 3));
    const floor = argv.indexOf("--disk-free-floor-bytes");
    expect(argv[floor + 1]).toBe(String(16 * 1024 ** 3));
    expect(mlxDiskCacheArgs({ MLX_DISK_CACHE_BYTES: "123", MLX_DISK_FREE_FLOOR_BYTES: "0" })).toEqual([
      "--disk-cache-bytes",
      "123",
      "--disk-free-floor-bytes",
      "0",
    ]);
    // A bad value falls back to the default rather than disabling the bound.
    expect(mlxDiskCacheArgs({ MLX_DISK_CACHE_BYTES: "lots" })[1]).toBe(String(2 * 1024 ** 3));
  });

  test("a model without a pack does not build an mlx argv", () => {
    expect(() => mlxPackForModel("laguna-xs-2.1")).toThrow(/no MLX pack/i);
  });

  test("download progress counts the partial file against the index size", () => {
    const dir = mkdtempSync(join(tmpdir(), "mlx-progress-"));
    const cache = join(dir, ".cache", "huggingface", "download");
    mkdirSync(cache, { recursive: true });
    writeFileSync(join(cache, "shard.incomplete"), "x".repeat(100));
    writeFileSync(
      join(dir, "model.safetensors.index.json"),
      JSON.stringify({ metadata: { total_size: 1000 }, weight_map: { a: "model.safetensors" } }),
    );
    expect(mlxDownloadBytes(dir)).toEqual({ bytes: 100, total: 1000 });
  });

  test("config.json alone is not a finished weight download", () => {
    const dir = mkdtempSync(join(tmpdir(), "mlx-weights-"));
    writeFileSync(join(dir, "config.json"), "{}");
    expect(mlxWeightsReady(dir)).toBe(false);
    writeFileSync(
      join(dir, "model.safetensors.index.json"),
      JSON.stringify({ weight_map: { a: "model-00001-of-00002.safetensors" } }),
    );
    expect(mlxWeightsReady(dir)).toBe(false);
    writeFileSync(join(dir, "model-00001-of-00002.safetensors"), "x");
    expect(mlxWeightsReady(dir)).toBe(true);
  });

  test("embedded server is written where python can open it", () => {
    const home = mkdtempSync(join(tmpdir(), "mlx-home-"));
    const dir = ensureMlxScripts({ HOME: home });
    const server = join(dir, "manthan_mlx_server.py");
    expect(existsSync(server)).toBe(true);
    expect(existsSync(join(dir, "manthan_mlx_contract.py"))).toBe(true);
    expect(readFileSync(server, "utf8")).toContain("manthan_mlx_contract");
    expect(server).not.toContain("/$bunfs/");
  });

  test("MLX downloads its own Python instead of using the system one", () => {
    expect(MLX_PYTHON.version).toBe("3.12.15");
    expect(mlxPythonAsset("arm64")).toContain("aarch64-apple-darwin");
    expect(mlxPythonAsset("x64")).toContain("x86_64-apple-darwin");
    expect(mlxPythonUrl("arm64")).toBe(
      `https://github.com/astral-sh/python-build-standalone/releases/download/${MLX_PYTHON.tag}/${mlxPythonAsset("arm64")}`,
    );
  });

  test("MLX packages are pinned", () => {
    expect(MLX_PIP_PINS).toEqual({
      mlx: "0.32.3",
      "mlx-metal": "0.32.3",
      "mlx-lm": "0.32.0",
      "mlx-vlm": "0.7.6",
      huggingface_hub: "2.2.0",
    });
  });
});

test("the agent MLX gate reads the same locked-runtime env name the CLI sets", async () => {
  const { MLX_LOCKED_RUNTIME_ENV } = await import("./mlx-runtime");
  expect(MLX_LOCKED_RUNTIME_ENV_NAME).toBe(MLX_LOCKED_RUNTIME_ENV);
});

describe("isolatedPythonEnv: the user's Python and pip settings never reach the MLX runtime", () => {
  test("drops PYTHON* and PIP_*, disables user site-packages and pip config, keeps the rest", async () => {
    const { isolatedPythonEnv } = await import("./mlx-runtime");
    const env = isolatedPythonEnv(
      { HOME: "/h", PATH: "/bin", HF_HOME: "/hf", PYTHONHOME: "/other", PYTHONPATH: "/evil", PIP_USER: "1", PIP_TARGET: "/t", PIP_INDEX_URL: "local-index" },
      { PYTHONPATH: "/scripts" },
    );
    expect(env).toEqual({ HOME: "/h", PATH: "/bin", HF_HOME: "/hf", PYTHONNOUSERSITE: "1", PIP_CONFIG_FILE: "/dev/null", PYTHONPATH: "/scripts" });
  });
});
