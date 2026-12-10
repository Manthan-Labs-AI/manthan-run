import { describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  BACKEND_CHOICE_ERROR,
  mlxAutoBlocker,
  mlxStatusNote,
  parseBackendChoice,
  parseBackendConfig,
  readBackendConfig,
  resolveBackendChoice,
  selectLocalBackend,
  writeBackendConfig,
  type BackendSelectionInput,
} from "./mlx-backend";
import { MLX_QUALIFICATION_BY_ID, mlxPinProblem, mlxQualificationFor, type MlxQualification } from "./mac-mlx";

const SHA = "a".repeat(64);
const QUALIFIED: MlxQualification = {
  status: "qualified",
  hfRepo: "example/model-4bit",
  revision: "0123456789abcdef0123456789abcdef01234567",
  files: [
    { path: "config.json", sizeBytes: 1000, sha256: SHA },
    { path: "model.safetensors", sizeBytes: 5e9, sha256: SHA },
  ],
  toolCallQualified: true,
  preferred: "mlx",
  note: "qualified on a Mac",
};

function input(over: Partial<BackendSelectionInput> = {}): BackendSelectionInput {
  return {
    modelId: "m",
    displayName: "Model M",
    choice: "auto",
    qualification: QUALIFIED,
    hardware: { appleSilicon: true, macosMajor: 26 },
    runtime: "installed",
    mlxMemory: "fits_now",
    ...over,
  };
}

describe("backend choice parsing and config", () => {
  test("accepts auto, mlx, llamacpp (and llama.cpp spellings), rejects others", () => {
    expect(parseBackendChoice("auto")).toBe("auto");
    expect(parseBackendChoice(" MLX ")).toBe("mlx");
    expect(parseBackendChoice("llama.cpp")).toBe("llamacpp");
    expect(parseBackendChoice("llamacpp")).toBe("llamacpp");
    expect(parseBackendChoice("vllm")).toBeNull();
    expect(parseBackendChoice("")).toBeNull();
  });

  test("config file: unknown values and bad JSON are dropped", () => {
    expect(parseBackendConfig("not json")).toEqual({});
    expect(parseBackendConfig('{"backend":"gpu","models":{"a":"mlx","b":"x"}}')).toEqual({ models: { a: "mlx" } });
    expect(parseBackendConfig('{"backend":"llamacpp"}')).toEqual({ backend: "llamacpp" });
  });

  test("write keeps the default and per-model choices apart", () => {
    const path = join(mkdtempSync(join(tmpdir(), "mlx-backend-")), "backend.json");
    writeBackendConfig("llamacpp", { path });
    writeBackendConfig("mlx", { path, model: "Qwen3.6-35B-A3B" });
    expect(readBackendConfig(path)).toEqual({ backend: "llamacpp", models: { "qwen3.6-35b-a3b": "mlx" } });
    expect(JSON.parse(readFileSync(path, "utf8")).backend).toBe("llamacpp");
    writeFileSync(path, "{");
    expect(readBackendConfig(path)).toEqual({});
  });

  test("precedence: flag, env, model config, default config, auto", () => {
    const config = { backend: "llamacpp" as const, models: { m: "mlx" as const } };
    expect(resolveBackendChoice({ flag: "auto", env: { MANTHAN_BACKEND: "mlx" }, config, modelId: "m" })).toEqual({ choice: "auto", source: "flag" });
    expect(resolveBackendChoice({ env: { MANTHAN_BACKEND: "mlx" }, config: {}, modelId: "m" })).toEqual({ choice: "mlx", source: "env" });
    expect(resolveBackendChoice({ env: {}, config, modelId: "M" })).toEqual({ choice: "mlx", source: "model-config" });
    expect(resolveBackendChoice({ env: {}, config, modelId: "other" })).toEqual({ choice: "llamacpp", source: "config" });
    expect(resolveBackendChoice({ env: {}, config: {}, modelId: "other" })).toEqual({ choice: "auto", source: "default" });
  });

  test("a bad flag throws; a bad env value is ignored with a notice", () => {
    expect(() => resolveBackendChoice({ flag: "gpu", env: {} })).toThrow(BACKEND_CHOICE_ERROR);
    const r = resolveBackendChoice({ env: { MANTHAN_BACKEND: "gpu" }, config: {} });
    expect(r.choice).toBe("auto");
    expect(r.notice).toBe("MANTHAN_BACKEND=gpu is not auto, mlx or llamacpp; ignored.");
  });
});

describe("auto never prefers MLX for being on Apple Silicon", () => {
  test("no release model is qualified on MLX, so auto runs llama.cpp on an M-series Mac", () => {
    expect(Object.keys(MLX_QUALIFICATION_BY_ID).sort()).toEqual(["gemma-4-26b-a4b", "gpt-oss-20b", "inkling-2-mini", "qwen3.5-9b", "qwen3.6-35b-a3b"]);
    for (const [id, q] of Object.entries(MLX_QUALIFICATION_BY_ID)) {
      expect(q.status, id).toBe(id === "qwen3.5-9b" ? "experimental" : "unavailable");
      expect(q.toolCallQualified, id).toBe(false);
      expect(q.preferred, id).toBe("llamacpp");
      const sel = selectLocalBackend(input({ modelId: id, qualification: q }));
      expect(sel, id).toEqual({ backend: "llamacpp", reason: `auto: MLX is ${q.status} for this model` });
    }
    expect(mlxQualificationFor("not-a-model").status).toBe("unavailable");
  });

  test("auto picks MLX only when every gate passes", () => {
    expect(selectLocalBackend(input())).toEqual({ backend: "mlx", reason: "auto: MLX is ready for this model and fits now" });
    const cases: Array<[Partial<BackendSelectionInput>, string]> = [
      [{ qualification: { ...QUALIFIED, status: "experimental" } }, "MLX is experimental for this model"],
      [{ qualification: { ...QUALIFIED, revision: "main" } }, "the MLX conversion is not pinned to a full commit"],
      [{ qualification: { ...QUALIFIED, preferred: "llamacpp" } }, "llama.cpp is the recommended backend for this model"],
      [{ hardware: { appleSilicon: false } }, "MLX needs a Mac with Apple Silicon"],
      [{ hardware: { appleSilicon: true, macosMajor: 13 } }, "MLX needs macOS 14 or later"],
      [{ runtime: "missing" }, "the MLX runtime is not installed and cannot be downloaded now"],
      [{ qualification: { ...QUALIFIED, toolCallQualified: false } }, "MLX has not passed the coding-client checks for this model"],
      [{ mlxMemory: "close_apps" }, "the MLX memory plan does not fit the memory free right now"],
      [{ mlxMemory: "too_large" }, "the MLX memory plan does not fit this Mac"],
      [{ mlxMemory: null }, "the MLX memory plan is unknown"],
    ];
    for (const [over, why] of cases) {
      expect(mlxAutoBlocker(input(over))).toBe(why);
      expect(selectLocalBackend(input(over))).toEqual({ backend: "llamacpp", reason: `auto: ${why}` });
    }
    // Not a coding-client serve: the tool-call gate does not apply (the others still do).
    expect(mlxAutoBlocker(input({ codingClients: false, qualification: { ...QUALIFIED, toolCallQualified: false } }))).toBeNull();
  });

  test("an installable runtime (network on) does not block auto", () => {
    expect(mlxAutoBlocker(input({ runtime: "installable" }))).toBeNull();
  });
});

describe("explicit --backend mlx: refusals and warnings", () => {
  test("unavailable refuses in plain words, without the internal reason", () => {
    const q = mlxQualificationFor("qwen3.6-35b-a3b");
    expect(q.status).toBe("unavailable");
    expect(selectLocalBackend(input({ choice: "mlx", displayName: "Qwen3.6 35B-A3B", qualification: q }))).toEqual({
      refusal: "MLX is not available for Qwen3.6 35B-A3B yet; llama.cpp runs it. Use --backend llamacpp, or --backend auto.",
    });
  });

  test("no user-facing MLX text carries internal terms or the internal note", () => {
    // Platform-only words are refused in every exported file by the public scan (oss/scan), so they are not repeated here.
    const internal = /root cause|qualif|campaign|parser|mlx-vlm|candidate/i;
    for (const [id, q] of Object.entries(MLX_QUALIFICATION_BY_ID)) {
      const sel = selectLocalBackend(input({ choice: "mlx", displayName: id, qualification: q }));
      const text = "refusal" in sel ? sel.refusal : `${sel.reason} ${sel.warning ?? ""}`;
      expect(text, id).not.toMatch(internal);
      expect(text, id).not.toContain(q.note);
      const auto = selectLocalBackend(input({ choice: "auto", displayName: id, qualification: q }));
      expect("reason" in auto ? auto.reason : "", id).not.toMatch(internal);
    }
    for (const s of ["qualified", "experimental", "unavailable"] as const) expect(mlxStatusNote(s)).not.toMatch(internal);
    const exp = selectLocalBackend(input({ choice: "mlx", qualification: { ...QUALIFIED, status: "experimental", toolCallQualified: false } }));
    expect("warning" in exp ? exp.warning : "").not.toMatch(internal);
    expect(selectLocalBackend(input({ choice: "auto" }))).toEqual({ backend: "mlx", reason: "auto: MLX is ready for this model and fits now" });
  });

  test("experimental warns and runs", () => {
    const sel = selectLocalBackend(input({ choice: "mlx", qualification: { ...QUALIFIED, status: "experimental", toolCallQualified: false, note: "Long sessions are not checked." } }));
    expect(sel).toEqual({
      backend: "mlx",
      reason: "MLX was chosen",
      warning:
        "Warning: MLX is experimental for Model M; not every check has passed yet. Coding clients (Claude Code, OpenCode) have not passed their checks on MLX for this model; llama.cpp is recommended for them.",
    });
  });

  test("qualified runs without a warning", () => {
    expect(selectLocalBackend(input({ choice: "mlx" }))).toEqual({ backend: "mlx", reason: "MLX was chosen" });
  });

  test("a missing pin, the wrong Mac or an offline runtime refuses", () => {
    const unpinned = { ...QUALIFIED, status: "experimental" as const, files: [] };
    expect(selectLocalBackend(input({ choice: "mlx", qualification: unpinned }))).toEqual({
      refusal: "MLX is not available for Model M: the MLX conversion lists no files. Use --backend llamacpp, or --backend auto.",
    });
    expect(selectLocalBackend(input({ choice: "mlx", hardware: { appleSilicon: false } }))).toEqual({ refusal: "MLX needs a Mac with Apple Silicon. Use --backend llamacpp." });
    expect(selectLocalBackend(input({ choice: "mlx", runtime: "missing" }))).toEqual({
      refusal: "The MLX runtime is not installed, and it cannot be downloaded now (offline). Run once with the network on, or use --backend llamacpp.",
    });
  });

  test("explicit llamacpp never consults MLX", () => {
    expect(selectLocalBackend(input({ choice: "llamacpp", hardware: { appleSilicon: false }, runtime: "missing", mlxMemory: null }))).toEqual({ backend: "llamacpp", reason: "llama.cpp was chosen" });
  });
});

describe("pin validation", () => {
  test("four release models carry a valid pin (commit, weights and tokenizer sha256); Inkling has none", () => {
    for (const id of ["qwen3.5-9b", "gpt-oss-20b", "gemma-4-26b-a4b", "qwen3.6-35b-a3b"]) {
      const q = mlxQualificationFor(id);
      expect(mlxPinProblem(q), id).toBeNull();
      for (const f of q.files) if (f.path.endsWith(".safetensors") || f.path === "tokenizer.json") expect(f.sha256, `${id} ${f.path}`).toMatch(/^[0-9a-f]{64}$/);
      // "qualified" needs a sha256 for every file: the git files are recorded at qualification
      // (Qwen3.5 9B has all of them, recorded when it became experimental).
      if (id === "qwen3.5-9b") expect(mlxPinProblem({ ...q, status: "qualified" }), id).toBeNull();
      else expect(mlxPinProblem({ ...q, status: "qualified" }), id).toMatch(/has no sha256$/);
    }
    expect(mlxQualificationFor("gemma-4-26b-a4b").chatTemplate?.revision).toBe("4d7ae4984b7db7de8f8457170b3f1a419ee76d52");
    expect(mlxPinProblem(mlxQualificationFor("inkling-2-mini"))).toBe("no MLX conversion is chosen");
  });

  test("a weight file without a sha256 is never served", () => {
    expect(mlxPinProblem({ ...QUALIFIED, status: "experimental", files: [QUALIFIED.files[0]!, { path: "model.safetensors", sizeBytes: 5, sha256: null }] })).toBe("model.safetensors has no sha256");
    expect(mlxPinProblem({ ...QUALIFIED, status: "experimental", files: [{ path: "config.json", sizeBytes: 5, sha256: null }, QUALIFIED.files[1]!] })).toBeNull();
  });

  test("names every gap", () => {
    expect(mlxPinProblem(QUALIFIED)).toBeNull();
    expect(mlxPinProblem({ ...QUALIFIED, hfRepo: null })).toBe("no MLX conversion is chosen");
    expect(mlxPinProblem({ ...QUALIFIED, files: [QUALIFIED.files[0]!] })).toBe("the MLX conversion lists no weight file");
    expect(mlxPinProblem({ ...QUALIFIED, files: [QUALIFIED.files[1]!] })).toBe("the MLX conversion does not list config.json");
    expect(mlxPinProblem({ ...QUALIFIED, files: [...QUALIFIED.files, { path: "../x", sizeBytes: 1, sha256: SHA }] })).toBe("unsafe file path ../x");
    expect(mlxPinProblem({ ...QUALIFIED, files: [...QUALIFIED.files, { path: "t.json", sizeBytes: 1, sha256: "abc" }] })).toBe("t.json has no sha256");
  });

  test("a pinned chat template needs its own commit, a safe path, a size and a sha256", () => {
    const t = { hfRepo: "google/m", revision: "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", path: "chat_template.jinja", sizeBytes: 10, sha256: SHA };
    expect(mlxPinProblem({ ...QUALIFIED, chatTemplate: t })).toBeNull();
    expect(mlxPinProblem({ ...QUALIFIED, chatTemplate: { ...t, revision: "main" } })).toBe("the chat template is not pinned to a full commit");
    expect(mlxPinProblem({ ...QUALIFIED, chatTemplate: { ...t, path: "../t.jinja" } })).toBe("unsafe chat template path ../t.jinja");
    expect(mlxPinProblem({ ...QUALIFIED, chatTemplate: { ...t, sizeBytes: 0 } })).toBe("the chat template has no size");
    expect(mlxPinProblem({ ...QUALIFIED, chatTemplate: { ...t, sha256: "abc" } })).toBe("the chat template has no sha256");
    // Gemma 4 26B-A4B pins Google's template, the bytes the QAT Q4_0 GGUF embeds.
    expect(mlxQualificationFor("gemma-4-26b-a4b").chatTemplate?.sha256).toBe("ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4");
    // No other release model replaces its conversion's template.
    for (const id of ["qwen3.5-9b", "gpt-oss-20b", "qwen3.6-35b-a3b", "inkling-2-mini"]) expect(mlxQualificationFor(id).chatTemplate ?? null, id).toBeNull();
  });
});
