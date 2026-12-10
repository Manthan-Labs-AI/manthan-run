/**
 * Engine boot log labels on a real gpt-oss 20B start (RC12, 8 Dec 2026): the engine ran
 * `--reasoning on` (gpt-oss local gate) but the boot log printed "reasoning: off", and the
 * apply-template probe called gpt-oss's Harmony tool block a "Qwen tool prompt".
 */
import { describe, expect, test } from "bun:test";
import { classifyToolTemplateRender, reasoningLabel } from "./runtime";

// Harmony developer message with one tool, as the gpt-oss chat template renders it.
const HARMONY =
  "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>" +
  "<|start|>developer<|message|># Tools\n\n## functions\n\nnamespace functions {\n\n// List files\ntype list_files = (_: {\npath: string,\n}) => any;\n\n} // namespace functions<|end|>" +
  "<|start|>user<|message|>analyse the current project<|end|><|start|>assistant";

describe("engine boot labels", () => {
  test("reasoning label follows the --reasoning value in the spawn argv", () => {
    expect(reasoningLabel(["bin", "-m", "m.gguf", "--reasoning", "on", "--reasoning-budget", "2048"]).startsWith("on")).toBe(true);
    expect(reasoningLabel(["bin", "--reasoning", "off"]).startsWith("off")).toBe(true);
  });

  test("without argv the label keeps the process-wide flag", () => {
    const prev = process.env.LLAMA_REASONING;
    try {
      process.env.LLAMA_REASONING = "off";
      expect(reasoningLabel().startsWith("off")).toBe(true);
      expect(reasoningLabel(["bin", "-m", "m.gguf"]).startsWith("off")).toBe(true);
    } finally {
      if (prev === undefined) delete process.env.LLAMA_REASONING;
      else process.env.LLAMA_REASONING = prev;
    }
  });

  test("gpt-oss Harmony tools are labelled as Harmony, other verdicts unchanged", () => {
    expect(classifyToolTemplateRender(HARMONY)).toEqual({ ok: true, flavor: "ok (Harmony tools)" });
    expect(classifyToolTemplateRender('<tools>\n{"name": "list_files"}\n</tools>').flavor).toBe("ok (Qwen tool prompt)");
    expect(classifyToolTemplateRender("<|start|>user<|message|>hi<|end|>").ok).toBe(false);
  });
});

// Inkling 2 Mini's chat template (GGUF unsloth/Inkling-2-Mini-GGUF @ 8078d149) renders the tool list as sorted
// JSON after tool_declare; the RC13 start logged "WARN - tools not rendered" for it (8 Dec 2026).
const INKLING =
  '<|message_system|>tool_declare<|content_xml|>[{"description":"List files","name":"list_files","parameters":{"properties":{"path":{"type":"string"}},"type":"object"},"type":"function"}]<|end_message|>' +
  "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>analyse the current project<|end_message|>";

describe("Inkling tool declaration label", () => {
  test("Inkling tool_declare block is labelled ok, a template without the tool still warns", () => {
    expect(classifyToolTemplateRender(INKLING)).toEqual({ ok: true, flavor: "ok (Inkling tools)" });
    expect(classifyToolTemplateRender("<|message_system|>tool_declare<|content_xml|>[]<|end_message|>").ok).toBe(false);
    expect(classifyToolTemplateRender(HARMONY).flavor).toBe("ok (Harmony tools)");
  });
});
