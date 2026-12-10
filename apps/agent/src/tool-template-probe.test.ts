/**
 * The engine-start `/apply-template` probe: Gemma 4 renders tools as `<|tool>declaration:...<tool|>`.
 * RC11 logged "WARN - tools not rendered" for every Gemma 4 start although the tool reached the
 * prompt (rendered prompt captured from the engine, 8 Dec 2026). Other templates keep their verdicts.
 */
import { describe, expect, test } from "bun:test";
import { classifyToolTemplateRender } from "./runtime";

// Verbatim /apply-template output of Gemma 4 26B-A4B QAT Q4_0 (llama.cpp b11146-slotckpt1).
const GEMMA4 =
  '<|turn>system\n<|tool>declaration:list_files{description:<|"|>List files<|"|>,parameters:{properties:{path:{type:<|"|>STRING<|"|>}},required:[<|"|>path<|"|>],type:<|"|>OBJECT<|"|>}}<tool|><turn|>\n<|turn>user\nanalyse the current project<turn|>\n<|turn>model\n<|channel>thought\n<channel|>';

describe("classifyToolTemplateRender", () => {
  test("Gemma 4 tool declarations count as rendered", () => {
    expect(classifyToolTemplateRender(GEMMA4)).toEqual({ ok: true, flavor: "ok (Gemma 4 tools)" });
  });

  test("a Gemma 4 prompt without the declaration still warns", () => {
    const noTools = "<|turn>user\nanalyse the current project<turn|>\n<|turn>model\n";
    expect(classifyToolTemplateRender(noTools)).toEqual({ ok: false, flavor: "WARN - tools not rendered" });
  });

  test("Qwen, Mistral and Cohere verdicts are unchanged", () => {
    expect(classifyToolTemplateRender('<tools>\n{"name": "list_files"}\n</tools>').flavor).toBe("ok (Qwen tool prompt)");
    expect(classifyToolTemplateRender('[AVAILABLE_TOOLS][{"name": "list_files"}][/AVAILABLE_TOOLS]').flavor).toBe(
      "ok (Mistral/Devstral tools)",
    );
    expect(classifyToolTemplateRender('# Available Tools\n```json\n[{"name": "list_files"}]\n```').flavor).toBe(
      "ok (Cohere/North tools)",
    );
    expect(classifyToolTemplateRender("").ok).toBe(false);
  });
});
