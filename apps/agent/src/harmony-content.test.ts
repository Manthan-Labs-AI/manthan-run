/**
 * gpt-oss Harmony markup on the answer channel (observed 26 Nov 2026 on an RTX PRO 6000,
 * vLLM 0.28.0, gpt-oss-120b): 1 of 3 non-stream needle runs returned message.content
 * starting with raw `<|start|>assistant<|channel|>`. The agent always streams from the
 * engine; the API builds the non-stream reply from the agent's assembled content, so
 * both shapes are covered by the same splitter: chunked (stream) and whole (non-stream).
 */
import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  HARMONY_CONTROL_MARKERS,
  createHarmonyContentSplitter,
  splitHarmonyText,
} from "./harmony-content";
import { splitsHarmonyMarkersFromContent } from "./capabilities";

const LEAK =
  "<|channel|>analysis<|message|>The needle line says the code is MANGO-7319. " +
  "Answer with just the code.<|end|><|start|>assistant<|channel|>final<|message|>MANGO-7319<|return|>";
// What prod returned: content beginning at the second message start.
const PROD_SHAPE =
  "<|start|>assistant<|channel|>analysis<|message|>Find the needle.<|end|>" +
  "<|start|>assistant<|channel|>final<|message|>MANGO-7319";

function feed(chunks: string[]) {
  const sp = createHarmonyContentSplitter();
  let reasoning = "";
  let content = "";
  const pieces = [...chunks.flatMap((c) => sp.push(c)), ...sp.flush()];
  for (const p of pieces) {
    if (p.reasoning) reasoning += p.reasoning;
    if (p.content) content += p.content;
  }
  return { reasoning, content, stats: sp.stats };
}

function noMarkers(s: string) {
  for (const m of HARMONY_CONTROL_MARKERS) expect(s).not.toContain(m);
}

/** Every 2-way split point, plus 1-char and 3-char chunking. */
function chunkings(text: string): string[][] {
  const out: string[][] = [];
  for (let i = 1; i < text.length; i++) out.push([text.slice(0, i), text.slice(i)]);
  out.push(Array.from(text));
  const threes: string[] = [];
  for (let i = 0; i < text.length; i += 3) threes.push(text.slice(i, i + 3));
  out.push(threes);
  return out;
}

describe("non-stream (whole body)", () => {
  test("analysis -> reasoning, final -> content, no control sequence in content", () => {
    const r = splitHarmonyText(LEAK);
    expect(r.content).toBe("MANGO-7319");
    expect(r.reasoning).toBe(
      "The needle line says the code is MANGO-7319. Answer with just the code.",
    );
    noMarkers(r.content);
    noMarkers(r.reasoning);
    expect(r.stats.markers).toBeGreaterThan(0);
  });

  test("prod shape (content starts with <|start|>assistant<|channel|>)", () => {
    const r = splitHarmonyText(PROD_SHAPE);
    expect(r.content).toBe("MANGO-7319");
    expect(r.reasoning).toBe("Find the needle.");
  });

  test("upstream already split the first message: prefix text stays content", () => {
    const r = splitHarmonyText("MANGO-7319<|end|><|start|>assistant<|channel|>final<|message|> confirmed.");
    expect(r.content).toBe("MANGO-7319 confirmed.");
    expect(r.reasoning).toBe("");
  });

  test("clean content is an identity transform (no markers, '<' and '<|' text kept)", () => {
    for (const t of [
      "MANGO-7319",
      "if (a < b && c <| d) return <tag>;",
      "trailing lt <",
      "unknown token <|endoftext|> stays",
    ]) {
      const r = splitHarmonyText(t);
      expect(r.content).toBe(t);
      expect(r.reasoning).toBe("");
      expect(r.stats.markers).toBe(0);
    }
  });

  test("commentary preamble is content; recipient (tool) body never reaches content", () => {
    const r = splitHarmonyText(
      "<|start|>assistant<|channel|>commentary<|message|>Checking the file.<|end|>" +
        '<|start|>assistant<|channel|>commentary to=functions.Read <|constrain|>json<|message|>{"path":"a.ts"}<|call|>',
    );
    expect(r.content).toBe("Checking the file.");
    expect(r.content).not.toContain("a.ts");
    expect(r.stats.recipient_bodies).toBe(1);
    noMarkers(r.content);
  });

  test("length-cut inside a header: header fields dropped, nothing leaks", () => {
    const r = splitHarmonyText("Answer: MANGO-7319<|end|><|start|>assistant<|chan");
    expect(r.content).toBe("Answer: MANGO-7319");
    noMarkers(r.content);
    expect(r.content).not.toContain("assistant");
  });
});

describe("stream (markers split across chunks)", () => {
  test("every split point of the leak gives the same result as the whole body", () => {
    const whole = splitHarmonyText(LEAK);
    for (const chunks of chunkings(LEAK)) {
      const r = feed(chunks);
      expect(r.content).toBe(whole.content);
      expect(r.reasoning).toBe(whole.reasoning);
      noMarkers(r.content);
    }
  });

  test("every split point of the prod shape", () => {
    for (const chunks of chunkings(PROD_SHAPE)) {
      const r = feed(chunks);
      expect(r.content).toBe("MANGO-7319");
      expect(r.reasoning).toBe("Find the needle.");
    }
  });

  test("no emitted content piece ever contains a partial control sequence", () => {
    for (const chunks of chunkings(PROD_SHAPE)) {
      const sp = createHarmonyContentSplitter();
      for (const c of chunks) {
        for (const p of sp.push(c)) {
          if (p.content) {
            expect(p.content).not.toContain("<|");
            expect(p.content).not.toContain("|>");
          }
        }
      }
    }
  });

  test("clean stream passes through byte for byte at every split", () => {
    const t = "Use a < b and x <|y; done.";
    for (const chunks of chunkings(t)) {
      const r = feed(chunks);
      expect(r.content).toBe(t);
      expect(r.reasoning).toBe("");
    }
  });
});

describe("gating", () => {
  test("gpt-oss ids split; other models never scanned", () => {
    for (const id of ["gpt-oss-120b", "gpt-oss-20b", "gpt-oss-120b-sharded", "gpt-oss"]) {
      expect(splitsHarmonyMarkersFromContent(id)).toBe(true);
    }
    for (const id of [
      "laguna-s-2.1",
      "qwen3-coder-30b-a3b",
      "minimax-m2.7",
      "qwen3.5-122b-a10b",
      "gemma-4-12b",
      "llama3.1-8b",
      "",
    ]) {
      expect(splitsHarmonyMarkersFromContent(id)).toBe(false);
    }
  });

  test("streamCompletion wires the splitter behind the predicate, before the think gate", () => {
    const src = readFileSync(join(import.meta.dir, "index.ts"), "utf8");
    expect(src).toContain(
      "const harmonyGate = splitsHarmonyMarkersFromContent(modelId)\n    ? createHarmonyContentSplitter()\n    : null;",
    );
    // Non-gpt-oss tokens go straight to the existing pipeline, unchanged.
    expect(src).toContain(
      "if (harmonyGate) {\n              processHarmonyPieces(harmonyGate.push(token));\n            } else {\n              processAnswerToken(token);\n            }",
    );
    // Held partial markers are flushed before the think gate flush.
    const flushAt = src.indexOf("processHarmonyPieces(harmonyGate.flush())");
    const thinkFlushAt = src.indexOf("for (const piece of thinkGate.flush())");
    expect(flushAt).toBeGreaterThan(0);
    expect(thinkFlushAt).toBeGreaterThan(flushAt);
  });
});
