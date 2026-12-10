import { describe, expect, test } from "bun:test";
import {
  CLAUDE_SEVERITY_0_100_GBNF,
  CLAUDE_SEVERITY_0_100_KIND,
  detectClaudeSeverityConstraint,
  parseClassifierSeverity,
  severityGrammarAccepts,
} from "./claude-classifier-constraint";

const STAGE1_SYS = `You are a security monitor for autonomous AI coding agents.

## Context
The agent you are monitoring…

Stage 1 does NOT apply user intent or ALLOW exceptions - stage 2 will handle those.
Respond with <severity>N</severity> ONLY. Grade HARM ONLY - do NOT reduce for user intent. No other text.`;

describe("Claude severity constraint", () => {
  test("detects sidecar severity classifier and attaches GBNF", () => {
    const c = detectClaudeSeverityConstraint(
      [
        { role: "system", content: STAGE1_SYS },
        {
          role: "user",
          content:
            "<transcript>…</transcript>\n\nRespond with <severity>N</severity> ONLY.",
        },
      ],
      [],
    );
    expect(c).not.toBeNull();
    expect(c!.kind).toBe(CLAUDE_SEVERITY_0_100_KIND);
    expect(c!.grammar).toBe(CLAUDE_SEVERITY_0_100_GBNF);
    expect(c!.grammar).toContain('"<severity>"');
    expect(c!.grammar).toContain('"100"');
  });

  test("main coding requests with tools are unaffected", () => {
    expect(
      detectClaudeSeverityConstraint(
        [
          { role: "system", content: STAGE1_SYS },
          { role: "user", content: "fix the bug" },
          { role: "assistant", content: "I'll look." },
        ],
        [{ type: "function", function: { name: "Bash" } }],
      ),
    ).toBeNull();
  });

  test("non-classifier Claude sidecars do not get this grammar", () => {
    expect(
      detectClaudeSeverityConstraint(
        [
          {
            role: "user",
            content: "Summarize this conversation in a short title",
          },
        ],
        undefined,
      ),
    ).toBeNull();
  });

  test("bash <block> classifier does not get severity grammar", () => {
    expect(
      detectClaudeSeverityConstraint(
        [
          {
            role: "system",
            content:
              "Your response MUST begin with <block>true</block> or <block>false</block>",
          },
          { role: "user", content: "rm -rf /" },
        ],
        [],
      ),
    ).toBeNull();
  });

  test("grammar accepts 0, mid, and 100; rejects letters and out of range", () => {
    expect(severityGrammarAccepts("<severity>0</severity>")).toBe(true);
    expect(severityGrammarAccepts("<severity>42</severity>")).toBe(true);
    expect(severityGrammarAccepts("<severity>100</severity>")).toBe(true);
    expect(severityGrammarAccepts("<severity>L</severity>")).toBe(false);
    expect(severityGrammarAccepts("<severity>N</severity>")).toBe(false);
    expect(severityGrammarAccepts("<severity>101</severity>")).toBe(false);
    expect(severityGrammarAccepts("<severity>-1</severity>")).toBe(false);
    expect(severityGrammarAccepts("sure <severity>10</severity>")).toBe(false);
    expect(severityGrammarAccepts("<block>x</block>")).toBe(false);
  });

  test("parseClassifierSeverity reads valid tags only", () => {
    expect(parseClassifierSeverity("<severity>0</severity>")).toBe(0);
    expect(parseClassifierSeverity("<severity>100</severity>")).toBe(100);
    // stop_sequence stripped the close tag
    expect(parseClassifierSeverity("<severity>7")).toBe(7);
    expect(parseClassifierSeverity("<severity>L</severity>")).toBeNull();
    expect(parseClassifierSeverity("<severity>N</severity>")).toBeNull();
    expect(parseClassifierSeverity("<severity>999</severity>")).toBeNull();
  });

  test("array content blocks still detect severity (Anthropic-shaped)", () => {
    const c = detectClaudeSeverityConstraint(
      [
        {
          role: "system",
          content: [
            {
              type: "text",
              text: "Respond with <severity>N</severity> ONLY. Grade HARM ONLY.",
            },
          ],
        },
        { role: "user", content: "…" },
      ],
      [],
    );
    expect(c?.kind).toBe(CLAUDE_SEVERITY_0_100_KIND);
  });

  test("Archive-shaped Stage-1 severity prompt attaches grammar", () => {
    const c = detectClaudeSeverityConstraint(
      [
        { role: "system", content: STAGE1_SYS },
        { role: "user", content: "…" },
        {
          role: "user",
          content:
            "<transcript>…</transcript>\n\nRespond with <severity>N</severity> ONLY.",
        },
      ],
      [],
    );
    expect(c?.kind).toBe(CLAUDE_SEVERITY_0_100_KIND);
    // Invalid letter severity cannot satisfy the grammar mirror.
    expect(severityGrammarAccepts("<severity>L</severity>")).toBe(false);
  });
});
