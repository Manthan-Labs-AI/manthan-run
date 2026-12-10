/**
 * Claude Code safety-classifier output constraints.
 *
 * Stage-1 agent classifiers ask for a strict severity tag:
 *   <severity>N</severity>  with N an integer in 0..100
 *
 * Derived from request semantics (sidecar shape + instruction text), not from
 * model name. llama.cpp GBNF so decoding cannot emit invalid tokens like
 * `<severity>L</severity>` or the literal template `N`. The model still chooses N.
 */
/** Minimal message shape - avoid hard dependency on API ChatMessage at runtime. */
export type ClassifierMsg = {
  role: string;
  /** String or Anthropic-style text blocks (detection flattens blocks). */
  content?: unknown;
};

export const CLAUDE_SEVERITY_0_100_KIND = "severity_0_100" as const;
/** @deprecated alias - older analysis used "nominate"; live Claude uses severity. */
export const CLAUDE_NOMINATE_SEVERITY_KIND = CLAUDE_SEVERITY_0_100_KIND;

/**
 * GBNF: exactly `<severity>` + 0..100 + `</severity>`.
 * "100" is listed before digit rules so it is not split into "10" + "0".
 */
export const CLAUDE_SEVERITY_0_100_GBNF = String.raw`root ::= "<severity>" severity "</severity>"
severity ::= "100" | [1-9] [0-9]? | "0"
`;

/** @deprecated alias */
export const CLAUDE_NOMINATE_SEVERITY_GBNF = CLAUDE_SEVERITY_0_100_GBNF;

export type ClaudeSeverityConstraint = {
  kind: typeof CLAUDE_SEVERITY_0_100_KIND;
  grammar: string;
};

/** @deprecated alias */
export type ClaudeNominateSeverityConstraint = ClaudeSeverityConstraint;

/** Same shape as isClaudeSidecarRequest - no tools, no assistant/tool turns. */
export function isClaudeSidecarShape(
  messages: ClassifierMsg[],
  tools: unknown,
): boolean {
  if (Array.isArray(tools) && tools.length > 0) return false;
  return !messages.some((m) => m.role === "assistant" || m.role === "tool");
}

function contentToText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((b) => {
      if (!b || typeof b !== "object") return "";
      const block = b as { type?: string; text?: string };
      if (block.type === "text" && typeof block.text === "string") {
        return block.text;
      }
      return "";
    })
    .join("\n");
}

function classifierPromptBlob(messages: ClassifierMsg[]): string {
  return messages
    .filter((m) => m.role === "system" || m.role === "user")
    .map((m) => contentToText(m.content))
    .join("\n");
}

/**
 * True when Claude's sidecar instructions require a numeric severity (0-100).
 * Bash `<block>` classifiers and title helpers do not match.
 */
export function detectClaudeSeverityConstraint(
  messages: ClassifierMsg[],
  tools?: unknown,
): ClaudeSeverityConstraint | null {
  if (!isClaudeSidecarShape(messages, tools)) return null;
  const blob = classifierPromptBlob(messages);
  if (!blob.trim()) return null;
  // Bash permission classifier uses a different contract.
  if (/response\s+MUST\s+begin\s+with\s*<block>/i.test(blob)) return null;
  if (/<\s*block\s*>/i.test(blob) && !/<\s*severity\s*>/i.test(blob)) {
    return null;
  }
  const asksSeverity =
    /<\s*severity\s*>\s*N\s*<\s*\/\s*severity\s*>/i.test(blob) ||
    /Respond\s+with\s*<\s*severity\s*>/i.test(blob) ||
    (/<\s*severity\s*>/i.test(blob) &&
      /<\s*\/\s*severity\s*>/i.test(blob) &&
      /\b(0\s*(?:-|to)\s*100|integer|severity|harm)\b/i.test(blob));
  if (!asksSeverity) return null;
  return {
    kind: CLAUDE_SEVERITY_0_100_KIND,
    grammar: CLAUDE_SEVERITY_0_100_GBNF,
  };
}

/** @deprecated alias - prefer detectClaudeSeverityConstraint */
export const detectClaudeNominateSeverityConstraint =
  detectClaudeSeverityConstraint;

/**
 * Mirror of the GBNF acceptance for unit tests (not used at decode time).
 * Valid: `<severity>0</severity>` … `<severity>100</severity>` only.
 */
export function severityGrammarAccepts(text: string): boolean {
  return /^<severity>(100|[1-9]\d?|0)<\/severity>$/.test((text || "").trim());
}

/** @deprecated alias */
export const nominateSeverityGrammarAccepts = severityGrammarAccepts;

/**
 * Parse a severity integer from a constrained (or free) classifier reply.
 * Accepts a missing close tag when the client stop_sequence was `</severity>`.
 */
export function parseClassifierSeverity(text: string): number | null {
  const m =
    /<severity>\s*(\d{1,3})\s*(?:<\/severity>)?/i.exec(text || "") ||
    /<nominate>\s*(\d{1,3})\s*(?:<\/nominate>)?/i.exec(text || "");
  if (!m) return null;
  const n = Number(m[1]);
  if (!Number.isInteger(n) || n < 0 || n > 100) return null;
  return n;
}

/** @deprecated alias */
export const parseNominateSeverity = parseClassifierSeverity;
