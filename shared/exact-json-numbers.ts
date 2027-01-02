/**
 * JSON numbers a double cannot hold, kept as the writer wrote them.
 *
 * JSON.parse turns 9007199254740993 into 9007199254740992, and JSON.stringify then prints the changed number. A
 * tool call parsed and printed again on its way through can so name a different record. Here such a number stays
 * as its own text (`JSON.rawJSON`), which JSON.stringify writes back digit for digit. Every number a double does
 * hold is an ordinary number, so all other JSON parses and prints exactly as with JSON.parse.
 */

/** A number kept as text. Not a `number`: `typeof` says "object" and String() throws on it: use jsonValueToString. */
export type ExactNumber = { readonly rawJSON: string };

type Reviver = (key: string, value: unknown, context?: { source?: string }) => unknown;
type ExactJson = {
  parse(text: string, reviver: Reviver): unknown;
  rawJSON(text: string): ExactNumber;
  isRawJSON(value: unknown): boolean;
};
// In the runtime (Bun 1.3, ES2026); TypeScript 5.9 does not describe them yet.
const exactJson = JSON as JSON & ExactJson;

const NUMBER = /^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?$/;
/** Anything that could be such a number: 16 or more digits, or an exponent. A match inside a string costs only time. */
const MAY_LOSE_DIGITS = /(?:^|[:,[])\s*-?(?:[\d.]{16,}|[\d.]+[eE])/;

/** The value as digits and a power of ten, so 1.50, 15e-1 and 1.5 are equal. */
function decimal(text: string): string {
  const [mantissa = "", exponent = "0"] = text.replace(/^[+-]/, "").toLowerCase().split("e");
  const [whole = "", fraction = ""] = mantissa.split(".");
  const digits = whole + fraction;
  let from = 0;
  let to = digits.length;
  while (from < to && digits[from] === "0") from++;
  while (to > from && digits[to - 1] === "0") to--;
  if (from === to) return "0";
  return `${text.startsWith("-") ? "-" : ""}${digits.slice(from, to)}e${Number(exponent) - fraction.length + digits.length - to}`;
}

const keepsValue = (text: string, n: number): boolean => Number.isFinite(n) && decimal(text) === decimal(String(n));

export function isExactNumber(value: unknown): value is ExactNumber {
  return exactJson.isRawJSON(value);
}

export function isExactInteger(value: unknown): boolean {
  return isExactNumber(value) && /^-?\d+$/.test(value.rawJSON);
}

/** String(value) for a parsed JSON value, which may hold exact numbers (String() itself throws on those). */
export function jsonValueToString(value: unknown): string {
  if (isExactNumber(value)) return value.rawJSON;
  if (Array.isArray(value)) return value.map((v) => (v == null ? "" : jsonValueToString(v))).join(",");
  return String(value);
}

/** JSON.parse that loses no digits. Throws on the same text JSON.parse throws on. */
export function parseJsonExact(text: string): unknown {
  if (!MAY_LOSE_DIGITS.test(text)) return JSON.parse(text);
  return exactJson.parse(text, (_key: string, value: unknown, context?: { source?: string }) => {
    const source = context?.source;
    return typeof value === "number" && source && !keepsValue(source, value) ? exactJson.rawJSON(source) : value;
  });
}

/** A number from text: a plain number when it holds the value, else the exact one; null when neither can. */
export function numberFromText(text: string): number | ExactNumber | null {
  const t = text.trim();
  const n = Number(t);
  if (!t || Number.isNaN(n)) return null;
  // Hex and the like have no decimal digits to lose below the safe limit.
  if (!/^[+-]?[\d.]+(?:[eE][+-]?\d+)?$/.test(t)) return Number.isFinite(n) && Math.abs(n) <= Number.MAX_SAFE_INTEGER ? n : null;
  if (keepsValue(t, n)) return n;
  return NUMBER.test(t) ? exactJson.rawJSON(t) : null;
}

const exactCopies = new WeakMap<object, unknown>();

/** Print `value`, whose exact form is `exact`, with every digit later (stringifyExact). `value` itself is unchanged. */
export function rememberExact(value: unknown, exact: unknown): void {
  if (value !== null && typeof value === "object") exactCopies.set(value, exact);
}

export function exactCopyOf(value: unknown): unknown {
  return value !== null && typeof value === "object" ? exactCopies.get(value) : undefined;
}

/** JSON.stringify, with the digits the client sent when `value` came from parseAnthropicRequestJson. */
export function stringifyExact(value: unknown): string {
  return JSON.stringify(exactCopyOf(value) ?? value);
}

/**
 * The body of an Anthropic Messages request, exactly as JSON.parse gives it: ordinary numbers only, so no reader of
 * the request can meet an exact number (String(), arithmetic and structuredClone throw on one). Tool inputs and tool
 * results are printed again for the model; for those the exact form is kept beside the value (stringifyExact).
 */
export function parseAnthropicRequestJson(text: string): unknown {
  const body: unknown = JSON.parse(text);
  if (!MAY_LOSE_DIGITS.test(text)) return body;
  const exact = messagesOf(parseJsonExact(text));
  messagesOf(body).forEach((message, i) => {
    const exactBlocks = listOf(exact[i], "content");
    listOf(message, "content").forEach((block, j) => {
      const exactBlock = exactBlocks[j];
      if (!isRecord(block) || !isRecord(exactBlock)) return;
      if (block.type === "tool_use") rememberExact(block.input, exactBlock.input);
      if (block.type === "tool_result") rememberExact(block.content, exactBlock.content);
    });
  });
  return body;
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === "object" && !Array.isArray(v);
function listOf(v: unknown, key: string): unknown[] {
  const list = isRecord(v) ? v[key] : null;
  return Array.isArray(list) ? list : [];
}
const messagesOf = (body: unknown): unknown[] => listOf(body, "messages");
