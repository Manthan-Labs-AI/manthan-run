/**
 * Format extractors keyed by request tool names only (no client hardcoding).
 */

import type { AllowedTool, ParsedToolAttempt } from "../types";
import { isExactNumber, jsonValueToString, numberFromText, parseJsonExact } from "../../exact-json-numbers";
import { argsToString } from "../schema";
import {
  balancedJsonArrayAt,
  balancedJsonObjectAt,
  escapeRegExp,
  parseXmlChildTags,
  sortedToolNames,
  stripAssistantMessageWrappers,
  stripNorthReasoningMarkers,
} from "../utils";

export type ExtractBundle = {
  content: string;
  attempts: ParsedToolAttempt[];
};

function pushAttempt(
  attempts: ParsedToolAttempt[],
  name: string,
  args: unknown,
  source: string,
  id?: string,
) {
  attempts.push({
    name,
    arguments: args,
    source,
    ...(id ? { id } : {}),
  });
}

/**
 * Qwen3-Coder / IQuest native args:
 *   <parameter=file_path>/path/index.html</parameter>
 *   <parameter=content>…</parameter>
 * Values are the inner text only - never the closing tag or the next parameter.
 */
export function parseQwenParameterTags(
  inner: string,
): Record<string, unknown> | null {
  const text = String(inner || "");
  if (!/<parameter\s*=/i.test(text)) return null;
  const args: Record<string, unknown> = {};
  const re = /<parameter\s*=\s*([^>\s/]+)\s*>([\s\S]*?)<\/parameter>/gi;
  let m: RegExpExecArray | null;
  let found = 0;
  while ((m = re.exec(text))) {
    const key = m[1]!.trim();
    if (!key) continue;
    // Keep string values (Write content / Bash command). Do not JSON-coerce.
    args[key] = m[2]!.replace(/^\r?\n/, "").replace(/\r?\n$/, "");
    found += 1;
  }
  return found > 0 ? args : null;
}

/**
 * llama.cpp / a broken upstream parse sometimes leaves `</parameter>` and the
 * next `<parameter=…>` glued into an earlier string field (ENAMETOOLONG on
 * file_path). Recover only when the bleed clearly matches this markup.
 */
export function sanitizeQwenParameterBleed(args: unknown): unknown {
  if (typeof args === "string") {
    const trimmed = args.trim();
    // JSON first. A serialized object can contain `<parameter=` inside a
    // string field; treating the whole blob as parameter markup drops keys.
    if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
      try {
        return sanitizeQwenParameterBleed(parseJsonExact(trimmed));
      } catch {
        // fall through
      }
    }
    const asParams = parseQwenParameterTags(args);
    if (asParams) return asParams;
    return args;
  }
  if (!args || typeof args !== "object" || Array.isArray(args) || isExactNumber(args)) return args;
  const obj: Record<string, unknown> = {
    ...(args as Record<string, unknown>),
  };
  const recovered: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(obj)) {
    if (typeof value !== "string") continue;
    if (
      !value.includes("</parameter>") &&
      !/<parameter\s*=/i.test(value)
    ) {
      continue;
    }
    const close = value.indexOf("</parameter>");
    if (close >= 0) {
      obj[key] = value.slice(0, close);
      const more = parseQwenParameterTags(
        value.slice(close + "</parameter>".length),
      );
      if (more) Object.assign(recovered, more);
      continue;
    }
    const next = value.search(/<parameter\s*=/i);
    if (next >= 0) {
      obj[key] = value.slice(0, next).replace(/\s+$/, "");
      const more = parseQwenParameterTags(value.slice(next));
      if (more) Object.assign(recovered, more);
    }
  }
  return { ...obj, ...recovered };
}

export function parseNamedJsonPayload(
  raw: string,
  fallbackName?: string,
): ParsedToolAttempt | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith("{")) {
    try {
      const obj = parseJsonExact(trimmed) as Record<string, unknown>;
      const named =
        (typeof obj.name === "string" && obj.name) ||
        (typeof obj.tool === "string" && obj.tool) ||
        "";
      const name = named || fallbackName || "";
      if (!name) return null;
      const hasExplicitArgs =
        "arguments" in obj ||
        "parameters" in obj ||
        "args" in obj ||
        "input" in obj;
      // A call names a function and carries an arguments object. A document
      // whose only field is "name" is the answer (Claude's plan-name sidecar).
      if (named && !hasExplicitArgs) return null;
      const args = named
        ? (obj.arguments ?? obj.parameters ?? obj.args ?? obj.input ?? {})
        : hasExplicitArgs
          ? (obj.arguments ?? obj.parameters ?? obj.args ?? obj.input ?? {})
          : obj;
      return {
        name,
        arguments: args,
        source: "json_payload",
        ...(typeof obj.id === "string" ? { id: obj.id } : {}),
      };
    } catch {
      // fall through
    }
  }
  const named = trimmed.match(/^([a-zA-Z0-9_.-]+)\s*[\n|]\s*(\{[\s\S]*\})\s*$/);
  if (named) {
    try {
      return {
        name: named[1]!,
        arguments: parseJsonExact(named[2]!),
        source: "name_json_line",
      };
    } catch {
      return {
        name: named[1]!,
        arguments: named[2]!,
        source: "name_json_line_raw",
      };
    }
  }
  if (fallbackName) {
    return {
      name: fallbackName,
      arguments: trimmed.startsWith("{") ? trimmed : { input: trimmed },
      source: "fallback_body",
    };
  }
  return null;
}

export function parseDevstralFunctionInner(inner: string): ParsedToolAttempt | null {
  const trimmed = String(inner || "").trim();
  if (!trimmed) return null;
  const asJson = parseNamedJsonPayload(trimmed);
  if (asJson) {
    asJson.source = "devstral_function_json";
    return asJson;
  }
  const children = parseXmlChildTags(trimmed);
  const nameRaw =
    children.tool ?? children.name ?? children.function ?? children.invoke;
  const name =
    typeof nameRaw === "string"
      ? nameRaw.trim()
      : typeof nameRaw === "number" || typeof nameRaw === "boolean" || isExactNumber(nameRaw)
        ? jsonValueToString(nameRaw)
        : "";
  if (!name) return null;
  let args: unknown = {};
  if (children.arguments != null) {
    if (typeof children.arguments === "object") args = children.arguments;
    else if (typeof children.arguments === "string") {
      const s = children.arguments.trim();
      if (s.startsWith("{") || s.startsWith("[")) {
        try {
          args = parseJsonExact(s);
        } catch {
          args = { input: s };
        }
      } else args = { input: s };
    } else args = children.arguments;
  } else if (children.parameters != null && typeof children.parameters === "object" && !isExactNumber(children.parameters)) {
    args = children.parameters;
  } else {
    const rest: Record<string, unknown> = { ...children };
    delete rest.tool;
    delete rest.name;
    delete rest.function;
    delete rest.invoke;
    args = rest;
  }
  return { name, arguments: args, source: "devstral_function_xml" };
}

/**
 * Cohere2MoE / North Mini Code:
 *   <|START_ACTION|>[
 *     {"tool_call_id":"0","tool_name":"bash","parameters":{...}},
 *   ]<|END_ACTION|>
 */
function cohereActionItemToAttempt(
  item: unknown,
): ParsedToolAttempt | null {
  if (!item || typeof item !== "object") return null;
  const obj = item as Record<string, unknown>;
  const name =
    (typeof obj.tool_name === "string" && obj.tool_name) ||
    (typeof obj.name === "string" && obj.name) ||
    (obj.function &&
    typeof obj.function === "object" &&
    typeof (obj.function as { name?: unknown }).name === "string"
      ? String((obj.function as { name: string }).name)
      : "");
  if (!name) return null;
  let args: unknown =
    obj.parameters ?? obj.arguments ?? obj.args ?? obj.input ?? {};
  if (typeof args === "string") {
    const s = args.trim();
    if (s.startsWith("{") || s.startsWith("[")) {
      try {
        args = parseJsonExact(s);
      } catch {
        args = { input: s };
      }
    } else {
      args = { input: s };
    }
  }
  const id =
    typeof obj.tool_call_id === "string"
      ? obj.tool_call_id
      : typeof obj.id === "string"
        ? obj.id
        : undefined;
  return {
    name,
    arguments: args,
    source: "cohere_start_action",
    ...(id ? { id } : {}),
  };
}

export function parseCohereActionItems(inner: string): ParsedToolAttempt[] {
  const trimmed = String(inner || "").trim();
  if (!trimmed) return [];
  const attempts: ParsedToolAttempt[] = [];

  // Preferred: JSON array of action objects.
  const arrStart = trimmed.indexOf("[");
  if (arrStart >= 0) {
    const arrJson = balancedJsonArrayAt(trimmed, arrStart);
    if (arrJson) {
      try {
        const items = parseJsonExact(arrJson);
        if (Array.isArray(items)) {
          for (const item of items) {
            const a = cohereActionItemToAttempt(item);
            if (a) attempts.push(a);
          }
          if (attempts.length > 0) return attempts;
        }
      } catch {
        // fall through to single-object
      }
    }
  }

  // North sometimes emits a single object without the array wrapper.
  const objStart = trimmed.indexOf("{");
  if (objStart >= 0) {
    const objJson = balancedJsonObjectAt(trimmed, objStart);
    if (objJson) {
      try {
        const a = cohereActionItemToAttempt(parseJsonExact(objJson));
        if (a) return [a];
      } catch {
        // ignore
      }
    }
  }
  return attempts;
}

/** Extract Cohere/North START_ACTION tool calls + START_TEXT prose. */
export function extractCohereActions(text: string): ExtractBundle {
  let content = stripNorthReasoningMarkers(
    stripAssistantMessageWrappers(text),
  );
  const attempts: ParsedToolAttempt[] = [];

  const actionRe = /<\|START_ACTION\|>\s*([\s\S]*?)\s*<\|END_ACTION\|>/g;
  content = content.replace(actionRe, (_full, inner: string) => {
    const found = parseCohereActionItems(inner);
    for (const a of found) attempts.push(a);
    return "";
  });

  // Unclosed trailing action (stream cut mid-block).
  if (attempts.length === 0) {
    const open = content.indexOf("<|START_ACTION|>");
    if (open >= 0) {
      const inner = content
        .slice(open + "<|START_ACTION|>".length)
        .replace(/<\|END_ACTION\|>[\s\S]*$/g, "");
      const found = parseCohereActionItems(inner);
      if (found.length > 0) {
        attempts.push(...found);
        content = content.slice(0, open);
      }
    }
  }

  const textParts: string[] = [];
  content = content.replace(
    /<\|START_TEXT\|>([\s\S]*?)(?:<\|END_TEXT\|>|$)/g,
    (_full, body: string) => {
      // Preserve exact body whitespace (leading spaces / newlines / indent).
      if (String(body).length > 0) textParts.push(String(body));
      return "";
    },
  );

  // Leftover tool-result chrome should not appear in assistant content.
  content = stripNorthReasoningMarkers(
    content
      .replace(/<\|START_TOOL_RESULT\|>[\s\S]*?(?:<\|END_TOOL_RESULT\|>|$)/g, "")
      .replace(/<\|START_ACTION\|>/g, "")
      .replace(/<\|END_ACTION\|>/g, "")
      .replace(/<\|START_TEXT\|>/g, "")
      .replace(/<\|END_TEXT\|>/g, ""),
  );

  // Tool turns: only START_TEXT is visible content (never intention residue).
  const prose =
    attempts.length > 0
      ? textParts.join("")
      : [...textParts, content].filter((p) => p.length > 0).join("");

  return { content: prose, attempts };
}

/** Shared structured markup extraction (Hermes / Qwen / Devstral / Mistral). */
export function extractStructuredMarkup(text: string): ExtractBundle {
  let content = stripNorthReasoningMarkers(
    stripAssistantMessageWrappers(text),
  );
  const attempts: ParsedToolAttempt[] = [];

  content = content.replace(
    /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi,
    (_full, inner: string) => {
      const a = parseNamedJsonPayload(inner);
      if (a) {
        a.source = "tool_call_xml";
        attempts.push(a);
        return "";
      }
      // Qwen3-Coder and Nemotron Cascade 2 wrap `<function=…>` in this
      // envelope. The body is read by the `<function=` rule below, so it
      // stays. Dropping it here lost a complete Write (Cascade 2, 2026-10-20).
      if (/<function\s*=/i.test(inner)) return inner;
      return "";
    },
  );

  content = content.replace(
    /<tool_call\s+name=["']([^"']+)["']\s*>\s*([\s\S]*?)\s*<\/tool_call>/gi,
    (_full, name: string, inner: string) => {
      const a = parseNamedJsonPayload(inner, name);
      if (a) {
        a.source = "tool_call_named_xml";
        attempts.push(a);
      }
      return "";
    },
  );

  content = content.replace(
    /<function[_-]call\b[^>]*>\s*([\s\S]*?)\s*<\/function[_-]call>/gi,
    (_full, inner: string) => {
      const a = parseDevstralFunctionInner(inner);
      if (a) {
        attempts.push(a);
        return "";
      }
      return _full;
    },
  );

  // [TOOL_CALLS]name[ARGS]{json}
  {
    const re = /\[TOOL_CALLS\]\s*([a-zA-Z0-9_.-]+)\s*\[ARGS\]\s*/gi;
    let m: RegExpExecArray | null;
    const removals: Array<{ start: number; end: number; a: ParsedToolAttempt }> =
      [];
    while ((m = re.exec(content))) {
      const braceAt = m.index + m[0]!.length;
      if (content[braceAt] !== "{") continue;
      const json = balancedJsonObjectAt(content, braceAt);
      if (!json) continue;
      try {
        removals.push({
          start: m.index,
          end: braceAt + json.length,
          a: {
            name: m[1]!.trim(),
            arguments: parseJsonExact(json),
            source: "mistral_tool_calls",
          },
        });
      } catch {
        removals.push({
          start: m.index,
          end: braceAt + json.length,
          a: {
            name: m[1]!.trim(),
            arguments: json,
            source: "mistral_tool_calls_raw",
          },
        });
      }
    }
    for (const r of removals) attempts.push(r.a);
    for (let i = removals.length - 1; i >= 0; i--) {
      const r = removals[i]!;
      content = content.slice(0, r.start) + content.slice(r.end);
    }
  }

  content = content.replace(
    /<tools>\s*([\s\S]*?)\s*<\/tools>/gi,
    (_full, inner: string) => {
      const a = parseNamedJsonPayload(String(inner).trim());
      if (a) {
        a.source = "tools_wrapper";
        attempts.push(a);
        return "";
      }
      return _full;
    },
  );

  content = content.replace(
    /<(function-calls|call)\s*>\s*([\s\S]*?)\s*<\/\1>/gi,
    (_full, _tag: string, inner: string) => {
      const a = parseNamedJsonPayload(String(inner).trim());
      if (a) {
        a.source = "function_calls_wrapper";
        attempts.push(a);
        return "";
      }
      const nested = extractStructuredMarkup(String(inner));
      if (nested.attempts.length > 0) {
        attempts.push(...nested.attempts);
        return nested.content;
      }
      return _full;
    },
  );

  content = content.replace(
    /<function\s*=\s*([^>\s]+)\s*>\s*([\s\S]*?)\s*<\/function>/gi,
    (_full, name: string, inner: string) => {
      const params = parseQwenParameterTags(inner);
      if (params) {
        attempts.push({
          name: name.trim(),
          arguments: params,
          source: "qwen_function_parameter",
        });
        return "";
      }
      const a = parseNamedJsonPayload(inner, name.trim());
      if (a) {
        a.source = "qwen_function_eq";
        a.arguments = sanitizeQwenParameterBleed(a.arguments);
        attempts.push(a);
      }
      return "";
    },
  );

  if (attempts.length === 0) {
    content = content.replace(
      /```(?:tool_call|json)\s*([\s\S]*?)```/gi,
      (_full, inner: string) => {
        const a = parseNamedJsonPayload(String(inner).trim());
        if (a) {
          a.source = "fenced_json";
          attempts.push(a);
          return "";
        }
        return _full;
      },
    );
  }

  if (attempts.length === 0) {
    const trimmed = content.trim();
    const bare = parseNamedJsonPayload(trimmed);
    if (bare && (bare.name || (typeof bare.arguments === "object" && !isExactNumber(bare.arguments)))) {
      if (bare.name) {
        bare.source = "bare_json";
        attempts.push(bare);
        content = "";
      }
    } else {
      const trailing = trimmed.match(
        /(\{[\s\S]*"name"\s*:\s*"[^"]+"[\s\S]*\})\s*$/,
      );
      if (trailing) {
        const a = parseNamedJsonPayload(trailing[1]!);
        if (a) {
          a.source = "trailing_json";
          attempts.push(a);
          content = trimmed.slice(0, trailing.index).trim();
        }
      }
    }
  }

  content = content.replace(/\n{3,}/g, "\n\n").trim();
  return { content, attempts };
}

/**
 * Request-scoped XML tags: `<toolname><arg>…</arg></toolname>` for any
 * supplied tool name (Cline/Roo style without hardcoding names).
 */
export function extractRequestScopedXmlTools(
  text: string,
  tools: AllowedTool[],
): ExtractBundle {
  let content = text;
  const attempts: ParsedToolAttempt[] = [];
  const names = sortedToolNames(tools.map((t) => t.name));
  for (const name of names) {
    const esc = escapeRegExp(name);
    const re = new RegExp(`<${esc}\\b[^>]*>([\\s\\S]*?)<\\/${esc}>`, "gi");
    content = content.replace(re, (_full, inner: string) => {
      const args = parseXmlChildTags(inner);
      if (Object.keys(args).length === 0 && String(inner).trim()) {
        pushAttempt(attempts, name, { input: String(inner).trim() }, "scoped_xml");
      } else {
        pushAttempt(attempts, name, args, "scoped_xml");
      }
      return "";
    });
  }
  return { content: content.replace(/\n{3,}/g, "\n\n").trim(), attempts };
}

/**
 * Mangled plain-text fallbacks using only request tool names:
 *   name_tool{json} | name{json} | name>args | name]args
 */
/**
 * First JSON object glued to a tool name. An extra `{` before the object
 * (`Bash{{"command":"ls"}}`) is still that object.
 */
function jsonObjectAfterName(
  content: string,
  from: number,
): { obj: Record<string, unknown> } | null {
  let i = from;
  while (i < content.length && /\s/.test(content[i]!)) i++;
  while (i < content.length && content[i] === "{") {
    const json = balancedJsonObjectAt(content, i);
    if (json) {
      try {
        const obj = parseJsonExact(json);
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
          return { obj: obj as Record<string, unknown> };
        }
      } catch {
        // The outer braces are not JSON. Step inside.
      }
    }
    i++;
  }
  return null;
}

export function extractMangledByToolNames(
  text: string,
  tools: AllowedTool[],
): ExtractBundle {
  let content = text;
  const attempts: ParsedToolAttempt[] = [];
  const names = sortedToolNames(tools.map((t) => t.name));

  for (const name of names) {
    const esc = escapeRegExp(name);
    const jsonRe = new RegExp(`(${esc})(?:_tool)?\\s*(\\{[\\s\\S]*)$`, "i");
    const jsonMatch = content.match(jsonRe);
    if (jsonMatch && jsonMatch.index != null) {
      // Start at the brace group, past an optional `_tool` suffix.
      const glued = jsonObjectAfterName(
        content,
        jsonMatch.index + jsonMatch[0].length - jsonMatch[2]!.length,
      );
      if (glued) {
        let args: unknown = glued.obj;
        if (
          typeof glued.obj.name === "string" &&
          (glued.obj.arguments != null || glued.obj.parameters != null)
        ) {
          args = glued.obj.arguments ?? glued.obj.parameters ?? {};
        }
        pushAttempt(attempts, name, args, "mangled_json_glue");
        content = content.slice(0, jsonMatch.index).trim();
        return { content, attempts };
      }
    }

    const brokenRe = new RegExp(`(${esc})\\s*[>\\]:]\\s*([\\s\\S]+)$`, "i");
    const broken = content.match(brokenRe);
    if (broken && broken.index != null) {
      const tool = tools.find((t) => t.name === name)!;
      const tail = (broken[2] || "").trim();
      const props = (tool.parameters.properties || {}) as Record<string, unknown>;
      const required = Array.isArray(tool.parameters.required)
        ? (tool.parameters.required as string[])
        : Object.keys(props);
      const key = required[0] || Object.keys(props)[0] || "input";
      if (!plausibleTextArgs({ [key]: tail })) continue;
      pushAttempt(attempts, name, { [key]: tail }, "mangled_broken_sep");
      content = content.slice(0, broken.index).trim();
      return { content, attempts };
    }
  }

  return { content, attempts };
}

/**
 * Element names that are markup in a document, never a tool. The old list held
 * a dozen of these and stopped at `td`, so a generated page turned into calls
 * named `h2` and `h3`.
 */
export const DOCUMENT_ELEMENT =
  /^(a|abbr|address|area|article|aside|audio|b|base|bdi|bdo|blockquote|body|br|button|canvas|caption|circle|cite|code|col|colgroup|data|datalist|dd|defs|del|details|dfn|dialog|div|dl|dt|em|embed|fieldset|figcaption|figure|footer|form|g|h1|h2|h3|h4|h5|h6|head|header|hgroup|hr|html|i|iframe|img|input|ins|kbd|label|legend|li|line|linearGradient|link|main|map|mark|menu|meta|meter|nav|noscript|object|ol|optgroup|option|output|p|param|path|picture|polygon|polyline|pre|progress|q|rect|rp|rt|ruby|s|samp|script|section|select|slot|small|source|span|stop|strong|style|sub|summary|sup|svg|symbol|table|tbody|td|template|text|textarea|tfoot|th|thead|time|title|tr|track|u|ul|use|var|video|wbr)$/i;

/**
 * Parts of a call envelope. A tool is named by the envelope, so these tags can
 * only ever be its scaffolding.
 */
const ENVELOPE_ELEMENT =
  /^(tool_call|function_call|function-call|tools|function-calls|call|assistant_message|final_answer|assistant|arg_key|arg_value|arg|args|arguments|parameter|parameters)$/i;

/**
 * When no request tools are known (legacy cleanup), accept nested XML
 * `<name><arg>…</arg></name>` for identifier-like tags.
 *
 * This runs only when the tool list is empty, which for a coding client means
 * something upstream emptied it. Guess conservatively: the text on this path is
 * far more likely to be a document the model wrote than a call it invented.
 *
 * A call is recognised by carrying named arguments as child elements, the shape
 * Roo and Cline emit. One tag around plain text is prose, whatever the tag is
 * called: Claude Code's permission classifier is required to answer exactly
 * `<severity>0</severity>`, and reading that as a `severity` call returned a
 * phantom tool with empty content, so no verdict reached the client and
 * auto-approve turned itself off (captured 2026-09-05).
 */
export function extractGenericNestedXmlTools(text: string): ExtractBundle {
  // An open envelope with no close is a call that ran out of output budget
  // mid-body. What follows is the unterminated tail of whatever it was writing,
  // so every tag in it belongs to that content: `<h2>` in a half-written page is
  // a heading. Salvaging calls out of it produced ten fictional tools in one
  // turn. Report nothing and let the caller surface the truncation instead.
  if (text.includes("<tool_call>") && !text.includes("</tool_call>")) {
    return { content: text, attempts: [] };
  }
  if (/<!DOCTYPE|<html[\s>]/i.test(text)) {
    return { content: text, attempts: [] };
  }
  let content = text;
  const attempts: ParsedToolAttempt[] = [];
  content = content.replace(
    /<([a-zA-Z_][\w.-]{1,64})\b[^>]*>([\s\S]*?)<\/\1>/gi,
    (full, name: string, inner: string) => {
      if (DOCUMENT_ELEMENT.test(name)) return full;
      if (ENVELOPE_ELEMENT.test(name)) return full;
      const hasChild = /<[a-zA-Z_]/.test(inner);
      const trimmed = String(inner).trim();
      if (!hasChild) return full;
      const args = parseXmlChildTags(inner);
      if (Object.keys(args).length === 0 && trimmed) {
        args.input = trimmed;
      }
      pushAttempt(attempts, name, args, "generic_nested_xml");
      return "";
    },
  );
  return { content: content.replace(/\n{3,}/g, "\n\n").trim(), attempts };
}

/**
 * OpenHands / Devstral plain-text actions (trained format), mapped to
 * request tool names (case-insensitive):
 *   Bash\nls -la
 *   Read\nfilePath=/tmp/a.ts
 *   ...prose.Bash\nls
 *   ...workspaceBash\nls
 */
export function extractOpenHandsStyleActions(
  text: string,
  tools: AllowedTool[],
): ExtractBundle {
  if (!tools.length) return { content: text, attempts: [] };
  let content = text;
  const attempts: ParsedToolAttempt[] = [];
  const names = sortedToolNames(tools.map((t) => t.name));

  for (const name of names) {
    const esc = escapeRegExp(name);
    // Trailing Name\n<body> after start / whitespace / punct / camelCase glue
    const re = new RegExp(
      `(?:^|[\\s.!?]|[a-z0-9])(${esc})\\s*\\n([\\s\\S]+)$`,
      "i",
    );
    const m = content.match(re);
    if (!m || m.index == null) continue;

    const full = m[0]!;
    const nameIdxInFull = full.search(new RegExp(esc, "i"));
    const absStart = m.index + (nameIdxInFull >= 0 ? nameIdxInFull : 0);
    const body = truncateOpenHandsBody(tools, (m[2] || "").trim());
    if (!body) continue;

    const tool = tools.find((t) => t.name === name)!;
    const args = parseOpenHandsArgBody(tool, body);
    if (!plausibleTextArgs(args)) continue;
    pushAttempt(attempts, name, args, "openhands_plaintext");
    content = content.slice(0, absStart).trim();
    return { content, attempts };
  }

  // Also: Name key=value without newline (rare)
  for (const name of names) {
    const esc = escapeRegExp(name);
    const re = new RegExp(
      `(?:^|[\\s.!?])(${esc})\\s+([a-zA-Z_][\\w]*=[\\s\\S]+)$`,
      "i",
    );
    const m = content.match(re);
    if (!m || m.index == null) continue;
    const full = m[0]!;
    const nameIdxInFull = full.search(new RegExp(esc, "i"));
    const absStart = m.index + (nameIdxInFull >= 0 ? nameIdxInFull : 0);
    const tool = tools.find((t) => t.name === name)!;
    const args = parseOpenHandsArgBody(
      tool,
      truncateOpenHandsBody(tools, (m[2] || "").trim()),
    );
    if (!plausibleTextArgs(args)) continue;
    pushAttempt(attempts, name, args, "openhands_kv");
    content = content.slice(0, absStart).trim();
    return { content, attempts };
  }

  return { content, attempts };
}

/** Parameters that name a file. Every runtime spells this a little differently. */
const PATH_PARAM =
  /^(file_?path|filepath|path|target_?file|notebook_?path|file_?name|old_?path|new_?path|dir(ectory)?)$/i;

/**
 * Whether free text is a believable value for the parameter it landed in.
 *
 * The heuristics below turn loose prose into arguments, which is what makes
 * them useful for models that never learned to emit real tool calls and what
 * makes them dangerous for models that did. A model that answered in prose and
 * happened to write a tool's name at the end of a line had its entire answer
 * handed to Read as a file path: the client reported ENAMETOOLONG against a
 * path made of the model's own summary, the model apologised and repeated the
 * summary, and the pair of them did that for as long as anyone watched.
 *
 * A path is one line and short. A shell command or a file body is legitimately
 * long and multi-line, so only paths are limited that way. A markdown bullet
 * or heading is an answer in every parameter, including one named args.
 */
function plausibleTextArgs(args: Record<string, unknown>): boolean {
  for (const [key, value] of Object.entries(args)) {
    if (typeof value !== "string") continue;
    if (PATH_PARAM.test(key) && (value.includes("\n") || value.length > 512)) {
      return false;
    }
    // Markdown ordering and bullets belong to an answer, never to a call.
    if (/^\s*(?:[-*+]\s|#{1,6}\s|\d+\.\s)/.test(value)) return false;
  }
  return true;
}

/** Stop OpenHands body before a following tool name or glued prose. */
function truncateOpenHandsBody(tools: AllowedTool[], body: string): string {
  if (!body) return body;
  let cut = body.length;
  for (const name of sortedToolNames(tools.map((t) => t.name))) {
    const esc = escapeRegExp(name);
    const re = new RegExp(`(?:[\\s.!?]|[a-z0-9])(${esc})\\s*\\n`, "i");
    const m = re.exec(body);
    if (m && m.index != null) {
      const nameAt = m.index + m[0]!.search(new RegExp(esc, "i"));
      if (nameAt > 0 && nameAt < cut) cut = nameAt;
    }
  }
  // "ls -laLet me analyze" → cut before glued sentence
  const prose = body.search(
    /(?<=\S)(?=(?:Let|First|Here|I|I'll|Sure|Now|Next|Then)\s)/,
  );
  if (prose > 0 && prose < cut) cut = prose;
  return body.slice(0, cut).trim();
}

function parseOpenHandsArgBody(
  tool: AllowedTool,
  body: string,
): Record<string, unknown> {
  const props = (tool.parameters.properties || {}) as Record<string, unknown>;
  const required = Array.isArray(tool.parameters.required)
    ? (tool.parameters.required as string[])
    : Object.keys(props);
  const propKeys = Object.keys(props);

  // key=value lines / inline
  const kv: Record<string, unknown> = {};
  const lineRe = /^([a-zA-Z_][\w]*)\s*=\s*(.*)$/gm;
  let km: RegExpExecArray | null;
  let anyKv = false;
  while ((km = lineRe.exec(body))) {
    anyKv = true;
    const key = km[1]!;
    let val: unknown = km[2]!.trim();
    // Prefer exact schema key casing
    const schemaKey =
      propKeys.find((k) => k === key) ||
      propKeys.find((k) => k.toLowerCase() === key.toLowerCase()) ||
      key;
    if (
      typeof val === "string" &&
      ((val.startsWith("{") && val.endsWith("}")) ||
        (val.startsWith("[") && val.endsWith("]")))
    ) {
      try {
        val = parseJsonExact(val);
      } catch {
        // keep string
      }
    }
    kv[schemaKey] = val;
  }
  if (anyKv && Object.keys(kv).length > 0) return kv;

  // Single primary arg from schema
  const primary =
    required.find((k) => propKeys.includes(k)) ||
    propKeys[0] ||
    required[0] ||
    "command";
  // bash / shell tools often get the whole body as command
  return { [primary]: body };
}

/* ------------------------------------------------------------------ *
 * <tool_call>NAME<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
 *
 * Poolside Laguna emits this, but it lives here rather than in one adapter:
 * the shape is identified by its own markup, not by the model id. A model
 * served under an unexpected name still gets parsed instead of leaking raw
 * markup to the client as assistant text.
 * ------------------------------------------------------------------ */

const AK_TOOL_OPEN = "<tool_call>";
const AK_TOOL_CLOSE = "</tool_call>";
const AK_KEY_OPEN = "<arg_key>";
const AK_KEY_CLOSE = "</arg_key>";
const AK_VALUE_OPEN = "<arg_value>";
const AK_VALUE_CLOSE = "</arg_value>";

export function hasArgKeyMarkup(text: string): boolean {
  return !!text && text.includes(AK_KEY_OPEN) && text.includes(AK_TOOL_OPEN);
}

function argKeyDeclaredType(
  tool: AllowedTool | undefined,
  key: string,
): string | undefined {
  const props = tool?.parameters?.properties;
  if (!props || typeof props !== "object") return undefined;
  const spec = (props as Record<string, unknown>)[key];
  if (!spec || typeof spec !== "object") return undefined;
  const t = (spec as { type?: unknown }).type;
  if (typeof t === "string") return t;
  // Nullable unions arrive as ["string","null"]; the first entry is the shape.
  if (Array.isArray(t)) {
    const first = t.find((x) => typeof x === "string" && x !== "null");
    if (typeof first === "string") return first;
  }
  return undefined;
}

function jsonOr(raw: string, fallback: unknown): unknown {
  try {
    return parseJsonExact(raw);
  } catch {
    return fallback;
  }
}

/** Coerce one raw `<arg_value>` body using the declared schema type. */
export function coerceArgKeyValue(
  raw: string,
  declared: string | undefined,
): unknown {
  // Verbatim: an edit's old_string must match the file byte for byte, so a
  // string parameter is never trimmed and never reinterpreted.
  if (declared === "string") return raw;

  const trimmed = raw.trim();

  if (declared === "boolean") {
    if (/^true$/i.test(trimmed)) return true;
    if (/^false$/i.test(trimmed)) return false;
    return raw;
  }
  if (declared === "number" || declared === "integer") {
    return numberFromText(trimmed) ?? raw;
  }
  if (declared === "object" || declared === "array") {
    return jsonOr(trimmed, raw);
  }

  // Undeclared (tool schema missing). Guess conservatively; downstream schema
  // validation repairs what this gets wrong.
  if (/^true$/i.test(trimmed)) return true;
  if (/^false$/i.test(trimmed)) return false;
  if (trimmed === "null") return null;
  if (/^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(trimmed)) return numberFromText(trimmed) ?? raw;
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    return jsonOr(trimmed, raw);
  }
  return raw;
}

/**
 * End of the value body starting at `from`.
 *
 * A file body can legitimately contain the literal `</arg_value>`, so prefer a
 * terminator that is actually followed by the next key or the call close.
 */
function argKeyValueEnd(block: string, from: number): number {
  let i = block.indexOf(AK_VALUE_CLOSE, from);
  while (i >= 0) {
    const after = block.slice(i + AK_VALUE_CLOSE.length).replace(/^\s*/, "");
    if (
      after.startsWith(AK_KEY_OPEN) ||
      after.startsWith(AK_TOOL_CLOSE) ||
      after === ""
    ) {
      return i;
    }
    const next = block.indexOf(AK_VALUE_CLOSE, i + AK_VALUE_CLOSE.length);
    if (next < 0) return i;
    i = next;
  }
  return -1;
}

/** Parse one complete `<tool_call>…</tool_call>` block. */
export function parseArgKeyToolCall(
  block: string,
  tools: AllowedTool[],
): ParsedToolAttempt | null {
  if (!block.startsWith(AK_TOOL_OPEN)) return null;
  const closeAt = block.lastIndexOf(AK_TOOL_CLOSE);
  if (closeAt < 0) return null;

  const body = block.slice(AK_TOOL_OPEN.length, closeAt);
  const firstKey = body.indexOf(AK_KEY_OPEN);
  // No arg_key markup: this is Hermes-style JSON, not ours.
  if (firstKey < 0) return null;
  const name = body.slice(0, firstKey).trim();
  if (!name || !/^[A-Za-z0-9_.-]+$/.test(name)) return null;

  const tool = tools.find((t) => t.name === name);
  const args: Record<string, unknown> = {};

  let i = firstKey;
  while (i >= 0) {
    const keyEnd = body.indexOf(AK_KEY_CLOSE, i);
    if (keyEnd < 0) break;
    const key = body.slice(i + AK_KEY_OPEN.length, keyEnd).trim();
    const valueStart = body.indexOf(AK_VALUE_OPEN, keyEnd);
    if (valueStart < 0) break;
    const valEnd = argKeyValueEnd(body, valueStart + AK_VALUE_OPEN.length);
    if (valEnd < 0) break;
    const raw = body.slice(valueStart + AK_VALUE_OPEN.length, valEnd);
    if (key) args[key] = coerceArgKeyValue(raw, argKeyDeclaredType(tool, key));
    i = body.indexOf(AK_KEY_OPEN, valEnd);
  }

  return { name, arguments: args, source: "arg_key_tool_call" };
}

export function extractArgKeyToolCalls(
  text: string,
  tools: AllowedTool[],
): ExtractBundle {
  const attempts: ParsedToolAttempt[] = [];
  if (!hasArgKeyMarkup(text)) return { content: text || "", attempts };

  let out = "";
  let i = 0;
  while (i < text.length) {
    const start = text.indexOf(AK_TOOL_OPEN, i);
    if (start < 0) {
      out += text.slice(i);
      break;
    }
    out += text.slice(i, start);
    const close = text.indexOf(AK_TOOL_CLOSE, start);
    if (close < 0) {
      // Truncated call (hit max_tokens). Emitting it would apply a half-written
      // edit, so leave it as content for the repair path.
      out += text.slice(start);
      break;
    }
    const end = close + AK_TOOL_CLOSE.length;
    const parsed = parseArgKeyToolCall(text.slice(start, end), tools);
    if (parsed) attempts.push(parsed);
    else out += text.slice(start, end);
    i = end;
  }

  return { content: out.trim(), attempts };
}

export function extractAllForTools(
  text: string,
  tools: AllowedTool[],
): ExtractBundle {
  // Always strip North thinking first - markers must never reach OpenAI content.
  const withoutThinking = stripNorthReasoningMarkers(
    stripAssistantMessageWrappers(text),
  );
  // Cohere/North native markers first (unique tokens; cheap no-op otherwise).
  if (/<\|START_ACTION\|>/i.test(text) || /<\|START_ACTION\|>/i.test(withoutThinking)) {
    const cohere = extractCohereActions(text);
    if (cohere.attempts.length > 0) return cohere;
  }
  // Before structured markup: both use <tool_call>, but this one carries
  // arg_key pairs rather than a JSON body.
  if (hasArgKeyMarkup(withoutThinking)) {
    const argKey = extractArgKeyToolCalls(withoutThinking, tools);
    if (argKey.attempts.length > 0) return argKey;
  }
  const structured = extractStructuredMarkup(withoutThinking);
  if (structured.attempts.length > 0) return structured;
  if (tools.length > 0) {
    const xml = extractRequestScopedXmlTools(structured.content, tools);
    if (xml.attempts.length > 0) return xml;
    const openhands = extractOpenHandsStyleActions(xml.content, tools);
    if (openhands.attempts.length > 0) return openhands;
    return extractMangledByToolNames(openhands.content, tools);
  }
  const generic = extractGenericNestedXmlTools(structured.content);
  if (generic.attempts.length > 0) return generic;
  return extractMangledByToolNames(generic.content, tools);
}
