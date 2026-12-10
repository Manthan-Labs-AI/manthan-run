/**
 * Make OpenAI tool JSON Schemas acceptable to llama.cpp's
 * json-schema-to-grammar converter (used for constrained tool calling).
 *
 * Kilo / MCP / OpenClaw packs routinely break GBNF conversion via:
 * - unanchored / PCRE `pattern`
 * - huge `maxLength` / `minLength` repetition
 * - oneOf / anyOf / $ref / const / complex enums
 * - nested schemas that produce unparseable grammar
 *
 * Default policy: emit a **minimal** schema (object + simple props only).
 * Clients still validate; the model still sees tool names + property keys.
 */

import { capabilitiesForModelRef } from "../model-capabilities";
import {
  BASH_BACKGROUND_CONTRACT,
  BASH_RUN_IN_BACKGROUND_FIELD,
} from "./bash-background";

const MAX_STRING_LEN_FOR_GRAMMAR = 2048;

const SIMPLE_TYPES = new Set([
  "string",
  "number",
  "integer",
  "boolean",
  "object",
  "array",
  "null",
]);

/** Unsupported constructs → drop the pattern (keep the field as free string). */
const UNSUPPORTED_PATTERN =
  /\(\?[=!<]|\\[bB]|\\[pP]\{|\\[uU]\{|\\x\{/;

function rewritePatternShorthands(pattern: string): string {
  let out = "";
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i]!;
    if (c === "\\" && i + 1 < pattern.length) {
      const n = pattern[i + 1]!;
      const mapped: Record<string, string> = {
        d: "[0-9]",
        D: "[^0-9]",
        w: "[A-Za-z0-9_]",
        W: "[^A-Za-z0-9_]",
        s: "[ \\t\\n\\r]",
        S: "[^ \\t\\n\\r]",
      };
      if (mapped[n]) {
        out += mapped[n];
        i += 1;
        continue;
      }
      out += `\\${n}`;
      i += 1;
      continue;
    }
    out += c;
  }
  return out;
}

/**
 * Anchor + rewrite a JSON Schema `pattern`, or return null to drop it.
 * Default: drop (set LLAMA_KEEP_SCHEMA_PATTERNS=1 to keep rewritten ones).
 */
export function sanitizePatternForLlama(pattern: string): string | null {
  if ((process.env.LLAMA_KEEP_SCHEMA_PATTERNS || "").trim() !== "1") {
    return null;
  }

  let p = pattern.trim();
  if (!p) return null;

  if (!p.startsWith("^")) p = `^${p}`;
  if (!p.endsWith("$")) p = `${p}$`;

  p = rewritePatternShorthands(p);

  if (UNSUPPORTED_PATTERN.test(p)) return null;
  return p;
}

function asTypeList(type: unknown): string[] {
  if (typeof type === "string") return [type];
  if (Array.isArray(type)) {
    return type.filter((t): t is string => typeof t === "string");
  }
  return [];
}

function pickSimpleType(schema: Record<string, unknown>): string {
  const types = asTypeList(schema.type).filter((t) => SIMPLE_TYPES.has(t));
  if (types.includes("string")) return "string";
  if (types.includes("integer")) return "integer";
  if (types.includes("number")) return "number";
  if (types.includes("boolean")) return "boolean";
  if (types.includes("array")) return "array";
  if (types.includes("object")) return "object";
  // Infer from shape when type omitted.
  if (schema.properties && typeof schema.properties === "object") return "object";
  if (schema.items != null) return "array";
  if (Array.isArray(schema.enum) && schema.enum.every((e) => typeof e === "string")) {
    return "string";
  }
  return "string";
}

function simplifyEnum(values: unknown): string[] | undefined {
  if (!Array.isArray(values) || values.length === 0) return undefined;
  // Only keep short, plain string enums - anything else blows GBNF easily.
  const out: string[] = [];
  for (const v of values) {
    if (typeof v !== "string") return undefined;
    if (v.length > 64) return undefined;
    if (/["\\\n\r\t]/.test(v)) return undefined;
    out.push(v);
    if (out.length > 24) return undefined;
  }
  return out;
}

/** Collapse one JSON Schema node to a llama-safe subset. */
export function simplifySchemaForLlama(schema: unknown, depth = 0): Record<string, unknown> {
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) {
    return { type: "string" };
  }
  if (depth > 4) return { type: "string" };

  const src = schema as Record<string, unknown>;
  // Prefer first concrete branch of unions - full oneOf/anyOf often breaks GBNF.
  for (const key of ["oneOf", "anyOf", "allOf"] as const) {
    const branch = src[key];
    if (Array.isArray(branch) && branch.length > 0) {
      return simplifySchemaForLlama(branch[0], depth + 1);
    }
  }
  if (src.$ref || src.$defs || src.definitions) {
    return { type: "string" };
  }

  const type = pickSimpleType(src);
  const out: Record<string, unknown> = { type };

  if (typeof src.description === "string" && src.description.trim()) {
    // Keep short descriptions for the model prompt; grammar ignores them.
    out.description = src.description.slice(0, 400);
  }

  if (type === "object") {
    const propsIn =
      src.properties && typeof src.properties === "object"
        ? (src.properties as Record<string, unknown>)
        : {};
    const propsOut: Record<string, unknown> = {};
    for (const [name, propSchema] of Object.entries(propsIn)) {
      // GBNF rule names derive from property keys - keep them tame.
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) continue;
      propsOut[name] = simplifySchemaForLlama(propSchema, depth + 1);
    }
    out.properties = propsOut;
    if (Array.isArray(src.required)) {
      const req = src.required.filter(
        (r): r is string => typeof r === "string" && r in propsOut,
      );
      if (req.length) out.required = req;
    }
    // additionalProperties:false makes very strict grammars; omit.
    return out;
  }

  if (type === "array") {
    out.items = simplifySchemaForLlama(src.items ?? { type: "string" }, depth + 1);
    return out;
  }

  if (type === "string") {
    // JSON Schema `const` is one legal value. Dropping it turns the field into
    // a free string, so the model sends "completed" where the client only
    // accepts "proactive". A one-value enum is the llama-safe form of that.
    let enm = simplifyEnum(src.enum);
    if (!enm && typeof src.const === "string") enm = simplifyEnum([src.const]);
    if (enm) out.enum = enm;
    // Drop minLength/maxLength - llama expands these into huge repetition rules.
    if ((process.env.LLAMA_KEEP_SCHEMA_PATTERNS || "").trim() === "1") {
      if (typeof src.pattern === "string") {
        const fixed = sanitizePatternForLlama(src.pattern);
        if (fixed) out.pattern = fixed;
      }
      if (
        typeof src.maxLength === "number" &&
        Number.isFinite(src.maxLength) &&
        src.maxLength > 0
      ) {
        out.maxLength = Math.min(src.maxLength, MAX_STRING_LEN_FOR_GRAMMAR);
      }
    }
    return out;
  }

  return out;
}

function strengthenBashBackground(fn: Record<string, unknown>): void {
  if (!/^bash$/i.test(String(fn.name || ""))) return;
  const params = fn.parameters;
  if (!params || typeof params !== "object") return;
  const props = (params as Record<string, unknown>).properties;
  if (!props || typeof props !== "object") return;
  const field = (props as Record<string, unknown>).run_in_background;
  if (!field || typeof field !== "object") return;
  const prev = typeof fn.description === "string" ? fn.description : "";
  if (!prev.includes("run_in_background=true")) {
    fn.description = prev
      ? `${BASH_BACKGROUND_CONTRACT}\n\n${prev}`
      : BASH_BACKGROUND_CONTRACT;
  }
  (field as Record<string, unknown>).description = BASH_RUN_IN_BACKGROUND_FIELD;
}

function simplifyTool(tool: unknown): unknown {
  if (!tool || typeof tool !== "object") return tool;
  const t = tool as Record<string, unknown>;
  const fn =
    t.function && typeof t.function === "object"
      ? (t.function as Record<string, unknown>)
      : null;
  if (!fn) return tool;

  const name = typeof fn.name === "string" ? fn.name : "";
  // Skip tools whose names would produce broken GBNF identifiers.
  if (name && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
    return {
      ...t,
      function: {
        ...fn,
        name: name.replace(/[^A-Za-z0-9_]/g, "_").replace(/^(\d)/, "_$1"),
        parameters: simplifySchemaForLlama(fn.parameters ?? { type: "object" }),
      },
    };
  }

  const nextFn: Record<string, unknown> = {
    ...fn,
    parameters: simplifySchemaForLlama(fn.parameters ?? { type: "object" }),
  };
  strengthenBashBackground(nextFn);
  return { ...t, function: nextFn };
}

/** Deep-clone and sanitize an OpenAI `tools` array for llama-server. */
export function sanitizeToolsForLlama(tools: unknown): unknown {
  if (!Array.isArray(tools)) return tools;
  // Opt-out: LLAMA_SIMPLIFY_TOOL_SCHEMAS=0 keeps legacy pattern-only sanitize.
  if ((process.env.LLAMA_SIMPLIFY_TOOL_SCHEMAS || "1").trim() === "0") {
    return tools.map((tool) => legacySanitizeSchemaNode(tool));
  }
  return tools.map((tool) => simplifyTool(tool));
}

/**
 * vLLM / OpenAI-compatible servers reject `tools: []`.
 * Sanitize and return tools only when non-empty; otherwise undefined (omit field).
 */
export function toolsForUpstreamRequest(tools: unknown): unknown | undefined {
  if (!Array.isArray(tools) || tools.length === 0) return undefined;
  return sanitizeToolsForLlama(tools);
}

/**
 * Laguna + vLLM `poolside_v1`: explicit `tool_choice: "auto"` drops the
 * reasoning stream (thinking lands in content or is skipped). Omitting the
 * field keeps `tools[]` callable and restores `delta.reasoning`.
 * Leave `none` / `required` / named tool choice unchanged. Other models: pass through.
 * Same omit applies for Laguna + SGLang (`runtimeKind: "sglang"`).
 *
 * SGLang + gpt-oss: `tool_choice: "required"` enables structural-tag constraints
 * that prevent the Harmony gpt-oss detector from seeing commentary tool calls
 * (`tool_calls` stays null, `finish_reason=stop`). Coerce to `"auto"`.
 *
 * @see https://huggingface.co/poolside/Laguna-S-2.1/discussions/15
 */
export function toolChoiceForUpstream(opts: {
  toolChoice?: unknown;
  modelId?: string | null;
  runtimeKind?: string | null;
}): unknown | undefined {
  const tc = opts.toolChoice;
  const modelId = String(opts.modelId || "");
  const isLaguna = /laguna/i.test(modelId);
  const isGptOss = /gpt-oss/i.test(modelId);
  const rk = String(opts.runtimeKind || "").toLowerCase();
  const isGpuServer = rk === "vllm" || rk === "sglang";
  if (isLaguna && isGpuServer) {
    if (tc === undefined || tc === null) return undefined;
    if (typeof tc === "string" && tc.trim().toLowerCase() === "auto") {
      return undefined;
    }
  }
  // Named tool choice (`{ type: "function", … }`) also counts as "required"
  // in SGLang's serving_chat `_process_tool_calls` - same breakage for gpt-oss.
  if (rk === "sglang" && isGptOss) {
    if (typeof tc === "string" && tc.trim().toLowerCase() === "required") {
      return "auto";
    }
    if (tc && typeof tc === "object") {
      return "auto";
    }
  }
  // Hermes models (Mellum) follow vLLM --enable-auto-tool-choice.
  // llama.cpp already treats a missing tool_choice as auto; send it explicitly.
  if (
    (tc === undefined || tc === null) &&
    capabilitiesForModelRef(modelId).tool_parser === "hermes"
  ) {
    return "auto";
  }
  return tc === null ? undefined : tc;
}

/** Attach tools / tool_choice / parallel_tool_calls only when tools is non-empty. */
export function attachToolsToUpstreamBody(
  body: Record<string, unknown>,
  opts: {
    tools?: unknown;
    tool_choice?: unknown;
    parallel_tool_calls?: unknown;
  },
): boolean {
  const tools = toolsForUpstreamRequest(opts.tools);
  if (tools === undefined) {
    scrubEmptyToolsFromUpstreamBody(body);
    return false;
  }
  body.tools = tools;
  if (opts.tool_choice !== undefined) body.tool_choice = opts.tool_choice;
  if (opts.parallel_tool_calls !== undefined) {
    body.parallel_tool_calls = opts.parallel_tool_calls;
  }
  return true;
}

/**
 * Last-line guard before JSON.stringify → vLLM.
 * Deletes `tools` / `tool_choice` / `parallel_tool_calls` when tools is missing or [].
 */
export function scrubEmptyToolsFromUpstreamBody(
  body: Record<string, unknown>,
): void {
  const tools = body.tools;
  if (tools === undefined || (Array.isArray(tools) && tools.length === 0)) {
    delete body.tools;
    delete body.tool_choice;
    delete body.parallel_tool_calls;
  }
}

/** Previous lighter sanitize (pattern / maxLength only). */
function legacySanitizeSchemaNode(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(legacySanitizeSchemaNode);
  if (!value || typeof value !== "object") return value;

  const obj = value as Record<string, unknown>;
  const out: Record<string, unknown> = {};

  for (const [k, v] of Object.entries(obj)) {
    if (k === "pattern") {
      if (typeof v === "string") {
        const fixed = sanitizePatternForLlama(v);
        if (fixed) out.pattern = fixed;
      }
      continue;
    }
    if (
      (k === "maxLength" || k === "maxItems") &&
      typeof v === "number" &&
      Number.isFinite(v) &&
      v > MAX_STRING_LEN_FOR_GRAMMAR
    ) {
      out[k] = MAX_STRING_LEN_FOR_GRAMMAR;
      continue;
    }
    out[k] = legacySanitizeSchemaNode(v);
  }
  return out;
}
