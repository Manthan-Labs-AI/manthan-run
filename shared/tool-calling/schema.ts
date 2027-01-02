/**
 * OpenAI tools request parsing + lightweight JSON Schema validation.
 * No hardcoded client tool names - only schemas from the current request.
 */

import type {
  AllowedTool,
  OpenAIToolDefinition,
  SchemaValidationResult,
} from "./types";
import {
  isExactInteger,
  isExactNumber,
  jsonValueToString,
  numberFromText,
  parseJsonExact,
} from "../exact-json-numbers";

export function newToolCallId(): string {
  return `call_${Math.random().toString(36).slice(2, 12)}`;
}

export function argsToString(args: unknown): string {
  if (typeof args === "string") return args;
  try {
    return JSON.stringify(args ?? {});
  } catch {
    return "{}";
  }
}

/** Parse OpenAI `tools` array into allowed tools for this request. */
export function parseRequestTools(tools: unknown): AllowedTool[] {
  if (!Array.isArray(tools)) return [];
  const out: AllowedTool[] = [];
  const seen = new Set<string>();
  for (const item of tools) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const fn =
      (rec.function as Record<string, unknown> | undefined) ||
      (rec.type === "function" ? rec : undefined);
    const name =
      (fn && typeof fn.name === "string" && fn.name.trim()) ||
      (typeof rec.name === "string" ? rec.name.trim() : "");
    if (!name || seen.has(name)) continue;
    seen.add(name);
    const parameters =
      fn && fn.parameters && typeof fn.parameters === "object"
        ? (fn.parameters as Record<string, unknown>)
        : rec.parameters && typeof rec.parameters === "object"
          ? (rec.parameters as Record<string, unknown>)
          : { type: "object", properties: {} };
    const description =
      (fn && typeof fn.description === "string" && fn.description) ||
      (typeof rec.description === "string" ? rec.description : undefined);
    out.push({ name, description, parameters });
  }
  return out;
}

export function toolNamesOf(tools: AllowedTool[]): string[] {
  return tools.map((t) => t.name);
}

export function findAllowedTool(
  tools: AllowedTool[],
  name: string,
): AllowedTool | undefined {
  const lower = name.toLowerCase();
  return (
    tools.find((t) => t.name === name) ||
    tools.find((t) => t.name.toLowerCase() === lower)
  );
}

/** Resolve model-emitted name to the exact client-supplied spelling. */
export function canonicalToolName(
  tools: AllowedTool[],
  name: string,
): string | null {
  const hit = findAllowedTool(tools, name);
  return hit ? hit.name : null;
}

function isType(value: unknown, type: string): boolean {
  switch (type) {
    case "string":
      return typeof value === "string";
    case "number":
      return (typeof value === "number" && Number.isFinite(value)) || isExactNumber(value);
    case "integer":
      return (typeof value === "number" && Number.isInteger(value)) || isExactInteger(value);
    case "boolean":
      return typeof value === "boolean";
    case "object":
      return value !== null && typeof value === "object" && !Array.isArray(value) && !isExactNumber(value);
    case "array":
      return Array.isArray(value);
    case "null":
      return value === null;
    default:
      return true;
  }
}

function coerceToType(value: unknown, type: string): unknown {
  if (isType(value, type)) return value;
  if (type === "string") {
    if (value == null) return "";
    return jsonValueToString(value);
  }
  if (type === "number" || type === "integer") {
    const n = typeof value === "string" ? numberFromText(value) : null;
    if (typeof n === "number") return type === "integer" ? Math.trunc(n) : n;
    if (n) return n;
  }
  if (type === "boolean") {
    if (value === "true" || value === 1) return true;
    if (value === "false" || value === 0) return false;
  }
  if (type === "array" && typeof value === "string") {
    try {
      const p = parseJsonExact(value);
      if (Array.isArray(p)) return p;
    } catch {
      // ignore
    }
  }
  if (type === "object" && typeof value === "string") {
    try {
      const p = parseJsonExact(value);
      if (p && typeof p === "object" && !Array.isArray(p)) return p;
    } catch {
      // ignore
    }
  }
  return value;
}

/**
 * Validate / lightly repair arguments against the tool's JSON Schema.
 * Only unambiguous coercions (string↔number, "true"/"false", JSON-in-string).
 */
export function validateToolArguments(
  tool: AllowedTool,
  rawArgs: unknown,
): { result: SchemaValidationResult; argumentsJson: string } {
  let parsed: unknown = rawArgs;
  let repaired = false;

  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) {
      parsed = {};
    } else {
      try {
        parsed = parseJsonExact(trimmed);
      } catch {
        // Unambiguous single-property repair when schema has exactly one required string.
        const props = (tool.parameters.properties || {}) as Record<
          string,
          { type?: string }
        >;
        const required = Array.isArray(tool.parameters.required)
          ? (tool.parameters.required as string[])
          : Object.keys(props);
        if (required.length === 1) {
          const key = required[0]!;
          const propType = props[key]?.type || "string";
          if (propType === "string" || !props[key]?.type) {
            parsed = { [key]: trimmed };
            repaired = true;
          } else {
            return {
              result: {
                ok: false,
                repaired: false,
                error: `arguments are not valid JSON for tool "${tool.name}"`,
                code: "invalid_json",
              },
              argumentsJson: trimmed,
            };
          }
        } else {
          return {
            result: {
              ok: false,
              repaired: false,
              error: `arguments are not valid JSON for tool "${tool.name}"`,
              code: "invalid_json",
            },
            argumentsJson: trimmed,
          };
        }
      }
    }
  }

  if (parsed == null || typeof parsed !== "object" || Array.isArray(parsed) || isExactNumber(parsed)) {
    // Single required string param: wrap scalar.
    const props = (tool.parameters.properties || {}) as Record<
      string,
      { type?: string }
    >;
    const required = Array.isArray(tool.parameters.required)
      ? (tool.parameters.required as string[])
      : [];
    if (required.length === 1 && (props[required[0]!]?.type === "string" || !props[required[0]!])) {
      parsed = { [required[0]!]: parsed == null ? "" : jsonValueToString(parsed) };
      repaired = true;
    } else {
      return {
        result: {
          ok: false,
          repaired: false,
          error: `arguments must be a JSON object for tool "${tool.name}"`,
          code: "schema_mismatch",
        },
        argumentsJson: argsToString(rawArgs),
      };
    }
  }

  const obj = { ...(parsed as Record<string, unknown>) };
  const schema = tool.parameters;
  const props = (schema.properties || {}) as Record<
    string,
    Record<string, unknown>
  >;
  const required = Array.isArray(schema.required)
    ? (schema.required as string[])
    : [];

  for (const key of required) {
    if (!(key in obj) || obj[key] === undefined) {
      return {
        result: {
          ok: false,
          repaired,
          error: `missing required argument "${key}" for tool "${tool.name}"`,
          code: "schema_mismatch",
        },
        argumentsJson: argsToString(obj),
      };
    }
  }

  for (const [key, propSchema] of Object.entries(props)) {
    if (!(key in obj) || obj[key] === undefined) continue;
    const types = Array.isArray(propSchema.type)
      ? (propSchema.type as string[])
      : typeof propSchema.type === "string"
        ? [propSchema.type]
        : [];
    if (types.length === 0) continue;
    if (types.some((t) => isType(obj[key], t))) continue;
    let coerced: unknown = obj[key];
    let ok = false;
    for (const t of types) {
      const c = coerceToType(obj[key], t);
      if (isType(c, t)) {
        coerced = c;
        ok = true;
        repaired = true;
        break;
      }
    }
    if (!ok) {
      return {
        result: {
          ok: false,
          repaired,
          error: `argument "${key}" has wrong type for tool "${tool.name}" (expected ${types.join("|")})`,
          code: "schema_mismatch",
        },
        argumentsJson: argsToString(obj),
      };
    }
    obj[key] = coerced;
  }

  return {
    result: { ok: true, repaired },
    argumentsJson: argsToString(obj),
  };
}

/** Normalize unknown tool_calls array; preserve ids when present. */
export function normalizeToolCalls(
  raw: unknown,
): import("./types").OpenAIToolCall[] | undefined {
  if (!Array.isArray(raw) || raw.length === 0) return undefined;
  const out: import("./types").OpenAIToolCall[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const fn = rec.function as Record<string, unknown> | undefined;
    const name =
      (fn && typeof fn.name === "string" && fn.name) ||
      (typeof rec.name === "string" ? rec.name : "");
    if (!name) continue;
    const args =
      (fn && fn.arguments != null ? fn.arguments : rec.arguments) ?? "{}";
    out.push({
      id:
        typeof rec.id === "string" && rec.id
          ? rec.id
          : newToolCallId(),
      type: "function",
      function: {
        name,
        arguments: argsToString(args),
      },
    });
  }
  return out.length ? out : undefined;
}

export function toOpenAIToolDefinitions(
  tools: AllowedTool[],
): OpenAIToolDefinition[] {
  return tools.map((t) => ({
    type: "function" as const,
    function: {
      name: t.name,
      ...(t.description ? { description: t.description } : {}),
      parameters: t.parameters,
    },
  }));
}
