/**
 * Cline/Kilo base-prefix: stable system rules + tool schemas only.
 * Session-specific chrome (env, memory blocks, skills, project files) stays
 * out of the warm/restore fingerprint so the shared KV hits across chats.
 */
import { createHash } from "node:crypto";
import { sanitizeToolsForLlama } from "./tool-calling/llama-schema";

export type BasePrefixMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  /** Must survive split - OpenCode/Cline tool loops break without these. */
  tool_calls?: unknown;
  tool_call_id?: string;
  name?: string;
  /** North prior thinking - must survive base split for tool follow-ups. */
  reasoning_content?: string;
};

function passThroughToolFields(
  m: BasePrefixMessage,
): Pick<
  BasePrefixMessage,
  "tool_calls" | "tool_call_id" | "name" | "reasoning_content"
> {
  return {
    ...(m.tool_calls != null ? { tool_calls: m.tool_calls } : {}),
    ...(typeof m.tool_call_id === "string" ? { tool_call_id: m.tool_call_id } : {}),
    ...(typeof m.name === "string" ? { name: m.name } : {}),
    ...(typeof m.reasoning_content === "string" && m.reasoning_content
      ? { reasoning_content: m.reasoning_content }
      : {}),
  };
}

/**
 * v4: chat-verified warm (bin restore alone fails LCP on sharded RPC).
 * Bump invalidates stale `.bin` fingerprints so READY re-warms correctly.
 */
export const BASE_PREFIX_VERSION = 4;

const PROJECT_BLOCK =
  /<environment_details>[\s\S]*?<\/environment_details>/gi;
const ENV_BLOCK = /<env>[\s\S]*?<\/env>/gi;
/**
 * Kilo appends env/memory/skills after this banner. Everything from here to
 * EOS is session chrome - strip as one chunk so orphan digests can't leak.
 */
const KILO_ENV_BANNER_TAIL =
  /(?:^|\n)Here is some useful information about the environment you are running in:[\s\S]*$/i;
const FILE_DUMP =
  /(?:^|\n)(?:file_content|File contents? of|<file(?:_content)?[^>]*>)[^\n]*\n[\s\S]*?(?=\n(?:file_content|File contents?|<file|Tool \[|<|\[ERROR\]|#\s)|$)/gi;
const OPEN_FILES =
  /(?:^|\n)(?:open_and_recently_viewed_files|currently_open|workspace_files|visible_files|Current Working Directory)[\s\S]*?(?=\n#\s|\n<|\n\[|$)/gi;
/** Kilo project memory - changes per workspace/session. */
const KILO_MEMORY_BLOCKS =
  /(?:^|\n)The following Kilo memory blocks[\s\S]*?(?=\nSkills provide|\n<available_skills>|\n#{1,3}\s|\n\[MANTHAN_|\Z)/gi;
/** Kilo/Cursor skills catalog - often identical but placed after memory. */
const SKILLS_SECTION =
  /(?:^|\n)Skills provide specialized instructions[\s\S]*$/gi;
const AVAILABLE_SKILLS_BLOCK =
  /(?:^|\n)<available_skills>[\s\S]*?<\/available_skills>/gi;

function normalizeSystemGaps(text: string): string {
  return text.replace(/\n{3,}/g, "\n\n").trim();
}

/**
 * Split system text into:
 * - stable: agent rules / Manthan reliability (warm + fingerprint)
 * - volatile: env, memory, skills, project dumps (per-turn only)
 */
export function partitionSystemForBasePrefix(content: string): {
  stable: string;
  volatile: string;
} {
  let rest = content || "";
  const volatileParts: string[] = [];

  const take = (re: RegExp) => {
    rest = rest.replace(re, (match) => {
      const trimmed = match.trim();
      if (trimmed) volatileParts.push(trimmed);
      return "\n";
    });
  };

  // Order: pull session/project chrome out; remainder is the stable core.
  // Banner tail first - covers env + memory + skills + digests in one cut.
  take(KILO_ENV_BANNER_TAIL);
  take(PROJECT_BLOCK);
  take(ENV_BLOCK);
  take(KILO_MEMORY_BLOCKS);
  take(AVAILABLE_SKILLS_BLOCK);
  take(SKILLS_SECTION);
  take(FILE_DUMP);
  take(OPEN_FILES);

  return {
    stable: normalizeSystemGaps(rest),
    volatile: normalizeSystemGaps(volatileParts.join("\n\n")),
  };
}

/** Strip project/workspace chrome from a system string - keep agent rules. */
export function stripProjectFromSystem(content: string): string {
  return partitionSystemForBasePrefix(content).stable;
}

function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeysDeep);
  if (value && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(obj).sort()) {
      out[k] = sortKeysDeep(obj[k]);
    }
    return out;
  }
  return value;
}

export function canonicalizeTools(tools: unknown): unknown {
  if (!Array.isArray(tools)) return tools;
  const sanitized = sanitizeToolsForLlama(tools) as unknown[];
  const sorted = [...sanitized].sort((a, b) => {
    const na =
      a && typeof a === "object"
        ? String(
            (a as { function?: { name?: string } }).function?.name || "",
          )
        : "";
    const nb =
      b && typeof b === "object"
        ? String(
            (b as { function?: { name?: string } }).function?.name || "",
          )
        : "";
    return na.localeCompare(nb);
  });
  return sortKeysDeep(sorted);
}

export function stableStringify(value: unknown): string {
  return JSON.stringify(sortKeysDeep(value));
}

function shortHash(text: string, n = 20): string {
  return createHash("sha256").update(text).digest("hex").slice(0, n);
}

export type BasePrefixSplit = {
  /** Messages to warm/restore (stable system only). */
  baseMessages: BasePrefixMessage[];
  /**
   * Full inference messages: stable system (+ re-attached volatile chrome),
   * then user/assistant/tool turns.
   */
  inferenceMessages: BasePrefixMessage[];
  /** Canonical tools for warm + real request. */
  tools: unknown;
  /** True when a non-empty stable base was extracted. */
  hasBase: boolean;
  /** Session chrome excluded from the base fingerprint (may be empty). */
  volatileSystem?: string;
};

/**
 * Split chat into shared base vs per-session conversation.
 * Base = stable rules only. Volatile system chrome is re-attached for inference
 * so LCP can reuse the warm/restore prefix while memory/skills still apply.
 */
export function splitBasePrefix(
  messages: BasePrefixMessage[],
  tools: unknown,
): BasePrefixSplit {
  const canonicalTools = canonicalizeTools(tools);
  const systems = messages.filter((m) => m.role === "system");
  const rest = messages.filter((m) => m.role !== "system");

  const parts = systems.map((s) =>
    partitionSystemForBasePrefix(s.content || ""),
  );
  const stable = normalizeSystemGaps(
    parts
      .map((p) => p.stable)
      .filter((c) => c.length > 0)
      .join("\n\n"),
  );
  const volatile = normalizeSystemGaps(
    parts
      .map((p) => p.volatile)
      .filter((c) => c.length > 0)
      .join("\n\n"),
  );

  const baseMessages: BasePrefixMessage[] = stable
    ? [{ role: "system", content: stable }]
    : [];

  // One system blob for inference: identical stable prefix bytes, then volatile.
  // cache_prompt LCP matches the warm KV through the stable rules (+ tools).
  const inferenceSystem = normalizeSystemGaps(
    [stable, volatile].filter((c) => c.length > 0).join("\n\n"),
  );

  const inferenceMessages: BasePrefixMessage[] = [
    ...(inferenceSystem
      ? [{ role: "system" as const, content: inferenceSystem }]
      : []),
    ...rest.map((m) => ({
      role: m.role,
      content: m.content ?? "",
      ...passThroughToolFields(m),
    })),
  ];

  if (!stable) {
    return {
      baseMessages: [],
      inferenceMessages: messages.map((m) => ({
        role: m.role,
        content: m.content ?? "",
        ...passThroughToolFields(m),
      })),
      tools: canonicalTools,
      hasBase: false,
      volatileSystem: volatile || undefined,
    };
  }

  return {
    baseMessages,
    inferenceMessages,
    tools: canonicalTools,
    hasBase: true,
    volatileSystem: volatile || undefined,
  };
}

export type BasePrefixFingerprintInput = {
  modelId: string;
  chatTemplate: string;
  clineVersion?: string;
  tools: unknown;
  baseMessages: BasePrefixMessage[];
  /** Ctx / KV type affect serialization - include for safety. */
  ctx?: string | number;
  cacheTypeK?: string;
  cacheTypeV?: string;
};

/** Invalidate when model, template, Cline version, tools, or stable base change. */
export function basePrefixFingerprint(input: BasePrefixFingerprintInput): string {
  const material = [
    `v${BASE_PREFIX_VERSION}`,
    input.modelId || "",
    input.chatTemplate || "",
    input.clineVersion || "",
    String(input.ctx ?? ""),
    input.cacheTypeK || "",
    input.cacheTypeV || "",
    stableStringify(canonicalizeTools(input.tools)),
    stableStringify(
      input.baseMessages.map((m) => ({ role: m.role, content: m.content })),
    ),
  ].join("\n");
  return shortHash(material, 24);
}

export function baseCacheFilename(fp: string): string {
  return `cline-base-${fp}.bin`;
}
