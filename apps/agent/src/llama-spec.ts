import { existsSync } from "fs";
import {
  llamaBinarySupportsArchitecture,
  readGgufArchitecture,
} from "../../../shared/llama-capabilities";

export type SpecEnv = Record<string, string | undefined>;

const OFF = /^(0|false|off|no|none)$/i;

function truthy(v: string | undefined): boolean {
  return /^(1|true|on|yes)$/i.test((v || "").trim());
}

/** True only when speculative decoding is explicitly on. Unset is off. */
export function speculativeDecodingEnabled(
  env: SpecEnv = process.env,
): boolean {
  const typeEnv = (env.LLAMA_SPEC_TYPE || "").trim();
  const master = (env.LLAMA_SPEC || "").trim();
  if (OFF.test(master) || OFF.test(typeEnv)) return false;
  return truthy(master) || (typeEnv.length > 0 && !OFF.test(typeEnv));
}

function numEnv(env: SpecEnv, keys: string[]): string | undefined {
  for (const k of keys) {
    const raw = (env[k] || "").trim();
    if (raw && Number.isFinite(Number(raw))) return raw;
  }
  return undefined;
}

/**
 * Build llama-server speculative-decoding flags (b10087+).
 *
 * Enable with:
 *   LLAMA_SPEC=1                    → --spec-type ngram-mod (no extra model)
 *   LLAMA_SPEC_TYPE=ngram-mod       → explicit type(s), comma-separated
 *   LLAMA_SPEC_DRAFT_MODEL=/path.gguf + draft-* in type → draft model
 *
 * Draft model is leader-local only; safe with RPC-sharded targets.
 * Off by default - ngram is lossless but can add overhead if accept rate is low.
 * Laguna: ngram-mod is refused (SPECIAL_12 loops); use draft-dflash on Poolside.
 */
export function llamaSpecExtraArgs(
  env: SpecEnv = process.env,
  opts?: { llamaBin?: string | null },
): string[] {
  if (!speculativeDecodingEnabled(env)) return [];

  const typeEnv = (env.LLAMA_SPEC_TYPE || "").trim();
  const master = (env.LLAMA_SPEC || "").trim();

  let specType = typeEnv;
  if (!specType || truthy(specType)) {
    specType = "ngram-mod";
  }

  const draftPath = (
    env.LLAMA_SPEC_DRAFT_MODEL ||
    env.LLAMA_DRAFT_MODEL ||
    ""
  ).trim();
  const draftHf = (env.LLAMA_SPEC_DRAFT_HF || env.LLAMA_DRAFT_HF || "").trim();

  let hasDraftFile = draftPath.length > 0 && existsSync(draftPath);
  if (draftPath && !hasDraftFile && !draftHf) {
    console.warn(
      `[spec] draft model missing (${draftPath}) - continuing without -md`,
    );
  }

  // Drop drafts the binary cannot load - llama-server exits on unknown arch.
  if (hasDraftFile) {
    const draftArch = readGgufArchitecture(draftPath);
    const llamaBin = (opts?.llamaBin || env.LLAMA_SERVER_BIN || "").trim();
    if (
      draftArch &&
      llamaBin &&
      existsSync(llamaBin) &&
      !llamaBinarySupportsArchitecture(llamaBin, draftArch)
    ) {
      console.warn(
        `[spec] draft architecture="${draftArch}" unsupported by llama-server - omitting -md`,
      );
      hasDraftFile = false;
    }
  }

  const wantsDraft =
    hasDraftFile ||
    !!draftHf ||
    /(^|,)draft-(simple|eagle3|mtp|dflash)(,|$)/i.test(specType);

  // If a draft GGUF/HF is configured but type is ngram-only, add draft-simple.
  if ((hasDraftFile || draftHf) && !/draft-/i.test(specType)) {
    specType = `${specType},draft-simple`;
  }

  if (wantsDraft && !hasDraftFile && !draftHf) {
    console.warn(
      `[spec] --spec-type includes draft-* but no usable LLAMA_SPEC_DRAFT_MODEL / HF - draft disabled`,
    );
    specType = specType
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s && !/^draft-/i.test(s))
      .join(",");
    if (!specType) specType = "ngram-mod";
  }

  // Laguna + ngram-mod → 〈|SPECIAL_12|〉 loops. Prefer draft-dflash on Poolside.
  // North (cohere2moe) + ngram over RPC → ASCII 0x1c collapse after a clean prefix.
  // IQuest uses draft-simple (7B) when configured; bare ngram is allowed as fallback.
  const model = (env.MODEL || "").trim().toLowerCase();
  if (model.includes("laguna")) {
    const types = specType
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const hasRealDraft =
      (hasDraftFile || !!draftHf) && types.some((t) => /^draft-/i.test(t));
    const hasNgram = types.some((t) => /ngram/i.test(t));
    if (hasNgram && !hasRealDraft) {
      console.warn(
        `[spec] Laguna: disabling ngram-mod (SPECIAL token decode loops; use draft-dflash / LLAMA_SPEC=0)`,
      );
      return [];
    }
    if (hasNgram && hasRealDraft) {
      specType = types.filter((t) => !/ngram/i.test(t)).join(",");
      console.warn(
        `[spec] Laguna: dropping ngram-mod from --spec-type (keeping ${specType})`,
      );
    }
  }
  if (/north-mini|north.?code|cohere2moe/.test(model)) {
    const types = specType
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const hasRealDraft =
      (hasDraftFile || !!draftHf) && types.some((t) => /^draft-/i.test(t));
    const hasNgram = types.some((t) => /ngram/i.test(t));
    if (hasNgram && !hasRealDraft) {
      console.warn(
        `[spec] North: disabling ngram-mod (0x1c decode loops on RPC; no draft GGUF)`,
      );
      return [];
    }
    if (hasNgram && hasRealDraft) {
      specType = types.filter((t) => !/ngram/i.test(t)).join(",");
      console.warn(
        `[spec] North: dropping ngram-mod from --spec-type (keeping ${specType})`,
      );
    }
  }

  const args: string[] = ["--spec-type", specType];

  if (hasDraftFile) {
    args.push("--spec-draft-model", draftPath);
  } else if (draftHf) {
    args.push("--spec-draft-hf", draftHf);
  }

  const draftNMax = numEnv(env, [
    "LLAMA_SPEC_DRAFT_N_MAX",
    "LLAMA_DRAFT_N_MAX",
  ]);
  if (draftNMax) args.push("--spec-draft-n-max", draftNMax);

  const draftNMin = numEnv(env, [
    "LLAMA_SPEC_DRAFT_N_MIN",
    "LLAMA_DRAFT_N_MIN",
  ]);
  if (draftNMin) args.push("--spec-draft-n-min", draftNMin);

  const draftNgl = numEnv(env, [
    "LLAMA_SPEC_DRAFT_NGL",
    "LLAMA_DRAFT_NGL",
  ]);
  if (draftNgl) args.push("--spec-draft-ngl", draftNgl);

  // ngram-mod knobs (ignored harmlessly if type doesn't include ngram-mod)
  const ngramMax = numEnv(env, [
    "LLAMA_SPEC_NGRAM_N_MAX",
    "LLAMA_SPEC_NGRAM_MOD_N_MAX",
  ]);
  if (ngramMax) args.push("--spec-ngram-mod-n-max", ngramMax);

  const ngramMin = numEnv(env, [
    "LLAMA_SPEC_NGRAM_N_MIN",
    "LLAMA_SPEC_NGRAM_MOD_N_MIN",
  ]);
  if (ngramMin) args.push("--spec-ngram-mod-n-min", ngramMin);

  const ngramMatch = numEnv(env, [
    "LLAMA_SPEC_NGRAM_N_MATCH",
    "LLAMA_SPEC_NGRAM_MOD_N_MATCH",
  ]);
  if (ngramMatch) args.push("--spec-ngram-mod-n-match", ngramMatch);

  // Sensible coding defaults when master switch is on and user didn't tune.
  if (truthy(master) && /ngram-mod/i.test(specType) && !ngramMax) {
    args.push("--spec-ngram-mod-n-max", "16");
  }
  if (
    (hasDraftFile || draftHf) &&
    /draft-/i.test(specType) &&
    !draftNMax
  ) {
    // MTP heads on MoE targets: high n-max hurts when acceptance dips -
    // upstream guidance is 2-3. Classic separate-model drafts keep 8.
    args.push(
      "--spec-draft-n-max",
      /draft-mtp/i.test(specType) ? "3" : "8",
    );
  }

  return args;
}

export function llamaSpecLabel(env: SpecEnv = process.env): string {
  const a = llamaSpecExtraArgs(env);
  if (a.length === 0) return "off";
  const type = a[a.indexOf("--spec-type") + 1] || "?";
  const hasMd = a.includes("--spec-draft-model") || a.includes("--spec-draft-hf");
  return hasMd ? `${type}+draft` : type;
}
