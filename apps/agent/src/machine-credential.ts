/**
 * The credential this agent presents to the API (hello, boot events, relay).
 *
 *   A provisioned instance gets its own token from its startup script (MACHINE_TOKEN).
 *   A Mac or other user-owned machine uses the account API key that `manthan configure`
 *   stores, which the CLI exports as MACHINE_TOKEN.
 *
 * There is no built-in default. With nothing configured, or with a well-known
 * placeholder, the agent says so and stops instead of sending a value the API
 * refuses. Works the same for every runtime (llama.cpp, MLX, vLLM, SGLang).
 */
import { createHash } from "node:crypto";
import { productText } from "../../../shared/product-text";
import { CREDENTIAL_FROM_ENV, readStoredApiKey } from "../../../shared/stored-credential";

const PLACEHOLDERS = new Set(["machine-token", "changeme", "change-me", "placeholder"]);
/**
 * SHA-256 (hex) of further placeholders, lower-cased. One historical development default is
 * refused by digest so that this file does not spell it out.
 */
const PLACEHOLDER_SHA256 = new Set(["10d6206582d5327ab983778c97666706a3544afc6ef9c7d48929221222febda0"]);

function isPlaceholder(token: string): boolean {
  const v = token.toLowerCase();
  return PLACEHOLDERS.has(v) || PLACEHOLDER_SHA256.has(createHash("sha256").update(v).digest("hex"));
}

export type MachineCredential = { ok: true; token: string } | { ok: false; reason: "missing" | "placeholder"; message: string };

/**
 * The credential, without it ever passing through the environment on a Mac: provisioned machines
 * still get MACHINE_TOKEN from their startup script (unchanged); a connected Mac's CLI sets
 * MANTHAN_CREDENTIAL_FROM=config and the key is read from the Keychain or the 0600 settings file.
 */
function credentialFrom(env: Record<string, string | undefined>): string {
  const direct = (env.MACHINE_TOKEN || "").trim();
  if (direct) return direct;
  if ((env[CREDENTIAL_FROM_ENV] || "").trim() === "config" && (env.MANTHAN_CONFIG || "").trim()) {
    return readStoredApiKey(env.MANTHAN_CONFIG!.trim(), env);
  }
  return "";
}

export function resolveMachineCredential(env: Record<string, string | undefined> = process.env): MachineCredential {
  const token = credentialFrom(env);
  if (!token) {
    return {
      ok: false,
      reason: "missing",
      message: productText().machineCredential.missing,
    };
  }
  if (isPlaceholder(token)) {
    return {
      ok: false,
      reason: "placeholder",
      message: productText().machineCredential.placeholder,
    };
  }
  return { ok: true, token };
}

/** The token, or "" when there is none. Callers that only make a best-effort call use this and skip the call. */
export function machineTokenOrEmpty(env: Record<string, string | undefined> = process.env): string {
  const c = resolveMachineCredential(env);
  return c.ok ? c.token : "";
}

/**
 * The key for authenticated API calls (downloads, relay): MANTHAN_API_KEY when a provisioned
 * environment sets it, otherwise the machine credential above.
 */
export function apiCredential(env: Record<string, string | undefined> = process.env): string {
  return (env.MANTHAN_API_KEY || "").trim() || machineTokenOrEmpty(env);
}
