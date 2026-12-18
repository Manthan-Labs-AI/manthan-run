/**
 * Manthan Run version in the agent hello (v0.1.10).
 *
 * A released binary carries its version (MANTHAN_VERSION, compiled in by the build). The hello
 * reports it so the console can show which connected machines still need `manthan update`. A
 * source checkout has no compiled version and sends nothing; an older server ignores the field.
 * Connection metadata only: it never reaches a model-facing message or prompt.
 */
import { DEFINED_VERSION } from "../../../shared/release-channels";

/** Hello fields for this build's version: `{ agentVersion }` for a released binary, else `{}`. */
export function agentVersionHelloFields(defined: string | null = DEFINED_VERSION): { agentVersion?: string } {
  const v = typeof defined === "string" ? defined.trim() : "";
  return v ? { agentVersion: v } : {};
}
