/**
 * Installation identity of a customer-owned machine (design of 2026-11-28).
 *
 * Once per installation the agent writes a random secret to
 * ~/.infer-pool/install-id.json (0600). Every hello carries the non-secret install id
 * and the secret, over the same TLS socket that already carries the member API key.
 * The API stores only a hash, bound to the Mac's fleet row on first use. After that
 * the row moves to another org only for a hello from this installation, so knowing
 * the Mac's hostname is no longer enough.
 *
 * Runtime neutral (llama.cpp, MLX, vLLM). Not sent with a per-instance token (`mia_`):
 * a provisioned machine is identified by its token. Any failure here leaves the
 * fields out, which the API treats like an older agent.
 */
import { randomBytes, randomUUID } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { manthanStateDir } from "../../../shared/state-dir";

export const INSTALL_IDENTITY_FILE = "install-id.json";

export interface InstallIdentity {
  installId: string;
  secret: string;
}

const ID_RE = /^[A-Za-z0-9_-]{8,80}$/;
const SECRET_RE = /^[A-Za-z0-9_-]{32,128}$/;

export function installIdentityStateDir(env: Record<string, string | undefined> = process.env): string {
  return env.MANTHAN_STATE_DIR?.trim() || manthanStateDir(env);
}

function parse(text: string): InstallIdentity | null {
  try {
    const j = JSON.parse(text) as { installId?: unknown; secret?: unknown };
    const installId = typeof j.installId === "string" ? j.installId : "";
    const secret = typeof j.secret === "string" ? j.secret : "";
    return ID_RE.test(installId) && SECRET_RE.test(secret) ? { installId, secret } : null;
  } catch {
    return null;
  }
}

function readExisting(path: string): InstallIdentity | null {
  if (!existsSync(path)) return null;
  const id = parse(readFileSync(path, "utf8"));
  if (id) {
    // Tighten a file that was copied or created with looser permissions.
    try {
      if ((statSync(path).mode & 0o077) !== 0) chmodSync(path, 0o600);
    } catch {
      /* best effort */
    }
  }
  return id;
}

/**
 * The installation identity, created on first call. Two agents starting at once
 * agree on one file: creation is exclusive (`wx`), and the loser reads the winner's.
 * A corrupt file is replaced (the old binding then no longer matches, which only
 * blocks a cross-org move of an already bound row, never a same-org reconnect).
 */
export function loadOrCreateInstallIdentity(dir: string = installIdentityStateDir()): InstallIdentity {
  const path = join(dir, INSTALL_IDENTITY_FILE);
  const existing = readExisting(path);
  if (existing) return existing;
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const fresh: InstallIdentity = {
    installId: `inst_${randomUUID().replace(/-/g, "")}`,
    secret: randomBytes(32).toString("base64url"),
  };
  const body = `${JSON.stringify({ ...fresh, createdAt: new Date().toISOString() })}\n`;
  if (existsSync(path)) {
    // Present but unreadable as an identity: replace it atomically.
    const tmp = `${path}.${process.pid}.tmp`;
    writeFileSync(tmp, body, { mode: 0o600, flag: "w" });
    chmodSync(tmp, 0o600);
    renameSync(tmp, path);
    return fresh;
  }
  try {
    writeFileSync(path, body, { mode: 0o600, flag: "wx" });
    chmodSync(path, 0o600);
    return fresh;
  } catch (err) {
    const raced = (err as NodeJS.ErrnoException)?.code === "EEXIST" ? readExisting(path) : null;
    if (raced) return raced;
    throw err;
  }
}

let cached: InstallIdentity | null | undefined;

/** Hello fields for this installation, or {} (instance token, or the file could not be used). */
export function installIdentityHelloFields(
  token: string,
  load: () => InstallIdentity = loadOrCreateInstallIdentity,
): { installId?: string; installSecret?: string } {
  if ((token || "").trim().startsWith("mia_")) return {};
  if (cached === undefined) {
    try {
      cached = load();
    } catch {
      cached = null;
    }
  }
  return cached ? { installId: cached.installId, installSecret: cached.secret } : {};
}

export function resetInstallIdentityCacheForTests(): void {
  cached = undefined;
}
