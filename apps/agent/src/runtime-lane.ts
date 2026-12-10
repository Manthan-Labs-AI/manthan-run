/**
 * macOS runtime lane resolver for the Manthan Mac CLI.
 * User-facing copy never names engines; verbose/doctor may include paths.
 */
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  chmodSync,
  unlinkSync,
} from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { machoMinos } from "./macho-minos";
import { isLocalMode } from "./run-mode";
import {
  ManthanUserError,
  manthanError,
} from "../../../shared/manthan-cli-errors";
import { manthanStateDir } from "../../../shared/state-dir";

export type RuntimeLaneId =
  | "manthan-macos15-arm64"
  | "manthan-macos15-x64"
  | "manthan-macos26-arm64"
  | "manthan-macos26-x64"
  | "system";

export type RuntimeState = {
  lane: RuntimeLaneId;
  /** Directory containing llama-server (+ dylibs). */
  runtimePath: string;
  llamaServer: string;
  rpcServer: string;
  hostVersion: string;
  arch: string;
  probedAt: string;
};

const STATE_PATH =
  process.env.MANTHAN_RUNTIME_STATE?.trim() ||
  join(manthanStateDir(), "runtime.json");

export function runtimeStatePath(): string {
  return STATE_PATH;
}

export function darwinProductVersion(): string | null {
  if (process.platform !== "darwin") return null;
  try {
    const r = spawnSync("sw_vers", ["-productVersion"], {
      encoding: "utf8",
      timeout: 5000,
    });
    const v = (r.stdout || "").trim();
    return /^\d+\.\d+/.test(v) ? v : null;
  } catch {
    return null;
  }
}

function parseMajor(v: string): number {
  return Number(v.split(".")[0] || "0") || 0;
}

export function pickRuntimeLaneId(
  hostVersion: string,
  arch: string = process.arch,
): Exclude<RuntimeLaneId, "system"> {
  const major = parseMajor(hostVersion);
  const a = arch === "x64" || arch === "x86_64" ? "x64" : "arm64";
  if (major >= 26) {
    return a === "x64" ? "manthan-macos26-x64" : "manthan-macos26-arm64";
  }
  return a === "x64" ? "manthan-macos15-x64" : "manthan-macos15-arm64";
}

export function userFacingRuntimeLabel(state: {
  hostVersion: string;
  arch: string;
  ramTotalGb?: number;
}): string {
  const major = parseMajor(state.hostVersion) || "?";
  const chip =
    state.arch === "arm64" || state.arch === "aarch64"
      ? "Apple Silicon"
      : "Intel";
  const ram =
    state.ramTotalGb != null && state.ramTotalGb > 0
      ? ` · ${Math.round(state.ramTotalGb)}GB`
      : "";
  return `Runtime: optimized for macOS ${major} · ${chip}${ram}`;
}

function parseMinos(binPath: string): string | null {
  const impl = join(dirname(binPath), "libllama-server-impl.dylib");
  const probePath = existsSync(impl) ? impl : binPath;
  // In-process: /usr/bin/otool is a Command Line Tools stub on a fresh Mac.
  return machoMinos(probePath);
}

/**
 * Interpret `--version` probe. Exit 0 only; never treat path mentions of the
 * binary name (e.g. dyld errors containing "llama-server") as success.
 */
export function versionProbeIndicatesLoadable(
  status: number | null,
  combinedOutput: string,
): boolean {
  if (
    /built for macOS .* newer than running OS|posix_spawn_file_actions_addchdir|dyld\[|Library not loaded|Symbol not found/i.test(
      combinedOutput,
    )
  ) {
    return false;
  }
  return status === 0;
}

/** True when binary loads on this Mac. */
export function runtimeBinaryLoadable(binPath: string): boolean {
  if (!binPath || !existsSync(binPath)) return false;
  if (process.platform !== "darwin") return true;
  const hostVer = darwinProductVersion();
  if (!hostVer) return true;
  const minos = parseMinos(binPath);
  if (minos) {
    const hostMajor = parseMajor(hostVer);
    const minMajor = parseMajor(minos);
    if (hostMajor < minMajor) return false;
  }
  const libDir = dirname(binPath);
  const probe = spawnSync(binPath, ["--version"], {
    encoding: "utf8",
    timeout: 15_000,
    cwd: libDir,
    env: {
      ...process.env,
      DYLD_LIBRARY_PATH: [libDir, process.env.DYLD_LIBRARY_PATH || ""]
        .filter(Boolean)
        .join(":"),
    },
  });
  const errText = `${probe.stderr || ""}${probe.stdout || ""}`;
  return versionProbeIndicatesLoadable(probe.status, errText);
}

export function loadRuntimeState(): RuntimeState | null {
  try {
    if (!existsSync(STATE_PATH)) return null;
    const raw = JSON.parse(readFileSync(STATE_PATH, "utf8")) as RuntimeState;
    if (!raw?.llamaServer || !raw?.lane) return null;
    return raw;
  } catch {
    return null;
  }
}

export function saveRuntimeState(state: RuntimeState): void {
  mkdirSync(dirname(STATE_PATH), { recursive: true });
  writeFileSync(STATE_PATH, JSON.stringify(state, null, 2) + "\n", "utf8");
}

function brewPrefixLlamaCpp(): string | null {
  const brew = Bun.which("brew");
  if (!brew) return null;
  const r = spawnSync(brew, ["--prefix", "llama.cpp"], {
    encoding: "utf8",
    timeout: 30_000,
  });
  if (r.status !== 0) return null;
  const p = (r.stdout || "").trim();
  return p && existsSync(p) ? p : null;
}

function locateSystemRuntimeBins(): {
  llamaServer: string;
  rpcServer: string;
} | null {
  const prefix = brewPrefixLlamaCpp();
  if (!prefix) return null;
  const binDir = join(prefix, "bin");
  const llamaServer = join(binDir, "llama-server");
  if (!existsSync(llamaServer) || !runtimeBinaryLoadable(llamaServer)) {
    return null;
  }
  let rpcServer = llamaServer;
  for (const name of ["rpc-server", "ggml-rpc-server"]) {
    const p = join(binDir, name);
    if (existsSync(p)) {
      rpcServer = p;
      break;
    }
  }
  return { llamaServer, rpcServer };
}

function autoSystemRuntimeAllowed(): boolean {
  // Local mode installs nothing from the network.
  if (isLocalMode()) return false;
  if (/^(0|false|no|off)$/i.test(process.env.MANTHAN_AUTO_BREW_LLAMA || "")) {
    return false;
  }
  if (/^(1|true|yes|on)$/i.test(process.env.MANTHAN_AUTO_BREW_LLAMA || "")) {
    return true;
  }
  return (
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_STANDALONE || "") ||
    /^(1|true|yes|on)$/i.test(process.env.MANTHAN_QUIET || "")
  );
}

async function ensureSystemRuntimeBins(): Promise<{
  llamaServer: string;
  rpcServer: string;
} | null> {
  const existing = locateSystemRuntimeBins();
  if (existing) return existing;
  const brew = Bun.which("brew");
  if (!brew || !autoSystemRuntimeAllowed()) return null;
  console.log("[manthan] Preparing Manthan runtime for this Mac…");
  const quiet = /^(1|true|yes|on)$/i.test(
    (process.env.MANTHAN_QUIET || "").trim(),
  );
  const install = spawnSync(brew, ["install", "llama.cpp"], {
    timeout: 30 * 60_000,
    // Quiet: hide package-manager branding / noise from the terminal.
    stdio: quiet ? "ignore" : "inherit",
  });
  if (install.status !== 0) return null;
  return locateSystemRuntimeBins();
}

function hostedRuntimeDir(lane: RuntimeLaneId): string {
  return join(manthanStateDir(), "runtime", lane);
}

export function sha256OfFile(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

export function checksumMatches(actual: string, expected: string): boolean {
  return (
    !!actual &&
    !!expected &&
    actual.toLowerCase() === expected.toLowerCase()
  );
}

/** Look up published sha256 for a runtime lane (fail closed if missing). */
export async function fetchHostedRuntimeExpectedSha(opts: {
  lane: Exclude<RuntimeLaneId, "system">;
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
}): Promise<string | null> {
  // Local mode never asks the API.
  if (isLocalMode()) return null;
  const base = opts.apiHost
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0]!;
  const url = `https://${base}/v1/enterprise/manthan-runtime/releases`;
  try {
    const res = await fetch(url, {
      headers: {
        Authorization: `Bearer ${opts.apiKey}`,
        "X-Enterprise-Id": opts.enterpriseId,
      },
    });
    if (!res.ok) return null;
    const body = (await res.json()) as {
      artifacts?: Array<{ id: string; sha256?: string }>;
    };
    const art = (body.artifacts || []).find((a) => a.id === opts.lane);
    const sha = art?.sha256?.trim();
    return sha && /^[a-f0-9]{64}$/i.test(sha) ? sha : null;
  } catch {
    return null;
  }
}

function unlinkQuiet(path: string): void {
  try {
    if (existsSync(path)) unlinkSync(path);
  } catch {
    // ignore
  }
}

/**
 * Download the account-served runtime for a lane (connected mode only).
 * Auth: member API key + organisation id (same as the Mac binary download).
 * Verifies sha256 from the releases manifest before extract.
 */
export async function downloadHostedRuntime(opts: {
  lane: Exclude<RuntimeLaneId, "system">;
  apiHost: string;
  apiKey: string;
  enterpriseId: string;
}): Promise<{ llamaServer: string; rpcServer: string } | null> {
  if (isLocalMode()) return null;
  const base = opts.apiHost
    .replace(/^https?:\/\//, "")
    .replace(/\/$/, "")
    .split("/")[0]!;
  const expectedSha = await fetchHostedRuntimeExpectedSha(opts);
  if (!expectedSha) {
    // No published checksum → do not install an unverified tarball.
    return null;
  }

  const url = `https://${base}/v1/enterprise/manthan-runtime/download/${encodeURIComponent(opts.lane)}.tar.gz`;
  const destDir = hostedRuntimeDir(opts.lane);
  mkdirSync(destDir, { recursive: true });
  const tarPath = join(destDir, `${opts.lane}.tar.gz`);
  const hdrPath = join(destDir, `${opts.lane}.headers`);

  console.log("[manthan] Downloading Manthan runtime for this Mac…");
  const curl = Bun.which("curl");
  if (!curl) return null;
  const dl = spawnSync(
    curl,
    [
      "-fL",
      "--retry",
      "3",
      "-H",
      `Authorization: Bearer ${opts.apiKey}`,
      "-H",
      `X-Enterprise-Id: ${opts.enterpriseId}`,
      "-D",
      hdrPath,
      "-o",
      tarPath,
      url,
    ],
    { encoding: "utf8", timeout: 30 * 60_000 },
  );
  if (dl.status !== 0) {
    unlinkQuiet(tarPath);
    unlinkQuiet(hdrPath);
    return null;
  }

  const got = sha256OfFile(tarPath);
  let headerSha = "";
  try {
    if (existsSync(hdrPath)) {
      const hdr = readFileSync(hdrPath, "utf8");
      const m = hdr.match(/^x-content-sha256:\s*([a-f0-9]{64})\s*$/im);
      if (m?.[1]) headerSha = m[1];
    }
  } catch {
    // ignore
  }
  unlinkQuiet(hdrPath);

  if (!checksumMatches(got, expectedSha)) {
    unlinkQuiet(tarPath);
    return null;
  }
  // Header is advisory; if present it must agree with the manifest.
  if (headerSha && !checksumMatches(headerSha, expectedSha)) {
    unlinkQuiet(tarPath);
    return null;
  }

  const extract = spawnSync("tar", ["-xzf", tarPath, "-C", destDir], {
    encoding: "utf8",
    timeout: 120_000,
  });
  if (extract.status !== 0) {
    unlinkQuiet(tarPath);
    return null;
  }
  unlinkQuiet(tarPath);

  const candidates = [
    join(destDir, "llama-server"),
    join(destDir, "bin", "llama-server"),
  ];
  let llamaServer = "";
  for (const p of candidates) {
    if (existsSync(p)) {
      llamaServer = p;
      break;
    }
  }
  if (!llamaServer) {
    // Nested extract folder
    try {
      const { readdirSync } = await import("node:fs");
      for (const name of readdirSync(destDir)) {
        const p = join(destDir, name, "llama-server");
        if (existsSync(p)) {
          llamaServer = p;
          break;
        }
      }
    } catch {
      // ignore
    }
  }
  if (!llamaServer || !runtimeBinaryLoadable(llamaServer)) return null;
  try {
    chmodSync(llamaServer, 0o755);
  } catch {
    // ignore
  }
  const dir = dirname(llamaServer);
  let rpcServer = llamaServer;
  for (const name of ["ggml-rpc-server", "rpc-server"]) {
    const p = join(dir, name);
    if (existsSync(p)) {
      rpcServer = p;
      try {
        chmodSync(p, 0o755);
      } catch {
        // ignore
      }
      break;
    }
  }
  return { llamaServer, rpcServer };
}

export type ResolveRuntimeInput = {
  apiHost?: string;
  apiKey?: string;
  enterpriseId?: string;
  /** Existing GitHub / env pin paths to try before hosted/system. */
  candidateBins?: { llamaServer: string; rpcServer: string } | null;
  ramTotalGb?: number;
};

/**
 * Pick a loadable runtime for this Mac; persist state.
 */
export async function resolveInferenceRuntime(
  input: ResolveRuntimeInput = {},
): Promise<RuntimeState> {
  if (process.platform !== "darwin") {
    throw new ManthanUserError(
      manthanError("RUNTIME_INSTALL_FAILED", {
        title: "Manthan Mac runtime is only supported on macOS.",
      }),
    );
  }
  const hostVersion = darwinProductVersion() || "0.0";
  const arch = process.arch === "x64" ? "x64" : "arm64";
  const lane = pickRuntimeLaneId(hostVersion, arch);

  const cached = loadRuntimeState();
  if (
    cached &&
    cached.hostVersion === hostVersion &&
    cached.arch === arch &&
    existsSync(cached.llamaServer) &&
    runtimeBinaryLoadable(cached.llamaServer)
  ) {
    process.env.LLAMA_SERVER_BIN = cached.llamaServer;
    process.env.RPC_SERVER_BIN = cached.rpcServer;
    return cached;
  }

  // Prefer an already-loadable candidate (e.g. working GitHub pin on macOS 26).
  if (
    input.candidateBins?.llamaServer &&
    runtimeBinaryLoadable(input.candidateBins.llamaServer)
  ) {
    const state: RuntimeState = {
      lane: parseMajor(hostVersion) >= 26
        ? arch === "x64"
          ? "manthan-macos26-x64"
          : "manthan-macos26-arm64"
        : lane,
      runtimePath: dirname(input.candidateBins.llamaServer),
      llamaServer: input.candidateBins.llamaServer,
      rpcServer:
        input.candidateBins.rpcServer || input.candidateBins.llamaServer,
      hostVersion,
      arch,
      probedAt: new Date().toISOString(),
    };
    saveRuntimeState(state);
    process.env.LLAMA_SERVER_BIN = state.llamaServer;
    process.env.RPC_SERVER_BIN = state.rpcServer;
    return state;
  }

  if (input.apiHost && input.apiKey && input.enterpriseId) {
    const hosted = await downloadHostedRuntime({
      lane,
      apiHost: input.apiHost,
      apiKey: input.apiKey,
      enterpriseId: input.enterpriseId,
    });
    if (hosted) {
      const state: RuntimeState = {
        lane,
        runtimePath: dirname(hosted.llamaServer),
        llamaServer: hosted.llamaServer,
        rpcServer: hosted.rpcServer,
        hostVersion,
        arch,
        probedAt: new Date().toISOString(),
      };
      saveRuntimeState(state);
      process.env.LLAMA_SERVER_BIN = state.llamaServer;
      process.env.RPC_SERVER_BIN = state.rpcServer;
      return state;
    }
  }

  const system = await ensureSystemRuntimeBins();
  if (system) {
    const state: RuntimeState = {
      lane: "system",
      runtimePath: dirname(system.llamaServer),
      llamaServer: system.llamaServer,
      rpcServer: system.rpcServer,
      hostVersion,
      arch,
      probedAt: new Date().toISOString(),
    };
    saveRuntimeState(state);
    process.env.LLAMA_SERVER_BIN = state.llamaServer;
    process.env.RPC_SERVER_BIN = state.rpcServer;
    return state;
  }

  throw new ManthanUserError(
    manthanError(
      parseMajor(hostVersion) < 26
        ? "RUNTIME_OS_MISMATCH"
        : "RUNTIME_INSTALL_FAILED",
      {
        detail: `host=${hostVersion} lane=${lane}`,
      },
    ),
  );
}

export function buildDoctorReport(extra?: Record<string, unknown>): Record<
  string,
  unknown
> {
  const hostVersion = darwinProductVersion();
  const state = loadRuntimeState();
  return {
    product: "manthan",
    host: {
      platform: process.platform,
      arch: process.arch,
      macOS: hostVersion,
    },
    runtime: state
      ? {
          lane: state.lane,
          path: state.runtimePath,
          llamaServer: state.llamaServer,
          loadable: runtimeBinaryLoadable(state.llamaServer),
          probedAt: state.probedAt,
        }
      : null,
    label: hostVersion
      ? userFacingRuntimeLabel({
          hostVersion,
          arch: process.arch,
        })
      : null,
    ...extra,
  };
}
