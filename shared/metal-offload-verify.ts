/**
 * Parse llama.cpp (b11146 / 7fe450e) load logs for Metal offload vs the plan.
 *
 * b11146 emits (from src/llama-model.cpp):
 *   load_tensors: offloading N repeating layers to GPU
 *   load_tensors: offloaded A/B layers to GPU
 *   load_tensors:       Metal model buffer size = 12345.67 MiB
 *   load_tensors:         CPU model buffer size =   123.45 MiB
 */

export type LlamaModelBuffer = {
  name: string;
  mib: number;
  line: string;
};

export type LlamaOffloadReport = {
  /** Layers reported offloaded to GPU, or null if the line was missing. */
  offloaded: number | null;
  total: number | null;
  /** true when offloaded === total and total > 0. */
  full: boolean | null;
  /** All "… model buffer size = … MiB" lines. */
  modelBuffers: LlamaModelBuffer[];
  /** Non-trivial CPU/host model buffers. */
  cpuModelBufferLines: string[];
  /** Metal (or other GPU) model buffer lines. */
  metalModelBufferLines: string[];
};

/** b11146: `load_tensors: offloaded 48/49 layers to GPU` */
const OFFLOAD_RE =
  /offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers\s+to\s+GPU/i;

/** b11146: `load_tensors:       Metal model buffer size = 12345.67 MiB` */
const MODEL_BUF_RE =
  /^\s*(?:\S+:\s+)?\s*(\S+)\s+model buffer size\s*=\s*([\d.]+)\s*MiB\s*$/i;

function isCpuishBufferName(name: string): boolean {
  return /^(CPU|Host|CPU_Mapped|BLAS|ACCEL)/i.test(name);
}

function isMetalishBufferName(name: string): boolean {
  return /Metal|GPU|CUDA|Vulkan|SYCL|HIP/i.test(name);
}

export function parseLlamaOffloadLog(text: string): LlamaOffloadReport {
  const m = text.match(OFFLOAD_RE);
  let offloaded: number | null = null;
  let total: number | null = null;
  let full: boolean | null = null;
  if (m) {
    offloaded = Number(m[1]);
    total = Number(m[2]);
    if (Number.isFinite(offloaded) && Number.isFinite(total) && total > 0) {
      full = offloaded === total;
    }
  }

  const modelBuffers: LlamaModelBuffer[] = [];
  const cpuModelBufferLines: string[] = [];
  const metalModelBufferLines: string[] = [];

  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const bm = line.match(MODEL_BUF_RE);
    if (bm) {
      const name = bm[1]!;
      const mib = Number(bm[2]);
      const entry = { name, mib: Number.isFinite(mib) ? mib : 0, line: line.slice(0, 240) };
      modelBuffers.push(entry);
      if (isCpuishBufferName(name) && entry.mib >= 1) {
        cpuModelBufferLines.push(entry.line);
      }
      if (isMetalishBufferName(name) && entry.mib >= 1) {
        metalModelBufferLines.push(entry.line);
      }
      continue;
    }
    // Fallback loose match for renamed buffer logs.
    if (
      /model buffer/i.test(line) &&
      /(?:CPU|Host|CPU_Mapped)/i.test(line) &&
      !/\b0(?:\.0+)?\s*MiB\b/i.test(line)
    ) {
      cpuModelBufferLines.push(line.slice(0, 240));
    }
  }

  // Secondary signal: large Metal buffer + tiny/absent CPU model buffer.
  if (full == null && metalModelBufferLines.length > 0) {
    const metalMib = modelBuffers
      .filter((b) => isMetalishBufferName(b.name))
      .reduce((s, b) => s + b.mib, 0);
    const cpuMib = modelBuffers
      .filter((b) => isCpuishBufferName(b.name))
      .reduce((s, b) => s + b.mib, 0);
    if (metalMib >= 1024 && cpuMib < 64) {
      // Strong evidence of full weight residency; leave full=null unless N/N exists.
      // Callers treat metal buffers as supporting evidence in verify lines.
    }
  }

  return {
    offloaded,
    total,
    full,
    modelBuffers,
    cpuModelBufferLines,
    metalModelBufferLines,
  };
}

/**
 * Compare planner expectation to llama's reported offload.
 * Returns log lines to print (empty when nothing to say).
 */
export function metalOffloadVerifyLines(opts: {
  expectedFull: boolean;
  report: LlamaOffloadReport;
}): string[] {
  const lines: string[] = [];
  const { report } = opts;

  if (report.offloaded != null && report.total != null) {
    lines.push(
      `[metal] llama reported offloaded ${report.offloaded}/${report.total} layers to GPU`,
    );
  }

  for (const buf of report.metalModelBufferLines.slice(0, 4)) {
    lines.push(`[metal] ${buf}`);
  }
  for (const buf of report.cpuModelBufferLines.slice(0, 4)) {
    lines.push(`[metal] host/CPU model buffer: ${buf}`);
  }

  if (
    opts.expectedFull &&
    report.full === false &&
    report.offloaded != null &&
    report.total != null
  ) {
    lines.push(
      `[metal] WARNING planner expected full Metal, llama reported ${report.offloaded}/${report.total} layers offloaded`,
    );
  }

  if (opts.expectedFull && report.full == null) {
    const metalMib = report.modelBuffers
      .filter((b) => isMetalishBufferName(b.name))
      .reduce((s, b) => s + b.mib, 0);
    const cpuMib = report.modelBuffers
      .filter((b) => isCpuishBufferName(b.name))
      .reduce((s, b) => s + b.mib, 0);
    if (metalMib >= 1024 && cpuMib < 64) {
      lines.push(
        `[metal] no N/N offload line yet; Metal model buffer ${metalMib.toFixed(0)} MiB` +
          ` and CPU model buffer ${cpuMib.toFixed(1)} MiB suggest full weight residency`,
      );
    } else if (report.metalModelBufferLines.length === 0 && report.offloaded == null) {
      lines.push(
        `[metal] WARNING could not find b11146 offload evidence` +
          ` ("offloaded N/N layers to GPU" or "Metal model buffer size") in captured startup log`,
      );
    } else if (cpuMib >= 64) {
      lines.push(
        `[metal] WARNING planner expected full Metal; CPU/host model buffer ≈ ${cpuMib.toFixed(0)} MiB`,
      );
    }
  }

  return lines;
}

export function createLlamaOffloadLogScanner(): {
  push: (chunk: string) => void;
  report: () => LlamaOffloadReport;
  text: () => string;
  /** Resolve once N/N or a model-buffer line appears, or after timeout. */
  waitForEvidence: (timeoutMs: number) => Promise<LlamaOffloadReport>;
} {
  let buf = "";
  let wake: (() => void) | null = null;
  const waiters: Array<() => void> = [];

  const maybeWake = () => {
    if (OFFLOAD_RE.test(buf) || MODEL_BUF_RE.test(buf) || /model buffer size/i.test(buf)) {
      const pending = waiters.splice(0, waiters.length);
      for (const w of pending) w();
      wake?.();
      wake = null;
    }
  };

  return {
    push(chunk: string) {
      buf += chunk;
      if (buf.length > 512_000) buf = buf.slice(-256_000);
      maybeWake();
    },
    report: () => parseLlamaOffloadLog(buf),
    text: () => buf,
    waitForEvidence(timeoutMs: number) {
      const now = parseLlamaOffloadLog(buf);
      if (now.offloaded != null || now.modelBuffers.length > 0) {
        return Promise.resolve(now);
      }
      return new Promise((resolve) => {
        const timer = setTimeout(() => {
          const i = waiters.indexOf(onWake);
          if (i >= 0) waiters.splice(i, 1);
          resolve(parseLlamaOffloadLog(buf));
        }, Math.max(0, timeoutMs));
        const onWake = () => {
          clearTimeout(timer);
          resolve(parseLlamaOffloadLog(buf));
        };
        waiters.push(onWake);
      });
    },
  };
}

function argvFlag(argv: string[], flag: string): string | null {
  const i = argv.indexOf(flag);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1]! : null;
}

/** Compact argv dump for Metal-first launches (debug / startup summary). */
export function summarizeLlamaSpawnArgv(argv: string[]): string {
  const get = (flag: string) => argvFlag(argv, flag);
  const has = (flag: string) => argv.includes(flag);
  const parts = [
    `-c ${get("-c") ?? "?"}`,
    has("-ngl") ? `-ngl ${get("-ngl")}` : "-ngl (unset)",
    has("--fit") ? `--fit ${get("--fit")}` : "--fit (default)",
    `--flash-attn ${get("--flash-attn") ?? "?"}`,
    `--cache-type-k ${get("--cache-type-k") ?? "?"}`,
    `--cache-type-v ${get("--cache-type-v") ?? "?"}`,
    `--parallel ${get("--parallel") ?? "?"}`,
  ];
  return parts.join(" ");
}

/** `perf:` line derived from the same argv passed to spawn (never env defaults). */
export function llamaPerfLabelFromArgv(argv: string[]): string {
  const get = (flag: string) => argvFlag(argv, flag);
  return (
    `fa=${get("--flash-attn") ?? "?"}` +
    ` kv=${get("--cache-type-k") ?? "default"}/${get("--cache-type-v") ?? "default"}` +
    ` b=${get("--batch-size") ?? "2048"}` +
    ` ub=${get("--ubatch-size") ?? "512"}`
  );
}
