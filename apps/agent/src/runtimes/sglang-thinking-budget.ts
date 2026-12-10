/**
 * SGLang thinking budget for Qwen3.5 (custom_logit_processor + custom_params).
 *
 * SGLang 0.5.18 ships Qwen3ThinkingBudgetLogitProcessor (151667/151668); Qwen3.5
 * uses 248068/248069 - wrong IDs silently skip enforcement.
 *
 * Dill is Python-minor specific. Never send a Mac-built / committed hex to G4.
 * Always generate at agent boot with the same venv-sglang Python that serves
 * SGLang, then smoke-test dill.loads + __call__ (module-level helpers in
 * __call__ → NameError → SIGQUIT in the SGLang worker).
 *
 * One push/pull: fixed processor script in the agent bundle → local dill on
 * boot → thinking budget works. No SKIP dance.
 *
 * Emergency off: SGLANG_SKIP_THINKING_BUDGET=1
 * Override hex (must already be G4-valid): SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR
 */
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import { isQwen35_122bA10bModel } from "../capabilities";

type LocalProcState =
  | { status: "unset" }
  | { status: "ok"; json: string; python: string }
  | { status: "fail"; reason: string };

let localProc: LocalProcState = { status: "unset" };

export function resetLocalQwen35ThinkingBudgetCacheForTests(): void {
  localProc = { status: "unset" };
}

export function qwen35ThinkingBudgetProcessorScriptPath(): string {
  return join(
    import.meta.dir,
    "../../../../scripts/sglang/qwen35_thinking_budget_processor.py",
  );
}

function sglangVenvPythons(env: NodeJS.ProcessEnv): string[] {
  const home =
    env.INFER_POOL_SGLANG_VENV?.trim() ||
    join(homedir(), ".infer-pool", "venv-sglang");
  const rootCandidates = [
    home,
    "/root/.infer-pool/venv-sglang",
    join(homedir(), ".infer-pool", "venv-sglang"),
  ];
  const out: string[] = [];
  if (env.SGLANG_PYTHON?.trim()) out.push(env.SGLANG_PYTHON.trim());
  for (const root of rootCandidates) {
    out.push(join(root, "bin", "python"), join(root, "bin", "python3"));
  }
  out.push("python3", "python");
  return [...new Set(out)];
}

function looksLikeProcessorJson(raw: string): boolean {
  const s = raw.trim();
  if (!s.startsWith("{")) return false;
  try {
    const j = JSON.parse(s) as { callable?: unknown };
    return typeof j.callable === "string" && j.callable.length > 32;
  } catch {
    return false;
  }
}

/** dill.loads + __call__ in a clean interpreter (catches NameError before serve). */
function validateProcessorJson(py: string, json: string): string | null {
  const r = spawnSync(
    py,
    [
      "-c",
      `
import json, sys, dill, torch
raw = sys.stdin.read()
hex_s = json.loads(raw)["callable"]
cls = dill.loads(bytes.fromhex(hex_s))
proc = cls()

class _Req:
    origin_input_ids = [1, 248068]
    output_ids = [10, 11, 12]

out = proc(torch.zeros(1, 300), [{"thinking_budget": 2, "__req__": _Req()}])
assert out.shape[0] == 1
print("ok")
`,
    ],
    {
      input: json,
      encoding: "utf8",
      timeout: 60_000,
      maxBuffer: 4 * 1024 * 1024,
    },
  );
  if (r.status !== 0) {
    const err = String(r.stderr || r.stdout || "").trim().slice(0, 400);
    return err || `validate exit ${r.status}`;
  }
  return null;
}

/**
 * Build + validate dill JSON with the local SGLang venv Python.
 * Cached for process lifetime. Soft-fails (never throws).
 */
export function ensureLocalQwen35ThinkingBudgetProcessor(
  env: NodeJS.ProcessEnv = process.env,
): LocalProcState {
  if (localProc.status !== "unset") return localProc;

  const script = qwen35ThinkingBudgetProcessorScriptPath();
  if (!existsSync(script)) {
    localProc = {
      status: "fail",
      reason: `missing processor script: ${script}`,
    };
    console.warn(`[sglang] thinking-budget local dill: ${localProc.reason}`);
    return localProc;
  }

  const failures: string[] = [];
  for (const py of sglangVenvPythons(env)) {
    if (py.includes("/") && !existsSync(py)) continue;
    const r = spawnSync(py, [script], {
      encoding: "utf8",
      env,
      timeout: 60_000,
      maxBuffer: 8 * 1024 * 1024,
    });
    if (r.status !== 0) {
      failures.push(
        `${py}: gen exit ${r.status} ${String(r.stderr || "").slice(0, 120)}`,
      );
      continue;
    }
    const json = String(r.stdout || "").trim();
    if (!looksLikeProcessorJson(json)) {
      failures.push(`${py}: gen output not processor JSON`);
      continue;
    }
    const bad = validateProcessorJson(py, json);
    if (bad) {
      failures.push(`${py}: validate failed: ${bad}`);
      console.warn(
        `[sglang] thinking-budget dill failed __call__ smoke (${py}): ${bad}`,
      );
      continue;
    }
    localProc = { status: "ok", json, python: py };
    console.log(
      `[sglang] thinking-budget local dill ok · ${py} · ${json.length} bytes (validated __call__)`,
    );
    return localProc;
  }

  localProc = {
    status: "fail",
    reason:
      failures[0] ||
      "could not generate+validate dill with venv-sglang python (need dill+torch)",
  };
  console.warn(`[sglang] thinking-budget local dill: ${localProc.reason}`);
  return localProc;
}

/**
 * Processor JSON to send, or null if we must not send.
 * Never falls back to a committed Mac hex (wrong Python minor + old NameError).
 */
export function resolveQwen35ThinkingBudgetProcessorJson(
  env: NodeJS.ProcessEnv = process.env,
): string | null {
  const override = env.SGLANG_QWEN35_THINKING_BUDGET_PROCESSOR?.trim();
  if (override && looksLikeProcessorJson(override)) return override;

  const local = ensureLocalQwen35ThinkingBudgetProcessor(env);
  if (local.status === "ok") return local.json;
  return null;
}

/**
 * Send budget processor only when local (or override) dill is available.
 * SKIP always wins.
 */
export function shouldSendSglangThinkingBudget(
  modelId?: string | null,
  env: NodeJS.ProcessEnv = process.env,
): boolean {
  if (!isQwen35_122bA10bModel(modelId || "")) return false;
  if (/^(1|true|on|yes)$/i.test(env.SGLANG_SKIP_THINKING_BUDGET || "")) {
    return false;
  }
  if (/^(1|true|on|yes)$/i.test(env.VLLM_SKIP_THINKING_TOKEN_BUDGET || "")) {
    return false;
  }
  return resolveQwen35ThinkingBudgetProcessorJson(env) != null;
}

export function attachSglangQwen35ThinkingBudgetFields(
  body: Record<string, unknown>,
  thinkBudget: number,
  env: NodeJS.ProcessEnv = process.env,
): void {
  const json = resolveQwen35ThinkingBudgetProcessorJson(env);
  if (!json) return;
  body.custom_logit_processor = json;
  body.custom_params = { thinking_budget: thinkBudget };
}
