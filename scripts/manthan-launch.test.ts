import { describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { randomBytes } from "node:crypto";
import { join } from "node:path";
import {
  ACCESS_LABEL,
  claudeEnv,
  classifyModels,
  cmdShimArgsProblem,
  defaultModel,
  findModel,
  installGuidance,
  launch,
  LaunchError,
  menuOrder,
  openCodeArgs,
  openCodeConfig,
  openCodeConfigV2,
  openCodeEnv,
  openCodeMajor,
  parseLaunchArgs,
  pickModel,
  redactEnv,
  resolveClient,
  runClient,
  spawnPlan,
  type LaunchIO,
  type LaunchModel,
} from "./manthan-launch";
import { parseCli } from "./manthan-node";

const KEY = `mk_${randomBytes(16).toString("hex")}`;
const BASE = "https://api.example.com";

/** A GET /v1/models body as apps/api keyModelList returns it (OpenAI shape). */
function modelsBody(opts: { plan?: boolean } = {}) {
  return {
    object: "list",
    data: [
      { id: "glm-5.3-flash", object: "model", owned_by: "manthan", execution_mode: "managed_inference", manthan_destination: "hosted", available: true, context_length: 262144, max_tokens: 32000, default: true, input_modalities: ["text"], ...(opts.plan ? { manthan_usage_weight: 1 } : {}) },
      { id: "deepseek-v4-pro", object: "model", owned_by: "manthan", execution_mode: "managed_inference", manthan_destination: "hosted", available: true, context_length: 1048576, max_tokens: 32000, default: false, input_modalities: ["text"] },
      { id: "qwen3-coder-30b", object: "model", owned_by: "manthan", available: true, context_length: 131072, max_tokens: 16384, input_modalities: ["text"] },
      { id: "openai/gpt-5", object: "model", owned_by: "manthan-hybrid", available: true },
    ],
  };
}

function fakeFetch(body: unknown, seen: { url?: string; headers?: Record<string, string>; redirect?: string } = {}): typeof fetch {
  return (async (url: string, init: RequestInit) => {
    seen.url = String(url);
    seen.headers = init.headers as Record<string, string>;
    seen.redirect = String(init.redirect);
    return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
  }) as unknown as typeof fetch;
}

function io(over: Partial<LaunchIO> & { picks?: number[]; answers?: boolean[] } = {}): LaunchIO & { lines: string[]; asked: string[] } {
  const lines: string[] = [];
  const asked: string[] = [];
  const picks = [...(over.picks ?? [])];
  const answers = [...(over.answers ?? [])];
  return {
    interactive: over.interactive ?? false,
    log: (l) => lines.push(l),
    choose: async (_t, _lines, def) => (picks.length ? picks.shift()! : def),
    confirm: async (q) => {
      asked.push(q);
      return answers.length ? answers.shift()! : false;
    },
    lines,
    asked,
  };
}

const models = (plan = false) => classifyModels(modelsBody({ plan }));
const byId = (ms: LaunchModel[], id: string) => ms.find((m) => m.id === id)!;

describe("arguments", () => {
  test("client, model, yes, config, debug and client args after --", () => {
    expect(parseLaunchArgs(["claude", "--model", "glm-5.3-flash", "--yes", "--debug", "--", "--resume", "-p"])).toEqual({
      client: "claude", model: "glm-5.3-flash", yes: true, local: false, config: false, debug: true, passthrough: ["--resume", "-p"],
    });
    expect(parseLaunchArgs(["opencode", "--config"]).config).toBe(true);
    expect(parseLaunchArgs([]).client).toBeUndefined();
  });
  test("never takes a key on the command line, and refuses unknown input", () => {
    expect(() => parseLaunchArgs(["claude", "--api-key", "x"])).toThrow(/never takes a key/);
    expect(() => parseLaunchArgs(["claude", "--token=x"])).toThrow(/never takes a key/);
    expect(() => parseLaunchArgs(["codex"])).toThrow(/Unknown client/);
    expect(() => parseLaunchArgs(["claude", "--config"])).toThrow(/OpenCode/);
  });
  test("the CLI hands everything after `launch` to the launcher", () => {
    const p = parseCli(["launch", "opencode", "--model", "x", "--", "--weird-flag"]);
    expect(p.command).toBe("launch");
    expect(p.launchArgv).toEqual(["opencode", "--model", "x", "--", "--weird-flag"]);
  });
});

describe("plan and pay-as-you-go", () => {
  test("rows are marked from the model list: plan only with a usage weight", () => {
    const ms = models(true);
    expect(byId(ms, "glm-5.3-flash").access).toBe("plan");
    expect(byId(ms, "deepseek-v4-pro").access).toBe("payg");
    expect(byId(ms, "qwen3-coder-30b").access).toBe("own");
    expect(byId(ms, "openai/gpt-5").access).toBe("byok");
    expect(ACCESS_LABEL.plan).toBe("included in your plan");
    expect(ACCESS_LABEL.payg).toBe("pay-as-you-go (charged per use)");
  });
  test("the default is never pay-as-you-go: a plan model with a plan, else the org's own models", () => {
    expect(defaultModel(models(true))!.id).toBe("glm-5.3-flash");
    // Without a plan the hosted default (glm, pay-as-you-go) is skipped for the org's own machine.
    expect(defaultModel(models(false))!.id).toBe("qwen3-coder-30b");
    const onlyPayg = classifyModels({ data: modelsBody().data.slice(0, 2) });
    expect(defaultModel(onlyPayg)).toBeNull();
    expect(menuOrder(models(true))[0]!.id).toBe("glm-5.3-flash");
  });
  test("--model on a pay-as-you-go model needs a confirmation, or --yes", async () => {
    const ms = models(true);
    await expect(pickModel(parseLaunchArgs(["claude", "--model", "deepseek-v4-pro"]), ms, io())).rejects.toThrow(/pay-as-you-go.*--yes/);
    const i = io({ interactive: true, answers: [false] });
    await expect(pickModel(parseLaunchArgs(["claude", "--model", "deepseek-v4-pro"]), ms, i)).rejects.toThrow(/Cancelled/);
    expect(i.asked[0]).toContain("not part of your plan");
    expect((await pickModel(parseLaunchArgs(["claude", "--model", "deepseek-v4-pro", "--yes"]), ms, io())).id).toBe("deepseek-v4-pro");
    expect((await pickModel(parseLaunchArgs(["claude", "--model", "glm-5.3-flash"]), ms, io())).id).toBe("glm-5.3-flash");
  });
  test("with a plan, picking a pay-as-you-go model in the menu is confirmed", async () => {
    const ms = models(true);
    const order = menuOrder(ms).map((m) => m.id);
    const i = io({ interactive: true, picks: [order.indexOf("deepseek-v4-pro")], answers: [true] });
    expect((await pickModel(parseLaunchArgs(["claude"]), ms, i)).id).toBe("deepseek-v4-pro");
    expect(i.asked).toHaveLength(1);
    // Enter takes the default, a plan model, with no question.
    const j = io({ interactive: true });
    expect((await pickModel(parseLaunchArgs(["claude"]), ms, j)).id).toBe("glm-5.3-flash");
    expect(j.asked).toHaveLength(0);
  });
  test("non-interactive with only pay-as-you-go models refuses instead of choosing one", async () => {
    const onlyPayg = classifyModels({ data: modelsBody().data.slice(0, 2) });
    await expect(pickModel(parseLaunchArgs(["claude"]), onlyPayg, io())).rejects.toThrow(/--model <id> --yes/);
  });
  test("an unknown --model is refused with the list", () => {
    expect(() => findModel(models(true), "gpt-9")).toThrow(/not one of the models[\s\S]*glm-5.3-flash[\s\S]*deepseek-v4-pro/);
    expect(findModel(models(true), "anthropic.manthan.glm-5.3-flash").id).toBe("glm-5.3-flash");
    expect(findModel(models(true), "manthan/GLM-5.3-flash").id).toBe("glm-5.3-flash");
  });
  test("no model at all is a clear message", async () => {
    await expect(pickModel(parseLaunchArgs(["claude"]), [], io())).rejects.toThrow(/cannot use any model yet/);
  });
});

describe("client environment", () => {
  test("Claude Code: Messages at the API base, the key as the bearer token, the model in every slot", () => {
    const env = claudeEnv({ apiBase: BASE, apiKey: KEY, model: byId(models(true), "glm-5.3-flash"), enterpriseId: "ent-1" });
    expect(env).toEqual({
      ANTHROPIC_BASE_URL: BASE,
      ANTHROPIC_AUTH_TOKEN: KEY,
      ANTHROPIC_API_KEY: "",
      CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST: "1",
      CLAUDE_CODE_USE_BEDROCK: "",
      CLAUDE_CODE_USE_VERTEX: "",
      CLAUDE_CODE_USE_FOUNDRY: "",
      CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "1",
      CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
      ANTHROPIC_MODEL: "anthropic.manthan.glm-5.3-flash",
      ANTHROPIC_DEFAULT_OPUS_MODEL: "anthropic.manthan.glm-5.3-flash",
      ANTHROPIC_DEFAULT_SONNET_MODEL: "anthropic.manthan.glm-5.3-flash",
      ANTHROPIC_DEFAULT_HAIKU_MODEL: "anthropic.manthan.glm-5.3-flash",
      ANTHROPIC_SMALL_FAST_MODEL: "anthropic.manthan.glm-5.3-flash",
      CLAUDE_CODE_SUBAGENT_MODEL: "anthropic.manthan.glm-5.3-flash",
      CLAUDE_CODE_MAX_CONTEXT_TOKENS: "262144",
      ANTHROPIC_CUSTOM_HEADERS: "X-Enterprise-Id: ent-1",
    });
    expect(Object.entries(env).filter(([, v]) => v.includes(KEY)).map(([k]) => k)).toEqual(["ANTHROPIC_AUTH_TOKEN"]);
  });
  test("OpenCode: inline config with every model and its limits; the key only in MANTHAN_API_KEY", () => {
    const ms = models(true);
    const start = byId(ms, "glm-5.3-flash");
    const env = openCodeEnv({ apiBase: BASE, apiKey: KEY, models: ms, start, enterpriseId: "ent-1", major: 1 });
    expect(Object.keys(env).sort()).toEqual(["MANTHAN_API_KEY", "OPENCODE_CONFIG_CONTENT"]);
    expect(env.MANTHAN_API_KEY).toBe(KEY);
    expect(env.OPENCODE_CONFIG_CONTENT).not.toContain(KEY);
    const cfg = JSON.parse(env.OPENCODE_CONFIG_CONTENT!);
    expect(cfg.model).toBe("manthan/glm-5.3-flash");
    const p = cfg.provider.manthan;
    expect(p.npm).toBe("@ai-sdk/openai-compatible");
    expect(p.options).toEqual({ baseURL: `${BASE}/v1`, apiKey: "{env:MANTHAN_API_KEY}", includeUsage: true, headers: { "X-Manthan-Client": "opencode", "X-Enterprise-Id": "ent-1" } });
    expect(Object.keys(p.models)).toEqual(["glm-5.3-flash", "deepseek-v4-pro", "qwen3-coder-30b", "openai/gpt-5"]);
    expect(p.models["deepseek-v4-pro"].limit).toEqual({ context: 1048576, output: 32000 });
    expect(p.models["glm-5.3-flash"].modalities).toEqual({ input: ["text"], output: ["text"] });
    expect(p.models["openai/gpt-5"].limit).toBeUndefined();
  });
  test("every model the key can use is selectable in the tool; pay-as-you-go is marked, never the start model", () => {
    const ms = models(true);
    const listed = modelsBody({ plan: true }).data.map((r) => r.id);
    const start = defaultModel(ms)!;
    expect(start.access).toBe("plan");
    const cfg = JSON.parse(openCodeEnv({ apiBase: BASE, apiKey: KEY, models: ms, start, major: 1 }).OPENCODE_CONFIG_CONTENT!);
    expect(Object.keys(cfg.provider.manthan.models).sort()).toEqual([...listed].sort());
    expect(cfg.provider.manthan.models["deepseek-v4-pro"].name).toBe("deepseek-v4-pro (pay-as-you-go)");
    expect(cfg.provider.manthan.models["glm-5.3-flash"].name).toBe("glm-5.3-flash");
    // Claude Code lists the same models in /model from GET /v1/models (gateway discovery); the start model is the plan model.
    const env = claudeEnv({ apiBase: BASE, apiKey: KEY, model: start });
    expect(env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY).toBe("1");
    expect(env.ANTHROPIC_MODEL).toBe("anthropic.manthan.glm-5.3-flash");
  });
  test("OpenCode 2 gets its native shape and --standalone; OpenCode 1 gets --model", () => {
    const ms = models(true);
    const start = byId(ms, "glm-5.3-flash");
    const v2 = openCodeConfigV2(openCodeConfig({ apiBase: BASE, models: ms, start }));
    const p = (v2.providers as Record<string, Record<string, unknown>>).manthan!;
    expect(p.package).toBe("@opencode/ai/providers/openai-compatible");
    expect((p.settings as Record<string, unknown>).baseURL).toBe(`${BASE}/v1`);
    expect((p.models as Record<string, Record<string, unknown>>)["glm-5.3-flash"]!.capabilities).toEqual({ input: ["text"], output: ["text"] });
    expect(v2.provider).toBeUndefined();
    expect(openCodeMajor("opencode 2.5.1")).toBe(2);
    expect(openCodeMajor("1.19.4")).toBe(1);
    expect(openCodeMajor("weird")).toBeNull();
    expect(openCodeArgs([], 2, start)).toEqual(["--standalone"]);
    expect(openCodeArgs([], 1, start)).toEqual(["--model", "manthan/glm-5.3-flash"]);
    expect(openCodeArgs(["run", "hi"], 2, start)).toEqual(["run", "hi"]);
  });
  test("--debug output hides the key", () => {
    const shown = redactEnv({ A: KEY, B: `Bearer ${KEY}`, C: "plain" }, KEY);
    expect(JSON.stringify(shown)).not.toContain(KEY);
    expect(shown.C).toBe("plain");
  });
});

describe("finding the client", () => {
  const files = (list: string[]) => (p: string) => list.includes(p);
  test("PATH first, then the installer's own folder", () => {
    expect(resolveClient("claude", { platform: "darwin", env: { PATH: "/a:/b" }, home: "/h", isFile: files(["/b/claude", "/h/.local/bin/claude"]) })).toBe("/b/claude");
    expect(resolveClient("claude", { platform: "darwin", env: { PATH: "/a" }, home: "/h", isFile: files(["/h/.local/bin/claude"]) })).toBe("/h/.local/bin/claude");
    expect(resolveClient("opencode", { platform: "linux", env: { PATH: "/a" }, home: "/h", isFile: files(["/h/.opencode/bin/opencode"]) })).toBe("/h/.opencode/bin/opencode");
    expect(resolveClient("opencode", { platform: "linux", env: { PATH: "/a" }, home: "/h", isFile: files([]) })).toBeNull();
  });
  test("Windows: .exe before a .cmd shim", () => {
    const env = { Path: "C:\\npm;C:\\bin", PATHEXT: ".COM;.EXE;.BAT;.CMD" };
    expect(resolveClient("opencode", { platform: "win32", env, home: "C:\\Users\\u", isFile: files(["C:\\npm\\opencode.cmd", "C:\\bin\\opencode.exe"]) })).toBe("C:\\npm\\opencode.cmd");
    expect(resolveClient("opencode", { platform: "win32", env, home: "C:\\Users\\u", isFile: files(["C:\\npm\\opencode.cmd", "C:\\npm\\opencode.exe"]) })).toBe("C:\\npm\\opencode.exe");
  });
  test("a .cmd shim runs through cmd.exe only with arguments it cannot reinterpret", () => {
    expect(spawnPlan("C:\\npm\\opencode.cmd", ["--standalone"], "win32").args.slice(0, 3)).toEqual(["/d", "/s", "/c"]);
    expect(() => spawnPlan("C:\\npm\\opencode.cmd", ["a&calc"], "win32")).toThrow(LaunchError);
    expect(cmdShimArgsProblem(["%PATH%"])).toContain("cannot be passed safely");
    expect(spawnPlan("/usr/bin/claude", ["--x"], "darwin")).toEqual({ command: "/usr/bin/claude", args: ["--x"] });
  });
  test("missing client: the official install command for each OS", () => {
    expect(installGuidance("claude", "darwin")).toContain("curl -fsSL https://claude.ai/install.sh | bash");
    expect(installGuidance("claude", "linux")).toContain("curl -fsSL https://claude.ai/install.sh | bash");
    expect(installGuidance("claude", "win32")).toContain("irm https://claude.ai/install.ps1 | iex");
    expect(installGuidance("opencode", "darwin")).toContain("brew install opencode");
    expect(installGuidance("opencode", "linux")).toContain("curl -fsSL https://opencode.ai/v2/install | bash");
    expect(installGuidance("opencode", "win32")).toContain("https://opencode.ai/docs");
  });
});

describe("launch", () => {
  test("Claude Code: the list is fetched with the saved key, the client gets the env, argv carries no key", async () => {
    const seen: { url?: string; headers?: Record<string, string>; redirect?: string } = {};
    const runs: Array<{ exe: string; args: string[]; env: Record<string, string> }> = [];
    const out = io();
    const code = await launch(parseLaunchArgs(["claude", "--debug", "--", "--resume"]), {
      apiBase: BASE, apiKey: KEY, enterpriseId: "ent-1", fetchImpl: fakeFetch(modelsBody({ plan: true }), seen),
      resolve: () => "/usr/local/bin/claude",
      run: async (exe, args, env) => (runs.push({ exe, args, env }), 7),
    }, out);
    expect(code).toBe(7);
    expect(seen.url).toBe(`${BASE}/v1/models`);
    expect(seen.headers!.authorization).toBe(`Bearer ${KEY}`);
    expect(seen.headers!["x-enterprise-id"]).toBe("ent-1");
    expect(seen.headers!["anthropic-version"]).toBeUndefined();
    expect(seen.redirect).toBe("error");
    expect(runs[0]!.args).toEqual(["--resume"]);
    expect(runs[0]!.args.join(" ")).not.toContain(KEY);
    expect(runs[0]!.env.ANTHROPIC_AUTH_TOKEN).toBe(KEY);
    expect(out.lines.join("\n")).not.toContain(KEY);
    expect(out.lines.join("\n")).toContain("ANTHROPIC_AUTH_TOKEN=<hidden>");
    expect(out.lines.join("\n")).toContain("included in your plan");
  });
  test("OpenCode --config prints the configuration, starts nothing and needs no installed client", async () => {
    const out = io();
    let ran = false;
    const code = await launch(parseLaunchArgs(["opencode", "--config"]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })),
      resolve: () => null,
      run: async () => ((ran = true), 0),
    }, out);
    expect(code).toBe(0);
    expect(ran).toBe(false);
    const printed = out.lines.join("\n");
    expect(printed).toContain("{env:MANTHAN_API_KEY}");
    expect(printed).not.toContain(KEY);
    expect(printed).toContain("Nothing was written");
  });
  test("a missing client stops before any request, with install guidance", async () => {
    let fetched = false;
    await expect(launch(parseLaunchArgs(["claude"]), {
      apiBase: BASE, apiKey: KEY, platform: "linux",
      fetchImpl: (async () => ((fetched = true), new Response("{}"))) as unknown as typeof fetch,
      resolve: () => null,
    }, io())).rejects.toThrow(/not installed[\s\S]*claude.ai\/install.sh/);
    expect(fetched).toBe(false);
  });
  test("a refused key says to connect again", async () => {
    await expect(launch(parseLaunchArgs(["claude"]), {
      apiBase: BASE, apiKey: KEY, resolve: () => "/x/claude",
      fetchImpl: (async () => new Response("{}", { status: 401 })) as unknown as typeof fetch,
    }, io())).rejects.toThrow(/manthan connect/);
  });
  test("the person's config files are not read, written or created", async () => {
    const home = mkdtempSync(join(tmpdir(), "launch-home-"));
    try {
      mkdirSync(join(home, ".claude"), { recursive: true });
      mkdirSync(join(home, ".config", "opencode"), { recursive: true });
      const claudeSettings = join(home, ".claude", "settings.json");
      const opencodeJson = join(home, ".config", "opencode", "opencode.json");
      writeFileSync(claudeSettings, '{"env":{"ANTHROPIC_BASE_URL":"https://elsewhere.example"}}');
      writeFileSync(opencodeJson, '{"provider":{}}');
      const before = [claudeSettings, opencodeJson].map((p) => [readFileSync(p, "utf8"), statSync(p).mtimeMs]);
      const list = () => readdirSync(home, { recursive: true }).map(String).sort();
      const filesBefore = list();
      for (const client of ["claude", "opencode"] as const) {
        await launch(parseLaunchArgs([client]), {
          apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })),
          resolve: () => join(home, "bin", client), openCodeMajor: () => 2, run: async () => 0,
        }, io());
      }
      expect([claudeSettings, opencodeJson].map((p) => [readFileSync(p, "utf8"), statSync(p).mtimeMs])).toEqual(before);
      expect(list()).toEqual(filesBefore);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });
  test("no client named: a menu when interactive, a clear refusal otherwise", async () => {
    await expect(launch(parseLaunchArgs([]), { apiBase: BASE, apiKey: KEY }, io())).rejects.toThrow(/manthan launch claude/);
    const runs: string[] = [];
    await launch(parseLaunchArgs([]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })),
      resolve: (c) => `/bin/${c}`, openCodeMajor: () => 1, run: async (exe) => (runs.push(exe), 0),
    }, io({ interactive: true, picks: [1, 0] }));
    expect(runs).toEqual(["/bin/opencode"]);
  });
});

describe("starting a real child process", () => {
  test.skipIf(process.platform === "win32")("current folder, env only, exit code passed through", async () => {
    const dir = mkdtempSync(join(tmpdir(), "launch-child-"));
    try {
      const exe = join(dir, "claude");
      const report = join(dir, "report.txt");
      writeFileSync(exe, `#!/bin/sh\n{ pwd; echo "args:$*"; [ "$ANTHROPIC_AUTH_TOKEN" = "${KEY}" ] && echo token-ok; } > "${report}"\nexit 5\n`);
      chmodSync(exe, 0o755);
      const prior = process.cwd();
      process.chdir(dir);
      let code: number;
      try {
        code = await runClient(exe, ["--resume"], { ANTHROPIC_AUTH_TOKEN: KEY });
      } finally {
        process.chdir(prior);
      }
      expect(code).toBe(5);
      const lines = readFileSync(report, "utf8").trim().split("\n");
      expect(lines[0]!.endsWith(dir.split("/").pop()!)).toBe(true);
      expect(lines[1]).toBe("args:--resume");
      expect(lines[2]).toBe("token-ok");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("local mode (the model `manthan serve` is serving on this Mac)", () => {
  const state = { pid: 4242, port: 11500, host: "127.0.0.1", model: "qwen3-coder-30b", ctx: 32768 };
  const localBody = { object: "list", data: [{ id: "qwen3-coder-30b", object: "model", owned_by: "local", context_window: 32768 }] };
  const deps = (over: Partial<import("./manthan-launch").LocalDeps> = {}): import("./manthan-launch").LocalDeps => ({
    statePath: "/state/local-server.json",
    keyPath: "/state/local-api-key",
    readState: () => state,
    baseUrl: (h, p) => `http://${h}:${p}`,
    pidAlive: () => true,
    readKey: () => null,
    ...over,
  });
  test("--local parses", () => {
    expect(parseLaunchArgs(["claude", "--local"]).local).toBe(true);
  });
  test("no server, or a recorded server that has exited: how to start one, and nothing is started", async () => {
    const { findLocalServer, NO_LOCAL_SERVER } = await import("./manthan-launch");
    expect(() => findLocalServer(deps({ readState: () => null }))).toThrow(NO_LOCAL_SERVER);
    expect(() => findLocalServer(deps({ pidAlive: () => false }))).toThrow(/manthan serve <model>/);
    let ran = false;
    let fetched = false;
    await expect(launch(parseLaunchArgs(["claude", "--local"]), {
      apiBase: "", apiKey: "", local: deps({ readState: () => null }),
      resolve: () => "/bin/claude",
      fetchImpl: (async () => ((fetched = true), new Response("{}"))) as unknown as typeof fetch,
      run: async () => ((ran = true), 0),
    }, io())).rejects.toThrow(/never starts a model/);
    expect(ran).toBe(false);
    expect(fetched).toBe(false);
  });
  test("token: the key file when it exists (--allow-remote), else \"local\" as the serve banner says", async () => {
    const { findLocalServer } = await import("./manthan-launch");
    expect(findLocalServer(deps()).token).toBe("local");
    expect(findLocalServer(deps({ readKey: () => KEY })).token).toBe(KEY);
    expect(findLocalServer(deps()).baseUrl).toBe("http://127.0.0.1:11500");
  });
  test("Claude Code: the local server, the served model in every slot, no account key, no argv key", async () => {
    const seen: { url?: string; headers?: Record<string, string> } = {};
    const runs: Array<{ args: string[]; env: Record<string, string> }> = [];
    const out = io();
    const code = await launch(parseLaunchArgs(["claude", "--local", "--debug"]), {
      apiBase: "", apiKey: "", local: deps({ readKey: () => KEY }),
      resolve: () => "/bin/claude", fetchImpl: fakeFetch(localBody, seen),
      run: async (_e, args, env) => (runs.push({ args, env }), 3),
    }, out);
    expect(code).toBe(3);
    expect(seen.url).toBe("http://127.0.0.1:11500/v1/models");
    expect(seen.headers!.authorization).toBe(`Bearer ${KEY}`);
    const env = runs[0]!.env;
    expect(env.ANTHROPIC_BASE_URL).toBe("http://127.0.0.1:11500");
    expect(env.ANTHROPIC_AUTH_TOKEN).toBe(KEY);
    expect(env.ANTHROPIC_MODEL).toBe("qwen3-coder-30b");
    expect(env.ANTHROPIC_DEFAULT_HAIKU_MODEL).toBe("qwen3-coder-30b");
    expect(env.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBe("32768");
    expect(env.CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST).toBe("1");
    expect(env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY).toBeUndefined();
    expect(runs[0]!.args.join(" ")).not.toContain(KEY);
    expect(out.lines.join("\n")).not.toContain(KEY);
    expect(out.lines.join("\n")).toContain("on this Mac");
  });
  test("OpenCode: the local server's models with their window; an unknown --model is refused, never substituted", async () => {
    const runs: Array<{ env: Record<string, string>; args: string[] }> = [];
    await launch(parseLaunchArgs(["opencode", "--local"]), {
      apiBase: "", apiKey: "", local: deps(), resolve: () => "/bin/opencode", openCodeMajor: () => 1,
      fetchImpl: fakeFetch(localBody), run: async (_e, args, env) => (runs.push({ env, args }), 0),
    }, io());
    const cfg = JSON.parse(runs[0]!.env.OPENCODE_CONFIG_CONTENT!);
    expect(cfg.provider.manthan.options.baseURL).toBe("http://127.0.0.1:11500/v1");
    expect(cfg.provider.manthan.models["qwen3-coder-30b"].limit).toEqual({ context: 32768, output: 8192 });
    expect(runs[0]!.env.MANTHAN_API_KEY).toBe("local");
    expect(runs[0]!.args).toEqual(["--model", "manthan/qwen3-coder-30b"]);
    await expect(launch(parseLaunchArgs(["opencode", "--local", "--model", "gpt-9"]), {
      apiBase: "", apiKey: "", local: deps(), resolve: () => "/bin/opencode", fetchImpl: fakeFetch(localBody), run: async () => 0,
    }, io())).rejects.toThrow(/not one of the models/);
  });
});
