import { describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { randomBytes } from "node:crypto";
import { join } from "node:path";
import {
  ACCESS_LABEL,
  claudeEnv,
  classifyModels,
  parseClientVersion,
  pickOpenCodeInstall,
  resolveClientCandidates,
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
  hostedFactsFrom,
  fetchLaunchModels,
  modelMenu,
  menuLines,
  CATALOGUE_TIMEOUT_MS,
  perMillionLabel,
  withHostedFacts,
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

function fakeFetch(body: unknown, seen: { url?: string; headers?: Record<string, string>; redirect?: string } = {}, catalog?: unknown): typeof fetch {
  return (async (url: string, init: RequestInit) => {
    // The console catalogue is a second, best-effort read; `seen` records the model list request.
    if (String(url).endsWith("/v1/enterprise/models/catalog")) {
      return catalog === undefined
        ? new Response("{}", { status: 404 })
        : new Response(JSON.stringify(catalog), { status: 200, headers: { "content-type": "application/json" } });
    }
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
    choose: async (menu) => (picks.length ? picks.shift()! : menu.defaultIndex),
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
      client: "claude", model: "glm-5.3-flash", yes: true, config: false, debug: true, remote: false, passthrough: ["--resume", "-p"],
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
    // The console says "workspace" too.
    expect([ACCESS_LABEL.own, ACCESS_LABEL.byok]).toEqual(["your workspace's machines", "your workspace's provider key"]);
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
      CLAUDE_CODE_USE_MANTLE: "",
      CLAUDE_CODE_USE_ANTHROPIC_AWS: "",
      CLAUDE_CODE_USE_ANTHROPIC_GOOGLE_CLOUD: "",
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: "1",
      CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: "1",
      CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS: "1",
      CLAUDE_CODE_DISABLE_1M_CONTEXT: "1",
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
    expect(cfg.provider.manthan.models["glm-5.3-flash"].name).toBe("glm-5.3-flash (in your plan)");
    // Own machines and the provider key are neither, so their names stay plain.
    expect(cfg.provider.manthan.models["qwen3-coder-30b"].name).toBe("qwen3-coder-30b");
    expect(cfg.provider.manthan.models["openai/gpt-5"].name).toBe("openai/gpt-5");
    // Only the shown name changes: the id that is sent stays plain, and without a plan nothing claims one.
    expect(cfg.model).toBe("manthan/glm-5.3-flash");
    const noPlan = models(false);
    const names = Object.values((openCodeConfig({ apiBase: BASE, models: noPlan, start: noPlan[0]! }).provider as any).manthan.models).map((m: any) => m.name);
    expect(names.some((n: string) => n.includes("in your plan"))).toBe(false);
    // Claude Code lists the same models in /model from GET /v1/models (gateway discovery); the start model is the plan model.
    const env = claudeEnv({ apiBase: BASE, apiKey: KEY, model: start });
    expect(env.CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY).toBe("1");
    expect(env.ANTHROPIC_MODEL).toBe("anthropic.manthan.glm-5.3-flash");
  });
  test("OpenCode lists the levels the model really takes: never a made-up medium; [] offers none; not reported says nothing", () => {
    const ms = classifyModels({ data: [
      { id: "deepseek-v4.1-flash", execution_mode: "managed_inference", context_length: 1000, reasoning_efforts: ["none", "low", "high", "max"] },
      { id: "glm-5.3", execution_mode: "managed_inference", context_length: 1000, reasoning_efforts: [] },
      { id: "my-mac-model", context_length: 1000 },
    ] });
    const v1 = openCodeConfig({ apiBase: BASE, models: ms, start: ms[0]! });
    const m1 = (v1.provider as any).manthan.models;
    expect(Object.keys(m1["deepseek-v4.1-flash"].variants)).toEqual(["none", "low", "high", "max"]);
    expect(m1["deepseek-v4.1-flash"].variants.low).toEqual({ reasoningEffort: "low" });
    expect(m1["glm-5.3"].variants).toEqual({});
    expect("variants" in m1["my-mac-model"]).toBe(false);
    const m2 = (openCodeConfigV2(v1).providers as any).manthan.models;
    expect(m2["deepseek-v4.1-flash"].variants).toEqual(["none", "low", "high", "max"].map((id) => ({ id, settings: { reasoningEffort: id } })));
    expect(m2["glm-5.3"].variants).toEqual([]);
    expect("variants" in m2["my-mac-model"]).toBe(false);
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
  describe("a model that cannot start, or changed after it was chosen, starts nothing", () => {
    type Row = Record<string, unknown> & { id: string };
    const rows = (over: Record<string, Record<string, unknown> | null> = {}, plan = true): Row[] =>
      modelsBody({ plan }).data.filter((r) => over[r.id] !== null).map((r) => ({ ...r, ...over[r.id] }));
    /** One answer per read of /v1/models, the last one repeated; every request is recorded. */
    const go = async (argv: string[], reads: (Row[] | number | "down")[], over: Parameters<typeof io>[0] = {}) => {
      const calls: string[] = [];
      const runs: Record<string, string>[] = [];
      let n = 0;
      const out = io({ interactive: true, ...over });
      const fetchImpl = Object.assign(async (url: string | URL | Request, init?: RequestInit) => {
        calls.push(`${init?.method ?? "GET"} ${new URL(String(url)).pathname}`);
        if (!String(url).endsWith("/v1/models")) return new Response("{}", { status: 404 });
        const answer = reads[Math.min(n++, reads.length - 1)]!;
        if (answer === "down") throw new Error("offline");
        return typeof answer === "number" ? new Response("{}", { status: answer }) : Response.json({ data: answer });
      }, { preconnect: () => {} });
      const error = await launch(parseLaunchArgs(argv), {
        apiBase: BASE, apiKey: KEY, fetchImpl, resolve: () => "/bin/tool", openCodeMajor: () => 1, recheckTimeoutMs: 200,
        run: async (_exe, _args, env) => (runs.push(env), 0),
      }, out).then(() => null, (e: unknown) => e);
      expect(calls.every((c) => c === "GET /v1/models" || c === "GET /v1/enterprise/models/catalog")).toBe(true);
      if (error !== null) {
        expect(error).toBeInstanceOf(LaunchError);
        expect(runs).toEqual([]);
        expect(out.lines).toEqual([]);
      }
      return { error: error instanceof LaunchError ? error : null, runs, out, lists: calls.filter((c) => c.endsWith("/v1/models")).length };
    };
    const at = (id: string, plan = true) => menuOrder(models(plan)).findIndex((m) => m.id === id);

    for (const client of ["claude", "opencode"]) test(`--model on an unusable model is refused with its reason, before any question (${client})`, async () => {
      for (const [id, reason] of [["qwen3-coder-30b", "Starting: not ready yet, try again when it is"], ["deepseek-v4-pro", "Unavailable right now, try again later"]] as const) {
        for (const extra of [[], ["--yes"]]) for (const interactive of [true, false]) {
          const r = await go([client, "--model", id, ...extra], [rows({ [id]: { available: false } })], { interactive, answers: [true] });
          expect(r.error!.message).toBe(`${id} cannot be started. ${reason}. Nothing was started.`);
          expect(r.out.asked).toEqual([]);
        }
      }
    });
    test("changed after the choice: gone, not usable, paid another way, or the key refused", async () => {
      const cases: [Row[] | number, RegExp][] = [
        [rows({ "glm-5.3-flash": null }), /glm-5\.3-flash is no longer available to you\. Nothing was started/],
        [rows({ "glm-5.3-flash": { available: false } }), /glm-5\.3-flash cannot be started any more\. Unavailable right now/],
        [rows({}, false), /glm-5\.3-flash is now paid for another way: pay-as-you-go \(charged per use\)\. Nothing was started/],
        [[], /no longer available to you/],
        [403, /did not accept the saved key/],
      ];
      for (const client of ["claude", "opencode"]) for (const [second, want] of cases) {
        const r = await go([client], [rows(), second], { picks: [at("glm-5.3-flash")] });
        expect(r.error!.message).toMatch(want);
        expect(r.lists).toBe(2);
      }
    });
    test("lost while a pay-as-you-go question was open: a yes starts nothing", async () => {
      const r = await go(["claude", "--model", "deepseek-v4-pro"], [rows(), rows({ "deepseek-v4-pro": null })], { answers: [true] });
      expect(r.out.asked).toHaveLength(1);
      expect(r.error!.message).toContain("deepseek-v4-pro is no longer available to you");
    });
    test("the read is tried twice; when both fail nothing starts and the message says why", async () => {
      const down = await go(["claude"], [rows(), "down"]);
      expect(down.error!.message).toContain("could not confirm that glm-5.3-flash is still available to you, so nothing was started");
      expect([down.error!.exitCode, down.lists]).toEqual([69, 3]);
      const back = await go(["claude"], [rows(), 503, rows()]);
      expect([back.error, back.runs.length, back.lists]).toEqual([null, 1, 3]);
    });
    test("still usable: the exact choice starts with the limits read last", async () => {
      const r = await go(["claude"], [rows(), rows({ "glm-5.3-flash": { context_length: 131_072 } })], { picks: [at("glm-5.3-flash")] });
      expect(r.runs[0]).toMatchObject({ ANTHROPIC_MODEL: "anthropic.manthan.glm-5.3-flash", CLAUDE_CODE_MAX_CONTEXT_TOKENS: "131072" });
    });
    test("nobody was asked anything: the list was read a moment ago and is not read again", async () => {
      expect((await go(["claude", "--model", "glm-5.3-flash"], [rows()])).lists).toBe(1);
      expect((await go(["claude"], [rows()], { interactive: false })).lists).toBe(1);
    });
    test("no model can start: every one is listed with its reason", async () => {
      const r = await go(["claude"], [modelsBody().data.map((m) => ({ ...m, available: false }))], { interactive: false });
      expect(r.error!.message).toMatch(/None of your models can be started now[\s\S]*qwen3-coder-30b: Starting/);
    });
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

describe("--remote (Manthan Remote)", () => {
  const OC = { url: "http://127.0.0.1:45124", password: `pw_${randomBytes(8).toString("hex")}` };
  const HOOK = { hookUrl: "http://127.0.0.1:45123/hook/claude/tagtagtagtag1234", hookToken: `hk_${randomBytes(8).toString("hex")}`, waitSec: 120 };
  const trustAll = () => ({ ok: true as const });
  const remoteInfo = (claude: boolean, folderTrust: (folder: string) => { ok: true; notice?: string } | { ok: false; error: string } = trustAll) => (client: "claude" | "opencode") =>
    client === "opencode" ? { opencode: OC, model: "glm-5.3-flash", folderTrust } : { ...(claude ? { claude: HOOK } : {}), model: "", folderTrust };

  test("parses --remote; refuses it with --config and refuses flags that defeat approval", () => {
    expect(parseLaunchArgs(["opencode", "--remote"]).remote).toBe(true);
    expect(parseLaunchArgs(["opencode"]).remote).toBe(false);
    expect(() => parseLaunchArgs(["opencode", "--remote", "--config"])).toThrow(/--config/);
    expect(() => parseLaunchArgs(["opencode", "--remote", "--", "--auto"])).toThrow(/--auto/);
    expect(() => parseLaunchArgs(["opencode", "--remote", "--", "--standalone"])).toThrow(/--standalone/);
    expect(() => parseLaunchArgs(["claude", "--remote", "--", "--dangerously-skip-permissions"])).toThrow(/dangerously/);
    expect(() => parseLaunchArgs(["claude", "--remote", "--", "--permission-mode", "bypassPermissions"])).toThrow(/permission-mode/);
    expect(() => parseLaunchArgs(["claude", "--remote", "--", "--settings", "x.json"])).toThrow(/--settings/);
    // Without --remote those client flags still pass through unchanged (today's behaviour).
    expect(parseLaunchArgs(["claude", "--", "--permission-mode", "acceptEdits"]).passthrough).toEqual(["--permission-mode", "acceptEdits"]);
  });

  test("default unchanged: OpenCode 2 without --remote still starts --standalone and never reads the bridge", async () => {
    const runs: Array<{ args: string[]; env: Record<string, string> }> = [];
    let asked = false;
    await launch(parseLaunchArgs(["opencode"]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })), resolve: () => "/bin/opencode", openCodeMajor: () => 2,
      remote: () => ((asked = true), remoteInfo(false)("opencode")),
      run: async (_e, args, env) => (runs.push({ args, env }), 0),
    }, io());
    expect(asked).toBe(false);
    expect(runs[0]!.args).toEqual(["--standalone"]);
    expect(runs[0]!.env.OPENCODE_SERVER_PASSWORD).toBeUndefined();
  });

  test("default unchanged: Claude Code without --remote gets no settings, hooks or pinned mode", async () => {
    const runs: Array<{ args: string[]; env: Record<string, string> }> = [];
    await launch(parseLaunchArgs(["claude", "--", "--resume"]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })), resolve: () => "/bin/claude",
      remote: () => { throw new Error("must not be called"); },
      run: async (_e, args, env) => (runs.push({ args, env }), 0),
    }, io());
    expect(runs[0]!.args).toEqual(["--resume"]);
    expect(runs[0]!.env.MANTHAN_REMOTE_HOOK_TOKEN).toBeUndefined();
  });

  test("OpenCode --remote: --server at the bridge's server, password only in the child's env, no model request", async () => {
    const runs: Array<{ args: string[]; env: Record<string, string> }> = [];
    const seen: { url?: string } = {};
    const out = io();
    const code = await launch(parseLaunchArgs(["opencode", "--remote", "--debug", "--", "--continue"]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody(), seen),
      resolve: () => "/bin/opencode", openCodeMajor: () => 2, remote: remoteInfo(false),
      run: async (_e, args, env) => (runs.push({ args, env }), 3),
    }, out);
    expect(code).toBe(3);
    expect(seen.url).toBeUndefined();
    expect(runs[0]!.args).toEqual(["--server", OC.url, "--continue"]);
    expect(runs[0]!.args).not.toContain("--standalone");
    expect(runs[0]!.env).toEqual({ OPENCODE_SERVER_PASSWORD: OC.password });
    expect(out.lines.join("\n")).not.toContain(OC.password);
    expect(out.lines.join("\n")).toContain("OPENCODE_SERVER_PASSWORD=<hidden>");
  });

  test("OpenCode --remote needs the bridge and OpenCode 2", async () => {
    const ctx = { apiBase: BASE, apiKey: KEY, resolve: () => "/bin/opencode", run: async () => 0 };
    await expect(launch(parseLaunchArgs(["opencode", "--remote"]), { ...ctx, openCodeMajor: () => 2, remote: () => { throw new LaunchError("Manthan Remote is not running on this Mac."); } }, io())).rejects.toThrow(/not running/);
    await expect(launch(parseLaunchArgs(["opencode", "--remote"]), { ...ctx, openCodeMajor: () => 1, remote: remoteInfo(false) }, io())).rejects.toThrow(/OpenCode 2/);
  });

  test("Claude Code --remote (experimental): pinned manual mode, http hooks in --settings, token only in the env", async () => {
    const runs: Array<{ args: string[]; env: Record<string, string> }> = [];
    const out = io();
    await launch(parseLaunchArgs(["claude", "--remote", "--debug", "--", "--resume", "abc"]), {
      apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })), resolve: () => "/bin/claude", remote: remoteInfo(true),
      run: async (_e, args, env) => (runs.push({ args, env }), 0),
    }, out);
    const { args, env } = runs[0]!;
    expect(args.slice(0, 3)).toEqual(["--permission-mode", "manual", "--settings"]);
    expect(args.slice(-2)).toEqual(["--resume", "abc"]);
    const settings = JSON.parse(args[3]!) as { hooks: Record<string, Array<{ hooks: Array<{ type: string; url: string; headers: Record<string, string>; allowedEnvVars: string[] }> }>> };
    expect(Object.keys(settings.hooks).sort()).toEqual(["PermissionRequest", "PostToolUse", "SessionEnd", "SessionStart", "Stop", "UserPromptSubmit"]);
    const h = settings.hooks.PermissionRequest![0]!.hooks[0]!;
    expect(h).toMatchObject({ type: "http", url: HOOK.hookUrl, headers: { Authorization: "Bearer $MANTHAN_REMOTE_HOOK_TOKEN" }, allowedEnvVars: ["MANTHAN_REMOTE_HOOK_TOKEN"] });
    expect(args.join(" ")).not.toContain(HOOK.hookToken);
    expect(args.join(" ")).not.toContain(KEY);
    expect(env.MANTHAN_REMOTE_HOOK_TOKEN).toBe(HOOK.hookToken);
    expect(env.ANTHROPIC_AUTH_TOKEN).toBe(KEY);
    expect(out.lines.join("\n")).not.toContain(HOOK.hookToken);
    expect(args).not.toContain("--dangerously-skip-permissions");
  });

  test("--remote is trust-gated like a phone-started session: an untrusted folder starts nothing (both clients)", async () => {
    for (const client of ["opencode", "claude"] as const) {
      const seen: string[] = [];
      let ran = false;
      const refuse = (folder: string) => (seen.push(folder), { ok: false as const, error: "proj has its own agent settings (.claude/settings.json). They can pre-approve tools or run code, so --remote is refused there." });
      await expect(launch(parseLaunchArgs([client, "--remote"]), {
        apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch(modelsBody({ plan: true })), resolve: () => `/bin/${client}`, openCodeMajor: () => 2, cwd: "/work/proj",
        remote: remoteInfo(true, refuse),
        run: async () => ((ran = true), 0),
      }, io())).rejects.toThrow(/--remote is refused there/);
      expect(seen).toEqual(["/work/proj"]);
      expect(ran).toBe(false);
    }
    // A trusted folder starts, and says it follows the folder's own settings.
    const out = io();
    let started = false;
    await launch(parseLaunchArgs(["opencode", "--remote"]), {
      apiBase: BASE, apiKey: KEY, resolve: () => "/bin/opencode", openCodeMajor: () => 2, cwd: "/work/proj",
      remote: remoteInfo(false, () => ({ ok: true, notice: "[manthan] proj has its own agent settings (opencode.json); you trusted them." })),
      run: async () => ((started = true), 0),
    }, out);
    expect(started).toBe(true);
    expect(out.lines.join("\n")).toContain("you trusted them");
  });

  test("Claude Code --remote is refused when the bridge does not have the experimental option on", async () => {
    await expect(launch(parseLaunchArgs(["claude", "--remote"]), {
      apiBase: BASE, apiKey: KEY, resolve: () => "/bin/claude", remote: remoteInfo(false), run: async () => 0,
    }, io())).rejects.toThrow(/experimental/);
  });
});
describe("several OpenCode installs (15 Dec 2026 bug: 1.19.6 first on PATH, 2.4.3 already migrated the database)", () => {
  const files = (list: string[]) => (p: string) => list.includes(p);
  test("all installs are found, PATH order first, without duplicates", () => {
    const c = resolveClientCandidates("opencode", {
      platform: "darwin",
      env: { PATH: "/h/.opencode/bin:/opt/homebrew/bin:/opt/homebrew/bin" },
      home: "/h",
      isFile: files(["/h/.opencode/bin/opencode", "/opt/homebrew/bin/opencode"]),
    });
    expect(c).toEqual(["/h/.opencode/bin/opencode", "/opt/homebrew/bin/opencode"]);
  });
  test("versions are read from either output form", () => {
    expect(parseClientVersion("opencode v2.4.3\n")).toEqual([2, 4, 3]);
    expect(parseClientVersion("1.19.6")).toEqual([1, 19, 6]);
    expect(parseClientVersion("unknown")).toBeNull();
  });
  test("the newest install is used and the note names the older PATH-first one", () => {
    const v: Record<string, string> = { "/h/.opencode/bin/opencode": "1.19.6", "/opt/homebrew/bin/opencode": "opencode v2.4.3" };
    const r = pickOpenCodeInstall(["/h/.opencode/bin/opencode", "/opt/homebrew/bin/opencode"], (e) => v[e] ?? null);
    expect(r?.exe).toBe("/opt/homebrew/bin/opencode");
    expect(r?.note).toContain("OpenCode 2.4.3 at /opt/homebrew/bin/opencode");
    expect(r?.note).toContain("1.19.6 at /h/.opencode/bin/opencode");
    expect(r?.note).toContain("(first on your PATH)");
    expect(r!.note!.split("\n")).toHaveLength(2);
  });
  test("one install, or no readable version: the PATH-first install, no note (unchanged behaviour)", () => {
    expect(pickOpenCodeInstall(["/a/opencode"], () => "2.4.3")).toEqual({ exe: "/a/opencode", note: null });
    expect(pickOpenCodeInstall(["/a/opencode", "/b/opencode"], () => null)).toEqual({ exe: "/a/opencode", note: null });
    expect(pickOpenCodeInstall([], () => null)).toBeNull();
  });
});

describe("model menu: no duplicate @hosted rows", () => {
  const hosted = (id: string) => ({ id, execution_mode: "managed_inference", manthan_usage_weight: 1 });
  test("a hosted model listed again as <id>@hosted appears once when no own machine serves it", () => {
    const m = classifyModels({ data: [hosted("deepseek-v4.1-flash"), hosted("deepseek-v4.1-flash@hosted"), { id: "qwen3.5-2b@byoc", owned_by: "org" }] });
    expect(m.map((x) => x.id)).toEqual(["deepseek-v4.1-flash", "qwen3.5-2b@byoc"]);
  });
  test("<id>@hosted stays when the organization's own machine serves the same id", () => {
    const m = classifyModels({ data: [{ id: "qwen3.5-2b", owned_by: "org" }, { id: "qwen3.5-2b@byoc", owned_by: "org" }, hosted("qwen3.5-2b@hosted")] });
    expect(m.map((x) => x.id)).toContain("qwen3.5-2b@hosted");
  });
});

describe("hosted model facts from the console catalogue", () => {
  // Inline offers in the catalogue's shape (made-up names and figures). The real fixture is tested in apps/api.
  const offers = [
    { id: "std-model", displayName: "Standard Model", recommended: true, pairedWithId: null, rates: { currency: "INR", freshMicrosPerMtok: 5_450_000, cachedMicrosPerMtok: 280_000, outputMicrosPerMtok: 21_790_000 }, funding: { state: "payg" } },
    { id: "std-model-fast", displayName: "Standard Model Fast", recommended: false, pairedWithId: "std-model", speedTier: "fast", rates: { currency: "INR", freshMicrosPerMtok: 1_000_000, cachedMicrosPerMtok: null, outputMicrosPerMtok: 2_000_000 }, funding: { state: "payg" } },
    { id: "other", displayName: "Other", recommended: false, pairedWithId: null, rates: null, funding: { state: "unavailable", reason: "Not in your plan." } },
  ];
  const hostedRow = (id: string) => ({ id, object: "model", owned_by: "manthan", execution_mode: "managed_inference", context_length: 262_144 });
  test("name, recommended, pairing and input / cached / output price per 1M; no measured speed unless the catalogue has one", () => {
    const f = hostedFactsFrom({ hostedCatalogue: { offers } });
    expect(f.get("std-model")!.price).toBe("\u20b95.45 input, \u20b90.28 cached input, \u20b921.79 output per 1M tokens");
    expect(f.get("std-model-fast")!.price).toBe("\u20b91.00 input, \u20b91.00 cached input, \u20b92.00 output per 1M tokens");
    expect(f.get("other")!.price).toBe("Price not published");
    expect(f.get("other")!.blocked).toBe("unavailable: Not in your plan.");
    expect(JSON.stringify([...f.values()])).not.toMatch(/tok\/s|tokens\/s|measured/i);
    expect(f.get("std-model")!.example!.text).toBe("\u20b97.70");
    expect(hostedFactsFrom({ offers }).size).toBe(3);
  });
  test("menu: a model and its option stand together, cheapest first; a tier alone never makes one Fast", () => {
    const models = withHostedFacts(classifyModels({ data: ["other", "std-model-fast", "std-model"].map(hostedRow) }), hostedFactsFrom({ offers }));
    const { items } = modelMenu(models);
    const at = (id: string) => items.findIndex((m) => m.id === id);
    expect(at("std-model")).toBe(at("std-model-fast") + 1);
    expect(items[at("std-model")]).toMatchObject({ name: "Standard Model", recommended: true, option: null, lead: true });
    expect(items[at("std-model-fast")]).toMatchObject({ parent: null, name: "Standard Model", option: "std-model-fast", lead: false, recommended: false });
    expect(menuLines(models).filter((l) => l.includes("recommended"))).toHaveLength(1);
  });
  test("own machines are untouched; no catalogue leaves the menu as before", async () => {
    const own = classifyModels({ data: [{ id: "qwen3.5-9b", object: "model", owned_by: "org" }] });
    expect(withHostedFacts(own, hostedFactsFrom({ offers }))[0]!.facts).toBeUndefined();
    const models = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch({ data: [hostedRow("std-model")] }) });
    expect(models[0]!.facts).toBeUndefined();
    expect(modelMenu(models).items[0]).toMatchObject({ name: "std-model", price: null, facts: ["262K context", "Price not available here"] });
  });
  test("with the catalogue, fetchLaunchModels attaches the facts", async () => {
    const models = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch({ data: [hostedRow("std-model")] }, {}, { hostedCatalogue: { offers } }) });
    expect(models[0]!.facts?.name).toBe("Standard Model");
  });
});

describe("hosted facts never change access, selection or prices of other rows (ruling 20 Dec 13:29)", () => {
  const offer = (id: string, fresh: number, state = "payg") => ({ id, displayName: `Name ${id}`, recommended: false, pairedWithId: null, rates: { currency: "INR", freshMicrosPerMtok: fresh, cachedMicrosPerMtok: fresh, outputMicrosPerMtok: fresh }, funding: { state, reason: state === "unavailable" ? "Not in your plan." : null } });
  const row = (id: string, extra: Record<string, unknown> = {}) => ({ id, object: "model", owned_by: "manthan", execution_mode: "managed_inference", ...extra });
  const catalogFetch = (models: unknown, catalog: unknown, calls: string[] = [], hang = false): typeof fetch =>
    (async (url: string, init: RequestInit) => {
      calls.push(`${String(url)} ${(init.headers as Record<string, string>).authorization === `Bearer ${KEY}` ? "key" : "nokey"} ${String(init.redirect)}`);
      if (String(url).endsWith("/v1/enterprise/models/catalog")) {
        if (hang) return await new Promise<Response>((_, reject) => init.signal?.addEventListener("abort", () => reject(new Error("timeout"))));
        return new Response(JSON.stringify(catalog), { status: 200, headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify(models), { status: 200, headers: { "content-type": "application/json" } });
    }) as unknown as typeof fetch;

  test("(a) availability disagrees: /v1/models wins; a usable model never shows the catalogue's unavailable text", async () => {
    const models = await fetchLaunchModels({
      apiBase: BASE, apiKey: KEY,
      fetchImpl: catalogFetch({ data: [row("m1", { manthan_usage_weight: 1 }), row("m2", { available: false })] }, { hostedCatalogue: { offers: [offer("m1", 1_000_000, "unavailable"), offer("m2", 2_000_000, "payg")] } }),
    });
    const m1 = models.find((m) => m.id === "m1")!;
    const m2 = models.find((m) => m.id === "m2")!;
    expect(m1.access).toBe("plan");
    expect(m1.available).toBe(true);
    expect(m1.facts?.blocked).toBeNull();
    expect(m1.facts?.name).toBe("Name m1");
    expect(m1.facts?.price).toContain("\u20b91.00 input");
    expect(menuLines(models).join("\n")).not.toContain("Not in your plan");
    expect(m2.access).toBe("payg");
    expect(m2.available).toBe(false);
    expect(defaultModel(models)?.id).toBe("m1");
  });

  test("(b) different model sets: joined strictly by id; no row gets another row's facts; catalogue-only offers add no rows", async () => {
    const models = await fetchLaunchModels({
      apiBase: BASE, apiKey: KEY,
      fetchImpl: catalogFetch({ data: [row("only-in-models"), row("both")] }, { hostedCatalogue: { offers: [offer("both", 3_000_000), offer("only-in-catalogue", 9_000_000), offer("BOTH-lookalike", 7_000_000)] } }),
    });
    expect(models.map((m) => m.id)).toEqual(["only-in-models", "both"]);
    expect(models[0]!.facts).toBeUndefined();
    expect(models[1]!.facts?.price).toBe("\u20b93.00 input, \u20b93.00 cached input, \u20b93.00 output per 1M tokens");
    expect(menuLines(models).join("\n")).not.toMatch(/only-in-catalogue|9\.00|7\.00/);
  });

  test("an explicit --model choice is never substituted by the catalogue's recommendation", async () => {
    const cat = { hostedCatalogue: { offers: [{ ...offer("rec", 1_000_000), recommended: true }, offer("picked", 2_000_000)] } };
    const models = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: catalogFetch({ data: [row("rec"), row("picked")] }, cat) });
    const chosen = await pickModel(parseLaunchArgs(["claude", "--model", "picked", "--yes"]), models, io());
    expect(chosen.id).toBe("picked");
  });

  test("(c) the catalogue call times out or fails: the launch list is exactly what /v1/models alone gives", async () => {
    const plain = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: fakeFetch({ data: [row("m1"), row("m2", { manthan_usage_weight: 1 })] }) });
    const timedOut = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: catalogFetch({ data: [row("m1"), row("m2", { manthan_usage_weight: 1 })] }, {}, [], true), catalogueTimeoutMs: 50 });
    expect(timedOut).toEqual(plain);
    const broken = await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, fetchImpl: catalogFetch({ data: [row("m1")] }, "not json") });
    expect(broken[0]!.facts).toBeUndefined();
    expect(menuLines(broken)).toEqual(menuLines(classifyModels({ data: [row("m1")] })));
    expect(CATALOGUE_TIMEOUT_MS).toBe(8_000);
  });

  test("the catalogue is read from the same configured API origin, with the same key, never redirected", async () => {
    const calls: string[] = [];
    await fetchLaunchModels({ apiBase: BASE, apiKey: KEY, enterpriseId: "ent-1", fetchImpl: catalogFetch({ data: [row("m1")] }, { hostedCatalogue: { offers: [] } }, calls) });
    expect(calls).toEqual([`${BASE}/v1/models key error`, `${BASE}/v1/enterprise/models/catalog key error`]);
  });
});

describe("per-1M rate labels are exact (the console's rule)", () => {
  test("two decimals when exact, otherwise every decimal down to the micro; grouped by currency", () => {
    expect(perMillionLabel(5_450_000, "\u20b9", "en-IN")).toBe("\u20b95.45");
    expect(perMillionLabel(280_000, "\u20b9", "en-IN")).toBe("\u20b90.28");
    expect(perMillionLabel(56_000, "$", "en-US")).toBe("$0.056");
    expect(perMillionLabel(1_234_567, "$", "en-US")).toBe("$1.234567");
    expect(perMillionLabel(100_000, "$", "en-US")).toBe("$0.10");
    expect(perMillionLabel(0, "\u20b9", "en-IN")).toBe("\u20b90.00");
    expect(perMillionLabel(123_456_780_000, "\u20b9", "en-IN")).toBe("\u20b91,23,456.78");
  });
});
