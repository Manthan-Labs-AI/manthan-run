import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import {
  claimStageJob,
  extensionHelloFields,
  feature,
  handleExtensionServerMessage,
  jobGateRefusal,
  registerAgentExtension,
  registerFeature,
  registeredAgentExtensions,
  registeredFeatures,
  resetExtensionsForTest,
  runAgentStartHooks,
  runShutdownHooks,
} from "./extensions";
import { loadPlatformExtensions } from "./platform-extensions";

beforeEach(() => resetExtensionsForTest());
// Other test files in this process expect the build's own extensions.
afterAll(() => {
  resetExtensionsForTest();
  loadPlatformExtensions();
});

describe("extension registry", () => {
  test("empty registry: every hook is a no-op", () => {
    expect(registeredAgentExtensions()).toEqual([]);
    expect(registeredFeatures()).toEqual([]);
    expect(extensionHelloFields()).toEqual({});
    expect(jobGateRefusal("j1")).toBeNull();
    expect(handleExtensionServerMessage({ type: "permit" })).toBe(false);
    expect(claimStageJob({ id: "j1" })).toBeNull();
    expect(feature("sharding")).toBeUndefined();
    runAgentStartHooks({ abortAllInflightJobs: () => {} });
    runShutdownHooks();
  });

  test("hooks run in registration order and hello fields merge", () => {
    const calls: string[] = [];
    registerAgentExtension({ name: "a", onAgentStart: () => calls.push("a"), onHelloFields: () => ({ x: 1, y: 1 }) });
    registerAgentExtension({ name: "b", onAgentStart: () => calls.push("b"), onHelloFields: () => ({ y: 2 }) });
    runAgentStartHooks({ abortAllInflightJobs: () => {} });
    expect(calls).toEqual(["a", "b"]);
    expect(registeredAgentExtensions()).toEqual(["a", "b"]);
    expect(extensionHelloFields()).toEqual({ x: 1, y: 2 });
  });

  test("the start hook receives the agent's abort function", () => {
    const aborted: string[] = [];
    registerAgentExtension({ name: "a", onAgentStart: (ctx) => ctx.abortAllInflightJobs("lapsed") });
    runAgentStartHooks({ abortAllInflightJobs: (r) => aborted.push(r) });
    expect(aborted).toEqual(["lapsed"]);
  });

  test("job gate: the first refusal wins, null lets the job run", () => {
    registerAgentExtension({ name: "open", onJobGate: () => null });
    expect(jobGateRefusal("j1")).toBeNull();
    registerAgentExtension({ name: "closed", onJobGate: (id) => ({ log: { event: "refused", job_id: id }, error: "no" }) });
    registerAgentExtension({ name: "later", onJobGate: () => ({ log: {}, error: "later" }) });
    expect(jobGateRefusal("j1")).toEqual({ log: { event: "refused", job_id: "j1" }, error: "no" });
  });

  test("server messages go to the extension that names the type; unknown types are not handled", () => {
    const seen: unknown[] = [];
    registerAgentExtension({ name: "a", serverMessages: { permit: (m) => seen.push(m.permit) } });
    expect(handleExtensionServerMessage({ type: "permit", permit: 7 } as { type: string })).toBe(true);
    expect(handleExtensionServerMessage({ type: "job" })).toBe(false);
    expect(seen).toEqual([7]);
  });

  test("stage jobs: the first claim wins", async () => {
    registerAgentExtension({ name: "none", claimStageJob: () => null });
    registerAgentExtension({
      name: "stage",
      claimStageJob: (job) =>
        job.stage === true ? { timeoutMs: 5, failureCode: "stage_failed", run: async () => ({ ok: true, content: "c", result: { tokensIn: 1 } }) } : null,
    });
    expect(claimStageJob({ id: "j" })).toBeNull();
    const run = claimStageJob({ id: "j", stage: true });
    expect(run?.timeoutMs).toBe(5);
    expect(await run!.run({ url: "u", loadedModelId: "m", ready: true, signal: new AbortController().signal })).toEqual({ ok: true, content: "c", result: { tokensIn: 1 } });
  });

  test("a shutdown hook that throws does not stop the others", () => {
    const calls: string[] = [];
    registerAgentExtension({ name: "a", onShutdown: () => { throw new Error("x"); } });
    registerAgentExtension({ name: "b", onShutdown: () => calls.push("b") });
    runShutdownHooks();
    expect(calls).toEqual(["b"]);
  });

  test("a name or a feature registers once", () => {
    registerAgentExtension({ name: "a" });
    expect(() => registerAgentExtension({ name: "a" })).toThrow('agent extension "a" is already registered');
    registerFeature("apiHostAliases", { old: "new" });
    expect(() => registerFeature("apiHostAliases", {})).toThrow('feature "apiHostAliases" is already registered');
    expect(feature("apiHostAliases")).toEqual({ old: "new" });
    expect(registeredFeatures()).toEqual(["apiHostAliases"]);
  });
});
