/** The mode decision table: every row of command, flags and configuration file state. */
import { describe, expect, test } from "bun:test";
import {
  configFileState,
  ERROR_BOTH_FLAGS,
  ERROR_NO_CONNECTED_CONFIG,
  ERROR_SERVE_CONNECTED,
  invalidConfigError,
  NOTICE_EXPLICIT_LOCAL,
  NOTICE_NO_ACCOUNT,
  resolveRunMode,
  type ConfigFileState,
  type RunModeInput,
  type RunModeResult,
} from "./manthan-mode";

const P = "/x/manthan.json";
const row = (
  command: "run" | "serve",
  flags: { local?: boolean; connected?: boolean },
  config: ConfigFileState,
  want: RunModeResult,
): [string, RunModeInput, RunModeResult] => [
  `${command}${flags.local ? " --local" : ""}${flags.connected ? " --connected" : ""} with config ${config}`,
  { command, ...flags, config, configPath: P },
  want,
];

const TABLE: Array<[string, RunModeInput, RunModeResult]> = [
  row("run", {}, "absent", { mode: "local", notice: NOTICE_NO_ACCOUNT }),
  row("run", {}, "valid", { mode: "connected" }),
  row("run", {}, "invalid", { error: invalidConfigError(P), exitCode: 2 }),
  row("run", { local: true }, "absent", { mode: "local" }),
  row("run", { local: true }, "valid", { mode: "local", notice: NOTICE_EXPLICIT_LOCAL }),
  row("run", { local: true }, "invalid", { mode: "local", notice: NOTICE_EXPLICIT_LOCAL }),
  row("run", { connected: true }, "absent", { error: ERROR_NO_CONNECTED_CONFIG, exitCode: 2 }),
  row("run", { connected: true }, "valid", { mode: "connected" }),
  row("run", { connected: true }, "invalid", { error: invalidConfigError(P), exitCode: 2 }),
  row("run", { local: true, connected: true }, "absent", { error: ERROR_BOTH_FLAGS, exitCode: 2 }),
  row("run", { local: true, connected: true }, "valid", { error: ERROR_BOTH_FLAGS, exitCode: 2 }),
  row("run", { local: true, connected: true }, "invalid", { error: ERROR_BOTH_FLAGS, exitCode: 2 }),
  row("serve", {}, "absent", { mode: "local" }),
  row("serve", {}, "valid", { mode: "local", notice: NOTICE_EXPLICIT_LOCAL }),
  row("serve", {}, "invalid", { mode: "local", notice: NOTICE_EXPLICIT_LOCAL }),
  row("serve", { local: true }, "valid", { mode: "local", notice: NOTICE_EXPLICIT_LOCAL }),
  row("serve", { connected: true }, "absent", { error: ERROR_SERVE_CONNECTED, exitCode: 2 }),
  row("serve", { connected: true }, "valid", { error: ERROR_SERVE_CONNECTED, exitCode: 2 }),
  row("serve", { connected: true }, "invalid", { error: ERROR_SERVE_CONNECTED, exitCode: 2 }),
];

describe("resolveRunMode", () => {
  for (const [name, input, want] of TABLE) {
    test(name, () => {
      expect(resolveRunMode(input)).toEqual(want);
    });
  }

  test("a valid configuration never resolves to local without --local or serve", () => {
    for (const connected of [false, true]) {
      const r = resolveRunMode({ command: "run", connected, config: "valid" });
      expect(r).toEqual({ mode: "connected" });
    }
  });

  test("the result is one of the two modes or an exit 2 error, never anything else", () => {
    for (const [, input] of TABLE) {
      const r = resolveRunMode(input);
      if ("error" in r) {
        expect(r.exitCode).toBe(2);
        expect(r.error.length).toBeGreaterThan(0);
      } else {
        expect(["local", "connected"]).toContain(r.mode);
      }
    }
  });

  test("messages carry no long dash", () => {
    for (const s of [NOTICE_NO_ACCOUNT, NOTICE_EXPLICIT_LOCAL, ERROR_NO_CONNECTED_CONFIG, ERROR_BOTH_FLAGS, ERROR_SERVE_CONNECTED, invalidConfigError(P)]) {
      expect(s).not.toMatch(new RegExp(`[${String.fromCharCode(0x2013, 0x2014)}]`));
    }
  });
});

describe("configFileState", () => {
  const io = (files: Record<string, string | Error>) => ({
    exists: (p: string) => p in files,
    read: (p: string) => {
      const v = files[p]!;
      if (v instanceof Error) throw v;
      return v;
    },
  });

  test("no file is absent", () => {
    expect(configFileState(P, io({}))).toBe("absent");
  });

  test("a host and an API key, or a machine token, is valid", () => {
    expect(configFileState(P, io({ [P]: JSON.stringify({ apiHost: "h", apiKey: "k" }) }))).toBe("valid");
    expect(configFileState(P, io({ [P]: JSON.stringify({ apiHost: "h", machineToken: "t" }) }))).toBe("valid");
  });

  test("a file that exists but cannot register a machine is invalid, never absent", () => {
    const bad: Array<string | Error> = [
      "",
      "{not json",
      "null",
      "[]",
      '"text"',
      JSON.stringify({}),
      JSON.stringify({ apiHost: "h" }),
      JSON.stringify({ apiKey: "k" }),
      JSON.stringify({ apiHost: "  ", apiKey: "k" }),
      JSON.stringify({ apiHost: "h", apiKey: "   " }),
      JSON.stringify({ apiHost: 5, apiKey: "k" }),
      new Error("EACCES"),
    ];
    for (const content of bad) expect(configFileState(P, io({ [P]: content }))).toBe("invalid");
  });
});

describe("unified runtime: saved mode and Keychain-held keys", () => {
  const io = (json: unknown, kc?: string | null) => ({ exists: () => true, read: () => JSON.stringify(json), keychainKey: () => kc ?? null });
  test("a saved local choice with no connection is valid, never 'unusable'", async () => {
    const { configFileState, resolveRunMode } = await import("./manthan-mode");
    expect(configFileState("/x", io({ mode: "local" }))).toBe("local-only");
    expect(resolveRunMode({ command: "run", config: "local-only" })).toEqual({ mode: "local" });
    expect(resolveRunMode({ command: "run", connected: true, config: "local-only" })).toMatchObject({ exitCode: 2 });
  });
  test("a connection with the saved choice 'local' runs locally and says how to switch; 'connected' or none connects", async () => {
    const { resolveRunMode, NOTICE_SAVED_LOCAL } = await import("./manthan-mode");
    expect(resolveRunMode({ command: "run", config: "valid", savedMode: "local" })).toEqual({ mode: "local", notice: NOTICE_SAVED_LOCAL });
    expect(resolveRunMode({ command: "run", config: "valid", savedMode: "connected" })).toEqual({ mode: "connected" });
    expect(resolveRunMode({ command: "run", config: "valid" })).toEqual({ mode: "connected" });
    expect(resolveRunMode({ command: "run", connected: true, config: "valid", savedMode: "local" })).toEqual({ mode: "connected" });
  });
  test("a Keychain-held key counts only when the item exists; a missing item is unusable, not 'no account'", async () => {
    const { configFileState } = await import("./manthan-mode");
    expect(configFileState("/x", io({ apiHost: "h", apiKeyStorage: "keychain" }, "sk-1"))).toBe("valid");
    expect(configFileState("/x", io({ apiHost: "h", apiKeyStorage: "keychain" }, null))).toBe("invalid");
    expect(configFileState("/x", io({ apiHost: "h", apiKey: "sk-1" }))).toBe("valid");
  });
});
