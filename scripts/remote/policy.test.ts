import { describe, expect, test } from "bun:test";
import {
  ALLOWED_METHODS,
  assertLoopbackBind,
  BindRefused,
  checkCall,
  hostHeaderAllowed,
  openCodeRouteAllowed,
  originAllowed,
  refusedRemoteClientArg,
  remoteOptionAllowed,
  tokenEquals,
} from "./policy";

describe("bridge RPC allowlist", () => {
  test("exactly the ten methods of the design plus two read-only change views, nothing that runs a command", () => {
    expect([...ALLOWED_METHODS].sort()).toEqual([
      "machine/info", "project/list", "session/attach", "session/cancel", "session/changes", "session/close", "session/diff",
      "session/list", "session/new", "session/permission_reply", "session/prompt", "session/resume",
    ]);
  });
  test("session/diff takes an entry number only: no path, no negative or fractional entry", () => {
    expect(checkCall("session/diff", { sessionId: "s1" })).toEqual({ ok: true });
    expect(checkCall("session/diff", { sessionId: "s1", entry: 3 })).toEqual({ ok: true });
    expect(checkCall("session/diff", { sessionId: "s1", entry: -1 })).toEqual({ ok: false, error: "bad_entry" });
    expect(checkCall("session/diff", { sessionId: "s1", entry: 1.5 })).toEqual({ ok: false, error: "bad_entry" });
    expect(checkCall("session/diff", { sessionId: "s1", entry: "../x" })).toEqual({ ok: false, error: "bad_entry" });
    expect(checkCall("session/diff", { sessionId: "s1", path: "/etc/passwd" })).toEqual({ ok: false, error: "param_not_allowed:path" });
    expect(checkCall("session/changes", { sessionId: "s1", cwd: "/" })).toEqual({ ok: false, error: "param_not_allowed:cwd" });
  });
  test("allowed methods pass with valid params", () => {
    expect(checkCall("machine/info", undefined)).toEqual({ ok: true });
    expect(checkCall("session/new", { agent: "claude", projectId: "p1" })).toEqual({ ok: true });
    expect(checkCall("session/new", { agent: "opencode", projectId: "p1" })).toEqual({ ok: true });
    expect(checkCall("session/prompt", { sessionId: "s1", text: "hi" })).toEqual({ ok: true });
    expect(checkCall("session/attach", { sessionId: "s1", sinceSeq: 4 })).toEqual({ ok: true });
    expect(checkCall("session/permission_reply", { sessionId: "s1", requestId: "r", optionId: "allow_once" })).toEqual({ ok: true });
  });
  test("shell, terminal, exec, fs, mode, MCP, provider and unknown methods are refused", () => {
    for (const m of ["session/shell", "shell", "exec", "terminal/create", "terminal/output", "fs/read_text_file", "fs/write_text_file", "session/set_mode", "session/set_model", "session/command", "mcp/add", "provider/set", "opencode/raw", "", null, 42, undefined])
      expect(checkCall(m, { sessionId: "s1" })).toEqual({ ok: false, error: "method_not_allowed" });
  });
  test("path, command, env, mode and model parameters are refused on every method", () => {
    for (const k of ["path", "cwd", "dir", "directory", "file", "command", "cmd", "shell", "exec", "env", "args", "argv", "mode", "permissionMode", "model", "provider", "mcpServers"])
      expect(checkCall("session/new", { agent: "claude", projectId: "p1", [k]: "/etc" })).toEqual({ ok: false, error: `param_not_allowed:${k}` });
  });
  test("bad agent, missing session, empty or huge prompt, bad sinceSeq are refused", () => {
    expect(checkCall("session/new", { agent: "bash", projectId: "p1" }).ok).toBe(false);
    expect(checkCall("session/new", { agent: "claude" }).ok).toBe(false);
    expect(checkCall("session/prompt", { text: "x" }).ok).toBe(false);
    expect(checkCall("session/prompt", { sessionId: "s1", text: "" }).ok).toBe(false);
    expect(checkCall("session/prompt", { sessionId: "s1", text: "x".repeat(32_001) }).ok).toBe(false);
    expect(checkCall("session/attach", { sessionId: "s1", sinceSeq: -1 }).ok).toBe(false);
    expect(checkCall("session/list", [1, 2]).ok).toBe(false);
  });
  test("remote clients cannot pick 'always' options", () => {
    expect(remoteOptionAllowed("allow_once")).toBe(true);
    expect(remoteOptionAllowed("reject_once")).toBe(true);
    expect(remoteOptionAllowed("allow_always")).toBe(false);
    expect(remoteOptionAllowed("reject_always")).toBe(false);
    expect(remoteOptionAllowed(undefined)).toBe(false);
  });
  test("token comparison", () => {
    expect(tokenEquals("abc", "abc")).toBe(true);
    expect(tokenEquals("abc", "abd")).toBe(false);
    expect(tokenEquals("abc", "abcd")).toBe(false);
    expect(tokenEquals("", "")).toBe(false);
    expect(tokenEquals(undefined, "abc")).toBe(false);
  });
});

describe("loopback only", () => {
  test("only 127.0.0.1 may be bound", () => {
    expect(() => assertLoopbackBind("127.0.0.1")).not.toThrow();
    for (const h of ["0.0.0.0", "::", "::1", "localhost", "192.0.2.10", "198.51.100.1", "", "example.com"]) expect(() => assertLoopbackBind(h)).toThrow(BindRefused);
  });
  test("Host header must be loopback (DNS rebinding guard)", () => {
    expect(hostHeaderAllowed("127.0.0.1:4000")).toBe(true);
    expect(hostHeaderAllowed("localhost:4000")).toBe(true);
    expect(hostHeaderAllowed("attacker.example")).toBe(false);
    expect(hostHeaderAllowed("127.0.0.1.attacker.example:4000")).toBe(false);
    expect(hostHeaderAllowed(null)).toBe(false);
  });
  test("WebSocket Origin must be the page's own (cross-site guard)", () => {
    expect(originAllowed(null, 4000)).toBe(true);
    expect(originAllowed("http://127.0.0.1:4000", 4000)).toBe(true);
    expect(originAllowed("http://localhost:4000", 4000)).toBe(true);
    expect(originAllowed("http://127.0.0.1:4001", 4000)).toBe(false);
    expect(originAllowed("https://evil.example", 4000)).toBe(false);
    expect(originAllowed("null", 4000)).toBe(false);
  });
});

describe("OpenCode server route allowlist", () => {
  test("only the proxied routes are allowed", () => {
    expect(openCodeRouteAllowed("GET", "/api/session")).toBe(true);
    expect(openCodeRouteAllowed("POST", "/api/session")).toBe(true);
    expect(openCodeRouteAllowed("GET", "/api/session/ses_abc")).toBe(true);
    expect(openCodeRouteAllowed("POST", "/api/session/ses_abc/prompt")).toBe(true);
    expect(openCodeRouteAllowed("POST", "/api/session/ses_abc/interrupt")).toBe(true);
    expect(openCodeRouteAllowed("GET", "/api/session/ses_abc/permission")).toBe(true);
    expect(openCodeRouteAllowed("POST", "/api/session/ses_abc/permission/per_x/reply")).toBe(true);
    expect(openCodeRouteAllowed("GET", "/api/event")).toBe(true);
  });
  test("shell, command, synthetic, move, pairing, machine, terminal, saved permissions and traversal are refused", () => {
    for (const [m, p] of [
      ["POST", "/api/session/ses_abc/shell"], ["POST", "/api/session/ses_abc/command"], ["POST", "/api/session/ses_abc/synthetic"],
      ["POST", "/api/session/ses_abc/move"], ["POST", "/api/shell"], ["GET", "/api/shell"], ["POST", "/api/pair"],
      ["POST", "/auth/connect/abc"], ["POST", "/api/experimental/machine"], ["POST", "/api/experimental/session/ses_abc/terminal"],
      ["PATCH", "/api/permission/saved/x"], ["DELETE", "/api/permission/saved/x"], ["PUT", "/api/session/ses_abc/environment"],
      ["DELETE", "/api/session/ses_abc"], ["POST", "/api/session/ses_abc/../../shell"], ["POST", "/api/session/ses_abc/prompt/../shell"],
      ["POST", "/api/session//ses_abc/prompt"], ["GET", "/api/session/ses_abc/prompt"],
    ] as const) expect(openCodeRouteAllowed(m, p)).toBe(false);
  });
});

describe("launch --remote client flags", () => {
  test("Claude Code: bypass, permission mode, settings and prompt tool overrides are refused", () => {
    for (const a of ["--dangerously-skip-permissions", "--allow-dangerously-skip-permissions", "--permission-mode", "--permission-mode=bypassPermissions", "--settings", "--permission-prompt-tool"])
      expect(refusedRemoteClientArg("claude", ["--resume", a])).toBe(a);
    expect(refusedRemoteClientArg("claude", ["--resume", "abc", "--verbose"])).toBeNull();
  });
  test("OpenCode: auto-approve, private or other server are refused", () => {
    for (const a of ["--auto", "--standalone", "--server", "--server=http://example.com"]) expect(refusedRemoteClientArg("opencode", [a])).toBe(a);
    expect(refusedRemoteClientArg("opencode", ["--continue"])).toBeNull();
  });
});
