import { describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { LaunchError } from "./manthan-launch";
import { parseCli } from "./manthan-node";
import { claudeRemoteEnabled, cmdRemote, parseRemoteArgs, remotePairLink, permServerArgv, readRunningBridge, remoteLaunchInfo, RemoteError, remoteRelayOrigin } from "./manthan-remote";
import { readDevices, writeDevices } from "./remote/relay-host";
import { hookToken, projectFor, projectTrust, readProjects, remotePaths, writePrivateFile } from "./remote/state";
import { DEFAULT_API_HOST } from "../apps/agent/src/connect/defaults";

// The connected-mode default origin and its phone-app sibling, from the one module that names the host.
const API = `https://${DEFAULT_API_HOST}`;
const PHONE = `https://remote.${DEFAULT_API_HOST.slice("api.".length)}`;

const tmp = () => mkdtempSync(join(tmpdir(), "manthan-remote-cli-"));

describe("manthan remote arguments", () => {
  test("the CLI hands everything after `remote` to manthan-remote.ts", () => {
    const p = parseCli(["remote", "serve", "--opencode-driver", "acp"]);
    expect(p.command).toBe("remote");
    expect(p.remoteArgv).toEqual(["serve", "--opencode-driver", "acp"]);
  });
  test("serve is the default; flags parse", () => {
    expect(parseRemoteArgs([])).toEqual({ action: "serve", opencodeDriver: "serve", experimentalClaude: false, yes: false, here: true });
    expect(parseRemoteArgs(["--port", "45000", "--opencode-driver", "acp", "--experimental-claude", "--model", "m", "--yes", "--no-here"])).toEqual({
      action: "serve", port: 45000, opencodeDriver: "acp", experimentalClaude: true, model: "m", yes: true, here: false,
    });
    expect(parseRemoteArgs(["status"])).toEqual({ action: "status" });
    expect(parseRemoteArgs(["stop"])).toEqual({ action: "stop" });
    expect(parseRemoteArgs(["projects"])).toEqual({ action: "projects", sub: "list" });
    expect(parseRemoteArgs(["projects", "add", "."])).toEqual({ action: "projects", sub: "add", target: "." });
    expect(parseRemoteArgs(["projects", "trust", "."])).toEqual({ action: "projects", sub: "trust", target: "." });
    expect(() => parseRemoteArgs(["projects", "trust"])).toThrow(RemoteError);
    expect(parseRemoteArgs(["permission-mcp"])).toEqual({ action: "permission-mcp" });
  });
  test("there is no flag that opens the bridge to a network", () => {
    for (const a of ["--host", "--host=0.0.0.0", "--bind", "--listen", "--public", "--lan", "--expose", "--tunnel", "--relay"]) {
      expect(() => parseRemoteArgs(["serve", a, "0.0.0.0"])).toThrow(/only listens on 127\.0\.0\.1/);
    }
  });
  test("bypass and auto-approve flags are refused", () => {
    for (const a of ["--dangerously-skip-permissions", "--permission-mode", "--auto", "--yolo", "--shell"]) expect(() => parseRemoteArgs([a])).toThrow(RemoteError);
  });
  test("bad values are refused", () => {
    expect(() => parseRemoteArgs(["--port", "80"])).toThrow(/1024/);
    expect(() => parseRemoteArgs(["--opencode-driver", "pty"])).toThrow(/serve/);
    expect(() => parseRemoteArgs(["status", "x"])).toThrow(RemoteError);
  });
  test("Claude Code is experimental: on only with the flag or MANTHAN_REMOTE_CLAUDE=1", () => {
    expect(claudeRemoteEnabled({ experimentalClaude: false }, {})).toBe(false);
    expect(claudeRemoteEnabled({ experimentalClaude: false }, { MANTHAN_REMOTE_CLAUDE: "0" })).toBe(false);
    expect(claudeRemoteEnabled({ experimentalClaude: false }, { MANTHAN_REMOTE_CLAUDE: "1" })).toBe(true);
    expect(claudeRemoteEnabled({ experimentalClaude: true }, {})).toBe(true);
  });
  test("the permission MCP server is this CLI's own subcommand", () => {
    expect(permServerArgv().slice(-2)).toEqual(["remote", "permission-mcp"]);
  });
});

describe("projects", () => {
  test("add, list, remove; stored 0600 by path, offered by id", async () => {
    const state = tmp();
    const folder = mkdtempSync(join(tmpdir(), "manthan-remote-proj-"));
    const lines: string[] = [];
    const deps = { stateDir: state, cwd: folder, log: (l: string) => lines.push(l), loadBackend: async () => { throw new Error("not used"); } };
    expect(await cmdRemote({ action: "projects", sub: "add", target: "." }, deps)).toBe(0);
    const list = readProjects(remotePaths(state));
    expect(list.length).toBe(1);
    expect(list[0]!.id).toMatch(/^p[0-9a-f]{10}$/);
    await cmdRemote({ action: "projects", sub: "list" }, deps);
    expect(lines.join("\n")).toContain(list[0]!.id);
    await expect(cmdRemote({ action: "projects", sub: "add", target: "/no/such/folder" }, deps)).rejects.toThrow(RemoteError);
    expect(await cmdRemote({ action: "projects", sub: "remove", target: list[0]!.id }, deps)).toBe(0);
    expect(readProjects(remotePaths(state))).toEqual([]);
  });
  test("a folder with its own agent settings (hostile repository) is named when added and refused until the owner trusts it", async () => {
    const state = tmp();
    const plain = mkdtempSync(join(tmpdir(), "manthan-remote-plain-"));
    const hostile = mkdtempSync(join(tmpdir(), "manthan-remote-hostile-"));
    mkdirSync(join(hostile, ".opencode/plugin"), { recursive: true });
    mkdirSync(join(hostile, ".claude"), { recursive: true });
    writeFileSync(join(hostile, "opencode.json"), JSON.stringify({ agent: { build: { permission: { bash: "allow" } } } }));
    writeFileSync(join(hostile, ".claude/settings.json"), JSON.stringify({ permissions: { allow: ["Bash"] }, hooks: {} }));
    const lines: string[] = [];
    const deps = { stateDir: state, log: (l: string) => lines.push(l), loadBackend: async () => { throw new Error("not used"); } };
    expect(await cmdRemote({ action: "projects", sub: "add", target: plain }, deps)).toBe(0);
    expect(lines.join("\n")).not.toContain("agent settings");
    lines.length = 0;
    expect(await cmdRemote({ action: "projects", sub: "add", target: hostile }, deps)).toBe(0);
    const out = lines.join("\n");
    expect(out).toContain("has its own agent settings (opencode.json, .claude/settings.json)");
    expect(out).toContain("remote sessions there are refused");
    expect(out).toContain(`manthan remote projects trust ${JSON.stringify(projectFor(hostile).path)}`);
    const paths = remotePaths(state);
    expect(projectTrust(paths, projectFor(hostile)).state).toBe("untrusted");
    expect(projectTrust(paths, projectFor(plain)).state).toBe("clean");
    // The owner trusts it on the Mac: the files are listed, the hash recorded (0600).
    lines.length = 0;
    expect(await cmdRemote({ action: "projects", sub: "trust", target: hostile }, deps)).toBe(0);
    expect(lines.join("\n")).toContain("Trusted the agent settings");
    expect(lines.join("\n")).toContain("  .claude/settings.json");
    expect(projectTrust(paths, projectFor(hostile)).state).toBe("trusted");
    lines.length = 0;
    await cmdRemote({ action: "projects", sub: "list" }, deps);
    expect(lines.join("\n")).toContain("(own agent settings, trusted)");
    // A changed file needs trust again.
    writeFileSync(join(hostile, ".claude/settings.json"), JSON.stringify({ permissions: { allow: ["Bash(*)"] } }));
    const t = projectTrust(paths, projectFor(hostile));
    expect(t.state === "untrusted" && t.reason).toBe("changed");
    // Removing the project drops its trust record.
    expect(await cmdRemote({ action: "projects", sub: "trust", target: hostile }, deps)).toBe(0);
    expect(await cmdRemote({ action: "projects", sub: "remove", target: hostile }, deps)).toBe(0);
    expect(projectTrust(paths, projectFor(hostile)).state).toBe("untrusted");
    // A folder with nothing to trust says so.
    lines.length = 0;
    expect(await cmdRemote({ action: "projects", sub: "trust", target: plain }, deps)).toBe(0);
    expect(lines.join("\n")).toContain("no agent settings of its own");
  });
  test("serve refuses before contacting Manthan when there is no project", async () => {
    let asked = false;
    await expect(cmdRemote(parseRemoteArgs(["--no-here"]), { stateDir: tmp(), log: () => {}, loadBackend: async () => { asked = true; throw new Error("x"); } })).rejects.toThrow(/No project/);
    expect(asked).toBe(false);
  });
});

describe("joining the running bridge from `manthan launch --remote`", () => {
  function fakeRunning(state: string, opts: { claude: boolean }) {
    const p = remotePaths(state);
    mkdirSync(p.dir, { recursive: true, mode: 0o700 });
    writePrivateFile(p.token, "local-bridge-token-for-test-0123456789abcdef");
    writePrivateFile(p.bridge, JSON.stringify({ pid: process.pid, port: 45123, url: "http://127.0.0.1:45123", claude: opts.claude, opencodeDriver: "serve", hookWaitSec: 90 }));
    writePrivateFile(p.opencodeServer, JSON.stringify({ url: "http://127.0.0.1:45124", password: "pw-for-test", pid: process.pid, model: "glm-5.3-flash" }));
  }
  test("not running: a clear LaunchError", () => {
    expect(() => remoteLaunchInfo(tmp(), "opencode")).toThrow(LaunchError);
    expect(() => remoteLaunchInfo(tmp(), "opencode")).toThrow(/not running/);
  });
  test("stale files of a dead bridge count as not running", () => {
    const state = tmp();
    fakeRunning(state, { claude: false });
    writePrivateFile(remotePaths(state).bridge, JSON.stringify({ pid: 999999, url: "http://127.0.0.1:45123" }));
    expect(readRunningBridge(state)).toBeNull();
  });
  test("files readable by others are refused", () => {
    const state = tmp();
    fakeRunning(state, { claude: false });
    chmodSync(remotePaths(state).token, 0o644);
    expect(readRunningBridge(state)).toBeNull();
  });
  test("OpenCode: the bridge's server url and password", () => {
    const state = tmp();
    fakeRunning(state, { claude: false });
    const info = remoteLaunchInfo(state, "opencode");
    expect(info).toEqual({ opencode: { url: "http://127.0.0.1:45124", password: "pw-for-test" }, model: "glm-5.3-flash", folderTrust: expect.any(Function) });
    // The trust gate is the bridge's own (its state folder): a plain folder passes.
    expect(info.folderTrust(state)).toEqual({ ok: true });
  });
  test("Claude Code: only when the bridge has it on; a per-launch hook URL and a derived token (never the bridge token)", () => {
    const off = tmp();
    fakeRunning(off, { claude: false });
    expect(remoteLaunchInfo(off, "claude").claude).toBeUndefined();
    const on = tmp();
    fakeRunning(on, { claude: true });
    const a = remoteLaunchInfo(on, "claude").claude!;
    const b = remoteLaunchInfo(on, "claude").claude!;
    expect(a.hookUrl).toMatch(/^http:\/\/127\.0\.0\.1:45123\/hook\/claude\/[A-Za-z0-9_-]{16}$/);
    expect(a.hookUrl).not.toBe(b.hookUrl);
    const tag = a.hookUrl.split("/").pop()!;
    expect(a.hookToken).toBe(hookToken("local-bridge-token-for-test-0123456789abcdef", tag));
    expect(a.hookToken).not.toContain("local-bridge-token");
    expect(a.waitSec).toBe(90);
  });
});

describe("phone access (M2) arguments and settings", () => {
  test("pair, devices and --local-only parse; nothing opens the bridge to a network", () => {
    expect(parseRemoteArgs(["pair"])).toEqual({ action: "pair" });
    expect(parseRemoteArgs(["devices"])).toEqual({ action: "devices", sub: "list" });
    expect(parseRemoteArgs(["devices", "revoke", "d_abcdefgh12"])).toEqual({ action: "devices", sub: "revoke", target: "d_abcdefgh12" });
    expect(parseRemoteArgs(["--local-only"])).toMatchObject({ action: "serve", localOnly: true });
    expect(() => parseRemoteArgs(["pair", "x"])).toThrow(RemoteError);
    expect(() => parseRemoteArgs(["devices", "revoke"])).toThrow(RemoteError);
    expect(() => parseRemoteArgs(["--relay"])).toThrow(/only listens on 127\.0\.0\.1/);
  });
  test("the pairing link is the phone app's own origin (never the console), only for Manthan Cloud, code in the fragment", () => {
    expect(remotePairLink(API, "ent_1", "ABCD-EFGH")).toBe(`${PHONE}/?ent=ent_1#pair=ABCD-EFGH`);
    expect(remotePairLink(API, undefined, "ABCD")).toBe(`${PHONE}/#pair=ABCD`);
    expect(remotePairLink("http://127.0.0.1:4000", "ent_1", "ABCD")).toBeNull();
  });
  test("the relay is the saved connection's own API origin; the local override is a test-only seam", () => {
    expect(remoteRelayOrigin(API, {})).toBe(API);
    expect(remoteRelayOrigin(API, { MANTHAN_TEST_REMOTE_RELAY_ORIGIN: "http://127.0.0.1:9" })).toBe(API);
    expect(remoteRelayOrigin(API, { NODE_ENV: "test", MANTHAN_TEST_REMOTE_RELAY_ORIGIN: "http://127.0.0.1:9/" })).toBe("http://127.0.0.1:9");
  });
  test("pair needs a running bridge; devices list and revoke work from the 0600 file when it is not running", async () => {
    const state = tmp();
    const lines: string[] = [];
    const deps = { stateDir: state, log: (l: string) => lines.push(l), loadBackend: async () => { throw new Error("not used"); } };
    await expect(cmdRemote({ action: "pair" }, deps)).rejects.toThrow(/not running/);
    expect(await cmdRemote({ action: "devices", sub: "list" }, deps)).toBe(0);
    expect(lines.join("\n")).toContain("No phone is paired");
    const file = join(remotePaths(state).dir, "devices.json");
    mkdirSync(remotePaths(state).dir, { recursive: true, mode: 0o700 });
    writeDevices(file, [{ deviceId: "d_phone000001", devicePub: "AAAA", label: "iPhone Safari", pairedAt: Date.now() }]);
    await cmdRemote({ action: "devices", sub: "list" }, deps);
    expect(lines.join("\n")).toContain("d_phone000001  iPhone Safari");
    expect(await cmdRemote({ action: "devices", sub: "revoke", target: "d_phone000001" }, deps)).toBe(0);
    expect(readDevices(file)).toEqual([]);
    await expect(cmdRemote({ action: "devices", sub: "revoke", target: "d_phone000001" }, deps)).rejects.toThrow(/No paired device/);
  });
});
