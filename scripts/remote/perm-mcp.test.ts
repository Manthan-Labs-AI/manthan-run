import { afterAll, describe, expect, test } from "bun:test";
import { join } from "node:path";
import { handlePermMcpMessage, PERM_TOOL } from "./perm-mcp";
import { readLines, writeLine } from "./proc";

type Answer = { behavior: string; updatedInput?: unknown; message?: string };
const seen: Array<Record<string, unknown>> = [];
let decision: Record<string, unknown> = { behavior: "allow" };
const callback = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  async fetch(req) {
    if (req.headers.get("authorization") !== "Bearer perm-token") return new Response("no", { status: 401 });
    seen.push((await req.json()) as Record<string, unknown>);
    return Response.json(decision);
  },
});
afterAll(() => callback.stop(true));
const env = { MANTHAN_REMOTE_PERM_URL: `http://127.0.0.1:${callback.port}/perm`, MANTHAN_REMOTE_PERM_TOKEN: "perm-token", MANTHAN_REMOTE_PERM_TAG: "tag1" };

async function ask(args: Record<string, unknown>, e: Record<string, string> = env): Promise<Answer> {
  let out: Record<string, unknown> = {};
  await handlePermMcpMessage({ jsonrpc: "2.0", id: 7, method: "tools/call", params: { name: "approve", arguments: args } }, (m) => (out = m as Record<string, unknown>), e);
  const text = ((out.result as { content: Array<{ text: string }> }).content[0]!).text;
  return JSON.parse(text) as Answer;
}

describe("permission MCP server (documented --permission-prompt-tool contract)", () => {
  test("the tool name Claude Code is given", () => {
    expect(PERM_TOOL).toBe("mcp__manthan_remote__approve");
  });
  test("allow returns the input unchanged; deny carries a message", async () => {
    decision = { behavior: "allow" };
    const input = { file_path: "/tmp/x", content: "y" };
    expect(await ask({ tool_name: "Write", input, tool_use_id: "toolu_1" })).toEqual({ behavior: "allow", updatedInput: input });
    expect(seen.at(-1)).toEqual({ session_tag: "tag1", tool_name: "Write", input, tool_use_id: "toolu_1" });
    decision = { behavior: "deny", message: "no" };
    expect(await ask({ tool_name: "Bash", input: { command: "ls" } })).toEqual({ behavior: "deny", message: "no" });
  });
  test("fails closed: a non-loopback callback, a refused token or no bridge all deny", async () => {
    expect((await ask({ tool_name: "Write", input: {} }, { ...env, MANTHAN_REMOTE_PERM_URL: "http://192.0.2.1:1/perm" })).behavior).toBe("deny");
    expect((await ask({ tool_name: "Write", input: {} }, { ...env, MANTHAN_REMOTE_PERM_TOKEN: "wrong" })).behavior).toBe("deny");
    expect((await ask({ tool_name: "Write", input: {} }, { ...env, MANTHAN_REMOTE_PERM_URL: "http://127.0.0.1:9/perm" })).behavior).toBe("deny");
  });
  test("`manthan remote permission-mcp` speaks MCP over stdio (initialize, tools/list, tools/call)", async () => {
    decision = { behavior: "allow" };
    const proc = Bun.spawn([process.execPath, join(import.meta.dir, "..", "manthan-node.ts"), "remote", "permission-mcp"], {
      env: { PATH: process.env.PATH, HOME: process.env.HOME, ...env },
      stdin: "pipe",
      stdout: "pipe",
      stderr: "ignore",
    });
    const replies: Array<Record<string, unknown>> = [];
    void readLines(proc.stdout as ReadableStream<Uint8Array>, (l) => replies.push(JSON.parse(l) as Record<string, unknown>));
    writeLine(proc, JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18" } }));
    writeLine(proc, JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }));
    writeLine(proc, JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }));
    writeLine(proc, JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "approve", arguments: { tool_name: "Write", input: { a: 1 } } } }));
    for (let i = 0; i < 300 && replies.length < 3; i++) await Bun.sleep(20);
    proc.kill();
    await proc.exited;
    const byId = new Map(replies.map((r) => [r.id, r]));
    expect((byId.get(1)!.result as { serverInfo: { name: string } }).serverInfo.name).toBe("manthan-remote-permission");
    expect((byId.get(2)!.result as { tools: Array<{ name: string }> }).tools.map((t) => t.name)).toEqual(["approve"]);
    const text = (byId.get(3)!.result as { content: Array<{ text: string }> }).content[0]!.text;
    expect(JSON.parse(text)).toEqual({ behavior: "allow", updatedInput: { a: 1 } });
  }, 30_000);
});
