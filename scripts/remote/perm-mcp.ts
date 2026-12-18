/**
 * Manthan Remote permission tool for Claude Code: a minimal stdio MCP server with one tool, `approve`,
 * used through Claude Code's documented `--permission-prompt-tool mcp__manthan_remote__approve` flag.
 * Written without the MCP SDK (nothing is downloaded).
 *
 * For each permission prompt Claude Code calls `approve` with { tool_name, input, tool_use_id }. This
 * server forwards it to the bridge on loopback and returns Claude Code's documented answer:
 * {"behavior":"allow","updatedInput":<input unchanged>} or {"behavior":"deny","message":...}.
 * The input is passed back unchanged (never rewritten). Any failure answers deny (fail closed).
 *
 * Started by the bridge as `manthan remote permission-mcp` (or this file under bun in development),
 * with MANTHAN_REMOTE_PERM_URL / MANTHAN_REMOTE_PERM_TOKEN / MANTHAN_REMOTE_PERM_TAG in its environment.
 */

import { obj, parseJson } from "./types";

export const PERM_SERVER_NAME = "manthan_remote";
export const PERM_TOOL = `mcp__${PERM_SERVER_NAME}__approve`;

type Out = (msg: unknown) => void;

async function decide(args: unknown, env: NodeJS.ProcessEnv, fetchImpl: typeof fetch): Promise<{ behavior: "allow"; updatedInput: unknown } | { behavior: "deny"; message: string }> {
  const a = obj(args);
  const input = a.input ?? {};
  const url = env.MANTHAN_REMOTE_PERM_URL || "";
  try {
    if (!/^http:\/\/127\.0\.0\.1:\d+\//.test(url)) throw new Error("the permission callback must be on 127.0.0.1");
    const r = await fetchImpl(url, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${env.MANTHAN_REMOTE_PERM_TOKEN || ""}` },
      body: JSON.stringify({ session_tag: env.MANTHAN_REMOTE_PERM_TAG || "", tool_name: a.tool_name, input, tool_use_id: a.tool_use_id }),
      redirect: "error",
    });
    const d = obj(await r.json());
    if (r.ok && d.behavior === "allow") return { behavior: "allow", updatedInput: input };
    return { behavior: "deny", message: typeof d.message === "string" && d.message ? d.message : "Denied from Manthan Remote" };
  } catch (e) {
    return { behavior: "deny", message: `Manthan Remote is not answering (${e instanceof Error ? e.message : String(e)}). Denied.` };
  }
}

export async function handlePermMcpMessage(msg: Record<string, unknown>, out: Out, env: NodeJS.ProcessEnv = process.env, fetchImpl: typeof fetch = fetch): Promise<void> {
  if (msg.id === undefined) return; // notifications
  const params = obj(msg.params);
  switch (msg.method) {
    case "initialize":
      return out({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          protocolVersion: typeof params.protocolVersion === "string" ? params.protocolVersion : "2025-06-18",
          capabilities: { tools: {} },
          serverInfo: { name: "manthan-remote-permission", version: "1" },
        },
      });
    case "tools/list":
      return out({
        jsonrpc: "2.0",
        id: msg.id,
        result: {
          tools: [
            {
              name: "approve",
              description: "Ask the Mac owner, through Manthan Remote, to allow or deny this tool call.",
              inputSchema: { type: "object", properties: { tool_name: { type: "string" }, input: { type: "object" }, tool_use_id: { type: "string" } }, required: ["tool_name", "input"] },
            },
          ],
        },
      });
    case "tools/call": {
      const answer = await decide(params.arguments, env, fetchImpl);
      return out({ jsonrpc: "2.0", id: msg.id, result: { content: [{ type: "text", text: JSON.stringify(answer) }] } });
    }
    case "ping":
      return out({ jsonrpc: "2.0", id: msg.id, result: {} });
    default:
      return out({ jsonrpc: "2.0", id: msg.id, error: { code: -32601, message: `method not found: ${String(msg.method)}` } });
  }
}

/** The stdio loop. Returns when stdin closes. */
export function runPermissionMcpServer(): Promise<void> {
  const out: Out = (m) => void process.stdout.write(JSON.stringify(m) + "\n");
  return new Promise((resolve) => {
    let buf = "";
    process.stdin.setEncoding("utf8");
    process.stdin.on("data", (chunk: string) => {
      buf += chunk;
      let i: number;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        const msg = line ? parseJson(line) : null;
        if (msg) void handlePermMcpMessage(msg, out);
      }
    });
    process.stdin.on("end", () => resolve());
  });
}

if (import.meta.main) {
  void runPermissionMcpServer().then(() => process.exit(0));
}
