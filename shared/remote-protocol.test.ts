import { describe, expect, test } from "bun:test";
import { ALLOWED_METHODS } from "../scripts/remote/policy";
import { parseServerFrame, REMOTE_METHODS, RemoteClient, type RemoteTransport, type RpcRequest } from "./remote-protocol";

/** A transport the test drives by hand. */
function fake() {
  const sent: RpcRequest[] = [];
  let h: Parameters<RemoteTransport["connect"]>[0] | null = null;
  const t: RemoteTransport = { connect: (x) => void (h = x), send: (r) => void sent.push(r), close: () => {} };
  return { t, sent, push: (f: unknown) => h!.onFrame(f), drop: (text: string) => h!.onClose({ text, retry: true }) };
}

describe("protocol", () => {
  test("the typed method list is exactly the bridge's allow-list", () => {
    expect([...REMOTE_METHODS].map(String).sort()).toEqual([...ALLOWED_METHODS].sort());
  });
  test("frames are validated; unknown shapes are dropped", () => {
    expect(parseServerFrame({ type: "auth_ok" })).toEqual({ type: "auth_ok" });
    expect(parseServerFrame({ type: "event", sessionId: "s1", seq: 1, event: { kind: "message_chunk", text: "x" } })?.type).toBe("event");
    expect(parseServerFrame({ type: "event", sessionId: "s1", seq: "1", event: {} })).toBeNull();
    expect(parseServerFrame({ type: "session", session: {} })).toBeNull();
    expect(parseServerFrame({ id: 3, result: { a: 1 } })).toEqual({ type: "reply", id: 3, result: { a: 1 }, error: undefined });
    expect(parseServerFrame("nope")).toBeNull();
    expect(parseServerFrame({ id: {}, result: 1 })).toBeNull();
  });
  test("client: typed calls, errors, duplicate events dropped, reconnect catch-up asks only for unseen events", async () => {
    const f = fake();
    const events: number[] = [];
    let ready = 0;
    const c = new RemoteClient(f.t, { onReady: () => ready++, onEvent: (_s, r) => events.push(r.seq) });
    c.start();
    f.push({ type: "auth_ok" });
    expect(ready).toBe(1);
    const info = c.call("machine/info");
    f.push({ id: f.sent[0]!.id, result: { model: "m" } });
    expect((await info).model).toBe("m");
    const bad = c.call("session/new", { agent: "opencode", projectId: "x" });
    f.push({ id: f.sent[1]!.id, error: "unknown_project" });
    await expect(bad).rejects.toThrow("unknown_project");
    for (const seq of [1, 2, 2, 1, 3]) f.push({ type: "event", sessionId: "s1", seq, event: { kind: "message_chunk", text: "." } });
    expect(events).toEqual([1, 2, 3]);
    // drop: pending calls fail; after reconnect sync asks from seq 3
    const lost = c.call("session/list");
    f.drop("reconnecting");
    await expect(lost).rejects.toThrow("reconnecting");
    f.push({ type: "auth_ok" });
    const sync = c.sync();
    await Promise.resolve();
    f.push({ id: f.sent[f.sent.length - 1]!.id, result: [{ sessionId: "s1", pendingPermissions: [], created: 0 }] });
    await new Promise((r) => setTimeout(r, 0));
    const attach = f.sent[f.sent.length - 1]!;
    expect(attach.method).toBe("session/attach");
    expect(attach.params).toEqual({ sessionId: "s1", sinceSeq: 3 });
    f.push({ id: attach.id, result: { events: [{ seq: 3, at: 0, event: { kind: "message_chunk", text: "." } }, { seq: 4, at: 0, event: { kind: "turn_end", stopReason: "end_turn" } }] } });
    await sync;
    expect(events).toEqual([1, 2, 3, 4]);
  });
});
