import { afterEach, describe, expect, test } from "bun:test";
import {
  abortSglangRequest,
  abortSglangStopAll,
  attachSglangRequestRid,
  cancelSglangJob,
  sglangAbortAllOnCancel,
  sglangAbortEnabled,
  sglangRidForJob,
} from "./sglang-abort";

const prevFetch = globalThis.fetch;
const prevAbort = process.env.SGLANG_ABORT_ON_CANCEL;
const prevAbortAll = process.env.SGLANG_ABORT_ALL_ON_CANCEL;

afterEach(() => {
  globalThis.fetch = prevFetch;
  if (prevAbort === undefined) delete process.env.SGLANG_ABORT_ON_CANCEL;
  else process.env.SGLANG_ABORT_ON_CANCEL = prevAbort;
  if (prevAbortAll === undefined) delete process.env.SGLANG_ABORT_ALL_ON_CANCEL;
  else process.env.SGLANG_ABORT_ALL_ON_CANCEL = prevAbortAll;
});

describe("sglang-abort", () => {
  test("sglangRidForJob uses job id", () => {
    expect(sglangRidForJob("job-abc")).toBe("job-abc");
  });

  test("attachSglangRequestRid sets rid on body", () => {
    const body: Record<string, unknown> = { model: "m" };
    attachSglangRequestRid(body, "jid-1");
    expect(body.rid).toBe("jid-1");
  });

  test("abortSglangRequest posts rid", async () => {
    let seen: { url: string; body: string } | undefined;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      seen = {
        url: String(input),
        body: String(init?.body ?? ""),
      };
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;

    const result = await abortSglangRequest("http://127.0.0.1:8080", "rid-xyz");
    expect(result.ok).toBe(true);
    expect(seen?.url).toBe("http://127.0.0.1:8080/abort_request");
    expect(JSON.parse(seen?.body ?? "{}")).toEqual({ rid: "rid-xyz" });
  });

  test("abortSglangRequest no-op when disabled", async () => {
    process.env.SGLANG_ABORT_ON_CANCEL = "0";
    let called = false;
    globalThis.fetch = (async () => {
      called = true;
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;
    expect(sglangAbortEnabled()).toBe(false);
    const result = await abortSglangRequest("http://127.0.0.1:8080", "rid-xyz");
    expect(result.ok).toBe(false);
    expect(called).toBe(false);
  });

  test("cancelSglangJob aborts rid then abort_all", async () => {
    process.env.SGLANG_ABORT_ON_CANCEL = "1";
    process.env.SGLANG_ABORT_ALL_ON_CANCEL = "1";
    const calls: { url: string; body: string }[] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), body: String(init?.body ?? "") });
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;

    const result = await cancelSglangJob("http://127.0.0.1:8080", "rid-1");
    expect(result.ridOk).toBe(true);
    expect(result.allOk).toBe(true);
    expect(calls[0]?.url).toBe("http://127.0.0.1:8080/abort_request");
    expect(JSON.parse(calls[0]?.body ?? "{}")).toEqual({ rid: "rid-1" });
    // stop_all first, then abort_all fallback only if stop_all fails — stop_all ok ends it
    expect(calls.some((c) => c.url.endsWith("/stop_all"))).toBe(true);
    expect(sglangAbortAllOnCancel()).toBe(true);
  });

  test("abortSglangStopAll falls back to abort_all", async () => {
    const calls: { url: string; body: string }[] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, body: String(init?.body ?? "") });
      if (url.endsWith("/stop_all")) {
        return new Response("nope", { status: 404 });
      }
      return new Response("{}", { status: 200 });
    }) as unknown as typeof fetch;

    expect(await abortSglangStopAll("http://127.0.0.1:8080")).toBe(true);
    expect(calls.map((c) => c.url)).toEqual([
      "http://127.0.0.1:8080/stop_all",
      "http://127.0.0.1:8080/abort_request",
    ]);
    expect(JSON.parse(calls[1]?.body ?? "{}")).toEqual({ abort_all: true });
  });
});
