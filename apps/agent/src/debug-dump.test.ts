import { describe, expect, test } from "bun:test";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import {
  appendManthanDebugAnthropicFrame,
  appendManthanDebugEvent,
  bindManthanDebugJob,
  captureSlotCacheInventory,
  classifySlotCacheFilename,
  manthanDebugDir,
  openManthanDebugSession,
  pinManthanDebugDir,
  recordClassifierDebugSummary,
  recordMainAfterClassifierDebugSummary,
  unbindManthanDebugJob,
  writeManthanDebugArtifact,
  writeManthanDebugRequest,
} from "./debug-dump";

describe("manthan debug dump", () => {
  test("stays off without the flag", () => {
    const dir = mkdtempSync(path.join(tmpdir(), "manthan-debug-off-"));
    try {
      expect(manthanDebugDir({ MANTHAN_DEBUG: "" }, dir)).toBeNull();
      expect(
        writeManthanDebugRequest("{}", { jobId: "job-1" }, {}, dir),
      ).toBeNull();
      expect(openManthanDebugSession("job-1", {}, dir)).toBeNull();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("writes request, raw sse, final, and parsed under the job id", () => {
    const start = mkdtempSync(path.join(tmpdir(), "manthan-debug-on-"));
    const payload = JSON.stringify({
      messages: [{ role: "tool", content: "/workspace/manthan-test" }],
    });
    try {
      const env: NodeJS.ProcessEnv = { MANTHAN_DEBUG: "1" };
      const pinned = pinManthanDebugDir(env, start);
      const session = openManthanDebugSession("01a10c87-e577", env, "/unused");
      expect(session).toBeTruthy();
      expect(session!.dir).toBe(path.join(pinned!, "01a10c87-e577"));
      session!.writeRequest(payload);
      session!.appendRawSseLine('data: {"choices":[{"delta":{"content":"hi"}}]}');
      session!.appendRawSseLine("data: [DONE]");
      session!.writeFinalResponse({
        content: "hi",
        reasoning_content: "",
        tool_calls: [],
        finish_reason: "stop",
        usage: null,
      });
      session!.writeParsedResponse({
        content: "hi",
        tool_calls: [],
        finish_reason: "stop",
      });
      appendManthanDebugAnthropicFrame(
        "01a10c87-e577",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        env,
        "/unused",
      );
      const dir = session!.dir;
      expect(readFileSync(path.join(dir, "request.json"), "utf8")).toBe(payload);
      const runtime = JSON.parse(
        readFileSync(path.join(dir, "runtime.json"), "utf8"),
      );
      expect(runtime.llamaCpp).toEqual({
        release: "v0.5.0",
        build: "b11146-slotckpt1",
        commit: "7fe450e",
        upstreamBuild: "b11146",
        patch: "b11146-slot-checkpoint-persist",
      });
      const sse = readFileSync(path.join(dir, "raw-sse.jsonl"), "utf8");
      expect(sse).toContain('data: {"choices":[{"delta":{"content":"hi"}}]}');
      expect(sse).toContain("data: [DONE]");
      const finalBody = JSON.parse(
        readFileSync(path.join(dir, "final-response.json"), "utf8"),
      );
      expect(finalBody.finish_reason).toBe("stop");
      expect(finalBody.tool_calls).toEqual([]);
      const parsed = JSON.parse(
        readFileSync(path.join(dir, "parsed-response.json"), "utf8"),
      );
      expect(parsed.content).toBe("hi");
      const anthropic = readFileSync(
        path.join(dir, "anthropic-response.jsonl"),
        "utf8",
      );
      expect(JSON.parse(anthropic).frame).toContain("message_stop");
    } finally {
      rmSync(start, { recursive: true, force: true });
    }
  });

  test("reuses in-progress job dir before request.json is written", () => {
    const start = mkdtempSync(path.join(tmpdir(), "manthan-debug-reuse-"));
    try {
      const env: NodeJS.ProcessEnv = { MANTHAN_DEBUG: "1" };
      pinManthanDebugDir(env, start);
      const early = openManthanDebugSession("job-reuse", env, "/unused");
      early!.appendEvent({ event: "slot_save_requested", filename: "main-slot-0.bin" });
      const later = openManthanDebugSession("job-reuse", env, "/unused");
      expect(later!.dir).toBe(early!.dir);
      later!.writeRequest("{}");
      expect(existsSync(path.join(later!.dir, "events.jsonl"))).toBe(true);
      expect(existsSync(path.join(later!.dir, "request.json"))).toBe(true);
    } finally {
      rmSync(start, { recursive: true, force: true });
    }
  });

  test("classifies slot-cache filenames and inventories metadata only", () => {
    expect(classifySlotCacheFilename("main-slot-0.bin")).toBe("main-slot");
    expect(classifySlotCacheFilename("shared-prefix-abc-deadbeef.bin")).toBe(
      "shared-prefix",
    );
    expect(classifySlotCacheFilename("notes.txt")).toBe("other");

    const cache = mkdtempSync(path.join(tmpdir(), "slot-cache-inv-"));
    const start = mkdtempSync(path.join(tmpdir(), "manthan-debug-inv-"));
    try {
      writeFileSync(path.join(cache, "main-slot-0.bin"), "x".repeat(12));
      writeFileSync(path.join(cache, "shared-prefix-a-b.bin"), "yy");
      const env: NodeJS.ProcessEnv = {
        MANTHAN_DEBUG: "1",
        LLAMA_SLOT_SAVE_PATH: cache,
      };
      pinManthanDebugDir(env, start);
      const inv = captureSlotCacheInventory(env);
      expect(inv.exists).toBe(true);
      expect(inv.files).toHaveLength(2);
      expect(inv.files[0]).toMatchObject({
        filename: "main-slot-0.bin",
        size: 12,
        type: "main-slot",
      });
      expect(inv.files[0]!.mtime).toBeTruthy();
      expect(inv.files[1]!.type).toBe("shared-prefix");
    } finally {
      rmSync(cache, { recursive: true, force: true });
      rmSync(start, { recursive: true, force: true });
    }
  });

  test("binds job context for slot events and writes classifier summary", () => {
    const start = mkdtempSync(path.join(tmpdir(), "manthan-debug-sum-"));
    try {
      const env: NodeJS.ProcessEnv = { MANTHAN_DEBUG: "1" };
      const pinned = pinManthanDebugDir(env, start);
      bindManthanDebugJob("c1");
      appendManthanDebugEvent(
        { event: "slot_save_integrity_failure", expected_path: "/tmp/x" },
        undefined,
        env,
        "/unused",
      );
      writeManthanDebugArtifact(
        "classifier-slot-plan.json",
        { request_id: "c1", preserve_main: true },
        { jobId: "c1" },
        env,
        "/unused",
      );
      unbindManthanDebugJob("c1");

      const events = readFileSync(
        path.join(pinned!, "c1", "events.jsonl"),
        "utf8",
      );
      expect(events).toContain("slot_save_integrity_failure");
      expect(
        JSON.parse(
          readFileSync(
            path.join(pinned!, "c1", "classifier-slot-plan.json"),
            "utf8",
          ),
        ).preserve_main,
      ).toBe(true);

      recordClassifierDebugSummary(
        {
          job_id: "c1",
          session_id: "s/aux",
          cold_warm: "cold",
          shared_prefix_restored: false,
          shared_prefix_restored_tokens: 0,
          save_success: true,
          ttft_ms: 12000,
          cache_n: 0,
          preserve_main: true,
          main_restore_success: true,
        },
        env,
        "/unused",
      );
      recordClassifierDebugSummary(
        {
          job_id: "c2",
          session_id: "s/aux",
          cold_warm: "warm",
          shared_prefix_restored: true,
          shared_prefix_restored_tokens: 28000,
          save_success: true,
          ttft_ms: 900,
          cache_n: 28000,
          preserve_main: true,
          main_restore_success: true,
        },
        env,
        "/unused",
      );
      recordMainAfterClassifierDebugSummary(
        {
          job_id: "main1",
          session_id: "s",
          restore_success: null,
          cache_n: 40000,
          reuse_pct: 85,
          prompt_tokens: 47000,
          fresh_tokens: 7000,
          owner_kind: "main",
        },
        env,
        "/unused",
      );
      const summary = JSON.parse(
        readFileSync(path.join(pinned!, "classifier-kv-summary.json"), "utf8"),
      );
      expect(summary.classifiers).toHaveLength(2);
      expect(summary.classifiers[0].cold_warm).toBe("cold");
      expect(summary.classifiers[1].shared_prefix_restored).toBe(true);
      expect(summary.main_after_classifier.restore_success).toBe(true);
      expect(summary.main_after_classifier.reuse_pct).toBe(85);
      expect(summary.lifecycle_answer).toContain("YES");
      expect(summary.question).toContain("main warm");
    } finally {
      rmSync(start, { recursive: true, force: true });
    }
  });
});
