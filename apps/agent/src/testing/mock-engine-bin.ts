/**
 * The mock engine as a program, for tests that need the agent to own a real child engine process
 * (run-mode.ts `testEngineBin`). Started as `<this> --host 127.0.0.1 --port <n>`, like the engine;
 * it serves the mock on that loopback port until it is signalled. No model, no GPU.
 *
 *   MOCK_ENGINE_PID_FILE      write this process's pid there once listening
 *   MOCK_ENGINE_IGNORE_TERM=1 ignore SIGTERM (an engine that only SIGKILL stops)
 *   MOCK_ENGINE_SLOTS         slot count (default from LLAMA_PARALLEL, else 1)
 *   MOCK_ENGINE_MODEL         model id (default from MODEL)
 */
import { writeFileSync } from "node:fs";
import { startMockLlama } from "./mock-llama";

function arg(name: string): string | undefined {
  const at = process.argv.indexOf(name);
  return at >= 0 ? process.argv[at + 1] : undefined;
}

const port = Number(arg("--port"));
const host = arg("--host") || "127.0.0.1";
if (!Number.isInteger(port) || port <= 0 || host !== "127.0.0.1") {
  console.error("mock engine: needs --host 127.0.0.1 --port <n>");
  process.exit(2);
}
const slots = Math.max(1, Math.floor(Number(process.env.MOCK_ENGINE_SLOTS || process.env.LLAMA_PARALLEL) || 1));
await startMockLlama({
  port,
  slots,
  modelId: process.env.MOCK_ENGINE_MODEL || process.env.MODEL || "mock-model",
  slotSavePath: process.env.LLAMA_SLOT_SAVE_PATH || undefined,
});
if (process.env.MOCK_ENGINE_IGNORE_TERM === "1") process.on("SIGTERM", () => {});
if (process.env.MOCK_ENGINE_PID_FILE) writeFileSync(process.env.MOCK_ENGINE_PID_FILE, String(process.pid));
console.log(`mock engine listening on 127.0.0.1:${port} (pid ${process.pid})`);
