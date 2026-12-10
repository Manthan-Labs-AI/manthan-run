/** The mode readers and guards: local is opt-in, the test seam is local plus test only. */
import { describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  assertConnectedMode,
  assertLocalMode,
  connectedFailFastEnabled,
  isLocalMode,
  isOffline,
  licensesAcceptedPath,
  localApiKeyPath,
  localServerStatePath,
  localStateDir,
  offlineRefusal,
  runMode,
  testEngineUrl,
} from "./run-mode";

describe("runMode", () => {
  test("only MANTHAN_MODE=local is local; unset and anything else is connected", () => {
    expect(runMode({})).toBe("connected");
    expect(runMode({ MANTHAN_MODE: "connected" })).toBe("connected");
    expect(runMode({ MANTHAN_MODE: "" })).toBe("connected");
    expect(runMode({ MANTHAN_MODE: "locals" })).toBe("connected");
    expect(runMode({ MANTHAN_MODE: "local" })).toBe("local");
    expect(runMode({ MANTHAN_MODE: " Local " })).toBe("local");
  });

  test("older flags with similar names do not select local mode", () => {
    for (const env of [{ MANTHAN_STANDALONE: "1" }, { MANTHAN_LOCAL: "1" }, { MANTHAN_ENV: "local" }, { MOCK_INFERENCE: "1" }]) {
      expect(isLocalMode(env)).toBe(false);
    }
  });
});

describe("guards", () => {
  test("assertConnectedMode throws in local mode and passes otherwise", () => {
    expect(() => assertConnectedMode("The API connection", { MANTHAN_MODE: "local" })).toThrow(
      /The API connection is not available in local mode/,
    );
    expect(() => assertConnectedMode("x", {})).not.toThrow();
    expect(() => assertConnectedMode("x", { MANTHAN_MODE: "connected" })).not.toThrow();
  });

  test("assertLocalMode throws in connected mode and passes in local", () => {
    expect(() => assertLocalMode("The local server", {})).toThrow(/only runs in local mode/);
    expect(() => assertLocalMode("The local server", { MANTHAN_MODE: "connected", MANTHAN_STANDALONE: "1" })).toThrow();
    expect(() => assertLocalMode("x", { MANTHAN_MODE: "local" })).not.toThrow();
  });

  test("connected fail-fast is the Mac CLI path only, never local, never a fleet agent", () => {
    expect(connectedFailFastEnabled({ MANTHAN_STANDALONE: "1" })).toBe(true);
    expect(connectedFailFastEnabled({ MANTHAN_STANDALONE: "1", MANTHAN_MODE: "connected" })).toBe(true);
    expect(connectedFailFastEnabled({})).toBe(false);
    expect(connectedFailFastEnabled({ MANTHAN_STANDALONE: "0" })).toBe(false);
    expect(connectedFailFastEnabled({ MANTHAN_STANDALONE: "1", MANTHAN_MODE: "local" })).toBe(false);
  });
});

describe("testEngineUrl", () => {
  const url = "http://127.0.0.1:4010";

  test("honoured in local mode under NODE_ENV=test", () => {
    expect(testEngineUrl({ MANTHAN_MODE: "local", NODE_ENV: "test", MANTHAN_TEST_ENGINE_URL: `${url}/` })).toBe(url);
    expect(testEngineUrl({ MANTHAN_MODE: "local", NODE_ENV: "test", MANTHAN_TEST_ENGINE_URL: "http://localhost:4010" })).toBe(
      "http://localhost:4010",
    );
  });

  test("ignored in every other combination", () => {
    const set = { MANTHAN_TEST_ENGINE_URL: url };
    expect(testEngineUrl({ ...set, NODE_ENV: "test" })).toBeNull();
    expect(testEngineUrl({ ...set, NODE_ENV: "test", MANTHAN_MODE: "connected" })).toBeNull();
    expect(testEngineUrl({ ...set, MANTHAN_MODE: "local" })).toBeNull();
    expect(testEngineUrl({ ...set, MANTHAN_MODE: "local", NODE_ENV: "production" })).toBeNull();
    expect(testEngineUrl({ ...set, MANTHAN_MODE: "local", NODE_ENV: "development" })).toBeNull();
    expect(testEngineUrl({ MANTHAN_MODE: "local", NODE_ENV: "test" })).toBeNull();
  });

  test("a URL that is not loopback http is ignored", () => {
    const base = { MANTHAN_MODE: "local", NODE_ENV: "test" };
    for (const bad of ["https://127.0.0.1:4010", "http://192.0.2.4:4010", "http://example.com", "not a url", "file:///tmp/x"]) {
      expect(testEngineUrl({ ...base, MANTHAN_TEST_ENGINE_URL: bad })).toBeNull();
    }
  });
});

describe("offline and state paths", () => {
  test("isOffline reads MANTHAN_OFFLINE", () => {
    expect(isOffline({})).toBe(false);
    expect(isOffline({ MANTHAN_OFFLINE: "0" })).toBe(false);
    for (const v of ["1", "true", "YES", "on"]) expect(isOffline({ MANTHAN_OFFLINE: v })).toBe(true);
    expect(offlineRefusal("The model")).toContain("manthan pull");
  });

  test("state files live under the state dir override", () => {
    const env = { MANTHAN_STATE_DIR: "/s" };
    expect(localStateDir(env)).toBe("/s");
    expect(localServerStatePath(env)).toBe("/s/local-server.json");
    expect(localApiKeyPath(env)).toBe("/s/local-api-key");
    expect(licensesAcceptedPath(env)).toBe("/s/licenses-accepted.json");
    // No override: the resolver (shared/state-dir.ts). An existing ~/.infer-pool is kept.
    const home = mkdtempSync(join(tmpdir(), "manthan-run-mode-"));
    try {
      mkdirSync(join(home, ".infer-pool"));
      if (process.platform === "darwin") expect(localStateDir({ HOME: home })).toBe(join(home, ".infer-pool"));
      expect(localStateDir({}).length).toBeGreaterThan(0);
    } finally {
      rmSync(home, { recursive: true, force: true });
    }
  });
});
