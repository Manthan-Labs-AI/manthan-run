import { describe, expect, test } from "bun:test";
import {
  manthanWordmark,
  nextApiHostProbe,
  startEnterpriseUx,
  setUxStage,
  teardownEnterpriseUx,
} from "./enterprise-ux";

describe("api host probe", () => {
  test("one miss leaves the socket open", () => {
    const first = nextApiHostProbe({
      misses: 0,
      socketOpen: true,
      jobs: 0,
      reachable: false,
    });
    expect(first).toEqual({ misses: 1, closeSocket: false });
    const second = nextApiHostProbe({
      misses: first.misses,
      socketOpen: true,
      jobs: 0,
      reachable: false,
    });
    expect(second).toEqual({ misses: 2, closeSocket: false });
  });

  test("three idle misses close the socket", () => {
    expect(
      nextApiHostProbe({
        misses: 2,
        socketOpen: true,
        jobs: 0,
        reachable: false,
      }),
    ).toEqual({ misses: 0, closeSocket: true });
  });

  test("a job or a successful probe clears misses", () => {
    expect(
      nextApiHostProbe({
        misses: 2,
        socketOpen: true,
        jobs: 1,
        reachable: false,
      }),
    ).toEqual({ misses: 0, closeSocket: false });
    expect(
      nextApiHostProbe({
        misses: 2,
        socketOpen: true,
        jobs: 0,
        reachable: true,
      }),
    ).toEqual({ misses: 0, closeSocket: false });
  });
});

describe("manthanWordmark", () => {
  test("renders big MANTHAN block letters", () => {
    process.env.NO_COLOR = "1";
    const mark = manthanWordmark();
    expect(mark).toContain("███");
    expect(mark.split("\n").length).toBeGreaterThanOrEqual(6);
    // Strip box-drawing noise: each line is part of M A N T H A N
    expect(mark.length).toBeGreaterThan(200);
  });
});

describe("enterprise boot panel", () => {
  test("spinner repaint does not re-emit the wordmark", () => {
    const prevQuiet = process.env.MANTHAN_QUIET;
    const prevNoColor = process.env.NO_COLOR;
    process.env.MANTHAN_QUIET = "1";
    process.env.NO_COLOR = "1";
    const chunks: string[] = [];
    const origWrite = process.stdout.write.bind(process.stdout);
    process.stdout.write = (chunk: string | Uint8Array) => {
      chunks.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString());
      return true;
    };
    const wasTty = Object.getOwnPropertyDescriptor(process.stdout, "isTTY");
    Object.defineProperty(process.stdout, "isTTY", {
      configurable: true,
      value: true,
    });
    try {
      startEnterpriseUx({ model: "qwen3.5-4b", apiHost: "api.example.com" });
      const afterStart = chunks.join("");
      expect(afterStart).toContain("███");
      chunks.length = 0;
      setUxStage("weights", "done", "2.55 GB cached");
      setUxStage("engine", "active", "loading · 2s");
      const afterPaint = chunks.join("");
      expect(afterPaint).toContain("Model");
      expect(afterPaint).toContain("Inference");
      expect(afterPaint).not.toContain("███");
    } finally {
      teardownEnterpriseUx();
      process.stdout.write = origWrite;
      if (wasTty) Object.defineProperty(process.stdout, "isTTY", wasTty);
      else delete (process.stdout as { isTTY?: boolean }).isTTY;
      if (prevQuiet === undefined) delete process.env.MANTHAN_QUIET;
      else process.env.MANTHAN_QUIET = prevQuiet;
      if (prevNoColor === undefined) delete process.env.NO_COLOR;
      else process.env.NO_COLOR = prevNoColor;
    }
  });
});
