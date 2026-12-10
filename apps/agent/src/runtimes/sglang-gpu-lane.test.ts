import { afterEach, describe, expect, test } from "bun:test";
import {
  acquireSglangGpuLane,
  releaseSglangGpuLane,
  resetSglangGpuLaneForTests,
  sglangGpuLaneHolder,
  sglangGpuLaneOccupied,
} from "./sglang-gpu-lane";

afterEach(() => {
  resetSglangGpuLaneForTests();
});

describe("sglang-gpu-lane", () => {
  test("serializes two jobs", async () => {
    await acquireSglangGpuLane("job-a");
    expect(sglangGpuLaneHolder()).toBe("job-a");

    let bStarted = false;
    const bWait = acquireSglangGpuLane("job-b").then(() => {
      bStarted = true;
    });
    expect(bStarted).toBe(false);

    await releaseSglangGpuLane("job-a");
    await bWait;
    expect(bStarted).toBe(true);
    expect(sglangGpuLaneHolder()).toBe("job-b");

    await releaseSglangGpuLane("job-b");
    expect(sglangGpuLaneOccupied()).toBe(false);
  });

  test("waiting job rejects on abort", async () => {
    await acquireSglangGpuLane("job-a");
    const ac = new AbortController();
    const wait = acquireSglangGpuLane("job-b", ac.signal);
    ac.abort();
    await expect(wait).rejects.toThrow(/Generation stopped/);
    await releaseSglangGpuLane("job-a");
  });
});
