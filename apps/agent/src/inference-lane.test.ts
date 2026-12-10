import { afterEach, describe, expect, test } from "bun:test";
import {
  laneForJob,
  releaseInferenceLane,
  reserveInferenceLane,
  reservedLaneCount,
  resetInferenceLanesForTests,
} from "./inference-lane";

afterEach(() => {
  resetInferenceLanesForTests();
});

describe("inference lanes", () => {
  test("concurrent jobs land on different lanes", () => {
    // The bug this guards: every job resolved to lane 0 and queued behind the
    // previous one's decode, so vLLM never saw more than one request.
    expect(reserveInferenceLane("parent", 4)).toBe(0);
    expect(reserveInferenceLane("subagent", 4)).toBe(1);
    expect(reserveInferenceLane("classifier", 4)).toBe(2);
  });

  test("a finished job frees its lane for the next one", () => {
    reserveInferenceLane("a", 2);
    reserveInferenceLane("b", 2);
    releaseInferenceLane("a");
    expect(reserveInferenceLane("c", 2)).toBe(0);
    expect(reservedLaneCount()).toBe(2);
  });

  test("asking twice returns the lane already held", () => {
    const first = reserveInferenceLane("a", 4);
    expect(reserveInferenceLane("a", 4)).toBe(first);
    expect(reservedLaneCount()).toBe(1);
  });

  test("a lane held by the live lock is not handed out again", () => {
    // slotOwners can hold a lane this map does not know about (a job that
    // acquired before a reload); double-booking it would serialize both.
    expect(reserveInferenceLane("a", 4, [0, 1])).toBe(2);
  });

  test("a full worker falls back to queueing rather than failing", () => {
    reserveInferenceLane("a", 2);
    reserveInferenceLane("b", 2);
    // The API's capacity gate should prevent this; if it races, the job waits
    // behind lane 0 exactly as it did before, instead of erroring out.
    expect(reserveInferenceLane("c", 2)).toBe(0);
  });

  test("a single-slot worker keeps everything on lane 0", () => {
    expect(reserveInferenceLane("a", 1)).toBe(0);
    expect(reserveInferenceLane("b", 1)).toBe(0);
  });

  test("releasing a job that holds nothing is harmless", () => {
    releaseInferenceLane("never-ran");
    expect(reservedLaneCount()).toBe(0);
    expect(laneForJob("never-ran")).toBeUndefined();
  });
});
