/**
 * Test seam: the machine's memory, from `MANTHAN_TEST_MEMORY` ("<ram>:<free now>[:<Metal limit>]", GiB; an empty
 * field means unknown; with several readings separated by ";" the first is used here). Honoured only under
 * `NODE_ENV=test` and compiled out of the release binary (apps/agent/src/test-seams.ts), so the condition is spelled
 * out at the seam.
 *
 * The memory policy reads the same variable through scripts/manthan-local-models.ts `testMemoryReading`. This seam
 * applies it where the machine itself is read (getMachineSpecs, detectMacHardware), so every path (the model list,
 * doctor, serve's preflight and recommendations) sees the same machine, also on a test runner with a different Mac
 * (a GitHub 8 GB runner failed 9 memory tests that pass on a 32 GB Mac).
 */
export type TestMachineMemory = { ramGb: number; freeGb: number | null; wiredGb: number | null };

export function testMachineMemory(env: NodeJS.ProcessEnv = process.env): TestMachineMemory | null {
  if (process.env.MANTHAN_BUILD_KIND !== "release") {
    const raw = env.NODE_ENV === "test" ? (env.MANTHAN_TEST_MEMORY || "").trim() : "";
    if (!raw) return null;
    const [ram, free, wired] = raw.split(";")[0]!.split(":").map((v) => (v == null || v.trim() === "" ? null : Number(v)));
    const ok = (n: number | null | undefined): n is number => n != null && Number.isFinite(n) && n > 0;
    if (!ok(ram)) return null;
    return { ramGb: ram, freeGb: ok(free) ? free : null, wiredGb: ok(wired) ? wired : null };
  }
  return null;
}
