import { describe, expect, test } from "bun:test";
import {
  createLlamaOffloadLogScanner,
  llamaPerfLabelFromArgv,
  metalOffloadVerifyLines,
  parseLlamaOffloadLog,
  summarizeLlamaSpawnArgv,
} from "./metal-offload-verify";
import { metalOffloadArgv, planMetalMemory } from "./metal-memory-plan";

describe("parseLlamaOffloadLog (b11146 format)", () => {
  const sample = [
    "load_tensors: offloading output layer to GPU",
    "load_tensors: offloading 47 repeating layers to GPU",
    "load_tensors: offloaded 48/48 layers to GPU",
    "load_tensors:       Metal model buffer size = 12000.50 MiB",
    "load_tensors:         CPU model buffer size =     0.00 MiB",
  ].join("\n");

  test("full Metal N/N + Metal buffer", () => {
    const r = parseLlamaOffloadLog(sample);
    expect(r.offloaded).toBe(48);
    expect(r.total).toBe(48);
    expect(r.full).toBe(true);
    expect(r.metalModelBufferLines.some((l) => /Metal/.test(l))).toBe(true);
    expect(r.cpuModelBufferLines.length).toBe(0); // 0.00 MiB skipped
  });

  test("partial Metal warns when expected full", () => {
    const r = parseLlamaOffloadLog(
      "load_tensors: offloaded 40/48 layers to GPU\n" +
        "load_tensors:       Metal model buffer size = 9000.00 MiB\n" +
        "load_tensors:         CPU model buffer size = 2048.00 MiB\n",
    );
    expect(r.full).toBe(false);
    const lines = metalOffloadVerifyLines({ expectedFull: true, report: r });
    expect(
      lines.some((l) =>
        /WARNING planner expected full Metal, llama reported 40\/48/.test(l),
      ),
    ).toBe(true);
    expect(lines.some((l) => /host\/CPU model buffer/.test(l))).toBe(true);
  });

  test("Metal buffer without N/N is supporting evidence", () => {
    const r = parseLlamaOffloadLog(
      "load_tensors:       Metal model buffer size = 12900.00 MiB\n" +
        "load_tensors:         CPU model buffer size =     2.00 MiB\n",
    );
    expect(r.full).toBeNull();
    const lines = metalOffloadVerifyLines({ expectedFull: true, report: r });
    expect(lines.some((l) => /suggest full weight residency/.test(l))).toBe(
      true,
    );
  });

  test("scanner waitForEvidence resolves on buffer line", async () => {
    const s = createLlamaOffloadLogScanner();
    const p = s.waitForEvidence(2_000);
    s.push("load_tensors:       Metal model buffer size = 1000.00 MiB\n");
    const r = await p;
    expect(r.metalModelBufferLines.length).toBe(1);
  });
});

describe("perf label tracks final argv (not stale defaults)", () => {
  test("24GB GLM plan argv includes q4_0 and -ngl 99 --fit off", () => {
    const plan = planMetalMemory({
      modelId: "glm-4.7-flash-iq3",
      ctx: 131_072,
      ramTotalGb: 24,
      explicitContext: true,
    });
    expect(plan.cacheTypeK).toBe("q4_0");
    const argv = [
      "llama-server",
      "-m",
      "GLM.gguf",
      "-c",
      "131072",
      ...metalOffloadArgv(plan),
      "--parallel",
      "1",
      "--flash-attn",
      "on",
      "--cache-type-k",
      plan.cacheTypeK,
      "--cache-type-v",
      plan.cacheTypeV,
    ];
    expect(argv).toContain("-ngl");
    expect(argv[argv.indexOf("-ngl") + 1]).toBe("99");
    expect(argv).toContain("--fit");
    expect(argv[argv.indexOf("--fit") + 1]).toBe("off");
    expect(argv[argv.indexOf("--cache-type-k") + 1]).toBe("q4_0");
    expect(argv[argv.indexOf("--cache-type-v") + 1]).toBe("q4_0");
    expect(llamaPerfLabelFromArgv(argv)).toBe("fa=on kv=q4_0/q4_0 b=2048 ub=512");
    expect(summarizeLlamaSpawnArgv(argv)).toContain("q4_0");
    expect(summarizeLlamaSpawnArgv(argv)).toContain("--fit off");
  });
});
