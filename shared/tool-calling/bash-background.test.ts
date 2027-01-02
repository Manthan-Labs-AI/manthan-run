import { describe, expect, test } from "bun:test";
import { sanitizeToolsForLlama } from "./llama-schema";
import {
  adjustBashBackgroundArgs,
  bashRunPlan,
  BASH_BACKGROUND_CONTRACT,
} from "./bash-background";

describe("bash stay-running contract", () => {
  test("install, build, test, and typecheck stay in the foreground", () => {
    expect(bashRunPlan("npm install")).toBe("finite");
    expect(bashRunPlan("npm run build")).toBe("finite");
    expect(bashRunPlan("npm test")).toBe("finite");
    expect(bashRunPlan("npm run typecheck")).toBe("finite");
    expect(bashRunPlan("bun run migrate")).toBe("finite");
  });

  test("a stay-running command is backgrounded, including the start-the-project case", () => {
    expect(bashRunPlan("npm run dev")).toBe("persistent");
    expect(bashRunPlan("cd indian-cricket-web && npm run dev")).toBe("persistent");
    expect(bashRunPlan("tail -f /tmp/out.log")).toBe("persistent");
    const out = adjustBashBackgroundArgs(
      JSON.stringify({ command: "cd indian-cricket-web && npm run dev" }),
    );
    expect(out.blockReason).toBeNull();
    const args = JSON.parse(out.argsRaw) as {
      command: string;
      run_in_background?: boolean;
    };
    expect(args.run_in_background).toBe(true);
    expect(args.command.endsWith("&")).toBe(false);
  });

  test("setup chained with a server is refused", () => {
    const command = "cd indian-cricket-web && npm install && npm run dev";
    expect(bashRunPlan(command)).toBe("mixed");
    const out = adjustBashBackgroundArgs(JSON.stringify({ command }));
    expect(out.blockReason).toBe("foreground_persistent_chain");
  });

  test("shell & is not the background mechanism", () => {
    const out = adjustBashBackgroundArgs(
      JSON.stringify({ command: "npm run dev &" }),
    );
    const args = JSON.parse(out.argsRaw) as { command: string; run_in_background?: boolean };
    expect(args.command).toBe("npm run dev");
    expect(args.run_in_background).toBe(true);
    const finite = adjustBashBackgroundArgs(
      JSON.stringify({ command: "npm test &", run_in_background: true }),
    );
    const finiteArgs = JSON.parse(finite.argsRaw) as {
      command: string;
      run_in_background?: boolean;
    };
    expect(finiteArgs.command).toBe("npm test");
    expect(finiteArgs.run_in_background).toBeUndefined();
  });

  test("Claude Code's run_in_background field keeps the contract in front", () => {
    const tools = sanitizeToolsForLlama([
      {
        type: "function",
        function: {
          name: "Bash",
          description: "Execute a bash command.",
          parameters: {
            type: "object",
            properties: {
              command: { type: "string", description: "The command" },
              run_in_background: {
                type: "boolean",
                description: "x".repeat(800),
              },
            },
          },
        },
      },
    ]) as Array<{
      function: {
        description: string;
        parameters: { properties: Record<string, { description?: string }> };
      };
    }>;
    expect(tools[0]!.function.description.startsWith(BASH_BACKGROUND_CONTRACT)).toBe(
      true,
    );
    const field = tools[0]!.function.parameters.properties.run_in_background.description || "";
    expect(field.length).toBeLessThanOrEqual(400);
    expect(field).toContain("Leave unset");
    expect(field).not.toContain("x".repeat(20));
  });
});

test("a rewritten call keeps the digits of its other arguments", () => {
  const out = adjustBashBackgroundArgs('{"command":"npm run dev &","ticket":9007199254740993}');
  expect(out.argsRaw).toContain('"run_in_background":true');
  expect(out.argsRaw).toContain('"ticket":9007199254740993');
});
