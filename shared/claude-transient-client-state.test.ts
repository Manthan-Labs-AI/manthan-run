import { describe, expect, test } from "bun:test";
import {
  claudeToolChoiceForPlanMode,
  extractClaudeTransientClientState,
  promptAllowsImplementation,
  promptHasActivePlanModeRestriction,
  scrubClaudeTransientFromTranscript,
} from "./claude-transient-client-state";
import {
  hashText,
  pinSystemWithTransientState,
  stripClientStateMarkers,
} from "./transient-client-state";

const BASE =
  "You are Claude Code, Anthropic's official CLI for Claude.\n\n" +
  "Rules:\n" +
  "a".repeat(200) +
  "\n\nToday's date is 2026-10-07.";

const PLAN_ACTIVE =
  "Plan mode is active. The user indicated that they do not want you to execute yet -- you MUST NOT make any edits (with the exception of the plan file mentioned below), run any non-readonly tools (including changing configs or making commits), or otherwise make any changes to the system. This supercedes any other instructions you have received.\n\n" +
  "## Plan File Info:\n" +
  "No plan file exists yet. You should create your plan at /workspace/.claude/plans/demo.md using the Write tool.\n\n" +
  "## Plan Workflow\n\n" +
  "### Phase 5: Call ExitPlanMode\n" +
  "At the very end of your turn, once you have asked the user questions and are happy with your final plan file - you should always call ExitPlanMode.";

const EXITED =
  "## Exited Plan Mode\n\nYou have exited plan mode. You can now make edits, run tools, and take actions.";

type Msg = { role: string; content?: string };

/**
 * The current client state is exactly one system turn inside the conversation,
 * placed at `anchor` (after that many messages). A fresh or changed state goes
 * after the newest message. The leading system message stays the stable prefix.
 */
function transientTurn(messages: Msg[], anchor: number = messages.length - 1): string {
  expect(messages[0]?.role).toBe("system");
  expect(messages[0]?.content).not.toContain("<manthan-client-state");
  const turns = messages
    .map((m, i) => ({ m, i }))
    .filter(({ m, i }) => i > 0 && m.role === "system");
  expect(turns.length).toBe(1);
  const { m, i } = turns[0]!;
  expect(i).toBe(anchor);
  return m.content || "";
}

describe("claude transient client state", () => {
  test("splits plan-active out of stable system", () => {
    const split = extractClaudeTransientClientState(`${BASE}\n\n${PLAN_ACTIVE}`);
    expect(split.stableSystem).toBe(BASE);
    expect(split.stableSystem).not.toContain("Plan mode is active");
    expect(split.transientState?.kind).toBe("plan_mode_active");
    expect(split.transientState?.text).toContain("MUST NOT make any edits");
  });

  test("splits exited out of stable system", () => {
    const split = extractClaudeTransientClientState(`${BASE}\n\n${EXITED}`);
    expect(split.stableSystem).toBe(BASE);
    expect(split.transientState?.kind).toBe("plan_mode_exited");
    expect(split.transientState?.text).toContain("You can now make edits");
  });

  test("later block wins when both appear (exit after plan)", () => {
    const split = extractClaudeTransientClientState(
      `${BASE}\n\n${PLAN_ACTIVE}\n\n${EXITED}`,
    );
    expect(split.stableSystem).toBe(BASE);
    expect(split.transientState?.kind).toBe("plan_mode_exited");
    expect(split.removedBlocks).toHaveLength(2);
  });

  test("later block wins when plan re-enters after exited", () => {
    const split = extractClaudeTransientClientState(
      `${BASE}\n\n${EXITED}\n\n${PLAN_ACTIVE}`,
    );
    expect(split.transientState?.kind).toBe("plan_mode_active");
  });

  test("Archive 17: pin keeps stable, replaces transient, does not relocate into tools", () => {
    const planSys = `${BASE}\n\n${PLAN_ACTIVE}`;
    const exitSys = `${BASE}\n\n${EXITED}`;

    const t1 = pinSystemWithTransientState({
      messages: [
        { role: "system", content: planSys },
        { role: "user", content: "build a kanban app" },
        {
          role: "assistant",
          content: "",
          // tool shape unused
        } as { role: string; content?: string },
        {
          role: "tool",
          content: "User has approved your plan. You can now start coding.",
        },
      ],
      previousStable: null,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(t1.stableSystem).toBe(BASE);
    expect(t1.messages[0]?.content).toBe(BASE);
    expect(transientTurn(t1.messages)).toContain('kind="plan_mode_active"');
    expect(t1.messages.find((m) => m.role === "user")?.content).toBe(
      "build a kanban app",
    );
    expect(t1.transientState?.kind).toBe("plan_mode_active");
    expect(promptHasActivePlanModeRestriction(t1.stableSystem, t1.messages)).toBe(
      true,
    );
    // Durable freeze must not retain the client-state marker.
    expect(t1.durableMessages.some((m) =>
      (m.content || "").includes("<manthan-client-state"),
    )).toBe(false);

    const pollutedTool =
      "File created successfully\n\n" +
      `${EXITED}\n\n${PLAN_ACTIVE}`;
    const t2 = pinSystemWithTransientState({
      messages: [
        { role: "system", content: exitSys },
        { role: "user", content: "build a kanban app" },
        { role: "assistant", content: "" },
        { role: "tool", content: pollutedTool },
        { role: "user", content: "yes" },
      ],
      previousStable: t1.stableSystem,
      previousTransientKind: t1.transientState?.kind ?? null,
      previousTransientHash: t1.transientState
        ? hashText(t1.transientState.text)
        : null,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });

    expect(t2.stableSystem).toBe(BASE);
    expect(t2.debug.stable_system_hash).toBe(t1.debug.stable_system_hash);
    expect(t2.transientState?.kind).toBe("plan_mode_exited");
    expect(t2.debug.transient_changed).toBe(true);
    expect(
      promptHasActivePlanModeRestriction(t2.stableSystem, t2.messages),
    ).toBe(false);
    expect(promptAllowsImplementation(t2.messages)).toBe(true);
    // Polluted tool history scrubbed. Exited state stays on the system message.
    const tool = t2.messages.find((m) => m.role === "tool")?.content || "";
    expect(tool).toContain("File created successfully");
    expect(tool).not.toContain("Plan mode is active. The user indicated");
    expect(tool).not.toContain("## Exited Plan Mode");
    const lastUser = [...t2.messages].reverse().find((m) => m.role === "user");
    expect(lastUser?.content).toBe("yes");
    expect(t2.messages[0]?.content).toBe(BASE);
    const sys = transientTurn(t2.messages);
    expect(sys).toContain('kind="plan_mode_exited"');
    expect(sys).toContain("You can now make edits");
    expect(sys).not.toContain("Plan mode is active. The user indicated");
    // Durable history stays free of transient markers.
    for (const m of t2.durableMessages) {
      expect(m.content || "").not.toContain("<manthan-client-state");
      if (m.role === "system") expect(m.content).toBe(BASE);
    }
  });

  test("normal → EnterPlanMode replaces exited with plan-active once", () => {
    const t1 = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${EXITED}` },
        { role: "user", content: "hi" },
      ],
      previousStable: null,
      extract: extractClaudeTransientClientState,
    });
    expect(t1.transientState?.kind).toBe("plan_mode_exited");

    const t2 = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${PLAN_ACTIVE}` },
        { role: "user", content: "hi" },
        { role: "tool", content: "Entered plan mode. You should now focus on exploring." },
      ],
      previousStable: t1.stableSystem,
      previousTransientKind: t1.transientState?.kind ?? null,
      previousTransientHash: hashText(t1.transientState!.text),
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(t2.stableSystem).toBe(BASE);
    expect(t2.transientState?.kind).toBe("plan_mode_active");
    expect(promptHasActivePlanModeRestriction(t2.stableSystem, t2.messages)).toBe(
      true,
    );
    const blob = t2.messages.map((m) => m.content || "").join("\n");
    expect(blob.match(/Plan mode is active\. The user indicated/g)?.length).toBe(
      1,
    );
    expect(blob).not.toContain('kind="plan_mode_exited"');
  });

  test("multiple enter/exit cycles keep only current state", () => {
    let prevStable: string | null = null;
    let prevKind: string | null = null;
    let prevHash: string | null = null;
    const cycle = (sys: string, user: string) => {
      const r = pinSystemWithTransientState({
        messages: [
          { role: "system", content: sys },
          { role: "user", content: user },
        ],
        previousStable: prevStable,
        previousTransientKind: prevKind,
        previousTransientHash: prevHash,
        extract: extractClaudeTransientClientState,
        scrubTranscript: scrubClaudeTransientFromTranscript,
      });
      prevStable = r.stableSystem;
      prevKind = r.transientState?.kind ?? null;
      prevHash = r.transientState ? hashText(r.transientState.text) : null;
      return r;
    };
    cycle(BASE, "start");
    const plan1 = cycle(`${BASE}\n\n${PLAN_ACTIVE}`, "plan");
    const exit1 = cycle(`${BASE}\n\n${EXITED}`, "exit");
    const plan2 = cycle(`${BASE}\n\n${PLAN_ACTIVE}`, "plan again");
    const exit2 = cycle(`${BASE}\n\n${EXITED}`, "exit again");
    expect(plan1.transientState?.kind).toBe("plan_mode_active");
    expect(exit1.transientState?.kind).toBe("plan_mode_exited");
    expect(plan2.transientState?.kind).toBe("plan_mode_active");
    expect(exit2.transientState?.kind).toBe("plan_mode_exited");
    expect(exit2.debug.stable_system_hash).toBe(plan1.debug.stable_system_hash);
    expect(
      promptHasActivePlanModeRestriction(exit2.stableSystem, exit2.messages),
    ).toBe(false);
    expect(promptAllowsImplementation(exit2.messages)).toBe(true);
  });

  test("scrub removes relocated banners but keeps EnterPlanMode tool prose", () => {
    const tool =
      "Entered plan mode. You should now focus on exploring the codebase.\n\n" +
      `${EXITED}\n\n${PLAN_ACTIVE}`;
    const scrubbed = scrubClaudeTransientFromTranscript(tool);
    expect(scrubbed).toContain("Entered plan mode. You should now focus");
    expect(scrubbed).not.toContain("Plan mode is active. The user indicated");
    expect(scrubbed).not.toContain("## Exited Plan Mode");
  });

  test("stripClientStateMarkers removes replaceable blocks", () => {
    const withMarker =
      `yes\n\n<manthan-client-state kind="plan_mode_exited">\n${EXITED}\n</manthan-client-state>`;
    expect(stripClientStateMarkers(withMarker)).toBe("yes");
  });

  test("re-pin after upstream split keeps system-authoritative state (API→agent)", () => {
    const api = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${EXITED}` },
        { role: "user", content: "yes" },
      ],
      previousStable: null,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(transientTurn(api.messages)).toContain('kind="plan_mode_exited"');
    expect(api.messages.find((m) => m.role === "user")?.content).toBe("yes");

    const agent = pinSystemWithTransientState({
      messages: api.messages,
      previousStable: api.stableSystem,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(agent.transientState?.kind).toBe("plan_mode_exited");
    expect(agent.messages.find((m) => m.role === "user")?.content).toBe("yes");
    // The re-pin drops the upstream turn and places exactly one again.
    expect(transientTurn(agent.messages)).toContain('kind="plan_mode_exited"');
    expect(agent.messages.length).toBe(api.messages.length);
    expect(agent.durableMessages.length).toBe(2);
    expect(promptAllowsImplementation(agent.messages)).toBe(true);
    expect(
      promptHasActivePlanModeRestriction(agent.stableSystem, agent.messages),
    ).toBe(false);
  });

  test("plan mode requires a tool; an explicit choice is kept", () => {
    expect(claudeToolChoiceForPlanMode(undefined, true)).toBe("required");
    expect(claudeToolChoiceForPlanMode(null, true)).toBe("required");
    expect(claudeToolChoiceForPlanMode("auto", true)).toBe("required");
    expect(claudeToolChoiceForPlanMode({ type: "auto" }, true)).toBe("required");
    expect(claudeToolChoiceForPlanMode("none", true)).toBe("none");
    expect(claudeToolChoiceForPlanMode("required", true)).toBe("required");
    expect(claudeToolChoiceForPlanMode("auto", false)).toBe("auto");
  });

  test("Archive 23: plan state keeps the system role, never the user turn", () => {
    const user = "but why are u halting?";
    const pinned = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${PLAN_ACTIVE}` },
        { role: "user", content: user },
      ],
      previousStable: null,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(pinned.transientState?.kind).toBe("plan_mode_active");
    expect(pinned.messages.find((m) => m.role === "user")?.content).toBe(user);
    expect(pinned.messages[0]?.content).toBe(BASE);
    const sys = transientTurn(pinned.messages);
    expect(sys).toContain('kind="plan_mode_active"');
    expect(sys).toContain(
      "The user indicated that they do not want you to execute yet",
    );
    expect(pinned.messages.find((m) => m.role === "user")?.content).not.toContain(
      "do not want you to execute yet",
    );
    expect(pinned.debug.final_composition).toBe(
      "system=stableSystemPrefix; transient=currentSystemTurnAtStickyAnchor; ephemeralTelemetry=omitted; conversation=user_tool_unchanged",
    );
  });

  test("Archive 60: a mode change is a pure append, and the turn then stays put", () => {
    const history = [
      { role: "user", content: "build a kanban app" },
      { role: "assistant", content: "", tool_calls: [{ id: "t1" }] },
      { role: "tool", content: "ok" },
      { role: "assistant", content: "plan written" },
      { role: "user", content: "plan it" },
    ];
    const opts = {
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    };
    const before = pinSystemWithTransientState({
      messages: [{ role: "system", content: BASE }, ...history],
      previousStable: null,
      ...opts,
    });
    expect(before.transientAnchor).toBeNull();

    // EnterPlanMode arrives as a tool result: the state turn goes after it.
    const entered = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${PLAN_ACTIVE}` },
        ...history,
        { role: "assistant", content: "", tool_calls: [{ id: "t2" }] },
        { role: "tool", content: "Entered plan mode." },
      ],
      previousStable: before.stableSystem,
      previousTransientKind: before.transientState?.kind,
      previousTransientHash: before.debug.transient_hash,
      previousTransientAnchor: before.transientAnchor,
      ...opts,
    });
    // Every message of the previous request is still there, same order, same bytes.
    expect(entered.messages.slice(0, before.messages.length)).toEqual(before.messages);
    expect(transientTurn(entered.messages)).toContain('kind="plan_mode_active"');
    expect(entered.messages.at(-2)?.content).toBe("Entered plan mode.");
    expect(entered.transientAnchor).toBe(entered.durableMessages.length);

    // Next plan-mode tool turn: same state, the turn keeps its anchor and the
    // new messages append after it.
    const next = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${PLAN_ACTIVE}` },
        ...history,
        { role: "assistant", content: "", tool_calls: [{ id: "t2" }] },
        { role: "tool", content: "Entered plan mode." },
        { role: "assistant", content: "", tool_calls: [{ id: "t3" }] },
        { role: "tool", content: "File created successfully" },
      ],
      previousStable: entered.stableSystem,
      previousTransientKind: entered.transientState?.kind,
      previousTransientHash: entered.debug.transient_hash,
      previousTransientAnchor: entered.transientAnchor,
      ...opts,
    });
    expect(next.messages.slice(0, entered.messages.length)).toEqual(entered.messages);
    expect(next.messages.length).toBe(entered.messages.length + 2);
    expect(next.transientAnchor).toBe(entered.transientAnchor);

    // The agent re-pins what the API sent: the turn is kept where it is.
    const agent = pinSystemWithTransientState({
      messages: next.messages,
      previousStable: null,
      ...opts,
    });
    expect(agent.messages).toEqual(next.messages);
    expect(agent.transientAnchor).toBe(next.transientAnchor);

    // ExitPlanMode: the state changes, so the turn moves after the newest
    // message. The prefix up to the old turn is unchanged.
    const exited = pinSystemWithTransientState({
      messages: [
        { role: "system", content: `${BASE}\n\n${EXITED}` },
        ...history,
        { role: "assistant", content: "", tool_calls: [{ id: "t2" }] },
        { role: "tool", content: "Entered plan mode." },
        { role: "assistant", content: "", tool_calls: [{ id: "t3" }] },
        { role: "tool", content: "File created successfully" },
        { role: "assistant", content: "", tool_calls: [{ id: "t4" }] },
        { role: "tool", content: "User has approved your plan." },
      ],
      previousStable: next.stableSystem,
      previousTransientKind: next.transientState?.kind,
      previousTransientHash: next.debug.transient_hash,
      previousTransientAnchor: next.transientAnchor,
      ...opts,
    });
    const oldAnchor = next.transientAnchor!;
    expect(exited.messages.slice(0, oldAnchor)).toEqual(next.messages.slice(0, oldAnchor));
    expect(transientTurn(exited.messages)).toContain('kind="plan_mode_exited"');
    expect(exited.transientAnchor).toBe(exited.durableMessages.length);
    for (const m of exited.messages) {
      expect(m.content || "").not.toContain("Plan mode is active. The user indicated");
    }
  });
});

const budget = (n: number) => `<total_tokens>${n} tokens left</total_tokens>`;

function clientSystem(
  mode: "none" | "plan" | "exit",
  latest: number,
  stacked: number,
): string {
  const head = BASE.replace(
    "Today's date is 2026-10-07.",
    `${budget(stacked)}\n\nToday's date is 2026-10-07.`,
  );
  if (mode === "plan") return `${head}\n\n${PLAN_ACTIVE}\n\n${budget(latest)}`;
  if (mode === "exit") return `${head}\n\n${EXITED}\n\n${budget(latest)}`;
  return `${head}\n\n${budget(latest)}`;
}

describe("token budget is ephemeral telemetry", () => {
  type Pin = ReturnType<typeof pinSystemWithTransientState>;
  function turn(
    mode: "none" | "plan" | "exit",
    latest: number,
    stacked: number,
    convo: Array<{ role: string; content: string }>,
    prev: Pin | null,
  ) {
    return pinSystemWithTransientState({
      messages: [
        { role: "system", content: clientSystem(mode, latest, stacked) },
        ...convo,
      ],
      previousStable: prev?.stableSystem ?? null,
      previousTransientKind: prev?.transientState?.kind ?? null,
      previousTransientHash: prev?.transientState
        ? hashText(prev.transientState.text)
        : null,
      previousEphemeralLatest: prev?.debug.ephemeral_telemetry_latest ?? null,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
  }

  function systemOf(pinned: Pin): string {
    return pinned.messages.find((m) => m.role === "system")?.content || "";
  }

  test("A. changing total_tokens leaves the stable prefix warm", () => {
    const convo = [{ role: "user", content: "build a board" }];
    const t1 = turn("none", 80000, 80000, convo, null);
    const same = turn("none", 80000, 80000, [
      ...convo,
      { role: "assistant", content: "ok" },
    ], t1);
    expect(systemOf(same)).toBe(systemOf(t1));
    expect(same.debug.segments_changed).toEqual([]);
    const t2 = turn("none", 79000, 80000, [
      ...convo,
      { role: "assistant", content: "ok" },
      { role: "user", content: "add columns" },
    ], t1);
    const t3 = turn("none", 78000, 79000, [
      ...convo,
      { role: "assistant", content: "ok" },
      { role: "user", content: "add columns" },
      { role: "assistant", content: "added" },
      { role: "user", content: "add cards" },
    ], t2);
    expect(t1.stableSystem).toBe(BASE);
    expect(systemOf(t1)).toBe(systemOf(t2));
    expect(systemOf(t2)).toBe(systemOf(t3));
    expect(systemOf(t3)).not.toContain("total_tokens");
    expect(t2.debug.stable_changed).toBe(false);
    expect(t2.debug.transient_changed).toBe(false);
    expect(t2.debug.segments_changed).toEqual(["ephemeral_telemetry"]);
    expect(t3.debug.segments_changed).toEqual(["ephemeral_telemetry"]);
    expect(t3.debug.ephemeral_telemetry_latest).toBe("78000");
    expect(t3.debug.ephemeral_telemetry_removed).toBeGreaterThan(1);
    const again = pinSystemWithTransientState({
      messages: t3.messages,
      previousStable: t3.stableSystem,
      previousTransientKind: t3.transientState?.kind ?? null,
      previousTransientHash: t3.transientState
        ? hashText(t3.transientState.text)
        : null,
      previousEphemeralLatest: t3.debug.ephemeral_telemetry_latest,
      extract: extractClaudeTransientClientState,
      scrubTranscript: scrubClaudeTransientFromTranscript,
    });
    expect(systemOf(again)).toBe(systemOf(t3));
    expect(again.debug.segments_changed).toEqual([]);
    expect(again.debug.ephemeral_telemetry_changed).toBe(false);
  });

  test("B-E. plan enter is one cold transition, then budget changes stay warm", () => {
    const convo = [{ role: "user", content: "build a board" }];
    const normal = turn("none", 80000, 80000, convo, null);
    const entered = turn("plan", 79000, 80000, [
      ...convo,
      { role: "assistant", content: "planning" },
    ], normal);
    expect(entered.debug.segments_changed).toContain("authoritative_transient");
    expect(entered.transientState?.kind).toBe("plan_mode_active");
    expect(systemOf(entered)).not.toContain("total_tokens");
    expect(entered.transientState?.text).not.toContain("total_tokens");

    const plan2 = turn("plan", 78000, 79000, [
      ...convo,
      { role: "assistant", content: "planning" },
      { role: "user", content: "look at the repo" },
    ], entered);
    const plan3 = turn("plan", 77000, 78000, [
      ...convo,
      { role: "assistant", content: "planning" },
      { role: "user", content: "look at the repo" },
      { role: "assistant", content: "empty" },
    ], plan2);
    expect(systemOf(plan2)).toBe(systemOf(entered));
    expect(systemOf(plan3)).toBe(systemOf(entered));
    expect(plan2.debug.transient_changed).toBe(false);
    expect(plan2.debug.stable_changed).toBe(false);
    expect(plan3.debug.segments_changed).toEqual(["ephemeral_telemetry"]);

    const exited = turn("exit", 76000, 77000, [
      ...convo,
      { role: "user", content: "approved" },
    ], plan3);
    expect(exited.debug.segments_changed).toContain("authoritative_transient");
    expect(exited.transientState?.kind).toBe("plan_mode_exited");
    expect(systemOf(exited)).not.toContain("total_tokens");

    const after = turn("exit", 75000, 76000, [
      ...convo,
      { role: "user", content: "approved" },
      { role: "assistant", content: "writing" },
      { role: "user", content: "continue" },
    ], exited);
    expect(systemOf(after)).toBe(systemOf(exited));
    expect(after.debug.stable_changed).toBe(false);
    expect(after.debug.transient_changed).toBe(false);
    expect(after.debug.segments_changed).toEqual(["ephemeral_telemetry"]);
  });
});
