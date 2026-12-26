/**
 * The chooser of `manthan launch` (scripts/launch-menu.ts): rows, folding, search, keys, drawing at every width, the
 * numbered list, and the terminal restored on every way out. A realistic model list with sample figures.
 */
import { describe, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import {
  askLetter, canDraw, contextLabel, decodeKeys, doneLine, firstState, fit, lookFor, newLetter, plainMenu, render, runMenu, step, visibleRows,
  type Menu, type MenuInput, type MenuKey, type MenuLook, type MenuOutput, type MenuSize, type MenuState,
} from "./launch-menu";
import { classifyModels, clientMenu, hostedFactsFrom, launch, modelMenu, parseLaunchArgs, withHostedFacts, type LaunchIO, type LaunchModel } from "./manthan-launch";

type Offer = { id: string; name: string; maker: string; context: number; rates: [number, number, number]; pair?: string; fast?: boolean; plan?: boolean; images?: boolean; recommended?: boolean };
const OFFERS: Offer[] = [
  { id: "deepseek-v4.1-flash", name: "DeepSeek V4.1 Flash", maker: "DeepSeek", context: 1_048_568, rates: [5.45, 0.28, 21.79], plan: true },
  { id: "deepseek-v4-pro", name: "DeepSeek V4 Pro", maker: "DeepSeek", context: 1_048_576, rates: [132.77, 10.22, 265.53], plan: true },
  { id: "deepseek-v4.1-flash-fast", name: "DeepSeek V4.1 Flash Fast", maker: "DeepSeek", context: 1_048_568, rates: [25.43, 2.55, 99.87], pair: "deepseek-v4.1-flash", fast: true, plan: true },
  { id: "ergo-1.0", name: "Amazon Ergo 1.0", maker: "Amazon", context: 1_048_576, rates: [72.63, 1.82, 136.19], plan: true },
  { id: "gemma-4-26b-a4b-it", name: "Gemma 4 26B-A4B", maker: "Google", context: 262_144, rates: [7.36, 7.36, 35.72], images: true },
  { id: "gemma-4-31b-it", name: "Gemma 4 31B", maker: "Google", context: 262_144, rates: [21.01, 21.01, 50.63], images: true },
  { id: "glm-5.3", name: "GLM-5.3", maker: "Z.ai", context: 1_048_576, rates: [57.45, 12.77, 255.32], plan: true },
  { id: "glm-5.3-flash", name: "GLM-5.3 Flash", maker: "Z.ai", context: 262_144, rates: [10.65, 2.13, 35.08], plan: true },
  { id: "glm-5.3-flash-1m", name: "GLM-5.3 Flash 1M", maker: "Z.ai", context: 1_048_576, rates: [15.76, 3.16, 52.52], pair: "glm-5.3-flash" },
  { id: "glm-5.4", name: "GLM-5.4", maker: "Z.ai", context: 1_000_000, rates: [121.54, 22.57, 381.97] },
  { id: "hy4-flash", name: "Hy4 Flash", maker: "Tencent", context: 1_048_576, rates: [7.36, 0.32, 29.52] },
  { id: "kimi-k3.1-pro", name: "Kimi K3.1 Pro", maker: "Moonshot AI", context: 1_048_576, rates: [27.24, 18.16, 817.1], plan: true, images: true },
  { id: "nemotron-3-ultra-550b-a55b", name: "Nemotron 3 Ultra 550B", maker: "NVIDIA", context: 262_144, rates: [52.52, 10.51, 231.08] },
  { id: "qwen4-35b-a3b", name: "Qwen4 35B-A3B", maker: "Alibaba Qwen", context: 1_048_576, rates: [6.68, 1.12, 37.82] },
];
const only = (place: string) => ({ manthan_location: place, manthan_location_pinned: true });
const PINS: { id: string; base: string; pin: Record<string, unknown>; label: string; context: number; rates: [number, number, number] }[] = [
  { id: "deepseek-v4-pro-us", base: "deepseek-v4-pro", pin: only("United States"), label: "United States only", context: 1_048_576, rates: [132.77, 10.22, 265.53] },
  { id: "deepseek-v4.1-flash-1214", base: "deepseek-v4.1-flash", pin: { manthan_revision: "Revision 1214" }, label: "Revision 1214", context: 1_048_568, rates: [10.3, 0.32, 30.88] },
  { id: "deepseek-v4.1-flash-us", base: "deepseek-v4.1-flash", pin: only("United States"), label: "United States only", context: 1_048_568, rates: [10.3, 0.32, 30.88] },
  { id: "deepseek-v4.1-flash-india", base: "deepseek-v4.1-flash", pin: only("India"), label: "India only", context: 262_144, rates: [9.21, 0.37, 63.83] },
  { id: "glm-5.3-us", base: "glm-5.3", pin: only("United States"), label: "United States only", context: 1_048_576, rates: [57.45, 12.77, 255.32] },
  // A made-up row: no precision is on the live list. It keeps the label and the exact id tested.
  { id: "glm-5.3:fp8", base: "glm-5.3", pin: { manthan_weight_precision: "fp8" }, label: "FP8", context: 1_048_576, rates: [57.45, 12.77, 255.32] },
  { id: "glm-5.3-flash-india", base: "glm-5.3-flash", pin: only("India"), label: "India only", context: 262_144, rates: [10.65, 2.13, 35.08] },
];
const micros = ([i, c, o]: [number, number, number], currency = "INR") => ({ currency, freshMicrosPerMtok: Math.round(i * 1e6), cachedMicrosPerMtok: Math.round(c * 1e6), outputMicrosPerMtok: Math.round(o * 1e6) });
const label = (n: number) => `\u20b9${n.toFixed(2)}`;

function models(opts: { plan?: boolean; own?: boolean; blocked?: boolean; recommended?: string } = {}): LaunchModel[] {
  const hosted = { execution_mode: "managed_inference", max_tokens: 32_000 };
  const data = [
    ...OFFERS.map((o) => ({ ...hosted, id: o.id, context_length: o.context, default: o.id === "deepseek-v4.1-flash", input_modalities: o.images ? ["text", "image"] : ["text"], ...(opts.plan && o.plan ? { manthan_usage_weight: 1 } : {}), ...(opts.blocked && o.id === "glm-5.4" ? { available: false } : {}) })),
    ...PINS.map((p) => ({ ...hosted, id: p.id, context_length: p.context, manthan_base_model: p.base, input_modalities: ["text"], ...p.pin })),
    ...(opts.own ? [{ id: "qwen3-coder-30b", owned_by: "org", context_length: 131_072 }, { id: "llama3.1-8b", owned_by: "org", available: false }, { id: "openai/gpt-5", owned_by: "manthan-hybrid" }] : []),
  ];
  const offers = OFFERS.map((o) => ({ id: o.id, displayName: o.name, developer: o.maker, recommended: o.id === opts.recommended, pairedWithId: o.pair ?? null, speedTier: o.fast ? "fast" : "standard", rates: micros(o.rates), funding: opts.blocked && o.id === "glm-5.4" ? { state: "unavailable", reason: "Not in your plan." } : { state: "payg" } }));
  return withHostedFacts(classifyModels({ data }), hostedFactsFrom({ hostedCatalogue: { offers }, hostedVariantLayer: { variants: PINS.map((p) => ({ id: p.id, rates: micros(p.rates) })) } }));
}
const PAYG = modelMenu(models(), "opencode");
const PLAN = modelMenu(models({ plan: true, own: true, blocked: true }), "claude");
const MENUS: [string, Menu][] = [["no plan", PAYG], ["plan holder", PLAN], ["coding tools", clientMenu()]];

const COLOUR: MenuLook = { colour: true, accent: true };
const MONO: MenuLook = { colour: false, accent: false };
const WIDE: MenuSize = { columns: 120, rows: 60 };
const strip = (s: string) => s.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "");
const char = (c: string): MenuKey => ({ name: "char", char: c });
/** Keys as typed: names in <angle brackets>, everything else a character. */
const keys = (s: string): MenuKey[] => decodeKeys(s
  .replaceAll("<up>", "\x1b[A").replaceAll("<down>", "\x1b[B").replaceAll("<right>", "\x1b[C").replaceAll("<left>", "\x1b[D")
  .replaceAll("<end>", "\x1b[F").replaceAll("<home>", "\x1b[H").replaceAll("<pgdn>", "\x1b[6~").replaceAll("<pgup>", "\x1b[5~")
  .replaceAll("<enter>", "\r").replaceAll("<del>", "\x7f")).keys;
function press(menu: Menu, typed: string, from: MenuState = firstState(menu), size = WIDE): { state: MenuState; done?: number | null; id?: string | null } {
  let state = fit(menu, from, size);
  // <yes>: the letter the question shows.
  for (const part of typed.split(/(<yes>)/)) for (const key of part === "<yes>" ? [char(state.asked ?? "none")] : keys(part)) {
    const r = step(menu, state, key);
    state = fit(menu, r.state, size);
    if (r.done !== undefined) return { state, done: r.done, id: r.done === null ? null : menu.items[r.done]!.id };
  }
  return { state, id: menu.items[state.cursor]!.id };
}
/** The letter on screen now. */
const letterOn = (text: string) => [...text.matchAll(/\s([a-z]) to start/g)].at(-1)?.[1] ?? "";
const escape = (menu: Menu, state: MenuState) => step(menu, state, { name: "escape" });
const shownIds = (menu: Menu, state: MenuState) => visibleRows(menu, state).map((r) => menu.items[r.item]!.id);

describe("rows", () => {
  test("every model once, whatever the plan; one row per model at first, options fold under it", () => {
    for (const [list, menu] of [[models(), PAYG], [models({ plan: true, own: true, blocked: true }), PLAN]] as const) {
      expect(menu.items.map((m) => m.id!).sort()).toEqual(list.map((m) => m.id).sort());
      const open = menu.items.flatMap((m, i) => (m.parent === null ? [i] : []));
      expect(shownIds(menu, { ...firstState(menu), open })).toEqual(menu.items.map((m) => m.id));
    }
    expect(shownIds(PAYG, firstState(PAYG))).toEqual(OFFERS.filter((o) => !o.pair).map((o) => o.id));
  });
  test("options carry short plain labels in a steady order", () => {
    const options = (id: string) => PAYG.items.filter((m) => m.parent !== null && PAYG.items[m.parent]!.id === id).map((m) => m.option);
    expect(options("deepseek-v4.1-flash")).toEqual(["Fast", "India only", "United States only", "Revision 1214"]);
    expect(options("glm-5.3-flash")).toEqual(["1M context", "India only"]);
    expect(options("glm-5.3")).toEqual(["United States only", "FP8"]);
  });
  test("price and context of every row are its own, exactly as published", () => {
    for (const x of [...OFFERS, ...PINS]) {
      const item = PAYG.items.find((m) => m.id === x.id)!;
      expect(item.price).toEqual({ input: label(x.rates[0]), cached: label(x.rates[1]), output: label(x.rates[2]) });
      expect(item.context).toBe(x.context === 262_144 ? "262K" : "1M");
    }
  });
  test("sections say once how a model is paid for; an option paid for another way than its model keeps the model's name", () => {
    const text = strip(render(PLAN, firstState(PLAN), WIDE, COLOUR));
    const at = ["Included in your plan", "Your machines", "Your provider key", "Pay as you go"].map((t) => text.indexOf(t));
    expect(at).toEqual([...at].sort((a, b) => a - b));
    for (const t of ["Included in your plan", "Pay as you go"]) expect(text.split(t)).toHaveLength(2);
    const india = PLAN.items.find((m) => m.id === "deepseek-v4.1-flash-india")!;
    expect(india).toMatchObject({ name: "DeepSeek V4.1 Flash", option: "India only", parent: null, section: 3 });
    expect(PLAN.items.find((m) => m.id === "deepseek-v4.1-flash-fast")).toMatchObject({ option: "Fast", section: 0 });
  });
  test("the plan's default is highlighted and tagged; without a plan nothing is a default", () => {
    expect(PLAN.items[PLAN.defaultIndex]!.id).toBe("deepseek-v4.1-flash");
    expect(strip(render(PLAN, firstState(PLAN), WIDE, COLOUR))).toMatch(/❯ +1 +DeepSeek V4\.1 Flash +default · 2 options/);
    expect(PAYG.defaultIndex).toBe(-1);
    // Nothing is a default, but the highlight starts on the lowest price, never on a dear or unavailable model.
    const price = (m: (typeof PAYG.items)[number]) => Number(m.price?.output.replace(/[^\d.]/g, "") ?? NaN);
    const lowest = Math.min(...PAYG.items.filter((m) => m.parent === null && !m.state && m.price).map(price));
    expect(price(PAYG.items[firstState(PAYG).cursor]!)).toBe(lowest);
    expect(render(PAYG, firstState(PAYG), WIDE, MONO)).not.toContain("default");
  });
  test("a default that is an option starts with its model open", () => {
    const list = classifyModels({ data: [{ id: "a", owned_by: "org", available: false }, { id: "a-x", owned_by: "org", manthan_base_model: "a", manthan_revision: "Revision 7" }] });
    const menu = modelMenu(list);
    expect(menu.items[menu.defaultIndex]!.id).toBe("a-x");
    expect(shownIds(menu, firstState(menu))).toEqual(["a", "a-x"]);
  });
  test("recommended only when the catalogue says so", () => {
    expect(render(PAYG, firstState(PAYG), WIDE, MONO)).not.toContain("recommended");
    expect(render(modelMenu(models({ recommended: "glm-5.3" })), firstState(PAYG), WIDE, MONO).match(/recommended/g)).toHaveLength(1);
  });
  test("context labels are the console's: decimal thousands, 1M from about 976,000", () => {
    const cases: [number | null, string | null][] = [[262_144, "262K"], [131_072, "131K"], [128_000, "128K"], [32_768, "33K"], [975_999, "976K"], [976_000, "1M"], [1_000_000, "1M"], [1_048_568, "1M"], [1_048_576, "1M"], [2_097_152, "2M"], [null, null], [0, null]];
    for (const [n, want] of cases) expect(contextLabel(n)).toBe(want);
  });
});

describe("the detail area", () => {
  const detail = (menu: Menu, typed: string, columns = 120) => {
    const lines = strip(render(menu, press(menu, typed).state, { columns, rows: 60 }, COLOUR)).split("\n");
    return lines.slice(lines.findIndex((l) => l.includes("────")) + 1).join("\n");
  };
  test("always the exact id; what the columns do not say, only from reported facts", () => {
    expect(detail(PAYG, "")).toContain("deepseek-v4.1-flash\n");
    expect(detail(PAYG, "india")).toContain("Processing location: India");
    expect(detail(PAYG, "fast")).toContain("Same model, faster");
    expect(detail(PAYG, "1214")).toContain("Fixed to revision 1214");
    const both = modelMenu(classifyModels({ data: [{ id: "a", execution_mode: "managed_inference" }, { id: "a-x", execution_mode: "managed_inference", manthan_base_model: "a", manthan_revision: "Revision 7", ...only("India") }] }));
    expect(both.items[1]!.notes.slice(0, 2)).toEqual(["Processing location: India", "Fixed to revision 7"]);
    expect(detail(PAYG, "fp8")).toContain("FP8 precision");
    expect(detail(PAYG, "glm 1m")).toContain("Longer context than GLM-5.3 Flash · By Z.ai");
    expect(detail(PAYG, "gemma")).toContain("By Google · Reads images");
    expect(detail(PAYG, "")).not.toContain("\u20b9");
  });
  test("the context is the one usable under the key's plan, not the model's largest", () => {
    // GET /v1/models answers for the key (a plan capped at 262K); the catalogue still knows the model's 1M window.
    const capped = withHostedFacts(
      classifyModels({ data: [{ id: "m", execution_mode: "managed_inference", manthan_usage_weight: 1, context_length: 262_144 }] }),
      hostedFactsFrom({ offers: [{ id: "m", displayName: "M", contextTokens: 1_048_576, windowTokens: 1_048_576, rates: micros([1, 1, 2]) }] }),
    );
    const menu = modelMenu(capped);
    expect(menu.items[0]!.context).toBe("262K");
    for (const columns of [120, 60, 40]) expect(render(menu, firstState(menu), { columns, rows: 40 }, MONO)).toContain("262K");
    expect(render(menu, firstState(menu), WIDE, MONO) + plainMenu(menu, 120).join("")).not.toContain("1M context");
    expect(JSON.stringify(menu)).not.toContain("1M context");
  });
  test("the full price comes back when a column was dropped", () => {
    for (const columns of [80, 60]) {
      const text = detail(PAYG, "", columns).replace(/\s+/g, " ");
      for (const part of ["1M context", "\u20b95.45 input", "\u20b90.28 cached", "\u20b921.79 output per 1M tokens"]) expect(text).toContain(part);
    }
  });
  test("an unknown context or price is a quiet dash with honest words, never a figure", () => {
    const menu = modelMenu(withHostedFacts(classifyModels({ data: [{ id: "known", execution_mode: "managed_inference", context_length: 262_144 }, { id: "new", execution_mode: "managed_inference" }] }), hostedFactsFrom({ offers: [{ id: "known", displayName: "Known", rates: micros([1, 1, 2]) }, { id: "new", displayName: "New", rates: null }] })));
    const text = strip(render(menu, press(menu, "new").state, WIDE, COLOUR));
    expect(text).toMatch(/❯ +New +- +- +- +-/);
    expect(text).toContain("Context size not reported · Price not published");
  });
  test("a model that is not usable is tagged, and its reason is spelled out", () => {
    expect(strip(render(PLAN, press(PLAN, "glm-5.4").state, WIDE, COLOUR))).toMatch(/GLM-5\.4 +unavailable[\s\S]*Unavailable: Not in your plan\n/);
    expect(strip(render(PLAN, press(PLAN, "llama").state, WIDE, COLOUR))).toMatch(/llama3\.1-8b +starting[\s\S]*Starting: not ready yet, try again when it is/);
  });
});

describe("keys", () => {
  test("arrows move and wrap; Home, End and pages stay inside the list", () => {
    expect(press(PAYG, "<down><enter>").id).toBe("deepseek-v4-pro");
    expect(press(PAYG, "<up><enter>").id).toBe("qwen4-35b-a3b");
    expect(press(PAYG, "<end><down>").id).toBe("deepseek-v4.1-flash");
    expect(press(PAYG, "<end><home>").id).toBe("deepseek-v4.1-flash");
    expect(press(PAYG, "<pgdn><pgdn><pgdn>").id).toBe("qwen4-35b-a3b");
    expect(press(PAYG, "<end><pgup><pgup><pgup>").id).toBe("deepseek-v4.1-flash");
  });
  test("Right opens the options, Left closes them; Enter starts the highlighted row", () => {
    expect(press(PLAN, "<enter>").done).toBe(PLAN.defaultIndex);
    expect(press(PLAN, "<right><enter>").done).toBe(PLAN.defaultIndex);
    expect(press(PAYG, "<right><down><enter>").id).toBe("deepseek-v4.1-flash-fast");
    expect(press(PAYG, "<right><right><down><enter>").id).toBe("deepseek-v4.1-flash-india");
    const closed = press(PAYG, "<right><down><down><left>");
    expect(closed.id).toBe("deepseek-v4.1-flash");
    expect(shownIds(PAYG, closed.state)).toEqual(shownIds(PAYG, firstState(PAYG)));
    expect(press(PAYG, "<down><down><right>").state.open).toEqual([]);
  });
  test("every model can be reached with the arrows and with a search for its id", () => {
    for (const [, menu] of MENUS.slice(0, 2)) {
      let state = firstState(menu);
      const seen = new Set<string>();
      for (let i = 0; i < menu.items.length; i++) {
        seen.add(menu.items[state.cursor]!.id!);
        state = press(menu, "<right><down>", state).state;
        // Right on an open model steps in by itself: come back up when that skipped a row.
        for (const id of shownIds(menu, state)) seen.add(id!);
      }
      expect(seen.size).toBe(menu.items.length);
      for (const m of menu.items) {
        const found = press(menu, m.id!).state;
        const rows = visibleRows(menu, found).filter((r) => r.match).map((r) => menu.items[r.item]!.id);
        expect(rows.includes(m.id) || rows.includes(menu.items[m.parent ?? 0]!.id)).toBe(true);
      }
    }
  });
  test("Esc clears the search, then cancels; Ctrl+C cancels at once", () => {
    const searching = press(PAYG, "glm").state;
    const cleared = escape(PAYG, searching);
    expect(cleared.done).toBeUndefined();
    expect(cleared.state.query).toBe("");
    expect(PAYG.items[cleared.state.cursor]!.id).toBe("glm-5.3");
    expect(escape(PAYG, cleared.state).done).toBeNull();
    expect(press(PAYG, "glm\x03").done).toBeNull();
  });
  test("clearing a search keeps the option it found in view", () => {
    const cleared = escape(PAYG, press(PAYG, "1214").state).state;
    expect(PAYG.items[cleared.cursor]!.id).toBe("deepseek-v4.1-flash-1214");
    expect(shownIds(PAYG, cleared)).toContain("deepseek-v4.1-flash-1214");
  });
  test("terminal bytes: both arrow forms, Alt and unknown sequences, a lone Esc held back, wide characters", () => {
    expect(decodeKeys("\x1b[A\x1bOB\x1b[1;5C\x1b[3~\x1b[I").keys).toEqual([{ name: "up" }, { name: "down" }, { name: "right" }]);
    expect(decodeKeys("a\x1b")).toEqual({ keys: [{ name: "char", char: "a" }], rest: "\x1b" });
    expect(decodeKeys("\x1b[")).toEqual({ keys: [], rest: "\x1b[" });
    expect(decodeKeys("\u6a21\x07\n").keys).toEqual([{ name: "char", char: "\u6a21" }, { name: "enter" }]);
  });
});

describe("Enter starts only what was chosen and can start", () => {
  const hint = (menu: Menu, state: MenuState, columns = 120) => render(menu, state, { columns, rows: 60 }, MONO).trimEnd().split("\n").at(-1)!;
  const asked = press(PAYG, "<enter>").state;
  test("without a default Enter asks, and only the letter on screen starts, in either case; Enter, once or held, never does", () => {
    expect(hint(PAYG, asked)).toBe(`  Start deepseek-v4.1-flash, pay as you go?   ${asked.asked} to start   esc to cancel`);
    for (const c of "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ") {
      expect([c, step(PAYG, asked, char(c)).done]).toEqual([c, c.toLowerCase() === asked.asked ? firstState(PAYG).cursor : undefined]);
      expect(step(PAYG, asked, char(c), false).done).toBeUndefined();
    }
    const held = press(PAYG, "<enter>".repeat(200), asked);
    expect([held.done, held.state]).toEqual([undefined, asked]);
    expect(step(PAYG, asked, { name: "pause" }).done).toBeUndefined();
    expect(escape(PAYG, asked).done).toBeNull();
    expect(press(PAYG, "\x03", asked).done).toBeNull();
  });
  test("the letter: never q, n, y, i, l or o, a new one for every question, all of the others in use", () => {
    const seen = new Set<string>();
    let state = asked;
    for (let i = 0; i < 2000; i++) {
      const before = state.asked!;
      seen.add(before);
      state = press(PAYG, "<right><enter>", state).state;
      expect(state.asked).not.toBe(before);
    }
    expect([...seen].sort().join("")).toBe("abcdefghjkmprstuvwxz");
    // A resize, and Enter, keep it.
    expect(fit(PAYG, state, { columns: 40, rows: 12 }).asked).toBe(state.asked);
  });
  test("any other key only closes the question: no search, no move; y and every letter search at any other time", () => {
    const other = asked.asked === "g" ? "k" : "g";
    for (const typed of [other, "y", "q", "3", " ", "<right>", "<left>", "<down>", "<del>"]) {
      const got = press(PAYG, typed, asked);
      expect([typed, got.done, got.state]).toEqual([typed, undefined, { ...asked, asked: null, typed: keys(typed)[0]!.name === "char" }]);
      expect(step(PAYG, asked, keys(typed)[0]!).drop).toBe(true);
      expect(step(PAYG, got.state, char("y")).state.query).toBe("y");
    }
    for (const menu of [PAYG, PLAN]) expect(press(menu, "hy4").id).toBe("hy4-flash");
    expect([press(PLAN, "y").done, press(PLAN, "y").state.query]).toEqual([undefined, "y"]);
  });
  test("the exact id, who pays and the key that starts are on screen at every size, for every model", () => {
    for (const columns of [120, 80, 60, 40]) for (const rows of [40, 24, 12]) PAYG.items.forEach((m, cursor) => {
      const open = m.parent === null ? [] : [m.parent];
      const state = fit(PAYG, { ...firstState(PAYG), cursor, open, asked: "k" }, { columns, rows });
      const lines = render(PAYG, state, { columns, rows }, MONO).split("\n");
      const from = lines.map((l) => l.startsWith("  Start ")).lastIndexOf(true);
      expect({ columns, rows, says: lines.slice(from).map((l) => l.trim()).join(" ").replace(/ +/g, " ") }).toEqual({ columns, rows, says: `Start ${m.id}, pay as you go? k to start esc to cancel` });
      expect(lines.length).toBeLessThanOrEqual(rows);
      expect(Math.max(...lines.map((l) => Bun.stringWidth(l)))).toBeLessThanOrEqual(columns);
    });
  });
  const PLAINLY = { TERM: "xterm", NO_COLOR: "1" };
  const other = (letter: string) => (letter === "k" ? "h" : "k");
  test("in the terminal: a closed question drops the rest of the burst; Enters keep it; only its letter, alone, starts", async () => {
    const x = terminal({ env: PLAINLY });
    let picked: number | null | undefined;
    const menu = runMenu(PAYG, x.t).then((p) => (picked = p));
    await x.until("to cancel");
    const ask = async () => {
      const from = x.text().length;
      x.t.input.write("\r");
      await x.until(" to start", from);
      return letterOn(x.text());
    };
    const first = await ask();
    for (let i = 0; i < 5; i++) x.t.input.write("\r");
    Object.assign(x.t.output, { columns: 60, rows: 20 });
    x.t.output.emit("resize");
    expect(letterOn(x.text())).toBe(first);
    x.t.input.write(`${first}\r`); // with something else in the same read: a no
    for (const part of ["kimi", "\r", first, "\x1b[B", "\r"]) x.t.input.write(part);
    await Bun.sleep(150);
    expect(picked).toBeUndefined();
    expect(x.text().split("\x1b[H").at(-1)).toContain("Type to search");
    const second = await ask();
    expect(second).not.toBe(first);
    x.t.input.write(second.toUpperCase());
    expect(await menu).toBe(firstState(PAYG).cursor);
  });
  test("in the terminal: a marked paste is used up to its closing mark, wherever the marks are split and however late the rest comes", async () => {
    for (const open of [false, true]) for (const parts of [["\x1b[20", "0~kimi\r\x1b[201~"], ["\x1b[200~kimi\r", "y\r\x1b[20", "1~"], ["\x1b[200~", "kimi", "\r", "\x1b", "[201~"]]) {
      const x = terminal({ env: PLAINLY });
      let picked: number | null | undefined;
      const menu = runMenu(PAYG, x.t).then((p) => (picked = p));
      await x.until("to cancel");
      if (open) {
        x.t.input.write("\r");
        await x.until(" to start");
      }
      for (const part of parts) {
        x.t.input.write(part);
        await Bun.sleep(90);
      }
      expect([open, parts, picked]).toEqual([open, parts, undefined]);
      const screen = x.text().split("\x1b[H").at(-1)!;
      expect(screen).toContain(open ? "Type to search" : "kimi");
      expect(screen).not.toMatch(/200~|201~|\[20/);
      x.t.input.write("\x03");
      await menu;
    }
  });
  test("the question outside the menu: its letter alone is a yes; Enter waits; anything else, and what follows it, is a no", async () => {
    const q = "deepseek-v4-pro is pay-as-you-go (charged per use), not part of your plan. Use it?";
    for (const env of [PLAINLY, { TERM: "dumb" }]) for (const columns of env.TERM === "dumb" ? [40] : [40, 120]) {
      const cases: [(l: string) => string[], boolean][] = [
        [(l) => [l], true], [(l) => ["\r", "\r", l.toUpperCase()], true],
        [(l) => [other(l), l], false], [(l) => [`${l}\r`], false], [() => ["y", "\r"], false], [() => ["\x1b"], false], [() => ["\x03"], false],
        [(l) => ["\x1b[20", "0~", l, "\r", "\x1b[201", "~"], false],
      ];
      for (const [typed, want] of cases) {
        const before = signalCounts();
        const x = terminal({ env, columns });
        const answer = askLetter(q, x.t);
        await x.until("to cancel ");
        const shown = strip(x.text());
        expect(shown.replace(/\s+/g, " ")).toMatch(/^deepseek-v4-pro is pay-as-you-go .* Use it\? [a-z] to start esc to cancel $/);
        expect(Math.max(...shown.split("\r\n").map((l) => l.length))).toBeLessThanOrEqual(columns);
        for (const part of typed(letterOn(shown.replace(/\s+/g, " ")))) x.t.input.write(part);
        expect([env.TERM, columns, String(typed), await answer]).toEqual([env.TERM, columns, String(typed), want]);
        expectRestored(x, before);
        expect(x.t.input.read()).toBeNull();
        if (env.TERM === "dumb") expect(x.text()).not.toContain("\x1b");
      }
    }
    expect(await askLetter(q, terminal({ tty: false }).t)).toBe(false);
  }, 30_000);
  test("without a default one Enter starts nothing; a move is a choice, a number or a search is confirmed with the letter", () => {
    for (const early of ["<enter>", "<enter><enter>", "<right><enter>", " <enter>", "\u6a21<del><enter>"]) expect([early, press(PAYG, early).done]).toEqual([early, undefined]);
    for (const columns of [120, 60, 40]) {
      expect(hint(PAYG, firstState(PAYG), columns)).toContain("\u2191\u2193 choose");
      expect(hint(PAYG, firstState(PAYG), columns)).not.toContain("start");
    }
    for (const [typed, id] of [["<down><up><enter>", "deepseek-v4.1-flash"], ["<end><home><pgdn><pgup><enter>", "deepseek-v4.1-flash"], ["<enter><down><down><enter>", "deepseek-v4-pro"]] as const) {
      expect(PAYG.items[press(PAYG, typed).done!]!.id).toBe(id);
    }
    // Once anything was typed, moving, clearing the search or closing the question does not bring the plain Enter back.
    for (const [typed, id] of [["1<enter>", "deepseek-v4.1-flash"], ["nemotron<enter>", "nemotron-3-ultra-550b-a55b"], ["2<down><enter>", "ergo-1.0"], ["gemma<down><enter>", "gemma-4-31b-it"], ["k<del><down><enter>", "deepseek-v4-pro"], ["<enter>3<down><enter>", "deepseek-v4-pro"]] as const) {
      const got = press(PAYG, typed);
      expect([typed, got.done, got.id, got.state.asked !== null]).toEqual([typed, undefined, id, true]);
      expect(press(PAYG, `${typed}<yes>`).id).toBe(id);
      expect(press(PAYG, `${typed}<yes>`).done).toBe(got.state.cursor);
    }
    expect(press(PAYG, "<down><enter>", escape(PAYG, press(PAYG, "glm-5.3").state).state).done).toBeUndefined();
    expect(hint(PAYG, press(PAYG, "<down>").state)).toContain("\u21b5 start");
  });
  test("only a row paid from the balance is confirmed after typing: not a plan's, not one's own, not with --yes, nor one asked about later", () => {
    const own = models({ own: true });
    const mixed = modelMenu(own);
    expect(mixed.defaultIndex).toBeGreaterThanOrEqual(0);
    expect(press(mixed, "qwen3-coder<enter>").id).toBe("qwen3-coder-30b");
    expect(press(mixed, "qwen3-coder<enter>").done).toBe(mixed.defaultIndex);
    expect([press(mixed, "kimi<enter>").done, press(mixed, "kimi<enter><yes>").id]).toEqual([undefined, "kimi-k3.1-pro"]);
    expect(press(modelMenu(models(), "claude", true), "kimi<enter>").done).toBeDefined();
    expect(press(PLAN, "kimi<enter>").done).toBeDefined();
    // pickModel asks about this one when the menu has closed.
    expect(press(PLAN, "gemma<enter>").done).toBeDefined();
    expect(PLAN.items.some((m) => m.pays)).toBe(false);
  });
  const PASTES = ["yes\r", "ye\r", "kimi\r", "yes\n", "3\r", "y es\r", "kimi\r\r", "\x1b[B\r"];
  /** One read of the terminal, as the menu handles it. */
  const read = (menu: Menu, state: MenuState, text: string) => {
    const all = decodeKeys(text).keys;
    return all.reduce<{ state: MenuState; done?: number | null; drop?: true }>((r, key) => (r.done === undefined && !r.drop ? step(menu, r.state, key, all.length === 1) : r), { state });
  };
  test("text and Enter in one read only ask, or close the question when it is open; then only its letter starts it", () => {
    for (const text of PASTES) expect([text, read(PAYG, asked, text)]).toEqual([text, { state: { ...asked, asked: null, typed: !text.startsWith("\x1b") }, drop: true }]);
    for (const from of [firstState(PAYG), press(PAYG, "<down>").state]) for (const text of PASTES) {
      const got = read(PAYG, from, text);
      const found = visibleRows(PAYG, got.state).length > 0;
      expect([text, got.done, got.state.asked !== null]).toEqual([text, undefined, found]);
      if (!found) continue; // "yes" matches no model
      const again = read(PAYG, read(PAYG, got.state, "\r").state, "\r");
      expect([text, again.done, again.state]).toEqual([text, undefined, got.state]);
      expect(read(PAYG, got.state, got.state.asked!).done).toBe(got.state.cursor);
      expect(escape(PAYG, got.state).done).toBeNull();
      expect(render(PAYG, got.state, WIDE, MONO)).toContain(`Start ${PAYG.items[got.state.cursor]!.id}, pay as you go?   ${got.state.asked} to start   esc to cancel`);
    }
    const slow = read(PAYG, read(PAYG, firstState(PAYG), "kimi").state, "\r");
    expect([slow.done, slow.state.asked !== null]).toEqual([undefined, true]);
    expect(read(PAYG, slow.state, slow.state.asked!).done).toBe(PAYG.items.findIndex((m) => m.id === "kimi-k3.1-pro"));
    expect(read(PLAN, firstState(PLAN), "3\r").done).toBe(visibleRows(PLAN, firstState(PLAN))[2]!.item);
  });
  test("in the terminal: those pastes start nothing, whole or marked and split over reads", async () => {
    for (const open of [false, true]) for (const text of PASTES.slice(0, 5)) for (const split of [false, true]) {
      const x = terminal();
      let picked: number | null | undefined;
      const menu = runMenu(PAYG, x.t).then((p) => (picked = p));
      await x.until("to cancel");
      if (open) {
        x.t.input.write("\r");
        await x.until(" to start");
      }
      for (const part of split ? ["\x1b[200~", ...text, "\x1b[201~"] : [text]) {
        x.t.input.write(part);
        await Bun.sleep(3);
      }
      await Bun.sleep(10);
      expect([open, text, split, picked]).toEqual([open, text, split, undefined]);
      x.t.input.write("\x03");
      await menu;
      expect(count(x.text(), "\x1b[?2004l")).toBe(1);
    }
  });
  test("a marked paste still searches; a real Enter after it asks, and the letter starts what it found", async () => {
    const x = terminal();
    const picked = runMenu(PAYG, x.t);
    await x.until("to cancel");
    x.t.input.write("\x1b[200~kimi\r\x1b[201~");
    await x.until("1 match");
    x.t.input.write("\r");
    await x.until(" to start");
    x.t.input.write(letterOn(strip(x.text())));
    expect(PAYG.items[(await picked)!]!.id).toBe("kimi-k3.1-pro");
  });
  test("with a default Enter starts at once: a plan, or a ready machine of the organization", () => {
    const own = modelMenu(classifyModels({ data: [{ id: "mine", owned_by: "org" }, { id: "paid", execution_mode: "managed_inference" }] }));
    for (const menu of [PLAN, own]) {
      expect(press(menu, "<enter>").done).toBe(menu.defaultIndex);
      expect(hint(menu, firstState(menu))).toContain("\u21b5 start");
    }
  });
  test("a row that cannot be used is readable but never starts: moved to, by number, by search; its reason and the way back show", () => {
    for (const [word, reason] of [["glm-5.4", "Unavailable: Not in your plan"], ["llama", "Starting: not ready yet, try again when it is"]] as const) {
      const at = PLAN.items.findIndex((m) => m.id!.startsWith(word));
      const number = visibleRows(PLAN, firstState(PLAN)).find((r) => r.item === at)!.number;
      const moved = { ...firstState(PLAN), cursor: at };
      for (const typed of [`${word}<enter>`, `${word}<enter><enter><enter>`, `${number}<enter>`]) {
        const got = press(PLAN, typed);
        expect([typed, got.done, got.state.cursor]).toEqual([typed, undefined, at]);
        expect(hint(PLAN, got.state)).toContain("This one cannot start now");
      }
      expect(press(PLAN, "<enter>", moved).done).toBeUndefined();
      for (const columns of [120, 80, 60, 40]) {
        const searched = press(PLAN, `${word}<enter>`).state;
        expect(render(PLAN, searched, { columns, rows: 40 }, MONO).replace(/\s+/g, " ")).toContain(reason);
        expect(hint(PLAN, searched, columns)).toContain("esc to see all models");
        expect(hint(PLAN, searched, columns)).not.toContain("\u21b5");
        expect(hint(PLAN, moved, columns)).toContain("esc to cancel");
        expect(hint(PLAN, moved, columns)).not.toContain("\u21b5");
      }
      const back = escape(PLAN, press(PLAN, `${word}<enter>`).state);
      expect(back.done).toBeUndefined();
      expect(shownIds(PLAN, back.state).length).toBeGreaterThan(1);
      expect(press(PLAN, "<home><enter>", back.state).done).toBe(0);
    }
  });
  test("every row blocked: nothing starts by any key, and the hint line says so; the start row is never a blocked one otherwise", () => {
    const none = modelMenu(classifyModels({ data: [{ id: "a", owned_by: "org", available: false }, { id: "b", execution_mode: "managed_inference", available: false }] }));
    for (const typed of ["<enter>", "<down><enter>", "<up><enter>", "1<enter>", "2<enter>", "b<enter>"]) expect([typed, press(none, typed).done]).toEqual([typed, undefined]);
    for (const columns of [120, 40]) expect(hint(none, firstState(none), columns)).toMatch(/None can start now.*esc to cancel/);
    const some = modelMenu(classifyModels({ data: [{ id: "a", execution_mode: "managed_inference", available: false }, { id: "b", execution_mode: "managed_inference" }] }));
    expect(some.items[firstState(some).cursor]!.id).toBe("b");
  });
  test("the numbered list refuses the same rows with the same reason and asks again", async () => {
    const x = terminal({ tty: false });
    const picked = runMenu(PLAN, x.t);
    await x.until("to cancel");
    x.t.input.write(`${PLAN.items.findIndex((m) => m.id === "glm-5.4") + 1}\n`);
    await x.until("GLM-5.4 cannot be started. Unavailable: Not in your plan. Choose another number.");
    x.t.input.write("2\n");
    expect(await picked).toBe(1);
  });
});

describe("what is chosen is what the tool gets", () => {
  const list = models();
  const body = { data: [...OFFERS.map((o) => ({ id: o.id, execution_mode: "managed_inference", context_length: o.context })), ...PINS.map((p) => ({ id: p.id, execution_mode: "managed_inference", context_length: p.context, manthan_base_model: p.base, ...p.pin }))] };
  const start = async (client: string, id: string) => {
    let env: Record<string, string> = {};
    const io: LaunchIO = {
      interactive: true, log: () => {}, confirm: async () => false,
      // The person's own keys: the id is searched for, then Enter and the letter shown.
      choose: async (menu) => {
        const { state } = press(menu, id);
        const at = visibleRows(menu, state).findIndex((r) => menu.items[r.item]!.id === id);
        const now = visibleRows(menu, state).findIndex((r) => r.item === state.cursor);
        return press(menu, `${"<down>".repeat(at - now)}<enter><yes>`, state).done ?? null;
      },
    };
    await launch(parseLaunchArgs([client]), {
      apiBase: "https://api.example.com", apiKey: "k", openCodeMajor: () => 1, resolve: () => "/bin/tool",
      fetchImpl: Object.assign(async (url: string | URL | Request) => (String(url).endsWith("/v1/models") ? Response.json(body) : new Response("{}", { status: 404 })), { preconnect: () => {} }),
      run: async (_exe, _args, e) => ((env = e), 0),
    }, io);
    return env;
  };
  for (const { id, contextTokens } of list) {
    test(`${id}`, async () => {
      const claude = await start("claude", id);
      const slots = ["ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"];
      expect(slots.map((k) => claude[k])).toEqual(slots.map(() => `anthropic.manthan.${id}`));
      expect(claude.CLAUDE_CODE_MAX_CONTEXT_TOKENS).toBe(String(contextTokens));
      const open = JSON.parse((await start("opencode", id)).OPENCODE_CONFIG_CONTENT!);
      expect(open.model).toBe(`manthan/${id}`);
      expect(open.provider.manthan.models[id].limit.context).toBe(contextTokens);
    });
  }
});

describe("search, numbers and q", () => {
  test("by name, id, maker or option; words in any order; punctuation is forgiven", () => {
    expect(shownIds(PAYG, press(PAYG, "moonshot").state)).toEqual(["kimi-k3.1-pro"]);
    expect(shownIds(PAYG, press(PAYG, "a3b").state)).toEqual(["qwen4-35b-a3b"]);
    expect(shownIds(PAYG, press(PAYG, "flash glm").state)).toEqual(["glm-5.3-flash"]);
    expect(press(PAYG, "glm5.3").id).toBe("glm-5.3");
    expect(shownIds(PAYG, press(PAYG, "nothing like it").state)).toEqual([]);
    expect(press(PAYG, "nothing like it<enter>").done).toBeUndefined();
  });
  test("a search only an option answers opens its model, highlights the option and hides the others", () => {
    const { state } = press(PAYG, "india");
    expect(shownIds(PAYG, state)).toEqual(["deepseek-v4.1-flash", "deepseek-v4.1-flash-india", "glm-5.3-flash", "glm-5.3-flash-india"]);
    expect(press(PAYG, "india<enter><yes>").id).toBe("deepseek-v4.1-flash-india");
    expect(strip(render(PAYG, state, WIDE, COLOUR))).toContain("2 matches");
  });
  test("a whole number that is a row's number moves there and the list, so its numbers, stays put", () => {
    for (const r of visibleRows(PAYG, firstState(PAYG))) expect(press(PAYG, `${r.number}<enter><yes>`).done).toBe(r.item);
    const open = press(PAYG, "<right>").state;
    for (const r of visibleRows(PAYG, open)) expect(press(PAYG, `${r.number}<enter><yes>`, open).done).toBe(r.item);
    expect(shownIds(PAYG, press(PAYG, "3").state)).toEqual(shownIds(PAYG, firstState(PAYG)));
    expect(press(PAYG, "3<down><enter><yes>").id).toBe("gemma-4-26b-a4b-it");
  });
  test("any other digits search, and rows then have no number to mistake them for", () => {
    expect(press(PAYG, "5.3").id).toBe("glm-5.3");
    expect(press(PAYG, "1214<enter><yes>").id).toBe("deepseek-v4.1-flash-1214");
    expect(press(PAYG, "31b<enter><yes>").id).toBe("gemma-4-31b-it");
    expect(visibleRows(PAYG, press(PAYG, "5.3").state).every((r) => r.number === null)).toBe(true);
    expect(press(PAYG, "12<del><enter><yes>").done).toBe(0);
  });
  test("q on an empty search cancels, with Enter or after a pause; more letters search instead", () => {
    expect(press(PAYG, "q<enter>").done).toBeNull();
    const waiting = press(PAYG, "q").state;
    expect(step(PAYG, waiting, { name: "pause" }).done).toBeNull();
    expect(escape(PAYG, waiting).done).toBeNull();
    expect(render(PAYG, waiting, WIDE, MONO)).toContain("to cancel");
    expect(press(PAYG, "qwen<enter><yes>").id).toBe("qwen4-35b-a3b");
    expect(step(PAYG, press(PAYG, "qw").state, { name: "pause" }).done).toBeUndefined();
  });
  test("the coding tool menu: arrows, numbers and q, no search", () => {
    const tools = clientMenu();
    expect(press(tools, "2<enter>").done).toBe(1);
    expect(press(tools, "<down><enter>").done).toBe(1);
    expect(press(tools, "q").done).toBeNull();
    expect(press(tools, "x9<enter>").done).toBe(0);
    expect(render(tools, firstState(tools), WIDE, MONO)).not.toContain("search");
  });
});

describe("drawing", () => {
  const typed = ["", "<right>", "<right><down><down>", "<end>", "india", "5.3", "7", "q", "zzz", "\u6a21\u578b"];
  test("no line is wider than the window and no screen taller, at any size; the highlighted row is always shown", () => {
    for (const [name, menu] of MENUS) for (const columns of [120, 80, 60, 40, 24]) for (const rows of [60, 24, 12]) for (const t of typed) {
      const size = { columns, rows };
      const { state } = press(menu, t, undefined, size);
      const lines = strip(render(menu, state, size, COLOUR)).split("\n");
      const widest = Math.max(...lines.map((l) => Bun.stringWidth(l)));
      expect({ name, size, t, ok: widest <= columns && lines.length <= rows }).toEqual({ name, size, t, ok: true });
      if (visibleRows(menu, state).length) expect(lines.filter((l) => l.includes("❯"))).toHaveLength(1);
    }
  });
  test("who pays for the highlighted row is always on screen, however far the list scrolled; prices always say per 1M tokens", () => {
    for (const menu of [PAYG, PLAN]) for (const columns of [120, 80, 60, 40]) for (const rows of [30, 24, 18, 12]) {
      let state = fit(menu, firstState(menu), { columns, rows });
      for (let i = 0; i < menu.items.length; i++) {
        const lines = render(menu, state, { columns, rows }, MONO).split("\n");
        const row = lines.findIndex((l) => l.includes("❯"));
        const heading = lines.slice(0, row).reverse().find((l) => menu.sections.some((s) => l.startsWith(`  ${s.title}`)));
        const { title, notes } = menu.sections[menu.items[state.cursor]!.section]!;
        expect({ columns, rows, i, title: heading?.startsWith(`  ${title}`) }).toEqual({ columns, rows, i, title: true });
        if (notes.length && columns >= 60) expect(heading).toContain("per 1M tokens");
        state = fit(menu, step(menu, state, { name: "down" }).state, { columns, rows });
      }
    }
  });
  test("columns go in order: cached first, then context, then output; figures stay right-aligned", () => {
    const titles = (columns: number) => strip(render(PAYG, firstState(PAYG), { columns, rows: 40 }, COLOUR)).split("\n").find((l) => l.includes("Input"))!.match(/Context|Input|Cached|Output/g);
    expect(titles(120)).toEqual(["Context", "Input", "Cached", "Output"]);
    expect(titles(80)).toEqual(["Context", "Input", "Output"]);
    expect(titles(60)).toEqual(["Input", "Output"]);
    expect(titles(40)).toEqual(["Input"]);
    const rows = strip(render(PAYG, firstState(PAYG), WIDE, COLOUR)).split("\n").filter((l) => /^ +(❯ )? *\d+ /.test(l));
    expect(new Set(rows.map((l) => Bun.stringWidth(l))).size).toBe(1);
  });
  test("mixed currencies and finer rates keep every digit and line up on the point", () => {
    const list = withHostedFacts(classifyModels({ data: ["a", "b", "c"].map((id) => ({ id, execution_mode: "managed_inference" })) }), hostedFactsFrom({ offers: [
      { id: "a", displayName: "A", rates: micros([0.056, 0.01, 1.234567], "USD") }, { id: "b", displayName: "\u901a\u4e49 B", rates: micros([123456.78, 1, 2]) }, { id: "c", displayName: "C", rates: micros([5, 1, 2]) }] }));
    const menu = modelMenu(list);
    const rows = strip(render(menu, firstState(menu), WIDE, COLOUR)).split("\n").filter((l) => /^ +(❯ )? *\d+ .*[$\u20b9]/.test(l));
    expect(rows).toHaveLength(3);
    expect(rows[0]).toContain("$0.056");
    expect(rows[1]).toContain("\u20b91,23,456.78");
    const point = (l: string) => { const upTo = l.slice(0, l.search(/[$\u20b9]/)); return Bun.stringWidth(upTo + l.slice(upTo.length).split(".")[0]); };
    expect(new Set(rows.map(point)).size).toBe(1);
  });
  test("a short window scrolls, says how much more there is, and shows a model's options when they open", () => {
    const size = { columns: 100, rows: 18 };
    expect(render(PAYG, press(PAYG, "", undefined, size).state, size, MONO)).toMatch(/─ ↓ \d+ more/);
    expect(render(PAYG, press(PAYG, "<end>", undefined, size).state, size, MONO)).toMatch(/─ ↑ \d+ more/);
    const open = render(PAYG, press(PAYG, "7<right>", undefined, size).state, size, MONO);
    expect(open).toContain("├ 1M context");
    expect(open).toContain("└ India only");
  });
  test("a blank line stays above the keys when the window has room, also under a reason", () => {
    for (const id of ["glm-5.4", "llama"]) for (const size of [{ columns: 80, rows: 24 }, { columns: 100, rows: 30 }]) {
      const { state } = press(PLAN, `${id}<enter>`, undefined, size);
      expect(render(PLAN, state, size, MONO).split("\n").at(-2)).toBe("");
    }
  });
  test("searching keeps the detail area where it was", () => {
    const rule = (t: string) => render(PAYG, press(PAYG, t).state, WIDE, MONO).split("\n").findIndex((l) => l.includes("────"));
    expect(rule("kimi")).toBe(rule(""));
  });
  test("without colour there is no escape code and the marker shows the row; the accent needs 256 colours", () => {
    expect(render(PLAN, firstState(PLAN), WIDE, MONO)).not.toContain("\x1b");
    expect(render(PLAN, firstState(PLAN), WIDE, MONO)).toContain("❯");
    expect(lookFor({ TERM: "xterm-256color", NO_COLOR: "1" })).toEqual(MONO);
    expect(lookFor({ TERM: "xterm" })).toEqual({ colour: true, accent: false });
    expect(render(PLAN, firstState(PLAN), WIDE, { colour: true, accent: false })).not.toContain("38;5");
  });
  test("nothing a server sends can move the cursor", () => {
    const menu = modelMenu(classifyModels({ data: [{ id: "bad\x1b[2Jid\x07", owned_by: "org" }] }));
    expect(render(menu, firstState(menu), WIDE, MONO)).not.toMatch(/\x1b|\x07/);
    expect(plainMenu(menu, 80).join("")).not.toMatch(/\x1b|\x07/);
    expect(menu.items[0]!.id).toBe("bad\x1b[2Jid\x07");
  });
  test("the line left behind names the model, its id and its price", () => {
    expect(doneLine(PAYG, 0, 120, MONO)).toBe("Model  DeepSeek V4.1 Flash · deepseek-v4.1-flash · \u20b95.45 in, \u20b921.79 out per 1M");
    expect(doneLine(PAYG, 1, 120, MONO)).toContain("DeepSeek V4.1 Flash · Fast · deepseek-v4.1-flash-fast");
    expect(doneLine(PLAN, 0, 120, MONO)).toContain("included in your plan");
    expect(doneLine(PAYG, 0, 50, MONO)).toBe("Model  DeepSeek V4.1 Flash · deepseek-v4.1-flash");
  });
});

describe("the numbered list", () => {
  test("every model and option has its own number and shows its id, in the same sections; no escape codes", () => {
    for (const [, menu] of MENUS.slice(0, 2)) for (const columns of [120, 80, 60, 40, 30]) {
      const lines = plainMenu(menu, columns);
      const text = lines.join("\n");
      expect(text).not.toContain("\x1b");
      expect(Math.max(...lines.map((l) => Bun.stringWidth(l)))).toBeLessThanOrEqual(columns);
      expect(lines.flatMap((l) => /^ +(\d+)\. /.exec(l)?.[1] ?? [])).toEqual(menu.items.map((_, i) => String(i + 1)));
      const whole = text.replace(/\n +/g, ""); // a very narrow window breaks a long id over two lines
      for (const m of menu.items) expect(columns >= 40 ? text : whole).toContain(m.id!);
      expect(text).toContain("Pay as you go");
    }
    expect(plainMenu(PLAN, 120).join("\n")).toContain("Unavailable: Not in your plan");
  });
});

/** A made-up terminal: records what is written and whether raw mode is on. */
function terminal(over: { tty?: boolean; env?: NodeJS.ProcessEnv; columns?: number; rows?: number } = {}) {
  const input: MenuInput & PassThrough = Object.assign(new PassThrough(), { isTTY: over.tty ?? true, isRaw: false, setRawMode(on: boolean) { input.isRaw = on; return input; } });
  let text = "";
  let failOn = "";
  const output: MenuOutput & PassThrough = Object.assign(new PassThrough(), { isTTY: over.tty ?? true, columns: over.columns ?? 100, rows: over.rows ?? 30 });
  output.write = (chunk: unknown): boolean => {
    if (failOn && String(chunk).includes(failOn)) {
      failOn = "";
      throw new Error("screen went away");
    }
    text += String(chunk);
    return true;
  };
  const until = async (want: string, from = 0) => {
    for (let i = 0; i < 400 && !text.slice(from).includes(want); i++) await Bun.sleep(5);
    expect(text.slice(from)).toContain(want);
  };
  return { t: { input, output, env: over.env ?? { TERM: "xterm-256color" } }, text: () => text, until, fail: (on: string) => { failOn = on; } };
}
const count = (s: string, part: string) => s.split(part).length - 1;
function expectRestored(x: ReturnType<typeof terminal>, signals: number[]) {
  expect(x.t.input.isRaw).toBe(false);
  expect(x.t.input.isPaused()).toBe(true);
  expect(x.t.input.listenerCount("data")).toBe(0);
  expect((x.t.output as EventEmitter).listenerCount("resize")).toBe(0);
  expect(signalCounts()).toEqual(signals);
  for (const [on, off] of [["\x1b[?1049h", "\x1b[?1049l"], ["\x1b[?25l", "\x1b[?25h"], ["\x1b[?7l", "\x1b[?7h"], ["\x1b[?2004h", "\x1b[?2004l"]] as const) expect(count(x.text(), off)).toBe(count(x.text(), on));
}
const signalCounts = () => ["SIGINT", "SIGTERM", "SIGHUP", "exit"].map((s) => process.listenerCount(s));

describe("the terminal", () => {
  test("a pick clears the menu, leaves one line and restores the terminal", async () => {
    const before = signalCounts();
    const x = terminal();
    const picked = runMenu(PAYG, x.t);
    await x.until("to cancel");
    expect(x.t.input.isRaw).toBe(true);
    x.t.input.write("\x1b[B");
    await x.until("deepseek-v4-pro");
    x.t.input.write("\r");
    expect(PAYG.items[(await picked)!]!.id).toBe("deepseek-v4-pro");
    expectRestored(x, before);
    expect(strip(x.text().split("\x1b[?1049l")[1]!)).toBe("Model  DeepSeek V4 Pro · deepseek-v4-pro · \u20b9132.77 in, \u20b9265.53 out per 1M\n");
  });
  for (const [name, bytes] of [["Ctrl+C", "\x03"], ["Esc", "\x1b"], ["q, then a pause", "q"], ["q and Enter", "q\r"]] as const) {
    test(`${name} cancels, leaves nothing behind and restores the terminal`, async () => {
      const before = signalCounts();
      const x = terminal();
      const picked = runMenu(PAYG, x.t);
      await x.until("to cancel");
      x.t.input.write(bytes);
      expect(await picked).toBeNull();
      expectRestored(x, before);
      expect(x.text().endsWith("\x1b[?1049l")).toBe(true);
    });
  }
  test("a failure while drawing restores the terminal and is passed on", async () => {
    const before = signalCounts();
    const x = terminal();
    const picked = runMenu(PAYG, x.t).catch((e: unknown) => e);
    await x.until("to cancel");
    x.fail("\x1b[?2026h");
    x.t.input.write("\x1b[B");
    expect(String(await picked)).toContain("screen went away");
    expectRestored(x, before);
  });
  test("what comes with the answer is dropped, also in further reads; what is typed later stays for the coding tool", async () => {
    for (const [over, answer] of [[{}, ["kimi", "\r"]], [{ env: { TERM: "dumb" } }, ["2\n"]]] as const) {
      const before = signalCounts();
      const x = terminal(over);
      const picked = runMenu(PAYG, x.t);
      await x.until("to cancel");
      if (answer.length > 1) {
        x.t.input.write(answer[0]);
        await x.until("1 match");
      }
      x.t.input.write(answer.at(-1)!);
      await x.until(" to start");
      x.t.input.write(letterOn(strip(x.text())));
      for (const part of ["write a file\r", "rm it\r", "y\r", "not finished"]) x.t.input.write(part);
      expect(await picked).not.toBeNull();
      expectRestored(x, before);
      expect(x.t.input.read()).toBeNull();
      x.t.input.write("typed later");
      expect(String(x.t.input.read())).toBe("typed later");
    }
  });
  test("Ctrl+C right after the answer still cancels", async () => {
    const x = terminal();
    const picked = runMenu(PLAN, x.t);
    await x.until("to cancel");
    x.t.input.write("\r");
    x.t.input.write("\x03");
    expect(await picked).toBeNull();
  });
  test.skipIf(process.platform === "win32")("a real terminal and a coding tool: the rest of a paste never reaches it, later typing does", async () => {
    const dir = mkdtempSync(join(tmpdir(), "launch-rest-"));
    try {
      const tool = join(dir, "tool");
      writeFileSync(tool, `#!${process.execPath}\nprocess.stdin.setRawMode(true); let got = ""; process.stdin.on("data", (d) => { got += d; if (got.endsWith("~")) { process.stdin.setRawMode(false); console.log("GOT " + JSON.stringify(got)); process.exit(0); } }); console.log("TOOL OPEN");`);
      chmodSync(tool, 0o755);
      const main = join(dir, "main.ts");
      writeFileSync(main, `import { runMenu } from ${JSON.stringify(join(import.meta.dir, "launch-menu.ts"))};
import { launch, parseLaunchArgs } from ${JSON.stringify(join(import.meta.dir, "manthan-launch.ts"))};
const data = ["one", "two"].map((id) => ({ id, execution_mode: "managed_inference", manthan_usage_weight: 1, default: id === "one" }));
const fetchImpl = async (url) => (String(url).endsWith("/v1/models") ? Response.json({ data }) : new Response("{}", { status: 404 }));
process.exit(await launch(parseLaunchArgs(["claude"]), { apiBase: "https://api.example.com", apiKey: "k", fetchImpl, resolve: () => ${JSON.stringify(tool)} }, { interactive: true, log: console.log, confirm: async () => false, choose: (m) => runMenu(m, { input: process.stdin, output: process.stdout, env: process.env }) }));`);
      for (const [TERM, answer] of [["xterm-256color", "\r"], ["dumb", "2\n"]] as const) {
        let text = "";
        const child = Bun.spawn([process.execPath, main], { env: { PATH: process.env.PATH, HOME: dir, TERM }, terminal: { cols: 100, rows: 30, data: (_t, d) => { text += Buffer.from(d).toString(); } } });
        const until = async (want: string) => {
          for (let i = 0; i < 1500 && !text.includes(want); i++) await Bun.sleep(10);
          expect(text).toContain(want);
        };
        await until("to cancel");
        child.terminal!.write(answer);
        child.terminal!.write("write a file\rrm it\ry\rnot finished");
        await until("TOOL OPEN");
        child.terminal!.write("typed later~");
        await until("GOT");
        expect(text).toContain('GOT "typed later~"');
        expect(await child.exited).toBe(0);
        child.terminal!.close();
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 60_000);
  test("a resize redraws to the new size in one write", async () => {
    const x = terminal();
    const picked = runMenu(PAYG, x.t);
    await x.until("Cached");
    const from = x.text().length;
    Object.assign(x.t.output, { columns: 60, rows: 20 });
    x.t.output.emit("resize");
    const frame = x.text().slice(from);
    expect(count(frame, "\x1b[?2026h")).toBe(1);
    expect(frame).not.toContain("Cached");
    x.t.input.write("\x03");
    await picked;
  });
  test("keys pressed before the menu is on screen start nothing", async () => {
    const x = terminal();
    x.t.input.write("\r");
    const picked = runMenu(PAYG, x.t);
    await x.until("to cancel");
    x.t.input.write("2");
    await x.until("deepseek-v4-pro");
    x.t.input.write("\r");
    await x.until(" to start");
    x.t.input.write(letterOn(strip(x.text())));
    expect(PAYG.items[(await picked)!]!.id).toBe("deepseek-v4-pro");
  });
  test("drawn only on a capable terminal of a usable size", () => {
    expect(canDraw(terminal().t)).toBe(true);
    expect(canDraw(terminal({ tty: false }).t)).toBe(false);
    expect(canDraw(terminal({ env: { TERM: "dumb" } }).t)).toBe(false);
    expect(canDraw(terminal({ columns: 30 }).t)).toBe(false);
    expect(canDraw(terminal({ rows: 6 }).t)).toBe(false);
  });
  for (const [name, over] of [["TERM=dumb", { env: { TERM: "dumb" } }], ["no terminal", { tty: false }], ["a very narrow window", { columns: 30 }]] as const) {
    test(`${name}: the numbered list, the same question as before, and no escape codes`, async () => {
      const x = terminal(over);
      const picked = runMenu(PAYG, x.t);
      await x.until("Number (q to cancel): ");
      x.t.input.write("99\n");
      await x.until("Type a number from 1 to 21.");
      x.t.input.write("2\n");
      if (x.t.input.isTTY) {
        await x.until("to cancel ", x.text().indexOf("Type a number"));
        expect(strip(x.text()).replace(/\s+/g, " ")).toMatch(/Start deepseek-v4\.1-flash-fast, pay as you go\? [a-z] to start esc to cancel $/);
        x.t.input.write(letterOn(strip(x.text())));
      }
      expect(PAYG.items[(await picked)!]!.id).toBe("deepseek-v4.1-flash-fast");
      // The question alone marks pastes, where the terminal can.
      expect(over.env ? x.text() : x.text().replace(/\x1b\[\?2004[hl]/g, "")).not.toContain("\x1b");
    });
  }
  test("the numbered list in a terminal: a pasted number and y start nothing; a plan's model needs no letter", async () => {
    for (const parts of [["2\n", "y\r", "write a file\r"], ["2\ny\nwrite a file\n"]]) {
      const x = terminal({ env: { TERM: "dumb" } });
      let picked: number | null | undefined;
      const menu = runMenu(PAYG, x.t).then((p) => (picked = p));
      await x.until("Number (q to cancel): ");
      for (const part of parts) {
        x.t.input.write(part);
        await Bun.sleep(90);
      }
      expect(picked ?? null).toBeNull();
      x.t.input.write("\x03");
      await menu;
      expect(picked).toBeNull();
    }
    const x = terminal({ env: { TERM: "dumb" } });
    const picked = runMenu(PLAN, x.t);
    await x.until("to cancel");
    x.t.input.write("2\n");
    expect(await picked).toBe(1);
    expect(x.text()).not.toContain("to start");
  });
  test("an opening paste mark split after its first byte is still a mark; Esc alone cancels, and its burst goes no further", async () => {
    const x = terminal();
    let picked: number | null | undefined;
    const menu = runMenu(PAYG, x.t).then((p) => (picked = p));
    await x.until("to cancel");
    x.t.input.write("\x1b");
    await Bun.sleep(10);
    for (const part of ["[200~", "kimi\r", "y\r", "\x1b[201~"]) x.t.input.write(part);
    await x.until("kimi");
    expect(picked).toBeUndefined();
    expect(strip(x.text())).not.toContain("to start");
    x.t.input.write("\x03");
    for (const part of ["rm it\r", "y\r"]) x.t.input.write(part);
    await menu;
    expect(picked).toBeNull();
    expect(x.t.input.read()).toBeNull();
  });
  test("the numbered list: Enter takes a default when there is one, q and a closed input cancel", async () => {
    for (const [menu, answer, want] of [[PLAN, "\n", 0], [PAYG, "\nq\n", null], [PAYG, null, null]] as const) {
      const x = terminal({ tty: false });
      const picked = runMenu(menu, x.t);
      await x.until("to cancel");
      if (answer === null) x.t.input.end();
      else x.t.input.write(answer);
      expect(await picked).toBe(want);
    }
  });
});

describe("the letter that confirms paying", () => {
  test("no letter ever drawn is y, n, q or one that is easily misread, and none follows itself", () => {
    const drawn = new Set<string>();
    let last = "";
    for (let i = 0; i < 5_000; i++) {
      const next = newLetter(last);
      expect(next).not.toBe(last);
      drawn.add(next);
      last = next;
    }
    // All twenty, so nothing else can come up; a pasted y or Y (compared in lower case) never matches.
    expect([...drawn].sort().join("")).toBe("abcdefghjkmprstuvwxz");
  });
});
