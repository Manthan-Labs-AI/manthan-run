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

type Offer = { id: string; name: string; maker: string; context: number; rates: [number, number, number]; pair?: string; fast?: boolean; plan?: boolean; images?: boolean; speed?: number };
const OFFERS: Offer[] = [
  { id: "deepseek-v4.1-flash", name: "DeepSeek V4.1 Flash", maker: "DeepSeek", context: 1_048_568, rates: [5.45, 0.28, 21.79], plan: true, speed: 81.7 },
  { id: "deepseek-v4-pro", name: "DeepSeek V4 Pro", maker: "DeepSeek", context: 1_048_576, rates: [132.77, 10.22, 265.53], plan: true },
  { id: "deepseek-v4.1-flash-fast", name: "DeepSeek V4.1 Flash Fast", maker: "DeepSeek", context: 1_048_568, rates: [25.43, 2.55, 99.87], pair: "deepseek-v4.1-flash", fast: true, plan: true, speed: 139.8 },
  { id: "ergo-1.0", name: "Amazon Ergo 1.0", maker: "Amazon", context: 1_048_576, rates: [72.63, 1.82, 136.19], plan: true },
  { id: "gemma-4-26b-a4b-it", name: "Gemma 4 26B-A4B", maker: "Google", context: 262_144, rates: [7.36, 7.36, 35.72], images: true },
  { id: "gemma-4-31b-it", name: "Gemma 4 31B", maker: "Google", context: 262_144, rates: [21.01, 21.01, 50.63], images: true },
  { id: "glm-5.3", name: "GLM-5.3", maker: "Z.ai", context: 1_048_576, rates: [57.45, 12.77, 255.32], plan: true },
  { id: "glm-5.3-flash", name: "GLM-5.3 Flash", maker: "Z.ai", context: 262_144, rates: [10.65, 2.13, 35.08], plan: true, speed: 323.5 },
  { id: "glm-5.3-flash-1m", name: "GLM-5.3 Flash 1M", maker: "Z.ai", context: 1_048_576, rates: [15.76, 3.16, 52.52], pair: "glm-5.3-flash", speed: 153.4 },
  { id: "glm-5.4", name: "GLM-5.4", maker: "Z.ai", context: 1_000_000, rates: [121.54, 22.57, 381.97] },
  { id: "hy4-flash", name: "Hy4 Flash", maker: "Tencent", context: 1_048_576, rates: [7.36, 0.32, 29.52] },
  { id: "kimi-k3.1-pro", name: "Kimi K3.1 Pro", maker: "Moonshot AI", context: 1_048_576, rates: [27.24, 18.16, 817.1], plan: true, images: true },
  { id: "nemotron-3-ultra-550b-a55b", name: "Nemotron 3 Ultra 550B", maker: "NVIDIA", context: 262_144, rates: [52.52, 10.51, 231.08] },
  { id: "qwen4-35b-a3b", name: "Qwen4 35B-A3B", maker: "Alibaba Qwen", context: 1_048_576, rates: [6.68, 1.12, 37.82] },
];
const only = (place: string) => ({ manthan_location: place, manthan_location_pinned: true });
const PINS: { id: string; base: string; pin: Record<string, unknown>; label: string; context: number; rates: [number, number, number]; speed?: number }[] = [
  { id: "deepseek-v4-pro-us", base: "deepseek-v4-pro", pin: only("United States"), label: "United States only", context: 1_048_576, rates: [132.77, 10.22, 265.53] },
  { id: "deepseek-v4.1-flash-1214", base: "deepseek-v4.1-flash", pin: { manthan_revision: "Revision 1214" }, label: "Revision 1214", context: 1_048_568, rates: [10.3, 0.32, 30.88], speed: 76.4 },
  { id: "deepseek-v4.1-flash-us", base: "deepseek-v4.1-flash", pin: only("United States"), label: "United States only", context: 1_048_568, rates: [10.3, 0.32, 30.88] },
  { id: "deepseek-v4.1-flash-india", base: "deepseek-v4.1-flash", pin: only("India"), label: "India only", context: 262_144, rates: [9.21, 0.37, 63.83], speed: 222.5 },
  { id: "glm-5.3-us", base: "glm-5.3", pin: only("United States"), label: "United States only", context: 1_048_576, rates: [57.45, 12.77, 255.32] },
  // A made-up row: no precision is on the live list. It keeps the label and the exact id tested.
  { id: "glm-5.3:fp8", base: "glm-5.3", pin: { manthan_weight_precision: "fp8" }, label: "FP8", context: 1_048_576, rates: [57.45, 12.77, 255.32] },
  { id: "glm-5.3-flash-india", base: "glm-5.3-flash", pin: only("India"), label: "India only", context: 262_144, rates: [10.65, 2.13, 35.08], speed: 326.9 },
];
const micros = ([i, c, o]: [number, number, number], currency = "INR") => ({ currency, freshMicrosPerMtok: Math.round(i * 1e6), cachedMicrosPerMtok: Math.round(c * 1e6), outputMicrosPerMtok: Math.round(o * 1e6) });
/** An option's own test, today. India's runs with reasoning on, as in the feed, so it is not compared with its model's. */
const tested = (n: number | undefined, over: Record<string, unknown> = {}) => (n === undefined ? null : { medianDecodeTokPerSec: Math.round(n), exactDecodeTokPerSec: n, requests: 10, completedCount: 10, measuredOn: new Date().toISOString().slice(0, 10), reasoning: "off", outputCapTokens: 16_000, ...over });
const label = (n: number) => `\u20b9${n.toFixed(2)}`;

function models(opts: { plan?: boolean; own?: boolean; blocked?: boolean; recommended?: string } = {}): LaunchModel[] {
  const hosted = { execution_mode: "managed_inference", max_tokens: 32_000 };
  const data = [
    ...OFFERS.map((o) => ({ ...hosted, id: o.id, context_length: o.context, default: o.id === "deepseek-v4.1-flash", input_modalities: o.images ? ["text", "image"] : ["text"], ...(opts.plan && o.plan ? { manthan_usage_weight: 1 } : {}), ...(opts.blocked && o.id === "glm-5.4" ? { available: false } : {}) })),
    ...PINS.map((p) => ({ ...hosted, id: p.id, context_length: p.context, manthan_base_model: p.base, input_modalities: ["text"], ...p.pin })),
    ...(opts.own ? [{ id: "qwen3-coder-30b", owned_by: "org", context_length: 131_072 }, { id: "llama3.1-8b", owned_by: "org", available: false }, { id: "openai/gpt-5", owned_by: "manthan-hybrid" }] : []),
  ];
  const offers = OFFERS.map((o) => ({ id: o.id, displayName: o.name, developer: o.maker, recommended: o.id === opts.recommended, pairedWithId: o.pair ?? null, speedTier: o.fast ? "fast" : "standard", rates: micros(o.rates), speed: tested(o.speed), funding: opts.blocked && o.id === "glm-5.4" ? { state: "unavailable", reason: "Not in your plan." } : { state: "payg" } }));
  return withHostedFacts(classifyModels({ data }), hostedFactsFrom({ hostedCatalogue: { offers }, hostedVariantLayer: { variants: PINS.map((p) => ({ id: p.id, rates: micros(p.rates), speed: tested(p.speed, p.id === "deepseek-v4.1-flash-india" ? { reasoning: "on" } : {}) })) } }));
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
const shownIds = (menu: Menu, state: MenuState) => visibleRows(menu, state).filter((r) => r.line < 0).map((r) => menu.items[r.item]!.id);
/** The option lines on show with their titles, as text. */
const optionLines = (menu: Menu, state: MenuState, size = WIDE) => {
  const lines = strip(render(menu, state, size, MONO)).split("\n").map((l) => l.replace("❯", " "));
  const from = lines.findIndex((l) => /^ +((Speed|Context) +)*(100 example coding requests|100 requests|Per 100)$/.test(l));
  const to = lines.findIndex((l, n) => n > from && (/^ *\d+ {2}/.test(l) || !l.trim() || l.includes("───")));
  return from < 0 ? [] : lines.slice(from, to).map((l) => l.trim().replace(/ {2,}/g, "  "));
};

describe("rows", () => {
  test("every model once, whatever the plan; one row per model and way of paying", () => {
    for (const [list, menu] of [[models(), PAYG], [models({ plan: true, own: true, blocked: true }), PLAN]] as const) {
      expect(menu.items.map((m) => m.id!).sort()).toEqual(list.map((m) => m.id).sort());
      const heads = menu.items.filter((m) => m.parent === null && !m.hidden);
      expect(visibleRows(menu, firstState(menu)).map((r) => r.root)).toEqual(heads.map((m) => menu.items.indexOf(m)));
    }
    expect(shownIds(PAYG, firstState(PAYG))).toEqual(OFFERS.filter((o) => !o.pair).map((o) => o.id));
  });
  test("options carry short plain labels in a steady order", () => {
    const options = (id: string) => PAYG.items.filter((m) => m.parent !== null && PAYG.items[m.parent]!.id === id).map((m) => m.option);
    expect(options("deepseek-v4.1-flash")).toEqual(["United States only", "India only", "Fast"]);
    expect(options("glm-5.3-flash")).toEqual(["India only", "1M context"]);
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
  test("a default that is an option is what its model's row shows and starts", () => {
    const list = classifyModels({ data: [{ id: "a", owned_by: "org", available: false }, { id: "a-x", owned_by: "org", manthan_base_model: "a", manthan_revision: "Revision 7" }] });
    const menu = modelMenu(list);
    expect(menu.items[menu.defaultIndex]!.id).toBe("a-x");
    expect(shownIds(menu, firstState(menu)).sort()).toEqual(["a", "a-x"]);
    expect(strip(render(menu, firstState(menu), WIDE, MONO))).toMatch(/❯ +1 +a +Revision 7 · default/);
    expect(press(menu, "<enter>").id).toBe("a-x");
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
    expect(detail(PAYG, "india")).toContain("Location: India only");
    expect(detail(PAYG, "india")).toContain("If India is unavailable, the request stops. We do not send it to another country.");
    expect(detail(PAYG, "fast")).toContain("100 example coding requests: about \u20b943.34");
    expect(detail(PAYG, "fast")).toMatch(/140 tok\/s in our test on \d+ \w{3,4} \d{4}, reasoning off, not a guarantee/);
    expect(detail(PAYG, "1214")).toMatch(/· Revision 1214 +deepseek-v4\.1-flash-1214\n[\s\S]*Revision 1214\b/);
    const both = modelMenu(classifyModels({ data: [{ id: "a", execution_mode: "managed_inference" }, { id: "a-x", execution_mode: "managed_inference", manthan_base_model: "a", manthan_revision: "Revision 7", ...only("India") }] }));
    expect(both.items.find((m) => m.id === "a-x")!.notes.slice(0, 4)).toEqual(["Location: India only", "Revision 7", "If India is unavailable, the request stops. We do not send it to another country.", "Context size not reported"]);
    expect(detail(PAYG, "fp8")).toContain("Precision: FP8");
    expect(detail(PAYG, "glm 1m")).toContain("By Z.ai");
    expect(detail(PAYG, "gemma").replace(/\n +/g, " · ")).toContain("By Google · Reads images");
    expect(detail(PAYG, "").match(/\u20b9[\d.]+/g)).toEqual(["\u20b97.70"]);
    expect(detail(PAYG, "<right>")).toContain("\u20b95.45 input");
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
  test("Right opens a model's options, Left and Esc close them; Enter starts the highlighted one", () => {
    expect(press(PLAN, "<enter>").done).toBe(PLAN.defaultIndex);
    expect(press(PLAN, "<right><enter>").done).toBe(PLAN.defaultIndex);
    expect(press(PAYG, "<right><down><enter>").id).toBe("deepseek-v4.1-flash-us");
    expect(press(PAYG, "<right><down><down><enter>").id).toBe("deepseek-v4.1-flash-india");
    expect(press(PAYG, "<right><down><down><down><enter>").id).toBe("deepseek-v4.1-flash-fast");
    expect(press(PAYG, "<right><down><right><right><enter>").id).toBe("deepseek-v4.1-flash-us");
    // Closed, the row stands for the model again: an option is never started from a line that does not show it.
    for (const state of [press(PAYG, "<right><down><left>").state, escape(PAYG, press(PAYG, "<right><down>").state).state]) {
      expect(PAYG.items[state.cursor]!.id).toBe("deepseek-v4.1-flash");
      expect(visibleRows(PAYG, state)).toEqual(visibleRows(PAYG, firstState(PAYG)));
    }
    expect(press(PAYG, "<down><down><right>").state.open).toEqual([]);
  });
  test("every item is reached by opening and moving, and by a search for its id", () => {
    for (const [, menu] of MENUS.slice(0, 2)) {
      const every = { ...firstState(menu), open: menu.items.map((_, i) => i), chosen: true };
      const seen = new Set<string>();
      let state = press(menu, "<home>", every).state;
      for (const row of visibleRows(menu, every)) {
        expect([state.cursor, state.line]).toEqual([row.item, row.line]);
        if (menu.items[row.item]!.state === null) {
          const got = press(menu, "<enter>", state);
          expect(got.done).toBe(row.item);
          seen.add(got.id!);
        }
        state = press(menu, "<down>", state).state;
      }
      expect([...seen].sort()).toEqual(menu.items.filter((m) => !m.hidden && m.state === null).map((m) => m.id!).sort());
      for (const m of menu.items) expect(press(menu, m.id!).id).toBe(m.id);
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
    // An option stands among its model's opened options, still highlighted and still what Enter starts.
    const fast = escape(PAYG, press(PAYG, "fast").state).state;
    expect(optionLines(PAYG, fast)).toHaveLength(5);
    expect(press(PAYG, "<enter><yes>", fast).id).toBe("deepseek-v4.1-flash-fast");
    expect(press(PAYG, "<up><enter><yes>", fast).id).toBe("deepseek-v4.1-flash-india");
  });
  test("terminal bytes: both arrow forms, Alt and unknown sequences, a lone Esc held back, wide characters", () => {
    expect(decodeKeys("\x1b[A\x1bOB\x1b[1;5C\x1b[3~\x1b[I").keys).toEqual([{ name: "up" }, { name: "down" }, { name: "right" }]);
    expect(decodeKeys("a\x1b")).toEqual({ keys: [{ name: "char", char: "a" }], rest: "\x1b" });
    expect(decodeKeys("\x1b[")).toEqual({ keys: [], rest: "\x1b[" });
    expect(decodeKeys("\u6a21\x07\n").keys).toEqual([{ name: "char", char: "\u6a21" }, { name: "enter" }]);
  });
});

/** The feed of 28 Dec 2026 for the models with options: what is sold, speeds and prices. */
function live(plan = false): Menu {
  const h = { execution_mode: "managed_inference" };
  const inPlan = plan ? { manthan_usage_weight: 1 } : {};
  const data = [
    { ...h, ...inPlan, id: "ds", context_length: 1_048_568, default: true }, { ...h, ...inPlan, id: "ds-fast", context_length: 1_048_568 },
    { ...h, ...inPlan, id: "glm", context_length: 262_144 }, { ...h, id: "glm-1m", context_length: 1_048_576 }, { ...h, id: "solo", context_length: 262_144 },
    { ...h, id: "ds-1214", context_length: 1_048_568, manthan_base_model: "ds", manthan_revision: "Revision 1214" },
    { ...h, id: "ds-india", context_length: 262_144, manthan_base_model: "ds", ...only("India") },
    { ...h, id: "glm-india", context_length: 262_144, manthan_base_model: "glm", ...only("India") },
  ];
  const now = { label: "Revision 1214", mayDifferOnBackup: true };
  const offers = [
    { id: "ds", displayName: "DS", rates: micros([5.45, 0.28, 21.79]), revision: now, speed: tested(81.7) },
    { id: "ds-fast", displayName: "DS Fast", pairedWithId: "ds", speedTier: "fast", rates: micros([25.43, 2.55, 99.87]), revision: now, speed: tested(139.8) },
    { id: "glm", displayName: "GLM", rates: micros([10.65, 2.13, 35.08]), speed: tested(323.5) },
    { id: "glm-1m", displayName: "GLM 1M", pairedWithId: "glm", speedTier: "standard", rates: micros([15.76, 3.16, 52.52]), speed: null },
    { id: "solo", displayName: "Solo", rates: micros([100, 1, 200]), speed: null },
  ];
  const variants = [
    { id: "ds-1214", rates: micros([10.3, 0.32, 30.88]), speed: tested(76.4) },
    { id: "ds-india", rates: micros([9.21, 0.37, 63.83]), speed: tested(222.5, { reasoning: "on" }) },
    { id: "glm-india", rates: micros([10.65, 2.13, 35.08]), speed: tested(326.9) },
  ];
  return modelMenu(withHostedFacts(classifyModels({ data }), hostedFactsFrom({ hostedCatalogue: { offers }, hostedVariantLayer: { variants } })));
}
const below = (menu: Menu, state: MenuState, size = WIDE) => strip(render(menu, state, size, MONO)).split("────").at(-1)!.replace(/\s+/g, " ");

/** One model with these options: [id, speed, output price, only in]. The first is the model itself. */
function options(rows: [string, number | null, number, string?][], over: Record<string, Record<string, unknown>> = {}, base = rows[0]![0]): Menu {
  const h = { execution_mode: "managed_inference", context_length: 262_144 };
  const data = rows.map(([id, , , place], i) => ({ ...h, id, ...(place ? { manthan_base_model: base, ...only(place) } : {}), ...(i ? {} : {}), ...over[id] }));
  const rates = (n: number) => micros([1, 1, n]);
  return modelMenu(withHostedFacts(classifyModels({ data }), hostedFactsFrom({
    offers: rows.filter((r) => !r[3]).map(([id, n, price]) => ({ id, displayName: id.toUpperCase(), pairedWithId: id === base ? null : base, rates: rates(price), speed: tested(n ?? undefined), ...over[id] })),
    variantLayer: { variants: rows.filter((r) => r[3]).map(([id, n, price]) => ({ id, rates: rates(price), speed: tested(n ?? undefined), ...over[id] })) },
  })));
}
const labelsOf = (menu: Menu) => Object.fromEntries(menu.items.map((m) => [m.id!, m.line?.label ?? null]));

describe("one row per model that opens into finished options", () => {
  const menu = live();
  test("one line per option that exists, cheapest first: name, speed, context, what the example request costs", () => {
    expect(shownIds(menu, firstState(menu)).sort()).toEqual(["ds", "glm", "solo"]);
    expect(optionLines(menu, press(menu, "ds<right>").state)).toEqual([
      "Speed  Context  100 example coding requests",
      "Standard  82 tok/s  1M  \u20b97.70  recommended",
      "India only  223 tok/s  262K  \u20b915.09",
      "Fast  140 tok/s  1M  \u20b943.34",
    ]);
    expect(optionLines(menu, press(menu, "glm<right>").state).slice(1)).toEqual(["Standard  324 tok/s  262K  \u20b923.96  recommended", "India only  327 tok/s  262K  \u20b923.96", "1M context  1M  \u20b935.56"]);
    expect(optionLines(menu, press(menu, "solo<right>").state)).toEqual([]);
  });
  test("nothing is combined: no switch, no cross, and each line starts exactly its own id", () => {
    const open = press(menu, "ds<right>").state;
    expect(strip(render(menu, open, WIDE, MONO))).not.toMatch(/[●○×]|not available with|Location +Any/);
    for (const [down, id] of [[0, "ds"], [1, "ds-india"], [2, "ds-fast"]] as const) {
      const at = press(menu, "<down>".repeat(down), open).state;
      expect(below(menu, at)).toContain(` ${id} 100 example coding requests: about`);
      expect(press(menu, "<enter><yes>", at).id).toBe(id);
    }
  });
  test("Fast needs 100 tok/s and 1.5 times the ordinary id in an equal test, not rounded, whatever its id, name or tier says", () => {
    const at = (base: number | null, n: number | null, over = {}, baseOver = {}) => labelsOf(options([["m", base, 1], ["m-fast", n, 2]], { m: baseOver, "m-fast": { displayName: "M Fast", speedTier: "fast", ...over } }))["m-fast"];
    expect([at(82, 122.99), at(82, 123), at(60, 99.99), at(60, 100), at(66.6, 99.96)]).toEqual(["m-fast", "Fast", "m-fast", "Fast", "m-fast"]);
    // Exactly 1.5 times counts, whatever the binary fractions say.
    for (const [base, own] of [[81.4, 122.1], [67.4, 101.1], [74.4, 111.6]] as const) {
      expect(at(base, own)).toBe("Fast");
      const m = options([["m", base, 1], ["m-fast", own, 2]]);
      expect(below(m, press(m, "m-fast").state)).toContain("Fast: 1.5x the output speed of Standard");
    }
    // No comparable baseline: none, too old, another reasoning mode, another output cap, or a mode or cap nobody reported.
    expect([at(null, 500), at(82, 140, {}, { speed: tested(82, { measuredOn: "2026-01-01" }) }), at(82, 140, { speed: tested(140, { reasoning: "on" }) }), at(82, 140, { speed: tested(140, { outputCapTokens: 2_000 }) }), at(82, 140, { speed: tested(140, { reasoning: undefined }) }, { speed: tested(82, { reasoning: undefined }) }), at(82, 140, { speed: tested(140, { outputCapTokens: undefined }) }, { speed: tested(82, { outputCapTokens: undefined }) })]).toEqual(Array(6).fill("m-fast"));
    const noBase = options([["m", null, 1], ["m-fast", 500, 2]]);
    expect(optionLines(noBase, press(noBase, "<right>").state)[2]).toStartWith("m-fast  500 tok/s");
    // The ordinary id is never Fast, and a slower option is never Standard; both keep their figures.
    const slow = options([["m", 340, 1], ["m-b", 99.96, 2], ["m-in", 341, 3, "India"]]);
    expect(labelsOf(slow)).toEqual({ m: "Standard", "m-b": "m-b", "m-in": "India only" });
    expect(optionLines(slow, press(slow, "<right>").state)[2]).toContain("m-b  99.9 tok/s");
    expect(labelsOf(options([["m", 60, 1], ["m-in", 140, 2, "India"]]))["m-in"]).toBe("Fast, India only");
  });
  test("the details name the reasoning mode of the test, only when the feed states it", () => {
    const day = String.raw`in our test on \d+ \w{3,4} \d{4}, `;
    expect(below(menu, press(menu, "ds<right>").state)).toMatch(new RegExp(`82 tok/s ${day}reasoning off, not a guarantee`));
    expect(below(menu, press(menu, "ds-india").state)).toMatch(new RegExp(`223 tok/s ${day}reasoning on, not a guarantee`));
    for (const reasoning of [undefined, null, "", "optional", 1]) {
      const m = options([["m", 60, 1], ["m-b", 140, 2]], { "m-b": { speed: tested(140, { reasoning }) } });
      expect(below(m, press(m, "m-b").state)).toMatch(new RegExp(`140 tok/s ${day}not a guarantee`));
    }
  });
  test("an option that reasons by default says a request can cost more than the example; no other option does", () => {
    const says = "This estimate assumes 1,000 output tokens per request. With reasoning on, extra tokens can increase the cost and change which option is cheapest.";
    expect(below(menu, press(menu, "ds-india").state)).toContain(says);
    for (const id of ["ds<right>", "ds-fast", "ds-1214"]) expect(below(menu, press(menu, id).state)).not.toContain("With reasoning on");
    const at = (over: Record<string, unknown>) => { const m = options([["m", 60, 1], ["m-b", 60, 2]], { "m-b": over }); return below(m, press(m, "m-b").state).includes(says); };
    // The record's own default first, else the mode of its test; "optional" and silence say nothing; no example, no sentence.
    expect([at({ capabilities: { reasoning: "on" } }), at({ speed: tested(60, { reasoning: "on" }) }), at({ capabilities: { reasoning: "on" }, speed: null })]).toEqual([true, true, true]);
    expect([at({}), at({ speed: null }), at({ capabilities: { reasoning: "optional" }, speed: tested(60, { reasoning: "on" }) }), at({ capabilities: { reasoning: "on" }, rates: null })]).toEqual([false, false, false, false]);
  });
  test("the baseline is the whole model's: not the search, the short list, the row order, or who pays", () => {
    const rows: Parameters<typeof options>[0] = [["m", 82, 9], ["m-a", 122.99, 1], ["m-b", 90, 2], ["m-c", 91, 3], ["m-d", 92, 4], ["m-e", 123, 5]];
    const wanted = { m: "Standard", "m-a": "m-a", "m-b": "m-b", "m-c": "m-c", "m-d": "m-d", "m-e": "Fast" };
    const overs: Parameters<typeof options>[1][] = [{}, { m: { manthan_usage_weight: 1 } }, { m: { available: false } }];
    for (const over of overs) for (const m of [options(rows, over), options([...rows].reverse(), over, "m")]) {
      for (const x of m.items) expect([x.id, x.option ?? "Standard"]).toEqual([x.id, wanted[x.id as keyof typeof wanted]]);
      expect(below(m, press(m, "m-e").state)).toContain("Fast: 1.5x the output speed of Standard in the same test");
    }
    expect(below(menu, press(menu, "ds-fast").state)).toContain("Fast: 1.7x the output speed of Standard in the same test");
    for (const id of ["ds-india", "ds-1214", "glm-1m"]) expect(below(menu, press(menu, id).state)).not.toContain("Fast:");
  });
  test("without a current test: no speed word and no figure", () => {
    for (const bad of [{ measuredOn: "2026-01-01" }, { completedCount: 0 }, { requests: 0 }, { measuredOn: undefined }]) {
      const old = options([["m", 60, 1], ["m-fast", 140, 2]], { "m-fast": { displayName: "M Fast", speedTier: "fast", speed: tested(140, bad) } });
      const line = optionLines(old, press(old, "<right>").state)[2]!;
      expect(line).not.toMatch(/Fast|Standard|tok\/s/);
      expect(below(old, press(old, "m-fast").state)).not.toMatch(/tok\/s/);
    }
    expect(JSON.stringify([menu, live(true), PAYG, PLAN])).not.toMatch(/not (yet )?(measured|tested)|Processing|processing/i);
  });
  test("two options never read the same: the context, then the exact id tells them apart", () => {
    for (const m of [menu, live(true), PAYG, PLAN, options([["m", 60, 1], ["m-b", 61, 2], ["m-c", 62, 3], ["m-in", 63, 2, "India"], ["m-in2", 64, 2, "India"]])]) {
      for (const [i, x] of m.items.entries()) if (x.line) {
        const same = m.items.filter((y, j) => (y.parent ?? j) === (x.parent ?? i) && y.line?.label === x.line!.label);
        expect(same.map((y) => y.id)).toEqual([x.id]);
      }
    }
    expect(labelsOf(options([["m", 60, 1], ["m-b", 61, 2]], { "m-b": { context_length: 1_048_576 } }))).toEqual({ m: "Standard", "m-b": "1M context" });
  });
  test("the example is the console's, at the option's own published rates; the difference and every rate stand below", () => {
    const at = (typed: string) => below(menu, press(menu, typed).state);
    for (const part of ["100 example coding requests: about \u20b915.09", "About 2x the cost of DS, Standard", "Each request uses 7K new input, 61K cached input and 1K output tokens", "262K context", "\u20b99.21 input", "\u20b90.37 cached", "\u20b963.83 output per 1M tokens", "If India is unavailable, the request stops."]) expect(at("ds<right><down>")).toContain(part);
    expect(at("ds<right><down><down>")).toContain("About 5.6x the cost of DS, Standard");
    expect(at("glm<right><down>")).toContain("About the same cost as GLM, Standard");
    expect(at("ds<right>")).not.toContain("the cost");
    const cost = (rates: unknown) => hostedFactsFrom({ offers: [{ id: "x", rates }] }).get("x")!.example?.text;
    expect(cost(micros([27.24, 18.16, 817.1]))).toBe("\u20b9211.55");
    expect(cost(micros([0.056, 0.01, 1], "USD"))).toBe("$0.20");
    // No cached price: cached input is charged at the input price.
    expect(cost({ currency: "INR", freshMicrosPerMtok: 1_000_000, outputMicrosPerMtok: 2_000_000 })).toBe("\u20b97.00");
    expect(cost(null)).toBeUndefined();
  });
  test("an option without a price comes last with a dash, never a figure", () => {
    const m = options([["m", 60, 5], ["m-x", 140, 1], ["m-y", 150, 9]], { "m-x": { rates: null, context_length: 1_048_576 } });
    expect(m.items.map((x) => x.id)).toEqual(["m", "m-y", "m-x"]);
    expect(optionLines(m, press(m, "<right>").state).at(-1)).toBe("Fast, 1M context  140 tok/s  1M  -");
  });
  test("a model that is not its cheapest option: the row stands for the model, the list is still cheapest first", () => {
    const m = options([["m", 60, 50], ["m-b", 140, 1]]);
    expect(shownIds(m, firstState(m))).toEqual(["m"]);
    const open = press(m, "<right>").state;
    expect(optionLines(m, open).slice(1).map((l) => l.split("  ")[0])).toEqual(["Fast", "Standard"]);
    expect(m.items[open.cursor]!.id).toBe("m");
    expect(press(m, "<up><enter>", open).id).toBe("m-b");
    // The price alone does not move the mark.
    expect(optionLines(m, open).slice(1).map((l) => l.includes("recommended"))).toEqual([false, true]);
  });
  test("recommended: the model itself when it can start; not beside a plan's default or the catalogue's own choice", () => {
    const marked = (m: Menu) => m.items.filter((x) => x.line?.best).map((x) => x.id);
    expect(marked(menu)).toEqual(["ds", "glm"]);
    expect(marked(live(true))).toEqual([]);
    // Said only beside its model's other options: never on a model's row, nor in the numbered list.
    expect(render(menu, firstState(menu), WIDE, MONO) + plainMenu(menu, 120).join()).not.toContain("recommended");
    expect(marked(options([["m", 60, 1], ["m-b", 140, 2]], { "m-b": { recommended: true } }))).toEqual([]);
    expect(marked(options([["m", 60, 1], ["m-b", 140, 2]], { m: { available: false } }))).toEqual([]);
  });
  test("options at one cost: the same order and the same recommended id whatever order the rows arrive in", () => {
    type Row = Parameters<typeof options>[0][number];
    const rows: Row[] = [["m", 60, 1], ["m-b", 60, 1], ["m-a", 60, 1], ["m-in", 60, 1, "India"]];
    for (const m of [options(rows), options([...rows].reverse(), {}, "m")]) {
      expect(m.items.map((x) => x.id)).toEqual(["m", "m-a", "m-b", "m-in"]);
      expect(m.items.filter((x) => x.line?.best).map((x) => x.id)).toEqual(["m"]);
    }
  });
  test("costs that read the same are still ordered by the exact cost", () => {
    const at = (perM: number) => ({ rates: { currency: "INR", freshMicrosPerMtok: 0, cachedMicrosPerMtok: 0, outputMicrosPerMtok: Math.round(perM * 1e6) } });
    const over = { "m-z": at(239.56), "m-a": at(239.57) };
    const rows: Parameters<typeof options>[0] = [["m", 60, 900], ["m-z", 60, 0], ["m-a", 60, 0]];
    for (const m of [options(rows, over), options([...rows].reverse(), over, "m")]) expect(m.items.map((x) => [x.id, x.line!.cost]).slice(0, 2)).toEqual([["m-z", "\u20b923.96"], ["m-a", "\u20b923.96"]]);
  });
  test("a plan holder's separate paid rows of one model: by cost, then id, whatever order the rows arrive in", () => {
    type Row = Parameters<typeof options>[0][number];
    const rows: Row[] = [["m", 60, 1], ["m-c", 60, 3], ["m-in", 60, 2, "India"], ["m-b", 60, 3]];
    for (const m of [options(rows, { m: { manthan_usage_weight: 1 } }), options([...rows].reverse(), { m: { manthan_usage_weight: 1 } }, "m")]) {
      expect(m.items.map((x) => [x.id, x.parent])).toEqual([["m", null], ["m-in", null], ["m-b", null], ["m-c", null]]);
    }
  });
  const six = options([["m", 60, 1], ["m-b", 61, 2], ["m-c", 62, 3], ["m-d", 63, 4], ["m-fast", 140, 5], ["m-in", 70, 6, "India"]]);
  test("at most four options: the cheapest, a fast one and a place are among them; the rest is under All options", () => {
    const open = press(six, "<right>").state;
    expect(visibleRows(six, open).filter((r) => r.line >= 0 && !r.all).map((r) => six.items[r.item]!.id)).toEqual(["m", "m-b", "m-fast", "m-in"]);
    expect(optionLines(six, open).at(-1)).toBe("All options (6)");
    const more = press(six, "<down><down><down><down>", open).state;
    expect(below(six, more)).toContain("Show all 6 options of M");
    expect(strip(render(six, more, WIDE, MONO)).split("\n").filter((l) => l.includes("❯"))).toHaveLength(1);
    // The line itself never starts anything: Enter or Right show the rest.
    for (const key of ["<enter>", "<right>"]) {
      const all = press(six, key, more);
      expect(all.done).toBeUndefined();
      expect(all.state.asked).toBeNull();
      expect(six.items[all.state.cursor]!.id).toBe("m-c");
      expect(visibleRows(six, all.state).filter((r) => r.line >= 0).map((r) => six.items[r.item]!.id)).toEqual(["m", "m-b", "m-c", "m-d", "m-fast", "m-in"]);
      expect(press(six, "<enter>", all.state).id).toBe("m-c");
      expect(press(six, "<left><right>", all.state).state.all).toEqual([]);
    }
    expect(optionLines(menu, press(menu, "ds<right>").state).join()).not.toContain("All options");
    // Typing on that line searches; clearing it starts nothing unseen.
    const cleared = escape(six, press(six, "zz", more).state).state;
    expect([cleared.cursor, cleared.line]).toEqual([0, -1]);
  });
  test("a search covers every option, also one under All options, and shows it in place when cleared", () => {
    expect(press(six, "m-d<enter><yes>").id).toBe("m-d");
    expect([press(PAYG, "fast").id, press(PAYG, "deepseek india").id]).toEqual(["deepseek-v4.1-flash-fast", "deepseek-v4.1-flash-india"]);
    const cleared = escape(six, press(six, "m-d").state).state;
    expect(visibleRows(six, cleared).some((r) => r.item === cleared.cursor && r.line === cleared.line)).toBe(true);
    expect(press(six, "<enter><yes>", cleared).id).toBe("m-d");
  });
  test("with a plan: the plan's options under its model; each one paid per use has its own row and says what it is", () => {
    const plan = live(true);
    expect(optionLines(plan, press(plan, "<right>").state)).toEqual(["Speed  Context  100 example coding requests", "Standard  82 tok/s  1M  \u20b97.70  default", "Fast  140 tok/s  1M  \u20b943.34"]);
    expect(shownIds(plan, firstState(plan)).slice(0, 2)).toEqual(["ds", "glm"]);
    const paid = visibleRows(plan, firstState(plan)).map((r) => plan.items[r.item]!).filter((m) => m.section === 3);
    expect(paid.map((m) => `${m.name}, ${m.option}`)).toEqual(["Solo, null", "DS, India only", "GLM, India only", "GLM, 1M context"]);
  });
  test("options stay readable and inside the window at every width: the name and the cost go last", () => {
    for (const columns of [40, 50, 60, 80, 120]) for (const typed of ["ds<right>", "ds<right><down>", "ds<right><down><down>", "glm<right><down>"]) {
      const size = { columns, rows: 24 };
      const lines = strip(render(menu, press(menu, typed, undefined, size).state, size, MONO)).split("\n");
      for (const l of lines) expect(Bun.stringWidth(l, { ambiguousIsNarrow: true })).toBeLessThanOrEqual(columns);
      expect(lines.find((l) => l.includes("❯"))).toMatch(/❯ +(Standard|Fast|India only) .*\u20b9\d/);
    }
  });
  test("versions are not offered while browsing: no row, choice, text or number, drawn or as a numbered list", () => {
    for (const m of [menu, live(true), PAYG, PLAN]) {
      const every = { ...firstState(m), open: m.items.flatMap((x, i) => (x.parent === null ? [i] : [])) };
      for (const text of [render(m, every, { columns: 120, rows: 90 }, MONO), plainMenu(m, 120).join("\n"), plainMenu(m, 50).join("\n")]) expect(text).not.toMatch(/1214|[Rr]evision|[Vv]ersion|Latest|Locked/);
      const numbers = visibleRows(m, every).flatMap((r) => (r.number === null ? [] : [r.number]));
      expect(numbers).toEqual(numbers.map((_, i) => i + 1));
      expect(m.items.findIndex((x) => x.hidden)).toBe(m.items.filter((x) => !x.hidden).length);
    }
  });
  test("a version is still found by its number or id, named as what it is, and never turns into another model", () => {
    for (const m of [menu, live(true)]) for (const typed of ["1214", "ds 1214", "ds-1214", "revision 1214"]) {
      const found = press(m, typed);
      expect(shownIds(m, found.state)).toEqual(["ds-1214"]);
      expect(strip(render(m, found.state, WIDE, MONO))).toMatch(/❯ +DS +Revision 1214/);
      expect(press(m, "<enter><yes>", found.state).id).toBe("ds-1214");
      // The search cleared: the same row, still highlighted and still what Enter starts.
      const cleared = escape(m, found.state).state;
      expect(shownIds(m, cleared)).toContain("ds-1214");
      expect(m.items[cleared.cursor]!.id).toBe("ds-1214");
      expect(press(m, "<enter><yes>", cleared).id).toBe("ds-1214");
      expect(shownIds(m, press(m, "<up>", cleared).state)).not.toContain("ds-1214");
    }
    // A search that a listed model answers does not bring it up.
    expect(shownIds(menu, press(menu, "ds").state)).toEqual(["ds"]);
  });
  test("a version is listed when it is all there is: its model is not in the list, or it is the default", () => {
    const h = { execution_mode: "managed_inference" };
    const pin = { ...h, id: "m-7", manthan_base_model: "m", manthan_revision: "Revision 7" };
    expect(shownIds(modelMenu(classifyModels({ data: [pin] })), firstState(modelMenu(classifyModels({ data: [pin] }))))).toEqual(["m-7"]);
    const plan = modelMenu(classifyModels({ data: [{ ...h, id: "m" }, { ...pin, manthan_usage_weight: 1, default: true }] }));
    expect(plan.items[plan.defaultIndex]!.id).toBe("m-7");
    expect(press(plan, "<enter>").id).toBe("m-7");
  });
  test("Esc on an option closes the list; then it clears or cancels as before; text searches again", () => {
    const fast = press(menu, "<right><down><down>").state;
    const closed = escape(menu, fast);
    expect(closed.done).toBeUndefined();
    expect(closed.state).toMatchObject({ line: -1, open: [] });
    expect(menu.items[closed.state.cursor]!.id).toBe("ds");
    expect(escape(menu, closed.state).done).toBeNull();
    expect(press(menu, "solo", fast).state).toMatchObject({ line: -1, query: "solo" });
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
      const root = m.parent ?? cursor;
      const state = fit(PAYG, { ...firstState(PAYG), cursor, open: m.lead ? [] : [root], line: m.lead ? -1 : cursor - root, asked: "k" }, { columns, rows });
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
  test("a search only an option answers shows its model as that option", () => {
    const { state } = press(PAYG, "india");
    expect(shownIds(PAYG, state)).toEqual(["deepseek-v4.1-flash-india", "glm-5.3-flash-india"]);
    expect(press(PAYG, "india<enter><yes>").id).toBe("deepseek-v4.1-flash-india");
    expect(strip(render(PAYG, state, WIDE, COLOUR))).toContain("2 matches");
  });
  test("a whole number that is a row's number moves there and the list, so its numbers, stays put", () => {
    for (const r of visibleRows(PAYG, firstState(PAYG))) expect(press(PAYG, `${r.number}<enter><yes>`).done).toBe(r.item);
    const open = press(PAYG, "<right>").state;
    for (const r of visibleRows(PAYG, open).filter((x) => x.number !== null)) expect(press(PAYG, `${r.number}<enter><yes>`, open).done).toBe(r.item);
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
    const rows = strip(render(PAYG, firstState(PAYG), WIDE, COLOUR)).split("\n").filter((l) => /^ +(❯ )? *\d+ {2}.*\u20b9/.test(l));
    expect(rows).toHaveLength(shownIds(PAYG, firstState(PAYG)).length);
    expect(new Set(rows.map((l) => Bun.stringWidth(l))).size).toBe(1);
  });
  test("mixed currencies and finer rates keep every digit and line up on the point", () => {
    const list = withHostedFacts(classifyModels({ data: ["a", "b", "c"].map((id) => ({ id, execution_mode: "managed_inference" })) }), hostedFactsFrom({ offers: [
      { id: "a", displayName: "A", rates: micros([0.056, 0.01, 1.234567], "USD") }, { id: "b", displayName: "\u901a\u4e49 B", rates: micros([123456.78, 1, 2]) }, { id: "c", displayName: "C", rates: micros([5, 1, 2]) }] }));
    const menu = modelMenu(list);
    const rows = strip(render(menu, firstState(menu), WIDE, COLOUR)).split("\n").filter((l) => /^ +(❯ )? *\d+ {2}.*[$\u20b9]/.test(l));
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
    expect(open).toMatch(/❯ +Standard +324 tok\/s/);
    expect(open).toMatch(/ 1M context +153 tok\/s/);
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
    expect(doneLine(PAYG, PAYG.items.findIndex((m) => m.id === "deepseek-v4.1-flash-india"), 120, MONO)).toContain("DeepSeek V4.1 Flash · India only · deepseek-v4.1-flash-india");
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
      expect(lines.flatMap((l) => /^ +(\d+)\. /.exec(l)?.[1] ?? [])).toEqual(menu.items.filter((m) => !m.hidden).map((_, i) => String(i + 1)));
      const whole = text.replace(/\n +/g, ""); // a very narrow window breaks a long id over two lines
      for (const m of menu.items.filter((x) => !x.hidden)) expect(columns >= 40 ? text : whole).toContain(m.id!);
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
      await x.until(`Type a number from 1 to ${PAYG.items.filter((m) => !m.hidden).length}.`);
      x.t.input.write(`${PAYG.items.findIndex((m) => m.id === "deepseek-v4.1-flash-fast") + 1}\n`);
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
