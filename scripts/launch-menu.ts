/**
 * The chooser of `manthan launch`: one calm list, variants folded under their model, details of the highlighted row below.
 *
 * Pure parts (tested in launch-menu.test.ts): visibleRows, step(menu, state, key), render(menu, state, size, look) and
 * plainMenu. runMenu is the thin terminal part: it draws on the alternate screen, always restores the terminal, and
 * leaves one line saying what was chosen. Without a capable terminal it prints a numbered list and asks for a number.
 *
 * Keys. Arrows, PageUp, PageDown, Home and End move. Right opens a model's options, Left closes them. Enter starts the
 * highlighted row; a row that cannot be used only points to its reason, and when nothing was chosen it asks for a letter
 * first (newLetter). Letters search. Esc clears the search, then cancels. Ctrl+C cancels.
 * Numbers: a whole number that is a row's number moves to that row (the list stays as it is, so the numbers do too).
 * Any other digits ("5.3", "1214") search. Rows have no number while a search is on.
 * "q" on an empty search cancels, at once with Enter or after a short pause, so that "qwen" can still be typed.
 */
import { randomInt } from "node:crypto";
import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";

export type MenuPrice = { input: string; cached: string; output: string };

/** One selectable row. `parent` is the index of the model it is an option of (always earlier in the list). */
export type MenuItem = {
  /** The exact id a pick stands for. null when the choice has none (a coding tool). */
  id: string | null;
  name: string;
  /** What sets this option apart ("Fast", "India only"). null for a model of its own. */
  option: string | null;
  parent: number | null;
  section: number;
  context: string | null;
  price: MenuPrice | null;
  /** Shows "-" for a missing price; false where a price does not apply (own machines). */
  priced: boolean;
  /** "starting" or "unavailable": the row can be read but not started, and `reason` says why. null: usable. */
  state: string | null;
  reason: string | null;
  recommended: boolean;
  /** Starting it is paid from the balance and nothing asks later: a row reached by typing is confirmed with a letter. */
  pays: boolean;
  /** Extra search words (the maker). */
  search: string;
  /** Context and price in words, in parts that wrap between them. */
  facts: string[];
  /** What the columns do not say ("Processing location: India"): shown instead of `facts` when every column is on show. */
  notes: string[];
  /** What the one remaining line says after the name and id. */
  done: string[];
};

export type Menu = {
  title: string;
  /** Quiet text at the right of the title. */
  aside: string;
  /** `notes` say the same thing from longest to shortest: the first that fits is shown. */
  sections: { title: string; notes: string[] }[];
  items: MenuItem[];
  /** Preselected and tagged. -1: nothing is a default, so the plain prompt needs a number. */
  defaultIndex: number;
  /** Where the highlight starts when nothing is a default. Never tagged, and the plain prompt still needs a number. */
  startIndex?: number;
  /** False for a short list: letters do nothing and there is no search line. */
  searchable: boolean;
  /** The first word of the line left behind ("Model"). */
  doneLabel: string;
};

export type MenuState = {
  cursor: number;
  query: string;
  /** "q" was typed on an empty search: Enter or a short pause cancels, any other letter searches. */
  quitting: boolean;
  /** False until the person has moved, typed a number or found a row. Without a default, Enter only asks before that. */
  chosen: boolean;
  /** Text was typed since the menu opened. A slow paste looks the same, so a paying row is then always confirmed. */
  typed: boolean;
  /** Enter asked "Start <id>, pay as you go?": only this letter starts it. Enter is ignored, any other key ends the question. */
  asked: string | null;
  /** The letter of the last question, so the next one is another. */
  last: string;
  /** Enter was pressed and on a row that cannot start: the hint line says why until the next key. */
  refused: boolean;
  /** Models whose options are open. */
  open: readonly number[];
  /** First visible line of the list, and rows per page (both set by fit). */
  top: number;
  page: number;
};

export type MenuKey =
  | { name: "up" | "down" | "left" | "right" | "pageup" | "pagedown" | "home" | "end" | "enter" | "escape" | "backspace" | "cancel" | "pause" | "pastestart" | "pasteend" }
  | { name: "char"; char: string };

export type MenuSize = { columns: number; rows: number };
/** colour false: no escape codes in the text at all. accent: one quiet blue for the marker, for 256-colour terminals. */
export type MenuLook = { colour: boolean; accent: boolean };

/** "1M" from about 976,000 tokens up, else decimal thousands as the console writes them ("262K"). null when not reported. */
export function contextLabel(tokens: number | null): string | null {
  if (!tokens) return null;
  return tokens >= 976_000 ? `${Math.max(1, Math.round(tokens / 1_000_000))}M` : `${Math.max(1, Math.round(tokens / 1000))}K`;
}

// ---------------------------------------------------------------------------------------------
// Rows and keys
// ---------------------------------------------------------------------------------------------

export type MenuRow = { item: number; child: boolean; last: boolean; number: number | null; match: boolean };

const rootOf = (menu: Menu, i: number): number => menu.items[i]!.parent ?? i;
const childrenOf = (menu: Menu, root: number): number[] => menu.items.flatMap((m, i) => (m.parent === root ? [i] : []));
const squash = (s: string): string => s.toLowerCase().replace(/[^\p{L}\p{N}.]+/gu, "");

function matches(menu: Menu, i: number, words: string[]): boolean {
  const m = menu.items[i]!;
  const root = menu.items[rootOf(menu, i)]!;
  const text = `${m.name} ${m.id ?? ""} ${m.option ?? ""} ${m.search} ${root.search}`.toLowerCase();
  const tight = squash(text);
  return words.every((w) => text.includes(w) || (squash(w) !== "" && tight.includes(squash(w))));
}

const words = (query: string): string[] => query.toLowerCase().split(/\s+/).filter(Boolean);

/** The row a typed whole number points at, or null when the text is a search. */
export function numberedRow(menu: Menu, state: MenuState): number | null {
  if (!/^[1-9]\d*$/.test(state.query)) return null;
  return visibleRows(menu, { ...state, query: "" })[Number(state.query) - 1]?.item ?? null;
}

const isSearch = (menu: Menu, state: MenuState): boolean => state.query.trim() !== "" && !state.quitting && numberedRow(menu, state) === null;

/** The rows on show, in order. A search that only an option answers opens its model and shows just those options. */
export function visibleRows(menu: Menu, state: MenuState): MenuRow[] {
  const out: MenuRow[] = [];
  const add = (item: number, child: boolean, last: boolean, match: boolean, number: number | null) => out.push({ item, child, last, match, number });
  const search = isSearch(menu, state);
  const w = words(state.query);
  menu.items.forEach((m, i) => {
    if (m.parent !== null) return;
    const kids = childrenOf(menu, i);
    const open = state.open.includes(i);
    if (!search) {
      add(i, false, false, true, out.length + 1);
      if (open) kids.forEach((k, n) => add(k, true, n === kids.length - 1, true, out.length + 1));
      return;
    }
    const own = matches(menu, i, w);
    const shown = own ? (open ? kids : []) : kids.filter((k) => matches(menu, k, w));
    if (!own && !shown.length) return;
    add(i, false, false, own, null);
    shown.forEach((k, n) => add(k, true, n === shown.length - 1, true, null));
  });
  return out;
}

/** The first state: the default is highlighted (its model opened when it is an option), else the start row, else the first. */
export function firstState(menu: Menu): MenuState {
  const cursor = menu.defaultIndex >= 0 ? menu.defaultIndex : (menu.startIndex ?? 0);
  const parent = menu.items[cursor]?.parent ?? null;
  return { cursor, query: "", quitting: false, chosen: menu.defaultIndex >= 0, typed: false, asked: null, last: "", refused: false, open: parent === null ? [] : [parent], top: 0, page: 10 };
}

/** Letters that confirm paying: no q, n or y (they mean something already), and none that is easily misread. */
const LETTERS = "abcdefghjkmprstuvwxz";

/**
 * The letter that confirms paying, new for every question and other than the last one. Text from a slow paste looks like
 * typing, so a fixed key such as y could be answered by it; one letter in twenty only very rarely is.
 */
export function newLetter(last = ""): string {
  const free = [...LETTERS].filter((l) => l !== last);
  return free[randomInt(free.length)]!;
}

/**
 * One key (`alone`: nothing else came in the same read): the next state, and `done` with the picked item index, or null
 * when cancelled. `drop`: the question was closed, and the rest of what is coming must not be used.
 */
export function step(menu: Menu, from: MenuState, key: MenuKey, alone = true): { state: MenuState; done?: number | null; drop?: true } {
  if (from.asked !== null) {
    if (key.name === "enter" || key.name === "pause" || key.name === "pasteend") return { state: from };
    if (key.name === "escape" || key.name === "cancel") return { state: from, done: null };
    if (alone && key.name === "char" && key.char.toLowerCase() === from.asked) return { state: from, done: from.cursor };
    return { state: { ...from, asked: null, typed: from.typed || key.name === "char" }, drop: true };
  }
  const state: MenuState = { ...from, refused: false, typed: from.typed || key.name === "char" };
  const rows = visibleRows(menu, state);
  const at = rows.findIndex((r) => r.item === state.cursor);
  // Moving ends a typed number or a waiting "q"; a search stays.
  const settled: MenuState = isSearch(menu, state) ? state : { ...state, query: "", quitting: false };
  const go = (n: number) => (rows.length ? { state: { ...settled, chosen: true, cursor: rows[Math.max(0, Math.min(rows.length - 1, n))]!.item } } : { state });
  const typed = (query: string, quitting = false): { state: MenuState } => {
    const next: MenuState = { ...state, query, quitting, top: 0 };
    const jump = numberedRow(menu, next);
    if (jump !== null) return { state: { ...next, top: state.top, chosen: true, cursor: jump } };
    if (quitting) return { state: { ...next, top: state.top } };
    if (!words(query).length) {
      // The highlighted option stays in view when the search that opened its model is cleared.
      const parent = menu.items[state.cursor]!.parent;
      return { state: { ...next, open: parent === null || next.open.includes(parent) ? next.open : [...next.open, parent] } };
    }
    const found = visibleRows(menu, next);
    const keep = found.some((r) => r.item === state.cursor && r.match);
    const hit = keep ? state.cursor : found.find((r) => r.match)?.item;
    return { state: { ...next, chosen: state.chosen || hit !== undefined, cursor: hit ?? state.cursor } };
  };
  const root = rootOf(menu, state.cursor);
  const kids = childrenOf(menu, root);
  switch (key.name) {
    case "cancel":
      return { state, done: null };
    case "pause":
      return state.quitting ? { state, done: null } : { state };
    case "enter":
      if (state.quitting) return { state, done: null };
      if (at < 0) return { state };
      if (menu.items[state.cursor]!.state !== null) return { state: { ...state, refused: true } };
      // Without a default, an Enter that came with other text (a paste, or a fast "3" and Enter) only asks.
      if (state.chosen && !(state.typed && menu.items[state.cursor]!.pays) && (alone || menu.defaultIndex >= 0)) return { state, done: state.cursor };
      const letter = newLetter(state.last);
      return { state: { ...state, asked: letter, last: letter } };
    case "escape":
      return state.query && !state.quitting ? typed("") : { state, done: null };
    case "up":
      return go(at <= 0 ? rows.length - 1 : at - 1);
    case "down":
      return go(at === rows.length - 1 ? 0 : at + 1);
    case "pageup":
      return go(at - state.page);
    case "pagedown":
      return go(at + state.page);
    case "home":
      return go(0);
    case "end":
      return go(rows.length - 1);
    case "right":
      if (at < 0 || !kids.length || state.cursor !== root) return { state };
      if (state.open.includes(root) || rows[at + 1]?.child) return go(at + 1);
      return { state: { ...settled, open: [...state.open, root] } };
    case "left":
      if (at < 0) return { state };
      return { state: { ...settled, cursor: root, open: state.open.filter((x) => x !== root) } };
    case "pastestart":
    case "pasteend":
      return { state: from };
    case "backspace":
      return state.query ? typed([...state.query].slice(0, -1).join("")) : { state };
    case "char": {
      if (state.query === "" && key.char === " ") return { state };
      if (/^q$/i.test(key.char) && state.query === "") return menu.searchable ? typed(key.char, true) : { state, done: null };
      if (!menu.searchable) {
        const next = `${state.query}${key.char}`;
        const query = numberedRow(menu, { ...state, query: next }) !== null ? next : key.char;
        return numberedRow(menu, { ...state, query }) !== null ? typed(query) : { state };
      }
      return typed(`${state.query}${key.char}`);
    }
  }
}

/** Terminal input as keys. `rest` is an unfinished escape sequence, to be joined with the next chunk. */
export function decodeKeys(text: string): { keys: MenuKey[]; rest: string } {
  const keys: MenuKey[] = [];
  const names: Record<string, "up" | "down" | "left" | "right" | "pageup" | "pagedown" | "home" | "end"> = {
    A: "up", B: "down", C: "right", D: "left", H: "home", F: "end",
    "5~": "pageup", "6~": "pagedown", "1~": "home", "7~": "home", "4~": "end", "8~": "end",
  };
  let s = text;
  while (s) {
    if (s[0] === "\x1b") {
      const seq = /^\x1b(?:\[([0-9;?]*)([@-~])|O([A-Za-z]))/.exec(s);
      if (seq) {
        const code = seq[3] ?? (seq[2] === "~" ? `${seq[1]!.split(";")[0]}~` : seq[2]!);
        const name = code === "200~" ? "pastestart" : code === "201~" ? "pasteend" : names[code];
        if (name) keys.push({ name });
        s = s.slice(seq[0].length);
        continue;
      }
      if (/^\x1b(?:O|\[[0-9;?]*)?$/.test(s)) return { keys, rest: s };
      keys.push({ name: "escape" });
      s = s.slice(1);
      continue;
    }
    const char = String.fromCodePoint(s.codePointAt(0)!);
    s = s.slice(char.length);
    if (char === "\r" || char === "\n") keys.push({ name: "enter" });
    else if (char === "\x03") keys.push({ name: "cancel" });
    else if (char === "\x7f" || char === "\b") keys.push({ name: "backspace" });
    else if (char >= " " && !/\p{Cc}/u.test(char)) keys.push({ name: "char", char });
  }
  return { keys, rest: "" };
}

// ---------------------------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------------------------

type Tone = "plain" | "bold" | "dim" | "accent" | "caret";
type Seg = [text: string, tone?: Tone];

const cells = (s: string): number => Bun.stringWidth(s, { ambiguousIsNarrow: true });
/** Names and ids come from the server: nothing in them may move the cursor. */
const clean = (s: string): string => s.replace(/\p{Cc}+/gu, " ");

/** At most `max` columns, with "…" when shortened. Wide characters count as two. */
export function clip(s: string, max: number): string {
  if (cells(s) <= max) return s;
  let out = "";
  for (const { segment } of new Intl.Segmenter().segment(s)) {
    if (cells(out + segment) > max - 1) break;
    out += segment;
  }
  return max > 0 ? `${out}…` : "";
}
const padEnd = (s: string, w: number): string => s + " ".repeat(Math.max(0, w - cells(s)));
const padStart = (s: string, w: number): string => " ".repeat(Math.max(0, w - cells(s))) + s;

/** One line from its parts, never wider than `max`, styled only when the look has colour. */
function paint(segs: Seg[], max: number, look: MenuLook): string {
  let left = max;
  let out = "";
  for (const [raw, tone = "plain"] of segs) {
    if (left <= 0) break;
    const text = clip(raw, left);
    left -= cells(text);
    if (!look.colour || tone === "plain" || !text) out += text;
    else if (tone === "bold") out += `\x1b[1m${text}\x1b[22m`;
    else if (tone === "dim") out += `\x1b[2m${text}\x1b[22m`;
    else if (tone === "caret") out += `\x1b[7m${text}\x1b[27m`;
    else out += look.accent ? `\x1b[38;5;67m${text}\x1b[39m` : `\x1b[1m${text}\x1b[22m`;
  }
  return look.colour ? out : out.trimEnd();
}

/** `parts` joined with " · " into lines of at most `max` columns, broken between parts, inside one only when it must be. */
function wrapParts(parts: string[], max: number): string[] {
  const lines: string[] = [];
  let line = "";
  const push = (word: string, joiner: string) => {
    if (!line) line = word;
    else if (cells(line + joiner + word) <= max) line += joiner + word;
    else {
      lines.push(line);
      line = word;
    }
    while (cells(line) > max) {
      const chars = [...line];
      let n = chars.length;
      while (n > 1 && cells(chars.slice(0, n).join("")) > max) n--;
      lines.push(chars.slice(0, n).join(""));
      line = chars.slice(n).join("");
    }
  };
  for (const p of parts) {
    if (cells(p) <= max) push(p, " · ");
    else p.split(" ").forEach((word, i) => push(word, i ? " " : " · "));
  }
  if (line) lines.push(line);
  return lines;
}

type Column = "context" | "input" | "cached" | "output";
const COLUMN_TITLE: Record<Column, string> = { context: "Context", input: "Input", cached: "Cached", output: "Output" };
const COLUMN_SETS: Column[][] = [["context", "input", "cached", "output"], ["context", "input", "output"], ["input", "output"], ["input"]];

function cellOf(m: MenuItem, c: Column): string {
  if (c === "context") return m.context ?? "-";
  return m.price ? m.price[c] : m.priced ? "-" : "";
}

/** Prices line up on the decimal point: a rate with more decimals pushes the others left, never rounds. */
function decimals(items: MenuItem[], c: Column): number {
  return Math.max(0, ...items.map((m) => /\.(\d+)$/.exec(c === "context" ? "" : cellOf(m, c))?.[1]!.length ?? 0));
}
function alignCell(value: string, dec: number): string {
  const own = /\.(\d+)$/.exec(value)?.[1]!.length ?? null;
  return own === null ? value : value + " ".repeat(dec - own);
}

const familySize = (menu: Menu, i: number): number => childrenOf(menu, i).length + 1;

function tagsOf(menu: Menu, i: number, row: { open: boolean; short: boolean }): string {
  const m = menu.items[i]!;
  const size = m.parent === null ? familySize(menu, i) : 1;
  const options = size === 1 ? null : row.open ? (row.short ? null : "Standard") : row.short ? `+${size - 1}` : `${size} options`;
  return [m.parent === null ? m.option : null, m.state, i === menu.defaultIndex && m.id !== null ? "default" : null, m.recommended ? "recommended" : null, options].filter(Boolean).join(" · ");
}
const rowName = (m: MenuItem): string => clean(m.parent === null ? m.name : (m.option ?? m.name));

/** Without a column for it, an option that stands alone carries its label in its name, so no two rows read the same. */
const aloneName = (m: MenuItem): string => (m.parent === null && m.option ? `${rowName(m)}, ${clean(m.option)}` : rowName(m));

type Layout = { width: number; /** No column was left out. */ complete: boolean; gap: number; numbers: number; name: number; tag: number; short: boolean; columns: { key: Column; width: number; decimals: number }[] };

/** Column widths for the whole menu, so nothing shifts while moving, opening or searching. */
function layoutOf(menu: Menu, columns: number): Layout {
  const items = menu.items;
  const room = Math.max(8, columns - 4);
  const numbers = String(items.length).length;
  const lead = 2 + numbers + 2;
  const name = Math.max(...items.map((m) => cells(rowName(m)) + (m.parent === null ? 0 : 2)));
  const loneName = Math.max(name, ...items.map((m) => cells(aloneName(m))));
  const tag = (short: boolean) => Math.max(0, ...items.flatMap((m, i) => (m.parent === null ? [false, true] : [false]).map((open) => cells(tagsOf(menu, i, { open, short })))));
  const used = (["context", "input", "cached", "output"] as Column[]).filter((c) => items.some((m) => (c === "context" ? m.context : m.price)));
  const column = (key: Column) => {
    const dec = decimals(items, key);
    return { key, decimals: dec, width: Math.max(cells(COLUMN_TITLE[key]), ...items.map((m) => cells(alignCell(cellOf(m, key), dec)))) };
  };
  const fits = (set: Column[], gap: number, short: boolean, withTag: boolean): Layout | null => {
    const cols = set.filter((c) => used.includes(c)).map(column);
    const tagWidth = withTag ? tag(short) : 0;
    const names = withTag ? name : loneName;
    const figures = cols.reduce((n, c) => n + gap + c.width, 0);
    const need = lead + names + (tagWidth ? gap + tagWidth : 0) + figures;
    if (need > room) return null;
    // Wide enough for the section headings and a little air, but never a line across a wide window.
    const headings = Math.max(0, ...menu.sections.filter((_, i) => items.some((m) => m.section === i)).map((s) => cells([s.title, ...s.notes.slice(0, 1)].join(" · "))));
    return { width: Math.min(room, Math.max(need + 4, headings + figures, 76)), complete: cols.length === used.length, gap, numbers, name: names, tag: tagWidth, short, columns: cols };
  };
  for (const [set, gap, short, withTag] of [
    [0, 3, false, true], [1, 3, false, true], [1, 2, false, true], [1, 2, true, true],
    [2, 2, false, true], [2, 2, true, true], [3, 2, true, true], [2, 2, true, false], [3, 2, true, false],
  ] as const) {
    const l = fits(COLUMN_SETS[set]!, gap, short, withTag);
    if (l) return l;
  }
  // Very narrow: the input price stays when a readable name still fits, and the name is shortened.
  const input = used.includes("input") ? column("input") : null;
  const left = room - lead - (input ? 2 + input.width : 0);
  return left >= 12 && input
    ? { width: room, complete: false, gap: 2, numbers, name: left, tag: 0, short: true, columns: [input] }
    : { width: room, complete: false, gap: 2, numbers, name: Math.max(1, room - lead), tag: 0, short: true, columns: [] };
}

/** The highlighted row in full: name, exact id, then its context, price or the reason it cannot be used yet. */
function detailOf(menu: Menu, i: number, { width, complete }: Layout, refused = false): Seg[][] {
  const m = menu.items[i]!;
  if (m.id === null && !m.facts.length) return [];
  const option = m.option ?? (familySize(menu, i) > 1 ? "Standard" : null);
  const name = clean(m.name);
  const full = option ? `${name} · ${option}` : name;
  const id = clean(m.id ?? "");
  const head: Seg[][] = cells(full) + 3 + cells(id) <= width
    ? [[[name, "bold"], [full.slice(name.length), "dim"], [" ".repeat(width - cells(full) - cells(id))], [id]]]
    : [...wrapParts([full], width).map((l): Seg[] => [[l, "bold"]]), ...wrapParts([id], width).map((l): Seg[] => [[l]])];
  const reason = m.reason ? wrapParts([clean(m.reason)], width) : [];
  const rest = wrapParts((complete && m.notes.length ? m.notes : m.facts).map(clean), width);
  return [...head, ...reason.map((l): Seg[] => [[l, refused ? "bold" : "plain"]]), ...rest.map((l): Seg[] => [[l, "dim"]])];
}

type Line = { kind: "gap" } | { kind: "heading"; section: number } | { kind: "row"; row: MenuRow };

function listLines(menu: Menu, rows: MenuRow[]): Line[] {
  const out: Line[] = [];
  let section = rows.length ? menu.items[rows[0]!.item]!.section : 0;
  for (const row of rows) {
    const s = menu.items[row.item]!.section;
    if (s !== section) out.push({ kind: "gap" }, { kind: "heading", section: s });
    section = s;
    out.push({ kind: "row", row });
  }
  return out;
}

/** How the window is shared out. `roomy` adds blank lines when the list does not need them. */
function shareOut(menu: Menu, state: MenuState, size: MenuSize, layout: Layout) {
  const lines = listLines(menu, visibleRows(menu, state));
  // While searching the list keeps its height, so the details below stay where they are.
  const full = isSearch(menu, state) ? listLines(menu, visibleRows(menu, { ...state, query: "" })).length : 0;
  const want = Math.max(lines.length, full, 1);
  const lengths = menu.items.map((_, i) => detailOf(menu, i, layout).length);
  const detail = Math.max(0, ...lengths);
  const head = menu.sections.some((s) => s.title) || layout.columns.length ? 1 : 0;
  const search = menu.searchable ? 1 : 0;
  const tight = 1 + search + head + (detail ? 1 + detail : 0) + 1;
  const airy = tight + 2 + search + (detail ? 1 : 0) + 1;
  const roomy = size.rows - airy >= Math.min(want, 8);
  return { lines, detail, head, roomy, height: Math.max(1, Math.min(want, size.rows - (roomy ? airy : tight))) };
}

/** The same state scrolled so that the highlighted row (and its open options, when they fit) is in view. */
export function fit(menu: Menu, state: MenuState, size: MenuSize): MenuState {
  const { lines, height } = shareOut(menu, state, size, layoutOf(menu, size.columns));
  const at = lines.findIndex((l) => l.kind === "row" && l.row.item === state.cursor);
  let top = Math.max(0, Math.min(state.top, lines.length - height));
  if (at >= 0) {
    let last = at;
    while (state.cursor === rootOf(menu, state.cursor) && isChild(lines[last + 1])) last++;
    if (last >= top + height) top = last - height + 1;
    if (at < top) top = at;
  }
  // The line above the list names the section of its first row, so a heading is never the first line of the list.
  while (top < lines.length - 1 && lines[top]!.kind !== "row") top++;
  return { ...state, top, page: Math.max(1, height - 1) };
}
const isChild = (l: Line | undefined): boolean => l?.kind === "row" && l.row.child;

function headingSegs(menu: Menu, section: number, layout: Layout, titles: boolean): Seg[] {
  const s = menu.sections[section]!;
  const right = titles ? layout.columns.map((c) => " ".repeat(layout.gap) + padStart(COLUMN_TITLE[c.key], c.width)).join("") : "";
  const room = layout.width - cells(right);
  const title = clip(s.title, room);
  const note = s.notes.find((n) => cells(`${title} · ${n}`) <= room);
  const said = note ? ` · ${note}` : "";
  return [[title], [said, "dim"], [" ".repeat(Math.max(0, room - cells(title + said)))], [right, "dim"]];
}

function rowSegs(menu: Menu, state: MenuState, row: MenuRow, layout: Layout): Seg[] {
  const m = menu.items[row.item]!;
  const on = row.item === state.cursor;
  const quiet = m.state !== null || !row.match;
  const branch = row.child ? (row.last ? "└ " : "├ ") : "";
  const open = !row.child && state.open.includes(row.item);
  const name = clip(layout.tag ? rowName(m) : aloneName(m), layout.name - cells(branch));
  const segs: Seg[] = [
    [on ? "❯ " : "  ", "accent"],
    [`${padStart(row.number === null ? "" : String(row.number), layout.numbers)}  `, "dim"],
    [branch, "dim"],
    [name, on ? "bold" : quiet ? "dim" : "plain"],
    [" ".repeat(Math.max(0, layout.name - cells(branch + name)))],
  ];
  if (layout.tag) segs.push([" ".repeat(layout.gap) + padEnd(clean(tagsOf(menu, row.item, { open: open || Boolean(!row.match), short: layout.short })), layout.tag), "dim"]);
  const right = layout.columns.reduce((n, c) => n + layout.gap + c.width, 0);
  const used = segs.reduce((n, [t]) => n + cells(t), 0);
  segs.push([" ".repeat(Math.max(0, layout.width - right - used))]);
  for (const c of layout.columns) {
    const text = padStart(alignCell(cellOf(m, c.key), c.decimals), c.width);
    segs.push([" ".repeat(layout.gap) + text, on && !quiet ? "plain" : "dim"]);
  }
  return segs;
}

function hintSegs(menu: Menu, state: MenuState, width: number): Seg[] {
  const root = rootOf(menu, state.cursor);
  const size = familySize(menu, root);
  const shown = visibleRows(menu, state).some((r) => r.item === state.cursor);
  const usable = shown && menu.items[state.cursor]!.state === null;
  const keys: [string, string][] = [];
  if (state.asked) keys.push([state.asked, "to start"], ["esc", "to cancel"]);
  else if (state.quitting) keys.push(["↵", "to cancel"], ["", "or keep typing to search"]);
  else {
    if (menu.items.every((m) => m.state !== null)) keys.push(["", "None can start now"]);
    else if (state.refused) keys.push(["", "This one cannot start now"]);
    if (shown) {
      keys.push(["↑↓", state.chosen ? "move" : "choose"]);
      if (size > 1 && state.open.includes(root)) keys.push(["←", "close"]);
      else if (size > 1 && state.cursor === root && !isSearch(menu, state)) keys.push(["→", "options"]);
      if (usable && state.chosen) keys.push(["↵", "start"]);
    }
    keys.push(!state.query ? ["esc", "to cancel"] : usable ? ["esc", "clear"] : ["esc", "to see all models"]);
  }
  const length = () => keys.reduce((n, [k, l]) => n + (k ? cells(k) + 1 : 0) + cells(l) + 3, -3);
  // The way out and a message stay; before a choice is made, "choose" also outlives "options".
  while (keys.length > 1 && length() > width) {
    const options = state.chosen ? -1 : keys.findIndex(([, l]) => l === "options");
    keys.splice(options >= 0 ? options : state.quitting || (keys.length > 2 && !keys[0]![0]) ? 1 : 0, 1);
  }
  return keys.flatMap(([k, l], i): Seg[] => [[i ? "   " : ""], [k], [k ? ` ${l}` : l, "dim"]]);
}

/** What is asked before a start is paid from the balance: the exact id and who pays, never shortened. */
function questionOf(menu: Menu, index: number): [string, string] {
  const m = menu.items[index]!;
  return [`Start ${clean(m.id ?? m.name)},`, `${menu.sections[m.section]!.title.toLowerCase()}?`];
}

/** The whole screen as text: at most `size.rows` lines, none wider than the window. `state` should come from fit. */
export function render(menu: Menu, state: MenuState, size: MenuSize, look: MenuLook): string {
  const layout = layoutOf(menu, size.columns);
  const { lines, detail, head, roomy, height } = shareOut(menu, state, size, layout);
  const top = fit(menu, state, size).top;
  const shown = lines.slice(top, top + height);
  const out: Seg[][] = [];
  const gap = () => {
    if (roomy) out.push([]);
  };
  gap();
  const aside = clip(menu.aside, Math.max(0, layout.width - cells(menu.title) - 2));
  out.push([[menu.title, "bold"], [" ".repeat(Math.max(0, layout.width - cells(menu.title) - cells(aside)))], [aside, "dim"]]);
  gap();
  if (menu.searchable) {
    const found = isSearch(menu, state) ? visibleRows(menu, state).filter((r) => r.match).length : null;
    const count = found === null ? "" : found === 1 ? "1 match" : `${found} matches`;
    if (state.query) {
      const typed = clip(clean(state.query), Math.max(1, layout.width - cells(count) - 3));
      const caret: Seg = look.colour ? [" ", "caret"] : ["_"];
      out.push([[typed], caret, [" ".repeat(Math.max(1, layout.width - cells(typed) - 1 - cells(count)))], [count, "dim"]]);
    } else out.push([look.colour ? ["T", "caret"] : ["T"], ["ype to search", "dim"]]);
    gap();
  }
  if (head) {
    const first = shown.find((l) => l.kind === "row");
    out.push(first?.kind === "row" ? headingSegs(menu, menu.items[first.row.item]!.section, layout, true) : []);
  }
  if (!lines.length) out.push([[`No model matches "${clean(state.query)}".`, "dim"]]);
  for (const l of shown) out.push(l.kind === "gap" ? [] : l.kind === "heading" ? headingSegs(menu, l.section, layout, false) : rowSegs(menu, state, l.row, layout));
  const drawn = lines.length ? shown.length : 1;
  for (let i = drawn; i < height; i++) out.push([]);
  if (detail) {
    const rowsIn = (ls: Line[]) => ls.filter((l) => l.kind === "row").length;
    const above = rowsIn(lines.slice(0, top));
    const below = rowsIn(lines.slice(top + height));
    const cue = [above ? `↑ ${above}` : "", below ? `↓ ${below}` : ""].filter(Boolean).join("  ");
    const more = cue ? ` ${cue} more` : "";
    gap();
    out.push([["─".repeat(Math.max(0, layout.width - cells(more))) + more, "dim"]]);
    const about = visibleRows(menu, state).some((r) => r.item === state.cursor) ? detailOf(menu, state.cursor, layout, state.refused) : [];
    for (let i = 0; i < detail; i++) out.push(about[i] ?? []);
  }
  gap();
  const hint = hintSegs(menu, state, layout.width);
  if (state.asked) {
    const parts = questionOf(menu, state.cursor);
    const question = parts.join(" ");
    if (cells(question) + 3 + hint.reduce((n, [t]) => n + cells(t), 0) <= layout.width) hint.unshift([question, "bold"], ["   "]);
    else {
      // On its own lines above the keys, in place of the blank line and, when that is not enough, the last details.
      const asks = (cells(question) <= layout.width ? [question] : parts.flatMap((p) => wrapParts([p], layout.width))).map((l): Seg[] => [[l, "bold"]]);
      out.splice(-asks.length, asks.length, ...asks);
    }
  }
  out.push(hint);
  return out
    .slice(0, size.rows)
    .map((segs) => paint(segs.length ? [["  "], ...segs] : [], size.columns, look))
    .join("\n");
}

/** The one line left behind after a pick, shortened from the end to fit. */
export function doneLine(menu: Menu, index: number, columns: number, look: MenuLook): string {
  const m = menu.items[index]!;
  const name = clean(m.name);
  const rest = [m.option, m.id, ...m.done].filter((x): x is string => Boolean(x)).map(clean);
  while (rest.length > (m.option ? 2 : 1) && cells([menu.doneLabel, "", name].join(" ") + rest.map((r) => ` · ${r}`).join("")) > columns) rest.pop();
  return paint([[`${menu.doneLabel}  `, "dim"], [name, "bold"], [rest.map((r) => ` · ${r}`).join(""), "dim"]], Math.max(columns, 20), look);
}

/** The numbered list for terminals that cannot draw: same order and sections, every option listed, no escape codes. */
export function plainMenu(menu: Menu, columns: number): string[] {
  const numbers = String(menu.items.length).length;
  const lead = " ".repeat(2 + numbers + 2);
  const names = menu.items.map((m, i) => {
    const tags = [m.parent === null && m.option ? m.option : null, m.state, i === menu.defaultIndex ? "default" : null, m.recommended ? "recommended" : null].filter(Boolean).join(", ");
    return clean(`${m.parent === null ? "" : "  "}${rowName(m)}${tags ? ` (${tags})` : ""}`);
  });
  const keys = (["context", "input", "cached", "output"] as Column[]).filter((c) => menu.items.some((m) => (c === "context" ? m.context : m.price)));
  const cols: { title: string; values: string[]; right: boolean }[] = [
    { title: "", values: names, right: false },
    ...(menu.items.some((m) => m.id) ? [{ title: "Model ID", values: menu.items.map((m) => clean(m.id ?? "")), right: false }] : []),
    ...keys.map((k) => ({ title: COLUMN_TITLE[k], values: menu.items.map((m) => alignCell(cellOf(m, k), decimals(menu.items, k))), right: true })),
  ];
  const widths = cols.map((c) => Math.max(cells(c.title), ...c.values.map(cells)));
  const table = lead.length + widths.reduce((a, b) => a + b + 2, -2) <= columns;
  const line = (values: string[]) => values.map((v, i) => (cols[i]!.right ? padStart(v, widths[i]!) : padEnd(v, widths[i]!))).join("  ");
  const out: string[] = [menu.aside ? `${menu.title} for ${menu.aside}` : menu.title];
  let section = -1;
  menu.items.forEach((m, i) => {
    if (m.section !== section) {
      const s = menu.sections[m.section]!;
      if (s.title) out.push("", ...wrapParts([s.title, ...s.notes.slice(0, 1)], columns - 2).map((l) => `  ${l}`));
      if (table && section === -1 && cols.length > 1) out.push((lead + line(cols.map((c) => c.title))).trimEnd());
      section = m.section;
    }
    const number = `  ${padStart(String(i + 1), numbers)}. `.padEnd(lead.length);
    if (table) {
      out.push((number + line(cols.map((c) => c.values[i]!))).trimEnd());
      // The table has no room for a reason, or for why one price among others is missing: it follows on its own line.
      if (m.reason) out.push(...wrapParts([clean(m.reason ?? "")], columns - lead.length - 2).map((l) => `${lead}  ${l}`));
      if (m.priced && !m.price && keys.includes("input")) out.push(...wrapParts([clean(m.facts.at(-1) ?? "")], columns - lead.length - 2).map((l) => `${lead}  ${l}`));
    } else {
      const full = m.parent === null ? names[i]! : `${clean(m.name)} · ${names[i]!.trimStart()}`;
      const [first, ...more] = wrapParts([full], columns - lead.length);
      out.push(`${number}${first}`, ...more.map((l) => lead + l));
      const facts = m.price
        ? [...(m.reason ? [m.reason] : []), m.context ?? "-", `${m.price.input} input`, `${m.price.cached} cached`, `${m.price.output} output`]
        : [...(m.reason ? [m.reason] : []), ...m.facts];
      out.push(...wrapParts([...(m.id ? [m.id] : []), ...facts].map(clean), columns - lead.length).map((l) => lead + l));
    }
  });
  return out;
}

// ---------------------------------------------------------------------------------------------
// The terminal
// ---------------------------------------------------------------------------------------------

export type MenuInput = Readable & { isTTY?: boolean; isRaw?: boolean; setRawMode?: (on: boolean) => unknown };
export type MenuOutput = Writable & { isTTY?: boolean; columns?: number; rows?: number };
export type MenuTerminal = { input: MenuInput; output: MenuOutput; env: NodeJS.ProcessEnv; platform?: NodeJS.Platform };

const MIN_SIZE: MenuSize = { columns: 40, rows: 12 };
const QUIT_PAUSE_MS = 800;
/** Cursor hidden, alternate screen, no line wrap, pasted text marked as such; and back. */
const ENTER_SCREEN = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h";
const LEAVE_SCREEN = "\x1b[?2026l\x1b[?2004l\x1b[?7h\x1b[?25h\x1b[?1049l";

/** True when the terminal can show the drawn menu; otherwise the numbered list is used. */
export function canDraw(t: MenuTerminal): boolean {
  const term = t.env.TERM ?? ((t.platform ?? process.platform) === "win32" ? "windows" : "");
  if (!t.input.isTTY || !t.output.isTTY || !t.input.setRawMode || !term || term === "dumb") return false;
  return (t.output.columns ?? 0) >= MIN_SIZE.columns && (t.output.rows ?? 0) >= MIN_SIZE.rows;
}

export function lookFor(env: NodeJS.ProcessEnv): MenuLook {
  const colour = !env.NO_COLOR && env.TERM !== "dumb";
  return { colour, accent: colour && (/256color/.test(env.TERM ?? "") || Boolean(env.COLORTERM)) };
}

/** Ask. Resolves with the picked item index, or null when the person cancels. */
export async function runMenu(menu: Menu, t: MenuTerminal): Promise<number | null> {
  if (!canDraw(t)) {
    const answer = await askPlain(menu, t);
    if ((await dropRest(t.input)) || answer === null) return null;
    // A number is typed, so a paying row is confirmed as in the drawn menu.
    if (menu.items[answer]!.pays && t.input.isTTY && !(await askLetter(questionOf(menu, answer).join(" "), t))) return null;
    return answer;
  }
  const picked = await runDrawn(menu, t);
  if (picked !== null) t.output.write(`${doneLine(menu, picked, t.output.columns ?? 80, lookFor(t.env))}\n`);
  return picked;
}

/** A lone Esc byte is the Esc key when nothing follows it for this long. */
const ESC_WAIT_MS = 50;
/** Input that keeps coming with smaller gaps than this is one paste or a held key, not a person typing on. */
const REST_QUIET_MS = 60;

/** Runs `undo` when the process ends or is told to; the signal then does what it always does. Returns how to stop that. */
function whenKilled(undo: () => void): () => void {
  const signals = (["SIGINT", "SIGTERM", "SIGHUP"] as const).map((sig) => [sig, () => {
    undo();
    process.kill(process.pid, sig);
  }] as const);
  for (const [sig, fn] of signals) process.on(sig, fn);
  process.on("exit", undo);
  return () => {
    for (const [sig, fn] of signals) process.off(sig, fn);
    process.off("exit", undo);
  };
}

/**
 * After an answer: drop what came with it (the rest of a paste, a held Enter), which would otherwise be typed into the next
 * question, the coding tool or the shell. Ends at the first short silence, so what a person types afterwards is kept.
 * Raw while it reads, so an unfinished line is dropped too. True when Ctrl+C came.
 */
export async function dropRest(input: MenuInput): Promise<boolean> {
  if (!input.isTTY || !input.setRawMode || input.readableEnded) return false;
  const wasRaw = Boolean(input.isRaw);
  if (!wasRaw) {
    // Reading has to start anew after the switch to raw: a reader already waiting is not told of an unfinished line.
    input.pause();
    await Bun.sleep(0);
  }
  return new Promise((resolve) => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const end = () => {
      clearTimeout(timer);
      off();
      input.off("data", onData);
      input.off("end", stop);
      if (wasRaw) return; // the menu puts the terminal back itself
      input.setRawMode?.(false);
      input.pause();
    };
    const stop = () => {
      end();
      resolve(cancelled);
    };
    const onData = (chunk: Buffer | string) => {
      cancelled ||= chunk.includes("\x03");
      clearTimeout(timer);
      timer = setTimeout(stop, REST_QUIET_MS);
    };
    const off = whenKilled(end);
    timer = setTimeout(stop, REST_QUIET_MS);
    // Already raw: setting it again would make raw the state that is restored at the end.
    if (!wasRaw) input.setRawMode?.(true);
    input.on("data", onData);
    input.on("end", stop);
    input.resume();
  });
}

/**
 * Terminal input as keys, read by read. Sequences split over reads are joined again; that includes the marks around a
 * paste, however long the gap, except a gap after the very first byte of the opening mark, which looks like the Esc key.
 */
function keyReader(onKeys: (keys: MenuKey[]) => void, guard: (fn: () => void) => void) {
  const decoder = new TextDecoder();
  let rest = "";
  let escaped = false;
  let pasting = false;
  let wait: ReturnType<typeof setTimeout> | undefined;
  return {
    read(chunk: Buffer | string) {
      clearTimeout(wait);
      const text = typeof chunk === "string" ? chunk : decoder.decode(chunk, { stream: true });
      const { keys, rest: left } = decodeKeys((escaped && /^\[20[01]~/.test(text) ? "\x1b" : rest) + text);
      escaped = false;
      rest = left;
      for (const k of keys) if (k.name === "pastestart" || k.name === "pasteend") pasting = k.name === "pastestart";
      // A lone Esc looks like the start of an arrow key: it counts as Esc when nothing follows. In a paste it is the closing mark.
      if (rest === "\x1b" && !pasting) {
        wait = setTimeout(() => guard(() => {
          rest = "";
          escaped = true;
          onKeys([{ name: "escape" }]);
        }), ESC_WAIT_MS);
      }
      if (keys.length || !rest) onKeys(keys);
    },
    stop: () => clearTimeout(wait),
  };
}

/**
 * The question that confirms paying, outside the menu: `letter` alone in its read is a yes. Enter is ignored; any other key
 * is a no, once the rest of its burst (all of a marked paste) has been dropped. False without a terminal.
 */
export async function askLetter(question: string, t: MenuTerminal, letter = newLetter()): Promise<boolean> {
  const { input, output } = t;
  if (!input.isTTY || !input.setRawMode || (await dropRest(input))) return false;
  await Bun.sleep(0); // see dropRest: reading starts anew after the switch to raw
  const marks = t.env.TERM !== "dumb";
  return new Promise((resolve, reject) => {
    let closed = false;
    let pasting = false;
    let over = false;
    const restore = () => {
      if (over) return;
      over = true;
      off();
      input.setRawMode?.(false);
      input.pause();
      output.write(marks ? "\x1b[?2004l\n" : "\n");
    };
    const finish = (yes: boolean) => {
      reader.stop();
      input.off("data", onData);
      input.off("end", onEnd);
      void dropRest(input).then((cancelled) => {
        restore();
        resolve(yes && !cancelled);
      }).catch(reject);
    };
    const reader = keyReader((keys) => {
      for (const key of keys) {
        if (key.name === "cancel" || (key.name === "escape" && !pasting)) return finish(false);
        if (key.name === "pastestart" || key.name === "pasteend") pasting = key.name === "pastestart";
        if (!closed && keys.length === 1 && key.name === "char" && key.char.toLowerCase() === letter) return finish(true);
        closed ||= key.name !== "enter";
      }
      if (closed && !pasting) finish(false);
    }, (fn) => fn());
    const onData = (chunk: Buffer | string) => reader.read(chunk);
    const onEnd = () => finish(false);
    const off = whenKilled(restore);
    input.setRawMode?.(true);
    input.on("data", onData);
    input.on("end", onEnd);
    input.resume();
    const [says, keys, room] = [clean(question), `${letter} to start   esc to cancel`, Math.max(30, (output.columns || 80) - 2)];
    const lines = cells(`${says}   ${keys}`) <= room ? [`${says}   ${keys}`] : [...wrapParts([says], room), keys];
    output.write(`${lines.join("\r\n")} ${marks ? "\x1b[?2004h" : ""}`);
  });
}

function runDrawn(menu: Menu, t: MenuTerminal): Promise<number | null> {
  const { input, output } = t;
  const look = lookFor(t.env);
  return new Promise((resolve, reject) => {
    const wasRaw = Boolean(input.isRaw);
    let state = firstState(menu);
    let ready = false;
    let over = false;
    let leaving = false;
    let pasting = false;
    /** A question was closed: what keeps coming, up to the first short silence outside a paste, is dropped. */
    let dropping = false;
    let wait: ReturnType<typeof setTimeout> | undefined;
    const size = (): MenuSize => ({ columns: output.columns || 80, rows: output.rows || 24 });
    const draw = () => {
      state = fit(menu, state, size());
      const text = render(menu, state, size(), look).split("\n").map((l) => `${l}\x1b[K`).join("\r\n");
      // One write inside a synchronized update: no flicker, no half-drawn screen.
      output.write(`\x1b[?2026h\x1b[H${text}\x1b[J\x1b[?2026l`);
    };
    const restore = () => {
      if (over) return;
      over = true;
      clearTimeout(wait);
      reader.stop();
      input.off("data", onData);
      input.off("end", onEnd);
      output.off("resize", onResize);
      off();
      try {
        input.setRawMode?.(wasRaw);
      } finally {
        input.pause();
        if (ready) output.write(LEAVE_SCREEN);
      }
    };
    const guard = (fn: () => void) => {
      try {
        fn();
      } catch (err) {
        restore();
        reject(err);
      }
    };
    const finish = (picked: number | null) => {
      if (leaving) return;
      leaving = true;
      clearTimeout(wait);
      reader.stop();
      input.off("data", onData);
      input.off("end", onEnd);
      void dropRest(input).then((cancelled) => {
        restore();
        resolve(cancelled ? null : picked);
      }).catch(reject);
    };
    const press = (keys: MenuKey[]) => {
      for (const key of keys) {
        const mark = key.name === "pastestart" || key.name === "pasteend";
        if (mark) pasting = key.name === "pastestart";
        // Terminals that mark a paste: its text can search, but no key in it does anything, however many reads it takes.
        if (dropping && key.name === "char") state = { ...state, typed: true };
        if (key.name !== "cancel" && (dropping || (pasting && !mark && (key.name !== "char" || !menu.searchable)))) continue;
        const r = step(menu, state, key, keys.length === 1 && !pasting);
        state = r.state;
        if (r.done !== undefined) return finish(r.done);
        dropping = r.drop === true;
      }
      draw();
      if (dropping) wait = setTimeout(() => (dropping = pasting), REST_QUIET_MS);
      else if (state.quitting && !pasting) wait = setTimeout(() => guard(() => press([{ name: "pause" }])), QUIT_PAUSE_MS);
    };
    const reader = keyReader((keys) => press(keys), guard);
    const onData = (chunk: Buffer | string) => guard(() => {
      // Keys typed before the menu was on screen are dropped: an early Enter must not start a model.
      if (!ready) return chunk.includes("\x03") ? finish(null) : undefined;
      clearTimeout(wait);
      reader.read(chunk);
    });
    const onEnd = () => finish(null);
    const onResize = () => guard(() => {
      if (ready) draw();
    });
    const off = whenKilled(restore);
    guard(() => {
      input.setRawMode?.(true);
      input.on("data", onData);
      input.on("end", onEnd);
      output.on("resize", onResize);
      input.resume();
      setTimeout(() => guard(() => {
        if (over || leaving) return;
        ready = true;
        output.write(ENTER_SCREEN);
        draw();
      }), 40);
    });
  });
}

async function askPlain(menu: Menu, t: MenuTerminal): Promise<number | null> {
  const columns = t.output.columns || 80;
  t.output.write(`${plainMenu(menu, columns).join("\n")}\n\n`);
  // Not a readline "terminal": that one writes escape codes for the prompt.
  const rl = createInterface({ input: t.input, output: t.output, terminal: false });
  // Lines are queued, so an answer that arrives early is not lost. null: the input ended, or Ctrl+C.
  const answers: (string | null)[] = [];
  let wake = () => {};
  const answer = (a: string | null) => {
    answers.push(a);
    wake();
  };
  const stop = () => answer(null);
  rl.on("line", answer);
  rl.on("close", stop);
  process.on("SIGINT", stop);
  try {
    if (menu.items.every((m) => m.state !== null)) t.output.write("None of these can be started now.\n");
    for (;;) {
      const hint = menu.defaultIndex >= 0 ? ` [${menu.defaultIndex + 1}]` : "";
      t.output.write(`Number${hint} (q to cancel): `);
      while (!answers.length) await new Promise<void>((resolve) => (wake = resolve));
      const a = answers.shift()?.trim();
      if (a === undefined) {
        t.output.write("\n");
        return null;
      }
      if (/^q(uit)?$/i.test(a)) return null;
      if (!a && menu.defaultIndex >= 0) return menu.defaultIndex;
      const n = Number(a);
      if (/^\d+$/.test(a) && n >= 1 && n <= menu.items.length) {
        const m = menu.items[n - 1]!;
        if (m.state === null) return n - 1;
        t.output.write(`${clean(m.option ? `${m.name}, ${m.option}` : m.name)} cannot be started. ${clean(m.reason ?? m.state)}. Choose another number.\n`);
        continue;
      }
      t.output.write(`Type a number from 1 to ${menu.items.length}.\n`);
    }
  } finally {
    process.off("SIGINT", stop);
    rl.off("close", stop);
    rl.close();
  }
}
