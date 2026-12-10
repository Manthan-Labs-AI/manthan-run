/**
 * gpt-oss Harmony output split for the answer channel.
 *
 * gpt-oss speaks the Harmony format: each message is
 *   <|start|>{role}<|channel|>{channel}[ to={recipient}][<|constrain|>{fmt}]<|message|>{body}<|end|>
 * closed by <|end|>, <|return|> (last final message) or <|call|> (tool call).
 * vLLM's openai_gptoss reasoning parser normally strips this and sends the
 * analysis channel as delta.reasoning and the final channel as delta.content.
 * Prod (2026-11-26, vLLM 0.28.0, gpt-oss-120b) showed it can miss: content
 * began with raw `<|start|>assistant<|channel|>...`. The markers can also be
 * split across SSE chunks.
 *
 * This is a parser for the model's own declared format, not a rewrite of its
 * words: control sequences and header fields (role, channel name, recipient,
 * constrain type) never reach content; analysis bodies go to reasoning; final
 * bodies go to content. Text outside any Harmony header (what the upstream
 * parser already classified as content) passes through unchanged, so a clean
 * upstream stream is an identity transform.
 *
 * A commentary body addressed to a recipient (`to=functions.x`) is a tool call
 * the upstream tool parser should have caught. We do not fabricate a call from
 * it here; it is kept off the answer channel (reasoning) and counted so the
 * caller can log it.
 */

export type HarmonyEmit = { reasoning?: string; content?: string };

export const HARMONY_CONTROL_MARKERS = [
  "<|start|>",
  "<|channel|>",
  "<|message|>",
  "<|constrain|>",
  "<|end|>",
  "<|return|>",
  "<|call|>",
] as const;

type Route = "content" | "reasoning";

export type HarmonySplitStats = {
  /** Harmony control sequences seen on the content channel. */
  markers: number;
  /** Characters of message bodies routed to reasoning. */
  reasoning_chars: number;
  /** Recipient-addressed (tool) bodies kept off content. */
  recipient_bodies: number;
  /** Header bytes dropped at flush because no <|message|> followed. */
  dangling_header_chars: number;
};

function routeForHeader(header: string): { route: Route; recipient: boolean } {
  const ch = /<\|channel\|>\s*([A-Za-z_]+)/.exec(header);
  const channel = ch ? ch[1]!.toLowerCase() : "";
  const recipient = /(^|\s)to=\S/.test(header.replace(/<\|[a-z_]+\|>/g, " "));
  if (recipient) return { route: "reasoning", recipient: true };
  if (channel === "analysis") return { route: "reasoning", recipient: false };
  // final, commentary preamble (user-visible per the Harmony spec), or none.
  return { route: "content", recipient: false };
}

/** Length of the longest suffix of `s` that is a proper prefix of a marker. */
function heldMarkerPrefix(s: string): number {
  const max = Math.min(s.length, 12);
  for (let n = max; n >= 1; n--) {
    const tail = s.slice(-n);
    if (!tail.startsWith("<")) continue;
    for (const m of HARMONY_CONTROL_MARKERS) {
      if (m.length > n && m.startsWith(tail)) return n;
    }
  }
  return 0;
}

export function createHarmonyContentSplitter() {
  let mode: "body" | "header" = "body";
  let route: Route = "content";
  let header = "";
  let carry = "";
  const stats: HarmonySplitStats = {
    markers: 0,
    reasoning_chars: 0,
    recipient_bodies: 0,
    dangling_header_chars: 0,
  };

  const emit = (out: HarmonyEmit[], text: string) => {
    if (!text) return;
    if (mode === "header") {
      header += text;
      return;
    }
    if (route === "reasoning") stats.reasoning_chars += text.length;
    const last = out[out.length - 1];
    if (last && last[route] != null && Object.keys(last).length === 1) {
      last[route] += text;
      return;
    }
    out.push(route === "reasoning" ? { reasoning: text } : { content: text });
  };

  const onMarker = (marker: string) => {
    stats.markers += 1;
    switch (marker) {
      case "<|start|>":
        mode = "header";
        header = "";
        return;
      case "<|channel|>":
        // vLLM may already have consumed `<|start|>assistant`; a bare channel
        // marker in a body still opens a new header.
        if (mode === "body") header = "";
        mode = "header";
        header += marker;
        return;
      case "<|constrain|>":
        if (mode === "header") header += marker;
        return;
      case "<|message|>": {
        if (mode === "header") {
          const r = routeForHeader(header);
          route = r.route;
          if (r.recipient) stats.recipient_bodies += 1;
          header = "";
          mode = "body";
        }
        return;
      }
      default:
        // <|end|> / <|return|> / <|call|>: message closed. Anything after it
        // that is not a new header is ordinary answer text.
        if (mode === "header") stats.dangling_header_chars += header.length;
        header = "";
        mode = "body";
        route = "content";
    }
  };

  return {
    stats,
    push(raw: string): HarmonyEmit[] {
      if (!raw) return [];
      const out: HarmonyEmit[] = [];
      let s = carry + raw;
      carry = "";
      let pos = 0;
      while (pos < s.length) {
        const at = s.indexOf("<|", pos);
        if (at < 0) {
          const hold = heldMarkerPrefix(s.slice(pos));
          emit(out, s.slice(pos, s.length - hold));
          if (hold > 0) carry = s.slice(s.length - hold);
          return out;
        }
        const marker = HARMONY_CONTROL_MARKERS.find((m) => s.startsWith(m, at));
        if (marker) {
          emit(out, s.slice(pos, at));
          onMarker(marker);
          pos = at + marker.length;
          continue;
        }
        const rest = s.slice(at);
        if (HARMONY_CONTROL_MARKERS.some((m) => m.length > rest.length && m.startsWith(rest))) {
          emit(out, s.slice(pos, at));
          carry = rest;
          return out;
        }
        // `<|` that is not a Harmony marker: ordinary text.
        emit(out, s.slice(pos, at + 2));
        pos = at + 2;
      }
      return out;
    },
    flush(): HarmonyEmit[] {
      const out: HarmonyEmit[] = [];
      const rest = carry;
      carry = "";
      // A held partial marker that never completed is model text.
      if (rest) emit(out, rest);
      if (mode === "header") {
        stats.dangling_header_chars += header.length;
        header = "";
        mode = "body";
      }
      return out;
    },
  };
}

/** One-shot split of a whole Harmony text (non-stream bodies, tests). */
export function splitHarmonyText(text: string): {
  reasoning: string;
  content: string;
  stats: HarmonySplitStats;
} {
  const sp = createHarmonyContentSplitter();
  let reasoning = "";
  let content = "";
  for (const e of [...sp.push(text), ...sp.flush()]) {
    if (e.reasoning) reasoning += e.reasoning;
    if (e.content) content += e.content;
  }
  return { reasoning, content, stats: sp.stats };
}
