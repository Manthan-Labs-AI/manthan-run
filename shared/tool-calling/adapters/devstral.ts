import type {
  ModelToolAdapter,
  ParsedToolAttempt,
  ToolStreamEmit,
} from "../types";
import { extractAllForTools, parseDevstralFunctionInner } from "./common";
import { newToolCallId } from "../schema";
import { parseXmlChildTags } from "../utils";

/**
 * Devstral / Mistral family:
 * - Unsloth [TOOL_CALLS]name[ARGS]{json}
 * - <function_call> XML
 * - request-scoped XML + mangled plain-text fallback
 */
export const devstralAdapter: ModelToolAdapter = {
  id: "devstral",
  extractFromText(text, ctx) {
    return extractAllForTools(text, ctx.tools);
  },
  createStreamParser(ctx) {
    let hold = "";
    const completed: ParsedToolAttempt[] = [];
    type Live = {
      index: number;
      id: string;
      name: string;
      nameEmitted: boolean;
      emittedKeys: string[];
      argsOpened: boolean;
      argsClosed: boolean;
      inner: string;
    };
    let open: Live | null = null;
    const lives: Live[] = [];
    const openRe = /<function[_-]call\b[^>]*>/i;
    const closeRe = /<\/function[_-]call>/i;

    function pushDelta(out: ToolStreamEmit[], delta: NonNullable<ToolStreamEmit["tool_calls"]>[0]) {
      out.push({ tool_calls: [delta] });
    }

    function emitName(live: Live, out: ToolStreamEmit[]) {
      if (live.nameEmitted) return;
      const m =
        live.inner.match(/<tool\b[^>]*>\s*([^<]+?)\s*<\/tool>/i) ||
        live.inner.match(/<name\b[^>]*>\s*([^<]+?)\s*<\/name>/i) ||
        live.inner.match(/<function\b[^>]*>\s*([^<]+?)\s*<\/function>/i);
      if (!m) return;
      live.name = m[1]!.trim();
      if (!live.name) return;
      live.nameEmitted = true;
      pushDelta(out, {
        index: live.index,
        id: live.id,
        type: "function",
        function: { name: live.name, arguments: "" },
      });
    }

    function emitArgFragments(live: Live, out: ToolStreamEmit[]) {
      if (!live.nameEmitted) return;
      const argsMatch = live.inner.match(
        /<arguments\b[^>]*>([\s\S]*?)(?:<\/arguments>|$)/i,
      );
      if (!argsMatch) return;
      const parsed = parseXmlChildTags(argsMatch[1]!);
      for (const key of Object.keys(parsed)) {
        if (live.emittedKeys.includes(key)) continue;
        const valueJson = JSON.stringify(parsed[key]);
        let frag = "";
        if (!live.argsOpened) {
          frag += "{";
          live.argsOpened = true;
        } else frag += ",";
        frag += `${JSON.stringify(key)}:${valueJson}`;
        live.emittedKeys.push(key);
        pushDelta(out, { index: live.index, function: { arguments: frag } });
      }
      if (/<\/arguments>/i.test(live.inner) && live.argsOpened && !live.argsClosed) {
        live.argsClosed = true;
        pushDelta(out, { index: live.index, function: { arguments: "}" } });
      }
    }

    function closeLive(live: Live, out: ToolStreamEmit[]) {
      emitName(live, out);
      emitArgFragments(live, out);
      const final = parseDevstralFunctionInner(live.inner);
      const name = live.name || final?.name || "";
      let args: unknown = {};
      if (final) args = final.arguments;
      else if (live.argsOpened) {
        const argsMatch = live.inner.match(
          /<arguments\b[^>]*>([\s\S]*?)<\/arguments>/i,
        );
        if (argsMatch) args = parseXmlChildTags(argsMatch[1]!);
      }
      if (live.argsOpened && !live.argsClosed) {
        live.argsClosed = true;
        pushDelta(out, { index: live.index, function: { arguments: "}" } });
      }
      if (!live.nameEmitted && name) {
        live.nameEmitted = true;
        live.name = name;
        pushDelta(out, {
          index: live.index,
          id: live.id,
          type: "function",
          function: {
            name,
            arguments:
              typeof args === "string" ? args : JSON.stringify(args ?? {}),
          },
        });
      } else if (live.nameEmitted && !live.argsOpened) {
        const argsJson =
          typeof args === "string" ? args : JSON.stringify(args ?? {});
        pushDelta(out, {
          index: live.index,
          function: { arguments: argsJson || "{}" },
        });
      }
      if (name) {
        completed.push({
          name,
          arguments: args,
          id: live.id,
          source: "devstral_stream",
        });
      }
    }

    return {
      feed(chunk: string): ToolStreamEmit[] {
        if (!chunk) return [];
        hold += chunk;
        const out: ToolStreamEmit[] = [];
        while (hold.length > 0) {
          if (!open) {
            const start = hold.search(openRe);
            if (start < 0) {
              let cut = hold.length;
              const lt = hold.lastIndexOf("<");
              if (lt >= 0 && hold.length - lt < 24) cut = lt;
              if (cut > 0) {
                const prose = hold.slice(0, cut);
                hold = hold.slice(cut);
                if (prose) out.push({ content: prose });
              }
              break;
            }
            if (start > 0) out.push({ content: hold.slice(0, start) });
            const openMatch = hold.slice(start).match(openRe);
            if (!openMatch) break;
            hold = hold.slice(start + openMatch[0].length);
            open = {
              index: lives.length,
              id: newToolCallId(),
              name: "",
              nameEmitted: false,
              emittedKeys: [],
              argsOpened: false,
              argsClosed: false,
              inner: "",
            };
            lives.push(open);
            continue;
          }
          const closeIdx = hold.search(closeRe);
          if (closeIdx < 0) {
            open.inner += hold;
            hold = "";
            emitName(open, out);
            emitArgFragments(open, out);
            break;
          }
          open.inner += hold.slice(0, closeIdx);
          const closeMatch = hold.slice(closeIdx).match(closeRe);
          hold = hold.slice(closeIdx + (closeMatch?.[0].length || 0));
          closeLive(open, out);
          open = null;
        }
        return out;
      },
      finish() {
        const emits: ToolStreamEmit[] = [];
        if (open) {
          closeLive(open, emits);
          open = null;
        }
        const rest = hold;
        hold = "";
        const extracted = devstralAdapter.extractFromText(rest, ctx);
        if (extracted.content) emits.push({ content: extracted.content });
        for (const a of extracted.attempts) {
          const dup = completed.some(
            (c) =>
              c.name === a.name &&
              JSON.stringify(c.arguments) === JSON.stringify(a.arguments),
          );
          if (!dup) completed.push(a);
        }
        return {
          content: extracted.content,
          attempts: completed,
          emits,
        };
      },
    };
  },
};
