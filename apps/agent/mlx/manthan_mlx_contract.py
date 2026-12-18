"""Request contract for the MLX server.

The Claude adapter already normalized the body. This module only enforces
runtime behavior: tool_choice, severity grammar, cache hits, and the SSE
fields the agent already parses. It does not import mlx.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any


SEVERITY_RE = re.compile(r"^<severity>(100|[1-9][0-9]?|0)</severity>$")


def tool_delimiters(template: str) -> tuple[str, str]:
    text = template or ""
    if "<tool_call>" in text:
        return "<tool_call>", "</tool_call>"
    if "<|python_tag|>" in text:
        return "<|python_tag|>", "<|eom_id|>"
    return "<tool_call>", "</tool_call>"


def named_tool(body: dict[str, Any]) -> str | None:
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        fn = choice.get("function") or {}
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def choice_mode(body: dict[str, Any]) -> str:
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        return "required"
    if isinstance(choice, str) and choice.strip():
        return choice.strip().lower()
    return "auto"


def parallel_off(body: dict[str, Any]) -> bool:
    return body.get("parallel_tool_calls") is False


class Constraint:
    def __init__(
        self,
        kind: str,
        start: str = "",
        end: str = "",
        name: str | None = None,
        one_call: bool = False,
        required_keys: list[str] | None = None,
        tool_names: list[str] | None = None,
        force: bool = False,
        required_by_tool: dict[str, tuple[str, ...]] | None = None,
        string_keys_by_tool: dict[str, tuple[str, ...]] | None = None,
        keys_by_tool: dict[str, tuple[str, ...]] | None = None,
        props_by_tool: dict[str, dict[str, Any]] | None = None,
    ):
        self.kind = kind
        self.start = start
        self.end = end
        self.name = name
        self.one_call = one_call
        self.required_keys = required_keys or []
        self.tool_names = tool_names or []
        self.force = force
        self.required_by_tool = required_by_tool or {}
        self.string_keys_by_tool = string_keys_by_tool or {}
        self.keys_by_tool = keys_by_tool or {}
        self.props_by_tool = props_by_tool or {}


def _function_of(tool: dict[str, Any]) -> dict[str, Any] | None:
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    return fn if isinstance(fn, dict) else None


def _tool_names(body: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = _function_of(tool)
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def _required_by_tool(body: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Required argument names from each tool schema. Empty means `{}` is legal.

    The API already drops a call that supplies none of these. Sampling `}`
    first makes that the call, so the required names have to be in the grammar.
    """
    out: dict[str, tuple[str, ...]] = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = _function_of(tool)
        if fn is None:
            continue
        name = fn.get("name")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None
        required = params.get("required") if isinstance(params, dict) else None
        if not isinstance(name, str) or not name.strip() or not isinstance(required, list):
            continue
        keys = tuple(key for key in required if isinstance(key, str) and key)
        if keys:
            out[name.strip()] = keys
    return out


def _string_keys_by_tool(body: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Argument names the schema types as string.

    A bare `true` is a boolean in this grammar. Bash `command` is a string, and
    sampling the boolean makes the client reject the call and send the same
    prompt again.
    """
    out: dict[str, tuple[str, ...]] = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = _function_of(tool)
        if fn is None:
            continue
        name = fn.get("name")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None
        props = params.get("properties") if isinstance(params, dict) else None
        if not isinstance(name, str) or not name.strip() or not isinstance(props, dict):
            continue
        keys = tuple(
            key
            for key, spec in props.items()
            if isinstance(key, str) and isinstance(spec, dict) and spec.get("type") == "string"
        )
        if keys:
            out[name.strip()] = keys
    return out


def _keys_by_tool(body: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """Every argument name each tool schema declares.

    Archive 66: with any identifier legal at a key, a blocked `"` left the
    sampler choosing among near-uniform leftovers, and Bash calls came out
    with `aescription`, `bash_command`, `indexes`, `instruction` and `index`
    where `command` or `description` belonged. The schema says which names
    exist, so the key frontier is those names. A tool without `properties`
    keeps the free identifier grammar.
    """
    out: dict[str, tuple[str, ...]] = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = _function_of(tool)
        if fn is None:
            continue
        name = fn.get("name")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None
        props = params.get("properties") if isinstance(params, dict) else None
        if not isinstance(name, str) or not name.strip() or not isinstance(props, dict):
            continue
        keys = tuple(key for key in props if isinstance(key, str) and key)
        if keys:
            out[name.strip()] = keys
    return out


def _props_by_tool(body: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each tool's `parameters.properties`, to type XML argument values."""
    out: dict[str, dict[str, Any]] = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = _function_of(tool)
        if fn is None:
            continue
        name = fn.get("name")
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(name, str) and name.strip() and isinstance(props, dict):
            out[name.strip()] = props
    return out


def is_qwen3_coder_xml_template(template: str) -> bool:
    """Qwen3-Coder XML tool calls (Qwen3.5, Qwen3.6, Qwen3-Coder, Nemotron Nano 3).

    Same test as llama.cpp's template dispatch (common/chat.cpp at 218c576c):
    `<tool_call>`, `<function=` and `<parameter=` in the template, and not
    the variant that writes `<tool_call><function=` with no newline.
    """
    text = template or ""
    return (
        "<tool_call>" in text
        and "<function=" in text
        and "<parameter=" in text
        and "'<tool_call><function=' ~ tool_call.name ~ '>'" not in text
    )


def is_harmony_template(template: str) -> bool:
    """gpt-oss Harmony channels. llama.cpp keys GPT-OSS on `<|channel|>`.

    The Harmony XML dialect (`<|constrain|>xml`) is a different call format
    and is not handled here.
    """
    text = template or ""
    return "<|channel|>" in text and "<|constrain|>xml" not in text


def constraint_from_body(body: dict[str, Any], template: str) -> Constraint:
    grammar = body.get("grammar")
    tools = body.get("tools")
    has_tools = isinstance(tools, list) and len(tools) > 0
    if isinstance(grammar, str) and grammar.strip() and not has_tools:
        if "<severity>" in grammar:
            return Constraint("severity")
    if has_tools and "<|tool_call>" in (template or ""):
        mode = choice_mode(body)
        return Constraint(
            "gemma_tool",
            start="<|tool_call>",
            end="<tool_call|>",
            one_call=parallel_off(body),
            force=mode in ("required", "any"),
            tool_names=_tool_names(body),
            required_by_tool=_required_by_tool(body),
            string_keys_by_tool=_string_keys_by_tool(body),
            keys_by_tool=_keys_by_tool(body),
        )
    # No grammar for these two yet: output is parsed after the fact, and a
    # call that does not parse is never announced.
    if has_tools and choice_mode(body) != "none" and is_qwen3_coder_xml_template(template):
        mode = choice_mode(body)
        return Constraint(
            "qwen_xml_tool",
            start="<tool_call>",
            end="</tool_call>",
            one_call=parallel_off(body),
            force=mode in ("required", "any"),
            tool_names=_tool_names(body),
            required_by_tool=_required_by_tool(body),
            props_by_tool=_props_by_tool(body),
        )
    if is_harmony_template(template) and not (
        not has_tools and isinstance(body.get("response_format"), dict)
    ):
        mode = choice_mode(body)
        use_tools = has_tools and mode != "none"
        return Constraint(
            "harmony",
            one_call=parallel_off(body),
            force=use_tools and mode in ("required", "any"),
            tool_names=_tool_names(body) if use_tools else [],
        )
    if has_tools:
        mode = choice_mode(body)
        if mode in ("required", "any"):
            start, end = tool_delimiters(template)
            return Constraint("tool", start, end, named_tool(body), parallel_off(body))
        return Constraint("auto", *tool_delimiters(template))
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and not has_tools:
        return Constraint("json", required_keys=schema_required_keys(fmt))
    return Constraint("none")


def schema_required_keys(fmt: dict[str, Any]) -> list[str]:
    schema = fmt.get("json_schema")
    inner = schema.get("schema") if isinstance(schema, dict) else None
    if not isinstance(inner, dict):
        inner = schema if isinstance(schema, dict) else None
    if not isinstance(inner, dict):
        return []
    required = inner.get("required")
    if not isinstance(required, list):
        return []
    return [key for key in required if isinstance(key, str) and key]


def _tool_prefix(c: Constraint) -> str:
    if c.name:
        return f'{c.start}\n{{"name": "{c.name}", "arguments": '
    return c.start + "\n"


_GEMMA_OPEN = "<|tool_call>"
_GEMMA_CLOSE = "<tool_call|>"
_GEMMA_QUOTE = '<|"|>'
_GEMMA_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_GEMMA_KEY_START = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_GEMMA_KEY_CONT = _GEMMA_KEY_START | frozenset("0123456789")
_GEMMA_VALUES = (
    _GEMMA_QUOTE,
    "{",
    "[",
    "true",
    "false",
    "null",
    "-",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
)


def unclosed_gemma_call(
    text: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
) -> str | None:
    """Text after the last `<|tool_call>` that is not yet a finished call.

    `<tool_call|>` inside a `<|"|>` string is part of that string. It does not
    close the call.
    """
    start = text.rfind(_GEMMA_OPEN)
    if start < 0:
        return None
    body = text[start + len(_GEMMA_OPEN) :]
    if _finished_call_end(body, names, required) is not None:
        return None
    return body


def _ascii_digit(ch: str) -> bool:
    """JSON digits only. str.isdigit() also accepts Bengali and Devanagari digits."""
    return "0" <= ch <= "9"


_NUMBER_RE = re.compile(r"-?[0-9]*(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?")
_FULL_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def _scan_number(text: str, i: int) -> int:
    """End of the JSON number, or number prefix, that starts at `i`.

    A sign is legal only after the exponent marker, as in llama's grammar.
    `12-` is not a number prefix.
    """
    match = _NUMBER_RE.match(text, i)
    return match.end() if match else i


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\n":
        i += 1
    return i


def _parse_value(
    text: str,
    i: int,
    follow: list[str],
    quote_only: bool = False,
) -> tuple[int | None, list[str] | None]:
    """A finished value returns its end index. A frontier returns the next literals.

    None literals means an open string. An empty literal list is already
    illegal. `follow` is what may come after a number that could still grow
    (`10` is a prefix of both `10` and `1`).
    """
    i = _skip_ws(text, i)
    if quote_only:
        if i >= len(text):
            return None, [_GEMMA_QUOTE]
        frag = text[i:]
        if not text.startswith(_GEMMA_QUOTE, i):
            if _GEMMA_QUOTE.startswith(frag):
                return None, [_GEMMA_QUOTE[len(frag) :]]
            return None, []
    if i >= len(text):
        return None, list(_GEMMA_VALUES)
    if text.startswith(_GEMMA_QUOTE, i):
        end = text.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
        if end < 0:
            return None, None
        return end + len(_GEMMA_QUOTE), None
    frag = text[i:]
    if frag.startswith("<") and _GEMMA_QUOTE.startswith(frag):
        return None, [_GEMMA_QUOTE[len(frag) :]]
    if text[i] == '"':
        return None, []
    if text[i] == "{":
        return _parse_gemma_dict(text, i)
    if text[i] == "[":
        return _parse_gemma_array(text, i)
    for word in ("true", "false", "null"):
        if text.startswith(word, i):
            return i + len(word), None
        if word.startswith(frag):
            return None, [word[len(frag) :]]
    if text[i] == "-" or _ascii_digit(text[i]):
        j = _scan_number(text, i)
        num = text[i:j]
        complete = _FULL_NUMBER.fullmatch(num) is not None
        if j >= len(text):
            opts = list("0123456789")
            if num[-1] in "eE":
                opts += ["+", "-"]
            elif num[-1] not in "+-.":
                has_exp = "e" in num or "E" in num
                if "." not in num and not has_exp:
                    opts.append(".")
                if not has_exp:
                    opts += ["e", "E"]
                if complete:
                    opts += follow
            return None, opts
        if not complete:
            # `1e` or `12.` before a delimiter is not a number.
            return None, []
        return j, None
    if frag.startswith("<"):
        return None, []
    return None, []


def _key_frontier(started: bool, need_member: bool, allow_close: bool = True) -> list[str]:
    """Next characters of a Gemma key. A key is a name, then a colon.

    `{` and `"` are not names. Leaving the key unconstrained is what let the
    sampler write `{"command"` and keep going for hundreds of tokens.
    `}` closes the dict only after every required key is present.
    """
    chars = _GEMMA_KEY_CONT if started else _GEMMA_KEY_START
    opts = sorted(chars)
    if started:
        opts.append(":")
    elif allow_close and not need_member:
        opts.append("}")
    return opts


def _pending_for(name: str, required: dict[str, tuple[str, ...]] | None) -> frozenset[str]:
    if not required or not name:
        return frozenset()
    return frozenset(required.get(name) or ())


def _schema_key_frontier(key: str, keys: frozenset[str], closers: list[str]) -> list[str]:
    """Next characters of a key that must be one of the schema's names."""
    nexts = {name[len(key)] for name in keys if name.startswith(key) and len(name) > len(key)}
    opts = sorted(nexts)
    if key:
        if key in keys:
            opts.append(":")
    else:
        opts.extend(closers)
    return opts


def _parse_gemma_dict(
    text: str,
    i: int,
    pending: frozenset[str] = frozenset(),
    strings: frozenset[str] = frozenset(),
    keys: frozenset[str] = frozenset(),
) -> tuple[int | None, list[str] | None]:
    if i >= len(text) or text[i] != "{":
        return None, []
    i += 1
    need_member = False
    seen: set[str] = set()
    while True:
        i = _skip_ws(text, i)
        allow_close = pending <= seen
        if i >= len(text):
            if keys:
                return None, _schema_key_frontier(
                    "", keys, ["}"] if allow_close and not need_member else []
                )
            return None, _key_frontier(False, need_member, allow_close)
        if text[i] == "}":
            if need_member or not allow_close:
                return None, []
            return i + 1, None
        if text[i] not in _GEMMA_KEY_START:
            return None, []
        j = i + 1
        while j < len(text) and text[j] in _GEMMA_KEY_CONT:
            j += 1
        key = text[i:j]
        if j >= len(text):
            if keys:
                return None, _schema_key_frontier(key, keys, [])
            return None, _key_frontier(True, need_member, allow_close)
        if keys and key not in keys:
            return None, []
        k = _skip_ws(text, j)
        if k >= len(text):
            return None, [":"]
        if text[k] != ":":
            return None, []
        i = k + 1
        follow = [",", "}"] if pending <= (seen | {key}) else [","]
        end, lits = _parse_value(text, i, follow, quote_only=key in strings)
        if end is None:
            return None, lits
        seen.add(key)
        i = _skip_ws(text, end)
        allow_close = pending <= seen
        if i >= len(text):
            return None, [",", "}"] if allow_close else [","]
        if text[i] == "}":
            if not allow_close:
                return None, []
            return i + 1, None
        if text[i] == ",":
            i += 1
            need_member = True
            continue
        return None, []


def _parse_gemma_array(text: str, i: int) -> tuple[int | None, list[str] | None]:
    if i >= len(text) or text[i] != "[":
        return None, []
    i += 1
    need_value = False
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            if need_value:
                return None, list(_GEMMA_VALUES)
            return None, [*_GEMMA_VALUES, "]"]
        if text[i] == "]":
            if need_value:
                return None, []
            return i + 1, None
        end, lits = _parse_value(text, i, [",", "]"])
        if end is None:
            return None, lits
        i = _skip_ws(text, end)
        if i >= len(text):
            return None, [",", "]"]
        if text[i] == "]":
            return i + 1, None
        if text[i] == ",":
            i += 1
            need_value = True
            continue
        return None, []


def _finished_call_end(
    body: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
) -> int | None:
    """Bytes consumed by `call:NAME{dict}<tool_call|>`, if that is a prefix of body."""
    if not body.startswith("call:") or not names:
        return None
    rest = body[len("call:") :]
    name = next((item for item in sorted(names, key=len, reverse=True) if rest.startswith(item)), "")
    if not name:
        return None
    after = rest[len(name) :]
    if not after.startswith("{"):
        return None
    end, _lits = _parse_gemma_dict(after, 0, _pending_for(name, required))
    if end is None or not after.startswith(_GEMMA_CLOSE, end):
        return None
    return len("call:") + len(name) + end + len(_GEMMA_CLOSE)


def _strings_for(name: str, strings: dict[str, tuple[str, ...]] | None) -> frozenset[str]:
    if not strings or not name:
        return frozenset()
    return frozenset(strings.get(name) or ())


def gemma_call_literals(
    rest: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
    strings: dict[str, tuple[str, ...]] | None = None,
    keys: dict[str, tuple[str, ...]] | None = None,
) -> list[str] | None:
    """Next literals inside an open Gemma call. None is an open string."""
    if rest != "call:" and "call:".startswith(rest):
        return ["call:"[len(rest) :]]
    if not rest.startswith("call:"):
        return []
    body = rest[len("call:") :]
    if not names:
        return []
    completed = [name for name in names if body.startswith(name)]
    continuing = [name for name in names if name.startswith(body) and name != body]
    if not completed:
        if continuing and (not body or any(name.startswith(body) for name in names)):
            return [name[len(body) :] + "{" for name in continuing]
        return []
    name = max(completed, key=len)
    after = body[len(name) :]
    longer = [other for other in names if other.startswith(name) and len(other) > len(name)]
    if not after:
        return ["{"] + [other[len(name) :] + "{" for other in longer]
    if not after.startswith("{"):
        still = [other for other in longer if other.startswith(name + after)]
        if still:
            return [other[len(name + after) :] + "{" for other in still]
        return []
    end, lits = _parse_gemma_dict(
        after, 0, _pending_for(name, required), _strings_for(name, strings), _strings_for(name, keys)
    )
    if end is None:
        return lits
    tail = after[end:]
    if not tail:
        return [_GEMMA_CLOSE]
    if _GEMMA_CLOSE.startswith(tail):
        return [_GEMMA_CLOSE[len(tail) :]]
    return []


_EMPTY_STRING = _GEMMA_QUOTE + _GEMMA_QUOTE


def _compact_value(text: str, i: int, quote_only: bool) -> tuple[str, int | None]:
    """Shortest text with the same parse state as the value at `i`."""
    i = _skip_ws(text, i)
    if i >= len(text):
        return "", None
    if text.startswith(_GEMMA_QUOTE, i):
        end = text.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
        if end < 0:
            # Open string: only a partial closer at the tail matters.
            return _GEMMA_QUOTE + text[max(i + len(_GEMMA_QUOTE), len(text) - 4) :], None
        return _EMPTY_STRING, end + len(_GEMMA_QUOTE)
    if quote_only:
        return text[i:], None
    if text[i] == "{":
        return _compact_dict(text, i, frozenset())
    if text[i] == "[":
        return _compact_array(text, i)
    for word in ("true", "false", "null"):
        if text.startswith(word, i):
            return "null", i + len(word)
    if text[i] == "-" or _ascii_digit(text[i]):
        j = _scan_number(text, i)
        if j >= len(text) or _FULL_NUMBER.fullmatch(text[i:j]) is None:
            return text[i:], None
        return "0", j
    return text[i:], None


def _compact_dict(text: str, i: int, strings: frozenset[str]) -> tuple[str, int | None]:
    if i >= len(text) or text[i] != "{":
        return text[i:], None
    out = ["{"]
    i += 1
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            return "".join(out), None
        if text[i] == "}":
            out.append("}")
            return "".join(out), i + 1
        if text[i] not in _GEMMA_KEY_START:
            out.append(text[i:])
            return "".join(out), None
        j = i + 1
        while j < len(text) and text[j] in _GEMMA_KEY_CONT:
            j += 1
        key = text[i:j]
        out.append(key)
        if j >= len(text):
            return "".join(out), None
        k = _skip_ws(text, j)
        if k >= len(text):
            out.append(" ")
            return "".join(out), None
        if text[k] != ":":
            out.append(text[j:])
            return "".join(out), None
        out.append(":")
        value, end = _compact_value(text, k + 1, key in strings)
        out.append(value)
        if end is None:
            return "".join(out), None
        i = _skip_ws(text, end)
        if i >= len(text):
            return "".join(out), None
        if text[i] == "}":
            out.append("}")
            return "".join(out), i + 1
        if text[i] == ",":
            out.append(",")
            i += 1
            continue
        out.append(text[i:])
        return "".join(out), None


def _compact_array(text: str, i: int) -> tuple[str, int | None]:
    if i >= len(text) or text[i] != "[":
        return text[i:], None
    out = ["["]
    i += 1
    while True:
        i = _skip_ws(text, i)
        if i >= len(text):
            return "".join(out), None
        if text[i] == "]":
            out.append("]")
            return "".join(out), i + 1
        value, end = _compact_value(text, i, False)
        out.append(value)
        if end is None:
            return "".join(out), None
        i = _skip_ws(text, end)
        if i >= len(text):
            return "".join(out), None
        if text[i] == "]":
            out.append("]")
            return "".join(out), i + 1
        if text[i] == ",":
            out.append(",")
            i += 1
            continue
        out.append(text[i:])
        return "".join(out), None


def compact_gemma_rest(
    rest: str,
    names: list[str],
    strings: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """A short call text with the same next-piece legality as `rest`.

    Finished values become `null` or an empty string, so a check of
    `rest + piece` no longer rereads a long command or file body for each of
    the vocabulary pieces. Partial tokens and the tail of an open string stay.
    """
    if not rest.startswith("call:"):
        return rest
    body = rest[len("call:") :]
    completed = [name for name in names if body.startswith(name)]
    if not completed:
        return rest
    name = max(completed, key=len)
    after = body[len(name) :]
    if not after.startswith("{"):
        return rest
    compact, end = _compact_dict(after, 0, _strings_for(name, strings))
    if end is None:
        if after and after[-1] in " \t\n" and not compact.endswith(" "):
            # The grammar skips blanks, but a blank ends a key or number.
            compact += " "
        return "call:" + name + compact
    return "call:" + name + compact + after[end:]


def gemma_call_is_prefix(
    rest: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
    strings: dict[str, tuple[str, ...]] | None = None,
    keys: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    lits = gemma_call_literals(rest, names, required, strings, keys)
    if lits is None:
        return True
    return len(lits) > 0


def gemma_open_class(
    rest: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
    strings: dict[str, tuple[str, ...]] | None = None,
) -> str | None:
    """`string` while a quoted value is open. A key is a finite literal list."""
    if gemma_call_literals(rest, names, required, strings) is not None:
        return None
    if rest.count(_GEMMA_QUOTE) % 2 == 1:
        return "string"
    return None


def visible_without_gemma_calls(
    text: str,
    names: list[str],
    final: bool = False,
    required: dict[str, tuple[str, ...]] | None = None,
) -> str:
    """Drop a parsed Gemma call, and hold an opener that has not finished.

    A closed span that did not parse stays in the text. A trailing `<` is text,
    not an opener. `final` means the stream is over, so an unfinished opener
    is text too.
    """
    out: list[str] = []
    i = 0
    while i < len(text):
        j = text.find(_GEMMA_OPEN, i)
        if j < 0:
            out.append(text[i:])
            break
        out.append(text[i:j])
        body = text[j + len(_GEMMA_OPEN) :]
        end = _finished_call_end(body, names, required)
        if end is None:
            if final:
                out.append(text[j:])
            break
        span = text[j : j + len(_GEMMA_OPEN) + end]
        if gemma_tool_calls(span, names, required):
            i = j + len(_GEMMA_OPEN) + end
            continue
        out.append(_GEMMA_OPEN)
        i = j + len(_GEMMA_OPEN)
    return "".join(out)


def _gemma_number(raw: str) -> int | float | None:
    try:
        return float(raw) if any(ch in raw for ch in ".eE") else int(raw)
    except ValueError:
        return None


def _gemma_value_to_json(body: str, i: int) -> tuple[Any, int] | None:
    i = _skip_ws(body, i)
    if i >= len(body):
        return None
    if body.startswith(_GEMMA_QUOTE, i):
        end = body.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
        if end < 0:
            return None
        return body[i + len(_GEMMA_QUOTE) : end], end + len(_GEMMA_QUOTE)
    if body[i] == "{":
        end, _lits = _parse_gemma_dict(body, i)
        if end is None:
            return None
        nested = _gemma_dict_to_json(body[i:end])
        if nested is None:
            return None
        return nested, end
    if body[i] == "[":
        end, _lits = _parse_gemma_array(body, i)
        if end is None:
            return None
        nested = _gemma_array_to_json(body[i:end])
        if nested is None:
            return None
        return nested, end
    if _ascii_digit(body[i]) or body[i] == "-":
        j = _scan_number(body, i)
        number = _gemma_number(body[i:j])
        if number is None:
            return None
        return number, j
    if body.startswith("true", i):
        return True, i + 4
    if body.startswith("false", i):
        return False, i + 5
    if body.startswith("null", i):
        return None, i + 4
    return None


def _gemma_dict_to_json(body: str) -> dict[str, Any] | None:
    if not body.startswith("{"):
        return None
    i = 1
    out: dict[str, Any] = {}
    n = len(body)
    need_member = False
    while i < n:
        i = _skip_ws(body, i)
        if i < n and body[i] == "}":
            if need_member:
                return None
            return out
        colon = body.find(":", i)
        if colon <= i or "}" in body[i:colon]:
            return None
        key = body[i:colon].strip()
        if not _GEMMA_KEY.fullmatch(key):
            return None
        parsed = _gemma_value_to_json(body, colon + 1)
        if parsed is None:
            return None
        value, i = parsed
        out[key] = value
        i = _skip_ws(body, i)
        if i < n and body[i] == ",":
            i += 1
            need_member = True
            continue
        need_member = False
    return None


def _gemma_array_to_json(body: str) -> list[Any] | None:
    if not body.startswith("["):
        return None
    i = 1
    out: list[Any] = []
    n = len(body)
    need_value = False
    while i < n:
        i = _skip_ws(body, i)
        if i < n and body[i] == "]":
            if need_value:
                return None
            return out
        parsed = _gemma_value_to_json(body, i)
        if parsed is None:
            return None
        value, i = parsed
        out.append(value)
        i = _skip_ws(body, i)
        if i < n and body[i] == ",":
            i += 1
            need_value = True
            continue
        need_value = False
    return None


def gemma_tool_calls(
    text: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []
    i = 0
    while True:
        j = text.find(_GEMMA_OPEN, i)
        if j < 0:
            break
        body = text[j + len(_GEMMA_OPEN) :]
        end = _finished_call_end(body, names, required)
        if end is None:
            break
        chunk = body[: end - len(_GEMMA_CLOSE)]
        i = j + len(_GEMMA_OPEN) + end
        if not chunk.startswith("call:"):
            continue
        rest = chunk[len("call:") :]
        name = next((item for item in sorted(names, key=len, reverse=True) if rest.startswith(item)), "")
        if not name or not rest[len(name) :].startswith("{"):
            continue
        args = _gemma_dict_to_json(rest[len(name) :])
        if not isinstance(args, dict):
            continue
        needed = (required or {}).get(name) or ()
        if any(key not in args or args[key] in ("", None) for key in needed):
            continue
        # Same separators as gemma_argument_prefix, so the streamed bytes are
        # a prefix of the finished call (Archive 62: 19 streamed, 20 parsed).
        calls.append({"name": name, "arguments": json.dumps(args, separators=(",", ":"))})
    return calls


def _json_prefix_string(raw: str, closed: bool) -> str:
    body = json.dumps(raw, separators=(",", ":"))[1:-1]
    return f'"{body}"' if closed else f'"{body}'


def _gemma_value_prefix(src: str, i: int) -> tuple[str, int, bool]:
    """JSON for one Gemma value. `closed` is false while it can still grow."""
    i = _skip_ws(src, i)
    if i >= len(src):
        return "", i, False
    if src.startswith(_GEMMA_QUOTE, i):
        end = src.find(_GEMMA_QUOTE, i + len(_GEMMA_QUOTE))
        if end < 0:
            raw = src[i + len(_GEMMA_QUOTE) :]
            # A `<` starts a tag, not more of the string. Hold there until the
            # closing quote arrives.
            cut = raw.find("<")
            if cut >= 0:
                raw = raw[:cut]
            return _json_prefix_string(raw, False), i + len(_GEMMA_QUOTE) + len(raw), False
        raw = src[i + len(_GEMMA_QUOTE) : end]
        return json.dumps(raw, separators=(",", ":")), end + len(_GEMMA_QUOTE), True
    if src[i] == "{":
        return _gemma_container_prefix(src, i, "{", "}")
    if src[i] == "[":
        return _gemma_container_prefix(src, i, "[", "]")
    for word in ("true", "false", "null"):
        if src.startswith(word, i):
            return word, i + len(word), True
        if word.startswith(src[i:]):
            return "", i, False
    if src[i] == "-" or _ascii_digit(src[i]):
        j = _scan_number(src, i)
        # More digits can still arrive. A following delimiter means the number
        # is finished, and the index stays on that delimiter.
        if j >= len(src):
            return src[i:j], j, False
        k = _skip_ws(src, j)
        return src[i:j], j, k < len(src) and src[k] in ",}]"
    return "", i, False


def _gemma_container_prefix(src: str, i: int, open_ch: str, close_ch: str) -> tuple[str, int, bool]:
    parts = [open_ch]
    j = i + 1
    first = True
    n = len(src)
    while j < n:
        j = _skip_ws(src, j)
        if j >= n:
            break
        if src[j] == close_ch:
            parts.append(close_ch)
            return "".join(parts), j + 1, True
        if src[j] == ",":
            j += 1
            continue
        if open_ch == "{":
            colon = src.find(":", j)
            if colon < 0 or close_ch in src[j:colon]:
                break
            key = src[j:colon].strip()
            # Gemma keys are names (`command:`). `{{"command":` is JSON, and the
            # finished parser does not return a call for it.
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                break
            if not first:
                parts.append(",")
            first = False
            parts.append(json.dumps(key, separators=(",", ":")))
            parts.append(":")
            piece, j, done = _gemma_value_prefix(src, colon + 1)
            parts.append(piece)
            if not done:
                return "".join(parts), j, False
            continue
        if not first:
            parts.append(",")
        first = False
        piece, j, done = _gemma_value_prefix(src, j)
        parts.append(piece)
        if not done:
            return "".join(parts), j, False
    return "".join(parts), j, False


def gemma_argument_prefix(src: str) -> str:
    """JSON for a Gemma dict. The brace closes only when the dict does.

    Each longer source extends this string. A finished dict matches the
    arguments of a parsed call.
    """
    if not src.startswith("{"):
        return ""
    text, _end, _closed = _gemma_container_prefix(src, 0, "{", "}")
    return text


def gemma_partial_fields(
    text: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
) -> tuple[str, str] | None:
    """Tool name and JSON arguments seen so far, including an unfinished call."""
    start = text.rfind(_GEMMA_OPEN)
    if start < 0 or not names:
        return None
    body = text[start + len(_GEMMA_OPEN) :]
    finished = _finished_call_end(body, names, required)
    rest = body[: finished - len(_GEMMA_CLOSE)] if finished is not None else body
    if not rest.startswith("call:"):
        return None
    after = rest[len("call:") :]
    completed = [name for name in names if after.startswith(name)]
    if not completed:
        return None
    name = max(completed, key=len)
    tail = after[len(name) :]
    longer = [other for other in names if other.startswith(name) and len(other) > len(name)]
    if longer and (not tail or any(other.startswith(name + tail) for other in longer)):
        if not tail.startswith("{"):
            return None
    if not tail.startswith("{"):
        return name, ""
    arguments = gemma_argument_prefix(tail)
    # `{` with no legal key yet is not a call. `{{"command"` stays withheld.
    # A closed dict that skipped a required key is not a call either.
    if arguments == "{":
        return None
    if arguments.endswith("}") and required:
        try:
            obj = json.loads(arguments)
        except json.JSONDecodeError:
            obj = None
        needed = required.get(name) or ()
        if isinstance(obj, dict) and any(key not in obj or obj[key] in ("", None) for key in needed):
            return None
    return name, arguments


def grown_delta(
    prev_name: str,
    prev_args: str,
    name: str,
    arguments: str,
) -> dict[str, str] | None:
    """Bytes to append to what the client already holds.

    Stream deltas are append-only on the wire. A rendering that is not an
    extension of the sent bytes is withheld, never sent as a replacement:
    the client would concatenate it onto the old bytes and get garbage
    (llama.cpp's string_diff refuses the same case). The final frame
    reconciles with the parsed call.
    """
    delta: dict[str, str] = {}
    if name and name.startswith(prev_name) and len(name) > len(prev_name):
        delta["name"] = name[len(prev_name) :]
    if arguments.startswith(prev_args) and len(arguments) > len(prev_args):
        delta["arguments"] = arguments[len(prev_args) :]
    return delta or None


def gemma_stream_delta(
    prev_name: str,
    prev_args: str,
    text: str,
    names: list[str],
    required: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, str] | None:
    """New name or argument bytes. The arguments string only grows."""
    fields = gemma_partial_fields(text, names, required)
    if fields is None:
        return None
    name, arguments = fields
    return grown_delta(prev_name, prev_args, name, arguments)


def required_continuation(text: str, c: Constraint) -> str | None:
    """String the next tokens must spell. None means free decode under eos rules."""
    if c.kind == "severity":
        target = "<severity>"
        if not text.startswith("<severity>"):
            return target[len(os.path.commonprefix([text, target])) :] or None
        if SEVERITY_RE.match(text):
            return None
        if "</severity>" in text:
            return None
        return None
    if c.kind == "tool":
        prefix = _tool_prefix(c)
        if text.startswith(prefix) or (c.end and c.end in text):
            return None
        if prefix.startswith(text):
            return prefix[len(text) :]
        return prefix
    return None


_GEMMA_THOUGHT_OPEN = "<|channel>thought"
_GEMMA_CHANNEL_CLOSE = "<channel|>"


def gemma_required_opening(text: str, c: Constraint, prompt_opened: bool) -> list[str] | None:
    """Literals that must come next under tool_choice required, before any call.

    llama's Gemma 4 grammar for required is `thought? <|tool_call>call:...`:
    no prose. Inside a thought the sampler is free. `prompt_opened` says the
    prompt itself opened the thought, so its closer is the first thing in
    `text` that ends it. None: this rule does not apply at this point.
    """
    if c.kind != "gemma_tool" or not c.force:
        return None
    if c.end in text or unclosed_gemma_call(text, c.tool_names, c.required_by_tool) is not None:
        return None
    last_close = text.rfind(_GEMMA_CHANNEL_CLOSE)
    if prompt_opened and last_close < 0:
        return None
    tail = text if last_close < 0 else text[last_close + len(_GEMMA_CHANNEL_CLOSE) :]
    if _GEMMA_THOUGHT_OPEN in tail:
        return None
    options: list[str] = []
    if c.start.startswith(tail):
        options.append(c.start[len(tail) :])
    # One thought may come first. llama does not accept a second one.
    if last_close < 0 and _GEMMA_THOUGHT_OPEN.startswith(tail):
        options.append(_GEMMA_THOUGHT_OPEN[len(tail) :])
    return options or None


def allowed_continuations(text: str, c: Constraint) -> list[str] | None:
    """None: sampler is free aside from EOS. Empty: only EOS. Else legal next pieces."""
    if c.kind == "gemma_tool":
        if c.one_call and c.end and c.end in text and unclosed_gemma_call(text, c.tool_names, c.required_by_tool) is None:
            return []
        rest = unclosed_gemma_call(text, c.tool_names, c.required_by_tool)
        if rest is None:
            return None
        return gemma_call_literals(
            rest, c.tool_names, c.required_by_tool, c.string_keys_by_tool, c.keys_by_tool
        )
    if c.kind == "tool" and c.one_call and c.end and c.end in text:
        return []
    forced = required_continuation(text, c)
    if forced:
        return [forced]
    if c.kind != "severity":
        return None
    if SEVERITY_RE.match(text):
        return []
    if not text.startswith("<severity>"):
        return ["<severity>"]
    rest = text[len("<severity>") :]
    digits = re.match(r"[0-9]*", rest).group(0)
    tail = rest[len(digits):]
    close = "</severity>"
    if tail:
        # Partway into the closer the only legal text is the rest of it.
        # Offering the whole closer again let `</` repeat until max_tokens.
        if close.startswith(tail) and re.fullmatch(r"100|[1-9][0-9]?|0", digits):
            return [close[len(tail) :]]
        return []
    if digits == "":
        return list("0123456789")
    if digits == "100":
        return [close]
    if re.fullmatch(r"[1-9]", digits):
        return [*list("0123456789"), close]
    if digits == "10":
        return ["0", close]
    if digits == "0" or re.fullmatch(r"[1-9][0-9]", digits):
        return [close]
    return []


def eos_allowed(text: str, c: Constraint) -> bool:
    if c.kind == "gemma_tool":
        if unclosed_gemma_call(text, c.tool_names, c.required_by_tool) is not None:
            return False
        if c.force and (not c.end or c.end not in text):
            return False
        return True
    if c.kind == "severity":
        return SEVERITY_RE.match(text.strip()) is not None
    if c.kind == "tool":
        if c.end and c.end not in text:
            return False
        if parallel_tool_calls_closed(text, c):
            return True
        return c.end in text
    if c.kind == "json":
        raw = text.strip()
        if not raw:
            return False
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return False
        if c.required_keys:
            if not isinstance(parsed, dict):
                return False
            return all(key in parsed for key in c.required_keys)
        return True
    return True


def parallel_tool_calls_closed(text: str, c: Constraint) -> bool:
    return bool(c.end) and text.count(c.end) >= 1


def reported_finish(
    reason: str,
    *,
    kind: str,
    eos_ok: bool,
    parsed_call: bool,
    generated: int,
    max_tokens: int,
) -> str:
    """`length` means the token budget ran out, as llama reports a limit stop.

    A model that stops inside an unfinished call did not hit that budget.
    Calling it `length` makes the client retry a turn that already ended.
    A parsed call stays `tool_calls` even on the last token.
    """
    if parsed_call or max_tokens <= 0 or generated < max_tokens:
        return reason
    return "length"


def text_before_open_prefix(text: str, open_tag: str) -> tuple[str, str]:
    """Hold a suffix that is still a strict prefix of the think open tag.

    `<|channel>` is the start of `<|channel>thought`. Emitting it as the reply
    and then discovering the rest of the tag leaves the client with a fragment.
    """
    if not text or not open_tag:
        return text, ""
    if text.endswith(open_tag):
        return text, ""
    limit = min(len(text), len(open_tag) - 1)
    for size in range(limit, 0, -1):
        if text.endswith(open_tag[:size]):
            return text[: len(text) - size], text[len(text) - size :]
    return text, ""


def foreign_channel_closer(text: str) -> str | None:
    """The `<channel|>` a non-thought channel still has to emit.

    llama consumes `<|channel>` plus anything other than `thought` and moves
    on. Leaving that span open hides every later token, so the closer is the
    only legal continuation once the name has diverged from `thought`.
    """
    marker = "<|channel>"
    name = "thought"
    close = "<channel|>"
    j = text.rfind(marker)
    if j < 0:
        return None
    rest = text[j + len(marker) :]
    if rest.startswith(name) or name.startswith(rest):
        return None
    if close in rest:
        return None
    return close


def drop_foreign_gemma_channels(text: str) -> str:
    """Drop `<|channel>` spans that are not the thought channel.

    llama consumes `<|channel>` plus anything other than `thought` and does
    not show it. A suffix that is still the start of `thought` is kept.
    The span ends at `<channel|>` or at the next `<|channel>`, so a following
    thought is not part of the foreign span. An unclosed foreign channel with
    nothing after it is omitted.
    """
    marker = "<|channel>"
    name = "thought"
    close = "<channel|>"
    out: list[str] = []
    i = 0
    while i <= len(text):
        j = text.find(marker, i)
        if j < 0:
            out.append(text[i:])
            break
        rest = text[j + len(marker) :]
        if rest.startswith(name) or name.startswith(rest):
            out.append(text[i:])
            break
        out.append(text[i:j])
        end_close = rest.find(close)
        end_next = rest.find(marker)
        if end_close < 0 and end_next < 0:
            break
        if end_next >= 0 and (end_close < 0 or end_next < end_close):
            i = j + len(marker) + end_next
            continue
        i = j + len(marker) + end_close + len(close)
    return "".join(out)


def finish_reason_for(text: str, c: Constraint) -> str:
    if c.kind in ("qwen_xml_tool", "harmony"):
        return "tool_calls" if tool_calls_from_text(text, c) else "stop"
    if c.kind == "gemma_tool" and gemma_tool_calls(text, c.tool_names, c.required_by_tool):
        return "tool_calls"
    if c.kind == "tool" and c.end and c.end in text:
        return "tool_calls"
    if c.kind == "tool" and c.start and c.start in text:
        return "tool_calls"
    return "stop"


def split_think(
    text: str,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
    opened: bool = False,
) -> tuple[str, str]:
    """Return (reasoning, content). Think text is not copied into content.

    `opened` means the prompt already ends with `open_tag`, so the model emits
    the thought body and then `close_tag`. Until that closer arrives, nothing
    is content. A thought that opens after the answer has started stays out of
    the answer, including the tags. llama stops content at `<|channel>`.
    """
    open_tag = open_tag or "<think>"
    close_tag = close_tag or "</think>"
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    rest = text
    if opened:
        if close_tag in rest:
            head, _, rest = rest.partition(close_tag)
            reasoning_parts.append(head)
            rest = rest.lstrip()
        else:
            reasoning_parts.append(rest)
            rest = ""
    while rest:
        at = rest.find(open_tag)
        if at < 0:
            ready, _held = text_before_open_prefix(rest, open_tag)
            content_parts.append(ready)
            break
        content_parts.append(rest[:at])
        rest = rest[at + len(open_tag) :]
        if close_tag in rest:
            head, _, rest = rest.partition(close_tag)
            reasoning_parts.append(head)
            rest = rest.lstrip()
            continue
        reasoning_parts.append(rest)
        rest = ""
    reasoning = "".join(reasoning_parts).strip()
    content = "".join(content_parts)
    if open_tag.startswith("<|channel>"):
        content = drop_foreign_gemma_channels(content)
        content = content_before_stray_channel_close(content, close_tag)
    return reasoning, content


def content_before_stray_channel_close(content: str, close_tag: str) -> str:
    """Content ends at a `<channel|>` that closes nothing.

    Gemma 4 sometimes answers without opening the thought channel and then
    emits the closer anyway before its tool call (Archive 65). llama's parser
    stops content at the first unmatched `<channel|>` and scans past the
    rest to the tool call; the token is never shown. A partial closer at the
    end is held back so streamed bytes stay a prefix of the final content.
    """
    at = content.find(close_tag)
    if at >= 0:
        return content[:at]
    ready, _held = text_before_open_prefix(content, close_tag)
    return ready


class ReasoningBudget:
    """llama's reasoning-budget sampler, by text.

    Tokens inside the thought count against the budget. When it runs out, the
    message and the end tag are forced one token at a time, and the model
    answers. A thought the prompt opened starts counting at the first token.
    A later thought re-arms the budget. Budget -1 never forces.
    """

    def __init__(self, start: str, end: str, budget: int, forced_len: int, opened: bool):
        self.start = start
        self.end = end
        self.budget = budget
        self.forced_len = forced_len
        self.opened = opened
        self.mode = "counting" if opened else "idle"
        self.start_n = 0
        self.force_n = 0

    def thought_open(self, text: str) -> bool:
        last_start = text.rfind(self.start)
        last_end = text.rfind(self.end)
        if last_start < 0:
            return self.opened and last_end < 0
        return last_start > last_end

    def forced_position(self, n_gen: int, text: str) -> int | None:
        """Index into the forced sequence for the next token, or None to sample."""
        if self.budget < 0:
            return None
        if self.mode == "idle":
            if not self.thought_open(text):
                return None
            self.mode = "counting"
            self.start_n = n_gen
        if self.mode == "counting":
            if not self.thought_open(text):
                self.mode = "done"
            elif n_gen - self.start_n >= self.budget and not text.endswith("\ufffd"):
                self.mode = "forcing"
                self.force_n = n_gen
            else:
                return None
        if self.mode == "forcing":
            pos = n_gen - self.force_n
            if pos < self.forced_len:
                return pos
            self.mode = "done"
        if self.mode == "done" and self.thought_open(text):
            self.mode = "counting"
            self.start_n = n_gen
            self.opened = False
            return self.forced_position(n_gen, text)
        return None


def tool_call_from_text(text: str, c: Constraint) -> dict[str, str] | None:
    if c.kind in ("qwen_xml_tool", "harmony"):
        calls = tool_calls_from_text(text, c)
        return calls[0] if calls else None
    if c.kind == "gemma_tool":
        calls = gemma_tool_calls(text, c.tool_names, c.required_by_tool)
        return calls[0] if calls else None
    if c.kind != "tool" or not c.start or c.start not in text:
        return None
    inner = text.split(c.start, 1)[1]
    if c.end and c.end in inner:
        inner = inner.split(c.end, 1)[0]
    inner = inner.strip()
    name = c.name or ""
    arguments = "{}"
    try:
        parsed = json.loads(inner)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("name"), str):
                name = parsed["name"]
            args = parsed.get("arguments", parsed.get("parameters", {}))
            if isinstance(args, str):
                arguments = args
            else:
                # The bytes the model wrote are what was streamed; a re-dump
                # would not extend them.
                raw = _raw_arguments(inner)
                arguments = raw if raw is not None else json.dumps(args, separators=(",", ":"))
    except json.JSONDecodeError:
        if not name:
            return None
    if not name:
        return None
    return {"name": name, "arguments": arguments}


# --- Qwen3-Coder XML and gpt-oss Harmony -------------------------------------
#
# Both follow llama.cpp's parsers at commit 218c576c89c83293a58d2d6169a93c0ec39c8b1a
# (common/parsers/qwen3-coder.cpp and common/parsers/gpt-oss.cpp). There is no
# grammar for either on MLX yet, so the output is parsed after the fact: text
# before a call streams as it arrives, a call is reported only once it parses,
# and a call that never parses is text at the end of the stream.

_XML_OPEN = "<tool_call>"
_XML_CLOSE = "</tool_call>"
_XML_FUNCTION = "<function="
_XML_FUNCTION_END = "</function>"
_XML_PARAM = "<parameter="
# llama ends a string value at "\n</parameter>\n". A value may itself contain
# `</parameter>` (a file that documents this format), so the closer only counts
# where the next argument or the end of the function follows it.
_XML_PARAM_CLOSE = re.compile(r"\n?</parameter>\s*(?=<parameter=|</function>)")
_XML_NAME = re.compile(r"([^\s<>]+)>")


def _schema_types(spec: Any) -> set[str]:
    """JSON types a property schema allows. Empty means unknown."""
    if not isinstance(spec, dict):
        return set()
    out: set[str] = set()
    raw = spec.get("type")
    if isinstance(raw, str):
        out.add(raw.strip().lower())
    elif isinstance(raw, list):
        out.update(item.strip().lower() for item in raw if isinstance(item, str))
    for key in ("oneOf", "anyOf"):
        members = spec.get(key)
        if isinstance(members, list):
            for member in members:
                out |= _schema_types(member)
    if not out and isinstance(spec.get("enum"), list) and spec["enum"]:
        if all(isinstance(item, str) for item in spec["enum"]):
            out.add("string")
    return out


def _json_matches(value: Any, types: set[str]) -> bool:
    if isinstance(value, bool):
        return "boolean" in types
    if isinstance(value, int):
        return "integer" in types or "number" in types
    if isinstance(value, float):
        return "number" in types or ("integer" in types and value.is_integer())
    if value is None:
        return "null" in types
    if isinstance(value, dict):
        return "object" in types
    if isinstance(value, list):
        return "array" in types
    return False


def xml_argument_value(raw: str, spec: Any) -> Any:
    """Type one XML argument by its schema, as llama's qwen3-coder parser does.

    String only, or no known type: the text as written. Otherwise the JSON
    alternatives are tried first (object, array, number, boolean, null), and
    the text stays a string when none of them fits. An integer schema given
    `2.0` gets 2.
    """
    types = _schema_types(spec)
    if not types or types == {"string"}:
        return raw
    try:
        value = json.loads(raw.strip())
    except (json.JSONDecodeError, ValueError):
        return raw
    if not _json_matches(value, types):
        return raw
    if isinstance(value, float) and value.is_integer() and "number" not in types:
        return int(value)
    return value


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def _parse_xml_call(text: str, i: int, c: Constraint) -> tuple[dict[str, str] | None, int]:
    """One `<tool_call>` span at i. (call, end) or (None, -1) if it does not parse yet."""
    j = _skip_space(text, i + len(_XML_OPEN))
    if not text.startswith(_XML_FUNCTION, j):
        return None, -1
    named = _XML_NAME.match(text, j + len(_XML_FUNCTION))
    if named is None:
        return None, -1
    name = named.group(1)
    if name not in c.tool_names:
        return None, -1
    props = c.props_by_tool.get(name) or {}
    args: dict[str, Any] = {}
    j = named.end()
    while True:
        j = _skip_space(text, j)
        if text.startswith(_XML_FUNCTION_END, j):
            j += len(_XML_FUNCTION_END)
            break
        if not text.startswith(_XML_PARAM, j):
            return None, -1
        key = _XML_NAME.match(text, j + len(_XML_PARAM))
        if key is None:
            return None, -1
        start = key.end()
        close = _XML_PARAM_CLOSE.search(text, start)
        if close is None:
            return None, -1
        value = text[start : close.start()]
        if value.startswith("\n"):
            value = value[1:]
        args[key.group(1)] = xml_argument_value(value, props.get(key.group(1)))
        j = close.end()
    j = _skip_space(text, j)
    if not text.startswith(_XML_CLOSE, j):
        return None, -1
    needed = c.required_by_tool.get(name) or ()
    if any(item not in args for item in needed):
        return None, -1
    return {"name": name, "arguments": json.dumps(args, separators=(",", ":"))}, j + len(_XML_CLOSE)


def _xml_calls(rest: str, c: Constraint) -> tuple[list[dict[str, str]], int]:
    """Calls in a row from the start of `rest`, and where parsing stopped."""
    calls: list[dict[str, str]] = []
    i = 0
    while True:
        j = _skip_space(rest, i)
        if not rest.startswith(_XML_OPEN, j):
            return calls, i
        call, end = _parse_xml_call(rest, j, c)
        if call is None:
            return calls, i
        calls.append(call)
        i = end
        if c.one_call:
            return calls, i


def _held_prefix(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix that is a strict prefix of one of `tags`."""
    best = 0
    for tag in tags:
        for size in range(min(len(text), len(tag) - 1), best, -1):
            if text.endswith(tag[:size]):
                best = size
                break
    return best


def qwen_xml_message(
    text: str,
    c: Constraint,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
    opened: bool = False,
    final: bool = False,
) -> tuple[str, str, list[dict[str, str]]]:
    """(reasoning, content, calls) for Qwen3-Coder XML output.

    llama ends the thought at `</think>` or at the first `<tool_call>`, and ends
    content before the newlines that lead into the calls. While streaming, a
    tail that may still become `<tool_call>` and trailing newlines are held, so
    each result extends the last one. A call that has not parsed is held; at
    the end it is content, as written.
    """
    if not final:
        # A half-written `</think>` would stream as reasoning and then vanish.
        tags = tuple(tag for tag in (_XML_OPEN, close_tag) if tag)
        text = text[: len(text) - _held_prefix(text, tags)]
    at = text.find(_XML_OPEN)
    head = text if at < 0 else text[:at]
    reasoning, content = split_think(head, open_tag, close_tag, opened)
    if at < 0:
        if not final:
            content = content.rstrip("\n")
        return reasoning, content, []
    rest = text[at:]
    calls, stop = _xml_calls(rest, c)
    tail = rest[stop:]
    if not calls:
        return reasoning, (content + tail if final else content.rstrip("\n")), []
    content = content.rstrip("\n")
    if final and tail.strip():
        content += tail
    return reasoning, content, calls


_H_START = "<|start|>"
_H_CHANNEL = "<|channel|>"
_H_MESSAGE = "<|message|>"
_H_END = "<|end|>"
_H_CALL = "<|call|>"
_H_RETURN = "<|return|>"
_H_BODY_ENDS = (_H_END, _H_CALL, _H_RETURN, _H_START)
_H_RECIPIENT = re.compile(r"\bto=([^\s<]+)")
_H_CHANNEL_NAME = re.compile(r"<\|channel\|>([A-Za-z_]+)")


def harmony_message(
    text: str,
    c: Constraint,
    final: bool = False,
) -> tuple[str, str, list[dict[str, str]]]:
    """(reasoning, content, calls) for gpt-oss Harmony output.

    mlx-lm stops on `<|call|>` and `<|return|>` (they are EOS in
    generation_config) and keeps the other special tokens in the text. As in
    llama's gpt-oss parser: analysis is reasoning, final and a commentary
    preamble are content, `to=functions.NAME` with a JSON object is a call,
    and a message to any other recipient is dropped. The first message has no
    `<|start|>assistant`, because the prompt ends with it. A tail that may
    still be a special token is held while streaming. A call cut off at the
    end is content, as written.
    """
    reasoning: list[str] = []
    content: list[str] = []
    calls: list[dict[str, str]] = []
    i = 0
    while i < len(text):
        if not (text.startswith(_H_START, i) or text.startswith(_H_CHANNEL, i)):
            # Text outside any message header: plain content up to the next one.
            nxt = [p for p in (text.find(_H_START, i), text.find(_H_CHANNEL, i)) if p >= 0]
            stop = min(nxt) if nxt else len(text)
            piece = text[i:stop]
            if stop == len(text) and not final:
                piece = piece[: len(piece) - _held_prefix(piece, (_H_START, _H_CHANNEL))]
            content.append(piece)
            i = stop
            continue
        m = text.find(_H_MESSAGE, i)
        if m < 0:
            break
        header = text[i:m]
        body_at = m + len(_H_MESSAGE)
        ends = [(text.find(tag, body_at), tag) for tag in _H_BODY_ENDS]
        ends = [(pos, tag) for pos, tag in ends if pos >= 0]
        closed = bool(ends)
        if closed:
            body_end, tag = min(ends)
            nxt = body_end if tag == _H_START else body_end + len(tag)
        else:
            body_end, nxt = len(text), len(text)
        body = text[body_at:body_end]
        if not closed and not final:
            body = body[: len(body) - _held_prefix(body, _H_BODY_ENDS)]
        recipient = _H_RECIPIENT.search(header)
        names = _H_CHANNEL_NAME.findall(header)
        channel = names[-1] if names else ""
        if recipient is not None:
            target = recipient.group(1)
            if target.startswith("functions."):
                name = target[len("functions.") :]
                call = None
                if closed or final:
                    try:
                        args = json.loads(body.strip())
                    except (json.JSONDecodeError, ValueError):
                        args = None
                    if isinstance(args, dict) and name in c.tool_names:
                        call = {"name": name, "arguments": body.strip()}
                if call is not None:
                    if not (c.one_call and calls):
                        calls.append(call)
                elif final and not closed:
                    content.append(text[i:])
        elif channel == "analysis":
            reasoning.append(body)
        else:
            content.append(body)
        if not closed:
            break
        i = nxt
    return "".join(reasoning), "".join(content), calls


def message_parts(
    text: str,
    c: Constraint,
    open_tag: str = "<think>",
    close_tag: str = "</think>",
    opened: bool = False,
    final: bool = False,
) -> tuple[str, str, list[dict[str, str]]]:
    """(reasoning, content, calls) for the parse-after kinds."""
    if c.kind == "harmony":
        return harmony_message(text, c, final)
    return qwen_xml_message(text, c, open_tag, close_tag, opened, final)


def tool_calls_from_text(text: str, c: Constraint) -> list[dict[str, str]]:
    """Every finished call. Only the Qwen XML and Harmony kinds report more than one."""
    if c.kind in ("qwen_xml_tool", "harmony"):
        return message_parts(text, c, final=True)[2]
    call = tool_call_from_text(text, c)
    return [call] if call else []


def tokenizer_can_call_tools(has_tool_calling: bool | None, template: str) -> bool:
    """A missing flag is not a yes. The chat template must mention tools."""
    if has_tool_calling is True:
        return True
    if has_tool_calling is False:
        return False
    text = template or ""
    return "<|tool_call>" in text or "<tool_call>" in text or "<|python_tag|>" in text or "tools" in text


def next_token_id(base_ids: list[int], whole_ids: list[int]) -> int | None:
    """First id of `whole` that is not the shared prefix of `base`."""
    i = 0
    limit = min(len(base_ids), len(whole_ids))
    while i < limit and base_ids[i] == whole_ids[i]:
        i += 1
    if i < len(whole_ids):
        return int(whole_ids[i])
    return None


def cut_at_stop(text: str, stops: list[str]) -> tuple[str, str | None]:
    cut = len(text)
    hit: str | None = None
    for stop in stops:
        if not stop:
            continue
        found = text.find(stop)
        if found >= 0 and found < cut:
            cut = found
            hit = stop
    return text[:cut], hit


_ARGUMENTS_KEY = re.compile(r'"arguments"\s*:\s*')


def _raw_arguments(inner: str) -> str | None:
    """The finished `arguments` value as the model wrote it, or None."""
    args_at = _ARGUMENTS_KEY.search(inner)
    if not args_at:
        return None
    try:
        _value, end = json.JSONDecoder().raw_decode(inner, args_at.end())
    except json.JSONDecodeError:
        return None
    return inner[args_at.end() : end]


def partial_tool_fields(text: str, c: Constraint) -> tuple[str, str] | None:
    """Name and argument text seen so far, before the call is finished."""
    if c.kind != "tool" or not c.start or c.start not in text:
        return None
    inner = text.split(c.start, 1)[1]
    if c.end and c.end in inner:
        inner = inner.split(c.end, 1)[0]
    name = c.name or ""
    found = re.search(r'"name"\s*:\s*"([^"\\]*)"', inner)
    if found:
        name = found.group(1)
    arguments = ""
    args_at = _ARGUMENTS_KEY.search(inner)
    if args_at:
        # Once the value closes, stop there: the outer object's `}` is not
        # part of the arguments.
        finished = _raw_arguments(inner)
        arguments = finished if finished is not None else inner[args_at.end() :].strip()
    if not name and not arguments:
        return None
    return name, arguments


def tool_stream_delta(
    prev_name: str,
    prev_args: str,
    text: str,
    c: Constraint,
) -> dict[str, str] | None:
    fields = partial_tool_fields(text, c)
    if fields is None:
        return None
    name, arguments = fields
    return grown_delta(prev_name, prev_args, name, arguments)


# A real page closes a handful of tags. vLLM's repetition_detected stop uses
# a short pattern repeated this many times; below that the sampler is untouched.
REPETITION_MIN_COUNT = 32
REPETITION_MAX_PATTERN = 16


def repeated_token_tail(
    token_ids: list[int],
    *,
    min_count: int = REPETITION_MIN_COUNT,
    max_pattern: int = REPETITION_MAX_PATTERN,
) -> bool:
    """True when the tail is one short token sequence copied many times.

    This does not change logits. The request ends, and the tokens already
    sampled stay. Any sequence counts, not a particular tag.
    """
    count = len(token_ids)
    if min_count < 2 or max_pattern < 1 or count < min_count:
        return False
    longest = min(max_pattern, count // min_count)
    for length in range(1, longest + 1):
        span = length * min_count
        start = count - span
        block = token_ids[start : start + length]
        if all(
            token_ids[start + offset : start + offset + length] == block
            for offset in range(length, span, length)
        ):
            return True
    return False


DRY_DEFAULT_BREAKERS: tuple[str, ...] = ("\n", ":", '"', "*")


def dry_settings(body: dict[str, Any]) -> dict[str, Any] | None:
    """llama's DRY sampler fields from the request. None when off (multiplier 0)."""

    def number(key: str, default: float) -> float:
        raw = body.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return default
        return float(raw)

    multiplier = number("dry_multiplier", 0.0)
    if multiplier <= 0:
        return None
    base = number("dry_base", 1.75)
    if base <= 0:
        return None
    breakers = body.get("dry_sequence_breakers")
    if not isinstance(breakers, list) or not all(isinstance(b, str) for b in breakers):
        breakers = list(DRY_DEFAULT_BREAKERS)
    return {
        "multiplier": multiplier,
        "base": base,
        "allowed_length": max(0, int(number("dry_allowed_length", 2))),
        "last_n": int(number("dry_penalty_last_n", 64)),
        "breakers": [b for b in breakers if b],
    }


def z_function(seq: list[int]) -> list[int]:
    """z[i] = length of the longest common prefix of seq and seq[i:]."""
    n = len(seq)
    z = [0] * n
    left = right = 0
    for i in range(1, n):
        if i < right:
            z[i] = min(right - i, z[i - left])
        while i + z[i] < n and seq[z[i]] == seq[i + z[i]]:
            z[i] += 1
        if i + z[i] > right:
            left, right = i, i + z[i]
    return z


def dry_penalties(
    tokens: list[int],
    is_breaker,
    multiplier: float,
    base: float,
    allowed_length: int,
    max_exponent: int = 32,
) -> dict[int, float]:
    """DRY (Don't Repeat Yourself) penalties for the next token, as in llama.cpp.

    `tokens` is the window, oldest first. For every earlier place where the
    text ending at the current position already occurred, the token that
    followed it gets `multiplier * base ** (match - allowed_length)` once the
    match is at least `allowed_length` tokens. A match never spans a sequence
    breaker, so the penalty targets verbatim loops, not the next line of code.
    """
    n = len(tokens)
    if n < 2 or multiplier <= 0:
        return {}
    clean = 0
    for tok in reversed(tokens):
        if is_breaker(tok):
            break
        clean += 1
    if clean < allowed_length:
        return {}
    rev = tokens[::-1]
    z = z_function(rev)
    out: dict[int, float] = {}
    for j in range(1, n):
        match = min(z[j], clean)
        if match < allowed_length or match <= 0:
            continue
        candidate = tokens[n - j]
        if is_breaker(candidate):
            continue
        exponent = min(max_exponent, match - allowed_length)
        penalty = multiplier * base**exponent
        if penalty > out.get(candidate, 0.0):
            out[candidate] = penalty
    return out


def is_metal_oom(message: str) -> bool:
    """Metal's unified-memory failure, as raised by mx.eval."""
    text = message or ""
    return "Insufficient Memory" in text or "OutOfMemory" in text


def context_overflow_body(prompt_tokens: int, n_ctx: int) -> dict[str, Any]:
    return {
        "error": {
            "message": (
                f"exceed_context_size: n_prompt_tokens={prompt_tokens} n_ctx={n_ctx}"
            )
        }
    }


def prompt_over_context(prompt_tokens: int, max_tokens: int, n_ctx: int) -> bool:
    return prompt_tokens + max(0, max_tokens) > n_ctx


def cache_fingerprint(
    model_id: str,
    revision: str,
    template: str,
    tools: Any,
    kv_bits: str,
    render_kwargs: Any = None,
    engine: str | None = None,
    cache_salt: str | None = None,
) -> str:
    """One snapshot family per way of rendering the prompt.

    `cache_salt` is the caller cache scope from the agent (request field `cache_salt`, 17 Dec 2026): on a Mac shared
    with the workspace, each member gets their own snapshot family, so one member's snapshot is never restored for
    another (that restore is a timing signal for what the other member sent). Constant for one caller, so it does not
    change between turns. Absent: the fingerprint is exactly what it was before.

    `engine` names the code that computed the KV (mlx and mlx_lm versions, loader). Disk
    snapshots outlive an update, and KV from an older model implementation must not be restored.

    `render_kwargs` are the chat_template_kwargs (and reasoning_effort) the
    template reads. Gemma puts `<|think|>` at the top of the system turn when
    thinking is on, so the two classifier stages, one with thinking and one
    without, diverge at token 4 and would overwrite each other's snapshot.
    """
    blob = json.dumps(
        {
            "model": model_id,
            "revision": revision,
            "template": template,
            "tools": tools,
            "kv_bits": kv_bits,
            **({"render": render_kwargs} if render_kwargs else {}),
            **({"engine": engine} if engine else {}),
            **({"salt": cache_salt} if cache_salt else {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def cached_token_count(saved_fp: str, request_fp: str, saved_tokens: int, cache_prompt: bool) -> int:
    if not cache_prompt:
        return 0
    if not saved_fp or saved_fp != request_fp:
        return 0
    return max(0, int(saved_tokens))


def reusable_cache_prefix(saved: list[int] | None, prompt: list[int]) -> int:
    """Tokens this snapshot can supply.

    A hit is an exact prefix of this prompt with at least one new token after
    it. One snapshot that forks returns 0. The caller can still hold an older
    snapshot that is a prefix, because a full sliding window cannot be rewound.
    """
    if not saved or len(saved) >= len(prompt):
        return 0
    for i, tok in enumerate(saved):
        if tok != prompt[i]:
            return 0
    return len(saved)


def best_saved_prefix(saved: list[list[int] | None], prompt: list[int]) -> int:
    """Index of the longest snapshot that is still a prefix of this prompt."""
    best_i = -1
    best_n = 0
    for i, ids in enumerate(saved):
        n = reusable_cache_prefix(ids, prompt)
        if n > best_n:
            best_n = n
            best_i = i
    return best_i


def reusable_prompt_end(full: list[int], stable: list[int] | None) -> int:
    """How many leading tokens to store before this turn generates.

    `stable` is the same prompt rendered without the generation tail. After a
    tool result Gemma adds no generation tail, so the two renders are the same
    list. That list is the conversation, and the next turn appends to it.
    Store it. A same-length rewrite stores nothing, so a previous snapshot
    stays. A shorter stable render stores the shared prefix and leaves the
    generation tail out.
    """
    if not stable or not full or len(stable) > len(full):
        return 0
    matched = 0
    for tok, other in zip(stable, full):
        if tok != other:
            break
        matched += 1
    if len(stable) == len(full):
        return matched if matched == len(stable) else 0
    return matched


def sse_chunk(
    completion_id: str,
    model: str,
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_call: dict[str, str] | None = None,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
    cache_n: int | None = None,
    stop_reason: str | None = None,
    timings: dict[str, Any] | None = None,
    tool_index: int = 0,
) -> str:
    delta: dict[str, Any] = {}
    if content:
        delta["content"] = content
    if reasoning:
        delta["reasoning_content"] = reasoning
    if tool_call:
        delta["tool_calls"] = [
            {
                "index": tool_index,
                "id": tool_call.get("id") or "call_mlx",
                "type": "function",
                "function": {
                    "name": tool_call.get("name") or "",
                    "arguments": tool_call.get("arguments") or "",
                },
            }
        ]
    choice: dict[str, Any] = {"index": 0, "delta": delta}
    if finish:
        choice["finish_reason"] = finish
        if stop_reason:
            choice["stop_reason"] = stop_reason
    payload: dict[str, Any] = {
        "id": completion_id,
        "model": model,
        "choices": [choice],
    }
    if usage is not None:
        payload["usage"] = usage
    if cache_n is not None or timings:
        # llama.cpp names: prompt_n is the tokens evaluated this turn.
        payload["timings"] = {**(timings or {}), **({"cache_n": cache_n} if cache_n is not None else {})}
    return "data: " + json.dumps(payload) + "\n\n"


def llama_timings(
    fresh_tokens: int,
    prompt_ms: float,
    predicted_n: int,
    predicted_ms: float,
) -> dict[str, Any]:
    """The timings block llama-server puts on its final frame."""
    out: dict[str, Any] = {
        "prompt_n": max(0, int(fresh_tokens)),
        "prompt_ms": round(max(0.0, prompt_ms), 1),
        "predicted_n": max(0, int(predicted_n)),
        "predicted_ms": round(max(0.0, predicted_ms), 1),
    }
    if out["prompt_ms"] > 0:
        out["prompt_per_second"] = round(out["prompt_n"] / out["prompt_ms"] * 1000, 2)
    if out["predicted_ms"] > 0:
        out["predicted_per_second"] = round(out["predicted_n"] / out["predicted_ms"] * 1000, 2)
    return out


def usage_payload(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }


def prompt_progress_sse(total: int, processed: int, cache: int) -> str:
    return (
        "data: "
        + json.dumps(
            {
                "prompt_progress": {
                    "total": total,
                    "processed": processed,
                    "cache": cache,
                    "time_ms": 0,
                }
            }
        )
        + "\n\n"
    )


def slots_snapshot(total: int, processed: int, cache: int, processing: bool) -> list[dict[str, Any]]:
    return [
        {
            "id": 0,
            "is_processing": processing,
            "n_prompt_tokens": total,
            "n_prompt_tokens_processed": processed,
            "n_prompt_tokens_cache": cache,
        }
    ]


def prune_cache_bytes(
    entries: list[tuple[str, int, float]],
    keep: str,
    max_bytes: int,
) -> list[str]:
    """Drop oldest names until the byte total fits. `keep` is never deleted."""
    if max_bytes <= 0:
        return []
    ranked = sorted(entries, key=lambda item: item[2])
    total = sum(size for _, size, _ in ranked)
    drop: list[str] = []
    for name, size, _mtime in ranked:
        if total <= max_bytes:
            break
        if name == keep:
            continue
        drop.append(name)
        total -= size
    return drop


def prune_cache_names(entries: list[tuple[str, float]], keep: str, max_files: int) -> list[str]:
    """Return filenames to delete. Newest mtime stays. `keep` is never deleted."""
    ranked = sorted(entries, key=lambda item: item[1])
    drop: list[str] = []
    live = [name for name, _ in ranked]
    while len(live) - len(drop) > max_files:
        victim = next((name for name in live if name not in drop and name != keep), None)
        if victim is None:
            break
        drop.append(victim)
    return drop


# Within one fingerprint the stems a later turn can still restore from, least useful first.
# `.prev2` and `.prev` are fallbacks for a trimmed history; the newest snapshot (no suffix)
# and `.base` (the boundary before the last message) are what the next append restores.
DISK_STEM_DROP_ORDER: tuple[str, ...] = (
    ".side.prev2",
    ".prev2",
    ".side.prev",
    ".prev",
    ".side.base",
    ".side",
    ".base",
    "",
)


def plan_disk_cache_evictions(
    entries: list[tuple[str, str, int, float]],
    active_root: str,
    keep: set[str] | frozenset[str],
    max_bytes: int,
    incoming: int = 0,
) -> list[str]:
    """Snapshot names to delete so the cache directory fits `max_bytes` with `incoming` added.

    `entries` are (json name, fingerprint root, bytes on disk, last used time). Other
    fingerprints go first, least recently used conversation first (a conversation's last
    use is its newest member), and inside one the fallback stems before the newest. The
    active fingerprint gives up only its fallbacks (`.prev2`, `.prev`, side slots); its
    newest snapshot and `.base` stay, as does every name in `keep` (the stem being
    restored or written now). Those may leave the total over budget: losing them would
    cost the next turn its reuse. `max_bytes <= 0` disables the bound.
    """
    if max_bytes <= 0:
        return []
    total = sum(size for _, _, size, _ in entries) + max(0, incoming)
    if total <= max_bytes:
        return []

    def rank(name: str, root: str) -> int:
        suffix = name[len(root) : -len(".json")] if name.endswith(".json") else name[len(root) :]
        try:
            return DISK_STEM_DROP_ORDER.index(suffix)
        except ValueError:
            return -1

    family_used: dict[str, float] = {}
    for _name, root, _size, used in entries:
        family_used[root] = max(used, family_used.get(root, used))
    others = sorted(
        (e for e in entries if e[1] != active_root),
        key=lambda e: (family_used[e[1]], e[1], rank(e[0], e[1]), e[3], e[0]),
    )
    active_drop = DISK_STEM_DROP_ORDER[: DISK_STEM_DROP_ORDER.index(".base")]
    active = sorted(
        (
            e
            for e in entries
            if e[1] == active_root and e[0][len(active_root) : -len(".json")] in active_drop
        ),
        key=lambda e: (rank(e[0], e[1]), e[3], e[0]),
    )
    drop: list[str] = []
    for name, _root, size, _used in [*others, *active]:
        if total <= max_bytes:
            break
        if name in keep:
            continue
        drop.append(name)
        total -= size
    return drop


def disk_write_allowed(free_bytes: int, incoming: int, floor_bytes: int) -> bool:
    """Whether writing `incoming` bytes still leaves `floor_bytes` free. `floor_bytes <= 0` always allows."""
    if floor_bytes <= 0:
        return True
    return free_bytes - max(0, incoming) >= floor_bytes
