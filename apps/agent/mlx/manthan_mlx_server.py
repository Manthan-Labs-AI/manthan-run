"""OpenAI-compatible MLX server for one Apple Silicon model.

Speaks the SSE shape the agent already parses. Does not interpret Claude
messages. One request at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import queue
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from manthan_mlx_contract import (
    ReasoningBudget,
    allowed_continuations,
    cache_fingerprint,
    compact_gemma_rest,
    best_saved_prefix,
    reusable_cache_prefix,
    repeated_token_tail,
    reusable_prompt_end,
    constraint_from_body,
    dry_penalties,
    dry_settings,
    is_metal_oom,
    context_overflow_body,
    cut_at_stop,
    eos_allowed,
    finish_reason_for,
    foreign_channel_closer,
    gemma_call_is_prefix,
    llama_timings,
    gemma_open_class,
    gemma_required_opening,
    gemma_stream_delta,
    named_tool,
    gemma_tool_calls,
    next_token_id,
    prompt_over_context,
    reported_finish,
    prompt_progress_sse,
    disk_write_allowed,
    plan_disk_cache_evictions,
    prune_cache_names,
    slots_snapshot,
    split_think,
    text_before_open_prefix,
    sse_chunk,
    tokenizer_can_call_tools,
    tool_call_from_text,
    tool_calls_from_text,
    message_parts,
    unclosed_gemma_call,
    visible_without_gemma_calls,
    tool_stream_delta,
    usage_payload,
)

class Cancelled(Exception):
    pass


_MODEL_JOBS: queue.Queue = queue.Queue()



def _manthan_state_dir() -> Path:
    """Same order as shared/state-dir.ts (macOS): MANTHAN_HOME, ~/.manthan with our marker, ~/.infer-pool."""
    import os

    explicit = os.environ.get("MANTHAN_HOME", "").strip()
    if explicit and os.path.isabs(explicit):
        return Path(explicit)
    new = Path.home() / ".manthan"
    marker = new / ".manthan-home"
    if new.is_dir() and not new.is_symlink() and marker.is_file() and not marker.is_symlink():
        return new
    return Path.home() / ".infer-pool"

def _log(message: str) -> None:
    """One stderr line. With --debug the agent copies these into the job archive."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(f"{stamp} {message}", file=sys.stderr, flush=True)


def _model_thread_main() -> None:
    """Load and generate on one thread. MLX streams do not cross threads."""
    while True:
        fn = _MODEL_JOBS.get()
        try:
            fn()
        except Exception as err:  # noqa: BLE001
            # A request job reports through its own box. This is a flush job.
            _log(f"mlx background job failed: {err!r}")


def _on_model_thread(fn):
    box: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            done.set()

    _MODEL_JOBS.put(run)
    done.wait()
    if "error" in box:
        raise box["error"]
    return box.get("value")


STATE: dict[str, Any] = {
    "processing": False,
    "cancel": False,
    "total": 0,
    "processed": 0,
    "cache": 0,
    "fp": "",
    # Stem the last request restored from; the disk budget never evicts it for room.
    "restored_stem": "",
    "lock": threading.Lock(),
    "flush_queued": False,
}


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", default="main")
    p.add_argument("--loader", default="")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--prompt-cache-size", type=int, default=10)
    p.add_argument("--prompt-cache-bytes", type=int, default=8192 * 1024 * 1024)
    p.add_argument("--cache-dir", required=True)
    # On-disk snapshot budget across every fingerprint, bytes. 0 disables the bound.
    # `--prompt-cache-bytes` bounds RAM only. Not a render input, so not part of cache_fingerprint.
    p.add_argument("--disk-cache-bytes", type=int, default=2 * 1024**3)
    # A snapshot write that would leave less than this free on the cache volume is skipped
    # (logged). A skipped write costs reuse only, never correctness. 0 disables the guard.
    # The check counts the temporary file of the atomic write next to the snapshot it replaces.
    p.add_argument("--disk-free-floor-bytes", type=int, default=16 * 1024**3)
    p.add_argument("--kv-bits", default="0")
    # MLX allocator cache cap (freed Metal buffers kept for reuse), bytes. 0 keeps MLX's default.
    # An allocator setting only: not a render input, so not part of cache_fingerprint.
    p.add_argument("--cache-limit-bytes", type=int, default=0)
    # Render with this chat template instead of the conversion's own (shared/mac-mlx.ts
    # `chatTemplate` pin: the template llama.cpp renders from the GGUF). The text replaces
    # tokenizer.chat_template, so it is part of cache_fingerprint for the whole session.
    p.add_argument("--chat-template-file", default="")
    # sha256 of that file. A mismatch refuses to start; it never falls back to another template.
    p.add_argument("--chat-template-sha256", default="")
    return p.parse_args()


# Render-time switches fixed at startup, constant for the life of the server.
RENDER: dict[str, Any] = {"object_arguments": False}


def _use_chat_template_file(tokenizer, path: str, sha256: str = "") -> str:
    """Make `path` the template every render uses. Returns the text.

    Set only with a pinned template file, whose renderer (llama.cpp) deserializes
    tool-call arguments first: llama's func_args_not_string for templates that
    take object arguments. Google's Gemma 4 template refuses a string.
    """
    import hashlib

    raw = Path(path).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if sha256 and got != sha256.strip().lower():
        raise SystemExit(f"chat template {path} has sha256 {got}, expected {sha256}")
    text = raw.decode("utf-8")
    if getattr(tokenizer, "_chat_template", None) is not None:
        # mlx-lm's own Python renderer would ignore tokenizer.chat_template.
        raise SystemExit(f"this tokenizer renders with a built-in template; {path} cannot replace it")
    tokenizer.chat_template = text
    if getattr(tokenizer, "chat_template", None) != text:
        raise SystemExit(f"could not set the chat template from {path}")
    RENDER["object_arguments"] = True
    return text


def template_requires_object_arguments(tokenizer) -> bool:
    """Whether the chat template only renders tool-call arguments given as an object.

    The probe llama.cpp uses (minja chat-template caps, `requires_object_arguments`):
    render one assistant tool call with the arguments as a JSON string and once as an
    object; if only the object form shows the argument, llama.cpp parses arguments
    before rendering (func_args_not_string), and so does this server. Decided once at
    startup from the template, so every render of a session is the same.
    Qwen3.5 / Qwen3.6 iterate `arguments|items` and fail on a string.
    """
    needle = {"argument_needle": "print('Hello, World!')"}

    def shows(arguments) -> bool:
        msgs = [
            {"role": "user", "content": "Hey"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1___", "type": "function", "function": {"name": "ipython", "arguments": arguments}}],
            },
        ]
        try:
            out = tokenizer.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)
        except Exception:
            return False
        # The argument's name anywhere: JSON-style templates print `"argument_needle":`, XML-style
        # ones (Qwen3.5 / Qwen3.6 `<parameter=argument_needle>`) print the bare name.
        return isinstance(out, str) and "argument_needle" in out

    return not shows(json.dumps(needle)) and shows(needle)


def _template_messages(messages):
    """Messages as the template sees them.

    With a pinned template, or a template that only renders object arguments
    (template_requires_object_arguments), tool-call `arguments` strings are parsed to
    JSON values the way llama.cpp does before rendering. A string that is not JSON is
    left as sent; a template that needs an object then refuses it, as llama does.
    The same messages always render the same way, so history stays a pure append.
    """
    if not RENDER["object_arguments"] or not isinstance(messages, list):
        return messages
    out = []
    for msg in messages:
        calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not isinstance(calls, list) or not calls:
            out.append(msg)
            continue
        fixed = []
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str):
                try:
                    call = {**call, "function": {**fn, "arguments": json.loads(args)}}
                except ValueError:
                    pass
            fixed.append(call)
        out.append({**msg, "tool_calls": fixed})
    return out


def _apply_cache_limit(limit: int) -> None:
    """Cap the MLX allocator cache so the memory plan's figure holds. No-op for 0."""
    if limit <= 0:
        return
    import mlx.core as mx

    setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
    if setter is None:
        _log("mlx cache limit: this mlx has no set_cache_limit; default kept")
        return
    setter(int(limit))
    _log(f"mlx cache limit {int(limit)} bytes")


def _load(model_ref: str, loader: str = ""):
    from mlx_lm import load

    try:
        return load(model_ref)
    except Exception as err:
        if loader != "vlm":
            raise
        try:
            from mlx_vlm import load as vload
        except ModuleNotFoundError:
            raise err from None
        model, proc = vload(model_ref)
        tok = getattr(proc, "tokenizer", proc)
        return model, tok


RAM: dict[str, tuple[int, Any, int, list[int]]] = {}


def _remember(
    fp: str,
    cache_obj: Any,
    ids: list[int],
    limit: int,
    nbytes: int,
    max_bytes: int,
) -> None:
    if cache_obj is None or not ids:
        return
    # Insertion order is the eviction order. Re-insert so the newest write is last.
    RAM.pop(fp, None)
    RAM[fp] = (len(ids), cache_obj, max(0, nbytes), list(ids))
    while len(RAM) > max(1, limit):
        victim = next((key for key in RAM if key != fp), None)
        if victim is None:
            break
        RAM.pop(victim)
    while max_bytes > 0 and len(RAM) > 1:
        used = sum(row[2] for row in RAM.values())
        if used <= max_bytes:
            break
        victim = next((key for key in RAM if key != fp), None)
        if victim is None:
            break
        RAM.pop(victim)


def _ensure_cache(model, cache_obj):
    if cache_obj is not None:
        return cache_obj
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def _repetition(body: dict[str, Any]) -> float | None:
    for key in ("repetition_penalty", "repeat_penalty"):
        raw = body.get(key)
        if isinstance(raw, (int, float)) and float(raw) > 1:
            return float(raw)
    return None


# Thinking-off Gemma inserts this and the closer is an EOS id, so the
# first sample is end-of-turn and the client sees an empty reply.
_GEMMA_EMPTY_THOUGHT = "<|channel>thought\n<channel|>"


def _open_gemma_answer(prompt: str, body: dict[str, Any]) -> str:
    text = prompt.rstrip("\n")
    if text.endswith(_GEMMA_EMPTY_THOUGHT):
        return text[: -len(_GEMMA_EMPTY_THOUGHT)]
    # After a tool result the template ends on `<turn|>` and does not open the
    # model turn. llama puts `<|turn>model` back. Without it the model writes
    # a closing remark and stops instead of continuing into a call.
    if text.endswith("<turn|>"):
        text += "\n<|turn>model"
    # The template also omits the thought opener when thinking is on, and the
    # model then samples a leading "---" before it opens the channel itself.
    # A tool result keeps the model turn open (the template renders a later
    # thought right after `<tool_response|>`), so the same opener goes there.
    # Archive 65: without it the model deliberated for a thousand tokens as
    # visible content where the thinking budget cannot end it.
    start = body.get("reasoning_budget_start_tag")
    if (
        isinstance(start, str)
        and start
        and (text.endswith("<|turn>model") or text.endswith("<tool_response|>"))
        and not text.endswith(start)
    ):
        # History renders `<|channel>thought` directly after `<tool_response|>`
        # and on its own line after `<|turn>model`.
        text += ("\n" if text.endswith("<|turn>model") else "") + start
    if text == prompt.rstrip("\n"):
        return prompt
    return text + "\n"


def _render_kwargs(body: dict[str, Any]) -> dict[str, Any]:
    """Template inputs besides messages and tools. Part of the cache fingerprint."""
    kwargs: dict[str, Any] = {}
    extra = body.get("chat_template_kwargs")
    if isinstance(extra, dict):
        kwargs.update(extra)
    if body.get("reasoning_effort"):
        kwargs.setdefault("reasoning_effort", body.get("reasoning_effort"))
    return kwargs


def _apply_template(
    tokenizer,
    messages,
    tools,
    body: dict[str, Any],
    generation: bool = True,
) -> str:
    kwargs = _render_kwargs(body)
    messages = _template_messages(messages)
    if getattr(tokenizer, "chat_template", None):
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=generation,
                tokenize=False,
                tools=tools or None,
                **kwargs,
            )
        except TypeError:
            # Only a template that takes no extra arguments may render without them. With tools
            # or template kwargs requested, rendering without them would run the model on a
            # prompt the client did not ask for (and the fingerprint would say otherwise).
            if tools or kwargs:
                raise
            rendered = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=generation,
                tokenize=False,
            )
        if generation:
            return _append_prefill(_open_gemma_answer(rendered, body), body)
        return rendered
    parts = []
    for msg in messages:
        parts.append(f"{msg.get('role', 'user')}: {msg.get('content', '')}")
    text = "\n".join(parts)
    if generation:
        return _append_prefill(text + "\nassistant:", body)
    return text


def _append_prefill(rendered: str, body: dict[str, Any]) -> str:
    """Append caller text after the assistant header so generation continues it.

    Chat templates close the last message and open a new assistant turn. A draft
    sent as a user message is then answered. Prefill is the draft, placed at the
    end of the prompt.
    """
    prefill = body.get("prefill")
    if isinstance(prefill, str) and prefill:
        return rendered + prefill
    return rendered


def _encode(tokenizer, text: str) -> list[int]:
    raw_ids = tokenizer.encode(text)
    if hasattr(raw_ids, "tolist"):
        raw_ids = raw_ids.tolist()
    return [int(tok) for tok in raw_ids]


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    item = getattr(value, "item", None)
    if not callable(item):
        return None
    try:
        return int(item())
    except (TypeError, ValueError):
        return None


def _clone_cache(cache_obj):
    """Copy a prompt cache so later prefill does not change the saved one."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    if not cache_obj:
        return None
    try:
        mx.eval([layer.state for layer in cache_obj])
    except (TypeError, ValueError):
        pass
    cloned = []
    try:
        for layer in cache_obj:
            if not hasattr(layer, "from_state"):
                _log(f"mlx cache clone skipped: {type(layer).__name__} has no from_state")
                return None
            flat = []
            for key, value in tree_flatten(layer.state):
                if isinstance(value, mx.array):
                    # mx.array(array) is a new buffer. `copy=True` is not an
                    # argument in mlx 0.32 and the TypeError made every clone
                    # None, so each turn reloaded the KV file instead.
                    flat.append((key, mx.array(value)))
                else:
                    flat.append((key, value))
            arrays = [value for _, value in flat if isinstance(value, mx.array)]
            if arrays:
                mx.eval(arrays)
            cloned.append(type(layer).from_state(tree_unflatten(flat)))
    except (AttributeError, TypeError, ValueError) as err:
        _log(f"mlx cache clone failed: {err!r}")
        return None
    return cloned


_PENDING_SAVES: dict[str, tuple[list[int], Any, bool]] = {}


def _cache_nbytes(cache_obj) -> int:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    total = 0
    for layer in cache_obj or []:
        for _key, value in tree_flatten(getattr(layer, "state", None) or ()):
            if isinstance(value, mx.array):
                total += int(value.nbytes)
    return total


def _persist_prompt_cache(
    cache_dir: Path, stem: str, ids: list[int], cache_obj, args, rotate: bool = True
) -> None:
    """Keep a copy of the prompt KV in RAM now. The file is written after the turn.

    The live cache keeps being written by generation, so the copy has to be
    taken here. Writing the file and reading it back at this point cost 8-20 s
    before the first token. llama saves a slot between turns. `rotate` keeps
    the previous snapshot as `.prev`; the base snapshot has no previous.
    """
    if not ids or not cache_obj:
        return
    off = _cache_offset(cache_obj)
    if off != len(ids):
        _log(f"mlx cache not saved: cache offset {off}, prompt tokens {len(ids)}")
        return
    started = time.monotonic()
    copy = _clone_cache(cache_obj)
    if copy is None:
        return
    nbytes = _cache_nbytes(copy)
    _remember(
        stem,
        copy,
        ids,
        int(args.prompt_cache_size),
        nbytes,
        int(args.prompt_cache_bytes),
    )
    _PENDING_SAVES[stem] = (ids, copy, rotate)
    _log(
        f"mlx cache kept in RAM: {stem[:17]} tokens {len(ids)} "
        f"{nbytes / 2**20:.0f} MiB in {time.monotonic() - started:.2f}s, "
        f"ram entries {len(RAM)}"
    )


def _flush_saves(cache_dir: Path, args) -> None:
    """Write the KV copies taken during the last turns. Runs on the model thread.

    A 2 GiB file takes seconds. A request that is already waiting goes first;
    the write runs when the server is idle.
    """
    if not _PENDING_SAVES:
        STATE["flush_queued"] = False
        return
    if STATE["lock"].locked():
        time.sleep(0.05)
        _MODEL_JOBS.put(lambda: _flush_saves(cache_dir, args))
        return
    STATE["flush_queued"] = False
    _write_pending_saves(cache_dir, args)


def _write_pending_saves(cache_dir: Path, args) -> None:
    # Stems of the last request (restored and about to be written) are never evicted for room.
    keep = set(_PENDING_SAVES)
    if STATE.get("restored_stem"):
        keep.add(str(STATE["restored_stem"]))
    while _PENDING_SAVES:
        stem, (ids, copy, rotate) = _PENDING_SAVES.popitem()
        started = time.monotonic()
        try:
            if rotate:
                _keep_prefix_checkpoint(cache_dir, stem, ids)
            nbytes = _write_cache(
                cache_dir,
                stem,
                ids,
                copy,
                int(getattr(args, "disk_cache_bytes", 0) or 0),
                free_floor=int(getattr(args, "disk_free_floor_bytes", 0) or 0),
                incoming=_cache_nbytes(copy),
                keep=keep,
            )
        except Exception as err:  # noqa: BLE001
            _log(f"mlx cache save failed: {err!r}")
            continue
        if nbytes is not None:
            _log(
                f"mlx cache written: {stem[:17]} tokens {len(ids)} "
                f"{nbytes / 2**20:.0f} MiB in {time.monotonic() - started:.1f}s"
            )


def _release_memory_after_oom(args) -> None:
    """Metal ran out of unified memory. Runs on the model thread.

    The in-RAM snapshots are the only memory this server can give back: the
    weights and the live KV are the request. Write the pending copies to disk
    (the disk snapshot restores in under a second), drop every RAM copy, and
    return MLX's allocator cache. Without this every retry failed at the same
    `mx.eval` while six snapshots sat in RAM (Archive 63).
    """
    held = sum(row[2] for row in RAM.values())
    # The request still holds the server lock, so write directly rather than
    # through _flush_saves, which waits for an idle server.
    _write_pending_saves(Path(args.cache_dir), args)
    RAM.clear()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception as err:  # noqa: BLE001
        _log(f"mlx clear_cache failed: {err!r}")
    _log(f"mlx memory released after Metal OOM: dropped {held / 2**20:.0f} MiB of RAM snapshots")


def _chat_with_oom_release(body, args, model, tokenizer, write):
    try:
        return _handle_chat(body, args, model, tokenizer, write)
    except RuntimeError as err:
        if is_metal_oom(str(err)):
            _release_memory_after_oom(args)
        raise


def _schedule_flush(args) -> None:
    if _PENDING_SAVES and not STATE.get("flush_queued"):
        STATE["flush_queued"] = True
        _MODEL_JOBS.put(lambda: _flush_saves(Path(args.cache_dir), args))


def _checkpoint_stem(fp: str, previous: bool) -> str:
    return f"{fp}.prev" if previous else fp


def _side_stem(fp: str) -> str:
    """Snapshot for a prompt that does not extend the conversation."""
    return f"{fp}.side"


def _family_root(stem: str) -> str:
    for suffix in (
        ".side.base",
        ".side.prev2",
        ".side.prev",
        ".side",
        ".prev2",
        ".prev",
        ".base",
    ):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _protected_cache_names(stem: str) -> set[str]:
    root = _family_root(stem)
    return {
        f"{root}{extra}.json"
        for extra in (
            "",
            ".base",
            ".prev",
            ".prev2",
            ".side",
            ".side.base",
            ".side.prev",
            ".side.prev2",
        )
    }


def _store_stem(cache_dir: Path, fp: str, keep: int, saved_stem: str) -> str:
    """Slot this prompt may overwrite.

    A prompt that shares no prefix with the conversation is stored aside.
    Claude's suggestion request forks at the first message; writing it into
    the conversation slot deleted the Ferrari snapshots (2026-10-21).
    """
    side = _side_stem(fp)
    if saved_stem == side or saved_stem.startswith(f"{side}."):
        return side
    if keep == 0 and _saved_ids(cache_dir, fp):
        return side
    return fp


def _older_checkpoint_stem(fp: str) -> str:
    """The prefix from the turn before `.prev`.

    Claude trims an earlier assistant message, so both the latest snapshot and
    `.prev` stop being a prefix. The one from before that message still is.
    Nemotron-H cannot rewind a Mamba state, so this file has to stay on disk.
    """
    return f"{fp}.prev2"


def _base_stem(fp: str) -> str:
    """Snapshot at the boundary before the last message.

    Claude Code's auto-mode classifier sends the same system prompt and
    instructions with a transcript that grows inside the last message, so the
    full snapshot never matches again. llama restores a checkpoint there; the
    agent saves it as a shared-prefix slot file.
    """
    return f"{fp}.base"


def _move_cache_stem(cache_dir: Path, src: str, dst: str) -> None:
    if src == dst:
        return
    _drop_cache_file(cache_dir, f"{dst}.json")
    for suffix in (".json", ".safetensors"):
        src_path = cache_dir / f"{src}{suffix}"
        if src_path.exists():
            src_path.replace(cache_dir / f"{dst}{suffix}")


def _keep_prefix_checkpoint(cache_dir: Path, fp: str, new_ids: list[int]) -> None:
    """Keep older KV snapshots that are still a prefix of the one we are about to write.

    Appending to the last user message moves the turn closer, so the newest
    snapshot stops matching. The snapshot from before that message still does.
    A later turn can also rewrite an earlier assistant message. That forks both
    the newest snapshot and `.prev`, and the one before `.prev` still matches.
    A rotated sliding window cannot cut the tail off, so the older file stays.
    """
    current = _saved_ids(cache_dir, fp)
    prev_stem = _checkpoint_stem(fp, True)
    older_stem = _older_checkpoint_stem(fp)
    prev = _saved_ids(cache_dir, prev_stem)
    older = _saved_ids(cache_dir, older_stem)
    current_fits = reusable_cache_prefix(current, new_ids) == len(current) if current else False
    prev_fits = reusable_cache_prefix(prev, new_ids) == len(prev) if prev else False
    older_fits = reusable_cache_prefix(older, new_ids) == len(older) if older else False
    if current_fits:
        # A longer older prefix has to stay. Shifting a shorter `.prev` onto it
        # would delete the only snapshot a later trim can still use.
        if prev_fits and (not older_fits or len(prev) >= len(older)):
            _move_cache_stem(cache_dir, prev_stem, older_stem)
        else:
            if not older_fits:
                _drop_cache_file(cache_dir, f"{older_stem}.json")
            _drop_cache_file(cache_dir, f"{prev_stem}.json")
        _move_cache_stem(cache_dir, fp, prev_stem)
        return
    if not prev_fits:
        _drop_cache_file(cache_dir, f"{prev_stem}.json")
    if not older_fits:
        _drop_cache_file(cache_dir, f"{older_stem}.json")


def _saved_ids(cache_dir: Path, fp: str) -> list[int]:
    # A hit requires the KV file and the token ids that are in it.
    if not (cache_dir / f"{fp}.safetensors").exists():
        return []
    meta = cache_dir / f"{fp}.json"
    if not meta.exists():
        return []
    try:
        data = json.loads(meta.read_text())
    except json.JSONDecodeError:
        return []
    ids = data.get("ids")
    if not isinstance(ids, list) or not ids:
        return []
    if int(data.get("tokens") or 0) != len(ids):
        return []
    if any(not isinstance(item, int) for item in ids):
        return []
    return ids


def _cache_bytes(cache_dir: Path, fp: str) -> int:
    path = cache_dir / f"{fp}.safetensors"
    if not path.exists():
        return 0
    return path.stat().st_size


# Temporary name of a snapshot being written (mlx appends ".safetensors" to any other name).
PARTIAL_WRITE_SUFFIX = ".partial.safetensors"


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as err:
        _log(f"mlx cache: could not remove {path.name} ({err!r})")


# Another server may share the cache folder; its write in progress is never older than this.
STALE_PARTIAL_SECONDS = 30 * 60


def _drop_partial_writes(cache_dir: Path, own_fp: str | None = None, now: float | None = None) -> int:
    """Remove temporary files an interrupted write left behind.

    This process's own partials for `own_fp` go at once (its model thread is the only writer of
    that fingerprint). Another fingerprint's partial goes only when stale, so a second server that
    shares the folder never loses a write in progress.
    """
    dropped = 0
    now = time.time() if now is None else now
    for pattern in (f"*{PARTIAL_WRITE_SUFFIX}", "*.json.partial"):
        for path in cache_dir.glob(pattern):
            mine = own_fp is not None and path.name.startswith(f"{own_fp}.")
            if not mine:
                try:
                    if now - path.stat().st_mtime < STALE_PARTIAL_SECONDS:
                        continue
                except FileNotFoundError:
                    continue
            _unlink_quiet(path)
            dropped += 1
    return dropped


def _drop_cache_file(cache_dir: Path, name: str) -> None:
    stem = name[: -len(".json")] if name.endswith(".json") else name
    for suffix in (".json", ".safetensors"):
        _unlink_quiet(cache_dir / f"{stem}{suffix}")


def _cache_entries(cache_dir: Path, skip: set[str]) -> list[tuple[str, str, int, float]]:
    """(json name, fingerprint root, bytes on disk, last used) for every snapshot in the directory.

    Last used is the json mtime: a write sets it and a restore touches it (`_touch_cache_stem`).
    """
    rows = []
    for meta in cache_dir.glob("*.json"):
        if meta.name in skip:
            continue
        stem = meta.name[: -len(".json")]
        weights = cache_dir / f"{stem}.safetensors"
        try:
            st = meta.stat()
            size = st.st_size + (weights.stat().st_size if weights.exists() else 0)
        except OSError:
            continue
        rows.append((meta.name, _family_root(stem), size, st.st_mtime))
    return rows


def _enforce_disk_budget(
    cache_dir: Path,
    fp: str,
    max_bytes: int,
    incoming: int,
    keep: set[str],
    replaces_own: bool = True,
) -> int:
    """Evict snapshots until the directory plus `incoming` fits `max_bytes`. Returns files dropped.

    With `replaces_own`, `fp`'s own current file is left out of the total when `incoming`
    replaces it. An atomic write keeps both until the rename, so `_write_cache` counts both.
    """
    if max_bytes <= 0 or not cache_dir.exists():
        return 0
    keep_names = {f"{stem}.json" for stem in keep} | {f"{fp}.json"}
    skip = {f"{fp}.json"} if incoming > 0 and replaces_own else set()
    entries = _cache_entries(cache_dir, skip)
    drop = plan_disk_cache_evictions(entries, _family_root(fp), keep_names, max_bytes, incoming)
    for name in drop:
        _drop_cache_file(cache_dir, name)
        RAM.pop(name[: -len(".json")], None)
    if drop:
        _log(f"mlx disk cache evicted {len(drop)} snapshots for budget {max_bytes / 2**20:.0f} MiB")
    return len(drop)


def _disk_free_bytes(cache_dir: Path) -> int:
    return int(shutil.disk_usage(str(cache_dir)).free)


def _touch_cache_stem(cache_dir: Path, stem: str) -> None:
    """Record a restore as use, so the disk budget evicts the least recently used conversation."""
    meta = cache_dir / f"{stem}.json"
    try:
        if meta.exists():
            os.utime(meta, None)
    except OSError:
        pass


def _write_cache(
    cache_dir: Path,
    fp: str,
    ids: list[int],
    cache_obj: Any,
    max_bytes: int,
    free_floor: int = 0,
    incoming: int = 0,
    keep: set[str] | None = None,
) -> int | None:
    """Write the KV file, then the ids that match it. None means the KV was not saved.

    `max_bytes` is the on-disk budget across fingerprints, `free_floor` the free space a
    write must leave. A write that would break the floor is skipped: the previous files stay
    a consistent pair (or none), so a later turn only loses reuse.
    """
    if cache_obj is None or not ids:
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    keep = set(keep or ()) | {fp}
    _drop_partial_writes(cache_dir, own_fp=fp)
    # The write is atomic (temporary file, then rename), so until the rename the previous
    # snapshot of `fp` and the new one are both on disk: the budget and the free-disk floor
    # count both.
    _enforce_disk_budget(cache_dir, fp, max_bytes, incoming, keep, replaces_own=False)
    if free_floor > 0:
        try:
            free = _disk_free_bytes(cache_dir)
        except OSError as err:
            _log(f"mlx cache not written: free disk unknown ({err!r})")
            return None
        if not disk_write_allowed(free, incoming, free_floor):
            _log(
                f"mlx cache not written: {fp[:17]} needs {incoming / 2**20:.0f} MiB, "
                f"{free / 2**30:.1f} GiB free, floor {free_floor / 2**30:.1f} GiB"
            )
            return None
    partial = cache_dir / f"{fp}{PARTIAL_WRITE_SUFFIX}"
    try:
        from mlx_lm.models.cache import save_prompt_cache

        save_prompt_cache(str(partial), cache_obj)
    except Exception as err:
        _log(f"mlx cache save failed: {err!r}")
        # The previous pair (KV and ids) is untouched and still consistent.
        _unlink_quiet(partial)
        return None
    # The old ids must never pair with the new KV: drop them first, then swap the KV in.
    # A crash in between leaves a KV file without ids, which is never restored.
    _unlink_quiet(cache_dir / f"{fp}.json")
    os.replace(partial, cache_dir / f"{fp}.safetensors")
    meta_tmp = cache_dir / f"{fp}.json.partial"
    meta_tmp.write_text(json.dumps({"fingerprint": fp, "tokens": len(ids), "ids": ids}))
    os.replace(meta_tmp, cache_dir / f"{fp}.json")
    protected = _protected_cache_names(fp)
    entries = [
        (p.name, p.stat().st_mtime) for p in cache_dir.glob("*.json") if p.name not in protected
    ]
    for name in prune_cache_names(entries, f"{fp}.json", 8):
        _drop_cache_file(cache_dir, name)
        RAM.pop(name[: -len(".json")], None)
    # The estimate can differ from the file: check the bound again with the real size.
    _enforce_disk_budget(cache_dir, fp, max_bytes, 0, keep)
    return _cache_bytes(cache_dir, fp)


def _load_disk_cache(cache_dir: Path, fp: str):
    weights = cache_dir / f"{fp}.safetensors"
    if not weights.exists():
        return None
    try:
        from mlx_lm.models.cache import load_prompt_cache

        # mlx-lm returns the cache list. Metadata is a second value only when
        # return_metadata=True. Unpacking the list drops the snapshot.
        return load_prompt_cache(str(weights))
    except Exception as err:
        _log(f"mlx cache load failed: {err!r}")
        return None


def _stops(body: dict[str, Any]) -> list[str]:
    raw = body.get("stop") or []
    if isinstance(raw, str):
        return [raw]
    return [s for s in raw if isinstance(s, str) and s]


_PIECES: dict[tuple[int, tuple[str, ...] | None], list[tuple[int, str]]] = {}
_PIECE_INDEX: dict[int, dict[str, list[tuple[int, str, bool]]]] = {}
_KEY_CANDIDATES: dict[int, list[tuple[int, str, bool]]] = {}
_IDENT_AFTER_WS = re.compile(r"[ \t\n]*[A-Za-z_][A-Za-z0-9_]*")
_IDENT_CONT = re.compile(r"[A-Za-z0-9_]+")
# A piece that can be legal at a key frontier: blanks, name characters, then
# nothing, or a colon or close brace and anything after. `ing.` cannot be.
_KEY_PIECE = re.compile(r"[ \t\n]*[A-Za-z0-9_]*[ \t\n]*(?:[:}][\s\S]*)?")


def _gemma_piece_ids(tokenizer, marks: tuple[str, ...] | None) -> list[tuple[int, str]]:
    """Decoded vocabulary, once per process. Decoding 262k ids takes seconds."""
    key = (id(tokenizer), marks)
    found = _PIECES.get(key)
    if found is None:
        found = _decode_vocab(tokenizer, marks)
        _PIECES[key] = found
    return found


def _piece_index(tokenizer) -> dict[str, list[tuple[int, str, bool]]]:
    """Pieces grouped by first non-blank character. The flag is leading blank."""
    found = _PIECE_INDEX.get(id(tokenizer))
    if found is not None:
        return found
    by_first: dict[str, list[tuple[int, str, bool]]] = {}
    candidates: list[tuple[int, str, bool]] = []
    for tid, piece in _gemma_piece_ids(tokenizer, None):
        stripped = piece.lstrip(" \t\n")
        first = stripped[0] if stripped else ""
        blank = len(stripped) != len(piece)
        by_first.setdefault(first, []).append((tid, piece, blank))
        if _KEY_PIECE.fullmatch(piece) and not _IDENT_AFTER_WS.fullmatch(piece):
            candidates.append((tid, piece, blank))
    _PIECE_INDEX[id(tokenizer)] = by_first
    _KEY_CANDIDATES[id(tokenizer)] = candidates
    return by_first


def _legal_piece_ids(tokenizer, rest: str, lits: list[str], constraint) -> set[int]:
    """Token ids that keep the open call a prefix of a legal call.

    Every legal next character is the first character of a literal, so only
    those buckets are parsed. A name piece at a key is legal without parsing,
    and only pieces shaped like a key need the parser there. The parser sees a
    compacted call, so a long argument before this point costs nothing.
    Blank-led pieces are legal only where the grammar skips blanks.
    """
    names = constraint.tool_names
    req = constraint.required_by_tool
    strs = constraint.string_keys_by_tool
    keys = constraint.keys_by_tool
    stub = compact_gemma_rest(rest, names, strs)
    firsts = {lit[0] for lit in lits if lit}
    blank_ok = gemma_call_is_prefix(stub + " ", names, req, strs, keys)
    # With schema names at the key, every piece is parsed like any other
    # literal position; the free-identifier shortcut is for tools without
    # `properties`.
    named_keys = bool(_strings_for_tool(stub, names, keys))
    key_start = not named_keys and "a" in lits and ":" not in lits
    key_cont = not named_keys and "a" in lits and ":" in lits
    good: set[int] = set()
    index = _piece_index(tokenizer)
    if key_start or key_cont:
        for first, bucket in index.items():
            if first == "":
                if blank_ok:
                    good.update(tid for tid, _piece, _blank in bucket)
                continue
            if first not in firsts:
                continue
            for tid, piece, blank in bucket:
                if blank and not blank_ok:
                    continue
                if key_start and _IDENT_AFTER_WS.fullmatch(piece):
                    good.add(tid)
                elif key_cont and not blank and _IDENT_CONT.fullmatch(piece):
                    good.add(tid)
        for tid, piece, blank in _KEY_CANDIDATES.get(id(tokenizer), []):
            if blank and not blank_ok:
                continue
            if tid not in good and gemma_call_is_prefix(stub + piece, names, req, strs, keys):
                good.add(tid)
        return good
    for first, bucket in index.items():
        if first == "":
            if blank_ok:
                good.update(tid for tid, _piece, _blank in bucket)
            continue
        if first not in firsts:
            continue
        for tid, piece, blank in bucket:
            if blank and not blank_ok:
                continue
            if gemma_call_is_prefix(stub + piece, names, req, strs, keys):
                good.add(tid)
    return good


def _strings_for_tool(stub: str, names: list[str], table: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The table row for the tool named in an open call, or empty."""
    if not table or not stub.startswith("call:"):
        return ()
    body = stub[len("call:") :]
    completed = [name for name in names if body.startswith(name)]
    if not completed:
        return ()
    return table.get(max(completed, key=len)) or ()


def _decode_vocab(tokenizer, marks: tuple[str, ...] | None) -> list[tuple[int, str]]:
    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab = get_vocab() if callable(get_vocab) else None
    if not isinstance(vocab, dict):
        return []
    decode = getattr(tokenizer, "decode", None)
    pieces: list[tuple[int, str]] = []
    for tok, idx in vocab.items():
        if not isinstance(tok, str):
            continue
        if marks is not None and not any(mark in tok for mark in marks):
            continue
        piece = tok
        if callable(decode):
            try:
                piece = decode([int(idx)], skip_special_tokens=False)
            except TypeError:
                piece = decode([int(idx)])
            except Exception:
                piece = tok
        if isinstance(piece, str) and piece:
            pieces.append((int(idx), piece))
    return pieces


def _id_flags(n: int, ids, extra: int | None = None):
    """Boolean vocabulary mask with `ids` set. Built by scatter, not a Python list per token."""
    import mlx.core as mx

    picked = [int(t) for t in ids if 0 <= int(t) < n]
    if extra is not None and 0 <= int(extra) < n:
        picked.append(int(extra))
    flags = mx.zeros((n,), dtype=mx.bool_)
    if picked:
        flags[mx.array(picked, dtype=mx.int32)] = True
    return flags, bool(picked)


def _eog_ids(tokenizer) -> list[int]:
    """Every id that ends generation. Gemma 4 lists <eos>, <turn|> and
    <|tool_response|> in generation_config and mlx-lm stops on any of them.
    llama blocks all EOG tokens while its grammar cannot accept."""
    ids: set[int] = set()
    for value in getattr(tokenizer, "eos_token_ids", None) or []:
        parsed = _as_int(value)
        if parsed is not None:
            ids.add(parsed)
    single = _as_int(getattr(tokenizer, "eos_token_id", None))
    if single is not None:
        ids.add(single)
    return sorted(ids)


def _mask_token_ids(logits, index, blocked, bad_ids: list[int], eos_ids: list[int]):
    import mlx.core as mx

    flags, any_set = _id_flags(int(logits.shape[-1]), list(bad_ids) + list(eos_ids))
    if not any_set:
        return logits
    return mx.where(flags, blocked, logits)


def _keep_token_ids(logits, blocked, good_ids: set[int], eos_ids: list[int]):
    import mlx.core as mx

    n = int(logits.shape[-1])
    flags, _any = _id_flags(n, good_ids - set(eos_ids))
    return mx.where(flags, logits, blocked)


def _encode_no_bos(tokenizer, text: str) -> list[int]:
    ids = _encode(tokenizer, text)
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None and ids and ids[0] == int(bos):
        ids = ids[1:]
    return ids


def _dry_processor(tokenizer, body: dict[str, Any]):
    """llama's DRY sampler for the request's dry_* fields. None when off."""
    import mlx.core as mx

    settings = dry_settings(body)
    if settings is None:
        return None
    breakers: list[str] = settings["breakers"]
    breaker_memo: dict[int, bool] = {}

    def is_breaker(tok: int) -> bool:
        hit = breaker_memo.get(tok)
        if hit is None:
            text = _decode_ids(tokenizer, [tok])
            hit = any(b in text for b in breakers)
            breaker_memo[tok] = hit
        return hit

    last_n = int(settings["last_n"])

    def processor(tokens, logits):
        n = _token_count(tokens)
        if n < 2:
            return logits
        start = 0 if last_n < 0 else max(0, n - last_n)
        _n, window = _flat_token_ids(tokens, start)
        penalties = dry_penalties(
            window,
            is_breaker,
            settings["multiplier"],
            settings["base"],
            settings["allowed_length"],
        )
        if not penalties:
            return logits
        vocab = int(logits.shape[-1])
        ids = [tid for tid in penalties if 0 <= tid < vocab]
        if not ids:
            return logits
        shift = mx.zeros((vocab,), dtype=logits.dtype)
        shift[mx.array(ids, dtype=mx.int32)] = mx.array(
            [penalties[tid] for tid in ids], dtype=logits.dtype
        )
        return logits - shift

    return processor


def _budget_processor(tokenizer, body: dict[str, Any], prompt: str):
    """llama's reasoning budget. None when the request carries no budget.

    llama counts tokens inside the thought and, at the budget, forces the
    message and the end tag. MLX took the same fields and ignored them, so a
    thought that looped ran to max_tokens.
    """
    import mlx.core as mx

    start = body.get("reasoning_budget_start_tag")
    end = body.get("reasoning_budget_end_tag")
    budget = body.get("reasoning_budget_tokens")
    if not isinstance(start, str) or not start or not isinstance(end, str) or not end:
        return None
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        return None
    message = body.get("reasoning_budget_message")
    forced = _encode_no_bos(tokenizer, message if isinstance(message, str) else "")
    forced += _encode_no_bos(tokenizer, end)
    if not forced:
        return None
    opened = prompt.rstrip("\n").endswith(start)
    state = ReasoningBudget(start, end, budget, len(forced), opened)
    prompt_len = [-1]

    def processor(tokens, logits):
        n = _token_count(tokens)
        if prompt_len[0] < 0:
            prompt_len[0] = n
        n_gen = n - prompt_len[0]
        pos = state.forced_position(n_gen, _generated_text(tokenizer, tokens, prompt_len[0]))
        if pos is None:
            return logits
        # llama returns the forced id before the grammar samples. A grammar
        # mask already applied to `logits` must not leave every id at -1e9.
        index = mx.arange(logits.shape[-1])
        return mx.where(index == int(forced[pos]), mx.zeros_like(logits), mx.full(logits.shape, -1e9))

    return processor


_TEXT_MEMO: dict[str, Any] = {"key": None, "text": ""}


def _generated_text(tokenizer, tokens, prompt_len: int) -> str:
    """Decoded text of the sampled ids. One decode per step, shared by the processors."""
    n = _token_count(tokens)
    if n <= prompt_len:
        return ""
    last = None
    if hasattr(tokens, "reshape"):
        try:
            last = int(tokens.reshape(-1)[-1].item())
        except (TypeError, ValueError, AttributeError):
            last = None
    key = (id(tokenizer), prompt_len, n, last)
    if last is not None and _TEXT_MEMO["key"] == key:
        return _TEXT_MEMO["text"]
    _n, gen = _flat_token_ids(tokens, prompt_len)
    text = _decode_ids(tokenizer, gen)
    _TEXT_MEMO["key"] = key
    _TEXT_MEMO["text"] = text
    return text


def _flat_token_ids(tokens, start: int) -> tuple[int, list[int]]:
    """Full length, and the ids at `start` and after.

    The prompt is the first processor call. Later calls append sampled ids.
    Decoding the whole prompt on every token rereads tens of thousands of ids.
    """
    if tokens is None:
        return 0, []
    if hasattr(tokens, "reshape") and hasattr(tokens, "shape"):
        flat = tokens.reshape(-1)
        n = int(flat.shape[0])
        if start < 0 or start >= n:
            return n, []
        piece = flat[start:]
        return n, [int(x) for x in piece.tolist()]
    raw = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
    ids: list[int] = []
    for item in raw:
        if isinstance(item, (list, tuple)):
            ids.extend(int(x) for x in item)
        else:
            ids.append(int(item))
    if start < 0 or start >= len(ids):
        return len(ids), []
    return len(ids), ids[start:]


def _decode_ids(tokenizer, ids: list[int]) -> str:
    if not ids:
        return ""
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return ""
    try:
        text = decode(ids, skip_special_tokens=False)
    except TypeError:
        text = decode(ids)
    return text if isinstance(text, str) else ""


def _token_count(tokens) -> int:
    if tokens is None:
        return 0
    shape = getattr(tokens, "shape", None)
    if shape is not None:
        n = 1
        for dim in shape:
            n *= int(dim)
        return n
    raw = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
    total = 0
    for item in raw:
        total += len(item) if isinstance(item, (list, tuple)) else 1
    return total


def _constraint_text(tokenizer, tokens, prompt_len: list[int]) -> str:
    """Text of the tokens already sampled, including the one not yet yielded.

    mlx-lm samples token N+1 before it yields token N. The yield is what used
    to update the visible string, so the grammar was one token behind: the
    opener was still unseen, `call` was forced again, and the reply was
    `<|tool_call>callcall:`.
    """
    n = _token_count(tokens)
    if prompt_len[0] < 0:
        prompt_len[0] = n
        return ""
    return _generated_text(tokenizer, tokens, prompt_len[0])


def _thought_close(prompt: str, body: dict[str, Any]) -> str | None:
    """Closer for a thought this prompt already opened. None if it is not open."""
    start = body.get("reasoning_budget_start_tag")
    end = body.get("reasoning_budget_end_tag")
    if not isinstance(start, str) or not start or not isinstance(end, str) or not end:
        return None
    if not prompt.rstrip("\n").endswith(start):
        return None
    return end


def _constraint_processor(tokenizer, constraint, thought_close: str | None = None):
    import mlx.core as mx

    eos_ids = _eog_ids(tokenizer)
    open_pieces: dict[str, list[tuple[int, str]]] = {}
    prompt_len = [-1]

    def only_eos(logits, blocked):
        flags, _any = _id_flags(int(logits.shape[-1]), eos_ids)
        return mx.where(flags, logits, blocked)

    def no_eos(logits, blocked):
        flags, _any = _id_flags(int(logits.shape[-1]), eos_ids)
        return mx.where(flags, blocked, logits)

    def processor(tokens, logits):
        text = _constraint_text(tokenizer, tokens, prompt_len)
        options = allowed_continuations(text, constraint)
        # The prompt opened the thought. Ending before its closer leaves the
        # whole reply inside that channel, which is the 8k-token loop.
        thought_open = bool(thought_close) and thought_close not in text
        # A non-thought channel shares that closer. Forcing it here would end
        # the thought. Outside a thought, the channel has to close or the rest
        # of the generation is hidden and the client sees silence.
        closer = None if thought_open else foreign_channel_closer(text)
        if closer:
            options = [closer]
        elif options is None and not thought_open:
            # tool_choice required: llama's grammar is `thought? <|tool_call>...`.
            options = gemma_required_opening(text, constraint, bool(thought_close))
        index = mx.arange(logits.shape[-1])
        blocked = mx.full(logits.shape, -1e9)
        rest = None
        if constraint.kind == "gemma_tool":
            rest = unclosed_gemma_call(text, constraint.tool_names)
        if options is None and constraint.kind == "gemma_tool":
            # Only a quoted value is open-ended. A key is a name plus ":", so it
            # stays on the literal list above and cannot become `{"command"`.
            if rest is not None and gemma_open_class(rest, constraint.tool_names, constraint.required_by_tool, constraint.string_keys_by_tool) == "string":
                if "string" not in open_pieces:
                    open_pieces["string"] = _gemma_piece_ids(tokenizer, ('<|"|>',))
                stub = compact_gemma_rest(rest, constraint.tool_names, constraint.string_keys_by_tool)
                bad = [
                    token_id
                    for token_id, piece in open_pieces["string"]
                    if not gemma_call_is_prefix(
                        stub + piece,
                        constraint.tool_names,
                        constraint.required_by_tool,
                        constraint.string_keys_by_tool,
                        constraint.keys_by_tool,
                    )
                ]
                return _mask_token_ids(logits, index, blocked, bad, eos_ids)
        if options is not None and constraint.kind == "gemma_tool" and not closer:
            # A piece is legal when the call is still a prefix after it.
            # `call` then `:` stays `call:`. A second `call` is `callcall:`.
            if len(options) == 0 and eos_ids and not thought_open:
                return only_eos(logits, blocked)
            if rest is not None and _piece_index(tokenizer):
                good = _legal_piece_ids(tokenizer, rest, options, constraint)
                return _keep_token_ids(logits, blocked, good, eos_ids)
        if options is not None:
            ids: list[int] = []
            if len(options) == 0 and eos_ids and not thought_open:
                ids = list(eos_ids)
            for opt in options:
                if text:
                    nxt = next_token_id(
                        list(tokenizer.encode(text)),
                        list(tokenizer.encode(text + opt)),
                    )
                else:
                    whole = list(tokenizer.encode(opt))
                    bos = getattr(tokenizer, "bos_token_id", None)
                    if bos is not None and whole and int(whole[0]) == int(bos):
                        whole = whole[1:]
                    nxt = int(whole[0]) if whole else None
                if nxt is not None:
                    ids.append(int(nxt))
            if ids:
                keep = index == ids[0]
                for token_id in ids[1:]:
                    keep = mx.logical_or(keep, index == token_id)
                return mx.where(keep, logits, blocked)
        if eos_ids and (thought_open or not eos_allowed(text, constraint)):
            return no_eos(logits, blocked)
        return logits

    return processor


def _cache_offset(cache_obj) -> int | None:
    """How many tokens the cache has seen.

    Gemma mixes full layers and sliding layers. The token count is the largest
    offset. A sliding layer can report a smaller number once its window is full.
    """
    if not cache_obj:
        return None
    best: int | None = None
    for layer in cache_obj:
        off = _as_int(getattr(layer, "offset", None))
        if off is None:
            continue
        if best is None or off > best:
            best = off
    return best


def _token_id(token: Any) -> int | None:
    if isinstance(token, int):
        return token
    item = getattr(token, "item", None)
    if callable(item):
        try:
            return int(item())
        except (TypeError, ValueError):
            return None
    try:
        return int(token)
    except (TypeError, ValueError):
        return None


def _load_saved(cache_dir: Path, fp: str, use_cache: bool, prompt: list[int]):
    """Longest snapshot that is still a prefix of this prompt."""
    if not use_cache:
        return None, [], fp
    options: list[tuple[list[int], str, Any | None]] = []
    side = _side_stem(fp)
    stems = (
        fp,
        _base_stem(fp),
        _checkpoint_stem(fp, True),
        _older_checkpoint_stem(fp),
        side,
        _base_stem(side),
        _checkpoint_stem(side, True),
        _older_checkpoint_stem(side),
    )
    for stem in stems:
        if stem not in RAM:
            continue
        row = RAM[stem]
        ids = row[3] if len(row) > 3 and isinstance(row[3], list) else []
        ids = [int(x) for x in ids]
        if ids and _cache_offset(row[1]) == len(ids):
            options.append((ids, stem, row[1]))
        else:
            _log(
                f"mlx cache ram entry dropped: {stem[:17]} offset {_cache_offset(row[1])}, "
                f"tokens {len(ids)}"
            )
            RAM.pop(stem, None)
    for stem in stems:
        ids = _saved_ids(cache_dir, stem)
        if ids and not any(ids == have for have, _, _ in options):
            options.append((ids, stem, None))
    choice = best_saved_prefix([ids for ids, _, _ in options], prompt)
    if choice < 0:
        sizes = [
            (len(ids), f"{'ram' if loaded is not None else 'disk'} {stem[len(fp) + 1 :] or 'full'}")
            for ids, stem, loaded in options
        ]
        _log(
            f"mlx cache miss: fp {fp[:12]} prompt {len(prompt)} tokens, "
            f"snapshots {sizes}, ram keys {[k[:12] for k in RAM]}"
        )
        return None, [], fp
    ids, stem, loaded = options[choice]
    if loaded is not None and stem in RAM:
        RAM[stem] = RAM.pop(stem)  # a hit is recent use
    _touch_cache_stem(cache_dir, stem)
    if loaded is None:
        loaded = _load_disk_cache(cache_dir, stem)
    if loaded is None or _cache_offset(loaded) != len(ids):
        _log(f"mlx cache file unusable: {stem[:12]} offset {_cache_offset(loaded)}, tokens {len(ids)}")
        return None, [], fp
    return loaded, ids, stem


def _note_progress(processed: int, total: int, cached: int, write) -> None:
    STATE["processed"] = processed
    STATE["total"] = total
    write(prompt_progress_sse(total, processed, cached))
    if STATE["cancel"]:
        raise Cancelled()


def _trim_to_prompt(cache_obj, prompt_len: int) -> None:
    """Drop generated tokens so a saved cache is only the prompt prefix."""
    after = _cache_offset(cache_obj)
    if after is None:
        return
    extra = after - prompt_len
    if extra > 0:
        from mlx_lm.models.cache import trim_prompt_cache

        trim_prompt_cache(cache_obj, extra)


def _prefill_prefix(model, tokens: list[int], cache_obj, progress, keep: int) -> Any:
    """Fill the prompt cache and drop the token generate_step samples at max_tokens 0."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    cache_obj = _ensure_cache(model, cache_obj)
    for _token in generate_step(
        mx.array(tokens),
        model,
        max_tokens=0,
        prompt_cache=cache_obj,
        prompt_progress_callback=progress,
    ):
        if STATE["cancel"]:
            raise Cancelled()
    _trim_to_prompt(cache_obj, keep + len(tokens))
    return cache_obj


def _stream_tokens(
    model,
    tokenizer,
    tokens: list[int],
    body: dict[str, Any],
    cache_obj,
    constraint,
    progress,
    generated: list[int],
    thought_close: str | None = None,
    prompt: str = "",
):
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    max_tokens = int(body.get("max_tokens") or 256)
    temp = body.get("temperature")
    # llama.cpp common defaults: top_k 40, top_p 0.95, min_p 0.05, temp 0.8,
    # penalty_last_n 64. Sampling the whole vocabulary is what let `-e` and
    # `true` land in a command string.
    sampler_kwargs: dict[str, Any] = {"top_k": 40, "top_p": 0.95, "min_p": 0.05}
    for key in ("top_p", "min_p"):
        if isinstance(body.get(key), (int, float)) and not isinstance(body.get(key), bool):
            sampler_kwargs[key] = float(body[key])
    if isinstance(body.get("top_k"), int) and not isinstance(body.get("top_k"), bool):
        sampler_kwargs["top_k"] = int(body["top_k"])
    sampler = make_sampler(
        temp if isinstance(temp, (int, float)) and not isinstance(temp, bool) else 0.8,
        **sampler_kwargs,
    )
    penalty = _repetition(body)
    processors = (
        list(
            make_logits_processors(repetition_penalty=penalty, repetition_context_size=64)
            or []
        )
        if penalty
        else []
    )
    dry = _dry_processor(tokenizer, body)
    if dry is not None:
        processors.append(dry)
    if constraint.kind in ("tool", "severity", "json", "gemma_tool"):
        processors.append(_constraint_processor(tokenizer, constraint, thought_close))
    budget = _budget_processor(tokenizer, body, prompt)
    if budget is not None:
        processors.append(budget)
    _TEXT_MEMO["key"] = None
    produced = ""
    for gen in stream_generate(
        model,
        tokenizer,
        tokens,
        max_tokens=max_tokens,
        sampler=sampler,
        logits_processors=processors or None,
        prompt_cache=cache_obj,
        prompt_progress_callback=progress,
        prefill_step_size=512,
    ):
        if STATE["cancel"]:
            break
        tid = _token_id(getattr(gen, "token", None))
        if tid is not None:
            generated.append(tid)
        repeated = repeated_token_tail(generated)
        piece = getattr(gen, "text", None)
        if piece is None and isinstance(gen, str):
            piece = gen
        if not piece and not repeated:
            continue
        if piece:
            produced += piece
        visible, hit = cut_at_stop(produced, _stops(body))
        if piece:
            yield piece, visible, hit or repeated
        if repeated and not hit:
            _log(f"mlx repetition stop: {len(generated)} generated tokens")
        if hit or repeated:
            break


def _named_tool_body(body: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """llama's handling of an object tool_choice: keep only that function, then required."""
    choice = body.get("tool_choice")
    if not isinstance(choice, dict):
        return body, None
    name = named_tool(body) or (choice.get("name") if isinstance(choice.get("name"), str) else None)
    if not name:
        return None, "tool_choice object is missing a function name"
    tools = body.get("tools")
    if not isinstance(tools, list):
        return None, "tool_choice function requires tools"
    kept = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and fn.get("name") == name:
            kept.append(tool)
    if not kept:
        return None, f"tool_choice function is not in tools: {name}"
    return {**body, "tools": kept, "tool_choice": "required"}, None


def _base_prefix_tokens(tokenizer, messages, tools, body: dict[str, Any]) -> list[int]:
    """Tokens of every message but the last. This is a cache snapshot, not the prompt.

    A template may refuse a render that has no user turn (Qwen3.8 does). That
    prefix is then skipped. The full prompt is rendered separately and still runs.
    """
    if len(messages) < 2:
        return []
    try:
        rendered = _apply_template(tokenizer, messages[:-1], tools, body, generation=False)
    except Exception as exc:
        if type(exc).__name__ not in ("TemplateError", "TemplateSyntaxError"):
            raise
        return []
    return _encode(tokenizer, rendered)


def _handle_chat(body: dict[str, Any], args, model, tokenizer, write) -> tuple[int, dict[str, Any] | None]:
    model_id = str(body.get("model") or args.model_id)
    named, bad_choice = _named_tool_body(body)
    if named is None:
        return 400, {"error": {"message": bad_choice, "type": "invalid_request_error"}}
    body = named
    messages = body.get("messages") or []
    tools = body.get("tools") if isinstance(body.get("tools"), list) else None
    template = getattr(tokenizer, "chat_template", "") or ""
    prompt = _apply_template(tokenizer, messages, tools, body)
    prompt_tokens = _encode(tokenizer, prompt)
    stable_tokens = _encode(
        tokenizer,
        _apply_template(tokenizer, messages, tools, body, generation=False),
    )
    base_tokens = _base_prefix_tokens(tokenizer, messages, tools, body)
    n_ctx = int(args.ctx)
    raw_max = body.get("max_tokens")
    warm_only = raw_max == 0
    max_tokens = 0 if warm_only or not isinstance(raw_max, int) else raw_max
    if not warm_only and not isinstance(raw_max, int):
        max_tokens = 256
    # llama rejects only a prompt that fills the context. A long max_tokens is
    # cut where the context ends and the turn finishes with "length".
    if prompt_over_context(len(prompt_tokens), 0, n_ctx) or len(prompt_tokens) >= n_ctx:
        return 400, context_overflow_body(len(prompt_tokens), n_ctx)
    max_tokens = min(max_tokens, n_ctx - len(prompt_tokens))
    body = {**body, "max_tokens": max_tokens}
    constraint = constraint_from_body(body, template)
    fp = cache_fingerprint(
        args.model_id,
        args.revision,
        template,
        tools,
        str(args.kv_bits),
        _render_kwargs(body),
        engine=_engine_identity(args),
        cache_salt=body.get("cache_salt") if isinstance(body.get("cache_salt"), str) else None,
    )
    STATE["fp"] = fp
    use_cache = body.get("cache_prompt") is not False
    cache_dir = Path(args.cache_dir)
    cache_obj, saved_ids, saved_stem = _load_saved(cache_dir, fp, use_cache, prompt_tokens)
    if cache_obj is not None:
        cloned = _clone_cache(cache_obj)
        if cloned is None:
            cloned = _load_disk_cache(cache_dir, saved_stem)
        cache_obj = cloned
    if cache_obj is None:
        saved_ids = []
    STATE["restored_stem"] = saved_stem if cache_obj is not None else ""
    keep = reusable_cache_prefix(saved_ids, prompt_tokens) if cache_obj is not None else 0
    if keep == 0:
        cache_obj = _ensure_cache(model, None)
    end = reusable_prompt_end(prompt_tokens, stable_tokens)
    # Boundary before the last message. Saved when it is new ground this turn
    # and shorter than the full snapshot, so a prompt that rewrites only its
    # last message still starts from here instead of from zero.
    base_end = reusable_prompt_end(prompt_tokens, base_tokens) if use_cache else 0
    if not (keep < base_end < end):
        base_end = 0
    store = _store_stem(cache_dir, fp, keep, saved_stem) if use_cache else fp
    if store != fp:
        _log(
            f"mlx cache side prompt: conversation kept, saving {store[len(fp):]}"
        )
    _log(
        f"mlx request: fp {fp[:12]} prompt {len(prompt_tokens)} tokens, cache_prompt {use_cache}, "
        f"snapshot {len(saved_ids)} tokens ({saved_stem[len(fp) + 1:] or 'full'}), reuse {keep}, "
        f"save up to {end}, base {base_end}"
    )
    STATE["total"] = len(prompt_tokens)
    STATE["cache"] = keep
    STATE["processed"] = keep
    STATE["processing"] = True
    STATE["cancel"] = False
    completion_id = "cmpl-" + uuid.uuid4().hex[:12]
    call_id = "call_" + completion_id[-6:]

    def progress_from(base: int):
        def progress(processed, _total) -> None:
            _note_progress(base + int(processed), len(prompt_tokens), keep, write)

        return progress

    def prefill_to(stop: int) -> None:
        """Fill [keep, stop). The base snapshot is taken on the way when it falls inside."""
        nonlocal cache_obj
        start = keep
        if base_end and start < base_end <= stop:
            cache_obj = _prefill_prefix(
                model, prompt_tokens[start:base_end], cache_obj, progress_from(start), start
            )
            _persist_prompt_cache(
                cache_dir,
                _base_stem(store),
                prompt_tokens[:base_end],
                cache_obj,
                args,
                rotate=False,
            )
            start = base_end
        if stop > start:
            cache_obj = _prefill_prefix(
                model, prompt_tokens[start:stop], cache_obj, progress_from(start), start
            )

    write(prompt_progress_sse(len(prompt_tokens), keep, keep))
    if max_tokens == 0 and warm_only:
        try:
            prefill_to(len(prompt_tokens))
            if use_cache:
                _persist_prompt_cache(cache_dir, store, prompt_tokens, cache_obj, args)
            write(
                sse_chunk(
                    completion_id,
                    model_id,
                    finish="stop",
                usage=usage_payload(len(prompt_tokens), 0, keep),
                cache_n=keep,
                )
            )
        except Cancelled:
            write(sse_chunk(completion_id, model_id, finish="stop"))
        write("data: [DONE]\n\n")
        STATE["processing"] = False
        return 200, None
    last = ""
    sent_content = 0
    sent_reason = 0
    sent_name = ""
    sent_args = ""
    sent_calls = 0
    stop_hit = None
    generated: list[int] = []
    t_start = time.monotonic()
    t_first: float | None = None
    try:
        gen_from = keep
        # The last token stays with generation. An empty tail makes
        # stream_generate prefill nothing and never sample.
        save_end = end
        if prompt_tokens and save_end >= len(prompt_tokens):
            save_end = len(prompt_tokens) - 1
        if save_end > keep:
            prefill_to(save_end)
            if use_cache:
                _persist_prompt_cache(
                    cache_dir, store, prompt_tokens[:save_end], cache_obj, args
                )
            gen_from = save_end
        gen_tokens = prompt_tokens[gen_from:]
        for _piece, produced, hit in _stream_tokens(
            model,
            tokenizer,
            gen_tokens,
            body,
            cache_obj,
            constraint,
            progress_from(gen_from),
            generated,
            _thought_close(prompt, body),
            prompt,
        ):
            last = produced
            stop_hit = hit or stop_hit
            if t_first is None:
                t_first = time.monotonic()
            # The prompt is fully processed once generation runs. llama's
            # n_prompt_tokens_processed never exceeds n_prompt_tokens; counting
            # generated tokens here inflated the panel's prompt size and
            # understated the cache hit.
            STATE["processed"] = len(prompt_tokens)
            start_tag = body.get("reasoning_budget_start_tag")
            end_tag = body.get("reasoning_budget_end_tag")
            open_tag = start_tag if isinstance(start_tag, str) and start_tag else "<think>"
            close_tag = end_tag if isinstance(end_tag, str) and end_tag else "</think>"
            opened = prompt.rstrip("\n").endswith(open_tag)
            ready, _held_open = text_before_open_prefix(produced, open_tag)
            reasoning, content = split_think(ready, open_tag, close_tag, opened)
            if constraint.kind == "gemma_tool":
                reasoning = visible_without_gemma_calls(
                    reasoning, constraint.tool_names, required=constraint.required_by_tool
                )
                content = visible_without_gemma_calls(
                    content, constraint.tool_names, required=constraint.required_by_tool
                )
            if constraint.kind in ("qwen_xml_tool", "harmony"):
                # Calls are reported once, after they parse (below).
                reasoning, content, _calls = message_parts(
                    produced, constraint, open_tag, close_tag, opened
                )
            if reasoning and len(reasoning) > sent_reason:
                write(sse_chunk(completion_id, model_id, reasoning=reasoning[sent_reason:]))
                sent_reason = len(reasoning)
            if constraint.kind != "tool" and len(content) > sent_content:
                write(sse_chunk(completion_id, model_id, content=content[sent_content:]))
                sent_content = len(content)
            if constraint.kind == "gemma_tool":
                delta = gemma_stream_delta(
                    sent_name, sent_args, produced, constraint.tool_names, constraint.required_by_tool
                )
                if delta:
                    if delta.get("name"):
                        sent_name += delta["name"]
                    if delta.get("arguments"):
                        sent_args += delta["arguments"]
                    write(sse_chunk(completion_id, model_id, tool_call={**delta, "id": call_id}))
            if constraint.kind == "tool":
                delta = tool_stream_delta(sent_name, sent_args, produced, constraint)
                if delta:
                    if delta.get("name"):
                        sent_name += delta["name"]
                    if delta.get("arguments"):
                        sent_args += delta["arguments"]
                    write(sse_chunk(completion_id, model_id, tool_call={**delta, "id": call_id}))
            write(prompt_progress_sse(len(prompt_tokens), STATE["processed"], keep))
        if last:
            start_tag = body.get("reasoning_budget_start_tag")
            end_tag = body.get("reasoning_budget_end_tag")
            open_tag = start_tag if isinstance(start_tag, str) and start_tag else "<think>"
            close_tag = end_tag if isinstance(end_tag, str) and end_tag else "</think>"
            opened = prompt.rstrip("\n").endswith(open_tag)
            ready, held_open = text_before_open_prefix(last, open_tag)
            reasoning, content = split_think(ready + held_open, open_tag, close_tag, opened)
            if constraint.kind == "gemma_tool":
                reasoning = visible_without_gemma_calls(
                    reasoning, constraint.tool_names, final=True, required=constraint.required_by_tool
                )
                content = visible_without_gemma_calls(
                    content, constraint.tool_names, final=True, required=constraint.required_by_tool
                )
            if constraint.kind in ("qwen_xml_tool", "harmony"):
                reasoning, content, _calls = message_parts(
                    last, constraint, open_tag, close_tag, opened, final=True
                )
            if reasoning and len(reasoning) > sent_reason:
                write(sse_chunk(completion_id, model_id, reasoning=reasoning[sent_reason:]))
                sent_reason = len(reasoning)
            if constraint.kind != "tool" and len(content) > sent_content:
                write(sse_chunk(completion_id, model_id, content=content[sent_content:]))
                sent_content = len(content)
            if constraint.kind == "gemma_tool":
                delta = gemma_stream_delta(
                    sent_name, sent_args, last, constraint.tool_names, constraint.required_by_tool
                )
                if delta:
                    if delta.get("name"):
                        sent_name += delta["name"]
                    if delta.get("arguments"):
                        sent_args += delta["arguments"]
                    write(sse_chunk(completion_id, model_id, tool_call={**delta, "id": call_id}))
        call = tool_call_from_text(last, constraint)
        if constraint.kind in ("qwen_xml_tool", "harmony"):
            for index, parsed in enumerate(tool_calls_from_text(last, constraint)):
                write(
                    sse_chunk(
                        completion_id,
                        model_id,
                        tool_call={**parsed, "id": call_id if index == 0 else f"{call_id}_{index}"},
                        tool_index=index,
                    )
                )
            # Sent above; the single-call path below must not send it again.
            sent_name = call.get("name", "") if call else sent_name
            sent_args = call.get("arguments", "") if call else sent_args
        finish = reported_finish(
            finish_reason_for(last, constraint),
            kind=constraint.kind,
            eos_ok=eos_allowed(last, constraint),
            parsed_call=call is not None,
            generated=len(generated),
            max_tokens=max_tokens,
        )
        if call and not sent_name:
            write(
                sse_chunk(
                    completion_id,
                    model_id,
                    tool_call={**call, "id": call_id},
                )
            )
        elif call:
            # Streamed bytes are append-only. Send whatever the parsed call
            # still has beyond them; a divergence cannot be retracted on the
            # wire, so it is logged for the archive.
            final_args = str(call.get("arguments") or "")
            if final_args.startswith(sent_args) and len(final_args) > len(sent_args):
                write(
                    sse_chunk(
                        completion_id,
                        model_id,
                        tool_call={"arguments": final_args[len(sent_args) :], "id": call_id},
                    )
                )
                sent_args = final_args
            elif final_args != sent_args or call.get("name") != sent_name:
                _log(
                    f"mlx stream: tool call diverged from streamed bytes, "
                    f"streamed {sent_name!r} {len(sent_args)} chars, "
                    f"parsed {call.get('name')!r} {len(final_args)} chars"
                )
        t_end = time.monotonic()
        prompt_ms = ((t_first if t_first is not None else t_end) - t_start) * 1000
        predicted_ms = (t_end - t_first) * 1000 if t_first is not None else 0.0
        timings = llama_timings(len(prompt_tokens) - keep, prompt_ms, len(generated), predicted_ms)
        _log(
            f"mlx done: fp {fp[:12]} fresh {len(prompt_tokens) - keep} tokens in {prompt_ms / 1000:.1f}s, "
            f"generated {len(generated)} in {predicted_ms / 1000:.1f}s "
            f"({timings.get('predicted_per_second', 0)} tok/s), finish {finish}"
        )
        write(
            sse_chunk(
                completion_id,
                model_id,
                finish=finish,
                stop_reason=stop_hit,
                usage=usage_payload(len(prompt_tokens), len(generated), keep),
                cache_n=keep,
                timings=timings,
            )
        )
    except Cancelled:
        write(sse_chunk(completion_id, model_id, finish="stop"))
    finally:
        STATE["processing"] = False
    write("data: [DONE]\n\n")
    return 200, None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def handle(self) -> None:
        # One request per connection. A follow-up read after Connection: close
        # raises when the client resets the socket, and that is not a failure.
        self.close_connection = True
        try:
            self.handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            self._json(200, {"status": "ok"})
            return
        if path == "/v1/models":
            self._json(
                200,
                {"data": [{"id": self.server.args.model_id, "object": "model"}]},  # type: ignore[attr-defined]
            )
            return
        if path == "/slots":
            self._json(
                200,
                slots_snapshot(
                    int(STATE["total"]),
                    int(STATE["processed"]),
                    int(STATE["cache"]),
                    bool(STATE["processing"]),
                ),
            )
            return
        self._json(404, {"error": {"message": "not found"}})

    def _drain_body(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        if length > 0:
            self.rfile.read(length)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/v1/chat/completions":
            # A slot-save POST is llama.cpp's API. Leave its body unread and the
            # next request on this connection is parsed as the method line.
            self._drain_body()
            if parsed.path.startswith("/slots/") and "action=cancel" in (parsed.query or ""):
                STATE["cancel"] = True
                self._json(200, {"ok": True})
                return
            self._json(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError:
            self._json(400, {"error": {"message": "invalid json"}})
            return
        # llama queues tasks while its one slot is busy. Claude sends sidecar
        # requests during the main turn; a 429 here surfaced as an API error.
        STATE["lock"].acquire()
        started = False

        def write(text: str) -> None:
            nonlocal started
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                started = True
            self.wfile.write(text.encode())
            self.wfile.flush()

        try:
            status, payload = _on_model_thread(
                lambda: _chat_with_oom_release(
                    body,
                    self.server.args,  # type: ignore[attr-defined]
                    self.server.model,  # type: ignore[attr-defined]
                    self.server.tokenizer,  # type: ignore[attr-defined]
                    write,
                )
            )
        except Exception as exc:  # noqa: BLE001
            import traceback

            trace = traceback.format_exc()
            # The status panel redraws the terminal and covers stderr.
            log = _manthan_state_dir() / "mlx-error.log"
            try:
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a") as fh:
                    fh.write(trace)
                    if not trace.endswith("\n"):
                        fh.write("\n")
            except OSError:
                pass
            traceback.print_exc()
            message = f"MLX generation failed: {exc}"
            if started:
                try:
                    err = json.dumps({"error": {"message": message}})
                    self.wfile.write(f"data: {err}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except Exception:
                    pass
            else:
                self._json(500, {"error": {"message": message}})
            return
        finally:
            STATE["lock"].release()
            _schedule_flush(self.server.args)  # type: ignore[attr-defined]
        if status != 200 and not started:
            self._json(status, payload if isinstance(payload, dict) else {"error": {"message": "mlx error"}})


_ENGINE_IDENTITY: str | None = None


def _engine_identity(args: argparse.Namespace) -> str:
    """mlx and mlx_lm versions plus the loader: part of every snapshot fingerprint."""
    global _ENGINE_IDENTITY
    if _ENGINE_IDENTITY is None:
        try:
            import mlx.core as mx
            from mlx_lm import __version__ as mlx_lm_version

            libs = f"mlx {mx.__version__} mlx_lm {mlx_lm_version}"
        except Exception:  # noqa: BLE001
            libs = "mlx versions unknown"
        _ENGINE_IDENTITY = f"{libs} loader {getattr(args, 'loader', '')}"
    return _ENGINE_IDENTITY


def _versions() -> str:
    """Which server file and libraries run. Archives carry no MLX marker."""
    import hashlib

    try:
        script = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    except OSError:
        script = "unknown"
    try:
        import mlx.core as mx
        from mlx_lm import __version__ as mlx_lm_version

        libs = f"mlx {mx.__version__} mlx_lm {mlx_lm_version}"
    except Exception:  # noqa: BLE001
        libs = "mlx versions unknown"
    return f"script {script} {libs}"


def main() -> None:
    args = _args()
    _apply_cache_limit(args.cache_limit_bytes)
    threading.Thread(target=_model_thread_main, name="mlx-model", daemon=True).start()
    model, tokenizer = _on_model_thread(lambda: _load(args.model, args.loader))
    if args.chat_template_file:
        pinned = _use_chat_template_file(tokenizer, args.chat_template_file, args.chat_template_sha256)
        _log(f"mlx chat template: {args.chat_template_file} ({len(pinned)} chars) replaces the conversion's own")
    if not RENDER["object_arguments"] and getattr(tokenizer, "chat_template", None):
        RENDER["object_arguments"] = template_requires_object_arguments(tokenizer)
    _log(f"mlx tool-call arguments rendered as {'objects' if RENDER['object_arguments'] else 'sent'}")
    flag = getattr(tokenizer, "has_tool_calling", None)
    template = getattr(tokenizer, "chat_template", "") or ""
    if not tokenizer_can_call_tools(flag if isinstance(flag, bool) else None, template):
        raise SystemExit(
            f"MLX pack {args.model_id} cannot emit tool calls. Use llama.cpp."
        )
    _log(f"mlx server ready: {_versions()} model {args.model_id} ctx {args.ctx} cache {args.cache_dir}")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.args = args  # type: ignore[attr-defined]
    httpd.model = model  # type: ignore[attr-defined]
    httpd.tokenizer = tokenizer  # type: ignore[attr-defined]
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
