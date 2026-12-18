import json
import unittest

from manthan_mlx_contract import (
    Constraint,
    ReasoningBudget,
    allowed_continuations,
    cache_fingerprint,
    cached_token_count,
    compact_gemma_rest,
    best_saved_prefix,
    reusable_cache_prefix,
    reusable_prompt_end,
    constraint_from_body,
    context_overflow_body,
    eos_allowed,
    finish_reason_for,
    reported_finish,
    drop_foreign_gemma_channels,
    foreign_channel_closer,
    text_before_open_prefix,
    gemma_call_is_prefix,
    gemma_argument_prefix,
    gemma_call_literals,
    gemma_stream_delta,
    dry_penalties,
    dry_settings,
    grown_delta,
    is_metal_oom,
    gemma_open_class,
    gemma_required_opening,
    gemma_tool_calls,
    unclosed_gemma_call,
    visible_without_gemma_calls,
    prompt_over_context,
    cut_at_stop,
    next_token_id,
    partial_tool_fields,
    prune_cache_bytes,
    prune_cache_names,
    required_continuation,
    split_think,
    sse_chunk,
    tokenizer_can_call_tools,
    tool_call_from_text,
    tool_calls_from_text,
    tool_stream_delta,
    is_harmony_template,
    is_qwen3_coder_xml_template,
    message_parts,
    xml_argument_value,
    usage_payload,
    z_function,
)


class ContractTest(unittest.TestCase):
    def test_no_pack_choice_is_not_here(self) -> None:
        body = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(constraint_from_body(body, "").kind, "none")

    def test_required_tool_cannot_finish_as_text(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Read"}}],
            "tool_choice": "required",
        }
        c = constraint_from_body(body, "<tool_call>")
        self.assertEqual(c.kind, "tool")
        self.assertFalse(eos_allowed("I am done.", c))
        forced = required_continuation("", c)
        self.assertTrue(forced and forced.startswith("<tool_call>"))
        done = '<tool_call>\n{"name": "Read", "arguments": {}}\n</tool_call>'
        self.assertTrue(eos_allowed(done, c))
        self.assertEqual(finish_reason_for(done, c), "tool_calls")
        call = tool_call_from_text(done, c)
        self.assertIsNotNone(call)
        assert call is not None
        self.assertEqual(call["name"], "Read")

    def test_auto_can_finish_as_text(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Read"}}],
            "tool_choice": "auto",
        }
        c = constraint_from_body(body, "<tool_call>")
        self.assertTrue(eos_allowed("plain text", c))

    def test_named_tool_and_parallel_off(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Read"}}],
            "tool_choice": {"type": "function", "function": {"name": "Read"}},
            "parallel_tool_calls": False,
        }
        c = constraint_from_body(body, "use <tool_call>")
        forced = required_continuation("", c) or ""
        self.assertIn('"name": "Read"', forced)

    def test_severity_only_allows_a_number(self) -> None:
        c = constraint_from_body(
            {"grammar": 'root ::= "<severity>" severity "</severity>"'},
            "",
        )
        self.assertEqual(allowed_continuations("", c), ["<severity>"])
        nxt = allowed_continuations("<severity>", c) or []
        self.assertIn("4", nxt)
        self.assertNotIn("L", nxt)
        self.assertEqual(allowed_continuations("<severity>42", c), ["</severity>"])
        self.assertEqual(allowed_continuations("<severity>42</severity>", c), [])

    def test_severity_closer_continues_from_where_the_model_is(self) -> None:
        # Archive 59: after `<severity>0</` the whole closer was offered again,
        # so `</` repeated 60 times and the turn ended with `length`.
        c = constraint_from_body(
            {"grammar": 'root ::= "<severity>" severity "</severity>"'},
            "",
        )
        self.assertEqual(allowed_continuations("<severity>0</", c), ["severity>"])
        self.assertEqual(allowed_continuations("<severity>100</sev", c), ["erity>"])
        self.assertEqual(allowed_continuations("<severity>7</severity", c), [">"])
        # Off the grammar: nothing legal, so the turn ends.
        self.assertEqual(allowed_continuations("<severity>0</</", c), [])
        self.assertEqual(allowed_continuations("<severity>05", c), [])

    def test_parallel_off_stops_after_one_call(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Read"}}],
            "tool_choice": "required",
            "parallel_tool_calls": False,
        }
        c = constraint_from_body(body, "<tool_call>")
        done = '<tool_call>\n{"name": "Read", "arguments": {}}\n</tool_call>'
        self.assertEqual(allowed_continuations(done, c), [])

    def test_severity_grammar(self) -> None:
        body = {"grammar": 'root ::= "<severity>" severity "</severity>"'}
        c = constraint_from_body(body, "")
        self.assertEqual(c.kind, "severity")
        self.assertFalse(eos_allowed("<severity>L</severity>", c))
        self.assertTrue(eos_allowed("<severity>42</severity>", c))
        self.assertFalse(eos_allowed("<severity>101</severity>", c))

    def test_cache_prompt_false_and_fingerprint(self) -> None:
        fp = cache_fingerprint("qwen3.5-4b", "main", "tmpl", [{"name": "Read"}], "0")
        other = cache_fingerprint("qwen3.5-4b", "main", "tmpl2", [{"name": "Read"}], "0")
        self.assertNotEqual(fp, other)
        self.assertEqual(cached_token_count(fp, fp, 1200, True), 1200)
        self.assertEqual(cached_token_count(fp, other, 1200, True), 0)
        self.assertEqual(cached_token_count(fp, fp, 1200, False), 0)

    def test_second_process_reuses_prefix_count(self) -> None:
        fp = cache_fingerprint("qwen3.5-4b", "main", "tmpl", [], "0")
        self.assertEqual(cached_token_count(fp, fp, 4096, True), 4096)

    def test_reusable_cache_prefix_matches_llama_extension(self) -> None:
        self.assertEqual(reusable_cache_prefix([1, 2, 3], [1, 2, 3, 9]), 3)
        self.assertEqual(reusable_cache_prefix([1, 2, 3], [1, 9, 3, 4]), 0)
        self.assertEqual(reusable_cache_prefix([1, 2, 3], [1, 2, 3]), 0)
        self.assertEqual(reusable_cache_prefix(None, [1, 2]), 0)
        self.assertEqual(reusable_cache_prefix([], [1]), 0)

    def test_fingerprint_separates_render_kwargs(self) -> None:
        # Thinking on puts <|think|> at the top of the Gemma system turn. The
        # two classifier stages toggle it, so each needs its own snapshots.
        off = cache_fingerprint("gemma-4", "main", "tmpl", None, "0", {"enable_thinking": False})
        on = cache_fingerprint("gemma-4", "main", "tmpl", None, "0", {"enable_thinking": True})
        plain = cache_fingerprint("gemma-4", "main", "tmpl", None, "0")
        self.assertNotEqual(off, on)
        self.assertEqual(plain, cache_fingerprint("gemma-4", "main", "tmpl", None, "0", {}))
        self.assertNotEqual(plain, on)

    def test_fingerprint_separates_engine_versions(self) -> None:
        # Disk snapshots outlive an update: KV from another mlx_lm must not be restored.
        a = cache_fingerprint("m", "r", "t", None, "0", None, engine="mlx 0.31.1 mlx_lm 0.31.2 loader ")
        b = cache_fingerprint("m", "r", "t", None, "0", None, engine="mlx 0.31.1 mlx_lm 0.32.0 loader ")
        self.assertNotEqual(a, b)
        self.assertEqual(cache_fingerprint("m", "r", "t", None, "0"), cache_fingerprint("m", "r", "t", None, "0", None, None))

    def test_fingerprint_separates_callers_by_cache_salt(self) -> None:
        # Shared Mac: a member's snapshot is never restored for another member (caller cache scope, 17 Dec 2026).
        plain = cache_fingerprint("m", "r", "t", None, "0", None, engine="e")
        a = cache_fingerprint("m", "r", "t", None, "0", None, engine="e", cache_salt="cs1:" + "a" * 32)
        b = cache_fingerprint("m", "r", "t", None, "0", None, engine="e", cache_salt="cs1:" + "b" * 32)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, plain)
        # Stable for one caller across turns, and no salt is the fingerprint from before the field existed.
        self.assertEqual(a, cache_fingerprint("m", "r", "t", None, "0", None, engine="e", cache_salt="cs1:" + "a" * 32))
        self.assertEqual(plain, cache_fingerprint("m", "r", "t", None, "0", None, engine="e", cache_salt=None))
        self.assertEqual(plain, cache_fingerprint("m", "r", "t", None, "0", None, engine="e", cache_salt=""))

    def test_template_error_with_tools_is_not_rendered_without_them(self) -> None:
        import manthan_mlx_server as srv

        class Tok:
            chat_template = "x"

            def apply_chat_template(self, messages, add_generation_prompt, tokenize, tools=None, **kw):
                if tools is not None:
                    raise TypeError("bad tool schema")
                return "plain"

        msgs = [{"role": "user", "content": "hi"}]
        with self.assertRaises(TypeError):
            srv._apply_template(Tok(), msgs, [{"type": "function", "function": {"name": "Read"}}], {}, generation=False)
        self.assertEqual(srv._apply_template(Tok(), msgs, None, {}, generation=False), "plain")

    def test_base_boundary_is_the_prefix_before_the_last_message(self) -> None:
        # A classifier prompt grows inside its last message. The render of
        # everything before it is a prefix of both calls, and that is what
        # the base snapshot stores.
        base = [1, 2, 3, 4]
        first = [1, 2, 3, 4, 5, 6, 7]
        second = [1, 2, 3, 4, 5, 8, 9, 10]
        self.assertEqual(reusable_prompt_end(first, base), 4)
        self.assertEqual(reusable_cache_prefix(first[:4], second), 4)
        self.assertEqual(reusable_cache_prefix(first[:7], second), 0)
        self.assertEqual(best_saved_prefix([first[:7], first[:4]], second), 1)

    def test_best_saved_prefix_keeps_the_older_snapshot_when_the_tail_forks(self) -> None:
        older = [1, 2, 3]
        newer = [1, 2, 3, 4, 5]
        extended = [1, 2, 3, 4, 5, 9]
        appended = [1, 2, 3, 4, 8, 9]
        self.assertEqual(best_saved_prefix([older, newer], extended), 1)
        self.assertEqual(best_saved_prefix([newer, older], appended), 1)
        self.assertEqual(best_saved_prefix([newer], appended), -1)
        self.assertEqual(best_saved_prefix([older, newer], [9, 9, 9, 9]), -1)

    def test_reusable_prompt_end_stops_before_the_generation_tail(self) -> None:
        full = [1, 2, 3, 9, 9]
        self.assertEqual(reusable_prompt_end(full, [1, 2, 3]), 3)
        self.assertEqual(reusable_prompt_end(full, [1, 8]), 1)
        self.assertEqual(reusable_prompt_end(full, [8, 8]), 0)
        # After a tool result the render with and without a generation prompt
        # is the same list. That list has to be stored.
        self.assertEqual(reusable_prompt_end(full, full), len(full))
        self.assertEqual(reusable_prompt_end([1, 2, 3, 9, 9], [1, 2, 3, 8, 8]), 0)
        self.assertEqual(reusable_prompt_end([], [1]), 0)
        self.assertEqual(reusable_cache_prefix([1, 2, 3], full), 3)

    def test_sse_shape(self) -> None:
        line = sse_chunk(
            "cmpl-1",
            "qwen3.5-4b",
            tool_call={"id": "call_1", "name": "Read", "arguments": "{}"},
            finish="tool_calls",
            usage=usage_payload(10, 4, 8),
            cache_n=8,
        )
        self.assertIn('"id": "cmpl-1"', line)
        self.assertIn('"model": "qwen3.5-4b"', line)
        self.assertIn("prompt_tokens_details", line)
        self.assertIn('"cached_tokens": 8', line)
        self.assertIn('"cache_n": 8', line)
        self.assertIn('"finish_reason": "tool_calls"', line)
        self.assertNotIn('"cached_tokens": 8, "cached_tokens"', line)

    def test_think_not_copied_into_content(self) -> None:
        reasoning, content = split_think("<think>plan</think>answer")
        self.assertEqual(reasoning, "plan")
        self.assertEqual(content, "answer")
        self.assertNotIn("plan", content)

    def test_opened_think_stays_off_content_until_the_request_closer(self) -> None:
        open_tag = "<|channel>thought"
        close_tag = "<channel|>"
        held, content = split_think(
            'The user said "Hello how are u".',
            open_tag,
            close_tag,
            opened=True,
        )
        self.assertEqual(content, "")
        self.assertIn("Hello how are u", held)
        reasoning, answer = split_think(
            'The user said "Hello how are u".<channel|>I\'m doing well.',
            open_tag,
            close_tag,
            opened=True,
        )
        self.assertEqual(reasoning, 'The user said "Hello how are u".')
        self.assertEqual(answer, "I'm doing well.")

    def test_a_thought_after_the_answer_stays_off_the_answer(self) -> None:
        open_tag = "<|channel>thought"
        close_tag = "<channel|>"
        prose = "I'll start by initializing the project."
        leaked = prose + "\n" + open_tag + "\n" + close_tag
        reasoning, content = split_think(leaked, open_tag, close_tag, opened=False)
        self.assertEqual(content, prose + "\n")
        self.assertNotIn("<|channel>", content)
        self.assertNotIn("<channel|>", content)
        self.assertEqual(reasoning, "")
        early = prose + "\n" + open_tag + "\ncheck hidden files"
        reasoning, content = split_think(early, open_tag, close_tag, opened=False)
        self.assertEqual(content, prose + "\n")
        self.assertIn("hidden files", reasoning)

    def test_stray_channel_close_ends_content(self) -> None:
        # Archive 65: no thought was opened, the answer ran as content, then
        # the model emitted `<channel|>` before its tool call.
        open_tag, close_tag = "<|channel>thought", "<channel|>"
        text = "I'll scaffold it.\n<channel|>\n<|tool_call>call:Bash{command:<|\"|>ls<|\"|>}<tool_call|>"
        reasoning, content = split_think(text, open_tag, close_tag, opened=False)
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "I'll scaffold it.\n")
        # Streaming: a partial closer is held back, so bytes stay a prefix.
        _r, partial = split_think("I'll scaffold it.\n<chan", open_tag, close_tag, opened=False)
        self.assertEqual(partial, "I'll scaffold it.\n")
        # A closer that matches an opened thought is still the thought's end.
        reasoning, content = split_think("plan<channel|>done", open_tag, close_tag, opened=True)
        self.assertEqual((reasoning, content), ("plan", "done"))

    def test_foreign_gemma_channel_is_not_content(self) -> None:
        leaked = '<|channel>px: 22'
        self.assertEqual(drop_foreign_gemma_channels(leaked), "")
        self.assertEqual(
            drop_foreign_gemma_channels("listed 2 directories\n" + leaked),
            "listed 2 directories\n",
        )
        self.assertEqual(
            drop_foreign_gemma_channels(leaked + "<channel|>done"),
            "done",
        )
        reasoning, content = split_think(
            'look<channel|>listed 2 directories\n<|channel>px: 22',
            "<|channel>thought",
            "<channel|>",
            opened=True,
        )
        self.assertEqual(reasoning, "look")
        self.assertEqual(content, "listed 2 directories\n")
        # A later thought is a new channel. The foreign span does not swallow it.
        self.assertEqual(
            drop_foreign_gemma_channels(
                '<|channel>px: 22\n<|channel>thought\nhello<channel|>'
            ),
            "<|channel>thought\nhello<channel|>",
        )
        self.assertIsNone(foreign_channel_closer("<|channel>thought\n"))
        self.assertIsNone(foreign_channel_closer("<|channel>th"))
        self.assertEqual(foreign_channel_closer("<|channel>px: 22\n"), "<channel|>")
        strings = {"Bash": ("command",)}
        self.assertEqual(
            gemma_call_literals("call:Bash{command:", ["Bash"], None, strings),
            ['<|"|>'],
        )
        self.assertFalse(
            gemma_call_is_prefix("call:Bash{command:-", ["Bash"], None, strings)
        )
        self.assertFalse(
            gemma_call_is_prefix("call:Bash{command:true", ["Bash"], None, strings)
        )
        strings = {"Bash": ("command",)}
        self.assertEqual(
            gemma_call_literals("call:Bash{command:", ["Bash"], None, strings),
            ['<|"|>'],
        )
        self.assertFalse(
            gemma_call_is_prefix("call:Bash{command:-", ["Bash"], None, strings)
        )
        self.assertFalse(
            gemma_call_is_prefix("call:Bash{command:true", ["Bash"], None, strings)
        )
        self.assertIsNone(foreign_channel_closer("<|channel>px: 22\n<channel|>"))

    def test_reasoning_budget_forces_the_closer_like_llama(self) -> None:
        start, end = "<|channel>thought", "<channel|>"
        # The prompt opened the thought: counting from the first token.
        b = ReasoningBudget(start, end, 3, forced_len=2, opened=True)
        self.assertIsNone(b.forced_position(0, ""))
        self.assertIsNone(b.forced_position(2, "ab"))
        self.assertEqual(b.forced_position(3, "abc"), 0)
        self.assertEqual(b.forced_position(4, "abc Thinking"), 1)
        self.assertIsNone(b.forced_position(5, "abc Thinking<channel|>"))
        self.assertEqual(b.mode, "done")
        # A natural close inside the budget is left alone.
        b = ReasoningBudget(start, end, 3, forced_len=2, opened=True)
        self.assertIsNone(b.forced_position(2, "a<channel|>"))
        self.assertIsNone(b.forced_position(9, "a<channel|>long answer"))
        # A second thought re-arms the budget.
        self.assertIsNone(b.forced_position(10, "a<channel|>long answer<|channel>thought"))
        self.assertEqual(b.mode, "counting")
        self.assertEqual(b.forced_position(13, "a<channel|>long answer<|channel>thought xyz"), 0)
        # Unlimited budget never forces. Not opened and no tag: nothing.
        self.assertIsNone(ReasoningBudget(start, end, -1, 2, True).forced_position(99, "x" * 99))
        self.assertIsNone(ReasoningBudget(start, end, 0, 2, False).forced_position(5, "plain"))
        # Budget 0 forces as soon as the thought opens.
        b = ReasoningBudget(start, end, 0, 2, False)
        self.assertEqual(b.forced_position(1, "<|channel>thought"), 0)

    def test_required_gemma_opening_is_thought_then_call_like_llama(self) -> None:
        tools = [
            {"type": "function", "function": {"name": "Bash", "parameters": {
                "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
        ]
        c = constraint_from_body({"tools": tools, "tool_choice": "required"}, "<|tool_call>call:")
        self.assertTrue(c.force)
        # Nothing yet: a call or one thought. No prose.
        self.assertEqual(gemma_required_opening("", c, False), ["<|tool_call>", "<|channel>thought"])
        self.assertEqual(gemma_required_opening("<|", c, False), ["tool_call>", "channel>thought"])
        # Inside the thought the sampler is free.
        self.assertIsNone(gemma_required_opening("<|channel>thought\nI should list", c, False))
        # The thought closed: only the call opener, no second thought.
        self.assertEqual(gemma_required_opening("<|channel>thought\nx<channel|>", c, False), ["<|tool_call>"])
        # The prompt opened the thought: free until its closer, then the call.
        self.assertIsNone(gemma_required_opening("some reasoning", c, True))
        self.assertEqual(gemma_required_opening("some reasoning<channel|>", c, True), ["<|tool_call>"])
        # A call is open or done: the call grammar takes over.
        self.assertIsNone(gemma_required_opening("<|tool_call>call:Bash{", c, False))
        self.assertIsNone(gemma_required_opening('<|tool_call>call:Bash{command:<|"|>ls<|"|>}<tool_call|>', c, False))
        # auto: never applies.
        auto = constraint_from_body({"tools": tools}, "<|tool_call>call:")
        self.assertIsNone(gemma_required_opening("", auto, False))

    def test_compact_rest_keeps_the_parse_state(self) -> None:
        names = ["Bash", "Write", "TodoWrite"]
        req = {"Bash": ("command",), "Write": ("file_path", "content")}
        strs = {"Bash": ("command",), "Write": ("file_path", "content")}
        q = '<|"|>'
        long = "x" * 5000
        cases = [
            f"call:Bash{{command:{q}{long}",
            f"call:Bash{{command:{q}{long}<|\"",
            f"call:Bash{{command:{q}{long}{q},",
            f"call:Bash{{command:{q}{long}{q},timeout:12",
            f"call:Bash{{command:{q}{long}{q},timeout:12 ",
            f"call:Bash{{command:{q}{long}{q},bg:tr",
            f"call:Bash{{comm ",
            f"call:Write{{file_path:{q}a{q},content:{q}{long}{q}}}<tool",
            f"call:TodoWrite{{todos:[{{content:{q}{long}{q},status:{q}p{q}}},{{",
            f"call:Write{{file_path:{q}a{q},",
        ]
        for rest in cases:
            stub = compact_gemma_rest(rest, names, strs)
            self.assertLess(len(stub), 80, stub)
            self.assertEqual(
                gemma_call_literals(stub, names, req, strs),
                gemma_call_literals(rest, names, req, strs),
                rest[-40:],
            )
            for piece in (":", "}", ",", " ", q, "<|", "and:", "true", "0", "]", "<tool_call|>", "e5", "-", "x"):
                self.assertEqual(
                    gemma_call_is_prefix(stub + piece, names, req, strs),
                    gemma_call_is_prefix(rest + piece, names, req, strs),
                    (rest[-40:], piece),
                )
        # Write still needs `content`, so `}` is not legal after the first key.
        self.assertNotIn("}", gemma_call_literals(f"call:Write{{file_path:{q}a{q}", names, req, strs))

    def test_numbers_follow_the_json_grammar(self) -> None:
        names = ["Bash"]
        self.assertTrue(gemma_call_is_prefix("call:Bash{timeout:12", names))
        self.assertTrue(gemma_call_is_prefix("call:Bash{timeout:1e", names))
        self.assertTrue(gemma_call_is_prefix("call:Bash{timeout:1e-5}", names))
        self.assertFalse(gemma_call_is_prefix("call:Bash{timeout:1e,", names))
        self.assertFalse(gemma_call_is_prefix("call:Bash{timeout:12-", names))
        self.assertFalse(gemma_call_is_prefix("call:Bash{timeout:12.}", names))
        self.assertFalse(gemma_call_is_prefix("call:Bash{timeout:১৩}", names))
        lits = gemma_call_literals("call:Bash{timeout:1.5", names)
        self.assertIn("e", lits)
        self.assertNotIn(".", lits)
        self.assertIn("}", lits)
        self.assertEqual(sorted(gemma_call_literals("call:Bash{timeout:1e", names)), sorted([*"0123456789", "+", "-"]))

    def test_overflow_text(self) -> None:
        self.assertTrue(prompt_over_context(100, 20, 110))
        message = context_overflow_body(100, 110)["error"]["message"]
        self.assertIn("exceed_context_size", message)
        self.assertIn("n_prompt_tokens=100", message)
        self.assertIn("n_ctx=110", message)

    def test_prune_keeps_named_file(self) -> None:
        entries = [("old.safetensors", 1.0), ("keep.safetensors", 2.0), ("new.safetensors", 3.0)]
        drop = prune_cache_names(entries, "keep.safetensors", 1)
        self.assertIn("old.safetensors", drop)
        self.assertNotIn("keep.safetensors", drop)

    def test_json_schema_requires_keys(self) -> None:
        body = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"required": ["path"]}},
            }
        }
        c = constraint_from_body(body, "")
        self.assertFalse(eos_allowed('{"ok": true}', c))
        self.assertTrue(eos_allowed('{"path": "a"}', c))

    def test_next_token_uses_the_joined_sequence(self) -> None:
        self.assertEqual(next_token_id([1, 2], [1, 2, 9]), 9)
        self.assertIsNone(next_token_id([1, 2], [1, 2]))

    def test_stop_is_removed_from_visible_text(self) -> None:
        visible, hit = cut_at_stop("hello<stop>more", ["<stop>"])
        self.assertEqual(visible, "hello")
        self.assertEqual(hit, "<stop>")

    def test_stream_delta_never_replaces_sent_bytes(self) -> None:
        # A rendering that does not extend what was sent is withheld. Sending
        # it would be appended by the client (Archive 62: `{"Kandle":{"c...`).
        self.assertIsNone(grown_delta("Bash", '{"command":"ls', "Bash", '{"other":"x'))
        self.assertIsNone(grown_delta("Bash", '{"command":"ls', "Bash", '{"command":"l'))
        self.assertEqual(
            grown_delta("Bash", '{"command":"ls', "Bash", '{"command":"ls -F"}'),
            {"arguments": ' -F"}'},
        )
        self.assertEqual(grown_delta("", "", "Bash", ""), {"name": "Bash"})
        self.assertIsNone(grown_delta("Bash", "", "Read", ""))

    def test_tool_arguments_stream_as_a_suffix(self) -> None:
        c = Constraint("tool", "<tool_call>", "</tool_call>")
        early = '<tool_call>\n{"name": "Read", "arguments": {"p"'
        later = early + ': 1}}'
        self.assertEqual(partial_tool_fields(early, c)[0], "Read")
        delta = tool_stream_delta("Read", '{"p"', later, c)
        # The outer object's closing brace is not part of the arguments.
        self.assertEqual(delta, {"arguments": ": 1}"})
        # The finished call is the same bytes, so the stream needs no retraction.
        closed = later + "\n</tool_call>"
        self.assertEqual(tool_call_from_text(closed, c), {"name": "Read", "arguments": '{"p": 1}'})
        self.assertIsNone(tool_stream_delta("Read", '{"p": 1}', closed, c))

    def test_dry_penalises_the_token_that_extends_a_verbatim_loop(self) -> None:
        # Archive 64: "Let's go. Wait, I'll do it. Actually, I'll just run ..."
        # repeated ~100 times. The sequence has been seen twice; the token that
        # followed it before is penalised, nothing else is.
        cycle = [10, 11, 12, 13, 14, 15]
        tokens = cycle + cycle + cycle[:3]
        pens = dry_penalties(tokens, lambda t: False, multiplier=0.8, base=1.75, allowed_length=2)
        self.assertEqual(set(pens), {13})
        # Match length 9 (two cycles plus the three repeated), minus allowed 2.
        self.assertAlmostEqual(pens[13], 0.8 * 1.75**7)
        # A short coincidence under the allowed length is not penalised.
        self.assertEqual(dry_penalties([1, 2, 3, 1], lambda t: False, 0.8, 1.75, 2), {})
        # Exactly at the allowed length the penalty is the bare multiplier.
        self.assertEqual(dry_penalties([1, 2, 3, 1, 2], lambda t: False, 0.8, 1.75, 2), {3: 0.8})

    def test_dry_matches_do_not_span_a_sequence_breaker(self) -> None:
        nl = 99
        # Two identical lines. The newline is a breaker, so the match restarts
        # after it and the second line's first tokens are not yet a repeat.
        tokens = [1, 2, 3, nl, 1, 2, 3, nl, 1]
        pens = dry_penalties(tokens, lambda t: t == nl, 0.8, 1.75, 2)
        self.assertEqual(pens, {})
        tokens = [1, 2, 3, nl, 1, 2, 3, nl, 1, 2]
        pens = dry_penalties(tokens, lambda t: t == nl, 0.8, 1.75, 2)
        self.assertEqual(set(pens), {3})
        # A breaker is never the penalised candidate.
        tokens = [1, 2, 3, nl, 1, 2, 3]
        self.assertEqual(dry_penalties(tokens, lambda t: t == nl, 0.8, 1.75, 2), {})

    def test_dry_settings_follow_llama_fields(self) -> None:
        self.assertIsNone(dry_settings({}))
        self.assertIsNone(dry_settings({"dry_multiplier": 0}))
        s = dry_settings({"dry_multiplier": 0.8, "dry_penalty_last_n": -1})
        self.assertEqual((s["multiplier"], s["base"], s["allowed_length"], s["last_n"]), (0.8, 1.75, 2, -1))
        self.assertEqual(s["breakers"], ["\n", ":", '"', "*"])
        self.assertEqual(z_function([1, 2, 1, 2, 1]), [0, 0, 3, 0, 1])

    def test_metal_oom_is_recognised(self) -> None:
        self.assertTrue(
            is_metal_oom(
                "[METAL] Command buffer execution failed: Insufficient Memory "
                "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)."
            )
        )
        self.assertFalse(is_metal_oom("prompt exceeds context"))
        self.assertFalse(is_metal_oom(""))

    def test_streamed_bytes_are_a_prefix_of_the_finished_call(self) -> None:
        # Archive 62: every Bash call logged "streamed 19 chars, parsed 20":
        # the prefix renderer wrote `{"command":"ls -R"}` and the finished
        # parser re-dumped it with a space. Same renderer, same bytes.
        names = ["Bash", "Write"]
        src = '<|tool_call>call:Bash{command:<|"|>ls -R<|"|>,timeout:120000,nested:{a:[1,true,<|"|>x<|"|>]}}<tool_call|>'
        prefix_text = src[: src.index("<tool_call|>")]
        streamed = gemma_argument_prefix(prefix_text[len("<|tool_call>call:Bash") :])
        (call,) = gemma_tool_calls(src, names)
        self.assertEqual(call["arguments"], streamed)
        self.assertIsNone(gemma_stream_delta("Bash", streamed, src, names))

    def test_gemma_tool_grammar_matches_the_call_shape(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "tool_choice": "auto",
            "parallel_tool_calls": False,
        }
        c = constraint_from_body(body, "{% if tools %}<|tool_call>call:{% endif %}")
        self.assertEqual(c.kind, "gemma_tool")
        self.assertTrue(eos_allowed("plain text", c))
        self.assertIsNone(allowed_continuations("plain text", c))
        self.assertTrue(gemma_call_is_prefix('call:Bash{command:<|"|>ls -la<|"|>}', ["Bash"]))
        self.assertFalse(gemma_call_is_prefix('call:Bash{command:"ls"', ["Bash"]))
        opts = allowed_continuations("<|tool_call>call:Bash{command:", c)
        self.assertIsNotNone(opts)
        assert opts is not None
        self.assertIn('<|"|>', opts)
        self.assertNotIn('"', opts)
        number = allowed_continuations("<|tool_call>call:Bash{n:1", c)
        self.assertIsNotNone(number)
        assert number is not None
        self.assertIn("0", number)
        self.assertIn("}", number)
        self.assertNotIn('"', number)
        self.assertIsNone(gemma_open_class("call:Bash{comm", ["Bash"]))
        self.assertEqual(gemma_open_class('call:Bash{command:<|"|>ls', ["Bash"]), "string")
        key_start = gemma_call_literals("call:Bash{", ["Bash"])
        assert key_start is not None
        self.assertIn("c", key_start)
        self.assertIn("}", key_start)
        self.assertNotIn("{", key_start)
        self.assertNotIn('"', key_start)
        self.assertTrue(gemma_call_is_prefix("call:Bash{command", ["Bash"]))
        self.assertFalse(gemma_call_is_prefix("call:Bash{{", ["Bash"]))
        self.assertFalse(gemma_call_is_prefix('call:Bash{"command"', ["Bash"]))
        self.assertFalse(gemma_call_is_prefix("call:Bash{command}", ["Bash"]))
        weird = '<|tool_call>call:Bash{{"command":<|"|>pwd<|"|>}<tool_call|>'
        self.assertEqual(gemma_tool_calls(weird, ["Bash"]), [])
        self.assertTrue(gemma_call_is_prefix("call:Bash{comm:", ["Bash"]))
        self.assertFalse(gemma_call_is_prefix('call:Bash{comm:"', ["Bash"]))
        self.assertFalse(gemma_call_is_prefix('call:Bash{command:<|"|>ls<|"|>,}', ["Bash"]))
        inside = '<|tool_call>call:Bash{command:<|"|>a<tool_call|>b'
        self.assertIsNotNone(unclosed_gemma_call(inside, ["Bash"]))
        done = '<|tool_call>call:Bash{command:<|"|>ls -la<|"|>}<tool_call|>'
        self.assertEqual(visible_without_gemma_calls("ok " + done, ["Bash"]), "ok ")
        self.assertEqual(visible_without_gemma_calls("price <", ["Bash"]), "price <")
        self.assertEqual(finish_reason_for(done, c), "tool_calls")
        call = tool_call_from_text(done, c)
        self.assertIsNotNone(call)
        assert call is not None
        self.assertEqual(call["name"], "Bash")
        self.assertIn("ls -la", call["arguments"])
        quoted = inside + '<|"|>}<tool_call|>'
        quoted_call = tool_call_from_text(quoted, c)
        self.assertIsNotNone(quoted_call)
        assert quoted_call is not None
        self.assertIn("a<tool_call|>b", quoted_call["arguments"])
        listed = '<|tool_call>call:Bash{files:[<|"|>a<|"|>]}<tool_call|>'
        listed_call = tool_call_from_text(listed, c)
        self.assertIsNotNone(listed_call)
        assert listed_call is not None
        self.assertIn('"a"', listed_call["arguments"])
        self.assertEqual(visible_without_gemma_calls("x " + listed, ["Bash"]), "x ")
        leaked = '<|channel>l>call:Bash{{"command":"ls -la"}}<tool_call|>'
        self.assertEqual(visible_without_gemma_calls(leaked, ["Bash"]), leaked)
        partial = '<|channel>\n<|tool_call>call:Bash{command:'
        self.assertEqual(visible_without_gemma_calls(partial, ["Bash"]), "<|channel>\n")
        self.assertEqual(
            visible_without_gemma_calls(partial, ["Bash"], final=True),
            partial,
        )
        self.assertEqual(text_before_open_prefix("<|channel>", "<|channel>thought"), ("", "<|channel>"))
        self.assertEqual(
            text_before_open_prefix("<|channel>thought", "<|channel>thought"),
            ("<|channel>thought", ""),
        )
        self.assertEqual(
            text_before_open_prefix("<|channel>thought\n", "<|channel>thought"),
            ("<|channel>thought\n", ""),
        )
        self.assertEqual(
            reported_finish("stop", kind="gemma_tool", eos_ok=False, parsed_call=False, generated=39, max_tokens=8192),
            "stop",
        )
        self.assertEqual(
            reported_finish("stop", kind="gemma_tool", eos_ok=False, parsed_call=False, generated=8192, max_tokens=8192),
            "length",
        )
        self.assertEqual(gemma_tool_calls(leaked, ["Bash"]), [])
        # The sampler already committed "call" before this mask runs. The legal
        # next piece is ":", and a second "call" is the Archive 43 reply.
        self.assertEqual(gemma_call_literals("", ["Bash"]), ["call:"])
        self.assertEqual(gemma_call_literals("call", ["Bash"]), [":"])
        self.assertEqual(gemma_call_literals("callcall:", ["Bash"]), [])
        self.assertFalse(gemma_call_is_prefix("call" + "call:", ["Bash"]))
        self.assertTrue(gemma_call_is_prefix("call", ["Bash"]))
        self.assertTrue(gemma_call_is_prefix("call:", ["Bash"]))
        self.assertFalse(gemma_call_is_prefix("callcall:", ["Bash"]))
        self.assertEqual(allowed_continuations(done, c), [])

    def test_gemma_required_cannot_stop_before_a_call(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "tool_choice": "required",
        }
        c = constraint_from_body(body, "<|tool_call>")
        self.assertTrue(c.force)
        self.assertFalse(eos_allowed("I will list the files.", c))
        done = '<|tool_call>call:Bash{command:<|"|>ls<|"|>}<tool_call|>'
        self.assertTrue(eos_allowed(done, c))

    def test_non_gemma_template_keeps_the_json_tool_prefix(self) -> None:
        body = {
            "tools": [{"type": "function", "function": {"name": "Read"}}],
            "tool_choice": "required",
        }
        c = constraint_from_body(body, "<tool_call>")
        self.assertEqual(c.kind, "tool")

    def test_missing_tool_flag_needs_a_template(self) -> None:
        self.assertFalse(tokenizer_can_call_tools(None, "plain chat"))
        self.assertTrue(tokenizer_can_call_tools(None, "{% if tools %}<tool_call>{% endif %}"))
        self.assertFalse(tokenizer_can_call_tools(False, "{% if tools %}"))

    def test_gemma_call_streams_before_it_closes(self) -> None:
        early = '<|channel>thought\nlook\n<channel|>\n<|tool_call>call:Bash{command:<|"|>ls'
        later = early + ' -R<|"|>,description:<|"|>Listing<|"|>}<tool_call|>'
        first = gemma_stream_delta("", "", early, ["Bash"])
        assert first is not None
        self.assertEqual(first["name"], "Bash")
        self.assertTrue(first["arguments"].startswith('{"command":"ls'))
        second = gemma_stream_delta("Bash", first["arguments"], later, ["Bash"])
        assert second is not None
        grown = first["arguments"] + second["arguments"]
        self.assertTrue(grown.startswith(first["arguments"]))
        self.assertEqual(
            json.loads(gemma_argument_prefix(later[later.rfind("{") : later.rfind("<tool_call|>")])),
            {"command": "ls -R", "description": "Listing"},
        )
        mixed = (
            '<|tool_call>call:Bash{{"command":<|"|>pwd && ls -a<|"|>,'
            'task_type_val_str:\n<|"|>}}<tool_call|>'
        )
        self.assertIsNone(gemma_stream_delta("", "", mixed, ["Bash"]))
        self.assertEqual(gemma_tool_calls(mixed, ["Bash"]), [])

    def test_system_only_prefix_skips_the_cache_snapshot(self) -> None:
        from manthan_mlx_server import _base_prefix_tokens

        class TemplateError(Exception):
            pass

        class Tok:
            chat_template = "qwen"

            def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, tools=None):
                if not any(m.get("role") == "user" for m in messages):
                    raise TemplateError("No user query found in messages.")
                return "rendered"

            def encode(self, text):
                return [7]

        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "hi"},
        ]
        self.assertEqual(_base_prefix_tokens(Tok(), messages, None, {}), [])

        class Ok(Tok):
            def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, tools=None):
                return "rendered"

        self.assertEqual(_base_prefix_tokens(Ok(), messages, None, {}), [7])

    def test_constraint_text_includes_the_token_mlx_has_not_yielded(self) -> None:
        from manthan_mlx_server import _constraint_text

        class Tok:
            def decode(self, ids, skip_special_tokens=False):
                return "".join({48: "<|tool_call>", 6639: "call", 99: ":"}[i] for i in ids)

        prompt = [1, 2, 3]
        seen = [-1]
        self.assertEqual(_constraint_text(Tok(), prompt, seen), "")
        self.assertEqual(seen[0], 3)
        opened = _constraint_text(Tok(), prompt + [48], seen)
        committed = _constraint_text(Tok(), prompt + [48, 6639], seen)
        self.assertEqual(gemma_call_literals(unclosed_gemma_call(opened, ["Bash"]), ["Bash"]), ["call:"])
        self.assertEqual(gemma_call_literals(unclosed_gemma_call(committed, ["Bash"]), ["Bash"]), [":"])

    def test_tool_result_opens_the_model_turn_llama_opens(self) -> None:
        from manthan_mlx_server import _open_gemma_answer

        body = {"reasoning_budget_start_tag": "<|channel>thought"}
        closed = "conversation<turn|>\n"
        opened = _open_gemma_answer(closed, body)
        self.assertEqual(
            opened,
            "conversation<turn|>\n<|turn>model\n<|channel>thought\n",
        )
        already = _open_gemma_answer("conversation<|turn>model\n", body)
        self.assertEqual(already, "conversation<|turn>model\n<|channel>thought\n")
        # A tool result leaves the model turn open; the thought opens there too.
        after_tool = _open_gemma_answer("call<|tool_response>ok<tool_response|>", body)
        self.assertEqual(after_tool, "call<|tool_response>ok<tool_response|><|channel>thought\n")
        # Thinking off: no opener anywhere.
        self.assertEqual(
            _open_gemma_answer("call<|tool_response>ok<tool_response|>", {}),
            "call<|tool_response>ok<tool_response|>",
        )

    def test_schema_names_are_the_only_legal_keys(self) -> None:
        # Archive 66: `aescription`, `bash_command`, `indexes`, `instruction`
        # and `index` were sampled at a Bash key once `"` was blocked.
        names = ["Bash"]
        keys = {"Bash": ("command", "description", "timeout")}
        required = {"Bash": ("command",)}
        self.assertEqual(gemma_call_literals("call:Bash{", names, required, None, keys), ["c", "d", "t"])
        self.assertEqual(gemma_call_literals("call:Bash{", names, None, None, keys), ["c", "d", "t", "}"])
        self.assertEqual(gemma_call_literals("call:Bash{de", names, required, None, keys), ["s"])
        self.assertEqual(gemma_call_literals("call:Bash{description", names, required, None, keys), [":"])
        self.assertEqual(gemma_call_literals("call:Bash{a", names, required, None, keys), [])
        self.assertEqual(gemma_call_literals("call:Bash{aescription:", names, required, None, keys), [])
        self.assertFalse(gemma_call_is_prefix("call:Bash{bash_command", names, required, None, keys))
        self.assertTrue(gemma_call_is_prefix("call:Bash{command:<|\"|>ls<|\"|>,d", names, required, None, keys))
        # A second key after a value also has to be a schema name.
        self.assertEqual(
            gemma_call_literals("call:Bash{command:<|\"|>ls<|\"|>,", names, required, None, keys),
            ["c", "d", "t"],
        )
        # A tool without `properties` keeps the free identifier grammar.
        free = gemma_call_literals("call:Bash{", names, required, None, {})
        self.assertIn("a", free)
        self.assertIn("z", free)
        body = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "parameters": {
                            "type": "object",
                            "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}},
                            "required": ["command"],
                        },
                    },
                }
            ]
        }
        c = constraint_from_body(body, "<|tool_call>")
        self.assertEqual(c.keys_by_tool, {"Bash": ("command", "timeout")})
        self.assertEqual(allowed_continuations("<|tool_call>call:Bash{", c), ["c", "t"])

    def test_key_pieces_follow_the_schema_names(self) -> None:
        from manthan_mlx_server import _legal_piece_ids

        vocab = {"command": 1, "description": 2, "a": 3, "index": 4, "bash": 5, "co": 6, " command": 7, '"': 8, "}": 9, "mmand": 10}

        class Tok:
            def get_vocab(self):
                return dict(vocab)

            def decode(self, ids, skip_special_tokens=False):
                inv = {v: k for k, v in vocab.items()}
                return "".join(inv[int(i)] for i in ids)

        c = Constraint(
            "gemma_tool",
            start="<|tool_call>",
            end="<tool_call|>",
            tool_names=["Bash"],
            required_by_tool={"Bash": ("command",)},
            string_keys_by_tool={"Bash": ("command", "description")},
            keys_by_tool={"Bash": ("command", "description")},
        )
        rest = "call:Bash{"
        lits = gemma_call_literals(rest, c.tool_names, c.required_by_tool, c.string_keys_by_tool, c.keys_by_tool)
        good = _legal_piece_ids(Tok(), rest, lits, c)
        self.assertEqual(good, {1, 2, 6, 7})
        # Partway into a name only its continuation is legal.
        rest = "call:Bash{co"
        lits = gemma_call_literals(rest, c.tool_names, c.required_by_tool, c.string_keys_by_tool, c.keys_by_tool)
        self.assertEqual(_legal_piece_ids(Tok(), rest, lits, c), {10})
        # Without schema names any identifier piece is a key.
        free = Constraint("gemma_tool", start="<|tool_call>", end="<tool_call|>", tool_names=["Bash"])
        lits = gemma_call_literals("call:Bash{", free.tool_names)
        self.assertEqual(_legal_piece_ids(Tok(), "call:Bash{", lits, free), {1, 2, 3, 4, 5, 6, 7, 9, 10})

    def test_required_schema_key_blocks_an_empty_dict(self) -> None:
        body = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {"type": "string"},
                                "description": {"type": "string"},
                            },
                            "required": ["command"],
                        },
                    },
                },
                {"type": "function", "function": {"name": "EnterPlanMode"}},
            ],
            "tool_choice": "auto",
        }
        c = constraint_from_body(body, "{% if tools %}<|tool_call>call:{% endif %}")
        self.assertEqual(c.required_by_tool["Bash"], ("command",))
        opts = allowed_continuations("<|tool_call>call:Bash{", c)
        assert opts is not None
        self.assertNotIn("}", opts)
        self.assertIn("c", opts)
        described = '<|tool_call>call:Bash{description:<|"|>install<|"|>'
        after_optional = allowed_continuations(described, c)
        assert after_optional is not None
        self.assertNotIn("}", after_optional)
        self.assertIn(",", after_optional)
        self.assertFalse(eos_allowed("<|tool_call>call:Bash{}", c))
        self.assertEqual(
            gemma_tool_calls(
                "<|tool_call>call:Bash{}<tool_call|>",
                c.tool_names,
                c.required_by_tool,
            ),
            [],
        )
        self.assertIsNone(
            gemma_stream_delta(
                "",
                "",
                "<|tool_call>call:Bash{}",
                c.tool_names,
                c.required_by_tool,
            )
        )
        done = '<|tool_call>call:Bash{command:<|"|>bun add vite<|"|>'
        closed = allowed_continuations(done, c)
        assert closed is not None
        self.assertIn("}", closed)
        calls = gemma_tool_calls(done + "}<tool_call|>", c.tool_names, c.required_by_tool)
        self.assertEqual(json.loads(calls[0]["arguments"])["command"], "bun add vite")
        plan = gemma_call_literals("call:EnterPlanMode{", ["EnterPlanMode"], c.required_by_tool)
        assert plan is not None
        self.assertIn("}", plan)

    def test_prune_bytes_drops_oldest(self) -> None:
        drop = prune_cache_bytes(
            [("old", 100, 1.0), ("keep", 100, 2.0), ("new", 50, 3.0)],
            "keep",
            120,
        )
        self.assertEqual(drop, ["old", "new"])

    def test_repeated_token_tail_stops_any_short_loop(self) -> None:
        from manthan_mlx_contract import repeated_token_tail

        one = [7] * 31
        self.assertFalse(repeated_token_tail(one))
        self.assertTrue(repeated_token_tail(one + [7]))
        pair = [3, 9] * 31
        self.assertFalse(repeated_token_tail(pair))
        self.assertTrue(repeated_token_tail(pair + [3, 9]))
        # A page that closes a few tags, then continues, is not a loop.
        page = [1, 2, 3] + [8] * 10 + [4, 5]
        self.assertFalse(repeated_token_tail(page))
        # A pattern longer than the window is left alone.
        wide = [1, 2, 3, 4] * 40
        self.assertFalse(repeated_token_tail(wide, max_pattern=3, min_count=4))
        self.assertTrue(repeated_token_tail(wide, max_pattern=4, min_count=4))

    def test_older_prefix_survives_a_trimmed_assistant_message(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _keep_prefix_checkpoint, _saved_ids

        # The summary is tokens 4, 5. A later prompt trims that message, so the
        # snapshots that contain it are no longer a prefix. The one from before
        # the summary still is (Cascade 2, 2026-10-21).
        before = [1, 2, 3]
        with_summary = [1, 2, 3, 4, 5]
        extended = [1, 2, 3, 4, 5, 6, 7]
        trimmed = [1, 2, 3, 9, 9, 9, 9, 9]

        def write(directory: Path, stem: str, ids: list[int]) -> None:
            (directory / f"{stem}.json").write_text(
                json.dumps({"fingerprint": stem, "tokens": len(ids), "ids": ids})
            )
            (directory / f"{stem}.safetensors").write_bytes(b"")

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fp = "fp"
            write(directory, fp, before)
            write(directory, f"{fp}.prev", [1])
            _keep_prefix_checkpoint(directory, fp, with_summary)
            write(directory, fp, with_summary)
            _keep_prefix_checkpoint(directory, fp, extended)
            write(directory, fp, extended)
            saved = [
                _saved_ids(directory, fp),
                _saved_ids(directory, f"{fp}.prev"),
                _saved_ids(directory, f"{fp}.prev2"),
            ]
            self.assertEqual(saved[2], before)
            self.assertEqual(best_saved_prefix(saved, trimmed), 2)

    def test_side_prompt_does_not_replace_the_conversation(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _saved_ids, _store_stem

        def write(directory: Path, stem: str, ids: list[int]) -> None:
            (directory / f"{stem}.json").write_text(
                json.dumps({"fingerprint": stem, "tokens": len(ids), "ids": ids})
            )
            (directory / f"{stem}.safetensors").write_bytes(b"")

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fp = "fp"
            write(directory, fp, [1, 2, 3, 4, 5])
            write(directory, f"{fp}.prev", [1, 2, 3])
            # Suggestion mode shares no prefix. It must not take the conversation slot.
            self.assertEqual(_store_stem(directory, fp, 0, fp), f"{fp}.side")
            self.assertEqual(_saved_ids(directory, fp), [1, 2, 3, 4, 5])
            self.assertEqual(_saved_ids(directory, f"{fp}.prev"), [1, 2, 3])
            # The following suggestion reuses its own slot.
            self.assertEqual(
                _store_stem(directory, fp, 4, f"{fp}.side"),
                f"{fp}.side",
            )
            # A real continuation still updates the conversation.
            self.assertEqual(_store_stem(directory, fp, 5, fp), fp)
            # The first prompt of a fingerprint has nothing to protect.
            empty = Path(tmp) / "empty"
            empty.mkdir()
            self.assertEqual(_store_stem(empty, fp, 0, fp), fp)



class CacheLimitArgTest(unittest.TestCase):
    def test_default_keeps_mlx_default_and_value_parses(self):
        import sys
        from manthan_mlx_server import _apply_cache_limit, _args

        argv = sys.argv
        try:
            sys.argv = ["s", "--model", "m", "--model-id", "x", "--cache-dir", "/tmp/c"]
            self.assertEqual(_args().cache_limit_bytes, 0)
            sys.argv += ["--cache-limit-bytes", "1073741824"]
            self.assertEqual(_args().cache_limit_bytes, 1073741824)
        finally:
            sys.argv = argv
        # 0 never touches mlx (no import, no call).
        self.assertIsNone(_apply_cache_limit(0))


class AtomicSnapshotWriteTest(unittest.TestCase):
    """Snapshot writes are atomic and the free-disk floor counts the temporary file (9 Dec)."""

    def setUp(self) -> None:
        import sys
        import types

        self._saved_modules = {k: sys.modules.get(k) for k in ("mlx_lm", "mlx_lm.models", "mlx_lm.models.cache")}
        self.calls: list[str] = []
        self.fail = False
        test = self

        def save_prompt_cache(path: str, cache_obj) -> None:
            test.calls.append(path)
            with open(path, "wb") as fh:
                fh.write(b"N" * cache_obj)
            if test.fail:
                raise OSError("disk full")

        cache_mod = types.ModuleType("mlx_lm.models.cache")
        cache_mod.save_prompt_cache = save_prompt_cache
        sys.modules["mlx_lm"] = types.ModuleType("mlx_lm")
        sys.modules["mlx_lm.models"] = types.ModuleType("mlx_lm.models")
        sys.modules["mlx_lm.models.cache"] = cache_mod

    def tearDown(self) -> None:
        import sys

        for k, v in self._saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def _old_pair(self, directory, size: int = 1000) -> None:
        (directory / "fp.safetensors").write_bytes(b"O" * size)
        (directory / "fp.json").write_text(json.dumps({"fingerprint": "fp", "tokens": 1, "ids": [1]}))

    def test_partial_cleanup_spares_another_servers_write_in_progress(self) -> None:
        import os
        import tempfile
        import manthan_mlx_server as srv
        import time as _time
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            mine = d / f"fp{srv.PARTIAL_WRITE_SUFFIX}"
            mine_meta = d / "fp.json.partial"
            fresh_other = d / f"other{srv.PARTIAL_WRITE_SUFFIX}"
            stale_other = d / "stale.json.partial"
            for p in (mine, mine_meta, fresh_other, stale_other):
                p.write_bytes(b"x")
            old = _time.time() - srv.STALE_PARTIAL_SECONDS - 5
            os.utime(stale_other, (old, old))
            dropped = srv._drop_partial_writes(d, own_fp="fp")
            self.assertEqual(dropped, 3)
            self.assertFalse(mine.exists())
            self.assertFalse(mine_meta.exists())
            self.assertFalse(stale_other.exists())
            self.assertTrue(fresh_other.exists(), "another server's fresh partial must survive")

    def test_drop_cache_file_tolerates_a_concurrent_removal(self) -> None:
        import tempfile
        import manthan_mlx_server as srv
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "gone.json").write_text("{}")
            srv._drop_cache_file(d, "gone.json")
            srv._drop_cache_file(d, "gone.json")
            self.assertEqual(list(d.iterdir()), [])

    def test_write_goes_through_a_temporary_file(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import PARTIAL_WRITE_SUFFIX, STALE_PARTIAL_SECONDS, _saved_ids, _write_cache

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._old_pair(d)
            stale = d / f"stale{PARTIAL_WRITE_SUFFIX}"
            stale.write_bytes(b"x" * 10)
            old = stale.stat().st_mtime - STALE_PARTIAL_SECONDS - 5
            __import__("os").utime(stale, (old, old))
            n = _write_cache(d, "fp", [1, 2], 500, 0, free_floor=0, incoming=500, keep=set())
            self.assertEqual(n, 500)
            self.assertTrue(self.calls[0].endswith(f"fp{PARTIAL_WRITE_SUFFIX}"))
            self.assertEqual(_saved_ids(d, "fp"), [1, 2])
            self.assertEqual((d / "fp.safetensors").read_bytes(), b"N" * 500)
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["fp.json", "fp.safetensors"])

    def test_failed_write_keeps_the_previous_pair(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _saved_ids, _write_cache

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._old_pair(d)
            self.fail = True
            self.assertIsNone(_write_cache(d, "fp", [1, 2], 500, 0, incoming=500, keep=set()))
            self.assertEqual(_saved_ids(d, "fp"), [1])
            self.assertEqual((d / "fp.safetensors").read_bytes(), b"O" * 1000)
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["fp.json", "fp.safetensors"])

    def test_floor_counts_old_and_new_snapshot_together(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock

        import manthan_mlx_server as srv

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._old_pair(d, 1000)
            # 5,500 free, 1,000 incoming, floor 5,000: crediting the old file (as if the write
            # replaced it in place) would allow the write; the atomic write needs both on disk.
            with mock.patch.object(srv, "_disk_free_bytes", return_value=5500):
                self.assertIsNone(srv._write_cache(d, "fp", [1, 2], 1000, 0, free_floor=5000, incoming=1000, keep=set()))
            self.assertEqual(self.calls, [])
            self.assertEqual(srv._saved_ids(d, "fp"), [1])
            with mock.patch.object(srv, "_disk_free_bytes", return_value=6000):
                self.assertEqual(srv._write_cache(d, "fp", [1, 2], 1000, 0, free_floor=5000, incoming=1000, keep=set()), 1000)

    def test_budget_counts_the_snapshot_being_replaced(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _write_cache

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self._old_pair(d, 1000)
            (d / "other.safetensors").write_bytes(b"o" * 1000)
            (d / "other.json").write_text(json.dumps({"fingerprint": "other", "tokens": 1, "ids": [1]}))
            # Budget 2,200 with 1,000 incoming: old fp (1,000) + incoming (1,000) + other (1,000)
            # is over, so the other conversation is evicted before the write starts.
            _write_cache(d, "fp", [1, 2], 1000, 2200, incoming=1000, keep=set())
            self.assertFalse((d / "other.json").exists())
            self.assertTrue((d / "fp.json").exists())


class DiskCacheBudgetTest(unittest.TestCase):
    """--disk-cache-bytes / --disk-free-floor-bytes: snapshots on disk stay bounded (RC16, 9 Dec)."""

    def _write(self, directory, stem: str, ids: list[int], size: int, used: float) -> None:
        import os

        (directory / f"{stem}.safetensors").write_bytes(b"\0" * size)
        meta = directory / f"{stem}.json"
        meta.write_text(json.dumps({"fingerprint": stem, "tokens": len(ids), "ids": ids}))
        os.utime(meta, (used, used))

    def _total(self, directory) -> int:
        return sum(p.stat().st_size for p in directory.iterdir())

    def test_args_default_and_parse(self) -> None:
        import sys
        from manthan_mlx_server import _args

        argv = sys.argv
        try:
            sys.argv = ["s", "--model", "m", "--model-id", "x", "--cache-dir", "/tmp/c"]
            self.assertEqual(_args().disk_cache_bytes, 2 * 1024**3)
            self.assertEqual(_args().disk_free_floor_bytes, 16 * 1024**3)
            sys.argv += ["--disk-cache-bytes", "1000", "--disk-free-floor-bytes", "0"]
            self.assertEqual(_args().disk_cache_bytes, 1000)
            self.assertEqual(_args().disk_free_floor_bytes, 0)
        finally:
            sys.argv = argv

    def test_plan_evicts_least_recently_used_conversation_first(self) -> None:
        from manthan_mlx_contract import plan_disk_cache_evictions

        entries = [
            ("old.json", "old", 100, 1.0),
            ("old.prev.json", "old", 100, 0.5),
            ("mid.json", "mid", 100, 5.0),
            ("mid.prev2.json", "mid", 100, 2.0),
            ("act.json", "act", 100, 9.0),
            ("act.prev.json", "act", 100, 8.0),
        ]
        # Room for one more 100-byte file in 400: drop three, the oldest conversation
        # first (its fallback before its newest), then the next one's fallback.
        drop = plan_disk_cache_evictions(entries, "act", {"act.json"}, 400, 100)
        self.assertEqual(drop, ["old.prev.json", "old.json", "mid.prev2.json"])
        # Disabled bound drops nothing.
        self.assertEqual(plan_disk_cache_evictions(entries, "act", set(), 0, 100), [])

    def test_plan_active_keeps_newest_and_base_and_keep(self) -> None:
        from manthan_mlx_contract import plan_disk_cache_evictions

        entries = [
            ("a.json", "a", 100, 9.0),
            ("a.base.json", "a", 100, 9.0),
            ("a.prev.json", "a", 100, 8.0),
            ("a.prev2.json", "a", 100, 7.0),
            ("a.side.json", "a", 100, 9.5),
        ]
        drop = plan_disk_cache_evictions(entries, "a", {"a.side.json"}, 1, 0)
        # Fallbacks go, prev2 before prev; newest, base and the kept side slot stay.
        self.assertEqual(drop, ["a.prev2.json", "a.prev.json"])

    def test_bound_holds_across_many_writes_and_fingerprints(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _enforce_disk_budget, _saved_ids

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            budget = 5000
            t = 100.0
            for turn in range(30):
                fp = f"fp{turn % 4}"
                # A turn writes the new snapshot after making room for it.
                _enforce_disk_budget(directory, fp, budget, 600, {fp})
                for stem in (fp, f"{fp}.base", f"{fp}.prev", f"{fp}.prev2"):
                    t += 1
                    self._write(directory, stem, [1, 2, turn], 500, t)
                _enforce_disk_budget(directory, fp, budget, 0, {fp})
                self.assertLessEqual(self._total(directory), budget)
                # The conversation just written can still restore its newest snapshot.
                self.assertEqual(_saved_ids(directory, fp), [1, 2, turn])
                self.assertEqual(_saved_ids(directory, f"{fp}.base"), [1, 2, turn])

    def test_active_restore_stems_survive_and_lru_order(self) -> None:
        import tempfile
        from pathlib import Path

        from manthan_mlx_server import _enforce_disk_budget, _saved_ids, _touch_cache_stem

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write(directory, "a", [1], 1000, 10.0)
            self._write(directory, "b", [1], 1000, 20.0)
            self._write(directory, "c", [1], 1000, 30.0)
            self._write(directory, "act", [1, 2], 1000, 40.0)
            self._write(directory, "act.prev2", [1], 1000, 41.0)
            # Restoring `a` makes it the most recently used conversation.
            _touch_cache_stem(directory, "a")
            _enforce_disk_budget(directory, "act", 3200, 0, {"act", "act.prev2"})
            # b (oldest), then c, are evicted; the restored `a` stays, and so do the
            # active stems in keep.
            self.assertEqual(_saved_ids(directory, "b"), [])
            self.assertEqual(_saved_ids(directory, "c"), [])
            self.assertEqual(_saved_ids(directory, "a"), [1])
            self.assertEqual(_saved_ids(directory, "act"), [1, 2])
            self.assertEqual(_saved_ids(directory, "act.prev2"), [1])

    def test_free_disk_floor_skips_write_without_raising(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock

        import manthan_mlx_server as server
        from manthan_mlx_contract import disk_write_allowed

        self.assertTrue(disk_write_allowed(100, 10, 0))
        self.assertTrue(disk_write_allowed(100, 10, 90))
        self.assertFalse(disk_write_allowed(100, 11, 90))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._write(directory, "fp", [1, 2], 10, 5.0)
            with mock.patch.object(server, "_disk_free_bytes", return_value=1000):
                out = server._write_cache(
                    directory, "fp", [1, 2, 3], object(), 0, free_floor=2000, incoming=500
                )
            self.assertIsNone(out)
            # The previous snapshot is untouched and still a matching pair.
            self.assertEqual(server._saved_ids(directory, "fp"), [1, 2])


class ChatTemplateFileTest(unittest.TestCase):
    """--chat-template-file: a pinned template (Gemma 4: Google's, the one llama.cpp renders)."""

    TOOLS = [{"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}]

    def setUp(self) -> None:
        import manthan_mlx_server as srv

        self.srv = srv
        self.saved = dict(srv.RENDER)
        srv.RENDER["object_arguments"] = False

    def tearDown(self) -> None:
        self.srv.RENDER.clear()
        self.srv.RENDER.update(self.saved)

    class Tok:
        def __init__(self, template: str) -> None:
            self.chat_template = template

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, tools=None, **kw):
            parts = []
            for m in messages:
                for c in m.get("tool_calls") or []:
                    a = c["function"]["arguments"]
                    parts.append(("S:" + a) if isinstance(a, str) else ("O:" + json.dumps(a, sort_keys=True)))
                parts.append(str(m.get("content") or ""))
            return self.chat_template + "|" + "|".join(parts)

    @staticmethod
    def turn(n: int) -> list:
        msgs = [{"role": "user", "content": "fix it"}]
        for i in range(n):
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"t{i}", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": f"ls {i}"})}}],
            })
            msgs.append({"role": "tool", "tool_call_id": f"t{i}", "content": "ok"})
        return msgs

    def _file(self, text: str) -> tuple[str, str]:
        import hashlib
        import tempfile

        fd = tempfile.NamedTemporaryFile("w", suffix=".jinja", delete=False, encoding="utf-8")
        fd.write(text)
        fd.close()
        self.addCleanup(lambda: __import__("os").unlink(fd.name))
        return fd.name, hashlib.sha256(text.encode()).hexdigest()

    def _fp(self, tok, messages) -> str:
        body = {"chat_template_kwargs": {"enable_thinking": True}}
        return cache_fingerprint("gemma-4-26b-a4b", "745a97a7", tok.chat_template, self.TOOLS, "0", self.srv._render_kwargs(body))

    def test_file_changes_the_render_and_the_fingerprint(self) -> None:
        conv = self.Tok("CONVERSION")
        pinned = self.Tok("CONVERSION")
        msgs = self.turn(1)
        before = self.srv._apply_template(conv, msgs, self.TOOLS, {}, generation=False)
        self.assertEqual(before, 'CONVERSION|fix it|S:{"command": "ls 0"}||ok')
        path, sha = self._file("GOOGLE")
        self.assertEqual(self.srv._use_chat_template_file(pinned, path, sha), "GOOGLE")
        after = self.srv._apply_template(pinned, msgs, self.TOOLS, {}, generation=False)
        # llama.cpp's func_args_not_string: the template gets the object, not the JSON text.
        self.assertEqual(after, 'GOOGLE|fix it|O:{"command": "ls 0"}||ok')
        self.assertNotEqual(self._fp(conv, msgs), self._fp(pinned, msgs))
        # The caller's messages are not changed in place.
        self.assertIsInstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)

    def test_fingerprint_is_constant_across_turns(self) -> None:
        tok = self.Tok("CONVERSION")
        path, sha = self._file("GOOGLE")
        self.srv._use_chat_template_file(tok, path, sha)
        fps = {self._fp(tok, self.turn(n)) for n in (1, 2, 3)}
        self.assertEqual(len(fps), 1)
        # History is a pure append: turn n's render is a prefix of turn n+1's.
        r1 = self.srv._apply_template(tok, self.turn(1), self.TOOLS, {}, generation=False)
        r2 = self.srv._apply_template(tok, self.turn(2), self.TOOLS, {}, generation=False)
        self.assertTrue(r2.startswith(r1))

    def test_wrong_sha256_refuses_to_start(self) -> None:
        tok = self.Tok("CONVERSION")
        path, _ = self._file("GOOGLE")
        with self.assertRaises(SystemExit):
            self.srv._use_chat_template_file(tok, path, "0" * 64)
        self.assertEqual(tok.chat_template, "CONVERSION")
        self.assertFalse(self.srv.RENDER["object_arguments"])

    def test_builtin_python_renderer_is_refused(self) -> None:
        tok = self.Tok("CONVERSION")
        tok._chat_template = lambda *a, **k: "x"
        path, sha = self._file("GOOGLE")
        with self.assertRaises(SystemExit):
            self.srv._use_chat_template_file(tok, path, sha)

    def test_without_the_file_other_models_render_unchanged(self) -> None:
        self.srv.RENDER["object_arguments"] = False
        msgs = self.turn(2)
        self.assertIs(self.srv._template_messages(msgs), msgs)
        qwen = self.Tok("QWEN")
        self.assertEqual(
            self.srv._apply_template(qwen, msgs, self.TOOLS, {}, generation=False),
            'QWEN|fix it|S:{"command": "ls 0"}||ok|S:{"command": "ls 1"}||ok',
        )

    def test_arguments_that_are_not_json_stay_as_sent(self) -> None:
        self.srv.RENDER["object_arguments"] = True
        msgs = [{"role": "assistant", "tool_calls": [{"function": {"name": "Bash", "arguments": '{"command": "ls'}}]}]
        self.assertEqual(self.srv._template_messages(msgs)[0]["tool_calls"][0]["function"]["arguments"], '{"command": "ls')

    def test_flag_defaults_off(self) -> None:
        import sys

        argv = sys.argv
        try:
            sys.argv = ["s", "--model", "m", "--model-id", "x", "--cache-dir", "/tmp/c"]
            a = self.srv._args()
            self.assertEqual((a.chat_template_file, a.chat_template_sha256), ("", ""))
            sys.argv += ["--chat-template-file", "/p/t.jinja", "--chat-template-sha256", "ab"]
            a = self.srv._args()
            self.assertEqual((a.chat_template_file, a.chat_template_sha256), ("/p/t.jinja", "ab"))
        finally:
            sys.argv = argv


class ParseAfterToolCallTest(unittest.TestCase):
    """Qwen3-Coder XML (Qwen3.5/3.6) and gpt-oss Harmony, parsed after generation."""

    QWEN_TEMPLATE = (
        "{%- if tools %}<tools>{% endif %}<think>"
        "{{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}"
        "{{- '<parameter=' + args_name + '>\\n' }}"
    )
    HARMONY_TEMPLATE = "<|start|>assistant<|channel|>analysis<|message|>{{ m.thinking }}<|end|>"
    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"},
                        "ratio": {"type": "number"},
                        "background": {"type": "boolean"},
                        "env": {"type": "object"},
                        "argv": {"type": "array"},
                        "label": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                        "tag": {"oneOf": [{"type": "string"}, {"type": "null"}]},
                        "mode": {"enum": ["a", "b"]},
                        "free": {},
                    },
                    "required": ["command"],
                },
            },
        },
    ]

    def qwen(self, **extra) -> Constraint:
        c = constraint_from_body({"tools": self.TOOLS, **extra}, self.QWEN_TEMPLATE)
        self.assertEqual(c.kind, "qwen_xml_tool")
        return c

    def harmony(self, **extra) -> Constraint:
        c = constraint_from_body({"tools": self.TOOLS, **extra}, self.HARMONY_TEMPLATE)
        self.assertEqual(c.kind, "harmony")
        return c

    @staticmethod
    def call(name: str, **params: str) -> str:
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
        return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"

    def assert_stream_is_prefix(self, text: str, parts) -> None:
        """Every streamed reasoning/content is a prefix of the next and of the final one."""
        prev_r, prev_c = "", ""
        for k in range(1, len(text) + 1):
            r, ct, _ = parts(text[:k], False)
            self.assertTrue(r.startswith(prev_r), (k, r, prev_r))
            self.assertTrue(ct.startswith(prev_c), (k, ct, prev_c))
            prev_r, prev_c = r, ct
        r, ct, _ = parts(text, True)
        self.assertTrue(r.startswith(prev_r))
        self.assertTrue(ct.startswith(prev_c))

    def test_family_predicates_follow_llama_dispatch(self) -> None:
        self.assertTrue(is_qwen3_coder_xml_template(self.QWEN_TEMPLATE))
        self.assertFalse(is_qwen3_coder_xml_template("{{ '<tool_call>' }}{\"name\": ...}"))
        self.assertFalse(
            is_qwen3_coder_xml_template(
                self.QWEN_TEMPLATE + "{{ '<tool_call><function=' ~ tool_call.name ~ '>' }}"
            )
        )
        self.assertTrue(is_harmony_template(self.HARMONY_TEMPLATE))
        self.assertFalse(is_harmony_template(self.HARMONY_TEMPLATE + "<|constrain|>xml"))
        self.assertFalse(is_harmony_template("<|im_start|>assistant"))

    def test_other_families_keep_their_constraint(self) -> None:
        qwen3_json = "{{ '<tool_call>\\n' }}{\"name\": <function-name>, \"arguments\": <args-json-object>}"
        gemma = "<|tool_call>call:{{ name }}<tool_call|>"
        body = {"tools": self.TOOLS}
        self.assertEqual(constraint_from_body(body, qwen3_json).kind, "auto")
        self.assertEqual(constraint_from_body({**body, "tool_choice": "required"}, qwen3_json).kind, "tool")
        self.assertEqual(constraint_from_body(body, gemma).kind, "gemma_tool")
        self.assertEqual(constraint_from_body({"messages": []}, qwen3_json).kind, "none")
        # Qwen JSON text is still parsed by the JSON path, not the XML one.
        c = constraint_from_body({**body, "tool_choice": "required"}, qwen3_json)
        text = '<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
        self.assertEqual(tool_call_from_text(text, c), {"name": "Bash", "arguments": '{"command": "ls"}'})
        self.assertEqual(tool_calls_from_text(text, c), [{"name": "Bash", "arguments": '{"command": "ls"}'}])
        # The XML form under a JSON-template model is not a call.
        self.assertIsNone(tool_call_from_text(self.call("Bash", command="ls"), constraint_from_body(body, qwen3_json)))
        # Default tool index is unchanged on the wire.
        chunk = json.loads(sse_chunk("c", "m", tool_call={"name": "Bash", "arguments": "{}"})[6:])
        self.assertEqual(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0)

    def test_qwen_multiple_calls_and_visible_text(self) -> None:
        c = self.qwen()
        text = (
            "<think>\nI need two calls.\n</think>\n\nLet me look.\n\n"
            + self.call("Bash", command="ls -la")
            + "\n"
            + self.call("Write", file_path="/tmp/a.txt", content="hi")
        )
        reasoning, content, calls = message_parts(text, c, final=True)
        self.assertEqual(reasoning, "I need two calls.")
        self.assertEqual(content, "Let me look.")
        self.assertEqual(
            calls,
            [
                {"name": "Bash", "arguments": '{"command":"ls -la"}'},
                {"name": "Write", "arguments": '{"file_path":"/tmp/a.txt","content":"hi"}'},
            ],
        )
        self.assertEqual(finish_reason_for(text, c), "tool_calls")
        self.assertEqual(tool_call_from_text(text, c), calls[0])
        self.assert_stream_is_prefix(text, lambda t, f: message_parts(t, c, final=f))
        # parallel_tool_calls false keeps the first call only.
        one = self.qwen(parallel_tool_calls=False)
        self.assertEqual(tool_calls_from_text(text, one), calls[:1])

    def test_qwen_tool_call_ends_an_open_thought(self) -> None:
        c = self.qwen()
        text = "Planning the edit." + self.call("Bash", command="pwd")
        reasoning, content, calls = message_parts(text, c, opened=True, final=True)
        self.assertEqual((reasoning, content), ("Planning the edit.", ""))
        self.assertEqual(calls, [{"name": "Bash", "arguments": '{"command":"pwd"}'}])

    def test_qwen_tricky_values(self) -> None:
        c = self.qwen()
        code = (
            "<html>\n<body>\n  <p>a &lt; b</p>\n</body>\n</html>\n"
            "The XML form ends a value with </parameter> and a call with </tool_call>.\n"
            "  indented line\n"
        )
        text = (
            "<tool_call>\n<function=Write>\n<parameter=file_path>\n/x/doc.md\n</parameter>\n"
            f"<parameter=content>\n{code}\n</parameter>\n</function>\n</tool_call>"
        )
        calls = tool_calls_from_text(text, c)
        self.assertEqual(len(calls), 1)
        args = json.loads(calls[0]["arguments"])
        self.assertEqual(args, {"file_path": "/x/doc.md", "content": code})
        # An empty string value and a value that is only a newline.
        empty = "<tool_call>\n<function=Write>\n<parameter=file_path>\n/e\n</parameter>\n<parameter=content>\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(json.loads(tool_calls_from_text(empty, c)[0]["arguments"])["content"], "")

    def test_qwen_schema_type_coercion(self) -> None:
        c = self.qwen()
        text = self.call(
            "Bash",
            command="true",
            timeout="120",
            ratio="0.5",
            background="false",
            env='{"A": "1", "B": [2]}',
            argv='["-l", "-a"]',
            label="7",
            tag="null",
            mode="b",
            free="42",
            extra="99",
        )
        args = json.loads(tool_calls_from_text(text, c)[0]["arguments"])
        self.assertEqual(
            args,
            {
                "command": "true",
                "timeout": 120,
                "ratio": 0.5,
                "background": False,
                "env": {"A": "1", "B": [2]},
                "argv": ["-l", "-a"],
                "label": 7,
                "tag": None,
                "mode": "b",
                "free": "42",
                "extra": "99",
            },
        )
        # A value that is not the schema's type stays the text as written.
        bad = json.loads(tool_calls_from_text(self.call("Bash", command="ls", timeout="soon", label="x y"), c)[0]["arguments"])
        self.assertEqual((bad["timeout"], bad["label"]), ("soon", "x y"))
        self.assertEqual(xml_argument_value("2.0", {"type": "integer"}), 2)
        self.assertEqual(xml_argument_value("2.5", {"type": "integer"}), "2.5")
        self.assertEqual(xml_argument_value("[1]", {"type": ["array", "null"]}), [1])

    def test_qwen_unterminated_call_is_not_announced(self) -> None:
        c = self.qwen()
        cut = "Checking.\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -la"
        _r, content, calls = message_parts(cut, c)
        self.assertEqual((content, calls), ("Checking.", []))
        _r, content, calls = message_parts(cut, c, final=True)
        self.assertEqual(calls, [])
        self.assertEqual(content, cut)
        self.assertIsNone(tool_call_from_text(cut, c))
        self.assertEqual(finish_reason_for(cut, c), "stop")
        self.assert_stream_is_prefix(cut, lambda t, f: message_parts(t, c, final=f))
        # Closed but missing a required argument, or naming an unknown tool.
        for text in (self.call("Write", file_path="/a"), self.call("Grep", pattern="x")):
            self.assertEqual(tool_calls_from_text(text, c), [])
            self.assertEqual(message_parts(text, c, final=True)[1], text)
        # A finished call followed by a cut one: the first is reported.
        two = self.call("Bash", command="ls") + "\n<tool_call>\n<function=Bash>\n<parameter=comm"
        self.assertEqual(tool_calls_from_text(two, c), [{"name": "Bash", "arguments": '{"command":"ls"}'}])

    def test_qwen_held_tail_is_released_at_the_end(self) -> None:
        c = self.qwen()
        self.assertEqual(message_parts("Use a <tool_c", c)[1], "Use a ")
        self.assertEqual(message_parts("Use a <tool_c", c, final=True)[1], "Use a <tool_c")
        self.assertEqual(message_parts("Done.\n\n", c)[1], "Done.")
        self.assertEqual(message_parts("Done.\n\n", c, final=True)[1], "Done.\n\n")

    def test_harmony_reasoning_and_call(self) -> None:
        c = self.harmony()
        # As mlx-lm detokenizes: specials kept, the EOS `<|call|>` not in the text.
        text = (
            "<|channel|>analysis<|message|>User wants the listing. Use Bash.<|end|>"
            "<|start|>assistant<|channel|>commentary to=functions.Bash <|constrain|>json"
            '<|message|>{"command":"ls -la","timeout":30}'
        )
        reasoning, content, calls = message_parts(text, c, final=True)
        self.assertEqual(reasoning, "User wants the listing. Use Bash.")
        self.assertEqual(content, "")
        self.assertEqual(calls, [{"name": "Bash", "arguments": '{"command":"ls -la","timeout":30}'}])
        self.assertEqual(finish_reason_for(text, c), "tool_calls")
        self.assert_stream_is_prefix(text, lambda t, f: message_parts(t, c, final=f))
        # Recipient in the role header, and a closing `<|call|>` if it is kept.
        role = (
            "<|channel|>analysis<|message|>x<|end|>"
            '<|start|>assistant to=functions.Write<|channel|>commentary json<|message|>{"file_path":"/a","content":"b"}<|call|>'
        )
        self.assertEqual(tool_calls_from_text(role, c), [{"name": "Write", "arguments": '{"file_path":"/a","content":"b"}'}])

    def test_harmony_final_channel_is_content(self) -> None:
        c = self.harmony()
        text = (
            "<|channel|>analysis<|message|>Think one.<|end|>"
            "<|start|>assistant<|channel|>analysis<|message|> Think two.<|end|>"
            "<|start|>assistant<|channel|>commentary<|message|>Preamble. <|end|>"
            "<|start|>assistant<|channel|>final<|message|>The answer is 4."
        )
        reasoning, content, calls = message_parts(text, c, final=True)
        self.assertEqual(reasoning, "Think one. Think two.")
        self.assertEqual(content, "Preamble. The answer is 4.")
        self.assertEqual(calls, [])
        self.assertEqual(finish_reason_for(text, c), "stop")
        self.assert_stream_is_prefix(text, lambda t, f: message_parts(t, c, final=f))
        # Without tools the channels still split, and nothing is a call.
        plain = constraint_from_body({"messages": []}, self.HARMONY_TEMPLATE)
        self.assertEqual(plain.kind, "harmony")
        self.assertEqual(message_parts(text, plain, final=True)[:2], (reasoning, content))

    def test_harmony_unparsed_calls(self) -> None:
        c = self.harmony()
        head = "<|channel|>analysis<|message|>r<|end|><|start|>assistant<|channel|>commentary to=functions.Bash <|constrain|>json<|message|>"
        cut = head + '{"command":"ls'
        self.assertEqual(message_parts(cut, c), ("r", "", []))
        reasoning, content, calls = message_parts(cut, c, final=True)
        self.assertEqual(calls, [])
        self.assertEqual(content, cut[len("<|channel|>analysis<|message|>r<|end|>") :])
        self.assertEqual(finish_reason_for(cut, c), "stop")
        # Unknown function or another recipient: dropped, as llama's unsolicited rule.
        unknown = head.replace("functions.Bash", "functions.Grep") + '{"pattern":"x"}<|call|>'
        self.assertEqual(message_parts(unknown, c, final=True), ("r", "", []))
        browser = head.replace("functions.Bash", "browser.search") + '{"q":"x"}<|call|>'
        self.assertEqual(message_parts(browser, c, final=True), ("r", "", []))
        # tool_choice none: no call is reported.
        off = self.harmony(tool_choice="none")
        self.assertEqual(tool_calls_from_text(head + '{"command":"ls"}', off), [])


if __name__ == "__main__":
    unittest.main()


class ObjectArgumentsProbeTest(unittest.TestCase):
    """llama.cpp's requires_object_arguments probe, decided once from the template.
    The fakes stand in for jinja templates (the gate Python has no jinja2)."""

    class MappingTok:
        """Qwen3.5 / Qwen3.6 style: `for k, v in arguments|items` fails on a string."""

        chat_template = "mapping"

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, tools=None, **kw):
            out = []
            for m in messages:
                for c in m.get("tool_calls") or []:
                    args = c["function"]["arguments"]
                    out.append("".join(f"<parameter={k}>{v}</parameter>" for k, v in args.items()))
                out.append(str(m.get("content") or ""))
            return "".join(out)

    class PlainTok:
        """Prints arguments as given: a string as is, an object as JSON."""

        chat_template = "plain"

        def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, tools=None, **kw):
            out = []
            for m in messages:
                for c in m.get("tool_calls") or []:
                    a = c["function"]["arguments"]
                    out.append(a if isinstance(a, str) else json.dumps(a))
                out.append(str(m.get("content") or ""))
            return "".join(out)

    def test_mapping_template_needs_objects(self) -> None:
        import manthan_mlx_server as srv

        self.assertTrue(srv.template_requires_object_arguments(self.MappingTok()))

    def test_string_template_keeps_strings(self) -> None:
        import manthan_mlx_server as srv

        self.assertFalse(srv.template_requires_object_arguments(self.PlainTok()))

    def test_follow_up_after_a_tool_call_renders_with_objects(self) -> None:
        import manthan_mlx_server as srv

        saved = dict(srv.RENDER)
        try:
            msgs = [
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": "ls"})}}]},
                {"role": "tool", "tool_call_id": "a", "content": "ok"},
            ]
            srv.RENDER["object_arguments"] = False
            with self.assertRaises(AttributeError):
                self.MappingTok().apply_chat_template(srv._template_messages(msgs))
            srv.RENDER["object_arguments"] = True
            out = self.MappingTok().apply_chat_template(srv._template_messages(msgs))
            self.assertIn("<parameter=command>ls</parameter>", out)
            # The client's messages are not mutated (history stays a pure append).
            self.assertIsInstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)
        finally:
            srv.RENDER.clear()
            srv.RENDER.update(saved)


class CallerScopedSnapshotTest(unittest.TestCase):
    """Caller cache scope on the MLX server (17 Dec 2026).

    Drives `_handle_chat` (warm request, max_tokens 0) with the model, tokenizer and KV calls stubbed, so no Metal and
    no model: the real fingerprint, snapshot lookup (`_load_saved`) and store-stem code decide what is restored.
    `cache_salt` is the agent's caller scope; a shared machine's job without a valid scope arrives with
    `cache_prompt: false` and a fresh salt.
    """

    class Layer:
        def __init__(self, offset: int) -> None:
            self.offset = offset

    def setUp(self) -> None:
        import argparse
        import tempfile
        from unittest import mock

        import manthan_mlx_server as srv

        self.srv = srv
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.saved_ram = dict(srv.RAM)
        srv.RAM.clear()
        self.addCleanup(lambda: (srv.RAM.clear(), srv.RAM.update(self.saved_ram)))
        self.saved_state = dict(srv.STATE)
        self.addCleanup(lambda: (srv.STATE.clear(), srv.STATE.update(self.saved_state)))
        self.args = argparse.Namespace(
            model_id="m", revision="r", kv_bits=0, ctx=4096, cache_dir=self.tmp.name
        )
        self.persisted: list[tuple[str, int]] = []
        self.loads: list[bool] = []
        real_load = srv._load_saved

        def load(cache_dir, fp, use_cache, prompt):
            self.loads.append(use_cache)
            return real_load(cache_dir, fp, use_cache, prompt)

        def persist(cache_dir, stem, ids, cache_obj, args, rotate=True):
            self.persisted.append((stem, len(ids)))
            srv.RAM[stem] = (0, [self.Layer(len(ids))], 0, list(ids))

        def prefill(model, tokens, cache_obj, progress, keep):
            return [self.Layer(keep + len(tokens))]

        for name, fn in {
            "_apply_template": lambda tok, messages, tools, body, generation=True: "".join(
                str(m.get("content") or "") for m in messages
            ),
            "_encode": lambda tok, text: [ord(c) for c in text],
            "_base_prefix_tokens": lambda tok, messages, tools, body: [],
            "_engine_identity": lambda args: "engine-test",
            "_ensure_cache": lambda model, cache_obj: cache_obj if cache_obj is not None else [self.Layer(0)],
            "_clone_cache": lambda cache_obj: [self.Layer(cache_obj[0].offset)],
            "_prefill_prefix": prefill,
            "_persist_prompt_cache": persist,
            "_load_saved": load,
        }.items():
            patcher = mock.patch.object(srv, name, fn)
            patcher.start()
            self.addCleanup(patcher.stop)

    class Tok:
        chat_template = "tmpl"

    def chat(self, text: str, **extra) -> int:
        """One warm request; returns the tokens restored from a snapshot (the engine's cache_n)."""
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 0, **extra}
        out: list[str] = []
        status, err = self.srv._handle_chat(body, self.args, object(), self.Tok(), out.append)
        self.assertEqual(status, 200, err)
        return int(self.srv.STATE["cache"])

    SECRET = "x" * 400
    A = "cs1:" + "a" * 32
    B = "cs1:" + "b" * 32

    def test_other_caller_restores_nothing_same_caller_reuses(self) -> None:
        self.assertEqual(self.chat(self.SECRET + "alice-1", cache_salt=self.A), 0)
        # Bob sends the same prefix: Alice's snapshot is in another family, nothing is restored.
        self.assertEqual(self.chat(self.SECRET + "bob-1", cache_salt=self.B), 0)
        # Alice's next turn extends her own prompt and reuses her snapshot.
        self.assertGreater(self.chat(self.SECRET + "alice-1" + "more", cache_salt=self.A), len(self.SECRET))

    def test_salt_is_in_the_fingerprint_and_absent_salt_keeps_the_old_one(self) -> None:
        self.chat("hello world", cache_salt=self.A)
        fp_a = self.srv.STATE["fp"]
        self.chat("hello world")
        fp_plain = self.srv.STATE["fp"]
        self.assertNotEqual(fp_a, fp_plain)
        self.assertEqual(
            fp_plain, cache_fingerprint("m", "r", "tmpl", None, "0", None, engine="engine-test")
        )
        self.assertEqual(
            fp_a, cache_fingerprint("m", "r", "tmpl", None, "0", None, engine="engine-test", cache_salt=self.A)
        )

    def test_no_reuse_job_restores_and_saves_nothing(self) -> None:
        # A snapshot exists for the unsalted family and for Alice.
        self.chat(self.SECRET + "1")
        self.chat(self.SECRET + "1", cache_salt=self.A)
        saved_before = list(self.persisted)
        # Shared machine, job without a valid scope: cache_prompt false and a fresh salt (agent engineCacheRequest).
        for salt in (None, "cs1:nr-" + "0" * 32):
            extra = {"cache_prompt": False, **({"cache_salt": salt} if salt else {})}
            self.assertEqual(self.chat(self.SECRET + "1" + "2", **extra), 0)
            self.assertIs(self.loads[-1], False)
        self.assertEqual(self.persisted, saved_before)
