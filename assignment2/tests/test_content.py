"""Offline, lossless tests for trajectory-local content reuse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile
import unittest

from assignment2.content import (
    ContentReuseCache,
    WrappedTool,
    make_delta,
    reconstruct_delta,
    wrap_tools,
)


ROOT = Path(__file__).resolve().parents[3]
SPARTACUS_ROOT = ROOT / "Spartacus"


@dataclass
class FakeTool:
    name: str
    value: str

    @property
    def spec(self):
        return {"schema": {"name": self.name}}

    def run(self, **arguments):
        return self.value


def long_lines(prefix="line", count=120):
    return "".join("%s %03d identifier-%03d value=%d\n" % (prefix, n, n, n * 7) for n in range(count))


class ExactDeltaTests(unittest.TestCase):
    def assert_round_trip(self, base, current):
        edits = make_delta(base, current)
        self.assertEqual(reconstruct_delta(base, edits), current)

    def test_added_removed_replaced_and_reordered_lines(self):
        self.assert_round_trip("a\nb\nc\n", "a\nnew\nc\nlast\n")
        self.assert_round_trip("a\nb\nc\nd\n", "d\nb\na\nc\n")

    def test_changed_numbers_identifiers_and_timestamps(self):
        base = "request=req-1042 count=17 at 2026-12-03T10:11:12Z\n"
        current = "request=req-1043 count=18 at 2026-12-03T10:12:12Z\n"
        self.assert_round_trip(base, current)

    def test_whitespace_sensitive_source_and_no_final_newline(self):
        base = "def f():\n    return 1\n"
        current = "def f():\n\treturn 2"
        self.assert_round_trip(base, current)

    def test_unicode_and_empty_output(self):
        self.assert_round_trip("naïve café ☕\n", "naïve Café 🍵\n")
        self.assert_round_trip("", "")
        self.assert_round_trip("", "inserted without newline")


class ContentCacheTests(unittest.TestCase):
    def cache(self, **kwargs):
        defaults = {"min_output_chars": 100, "min_savings_chars": 20, "threshold": 0.70}
        defaults.update(kwargs)
        return ContentReuseCache(**defaults)

    def test_exact_duplicate_references_earlier_complete_output(self):
        cache = self.cache()
        output = long_lines()
        first = cache.process("read_file", {"path": "a.log"}, output)
        second = cache.process("read_file", {"path": "a.log"}, output)
        self.assertIn('[CONTENT_OUTPUT id=O000001 complete=true identity=read_file({"path":"a.log"})]', first)
        self.assertTrue(first.endswith(output))
        self.assertEqual(cache.events[0].returned_chars, len(first))
        self.assertGreater(cache.events[0].returned_chars, cache.events[0].original_chars)
        self.assertIn("base=O000001", second)
        self.assertIn("byte-for-byte identical", second)
        self.assertEqual(cache.metrics.successful_compressions, 1)
        self.assertEqual(cache.metrics.exact_duplicate_compressions, 1)
        self.assertGreater(cache.metrics.estimated_tool_output_tokens_saved, 0)
        self.assertIsNone(cache.metrics.actual_provider_input_token_savings)

    def test_near_identical_long_output_is_lossless_and_shorter(self):
        cache = self.cache(threshold=0.80)
        base = long_lines()
        current = base.replace("value=350\n", "value=351\n").replace("identifier-090", "identifier-XYZ")
        cache.process("read_file", {"path": "old.conf"}, base)
        returned = cache.process("read_file", {"path": "new.conf"}, current)
        event = cache.events[-1]
        self.assertTrue(event.compressed)
        self.assertFalse(event.exact_duplicate)
        self.assertLess(len(returned), len(current))
        self.assertIn('"replace"', returned)
        self.assertEqual(reconstruct_delta(base, make_delta(base, current)), current)
        self.assertIn('read_file({"path":"old.conf"})', returned)

    def test_reordered_long_lines_remain_exact_when_accepted(self):
        cache = self.cache(threshold=0.50, min_savings_chars=0)
        base_lines = long_lines().splitlines(keepends=True)
        current = "".join(base_lines[10:20] + base_lines[:10] + base_lines[20:])
        base = "".join(base_lines)
        cache.process("read_file", {"path": "a"}, base)
        cache.process("read_file", {"path": "b"}, current)
        if cache.events[-1].compressed:
            self.assertEqual(reconstruct_delta(base, make_delta(base, current)), current)

    def test_similar_but_noncompressible_log_falls_back(self):
        cache = self.cache(threshold=0.40, min_savings_chars=2000)
        base = long_lines("event")
        current = "".join(
            line.replace("value=", "changed-value=") if n % 2 else line
            for n, line in enumerate(base.splitlines(keepends=True))
        )
        cache.process("read_file", {"path": "one.log"}, base)
        returned = cache.process("read_file", {"path": "two.log"}, current)
        self.assertIn("[CONTENT_OUTPUT", returned)
        self.assertTrue(returned.endswith(current))
        self.assertFalse(cache.events[-1].compressed)

    def test_unrelated_short_empty_and_error_outputs_are_unchanged(self):
        cache = self.cache()
        unrelated = long_lines("different")
        self.assertTrue(cache.process("read_file", {"path": "a"}, long_lines()).endswith(long_lines()))
        self.assertTrue(cache.process("read_file", {"path": "b"}, unrelated).endswith(unrelated))
        self.assertEqual(cache.process("read_file", {"path": "short"}, "tiny"), "tiny")
        self.assertEqual(cache.process("read_file", {"path": "empty"}, ""), "")
        error = "ERROR: PermissionError: unavailable"
        self.assertEqual(cache.process("read_file", {"path": "secret"}, error), error)
        self.assertGreaterEqual(cache.metrics.fallback_reasons["short_output"], 1)
        self.assertEqual(cache.metrics.fallback_reasons["error_or_blocked"], 1)

    def test_write_acknowledgments_are_not_compressed(self):
        cache = self.cache(min_output_chars=0)
        ack = "Wrote 900 chars to answer.json"
        self.assertEqual(cache.process("write_file", {"path": "answer.json"}, ack), ack)
        self.assertEqual(cache.process("write_file", {"path": "answer.json"}, ack), ack)
        self.assertEqual(cache.metrics.successful_compressions, 0)

    def test_cache_isolation_and_reference_invalidation(self):
        output = long_lines()
        first, second = self.cache(), self.cache()
        first.process("read_file", {"path": "a"}, output)
        self.assertTrue(second.process("read_file", {"path": "a"}, output).endswith(output))
        self.assertTrue(first.invalidate("O000001", "missing_reference"))
        returned = first.process("read_file", {"path": "a"}, output)
        self.assertTrue(returned.endswith(output))
        self.assertIn("id=O000002", returned)
        self.assertFalse(first.events[-1].compressed)

    def test_context_compaction_invalidates_all_bases(self):
        cache = self.cache()
        output = long_lines()
        cache.process("read_file", {"path": "a"}, output)
        self.assertEqual(cache.invalidate_all(), 1)
        returned = cache.process("read_file", {"path": "a"}, output)
        self.assertTrue(returned.endswith(output))
        self.assertIn("id=O000002", returned)
        self.assertEqual(cache.metrics.fallback_reasons["context_compaction"], 1)

    def test_compressed_outputs_never_form_reference_chains(self):
        cache = self.cache()
        output = long_lines()
        cache.process("read_file", {"path": "base"}, output)
        second = cache.process("read_file", {"path": "second"}, output)
        third = cache.process("read_file", {"path": "third"}, output)
        self.assertIn("current=O000002 base=O000001", second)
        self.assertIn("current=O000003 base=O000001", third)
        self.assertFalse(cache.get_entry("O000002").returned_complete)

    def test_wrapped_and_disabled_tools(self):
        output = long_lines()
        tool = FakeTool("read_file", output)
        cache = self.cache()
        wrapped = wrap_tools({"read_file": tool}, cache)
        self.assertIsInstance(wrapped["read_file"], WrappedTool)
        self.assertTrue(wrapped["read_file"].run(path="a").endswith(output))
        disabled = wrap_tools({"read_file": tool}, cache, enabled=False)
        self.assertIs(disabled["read_file"], tool)
        self.assertEqual(disabled["read_file"].run(path="a"), output)


class SpartacusIntegrationTests(unittest.TestCase):
    def test_mocked_provider_sees_compressed_tool_result(self):
        sys.path.insert(0, str(SPARTACUS_ROOT))
        from spartacus import Harness, provider, security

        output = long_lines()
        replies = iter([
            {"text": "", "tool_calls": [
                {"name": "read_file", "args": {"path": "large.txt"}, "signature": "one"},
                {"name": "read_file", "args": {"path": "large.txt"}, "signature": "two"},
            ], "usage": {"input": 1, "output": 1}},
            {"text": "done", "tool_calls": [], "usage": {"input": 1, "output": 1}},
        ])
        original_complete = provider.complete
        events = []
        try:
            provider.complete = lambda model, system, messages, tools=None: next(replies)
            with tempfile.TemporaryDirectory() as directory:
                Path(directory, "large.txt").write_text(output, encoding="utf-8")
                harness = Harness(
                    workdir=directory, model="mock", policy=security.Policy("yolo"),
                    on_event=lambda kind, payload: events.append((kind, payload)),
                    enable_subagents=False, persist=False,
                )
                harness.tools = {"read_file": harness.tools["read_file"]}
                cache = ContentReuseCache(min_output_chars=100, min_savings_chars=20, threshold=0.70)
                harness.tools = wrap_tools(harness.tools, cache)
                self.assertEqual(harness.run("read twice"), "done")
                tool_messages = [message["text"] for message in harness.messages if message["role"] == "tool"]
                self.assertNotIn("CONTENT_REUSE", tool_messages[0])
                self.assertTrue(tool_messages[0].startswith("[CONTENT_OUTPUT id=O000001"))
                self.assertIn("1\tline 000", tool_messages[0])
                self.assertIn("CONTENT_REUSE", tool_messages[1])
                self.assertEqual(cache.metrics.successful_compressions, 1)
        finally:
            provider.complete = original_complete

    def test_mocked_provider_disabled_reuse_returns_both_originals(self):
        output = long_lines()
        tool = FakeTool("read_file", output)
        cache = ContentReuseCache(min_output_chars=100)
        disabled = wrap_tools({"read_file": tool}, cache, enabled=False)
        self.assertEqual(disabled["read_file"].run(path="a"), output)
        self.assertEqual(disabled["read_file"].run(path="a"), output)
        self.assertEqual(cache.metrics.calls, 0)


if __name__ == "__main__":
    unittest.main()
