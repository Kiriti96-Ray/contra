import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contra.data import Chunk
from contra.prefixes import PrefixGenerator, _inputs, combine, contextualize


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        document = re.findall(r'<CHUNK index="(\d+)">\n(.*?)\n</CHUNK>', prompt, re.DOTALL)
        target = re.search(r"<TARGET_CHUNK>\n(.*?)\n</TARGET_CHUNK>", prompt, re.DOTALL)[1]
        return {"input_ids": np.zeros((1, sum(len(text) for _, text in document) + len(target))),
                "document": document, "target": target, "settings": kwargs}


class FakeGenerator(PrefixGenerator):
    def __init__(self, max_new_tokens=32):
        super().__init__("test", "test-revision", "cpu", "float32", 512, max_new_tokens)
        self.calls = []

    def generate(self, texts, target):
        self.calls.append((texts, target))
        return "A prefix" if target == 0 else "<NO_CONTEXT>"


class PrefixTests(unittest.TestCase):
    def test_budget_uses_nearby_complete_chunks_in_source_order(self):
        texts = ["far left", "left", "target", "right", "far right"]
        inputs = _inputs(FakeTokenizer(), texts, 2, 21)
        self.assertEqual(inputs["document"], [("1", "left"), ("2", "target"), ("3", "right")])
        self.assertEqual(inputs["target"], "target")
        self.assertFalse(inputs["settings"]["enable_thinking"])
        with self.assertRaisesRegex(ValueError, "target chunk exceeds"):
            _inputs(FakeTokenizer(), texts, 2, 11)

    def test_context_cache_resumes_and_invalidates_on_settings_or_content_changes(self):
        chunks = [Chunk("a1", "a", "Title", "First"), Chunk("a2", "a", "Title", "Second")]
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.sqlite3"
            original = FakeGenerator()
            self.assertEqual(contextualize(chunks, original, cache), (["A prefix\n\nFirst", "Second"], 2))
            self.assertEqual(original.calls, [(["First", "Second"], 0), (["First", "Second"], 1)])
            resumed = FakeGenerator()
            self.assertEqual(contextualize(chunks, resumed, cache), (["A prefix\n\nFirst", "Second"], 0))
            self.assertEqual(resumed.calls, [])
            self.assertEqual(contextualize(chunks, FakeGenerator(64), cache)[1], 2)
            updated = [chunks[0], Chunk("a2", "a", "Title", "Changed")]
            self.assertEqual(contextualize(updated, resumed, cache)[1], 2)

    def test_no_context_and_repeated_text_keep_raw_chunk(self):
        for prefix in ("", "<no_context>", " Raw text "):
            self.assertEqual(combine(prefix, "Raw text"), "Raw text")
