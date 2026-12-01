import gzip
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from contra.data import load_documents, load_techqa


def jsonl(*records):
    return "".join(f"{json.dumps(record)}\n" for record in records)


def add_gzip(archive, name, text):
    contents = gzip.compress(text.encode("utf-8"))
    info = tarfile.TarInfo(f"RealContextBench/applications/techqa/{name}")
    info.size = len(contents)
    archive.addfile(info, io.BytesIO(contents))


class TechQADataTests(unittest.TestCase):
    def test_full_and_limited_corpora_preserve_document_context_and_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "benchmark.tar"
            with tarfile.open(path, "w") as archive:
                add_gzip(archive, "documents.jsonl.gz", jsonl(
                    {"document_id": "distractor", "title": "Unlabeled"},
                    {"document_id": "beta", "title": "Beta product"},
                    {"document_id": "alpha", "title": "Alpha product"},
                ))
                add_gzip(archive, "chunks.jsonl.gz", jsonl(
                    {"chunk_id": "beta:1", "document_id": "beta", "chunk_index": 1, "text": "Settings"},
                    {"chunk_id": "alpha:0", "document_id": "alpha", "chunk_index": 0, "text": "Setup"},
                    {"chunk_id": "beta:0", "document_id": "beta", "chunk_index": 0, "text": "Context"},
                    {"chunk_id": "other:0", "document_id": "distractor", "chunk_index": 0, "text": "Noise"},
                ))
                add_gzip(archive, "queries.jsonl.gz", jsonl(
                    {"query_id": "q1", "query": "Alpha installation?"},
                    {"query_id": "q2", "query": "Beta configuration?"},
                    {"query_id": "q3", "query": "Shared configuration?"},
                ))
                add_gzip(archive, "qrels.tsv.gz", (
                    "q1\t0\talpha:0\t1\n"
                    "q2\t0\tbeta:1\t1\n"
                    "q3\t0\tbeta:1\t1\n"
                    "q3\t0\talpha:0\t1\n"
                    "q3\t0\tother:0\t0\n"
                ))

            complete = load_techqa(path)
            self.assertEqual([chunk.id for chunk in complete.chunks], ["other:0", "beta:0", "beta:1", "alpha:0"])
            self.assertEqual(complete.relevant[-1], {"beta:1", "alpha:0"})

            limited = load_techqa(path, max_documents=1)
            self.assertEqual([chunk.id for chunk in limited.chunks], ["beta:0", "beta:1"])
            self.assertEqual(limited.chunks[0].title, "Beta product")
            self.assertEqual(limited.queries, ["Beta configuration?", "Shared configuration?"])
            self.assertEqual(limited.relevant, [{"beta:1"}, {"beta:1"}])
            self.assertEqual(load_techqa(path, max_documents=1, max_queries=1).queries, ["Beta configuration?"])


class LocalDocumentTests(unittest.TestCase):
    def test_text_and_markdown_have_stable_ids_and_preserve_whitespace(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            nested = directory / "guides"
            nested.mkdir()
            (nested / "guide.MD").write_text("# Actual title\n\nLook here.\n", encoding="utf-8-sig")
            (directory / "another.txt").write_text("Words\nwith\twhitespace too\n", encoding="utf-8")
            (directory / "ignore.json").write_text("{}", encoding="utf-8")
            chunks = load_documents(directory, chunk_words=3)

        self.assertEqual([chunk.id for chunk in chunks], [
            "another.txt:0", "another.txt:1", "guides/guide.MD:0", "guides/guide.MD:1",
        ])
        self.assertEqual(chunks[0].text, "Words\nwith\twhitespace")
        self.assertEqual(chunks[2].title, "Actual title")
        self.assertEqual(chunks[3].text, "Look here.")


if __name__ == "__main__":
    unittest.main()
