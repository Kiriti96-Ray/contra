"""Load benchmark chunks and local text documents for retrieval."""

import gzip
import json
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Benchmark:
    chunks: list[Chunk]
    queries: list[str]
    relevant: list[set[str]]


_DATASET = "JJHou1/RealContextBench"
_DATASET_REVISION = "82952462b9cda60ad1ded4f43f5d30208726e7e2"
_TECHQA_PATH = "RealContextBench/applications/techqa"


def _techqa_lines(archive: tarfile.TarFile, filename: str) -> Iterator[str]:
    path = f"{_TECHQA_PATH}/{filename}"
    try:
        member = archive.getmember(path)
    except KeyError as exc:
        raise ValueError(f"Missing TechQA archive member: {path}") from exc
    if not member.isfile():
        raise ValueError(f"TechQA archive member is not a regular file: {path}")
    with archive.extractfile(member) as compressed:
        with gzip.open(compressed, mode="rt", encoding="utf-8") as lines:
            yield from lines


def load_techqa(
    archive: Path | None = None,
    max_documents: int | None = None,
    max_queries: int | None = None,
) -> Benchmark:
    """Read TechQA and its official chunk-level relevance labels.

    A document limit prioritizes short documents with multiple chunks and a
    relevance label, preserving every chunk from each selected document. The
    query limit retains the first eligible queries in archive order.
    """
    if max_documents is not None and max_documents < 1:
        raise ValueError("max_documents must be positive")
    if max_queries is not None and max_queries < 1:
        raise ValueError("max_queries must be positive")
    if archive is None:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            repo_id=_DATASET,
            filename="RealContextBench.tar",
            repo_type="dataset",
            revision=_DATASET_REVISION,
        )

    relevant_by_query = defaultdict(set)
    with tarfile.open(archive, mode="r:*") as bundle:
        documents = {
            record["document_id"]: record["title"]
            for record in map(json.loads, _techqa_lines(bundle, "documents.jsonl.gz"))
        }
        chunk_rows = list(map(json.loads, _techqa_lines(bundle, "chunks.jsonl.gz")))
        query_rows = list(map(json.loads, _techqa_lines(bundle, "queries.jsonl.gz")))
        for line in _techqa_lines(bundle, "qrels.tsv.gz"):
            query_id, _, chunk_id, relevance = line.rstrip("\r\n").split("\t")
            if int(relevance) > 0:
                relevant_by_query[query_id].add(chunk_id)

    chunk_documents = {record["chunk_id"]: record["document_id"] for record in chunk_rows}
    if len(chunk_documents) != len(chunk_rows):
        raise ValueError("TechQA contains duplicate chunk IDs")
    if not set(chunk_documents.values()) <= documents.keys():
        raise ValueError("TechQA contains a chunk with an unknown document ID")

    gold_ids = set().union(*relevant_by_query.values())
    if not gold_ids <= chunk_documents.keys():
        raise ValueError("TechQA relevance labels reference unknown chunks")
    if not relevant_by_query.keys() <= {record["query_id"] for record in query_rows}:
        raise ValueError("TechQA relevance labels reference unknown queries")
    selected_documents = list(documents)
    if max_documents is not None:
        labeled_documents = {chunk_documents[chunk_id] for chunk_id in gold_ids}
        selected_documents = [doc_id for doc_id in documents if doc_id in labeled_documents]
        chunk_counts = Counter(chunk_documents.values())
        selected_documents.sort(key=lambda doc_id: (chunk_counts[doc_id] == 1, chunk_counts[doc_id]))
        selected_documents = selected_documents[:max_documents]

    document_order = {doc_id: index for index, doc_id in enumerate(selected_documents)}
    selected_rows = [record for record in chunk_rows if record["document_id"] in document_order]
    selected_rows.sort(key=lambda record: (document_order[record["document_id"]], record["chunk_index"]))
    chunks = [
        Chunk(record["chunk_id"], record["document_id"], documents[record["document_id"]], record["text"])
        for record in selected_rows
    ]

    chunk_ids = {chunk.id for chunk in chunks}
    queries = []
    relevant = []
    for record in query_rows:
        matched = relevant_by_query.get(record["query_id"], set()) & chunk_ids
        if matched:
            queries.append(record["query"])
            relevant.append(matched)
        if max_queries is not None and len(queries) == max_queries:
            break
    if not queries:
        raise ValueError("TechQA contains no queries with relevance labels in the selected corpus")
    return Benchmark(chunks, queries, relevant)


def load_documents(directory: Path, chunk_words: int) -> list[Chunk]:
    """Split UTF-8 Markdown and text files into ordered, non-overlapping chunks."""
    if chunk_words < 1:
        raise ValueError("chunk_words must be positive")
    if not directory.is_dir():
        raise ValueError(f"Documents directory does not exist: {directory}")

    chunks = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".txt", ".md"} or path.is_symlink() or not path.is_file():
            continue
        document_id = path.relative_to(directory).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        title = path.stem
        if path.suffix.lower() == ".md":
            heading = re.match(r"#[ \t]+([^\n]+)", source.lstrip())
            if heading:
                title = heading[1].strip() or title

        words = list(re.finditer(r"\S+", source))
        for index, start in enumerate(range(0, len(words), chunk_words)):
            end = min(start + chunk_words, len(words))
            text = source[words[start].start() : words[end - 1].end()]
            chunks.append(Chunk(f"{document_id}:{index}", document_id, title, text))
    if not chunks:
        raise ValueError(f"No nonempty UTF-8 Markdown or text documents found in {directory}")
    return chunks
