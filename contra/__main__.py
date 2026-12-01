"""Build, search, and evaluate contextual retrieval indexes."""

import argparse
import json
import os
import sys
import tarfile
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import Chunk, load_documents, load_techqa
from .evaluation import compute_metrics
from .prefixes import MODEL, REVISION, PrefixGenerator, contextualize
from .retrieval import Retriever

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODES = ("raw", "title", "contra")


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m contra", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("benchmark", help="evaluate on RealContextBench TechQA")
    benchmark.add_argument("--archive", type=Path, help="local RealContextBench.tar, defaults to downloading it")
    benchmark.add_argument("--max-documents", type=_positive, help="limit to complete documents with relevance labels")
    benchmark.add_argument("--max-queries", type=_positive, help="limit the number of eligible test queries")
    benchmark.add_argument("--modes", nargs="+", choices=MODES, default=MODES)

    index = commands.add_parser("index", help="index a directory of UTF-8 text and Markdown files")
    index.add_argument("documents", type=Path)
    index.add_argument("--output", type=Path, required=True, help="path for the resulting index file")
    index.add_argument("--chunk-words", type=_positive, default=160)
    index.add_argument("--mode", choices=MODES, default="contra")

    search = commands.add_parser("search", help="search a previously built index")
    search.add_argument("index", type=Path)
    search.add_argument("query")

    for command in (benchmark, index, search):
        command.add_argument("--device", default="auto", help="auto, cpu, cuda, or a PyTorch device such as cuda:1")
        command.add_argument("--batch-size", type=_positive, default=32)
    for command in (benchmark, index):
        command.add_argument("--embedding-model", default=EMBEDDING_MODEL)
        command.add_argument("--prefix-model", default=MODEL)
        command.add_argument("--prefix-revision", help="pin a Hugging Face model revision")
        command.add_argument("--dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
        command.add_argument("--context-tokens", type=_positive, default=16384)
        command.add_argument("--max-new-tokens", type=_positive, default=768)
        command.add_argument("--prefix-cache", type=Path, default=Path(".contra-cache.sqlite3"))
    for command, default_k in ((benchmark, 10), (search, 5)):
        command.add_argument("--k", type=_positive, default=default_k)
        command.add_argument("--rerank-top", type=int, default=15, help="dense candidates to rerank, or 0 to disable")
        command.add_argument("--reranker-model", default=RERANKER_MODEL)
    return parser


def _texts(chunks: list[Chunk], mode: str, args: argparse.Namespace) -> tuple[list[str], int]:
    if mode == "raw":
        return [chunk.text for chunk in chunks], 0
    if mode == "title":
        return [f"{chunk.title}\n\n{chunk.text}" if chunk.title else chunk.text for chunk in chunks], 0

    generator = PrefixGenerator(
        args.prefix_model, args.prefix_revision, args.device, args.dtype, args.context_tokens, args.max_new_tokens,
    )

    def progress(done: int, total: int) -> None:
        if done == 1 or done % 10 == 0 or done == total:
            print(f"ConTra prefixes {done}/{total}", file=sys.stderr, flush=True)

    return contextualize(chunks, generator, args.prefix_cache, progress)


def _benchmark(args: argparse.Namespace) -> dict:
    data = load_techqa(args.archive, args.max_documents, args.max_queries)
    retriever = Retriever(args.embedding_model, args.reranker_model, args.device, args.batch_size)
    query_vectors = retriever.encode(data.queries)
    results = {}
    for mode in dict.fromkeys(args.modes):
        print(f"Evaluating {mode} on {len(data.chunks)} chunks and {len(data.queries)} queries", file=sys.stderr)
        start = perf_counter()
        texts, generated = _texts(data.chunks, mode, args)
        text_seconds = perf_counter() - start
        start = perf_counter()
        vectors = retriever.encode(texts)
        embed_seconds = perf_counter() - start
        rankings = []
        for query, vector in zip(data.queries, query_vectors):
            indices, _ = retriever.search(query, vector, texts, vectors, args.k, args.rerank_top)
            rankings.append([data.chunks[index].id for index in indices])

        results[mode] = {
            **compute_metrics(rankings, data.relevant, args.k),
            "index_seconds": round(text_seconds + embed_seconds, 3),
            "text_preparation_seconds": round(text_seconds, 3),
            "embedding_seconds": round(embed_seconds, 3),
        }
        if mode == "contra":
            results[mode]["prefixes_generated"] = generated
            results[mode]["prefixes_cached"] = len(data.chunks) - generated
            results[mode]["chunks_with_prefixes"] = sum(text != chunk.text for text, chunk in zip(texts, data.chunks))
    return {
        "dataset": "RealContextBench/TechQA",
        "documents": len({chunk.document_id for chunk in data.chunks}),
        "chunks": len(data.chunks),
        "queries": len(data.queries),
        "max_documents": args.max_documents,
        "max_queries": args.max_queries,
        "device": args.device,
        "embedding_model": args.embedding_model,
        "prefix_model": args.prefix_model if "contra" in results else None,
        "prefix_revision": args.prefix_revision if "contra" in results else None,
        "prefix_dtype": args.dtype if "contra" in results else None,
        "context_tokens": args.context_tokens if "contra" in results else None,
        "max_new_tokens": args.max_new_tokens if "contra" in results else None,
        "reranker_model": args.reranker_model if args.rerank_top else None,
        "rerank_top": args.rerank_top,
        "results": results,
    }


def _index(args: argparse.Namespace) -> dict:
    chunks = load_documents(args.documents, args.chunk_words)
    texts, generated = _texts(chunks, args.mode, args)
    retriever = Retriever(args.embedding_model, None, args.device, args.batch_size)
    vectors = retriever.encode(texts)
    metadata = json.dumps({
        "version": 1,
        "embedding_model": args.embedding_model,
        "mode": args.mode,
        "chunks": [asdict(chunk) | {"index_text": text} for chunk, text in zip(chunks, texts)],
    }, ensure_ascii=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            np.savez_compressed(temp, vectors=vectors, metadata=metadata)
            temp.close()
            os.replace(temp_path, args.output)
        finally:
            temp_path.unlink(missing_ok=True)
    return {"index": str(args.output), "mode": args.mode, "chunks": len(chunks), "prefixes_generated": generated}


def _search(args: argparse.Namespace) -> dict:
    with np.load(args.index, allow_pickle=False) as index:
        metadata = json.loads(index["metadata"].item())
        if metadata["version"] != 1:
            raise ValueError("Unsupported index version")
        vectors = index["vectors"]
    chunks = metadata["chunks"]
    texts = [chunk["index_text"] for chunk in chunks]
    retriever = Retriever(metadata["embedding_model"], args.reranker_model, args.device, args.batch_size)
    query_vector = retriever.encode([args.query])[0]
    indices, scores = retriever.search(args.query, query_vector, texts, vectors, args.k, args.rerank_top)
    results = []
    for index, score in zip(indices, scores):
        results.append(chunks[index] | {"score": float(score)})
    return {"query": args.query, "mode": metadata["mode"], "results": results}


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.command != "search" and args.context_tokens <= args.max_new_tokens:
        parser.error("--context-tokens must be greater than --max-new-tokens")
    if args.command != "index" and (args.rerank_top < 0 or 0 < args.rerank_top < args.k):
        parser.error("--rerank-top must be zero or at least --k")
    if args.command == "search" and not args.query.strip():
        parser.error("query cannot be empty")

    import torch

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if args.command != "search":
        if args.prefix_model == MODEL and args.prefix_revision is None:
            args.prefix_revision = REVISION
        if args.dtype == "auto":
            args.dtype = "float32"
            if args.device.startswith("cuda"):
                with torch.cuda.device(args.device):
                    if torch.cuda.is_bf16_supported(including_emulation=False):
                        args.dtype = "bfloat16"
    handler = {"benchmark": _benchmark, "index": _index, "search": _search}[args.command]
    try:
        result = handler(args)
    except (ValueError, OSError, tarfile.TarError) as exc:
        parser.exit(1, f"ConTra: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
