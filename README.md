# ConTra document retrieval

ConTra adds a short, model-generated context prefix to each document chunk before embedding it. This can help a search engine retrieve passages whose meaning depends on surrounding text. This Python prototype builds local indexes over Markdown and plain text, searches them from the command line, and compares contextual retrieval with two baselines on TechQA.

[ConTra paper](https://arxiv.org/abs/2611.34366) · [ConTra-0.8B model and prompt](https://huggingface.co/JJHou1/ConTra-0.8B) · [RealContextBench dataset](https://huggingface.co/datasets/JJHou1/RealContextBench)

## Install

Use Python 3.11 or newer. From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m contra --help
```

On CPU-only Linux, you can install the CPU build of PyTorch before installing the requirements:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.7,<3'
python -m pip install -r requirements.txt
```

The first contextual indexing run downloads about 1.7 GB of ConTra weights plus the embedding model. Search with reranking also downloads a cross-encoder on first use. The CLI automatically selects CUDA when available and CPU otherwise. Prefix generation uses float32 by default, with bfloat16 selected on CUDA devices that natively support it. Set `--device cpu` to run on CPU.

## Quick start

Create two sample documents, build an index, then search it:

```sh
mkdir -p demo/documents
printf '%s\n' '# East Branch' 'The City Library will reopen its East Branch on 3 June.' > demo/documents/east.md
printf '%s\n' '# West Branch' 'The West Branch parking lot will close for repairs in July.' > demo/documents/west.md
python -m contra index demo/documents --output demo/index.npz \
  --device cpu --max-new-tokens 128 --prefix-cache demo/prefixes.sqlite3
python -m contra search demo/index.npz 'When will the East Branch reopen?' \
  --device cpu --rerank-top 0 --k 1
```

The top result should be `east.md`. The same local workflow was verified on a Mac, using two sample documents, CPU inference, and cosine search. To query your own documents, pass their directory to `index` and reuse the generated `.npz` in `search`. Searches return JSON.

## How retrieval works

1. **Chunk**. Recursively read UTF-8 `.md` and `.txt` files and split them into ordered chunks of up to 160 words by default.
2. **Add context**. ConTra-0.8B sees the complete document when it fits the token budget. For longer documents, it sees nearby whole chunks in their original order. Empty replies, `<NO_CONTEXT>`, and replies equal to the chunk leave its text as-is.
3. **Embed**. The default encoder, `sentence-transformers/all-MiniLM-L6-v2`, turns each prepared chunk into a normalized vector. The compressed NumPy index stores those vectors, the original chunks, and the prepared text.
4. **Search**. The query uses the encoder recorded in the index. Cosine similarity ranks candidates. By default, `cross-encoder/ms-marco-MiniLM-L6-v2` reranks the top 15 candidates using the prepared text.

Each search result includes its chunk ID, document ID, title, original text, indexed text, and score. With reranking disabled, the score is cosine similarity. With reranking enabled, the score comes from the cross-encoder.

## CLI reference

| Command | Common options |
| --- | --- |
| `index DIRECTORY --output FILE` | `--mode contra\|raw\|title`, `--chunk-words 160`, `--embedding-model MODEL`, `--prefix-cache PATH` |
| `search FILE QUERY` | `--k 5`, `--rerank-top 15`, `--reranker-model MODEL` |
| `benchmark` | `--archive PATH`, `--max-documents N`, `--max-queries N`, `--modes raw title contra`, `--k 10` |

All three commands accept `--device` and `--batch-size`. Use `python -m contra COMMAND --help` for all options. Set `--rerank-top 0` for cosine-only ranking. Any positive reranking limit must be at least `--k`.

| Mode | Text sent to the encoder and reranker |
| --- | --- |
| `raw` | Original chunk |
| `title` | Document title followed by the original chunk |
| `contra` | Generated context prefix followed by the original chunk when a usable prefix is available |

### Caches and output

The SQLite prefix cache defaults to `.contra-cache.sqlite3`. Each completed prefix is committed separately so subsequent runs can reuse work after an interruption. Cache keys include the document input and generation settings. Set `--prefix-cache PATH` to choose a cache location. Hugging Face model files use the Hugging Face cache, which you can relocate with `HF_HOME`.

The index contains copies of the original and prepared document text. The prefix cache holds generated text. Treat both files as you would the source documents. Progress is written to stderr, and CLI result JSON is written to stdout.

## TechQA benchmark

```sh
# Compare all three modes on a small set of complete labeled documents.
python -m contra benchmark --max-documents 2 --k 1

# Evaluate the two baselines on the full corpus.
python -m contra benchmark --modes raw title

# Compare all three modes using a previously downloaded dataset archive.
python -m contra benchmark --archive /path/to/RealContextBench.tar
```

With no document or query limits, the TechQA split contains 139 documents, 1,036 chunks, and 149 queries. The default archive download is about 290 MB. Across the selected modes, the CLI uses the same corpus, queries, encoder, and optional reranker. It reports macro-averaged Recall@k and nDCG@k, preparation and embedding times, and ConTra cache counts. Compare timings with cache state and device held constant.

The prototype uses lightweight MiniLM retrieval models. Their input length limits and the choice of encoder and reranker affect benchmark scores. Full-corpus prefix generation can take substantial time on CPU.

## Development

```sh
python -m unittest discover -s tests -v
```

| File | Responsibility |
| --- | --- |
| `contra/__main__.py` | CLI, index persistence, and benchmark reporting |
| `contra/data.py` | Local documents, chunking, and TechQA loading |
| `contra/prefixes.py` | Model prompting, context selection, and caching |
| `contra/retrieval.py` | Embeddings, dense search, and optional reranking |
| `contra/evaluation.py` | Ranking and retrieval metrics |
