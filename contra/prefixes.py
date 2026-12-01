"""Generate and cache one source-grounded ConTra prefix per chunk."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from .data import Chunk

MODEL = "JJHou1/ConTra-0.8B"
REVISION = "592ec19eba8810cb7308b65775895ccbfe1e2b95"

# Prompt supplied with the authors' ConTra checkpoint.
SYSTEM_PROMPT = (
    "You are a contextualization model for retrieval-augmented generation (RAG).\n\n"
    "Given a document and one target chunk from that document, generate a concise "
    "contextual prefix containing only the necessary information that helps the chunk "
    "remain understandable and retrievable outside its original document.\n\n"
    "Do not repeat the target chunk, introduce unsupported information, or add "
    "unnecessary details. If the chunk does not need additional context, output exactly "
    "<NO_CONTEXT>.\n\n"
    "Output only the contextual prefix or <NO_CONTEXT>."
)


def _messages(texts: Sequence[str], target: int, left: int, right: int) -> list[dict[str, str]]:
    document = "\n\n".join(
        f'<CHUNK index="{index}">\n{texts[index]}\n</CHUNK>'
        for index in range(left, right)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"<DOCUMENT>\n{document}\n</DOCUMENT>\n\n"
            f"<TARGET_CHUNK>\n{texts[target]}\n</TARGET_CHUNK>"
        )},
    ]


def _inputs(tokenizer, texts: Sequence[str], target: int, budget: int):
    def tokenize(left, right):
        return tokenizer.apply_chat_template(
            _messages(texts, target, left, right),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )

    if sum(map(len, texts)) < 8 * budget:
        full = tokenize(0, len(texts))
        if full["input_ids"].shape[1] <= budget:
            return full

    left, right = target, target + 1
    best = tokenize(left, right)
    if best["input_ids"].shape[1] > budget:
        raise ValueError(
            "The target chunk exceeds the context budget. Increase --context-tokens "
            "or split the document into smaller chunks."
        )

    # Grow outwards while keeping all selected chunks whole and in source order.
    blocked_left = blocked_right = False
    while (left > 0 and not blocked_left) or (right < len(texts) and not blocked_right):
        can_left = left > 0 and not blocked_left
        can_right = right < len(texts) and not blocked_right
        take_left = can_left and (not can_right or target - left < right - target)
        candidate_left = left - int(take_left)
        candidate_right = right + int(not take_left)
        candidate = tokenize(candidate_left, candidate_right)
        if candidate["input_ids"].shape[1] <= budget:
            best = candidate
            left, right = candidate_left, candidate_right
        elif take_left:
            blocked_left = True
        else:
            blocked_right = True
    return best


def combine(prefix: str, text: str) -> str:
    prefix = prefix.strip()
    if not prefix or prefix.upper().startswith("<NO_CONTEXT>") or prefix == text.strip():
        return text
    return f"{prefix}\n\n{text}"


class PrefixGenerator:
    def __init__(self, model: str, revision: str | None, device: str, dtype: str, context_tokens: int, max_new_tokens: int):
        self.model_id = model
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens
        self._model = None

    def _load(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=self.revision, dtype=getattr(torch, self.dtype),
            use_safetensors=True,
        ).to(self.device).eval()

    def generate(self, texts: Sequence[str], target: int) -> str:
        import torch

        if self._model is None:
            self._load()
        inputs = _inputs(self._tokenizer, texts, target, self.context_tokens - self.max_new_tokens)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        eos = self._model.generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else (eos or [])
        if len(new_tokens) >= self.max_new_tokens and new_tokens[-1].item() not in eos_ids:
            raise ValueError("Prefix reached --max-new-tokens without finishing. Increase the limit and retry.")
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def cache_key(self, texts: Sequence[str]) -> str:
        payload = json.dumps([
            1, SYSTEM_PROMPT, self.model_id, self.revision, self.device, self.dtype,
            self.context_tokens, self.max_new_tokens, list(texts),
        ], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def contextualize(
    chunks: Sequence[Chunk],
    generator: PrefixGenerator,
    cache_path: Path,
    on_progress=None,
) -> tuple[list[str], int]:
    by_document = defaultdict(list)
    for offset, chunk in enumerate(chunks):
        by_document[chunk.document_id].append((offset, chunk.text))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    indexed = [""] * len(chunks)
    generated = 0
    done = 0
    with closing(sqlite3.connect(cache_path, timeout=30)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS prefixes (
            document_key TEXT, position INTEGER, prefix TEXT NOT NULL,
            PRIMARY KEY (document_key, position)
        )""")
        for records in by_document.values():
            texts = [text for _, text in records]
            key = generator.cache_key(texts)
            cached = dict(db.execute("SELECT position, prefix FROM prefixes WHERE document_key = ?", (key,)))
            for position, (offset, text) in enumerate(records):
                if position not in cached:
                    prefix = generator.generate(texts, position)
                    with db:
                        db.execute("INSERT OR IGNORE INTO prefixes VALUES (?, ?, ?)", (key, position, prefix))
                    generated += 1
                else:
                    prefix = cached[position]
                indexed[offset] = combine(prefix, text)
                done += 1
                if on_progress is not None:
                    on_progress(done, len(chunks))
    return indexed, generated
