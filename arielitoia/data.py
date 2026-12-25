from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .bpe_tokenizer import BPETokenizer, SPECIAL_TOKENS

_SPECIAL_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS[1:]) + ")")


def read_corpus(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el corpus: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("El corpus está vacío")
    return text


def _encode_conversation(document: str, tokenizer: BPETokenizer):
    """Encode one role-tagged conversation and mark assistant body tokens only."""
    ids: list[int] = []
    response_mask: list[float] = []
    in_assistant = False
    for part in _SPECIAL_RE.split(document):
        if not part:
            continue
        if part == "<|user|>":
            in_assistant = False
            ids.append(tokenizer.user_id)
            response_mask.append(0.0)
        elif part == "<|assistant|>":
            in_assistant = True
            ids.append(tokenizer.assistant_id)
            response_mask.append(0.0)
        elif part == "<|end|>":
            in_assistant = False
            ids.append(tokenizer.end_id)
            response_mask.append(0.0)
        else:
            part_ids = tokenizer.encode(part)
            ids.extend(part_ids)
            response_mask.extend([1.0 if in_assistant else 0.0] * len(part_ids))
    return ids, response_mask


def prepare_tokens(corpus_path: str | Path, tokenizer_path: str | Path, output_path: str | Path, validation_path: str | Path | None = None, output_mask_path: str | Path | None = None, validation_mask_path: str | Path | None = None):
    corpus = read_corpus(corpus_path)
    documents = [line.strip() for line in corpus.splitlines() if line.strip()]
    if len(documents) < 10:
        raise ValueError("Se necesitan al menos 10 conversaciones para separar entrenamiento y validación")
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(documents))
    val_count = max(1, int(round(len(documents) * 0.1)))
    val_indices = set(order[:val_count].tolist())
    train_documents = [doc for i, doc in enumerate(documents) if i not in val_indices]
    val_documents = [doc for i, doc in enumerate(documents) if i in val_indices]
    tokenizer = BPETokenizer.fit(train_documents, vocab_size=384)

    def encode_documents(items):
        encoded: list[int] = []
        masks: list[float] = []
        for document in items:
            doc_ids, doc_mask = _encode_conversation(document, tokenizer)
            encoded.extend(doc_ids)
            masks.extend(doc_mask)
            encoded.append(tokenizer.end_id)
            masks.append(0.0)
        dtype = np.uint16 if len(tokenizer.vocab) < 65536 else np.uint32
        return np.asarray(encoded, dtype=dtype), np.asarray(masks, dtype=np.float32)

    train_encoded, train_mask = encode_documents(train_documents)
    val_encoded, val_mask = encode_documents(val_documents)
    tokenizer.save(tokenizer_path)

    def save_array(path, array):
        if path is None:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)

    save_array(output_path, train_encoded)
    save_array(output_mask_path, train_mask)
    save_array(validation_path, val_encoded)
    save_array(validation_mask_path, val_mask)
    return tokenizer, len(train_encoded), len(val_encoded)


def load_tokens(path: str | Path) -> np.ndarray:
    tokens = np.load(path, allow_pickle=False)
    if tokens.ndim != 1 or tokens.size < 32:
        raise ValueError("El archivo de tokens no contiene suficientes datos")
    return tokens.astype(np.int64, copy=False)


def load_mask(path: str | Path) -> np.ndarray:
    mask = np.load(path, allow_pickle=False)
    if mask.ndim != 1 or mask.size < 32:
        raise ValueError("La máscara no contiene suficientes datos")
    return mask.astype(np.float32, copy=False)


def get_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator, loss_mask: np.ndarray | None = None):
    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Dataset demasiado corto: se necesitan al menos {block_size + 2} tokens")
    if loss_mask is not None and len(loss_mask) != len(tokens):
        raise ValueError("La máscara debe tener la misma longitud que los tokens")
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(block_size + 1)
    batch = tokens[starts[:, None] + offsets[None, :]]
    x, y = batch[:, :-1], batch[:, 1:]
    if loss_mask is None:
        return x, y
    mask_batch = loss_mask[starts[:, None] + offsets[None, :]]
    return x, y, mask_batch[:, 1:]
