from __future__ import annotations

from pathlib import Path

import numpy as np

from .tokenizer import CharacterTokenizer


def read_corpus(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el corpus: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("El corpus está vacío")
    return text


def prepare_tokens(corpus_path: str | Path, tokenizer_path: str | Path, output_path: str | Path, validation_path: str | Path | None = None):
    corpus = read_corpus(corpus_path)
    documents = [line.strip() for line in corpus.splitlines() if line.strip()]
    if len(documents) < 2:
        raise ValueError("Se necesitan al menos dos conversaciones para separar entrenamiento y validación")
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(documents))
    val_count = max(1, int(round(len(documents) * 0.1)))
    val_indices = set(order[:val_count].tolist())
    train_documents = [doc for i, doc in enumerate(documents) if i not in val_indices]
    val_documents = [doc for i, doc in enumerate(documents) if i in val_indices]
    tokenizer = CharacterTokenizer.fit(train_documents)

    def encode_documents(items):
        encoded: list[int] = []
        for document in items:
            encoded.extend(tokenizer.encode(document))
            encoded.append(tokenizer.end_id)
        return np.asarray(encoded, dtype=np.uint16 if len(tokenizer.vocab) < 65536 else np.uint32)

    train_encoded = encode_documents(train_documents)
    val_encoded = encode_documents(val_documents)
    tokenizer.save(tokenizer_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, train_encoded)
    if validation_path is not None:
        validation_path = Path(validation_path)
        validation_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(validation_path, val_encoded)
    return tokenizer, len(train_encoded), len(val_encoded)


def load_tokens(path: str | Path) -> np.ndarray:
    tokens = np.load(path, allow_pickle=False)
    if tokens.ndim != 1 or tokens.size < 32:
        raise ValueError("El archivo de tokens no contiene suficientes datos")
    return tokens.astype(np.int64, copy=False)


def get_batch(tokens: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator):
    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Dataset demasiado corto: se necesitan al menos {block_size + 2} tokens")
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(block_size + 1)
    batch = tokens[starts[:, None] + offsets[None, :]]
    return batch[:, :-1], batch[:, 1:]
