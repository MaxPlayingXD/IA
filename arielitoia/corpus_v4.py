"""Pipeline v0.4: corpus mixto de conocimiento y conversaciones."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .bpe_tokenizer import BPETokenizer, SPECIAL_TOKENS

SPECIAL_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS[1:]) + ")")


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta primero: python scripts/download_corpus.py")
    docs = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL inválido en {path}:{line_no}: {exc}") from exc
            text = str(item.get("text", "")).strip()
            if len(text) >= 80:
                item["text"] = text
                docs.append(item)
    return docs


def load_conversations(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el corpus conversacional: {path}")
    docs = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if "<|user|>" in line and "<|assistant|>" in line and len(line) >= 20:
            docs.append({"id": f"chat-{i}", "kind": "conversation", "text": line})
    if len(docs) < 10:
        raise ValueError("Se necesitan al menos 10 conversaciones válidas.")
    return docs


def _encode_conversation(text: str, tokenizer: BPETokenizer):
    ids, mask = [], []
    assistant = False
    for part in SPECIAL_RE.split(text):
        if not part:
            continue
        if part == "<|user|>":
            assistant = False
            ids.append(tokenizer.user_id); mask.append(0.0)
        elif part == "<|assistant|>":
            assistant = True
            ids.append(tokenizer.assistant_id); mask.append(0.0)
        elif part == "<|end|>":
            assistant = False
            ids.append(tokenizer.end_id); mask.append(0.0)
        else:
            piece = tokenizer.encode(part)
            ids.extend(piece)
            mask.extend([1.0 if assistant else 0.0] * len(piece))
    return ids, mask


def _encode_docs(docs, tokenizer, conversations=False):
    all_ids, all_masks = [], []
    for doc in docs:
        if conversations:
            ids, mask = _encode_conversation(doc["text"], tokenizer)
        else:
            ids = tokenizer.encode(doc["text"])
            mask = [1.0] * len(ids)
        if len(ids) < 2:
            continue
        all_ids.extend(ids)
        all_masks.extend(mask)
        all_ids.append(tokenizer.end_id)
        all_masks.append(0.0)
    dtype = np.uint16 if len(tokenizer.vocab) < 65536 else np.uint32
    return np.asarray(all_ids, dtype=dtype), np.asarray(all_masks, dtype=np.float32)


def prepare_v4(knowledge_path, conversations_path, tokenizer_path, output_dir, vocab_size=384, sample_chars=120000, seed=2026, validation_conversations_path=None):
    knowledge = load_jsonl(knowledge_path)
    chats = load_conversations(conversations_path)
    if len(knowledge) < 10:
        raise ValueError("Corpus de conocimiento insuficiente: descarga más documentos.")
    rng = np.random.default_rng(seed)

    def split(items):
        order = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * 0.1)))
        val_set = set(order[:n_val].tolist())
        return ([x for i, x in enumerate(items) if i not in val_set],
                [x for i, x in enumerate(items) if i in val_set])

    know_train, know_val = split(knowledge)
    if validation_conversations_path:
        chat_train = chats
        chat_val = load_conversations(validation_conversations_path)
    else:
        chat_train, chat_val = split(chats)

    half = max(1, sample_chars // 2)
    sample = []
    for group in (know_train, chat_train):
        used = 0
        for doc in group:
            piece = doc["text"][:max(0, half - used)]
            if piece:
                sample.append(piece)
                used += len(piece)
            if used >= half:
                break
    tokenizer = BPETokenizer.fit(sample, vocab_size=vocab_size, min_frequency=2)
    tokenizer.save(tokenizer_path)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "knowledge_train": _encode_docs(know_train, tokenizer),
        "knowledge_val": _encode_docs(know_val, tokenizer),
        "chat_train": _encode_docs(chat_train, tokenizer, conversations=True),
        "chat_val": _encode_docs(chat_val, tokenizer, conversations=True),
    }
    for name, (tokens, mask) in arrays.items():
        if len(tokens) < 130:
            raise ValueError(f"El conjunto {name} es demasiado pequeño ({len(tokens)} tokens).")
        np.save(out / f"v4_{name}_tokens.npy", tokens)
        np.save(out / f"v4_{name}_mask.npy", mask)

    report = {
        "version": "0.4",
        "knowledge_documents": len(knowledge),
        "conversation_documents": len(chats),
        "conversation_train_documents": len(chat_train),
        "conversation_validation_documents": len(chat_val),
        "conversation_validation_source": str(validation_conversations_path) if validation_conversations_path else "internal_split",
        "tokenizer_vocab": len(tokenizer.vocab),
        "tokenizer_sample_chars_per_domain": half,
        "splits": {name: {"tokens": int(len(t)), "loss_targets": int(m.sum())}
                   for name, (t, m) in arrays.items()},
    }
    (out / "v4_dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_array_pair(directory, name):
    directory = Path(directory)
    tokens = np.load(directory / f"v4_{name}_tokens.npy", allow_pickle=False).astype(np.int64)
    mask = np.load(directory / f"v4_{name}_mask.npy", allow_pickle=False).astype(np.float32)
    if tokens.ndim != 1 or mask.shape != tokens.shape or len(tokens) < 130:
        raise ValueError(f"Archivos inválidos para {name}")
    return tokens, mask


def valid_window_starts(mask, block_size):
    max_start = len(mask) - block_size - 1
    if max_start <= 0:
        raise ValueError("Dataset demasiado corto para el contexto del modelo.")
    targets = np.asarray(mask[1:], dtype=np.float32)
    cumulative = np.concatenate(([0.0], np.cumsum(targets, dtype=np.float64)))
    sums = cumulative[block_size:] - cumulative[:-block_size]
    valid = np.flatnonzero(sums[:max_start] > 0)
    if not len(valid):
        raise ValueError("No hay ventanas con objetivos de pérdida en este conjunto.")
    return valid


def get_masked_batch(tokens, mask, batch_size, block_size, rng, valid_starts=None):
    max_start = len(tokens) - block_size - 1
    offsets = np.arange(block_size + 1)
    if valid_starts is None:
        valid_starts = valid_window_starts(mask, block_size)
    starts = rng.choice(valid_starts, size=batch_size, replace=True)
    batch = tokens[starts[:, None] + offsets[None, :]]
    mb = mask[starts[:, None] + offsets[None, :]]
    return batch[:, :-1], batch[:, 1:], mb[:, 1:]
