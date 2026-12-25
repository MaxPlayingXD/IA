"""Tokenizador de caracteres con marcadores especiales propios.

No usa vocabularios ni tokenizadores de modelos externos.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = ["<|unk|>", "<|user|>", "<|assistant|>", "<|end|>"]
_SPECIAL_PATTERN = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS[1:]) + ")")


class CharacterTokenizer:
    def __init__(self, vocab: list[str]):
        if len(vocab) != len(set(vocab)):
            raise ValueError("El vocabulario contiene tokens duplicados")
        if vocab[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("Faltan los tokens especiales requeridos")
        self.vocab = vocab
        self.stoi = {token: i for i, token in enumerate(vocab)}
        self.unk_id = self.stoi["<|unk|>"]
        self.user_id = self.stoi["<|user|>"]
        self.assistant_id = self.stoi["<|assistant|>"]
        self.end_id = self.stoi["<|end|>"]

    @classmethod
    def fit(cls, texts: Iterable[str]):
        chars = set()
        for text in texts:
            for part in _SPECIAL_PATTERN.split(text):
                if part and part not in SPECIAL_TOKENS:
                    chars.update(part)
        vocab = SPECIAL_TOKENS + sorted(chars)
        return cls(vocab)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in _SPECIAL_PATTERN.split(text):
            if not part:
                continue
            if part in self.stoi and part in SPECIAL_TOKENS:
                ids.append(self.stoi[part])
            else:
                ids.extend(self.stoi.get(char, self.unk_id) for char in part)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        pieces = []
        special = set(SPECIAL_TOKENS)
        for token_id in ids:
            if token_id < 0 or token_id >= len(self.vocab):
                pieces.append("<|unk|>")
                continue
            token = self.vocab[int(token_id)]
            if skip_special and token in special:
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "character", "version": 1, "vocab": self.vocab}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "character" or payload.get("version") != 1:
            raise ValueError("Formato de tokenizador no compatible")
        return cls(payload["vocab"])
