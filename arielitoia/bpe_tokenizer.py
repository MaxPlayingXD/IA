"""Tokenizador Byte-Pair Encoding (BPE) propio, entrenado desde el corpus.

No usa vocabularios, librerías ni pesos de modelos externos. Los 256 bytes
iniciales permiten representar cualquier texto UTF-8; los merges aprenden
subpalabras frecuentes del corpus.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np

SPECIAL_TOKENS = ["<|unk|>", "<|user|>", "<|assistant|>", "<|end|>"]
SPECIAL_TO_ID = {token: i for i, token in enumerate(SPECIAL_TOKENS)}
BASE_OFFSET = len(SPECIAL_TOKENS)
BASE_SIZE = 256
_SPECIAL_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS[1:]) + ")")
_CLEAN_SPECIAL_RE = re.compile(r"<\\|(user|assistant|end|unk)\\|>")


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        if len(self.rank) != len(self.merges):
            raise ValueError("El archivo BPE contiene merges duplicados")
        self.token_bytes: list[bytes | None] = [None] * BASE_OFFSET
        self.token_bytes.extend(bytes([i]) for i in range(BASE_SIZE))
        for left, right in self.merges:
            if left >= len(self.token_bytes) or right >= len(self.token_bytes):
                raise ValueError("Merge BPE referencia un token inexistente")
            if left < BASE_OFFSET or right < BASE_OFFSET:
                raise ValueError("No se pueden combinar tokens especiales")
            self.token_bytes.append(self.token_bytes[left] + self.token_bytes[right])
        self.vocab = SPECIAL_TOKENS + [f"byte:{i:02x}" for i in range(BASE_SIZE)]
        self.vocab.extend(f"merge:{i}" for i in range(len(self.merges)))
        self.unk_id, self.user_id, self.assistant_id, self.end_id = range(4)

    @classmethod
    def fit(cls, texts: Iterable[str], vocab_size: int = 384, min_frequency: int = 2):
        """Entrena BPE con conteo y reemplazo vectorizados mediante NumPy.

        Mantiene la selección determinista del BPE anterior (frecuencia mayor;
        desempate por par de IDs menor), pero evita millones de operaciones Python.
        """
        if vocab_size < BASE_OFFSET + BASE_SIZE:
            raise ValueError("vocab_size debe ser al menos 260 para cubrir UTF-8")

        sequences = []
        for text in texts:
            clean = _CLEAN_SPECIAL_RE.sub("", text)
            raw = np.frombuffer(clean.encode("utf-8"), dtype=np.uint8).astype(np.int32)
            if raw.size:
                sequences.append(raw + BASE_OFFSET)

        merges: list[tuple[int, int]] = []
        next_id = BASE_OFFSET + BASE_SIZE

        while next_id < vocab_size:
            pair_chunks = [seq[:-1].astype(np.int64) * vocab_size + seq[1:]
                           for seq in sequences if seq.size > 1]
            if not pair_chunks:
                break

            pair_keys, frequencies = np.unique(
                np.concatenate(pair_chunks), return_counts=True
            )
            highest = frequencies.max()
            if highest < min_frequency:
                break
            best_key = int(pair_keys[frequencies == highest][0])
            left, right = divmod(best_key, vocab_size)
            merges.append((left, right))

            replaced = []
            for seq in sequences:
                if seq.size < 2:
                    replaced.append(seq)
                    continue
                matches = (seq[:-1] == left) & (seq[1:] == right)
                if not matches.any():
                    replaced.append(seq)
                    continue

                # Selección codiciosa izquierda-a-derecha, igual que el BPE original.
                selected = matches.copy()
                for i in range(1, selected.size):
                    if selected[i - 1]:
                        selected[i] = False

                starts = np.flatnonzero(selected)
                keep = np.ones(seq.size, dtype=bool)
                keep[starts + 1] = False
                compact = seq[keep]
                compact[starts - np.arange(starts.size)] = next_id
                replaced.append(compact)
            sequences = replaced
            next_id += 1

        return cls(merges)

    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        for part in _SPECIAL_RE.split(text):
            if not part:
                continue
            if part in SPECIAL_TO_ID:
                result.append(SPECIAL_TO_ID[part])
                continue
            ids = [BASE_OFFSET + byte for byte in part.encode("utf-8")]
            while len(ids) > 1:
                best_rank = None
                best_pair = None
                for pair in zip(ids, ids[1:]):
                    rank = self.rank.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank, best_pair = rank, pair
                if best_pair is None:
                    break
                merged_id = BASE_OFFSET + BASE_SIZE + best_rank
                out = []
                i = 0
                while i < len(ids):
                    if i + 1 < len(ids) and (ids[i], ids[i + 1]) == best_pair:
                        out.append(merged_id)
                        i += 2
                    else:
                        out.append(ids[i])
                        i += 1
                ids = out
            result.extend(ids)
        return result

    def decode(self, ids, skip_special: bool = True) -> str:
        pieces: list[str] = []
        output = bytearray()

        def flush():
            if output:
                pieces.append(output.decode("utf-8", errors="replace"))
                output.clear()

        for raw_id in ids:
            token_id = int(raw_id)
            if token_id < 0 or token_id >= len(self.token_bytes):
                continue
            if token_id < BASE_OFFSET:
                flush()
                if not skip_special:
                    pieces.append(SPECIAL_TOKENS[token_id])
            else:
                output.extend(self.token_bytes[token_id])
        flush()
        return "".join(pieces)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "byte_bpe",
            "version": 1,
            "special_tokens": SPECIAL_TOKENS,
            "base_offset": BASE_OFFSET,
            "base_size": BASE_SIZE,
            "merges": self.merges,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "byte_bpe" or payload.get("version") != 1:
            raise ValueError("Formato de tokenizador BPE no compatible")
        if payload.get("special_tokens") != SPECIAL_TOKENS:
            raise ValueError("Los tokens especiales no coinciden")
        return cls(payload["merges"])
