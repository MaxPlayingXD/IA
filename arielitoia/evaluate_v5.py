"""Evalúa v0.5 en el split test reservado del corpus descargado."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bpe_tokenizer import BPETokenizer
from .corpus_v4 import _encode_docs, get_masked_batch, load_conversations, valid_window_starts
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Evaluación externa de ArielitoIA v0.5")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v5/best.npz"))
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v5_bpe.json"))
    parser.add_argument("--test", default=str(ROOT / "data/raw/conversations_v5_test.txt"))
    parser.add_argument("--batches", type=int, default=50)
    args = parser.parse_args()

    model, step = ArielitoTransformer.load(args.checkpoint)
    tokenizer = BPETokenizer.load(args.tokenizer)
    docs = load_conversations(args.test)
    tokens, mask = _encode_docs(docs, tokenizer, conversations=True)
    starts = valid_window_starts(mask, model.config.block_size)
    if len(starts) == 0:
        raise SystemExit("El split test no contiene ventanas válidas.")
    rng = np.random.default_rng(5050)
    losses = []
    for _ in range(args.batches):
        x, y, m = get_masked_batch(tokens, mask, 1, model.config.block_size, rng, starts)
        logits = model.forward(x)
        z = logits - logits.max(axis=-1, keepdims=True)
        log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        chosen = np.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
        losses.append(float(-(chosen * m).sum() / m.sum()))
    print(f"Checkpoint: paso {step}")
    print(f"Conversaciones reservadas: {len(docs):,}")
    print(f"Loss conversacional test: {np.mean(losses):.4f}")
    print("Esta prueba mide predicción de tokens; también hay que revisar respuestas generadas.")


if __name__ == "__main__":
    main()
