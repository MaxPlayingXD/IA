from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .corpus_v4 import get_masked_batch, load_array_pair, valid_window_starts
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def score(model, data, batches, batch_size, seed):
    rng = np.random.default_rng(seed)
    tokens, mask = data
    starts = valid_window_starts(mask, model.config.block_size)
    losses = []
    for _ in range(batches):
        x, y, m = get_masked_batch(tokens, mask, batch_size, model.config.block_size, rng, starts)
        logits = model.forward(x)
        z = logits - logits.max(axis=-1, keepdims=True)
        log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
        chosen = np.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
        losses.append(float(-(chosen * m).sum() / m.sum()))
    return float(np.mean(losses))


def main():
    p = argparse.ArgumentParser(description="Evalúa ArielitoIA v0.4 en dos dominios.")
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v4/best.npz"))
    p.add_argument("--data-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--batches", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()
    model, step = ArielitoTransformer.load(args.checkpoint)
    knowledge = load_array_pair(args.data_dir, "knowledge_val")
    chats = load_array_pair(args.data_dir, "chat_val")
    k = score(model, knowledge, args.batches, args.batch_size, 77)
    c = score(model, chats, args.batches, args.batch_size, 88)
    print(f"Checkpoint: paso {step}")
    print(f"Pérdida validación conocimiento: {k:.4f}")
    print(f"Pérdida validación conversaciones: {c:.4f}")
    print(f"Pérdida combinada (media de ambas): {(k+c)/2:.4f}")


if __name__ == "__main__":
    main()
