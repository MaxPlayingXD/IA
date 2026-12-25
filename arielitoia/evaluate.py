from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import get_batch, load_tokens
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Evalúa la pérdida de ArielitoIA")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/latest.npz"))
    parser.add_argument("--tokens", default=str(ROOT / "data/processed/validation_tokens.npy"))
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    model, step = ArielitoTransformer.load(args.checkpoint)
    tokens = load_tokens(args.tokens)
    rng = np.random.default_rng(77)
    losses = []
    for _ in range(args.batches):
        x, y = get_batch(tokens, args.batch_size, model.config.block_size, rng)
        logits = model.forward(x)
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        chosen = np.take_along_axis(probs, y[..., None], axis=-1).squeeze(-1)
        losses.append(float(-np.log(np.maximum(chosen, 1e-12)).mean()))
    print(f"Checkpoint: paso {step}")
    print(f"Pérdida media de evaluación: {np.mean(losses):.4f}")


if __name__ == "__main__":
    main()
