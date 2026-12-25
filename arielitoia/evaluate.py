from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import get_batch, load_mask, load_tokens
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Evalúa la pérdida de respuestas de ArielitoIA")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v3/latest.npz"))
    parser.add_argument("--tokens", default=str(ROOT / "data/processed/v3_validation_tokens.npy"))
    parser.add_argument("--mask", default=str(ROOT / "data/processed/v3_validation_mask.npy"))
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    model, step = ArielitoTransformer.load(args.checkpoint)
    tokens, mask = load_tokens(args.tokens), load_mask(args.mask)
    rng = np.random.default_rng(77)
    losses = []
    for _ in range(args.batches):
        x, y, m = get_batch(tokens, args.batch_size, model.config.block_size, rng, mask)
        logits = model.forward(x)
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        chosen = np.take_along_axis(probs, y[..., None], axis=-1).squeeze(-1)
        token_losses = -np.log(np.maximum(chosen, 1e-12))
        if m.sum():
            losses.append(float((token_losses * m).sum() / m.sum()))
    print(f"Checkpoint: paso {step}")
    print(f"Pérdida media solo en respuestas: {np.mean(losses):.4f}" if losses else "No se encontraron respuestas en los lotes.")


if __name__ == "__main__":
    main()
