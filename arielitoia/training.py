from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .data import get_batch, load_mask, load_tokens, prepare_tokens
from .model import ArielitoTransformer
from .optimizer import AdamW

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena ArielitoIA v0.2 desde pesos aleatorios")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus", default=str(ROOT / "data/raw/conversations.txt"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/v2"))
    return parser.parse_args()


def masked_loss(model, x, y, mask):
    logits = model.forward(x)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    chosen = np.take_along_axis(probs, y[..., None], axis=-1).squeeze(-1)
    token_losses = -np.log(np.maximum(chosen, 1e-12))
    denom = float(mask.sum())
    if denom <= 0:
        return None
    return float((token_losses * mask).sum() / denom)


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.save_every < 1 or args.eval_every < 1:
        raise SystemExit("steps, batch-size, save-every y eval-every deben ser mayores que cero")
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = ROOT / "tokenizer/v2_vocabulary.json"
    tokens_path = ROOT / "data/processed/v2_tokens.npy"
    mask_path = ROOT / "data/processed/v2_response_mask.npy"
    val_tokens_path = ROOT / "data/processed/v2_validation_tokens.npy"
    val_mask_path = ROOT / "data/processed/v2_validation_mask.npy"

    print("ArielitoIA v0.2 — entrenamiento desde cero")
    print("Pesos aleatorios; sin modelos preentrenados ni APIs externas.")
    tokenizer, token_count, val_token_count = prepare_tokens(
        args.corpus, tokenizer_path, tokens_path, val_tokens_path, mask_path, val_mask_path
    )
    tokens, mask = load_tokens(tokens_path), load_mask(mask_path)
    val_tokens, val_mask = load_tokens(val_tokens_path), load_mask(val_mask_path)
    config = ModelConfig.phone_tiny(len(tokenizer.vocab)) if args.preset == "tiny" else ModelConfig.phone_small(len(tokenizer.vocab))
    rng = np.random.default_rng(args.seed + 1)
    latest = checkpoint_dir / "latest.npz"

    if args.resume and latest.exists():
        model, previous_step = ArielitoTransformer.load(latest)
        if model.config.to_dict() != config.to_dict():
            raise SystemExit("La configuración o el vocabulario cambió; inicia sin --resume.")
        start_step = previous_step
        print(f"Checkpoint v0.2 restaurado en paso {start_step}.")
    else:
        model = ArielitoTransformer(config, seed=args.seed)
        start_step = 0

    optimizer = AdamW(model.params, learning_rate=args.learning_rate, clip_norm=1.0)
    print(f"Conversaciones: {len([x for x in Path(args.corpus).read_text(encoding='utf-8').splitlines() if x.strip()]):,}")
    print(f"Tokens train/validación: {token_count:,} / {val_token_count:,}")
    print(f"Tokens de respuesta para entrenar: {int(mask.sum()):,}")
    print(f"Parámetros: {model.parameter_count():,}")
    print("La pérdida se calcula solo sobre el texto del asistente.")
    log_path = checkpoint_dir / "training_log.jsonl"
    eval_rng = np.random.default_rng(args.seed + 99)
    start_time = time.time()

    for local_step in range(1, args.steps + 1):
        step = start_step + local_step
        x, y, target_mask = get_batch(tokens, args.batch_size, model.config.block_size, rng, mask)
        loss, grads = model.loss_and_gradients(x, y, target_mask)
        grad_norm = optimizer.step(model.params, grads)

        validation_loss = None
        if local_step == 1 or local_step % args.eval_every == 0 or local_step == args.steps:
            vals = []
            for _ in range(5):
                vx, vy, vm = get_batch(val_tokens, args.batch_size, model.config.block_size, eval_rng, val_mask)
                value = masked_loss(model, vx, vy, vm)
                if value is not None:
                    vals.append(value)
            validation_loss = float(np.mean(vals)) if vals else float("nan")

        if local_step == 1 or local_step % 10 == 0:
            elapsed = time.time() - start_time
            val_text = f" | val {validation_loss:.4f}" if validation_loss is not None else ""
            print(f"paso {step:6d} | respuesta {loss:.4f}{val_text} | grad {grad_norm:.3f} | {elapsed:.1f}s")
            record = {"step": step, "assistant_loss": loss, "validation_assistant_loss": validation_loss, "grad_norm": grad_norm, "elapsed_seconds": round(elapsed, 3)}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        if local_step % args.save_every == 0 or local_step == args.steps:
            model.save(latest, step=step)
            model.save(checkpoint_dir / f"step-{step:06d}.npz", step=step)
            print(f"Checkpoint guardado: {latest}")

    print("Entrenamiento finalizado.")
    print("Prueba: python -m arielitoia.chat --checkpoint checkpoints/v2/latest.npz --tokenizer tokenizer/v2_vocabulary.json")


if __name__ == "__main__":
    main()
