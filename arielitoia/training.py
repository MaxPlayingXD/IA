from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .data import get_batch, load_tokens, prepare_tokens
from .model import ArielitoTransformer
from .optimizer import AdamW

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Entrena ArielitoIA desde pesos aleatorios")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--preset", choices=["tiny", "small"], default="tiny")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--corpus", default=str(ROOT / "data/raw/conversations.txt"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.save_every < 1 or args.eval_every < 1:
        raise SystemExit("steps, batch-size, save-every y eval-every deben ser mayores que cero")
    np.random.seed(args.seed)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = ROOT / "tokenizer/vocabulary.json"
    tokens_path = ROOT / "data/processed/tokens.npy"
    val_tokens_path = ROOT / "data/processed/validation_tokens.npy"

    print("ArielitoIA — entrenamiento desde cero")
    print("No se usan pesos preentrenados ni APIs externas.")
    tokenizer, token_count, val_token_count = prepare_tokens(args.corpus, tokenizer_path, tokens_path, val_tokens_path)
    tokens = load_tokens(tokens_path)
    val_tokens = load_tokens(val_tokens_path)
    config = ModelConfig.phone_tiny(len(tokenizer.vocab)) if args.preset == "tiny" else ModelConfig.phone_small(len(tokenizer.vocab))
    rng = np.random.default_rng(args.seed + 1)

    latest = checkpoint_dir / "latest.npz"
    if args.resume and latest.exists():
        model, previous_step = ArielitoTransformer.load(latest)
        if model.config.vocab_size != len(tokenizer.vocab):
            raise SystemExit("El vocabulario cambió; inicia otro entrenamiento sin --resume")
        start_step = previous_step
        print(f"Checkpoint restaurado en paso {start_step}; AdamW comienza con estado nuevo.")
    else:
        model = ArielitoTransformer(config, seed=args.seed)
        start_step = 0

    optimizer = AdamW(model.params, learning_rate=args.learning_rate, clip_norm=1.0)
    print(f"Vocabulario: {len(tokenizer.vocab)} caracteres/tokens")
    print(f"Datos de entrenamiento: {token_count:,} tokens")
    print(f"Datos de validación: {val_token_count:,} tokens")
    print(f"Parámetros: {model.parameter_count():,}")
    print(f"Configuración: {model.config.to_dict()}")
    print("Entrenamiento iniciado; la primera sesión puede tardar en Android.")

    log_path = ROOT / "training_log.jsonl"
    eval_rng = np.random.default_rng(args.seed + 99)
    start_time = time.time()
    for local_step in range(1, args.steps + 1):
        step = start_step + local_step
        x, y = get_batch(tokens, args.batch_size, model.config.block_size, rng)
        loss, grads = model.loss_and_gradients(x, y)
        grad_norm = optimizer.step(model.params, grads)

        validation_loss = None
        if local_step == 1 or local_step % args.eval_every == 0 or local_step == args.steps:
            eval_losses = []
            for _ in range(3):
                vx, vy = get_batch(val_tokens, args.batch_size, model.config.block_size, eval_rng)
                validation_logits = model.forward(vx)
                shifted = validation_logits - validation_logits.max(axis=-1, keepdims=True)
                validation_probs = np.exp(shifted)
                validation_probs /= validation_probs.sum(axis=-1, keepdims=True)
                selected = np.take_along_axis(validation_probs, vy[..., None], axis=-1).squeeze(-1)
                eval_losses.append(float(-np.log(np.maximum(selected, 1e-12)).mean()))
            validation_loss = float(np.mean(eval_losses))

        if local_step == 1 or local_step % 10 == 0:
            elapsed = time.time() - start_time
            val_text = f" | val {validation_loss:.4f}" if validation_loss is not None else ""
            print(f"paso {step:6d} | loss {loss:.4f}{val_text} | grad {grad_norm:.3f} | {elapsed:.1f}s")
            record = {"step": step, "loss": loss, "validation_loss": validation_loss, "grad_norm": grad_norm, "elapsed_seconds": round(elapsed, 3)}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        if local_step % args.save_every == 0 or local_step == args.steps:
            model.save(latest, step=step)
            model.save(checkpoint_dir / f"step-{step:06d}.npz", step=step)
            print(f"Checkpoint guardado: {latest}")

    print("Entrenamiento finalizado.")
    print("Prueba: python -m arielitoia.chat")


if __name__ == "__main__":
    main()
