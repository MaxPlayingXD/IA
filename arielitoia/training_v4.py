"""Entrenamiento v0.4 con dos dominios, validación fija y parada temprana."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .bpe_tokenizer import BPETokenizer
from .config import ModelConfig
from .corpus_v4 import get_masked_batch, load_array_pair, prepare_v4, valid_window_starts
from .model import ArielitoTransformer
from .optimizer import AdamW

ROOT = Path(__file__).resolve().parents[1]


def loss_on_batch(model, x, y, mask):
    logits = model.forward(x)
    z = logits - logits.max(axis=-1, keepdims=True)
    logsum = np.log(np.exp(z).sum(axis=-1, keepdims=True))
    log_probs = z - logsum
    chosen = np.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
    denom = float(mask.sum())
    return float(-(chosen * mask).sum() / denom) if denom > 0 else float("nan")


def evaluate_domain(model, data, valid_starts, batch_size, batches, seed):
    tokens, mask = data
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(batches):
        x, y, m = get_masked_batch(tokens, mask, batch_size, model.config.block_size, rng, valid_starts)
        values.append(loss_on_batch(model, x, y, m))
    return float(np.mean(values))


def parse_args():
    p = argparse.ArgumentParser(description="ArielitoIA v0.4: entrenamiento desde cero")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=0.00015)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--knowledge", default=str(ROOT / "data/raw/v4_corpus.jsonl"))
    p.add_argument("--conversations", default=str(ROOT / "data/raw/conversations.txt"))
    p.add_argument("--data-dir", default=str(ROOT / "data/processed"))
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v4_bpe.json"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/v4"))
    p.add_argument("--prepare-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.eval_batches, args.patience) < 1:
        raise SystemExit("Los pasos, lotes y frecuencias deben ser mayores que cero.")
    report = prepare_v4(args.knowledge, args.conversations, args.tokenizer, args.data_dir, seed=args.seed)
    print("Dataset v0.4 preparado:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.prepare_only:
        return

    names = ("knowledge_train", "knowledge_val", "chat_train", "chat_val")
    data = {name: load_array_pair(args.data_dir, name) for name in names}
    valid = {name: valid_window_starts(pair[1], 128) for name, pair in data.items()}
    vocab_size = len(BPETokenizer.load(args.tokenizer).vocab)
    config = ModelConfig.phone_tiny(vocab_size)
    model = ArielitoTransformer(config, seed=args.seed)
    optimizer = AdamW(model.params, learning_rate=args.learning_rate, clip_norm=1.0, weight_decay=0.01)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + 1)
    best = float("inf")
    stale = 0
    started = time.time()
    log = ckpt_dir / "training_log.jsonl"
    print(f"Parámetros: {model.parameter_count():,} | contexto: {config.block_size}")
    print("50% de los pasos se dedica a conocimiento y 50% a conversaciones.")
    print("AdamW, warmup + cosine decay, clipping=1.0, selección por validación y parada temprana.")

    for step in range(1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_scale = step / max(1, args.warmup_steps)
        else:
            pct = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, pct)))
        optimizer.learning_rate = args.learning_rate * lr_scale

        domain = "knowledge" if rng.random() < 0.5 else "chat"
        x, y, m = get_masked_batch(*data[domain + "_train"], args.batch_size, config.block_size, rng, valid[domain + "_train"])
        train_loss, grads = model.loss_and_gradients(x, y, m)
        grad_norm = optimizer.step(model.params, grads)

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            know_val = evaluate_domain(model, data["knowledge_val"], valid["knowledge_val"], args.batch_size, args.eval_batches, 8000 + step)
            chat_val = evaluate_domain(model, data["chat_val"], valid["chat_val"], args.batch_size, args.eval_batches, 9000 + step)
            combined = 0.5 * (know_val + chat_val)
            improved = combined < best - 0.005
            if improved:
                best, stale = combined, 0
                model.save(ckpt_dir / "best.npz", step=step)
            else:
                stale += 1
            model.save(ckpt_dir / "latest.npz", step=step)
            elapsed = time.time() - started
            print(f"paso {step:5d} | train-{domain} {train_loss:.4f} | val-conocimiento {know_val:.4f} | val-chat {chat_val:.4f} | combinado {combined:.4f} | mejor {best:.4f} | grad {grad_norm:.3f} | {elapsed:.1f}s")
            record = {"step": step, "domain": domain, "train_loss": train_loss,
                      "validation_knowledge_loss": know_val, "validation_chat_loss": chat_val,
                      "validation_combined_loss": combined, "best_validation": best,
                      "learning_rate": optimizer.learning_rate, "grad_norm": grad_norm}
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if stale >= args.patience:
                print(f"Parada temprana: {args.patience} evaluaciones sin mejora.")
                break

    if (ckpt_dir / "best.npz").exists():
        print(f"Mejor checkpoint guardado en {ckpt_dir / 'best.npz'}")
    print("Entrenamiento v0.4 terminado. Evalúa best.npz antes de usar latest.npz.")


if __name__ == "__main__":
    main()
