"""Entrenamiento ArielitoIA v0.5: modelo ampliado y corpus conversacional."""
from __future__ import annotations

import argparse
import json
import math
import time
import shutil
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
    log_probs = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    chosen = np.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
    return float(-(chosen * mask).sum() / mask.sum())


def evaluate_domain(model, data, starts, batch_size, batches, seed):
    tokens, mask = data
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        x, y, m = get_masked_batch(tokens, mask, batch_size, model.config.block_size, rng, starts)
        losses.append(loss_on_batch(model, x, y, m))
    return float(np.mean(losses))


def parse_args():
    p = argparse.ArgumentParser(description="ArielitoIA v0.5: Transformer ampliado desde cero")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=0.00012)
    p.add_argument("--warmup-steps", type=int, default=75)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--sample-chars", type=int, default=160000)
    p.add_argument("--knowledge", default=str(ROOT / "data/raw/v4_corpus.jsonl"))
    p.add_argument("--conversations", default=str(ROOT / "data/raw/conversations_v5_train.txt"))
    p.add_argument("--validation-conversations", default=str(ROOT / "data/raw/conversations_v5_validation.txt"))
    p.add_argument("--multiturn-conversations", default=str(ROOT / "data/raw/conversations_v5_multiturn.txt"))
    p.add_argument("--data-dir", default=str(ROOT / "data/processed_v5"))
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v5_bpe.json"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/v5"))
    p.add_argument("--resume", default=None, help="Reanuda desde un checkpoint latest.npz compatible.")
    p.add_argument("--prepare-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.eval_batches, args.patience) < 1:
        raise SystemExit("Los pasos, lotes y frecuencias deben ser mayores que cero.")
    if args.vocab_size < 260:
        raise SystemExit("El vocabulario debe ser al menos 260 para cubrir UTF-8.")
    conversation_source = Path(args.conversations)
    multiturn_source = Path(args.multiturn_conversations)
    if multiturn_source.exists():
        merged = Path(args.data_dir) / "conversations_v5_merged.txt"
        merged.parent.mkdir(parents=True, exist_ok=True)
        with merged.open("w", encoding="utf-8") as out:
            for source in (conversation_source, multiturn_source):
                with source.open(encoding="utf-8") as inp:
                    shutil.copyfileobj(inp, out)
                    out.write("\n")
        conversation_source = merged
        print(f"Corpus multi-turno añadido: {multiturn_source}")
    report = prepare_v4(args.knowledge, conversation_source, args.tokenizer,
                        args.data_dir, vocab_size=args.vocab_size,
                        sample_chars=args.sample_chars, seed=args.seed,
                        validation_conversations_path=args.validation_conversations)
    report["version"] = "0.5"
    Path(args.data_dir, "v5_dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Dataset v0.5 preparado:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.prepare_only:
        return

    names = ("knowledge_train", "knowledge_val", "chat_train", "chat_val")
    data = {name: load_array_pair(args.data_dir, name) for name in names}
    config = ModelConfig.phone_small(len(BPETokenizer.load(args.tokenizer).vocab))
    valid = {name: valid_window_starts(pair[1], config.block_size) for name, pair in data.items()}
    model = ArielitoTransformer(config, seed=args.seed)
    optimizer = AdamW(model.params, learning_rate=args.learning_rate,
                      clip_norm=1.0, weight_decay=0.01)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise SystemExit(f"No existe el checkpoint para reanudar: {resume_path}")
        model, start_step = ArielitoTransformer.load(resume_path)
        if model.config.to_dict() != config.to_dict():
            raise SystemExit("El checkpoint no coincide con la arquitectura/tokenizador v0.5 actual.")
        with np.load(resume_path, allow_pickle=False) as archive:
            if "__opt__step_count" not in archive:
                raise SystemExit("El checkpoint no contiene estado AdamW; no se puede reanudar con seguridad.")
            optimizer.step_count = int(archive["__opt__step_count"])
            for name in optimizer.m:
                m_key, v_key = "__opt__m." + name, "__opt__v." + name
                if m_key not in archive or v_key not in archive:
                    raise SystemExit(f"Falta estado AdamW para {name}; checkpoint incompleto.")
                optimizer.m[name] = archive[m_key].astype(np.float32, copy=True)
                optimizer.v[name] = archive[v_key].astype(np.float32, copy=True)
        print(f"Reanudando desde paso {start_step}: {resume_path}")
    rng = np.random.default_rng(args.seed + 1 + start_step)
    best, stale = float("inf"), 0
    if args.resume and (ckpt_dir / "best.npz").exists():
        best_model, _ = ArielitoTransformer.load(ckpt_dir / "best.npz")
        best_k = evaluate_domain(best_model, data["knowledge_val"], valid["knowledge_val"],
                                 args.batch_size, args.eval_batches, 18000)
        best_c = evaluate_domain(best_model, data["chat_val"], valid["chat_val"],
                                 args.batch_size, args.eval_batches, 19000)
        best = 0.5 * (best_k + best_c)
        print(f"Mejor validación previa conservada: {best:.4f}")
    started = time.time()
    log = ckpt_dir / "training_log.jsonl"
    print(f"Parámetros: {model.parameter_count():,}")
    print(f"Arquitectura: {config.n_layer} capas | {config.n_head} cabezas | "
          f"dimensión {config.n_embd} | contexto {config.block_size} | vocabulario {config.vocab_size}")
    print("Entrenamiento desde pesos aleatorios; 50% conocimiento y 50% conversación.")
    print("En Android el entrenamiento será sensiblemente más lento que v0.4.")

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            lr_scale = step / max(1, args.warmup_steps)
        else:
            pct = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, pct)))
        optimizer.learning_rate = args.learning_rate * lr_scale
        domain = "knowledge" if rng.random() < 0.5 else "chat"
        x, y, mask = get_masked_batch(*data[domain + "_train"], args.batch_size,
                                      config.block_size, rng, valid[domain + "_train"])
        train_loss, grads = model.loss_and_gradients(x, y, mask)
        grad_norm = optimizer.step(model.params, grads)

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            know_val = evaluate_domain(model, data["knowledge_val"], valid["knowledge_val"],
                                       args.batch_size, args.eval_batches, 8000)
            chat_val = evaluate_domain(model, data["chat_val"], valid["chat_val"],
                                       args.batch_size, args.eval_batches, 9000)
            combined = 0.5 * (know_val + chat_val)
            if combined < best - 0.003:
                best, stale = combined, 0
                model.save(ckpt_dir / "best.npz", step=step, optimizer_state=optimizer.state_dict())
            else:
                stale += 1
            model.save(ckpt_dir / "latest.npz", step=step, optimizer_state=optimizer.state_dict())
            elapsed = time.time() - started
            print(f"paso {step:5d} | train-{domain} {train_loss:.4f} | "
                  f"val-conocimiento {know_val:.4f} | val-chat {chat_val:.4f} | "
                  f"combinado {combined:.4f} | mejor {best:.4f} | "
                  f"grad {grad_norm:.3f} | {elapsed:.1f}s", flush=True)
            record = {
                "step": step, "domain": domain, "train_loss": train_loss,
                "validation_knowledge_loss": know_val, "validation_chat_loss": chat_val,
                "validation_combined_loss": combined, "best_validation": best,
                "learning_rate": optimizer.learning_rate, "grad_norm": grad_norm,
            }
            with log.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if stale >= args.patience:
                print(f"Parada temprana: {args.patience} evaluaciones sin mejora.")
                break

    print(f"Mejor checkpoint: {ckpt_dir / 'best.npz'}")
    print("Entrenamiento v0.5 terminado. Evalúa antes de usar en chat.")


if __name__ == "__main__":
    main()
