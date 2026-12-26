"""Entrenamiento v0.6 en PyTorch con CUDA, AMP y checkpoints reanudables."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .bpe_tokenizer import BPETokenizer
from .config import ModelConfig
from .corpus_v4 import load_array_pair, prepare_v4, valid_window_starts
from .model_torch_v6 import TorchArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser(description="ArielitoIA v0.6: entrenamiento PyTorch/GPU")
    p.add_argument("--steps", type=int, default=2000, help="Número total de pasos objetivo.")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=0.00012)
    p.add_argument("--warmup-steps", type=int, default=75)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--sample-chars", type=int, default=160000)
    p.add_argument("--knowledge", default=str(ROOT / "data/raw/v4_corpus.jsonl"))
    p.add_argument("--conversations", default=str(ROOT / "data/raw/conversations_v5_train.txt"))
    p.add_argument("--validation-conversations", default=str(ROOT / "data/raw/conversations_v5_validation.txt"))
    p.add_argument("--multiturn-conversations", default=str(ROOT / "data/raw/conversations_v5_multiturn.txt"))
    p.add_argument("--data-dir", default=str(ROOT / "data/processed_v6"))
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v6_bpe.json"))
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints/v6"))
    p.add_argument("--resume", default=None)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    return p.parse_args()


def batch_from(data, starts, batch_size, block_size, rng, device):
    tokens, mask = data
    offsets = np.arange(block_size + 1)
    positions = rng.choice(starts, size=batch_size, replace=True)
    batch = tokens[positions[:, None] + offsets[None, :]]
    batch_mask = mask[positions[:, None] + offsets[None, :]]
    x = torch.as_tensor(batch[:, :-1].astype(np.int64), device=device)
    y = torch.as_tensor(batch[:, 1:].astype(np.int64), device=device)
    m = torch.as_tensor(batch_mask[:, 1:].astype(np.float32), device=device)
    return x, y, m


def masked_loss(logits, targets, mask):
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    ).view_as(mask)
    denominator = mask.sum().clamp_min(1.0)
    return (losses * mask).sum() / denominator


@torch.no_grad()
def evaluate(model, data, starts, batch_size, block_size, batches, seed, device, amp):
    model.eval()
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(batches):
        x, y, mask = batch_from(data, starts, batch_size, block_size, rng, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(amp and device.type == "cuda")):
            logits = model(x)
            loss = masked_loss(logits, y, mask)
        values.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(values))


def save_checkpoint(path, model, optimizer, scaler, config, step, best, stale, tokenizer_path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "arielitoia_torch_v6",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config.to_dict(),
        "step": step,
        "best_validation": best,
        "stale_evaluations": stale,
        "torch_version": torch.__version__,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    if tokenizer_path and Path(tokenizer_path).exists():
        shutil.copy2(tokenizer_path, path.parent / "v6_bpe.json")


def load_checkpoint(path, model, optimizer, scaler, config, device):
    try:
        payload = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=device)
    if payload.get("format") != "arielitoia_torch_v6":
        raise SystemExit("Formato de checkpoint no compatible con v0.6.")
    if payload.get("config") != config.to_dict():
        raise SystemExit("La arquitectura/tokenizador no coincide con el checkpoint.")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if payload.get("scaler"):
        scaler.load_state_dict(payload["scaler"])
    return int(payload["step"]), float(payload.get("best_validation", float("inf"))), int(payload.get("stale_evaluations", 0))


def main():
    args = parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.eval_batches, args.patience) < 1:
        raise SystemExit("Pasos, batch-size, eval-every, eval-batches y patience deben ser positivos.")
    if args.vocab_size < 260:
        raise SystemExit("El vocabulario debe ser al menos 260 para representar UTF-8.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Solicitaste CUDA, pero PyTorch no detecta una GPU NVIDIA.")
    device = torch.device(
        "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()))
        else "cpu"
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    conversation_source = Path(args.conversations)
    multiturn_source = Path(args.multiturn_conversations)
    if multiturn_source.exists():
        merged = Path(args.data_dir) / "conversations_v6_merged.txt"
        merged.parent.mkdir(parents=True, exist_ok=True)
        with merged.open("w", encoding="utf-8") as out:
            for source in (conversation_source, multiturn_source):
                with source.open(encoding="utf-8") as inp:
                    shutil.copyfileobj(inp, out)
                    out.write("\n")
        conversation_source = merged
        print(f"Corpus multi-turno añadido: {multiturn_source}")

    report = prepare_v4(
        args.knowledge, conversation_source, args.tokenizer, args.data_dir,
        vocab_size=args.vocab_size, sample_chars=args.sample_chars, seed=args.seed,
        validation_conversations_path=args.validation_conversations,
    )
    report["version"] = "0.6"
    report_path = Path(args.data_dir) / "v6_dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Dataset v0.6 preparado:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.prepare_only:
        return

    names = ("knowledge_train", "knowledge_val", "chat_train", "chat_val")
    data = {name: load_array_pair(args.data_dir, name) for name in names}
    tokenizer = BPETokenizer.load(args.tokenizer)
    config = ModelConfig.phone_small(len(tokenizer.vocab))
    valid = {name: valid_window_starts(pair[1], config.block_size) for name, pair in data.items()}
    model = TorchArielitoTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=0.01, eps=1e-8,
    )
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_step, best, stale = 0, float("inf"), 0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise SystemExit(f"No existe el checkpoint: {resume_path}")
        start_step, best, stale = load_checkpoint(
            resume_path, model, optimizer, scaler, config, device
        )
        print(f"Reanudando entrenamiento desde el paso {start_step}.")

    rng = np.random.default_rng(args.seed + start_step + 1)
    log_path = checkpoint_dir / "training_v6.jsonl"
    started = time.time()
    print(f"Dispositivo: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
    print(f"PyTorch: {torch.__version__} | AMP: {'sí' if use_amp else 'no'}")
    print(f"Parámetros: {model.parameter_count():,}")
    print(f"Arquitectura: {config.n_layer} capas | {config.n_head} cabezas | "
          f"dimensión {config.n_embd} | contexto {config.block_size} | vocabulario {config.vocab_size}")
    print("Entrenamiento desde pesos aleatorios: 50% conocimiento y 50% conversación.")

    for step in range(start_step + 1, args.steps + 1):
        if step <= args.warmup_steps:
            scale = step / max(1, args.warmup_steps)
        else:
            progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * scale

        domain = "knowledge" if rng.random() < 0.5 else "chat"
        x, y, mask = batch_from(
            data[domain + "_train"], valid[domain + "_train"],
            args.batch_size, config.block_size, rng, device,
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            logits = model(x)
            loss = masked_loss(logits, y, mask)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            know_val = evaluate(
                model, data["knowledge_val"], valid["knowledge_val"], args.batch_size,
                config.block_size, args.eval_batches, 8000, device, use_amp,
            )
            chat_val = evaluate(
                model, data["chat_val"], valid["chat_val"], args.batch_size,
                config.block_size, args.eval_batches, 9000, device, use_amp,
            )
            combined = 0.5 * (know_val + chat_val)
            improved = combined < best - 0.003
            if improved:
                best, stale = combined, 0
                save_checkpoint(checkpoint_dir / "best.pt", model, optimizer, scaler,
                                config, step, best, stale, args.tokenizer)
            else:
                stale += 1
            save_checkpoint(checkpoint_dir / "latest.pt", model, optimizer, scaler,
                            config, step, best, stale, args.tokenizer)
            elapsed = time.time() - started
            print(
                f"paso {step:5d} | train-{domain} {float(loss.detach().cpu()):.4f} | "
                f"val-conocimiento {know_val:.4f} | val-chat {chat_val:.4f} | "
                f"combinado {combined:.4f} | mejor {best:.4f} | "
                f"{elapsed:.1f}s", flush=True,
            )
            record = {
                "step": step, "domain": domain, "train_loss": float(loss.detach().cpu()),
                "validation_knowledge_loss": know_val, "validation_chat_loss": chat_val,
                "validation_combined_loss": combined, "best_validation": best,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            with log_path.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            if stale >= args.patience:
                print("Parada temprana: validación sin mejora.")
                break

    print(f"Mejor checkpoint: {checkpoint_dir / 'best.pt'}")
    print("Entrenamiento v0.6 finalizado. Evalúa antes de probar conversaciones.")


if __name__ == "__main__":
    main()
