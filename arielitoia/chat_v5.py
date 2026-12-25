"""Chat v0.5 con historial multi-turno y memoria local explícita."""
from __future__ import annotations

import argparse
from pathlib import Path

from .bpe_tokenizer import BPETokenizer
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Chat ArielitoIA v0.5")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v5/best.npz"))
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v5_bpe.json"))
    parser.add_argument("--memory", default=str(ROOT / "data/memory_v5.txt"))
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    if not Path(args.checkpoint).exists() or not Path(args.tokenizer).exists():
        raise SystemExit("No existe el checkpoint/tokenizador v0.5. Entrena primero.")
    model, step = ArielitoTransformer.load(args.checkpoint)
    tokenizer = BPETokenizer.load(args.tokenizer)
    if model.config.vocab_size != len(tokenizer.vocab):
        raise SystemExit("El vocabulario no coincide con el checkpoint.")

    memory_path = Path(args.memory)
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    memory = memory_path.read_text(encoding="utf-8").strip() if memory_path.exists() else ""
    history: list[int] = []
    print(f"ArielitoIA v0.5 — paso {step} | {model.config.n_layer} capas | "
          f"{model.config.n_head} cabezas | dimensión {model.config.n_embd}")
    print("Comandos: /guardar texto, /memoria, /olvidar, /reiniciar, /salir")

    while True:
        try:
            prompt = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break
        if not prompt:
            continue
        lower = prompt.lower()
        if lower in {"/salir", "/exit"}:
            break
        if lower == "/reiniciar":
            history.clear()
            print("Historial de esta sesión reiniciado.")
            continue
        if lower == "/memoria":
            print("Memoria guardada:", memory or "(vacía)")
            continue
        if lower == "/olvidar":
            memory = ""
            memory_path.unlink(missing_ok=True)
            print("Memoria local borrada.")
            continue
        if lower.startswith("/guardar "):
            note = prompt[len("/guardar "):].strip()
            if note:
                memory = (memory + "\n" + note).strip()[-600:]
                memory_path.write_text(memory + "\n", encoding="utf-8")
                print("Añadido a la memoria local.")
            continue

        prefix = []
        if memory:
            prefix = tokenizer.encode(
                "<|user|>Contexto persistente que el usuario pidió recordar: "
                + memory + "<|end|><|assistant|>Entendido.<|end|>"
            )[-max(16, model.config.block_size // 3):]
        turn = tokenizer.encode("<|user|>" + prompt + "<|end|><|assistant|>")
        available = max(8, model.config.block_size - len(prefix))
        context = (prefix + history + turn)[-model.config.block_size:]
        if len(context) > model.config.block_size:
            context = context[-model.config.block_size:]
        output = model.generate(
            context, max_new_tokens=min(args.max_new_tokens, model.config.block_size),
            temperature=args.temperature, top_k=args.top_k, stop_id=tokenizer.end_id
        )
        generated = output[len(context):]
        answer = tokenizer.decode(generated, skip_special=True).strip()
        print("ArielitoIA:", answer or "...")
        history.extend(turn + generated)
        keep = max(8, model.config.block_size - len(prefix) - min(64, available // 3))
        history = history[-keep:]


if __name__ == "__main__":
    main()
