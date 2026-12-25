from __future__ import annotations

import argparse
from pathlib import Path

from .model import ArielitoTransformer
from .tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Chatea con el checkpoint local de ArielitoIA")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/latest.npz"))
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    tokenizer_path = ROOT / "tokenizer/vocabulary.json"
    if not checkpoint.exists() or not tokenizer_path.exists():
        raise SystemExit("No encuentro el modelo entrenado. Ejecuta primero: python -m arielitoia.training")

    model, step = ArielitoTransformer.load(checkpoint)
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    if model.config.vocab_size != len(tokenizer.vocab):
        raise SystemExit("El vocabulario no coincide con el checkpoint")
    print(f"ArielitoIA — checkpoint paso {step}. Escribe /salir para terminar.")
    print("Aviso: es un modelo experimental pequeño; puede producir texto incoherente.")

    while True:
        try:
            user_text = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break
        if user_text.lower() in {"/salir", "/exit", "salir"}:
            print("ArielitoIA: ¡Hasta luego!")
            break
        if not user_text:
            continue
        prompt = "<|user|>" + user_text + "<|assistant|>"
        prompt_ids = tokenizer.encode(prompt)
        if len(prompt_ids) > model.config.block_size:
            prompt_ids = prompt_ids[-model.config.block_size:]
        generated = model.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            stop_id=tokenizer.end_id,
        )
        response_ids = generated[len(prompt_ids):]
        response = tokenizer.decode(response_ids, skip_special=True).strip()
        print("ArielitoIA:", response or "...")


if __name__ == "__main__":
    main()
