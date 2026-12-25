from __future__ import annotations

import argparse
from pathlib import Path

from .model import ArielitoTransformer
from .tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Chatea con ArielitoIA")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v2/latest.npz"))
    parser.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v2_vocabulary.json"))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.65)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    checkpoint, tokenizer_path = Path(args.checkpoint), Path(args.tokenizer)
    if not checkpoint.exists() or not tokenizer_path.exists():
        raise SystemExit("No encuentro el modelo v0.2. Entrena primero con python -m arielitoia.training.")
    model, step = ArielitoTransformer.load(checkpoint)
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    if model.config.vocab_size != len(tokenizer.vocab):
        raise SystemExit("El vocabulario no coincide con el checkpoint")
    print(f"ArielitoIA v0.2 — checkpoint paso {step}. Escribe /salir para terminar.")
    print("Modelo experimental: respuestas breves y posiblemente imperfectas.")
    while True:
        try:
            user_text = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nHasta luego.")
            break
        if user_text.lower() in {"/salir", "/exit", "salir"}:
            print("ArielitoIA: ¡Hasta luego!")
            break
        if not user_text:
            continue
        prompt_ids = tokenizer.encode("<|user|>" + user_text + "<|assistant|>")
        if len(prompt_ids) > model.config.block_size:
            prompt_ids = prompt_ids[-model.config.block_size:]
        generated = model.generate(prompt_ids, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k, stop_id=tokenizer.end_id)
        response = tokenizer.decode(generated[len(prompt_ids):], skip_special=True).strip()
        print("ArielitoIA:", response or "...")


if __name__ == "__main__":
    main()
