from __future__ import annotations

import argparse
from pathlib import Path

from .bpe_tokenizer import BPETokenizer
from .model import ArielitoTransformer

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Chat ArielitoIA v0.4")
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints/v4/best.npz"))
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer/v4_bpe.json"))
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.55)
    p.add_argument("--top-k", type=int, default=12)
    args = p.parse_args()
    if not Path(args.checkpoint).exists() or not Path(args.tokenizer).exists():
        raise SystemExit("No existe el checkpoint/tokenizador v0.4. Entrena primero.")
    model, step = ArielitoTransformer.load(args.checkpoint)
    tokenizer = BPETokenizer.load(args.tokenizer)
    if model.config.vocab_size != len(tokenizer.vocab):
        raise SystemExit("El vocabulario no coincide con el checkpoint.")
    print(f"ArielitoIA v0.4 — checkpoint paso {step}. Escribe /salir para terminar.")
    while True:
        try:
            prompt = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break
        if prompt.lower() in {"/salir", "/exit", "salir"}:
            break
        if not prompt:
            continue
        ids = tokenizer.encode("<|user|>" + prompt + "<|assistant|>")
        ids = ids[-model.config.block_size:]
        output = model.generate(ids, max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature, top_k=args.top_k,
                                stop_id=tokenizer.end_id)
        print("ArielitoIA:", tokenizer.decode(output[len(ids):], skip_special=True).strip() or "...")


if __name__ == "__main__":
    main()
