#!/usr/bin/env python3
"""Descarga y normaliza conversaciones españolas con licencia declarada."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K/resolve/main/data"
SPLITS = {
    "train": "train-00000-of-00001.jsonl",
    "validation": "validation-00000-of-00001.jsonl",
    "test": "test-00000-of-00001.jsonl",
}
USER_AGENT = "ArielitoIAResearch/0.5 (open educational project)"


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    temporary = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as out:
        total = response.headers.get("Content-Length")
        copied = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            copied += len(chunk)
            if total:
                print(f"\rDescargando {target.name}: {copied * 100 // int(total)}%", end="", flush=True)
    if temporary.stat().st_size < 100:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Descarga vacía o incompleta: {url}")
    temporary.replace(target)
    print()


def normalize_record(record: dict) -> str | None:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None
    parts = []
    last_role = None
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = re.sub(r"\s+", " ", str(message.get("content", ""))).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if role == last_role:
            continue
        marker = "<|user|>" if role == "user" else "<|assistant|>"
        parts.append(marker + content + "<|end|>")
        last_role = role
    text = "".join(parts)
    if "<|user|>" not in text or "<|assistant|>" not in text:
        return None
    return text


def convert(source: Path, destination: Path) -> int:
    count = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with source.open(encoding="utf-8") as inp, temporary.open("w", encoding="utf-8") as out:
        for line in inp:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = normalize_record(record)
            if text:
                out.write(text + "\n")
                count += 1
    temporary.replace(destination)
    return count


def main():
    parser = argparse.ArgumentParser(description="Prepara SFT-General-Spanish-50K para ArielitoIA v0.5")
    parser.add_argument("--data-dir", default=str(ROOT / "data/raw/sft_spanish_50k"))
    parser.add_argument("--force", action="store_true", help="Vuelve a descargar los archivos originales.")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = ROOT / "data/raw"
    report = {
        "dataset": "OysterCoreAI/SFT-General-Spanish-50K",
        "license": "CC BY 4.0",
        "attribution": "SFT-General-Spanish-50K authors",
        "url": "https://huggingface.co/datasets/OysterCoreAI/SFT-General-Spanish-50K",
        "note": "Dataset sintético editorial; revisar su tarjeta y atribuir cambios.",
        "splits": {},
    }
    for split, filename in SPLITS.items():
        raw_path = data_dir / filename
        if args.force or not raw_path.exists() or raw_path.stat().st_size < 100:
            url = f"{BASE}/{filename}?download=true"
            print(f"Descargando split {split}...")
            download(url, raw_path)
        else:
            print(f"Usando archivo existente: {raw_path}")
        normalized_path = output_dir / f"conversations_v5_{split}.txt"
        count = convert(raw_path, normalized_path)
        report["splits"][split] = {
            "records": count,
            "raw_file": str(raw_path.relative_to(ROOT)),
            "normalized_file": str(normalized_path.relative_to(ROOT)),
        }
        print(f"{split}: {count:,} conversaciones válidas.")
        time.sleep(0.2)
    if report["splits"]["train"]["records"] < 1000:
        raise SystemExit("Se encontraron menos de 1.000 conversaciones de entrenamiento; revisa los archivos.")
    report_path = output_dir / "conversations_v5_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Manifiesto: {report_path}")
    print("Importante: solo el split train se usa para entrenar. validation y test quedan reservados.")


if __name__ == "__main__":
    main()
