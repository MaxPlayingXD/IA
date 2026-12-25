#!/usr/bin/env python3
"""Importa diálogos multi-turno en español de SOC-2508-MULTI vía HF datasets-server."""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "marcodsn/SOC-2508-MULTI"
API = "https://datasets-server.huggingface.co/rows"
OUTPUT = ROOT / "data/raw/conversations_v5_multiturn.txt"
USER_AGENT = "ArielitoIAResearch/0.5 (educational dataset importer)"


def fetch_page(offset: int, length: int = 100):
    query = urllib.parse.urlencode({
        "dataset": DATASET, "config": "default", "split": "train",
        "offset": offset, "length": length,
    })
    request = urllib.request.Request(API + "?" + query, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def spanish_messages(part):
    messages = part.get("messages", {})
    if isinstance(messages, dict):
        value = messages.get("es", [])
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [str(x) for x in value if isinstance(x, str)]
    if isinstance(messages, list):
        result = []
        for item in messages:
            if isinstance(item, dict) and item.get("es"):
                value = item["es"]
                result.extend(value if isinstance(value, list) else [str(value)])
        return result
    return []


def normalize(row):
    parts = row.get("chat_parts", [])
    speakers = []
    turns = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        sender = str(part.get("sender", ""))
        if not sender:
            continue
        if sender not in speakers:
            speakers.append(sender)
        role = "user" if sender == speakers[0] else "assistant"
        text = " ".join(span.strip() for span in spanish_messages(part) if span.strip())
        if not text:
            continue
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + " " + text)
        else:
            turns.append((role, text))
    if len(speakers) < 2 or len(turns) < 4:
        return None
    if {role for role, _ in turns} != {"user", "assistant"}:
        return None
    return "".join(("<|user|>" if role == "user" else "<|assistant|>") + text + "<|end|>"
                   for role, text in turns)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    offset = 0
    with OUTPUT.open("w", encoding="utf-8") as out:
        while True:
            payload = fetch_page(offset)
            rows = payload.get("rows", [])
            if not rows:
                break
            for item in rows:
                row = item.get("row", item)
                text = normalize(row)
                if text:
                    out.write(text + "\n")
                    count += 1
            offset += len(rows)
            total = payload.get("num_rows_total", "?")
            print(f"Procesadas {offset}/{total}; diálogos multi-turno válidos: {count}", flush=True)
            if offset >= payload.get("num_rows_total", offset) or len(rows) < 100:
                break
            time.sleep(0.2)
    if count < 10:
        OUTPUT.unlink(missing_ok=True)
        raise SystemExit("No se obtuvieron suficientes diálogos. Revisa la disponibilidad del dataset-server.")
    manifest = {
        "dataset": DATASET,
        "url": "https://huggingface.co/datasets/marcodsn/SOC-2508-MULTI",
        "license": "CC BY 4.0",
        "attribution": "Marco De Santis, SOC-2508-MULTI",
        "records": count,
        "note": "Conversaciones sintéticas multi-turno traducidas a español; revisar limitaciones del dataset.",
        "output": str(OUTPUT.relative_to(ROOT)),
    }
    (ROOT / "data/raw/conversations_v5_multiturn_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Listo: {count} conversaciones multi-turno guardadas en {OUTPUT}")


if __name__ == "__main__":
    main()
