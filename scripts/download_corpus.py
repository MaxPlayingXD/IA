#!/usr/bin/env python3
"""Descarga textos abiertos para ArielitoIA v0.4 (sin dependencias externas)."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
USER_AGENT = "ArielitoIAResearch/0.4 (educational corpus builder; contact: repository owner)"


def fetch(url, timeout=35):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def clean_text(text):
    text = text.replace("\r", "\n").replace("\x00", " ")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunks(text, limit=1800):
    # Las fuentes pueden traer cada frase o cada línea en un párrafo separado.
    # Normalizamos todo el espacio y cortamos por frases para no descartar libros enteros.
    normalized = re.sub(r"\s+", " ", text).strip()
    while len(normalized) > limit:
        cut = normalized.rfind(". ", 0, limit)
        if cut < limit // 2:
            cut = normalized.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        piece = normalized[:cut].strip()
        if len(piece) >= 100:
            yield piece
        normalized = normalized[cut:].strip()
    if len(normalized) >= 100:
        yield normalized


def gutenberg(book_id, title, language, out_dir, max_chars):
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
    ]
    raw = None
    for url in urls:
        try:
            raw = fetch(url)
            source_url = url
            break
        except Exception:
            continue
    if raw is None:
        raise RuntimeError(f"No se pudo descargar Project Gutenberg #{book_id}")
    text = raw.decode("utf-8", errors="replace")
    text = re.sub(r"(?s).*?\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*", "", text, count=1, flags=re.I)
    text = re.sub(r"(?s)\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*", "", text, count=1, flags=re.I)
    text = clean_text(text)[:max_chars]
    target = out_dir / f"gutenberg_{book_id}.txt"
    target.write_text(text, encoding="utf-8")
    license_note = "Project Gutenberg License; public domain in the United States; verify local copyright status."
    pieces = list(chunks(text))
    print(f"  Project Gutenberg: {len(text):,} caracteres, {len(pieces)} fragmentos.")
    return [{"id": f"pg-{book_id}-{i}", "kind": "knowledge", "lang": language,
             "title": title, "source": "Project Gutenberg", "source_url": source_url,
             "license": license_note, "text": piece}
            for i, piece in enumerate(pieces)]


def wikimedia_random(host, count, max_chars, source_name, prefix, license_note):
    query = urllib.parse.urlencode({
        "action": "query", "generator": "random", "grnnamespace": 0,
        "grnlimit": min(count, 50), "prop": "extracts", "explaintext": 1,
        "exsectionformat": "plain", "format": "json", "formatversion": 2,
    })
    url = f"https://{host}/w/api.php?" + query
    payload = json.loads(fetch(url).decode("utf-8"))
    pages = payload.get("query", {}).get("pages", [])
    docs = []
    print(f"  {source_name}: API devolvió {len(pages)} páginas.")
    text_dir = RAW / ("wikipedia" if prefix == "wiki" else "wikisource")
    text_dir.mkdir(parents=True, exist_ok=True)
    for page in pages:
        title = page.get("title", "")
        text = clean_text(page.get("extract", ""))[:max_chars]
        if len(text) < 300 or "puede referirse a" in text[:500].lower():
            continue
        (text_dir / f"{prefix}_{page.get('pageid')}.txt").write_text(text, encoding="utf-8")
        page_url = f"https://{host}/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
        for i, piece in enumerate(chunks(text)):
            docs.append({"id": f"{prefix}-{page.get('pageid')}-{i}", "kind": "knowledge",
                         "lang": "es", "title": title, "source": source_name,
                         "source_url": page_url, "license": license_note, "text": piece})
        time.sleep(0.15)
    print(f"  {source_name}: {len(docs)} fragmentos válidos.")
    return docs


def wikipedia_es(count, max_chars):
    return wikimedia_random("es.wikipedia.org", count, max_chars, "Wikipedia en español",
                            "wiki", "CC BY-SA 4.0; atribución y compartir igual.")


def wikisource_es(count, max_chars):
    return wikimedia_random("es.wikisource.org", count, max_chars, "Wikisource en español",
                            "wikisource", "CC BY-SA 4.0; los textos deben ser de dominio público o compatibles.")


def main():
    p = argparse.ArgumentParser(description="Descarga corpus abierto para ArielitoIA v0.4")
    p.add_argument("--wikipedia-pages", type=int, default=30)
    p.add_argument("--wikisource-pages", type=int, default=20)
    p.add_argument("--max-chars-per-source", type=int, default=500000)
    p.add_argument("--include-shakespeare", action="store_true",
                   help="Añade Shakespeare en inglés; no sustituye el corpus principal en español.")
    args = p.parse_args()
    if args.wikipedia_pages < 0 or args.wikisource_pages < 0 or args.max_chars_per_source < 1000:
        raise SystemExit("Parámetros fuera de rango.")
    books_dir = RAW / "books"
    books_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    print("Descargando Don Quijote (español)...")
    docs += gutenberg(2000, "Don Quijote", "es", books_dir, args.max_chars_per_source)
    if args.include_shakespeare:
        print("Descargando Shakespeare (inglés)...")
        docs += gutenberg(100, "Complete Works of William Shakespeare", "en",
                          books_dir, args.max_chars_per_source)
    if args.wikipedia_pages:
        print(f"Descargando hasta {args.wikipedia_pages} artículos de Wikipedia en español...")
        docs += wikipedia_es(args.wikipedia_pages, min(args.max_chars_per_source, 18000))
    if args.wikisource_pages:
        print(f"Descargando hasta {args.wikisource_pages} textos de Wikisource en español...")
        docs += wikisource_es(args.wikisource_pages, min(args.max_chars_per_source, 18000))
    print(f"Total reunido: {len(docs)} fragmentos.")
    if len(docs) < 10:
        raise SystemExit(
            "Se obtuvieron menos de 10 fragmentos. Revisa los conteos anteriores: "
            "si Gutenberg descargó muchos caracteres pero 0 fragmentos, informa del problema; "
            "si las APIs devolvieron 0 páginas, puede ser un bloqueo de red o de Wikimedia."
        )
    manifest = RAW / "v4_corpus.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"Listo: {len(docs)} fragmentos guardados en {manifest}")
    print("Fuentes y licencias guardadas en cada registro JSONL.")
    print("No se descargan pesos ni se llama a ninguna API de modelos; solo textos fuente.")


if __name__ == "__main__":
    main()
