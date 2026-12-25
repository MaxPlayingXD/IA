# ArielitoIA 🧠

**Modelo de lenguaje experimental entrenado desde cero, directamente desde Android/Termux.**

No carga pesos preentrenados ni llama a APIs de modelos externos. El Transformer, la retropropagación y AdamW están implementados en este repositorio con Python y NumPy. El tokenizador BPE aprende sus fusiones directamente del corpus del proyecto.

> **Estado:** v0.4 experimental. Esta versión incorpora un corpus mixto, evaluación separada por dominio y selección del mejor checkpoint. No se promete todavía conversación general coherente.

## v0.4: corpus más amplio y entrenamiento equilibrado

- Conocimiento: textos en español de Project Gutenberg y artículos de Wikipedia en español.
- Literatura opcional en inglés: Shakespeare, activando `--include-shakespeare`. Se mantiene opcional para no desplazar el español.
- Conversaciones propias: se conservan como conjunto separado.
- División de entrenamiento/validación por documentos, no por ventanas solapadas.
- BPE ajustado solo con datos de entrenamiento y muestras equilibradas de conocimiento/conversación.
- La mitad de los pasos entrena conocimiento y la otra mitad conversaciones.
- Métricas separadas para validación de conocimiento y conversación.
- AdamW con warmup, decaimiento coseno, clipping de gradiente y parada temprana.
- Guarda `best.npz` según la media de las dos pérdidas de validación.

## Preparar Termux

```bash
pkg update && pkg upgrade -y
pkg install python python-numpy git -y
cd ~/IA
git fetch origin
git switch v0.4 || git switch -c v0.4 --track origin/v0.4
python -m unittest discover -s tests -v
```

## Descargar corpus

```bash
python scripts/download_corpus.py
```

Esto descarga Don Quijote en español, hasta 30 artículos de Wikipedia y hasta 20 textos de Wikisource en español. Los TXT originales quedan en `data/raw/books/`, `data/raw/wikipedia/` y `data/raw/wikisource/`; el manifiesto listo para preparar el entrenamiento queda en `data/raw/v4_corpus.jsonl`.

Para añadir Shakespeare en inglés:

```bash
python scripts/download_corpus.py --include-shakespeare
```

Puedes controlar la cantidad de artículos y textos literarios:

```bash
python scripts/download_corpus.py --wikipedia-pages 50 --wikisource-pages 30
```

**Licencias:** los registros conservan título, URL y licencia. Wikipedia en español usa CC BY-SA 4.0 y requiere atribución y compartir igual. Project Gutenberg identifica el estado de dominio público para Estados Unidos; comprueba la legislación del país donde se use el corpus. Shakespeare es opcional porque el texto está en inglés. No descargamos obras modernas con derechos reservados.

## Preparar y entrenar v0.4

Primero puedes preparar los datos sin entrenar:

```bash
python -m arielitoia.training_v4 --prepare-only
```

Entrenamiento recomendado inicial para teléfono:

```bash
python -m arielitoia.training_v4 --steps 2000 --batch-size 1 --eval-every 100
```

Si el teléfono se calienta, detén el proceso y deja que se enfríe. El entrenamiento empieza desde pesos aleatorios: no reutiliza ni mezcla los checkpoints v0.3.

Archivos principales:
- `tokenizer/v4_bpe.json`: BPE aprendido en el corpus de entrenamiento.
- `data/processed/v4_*_tokens.npy`: cuatro conjuntos separados.
- `data/processed/v4_dataset_report.json`: tamaños y objetivos de cada split.
- `checkpoints/v4/best.npz`: mejor checkpoint por validación.
- `checkpoints/v4/latest.npz`: checkpoint más reciente.
- `checkpoints/v4/training_log.jsonl`: historial de métricas.

## Evaluar y conversar

```bash
python -m arielitoia.evaluate_v4 --batches 30
python -m arielitoia.chat_v4
```

La evaluación muestra pérdida de conocimiento, pérdida conversacional y su media. No compares directamente esas cifras con la pérdida de v0.3: cambió el corpus y el objetivo.

## Arquitectura y límites

El perfil de teléfono se mantiene deliberadamente pequeño: 2 capas, 4 cabezas, dimensión 64 y contexto 128. La mejora principal de v0.4 es el corpus y el proceso de entrenamiento, no un salto mágico de capacidad. Un corpus más grande no convierte automáticamente un modelo pequeño en un asistente inteligente; hacen falta ejemplos conversacionales, evaluación y capacidad suficiente.

Los textos clásicos pueden tener lenguaje antiguo; Wikipedia es principalmente expositiva. Para hablar de forma natural, la calidad y diversidad de conversaciones siguen siendo esenciales.

## Principios

1. Ningún peso preentrenado.
2. Ninguna API de modelos externos.
3. Fuentes y licencias documentadas.
4. Validación separada de entrenamiento.
5. No confundimos bajar la pérdida con aprender a conversar.

## Licencia

Código bajo MIT. Los textos descargados conservan sus licencias y atribuciones de origen.
